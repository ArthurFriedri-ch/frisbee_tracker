from math import factorial
import numpy as np
from numpy.polynomial import Polynomial
from transformations import frisbee_center_world

# def analyse_2d(detections, airborne_threshold):
#     points = np.array([
#         d['pos_2d'] if d['pos_2d'] is not None else [np.nan, np.nan]
#         for d in detections
#     ], dtype=float)  # Ensure float dtype so np.nan is handled correctly
#     widths = np.array([
#         d['diameter_image'] if d['diameter_image'] is not None else np.nan
#         for d in detections
#     ], dtype=float)
#
#     # Find valid (non-NaN) rows
#     valid = ~np.isnan(points).any(axis=1)
#     valid_widths = ~np.isnan(widths)
#     t = np.arange(len(points))
#
#     # Interpolate x and y separately using valid time indices
#     points_interp = points.copy()
#     widths_interp = widths.copy()
#     points_interp[:, 0] = np.interp(t, t[valid], points[valid, 0])
#     points_interp[:, 1] = np.interp(t, t[valid], points[valid, 1])
#     widths_interp = np.interp(t, t[valid_widths], widths[valid_widths])
#
#     # Final result
#     points = points_interp.astype(int)
#     widths = widths_interp
#
#     for index, detection in enumerate(detections):
#         detection["pos_2d"] = points[index]
#         detection["diameter_image"] = widths[index]
#         if index == 0:
#             continue  # need at least two frames to calculate velocity
#         prev = detections[index - 1]
#         detection["velocity_2d"] = (detection["pos_2d"] - prev["pos_2d"])
#         if index > 1:
#             detection["acceleration_2d"] = (detection["velocity_2d"] - prev["velocity_2d"])
#             detection["stable"] = np.linalg.norm(detection["impulse_2d"]) < airborne_threshold
#         if index > 2:
#             detection["impulse_2d"] = (detection["acceleration_2d"] - prev["acceleration_2d"])

def analyse_trajectory(detections, airborne_detections, statistics, framerate, mass, airborne_threshold):
    analyse_2d(detections, airborne_threshold)
    if detections[-1]["pos_2d"] is not None:
        detections[-1]["pos_3d"] = frisbee_center_world(detections[-1]["pos_2d"][0], detections[-1]["pos_2d"][1], detections[-1]["diameter_image"])
    set_airborne(detections)
    analyse_3d_frame(detections[-1], airborne_detections, statistics, framerate, mass)


def analyse_2d(detections, airborne_threshold, history=5, outlier_z=3.0):
    """
    Update only the most recent detection in-place.
    Uses a sliding history window to detect outliers and interpolate.
    """
    if len(detections) < 2:
        return detections  # not enough data yet

    # Take only the last `history` detections
    recent_detections = detections[-history:]
    current = detections[-1]

    points = np.array([
        d['pos_2d'] if d['pos_2d'] is not None else [np.nan, np.nan]
        for d in recent_detections
    ], dtype=float)
    widths = np.array([
        d['diameter_image'] if d['diameter_image'] is not None else np.nan
        for d in recent_detections
    ], dtype=float)

    if len(points) > 1:
        diffs = np.linalg.norm(np.diff(points, axis=0), axis=1)
        mean, std = np.nanmean(diffs), np.nanstd(diffs)
        threshold = mean + outlier_z * std
        outlier_idx = np.where(diffs > threshold)[0] + 1
        points[outlier_idx] = np.nan

    idx_current = len(points) - 1
    t = np.arange(len(points))

    # X and Y
    valid = ~np.isnan(points).any(axis=1)
    if np.any(valid):
        current["pos_2d"] = np.array([
            np.interp(idx_current, t[valid], points[valid, 0]),
            np.interp(idx_current, t[valid], points[valid, 1])
        ]).astype(int)
    else:
        current["pos_2d"] = None

    # Width
    valid_widths = ~np.isnan(widths)
    if np.any(valid_widths):
        current["diameter_image"] = float(np.interp(idx_current, t[valid_widths], widths[valid_widths]))
    else:
        current["diameter_image"] = None

    if len(recent_detections) >= 2:
        prev = recent_detections[-2]
        if prev.get("pos_2d") is not None and current["pos_2d"] is not None:
            current["velocity_2d"] = current["pos_2d"] - prev["pos_2d"]

    if len(recent_detections) >= 3:
        prev2 = recent_detections[-2]
        if prev2.get("velocity_2d") is not None and current.get("velocity_2d") is not None:
            current["acceleration_2d"] = current["velocity_2d"] - prev2["velocity_2d"]

    if len(recent_detections) >= 4:
        prev3 = recent_detections[-2]
        if prev3.get("acceleration_2d") is not None and current.get("acceleration_2d") is not None:
            current["impulse_2d"] = current["acceleration_2d"] - prev3["acceleration_2d"]
            current["stable"] = np.linalg.norm(current["impulse_2d"]) < airborne_threshold
            current["airborne"] = np.linalg.norm(current["impulse_2d"]) < airborne_threshold

    return detections


def set_airborne(detections):
    # Longest span of stable trajectory
    # bool_list = np.array([d["stable"] for d in detections])
    # max_start = max_end = max_len = 0
    # current_start = None
    #
    # for i, val in enumerate(bool_list):
    #     if val:
    #         if current_start is None:
    #             current_start = i
    #     else:
    #         if current_start is not None:
    #             length = i - current_start
    #             if length > max_len:
    #                 max_len = length
    #                 max_start, max_end = current_start, i - 1
    #             current_start = None
    #
    # # Handle case where the list ends in a True span
    # if current_start is not None:
    #     length = len(bool_list) - current_start
    #     if length > max_len:
    #         max_len = length
    #         max_start, max_end = current_start, len(bool_list) - 1
    #
    # for i in range(max_start, max_end):
    #     detections[i]['airborne'] = True
    return detections


def analyse_3d_frame(detection, airborne_detections, statistics, framerate, mass, window_length=7, polyorder=2):
    dt = 1 / framerate

    # Initialize outputs
    detection["velocity"] = None
    detection["acceleration"] = None
    detection["force"] = None
    detection["prediction"] = None
    detection["stable"] = False

    if detection["airborne"] and detection["pos_3d"] is not None:
        # Add current position to buffer
        airborne_detections.append(detection["pos_3d"])

        # Only smooth if we have enough points
        if len(airborne_detections) >= window_length:
            # Convert to numpy array
            pos_array = np.stack(airborne_detections)

            # Apply Savitzky-Golay smoothing along each axis
            smoothed = np.zeros_like(pos_array)
            velocities = np.zeros_like(pos_array)
            accelerations = np.zeros_like(pos_array)
            for i in range(3):  # x, y, z
                smoothed[:, i] = savgol_filter(pos_array[:, i], window_length, polyorder)
                # First derivative = velocity
                velocities[:, i] = savgol_filter(pos_array[:, i], window_length, polyorder, deriv=1)
                # Second derivative = acceleration
                accelerations[:, i] = savgol_filter(pos_array[:, i], window_length, polyorder, deriv=2)
            # Update detection with last smoothed values
            detection["velocity"] = velocities[-1]
            detection["acceleration"] = accelerations[-1]
            detection["force"] = mass * detection["acceleration"]
            detection["stable"] = True

            # Optional: predict trajectory using smoothed positions
            detection["prediction"] = predict_trajectory_polynomial(smoothed, framerate)
            if detection["prediction"] is not None:
                print("prediction!")

    else:
        # Frisbee not airborne → reset buffer
        airborne_detections.clear()

    return detection, airborne_detections


def smooth_3d(points, window_length=7, polyorder=2):
    points = np.asarray(points)
    smoothed = np.zeros_like(points)
    for i in range(3):
        smoothed[:, i] = savgol_filter(points[:, i], window_length, polyorder)
    return smoothed


# Standard savgol implementation
def savgol_coeffs(window_length, polyorder, deriv=0):
    """Compute Savitzky-Golay filter coefficients."""
    half = window_length // 2
    A = np.zeros((window_length, polyorder + 1))
    for i in range(-half, half + 1):
        for j in range(polyorder + 1):
            A[i + half, j] = i ** j
    ATA_inv = np.linalg.pinv(A.T @ A)
    coeffs = ATA_inv @ A.T
    return coeffs[deriv] * factorial(deriv)


def savgol_filter(y, window_length, polyorder, deriv=0):
    """Apply Savitzky-Golay filter to 1D array y."""
    coeffs = savgol_coeffs(window_length, polyorder, deriv)
    half = window_length // 2
    y_padded = np.pad(y, (half, half), mode='edge')
    return np.convolve(y_padded, coeffs[::-1], mode='valid')


def predict_trajectory_polynomial(detections, framerate):
    t = np.arange(len(detections)) / framerate
    positions = np.array([d for d in detections])  # shape: (N, 3)
    x_vals = positions[:, 0]
    y_vals = positions[:, 1]
    z_vals = positions[:, 2]

    px = Polynomial.fit(t, x_vals, 2)
    py = Polynomial.fit(t, y_vals, 2)
    pz = Polynomial.fit(t, z_vals, 2)
    return np.array([px, py, pz])
