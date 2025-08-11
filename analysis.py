from math import factorial

import cv2
import numpy as np
from numpy.polynomial import Polynomial


def analyse_trajectory(detections, framerate, mass, airborne_threshold, frisbee_diameter, camera_angle, k):
    analyse_2d(detections, airborne_threshold, frisbee_diameter, camera_angle, k)
    analyse_3d(detections, framerate, mass)

def analyse_2d(detections, airborne_threshold, frisbee_diameter, camera_angle, k):
    points = np.array([
        d['pos_2d'] if d['pos_2d'] is not None else [np.nan, np.nan]
        for d in detections
    ], dtype=float)  # Ensure float dtype so np.nan is handled correctly
    widths = np.array([
        d['diameter_image'] if d['diameter_image'] is not None else np.nan
        for d in detections
    ], dtype=float)

    # Find valid (non-NaN) rows
    valid = ~np.isnan(points).any(axis=1)
    valid_widths = ~np.isnan(widths)
    t = np.arange(len(points))

    # Interpolate x and y separately using valid time indices
    points_interp = points.copy()
    widths_interp = widths.copy()
    points_interp[:, 0] = np.interp(t, t[valid], points[valid, 0])
    points_interp[:, 1] = np.interp(t, t[valid], points[valid, 1])
    widths_interp = np.interp(t, t[valid_widths], widths[valid_widths])

    # Final result
    points = points_interp.astype(int)
    widths = widths_interp

    for index, detection in enumerate(detections):
        detection["pos_2d"] = points[index]
        detection["diameter_image"] = widths[index]
        if index == 0:
            continue  # need at least two frames to calculate velocity
        prev = detections[index - 1]
        detection["velocity_2d"] = (detection["pos_2d"] - prev["pos_2d"])
        if index > 1:
            detection["acceleration_2d"] = (detection["velocity_2d"] - prev["velocity_2d"])
        if index > 2:
            detection["jerk_2d"] = (detection["acceleration_2d"] - prev["acceleration_2d"])
            detection["stable"] = np.linalg.norm(detection["jerk_2d"]) < airborne_threshold
        detection["pos_3d"] = project_3d(widths[index], points[index], frisbee_diameter, camera_angle, k)
    set_airborne(detections)

def set_airborne(detections):
    # Longest span of stable trajectory
    bool_list = np.array([d["stable"] for d in detections])
    max_start = max_end = max_len = 0
    current_start = None

    for i, val in enumerate(bool_list):
        if val:
            if current_start is None:
                current_start = i
        else:
            if current_start is not None:
                length = i - current_start
                if length > max_len:
                    max_len = length
                    max_start, max_end = current_start, i - 1
                current_start = None

    # Handle case where the list ends in a True span
    if current_start is not None:
        length = len(bool_list) - current_start
        if length > max_len:
            max_len = length
            max_start, max_end = current_start, len(bool_list) - 1

    for i in range(max_start, max_end):
        detections[i]['airborne'] = True
    return detections

def project_3d(diameter_image, center, frisbee_diameter, camera_angle, k):

    # Pinhole camera equation (rearranged)
    # Z = (f * Sreal)/ Simage
    distance = (k[0][0] * frisbee_diameter) / diameter_image

    # Project frisbee center into 3D
    pixel_homog = np.array([center[0], center[1], 1.0])
    k_inv = np.linalg.inv(k)
    point_cam = distance * k_inv @ pixel_homog
    return point_cam

def cam_to_world(camera_angle, point_cam):
    theta = np.deg2rad(camera_angle)
    R, _ = cv2.Rodrigues(np.array([theta, 0, 0]))
    return R.T @ point_cam

def analyse_3d(detections, framerate, mass):
    dt = 1 / framerate
    airborne_detections = []

    for index, detection in enumerate(detections):
        if index == 0:
            continue  # need at least two frames to calculate velocity
        prev = detections[index - 1]
        if detection["pos_3d"] is not None and prev["pos_3d"] is not None:
            detection["velocity"] = (detection["pos_3d"] - prev["pos_3d"]) / dt

            if "velocity" in prev and prev["velocity"] is not None:
                detection["acceleration"] = (detection["velocity"] - prev["velocity"]) / dt
                detection["force"] = mass * detection["acceleration"]
            else:
                detection["acceleration"] = None
                detection["force"] = None
                detection["stable"] = False

        else:
            detection["velocity"] = None
            detection["acceleration"] = None
            detection["force"] = None
            detection["stable"] = False

        if detection["airborne"]:
            airborne_detections.append(detection["pos_3d"])
        if len(airborne_detections) > 5:
            # Savitzky-Golay smoothing
            airborne_detections_smoothed = smooth_3d(airborne_detections)
            detection["prediction"] = predict_trajectory_polynomial(airborne_detections_smoothed, framerate)
    print("airborne_detections:", len(airborne_detections))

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
            A[i + half, j] = i**j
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