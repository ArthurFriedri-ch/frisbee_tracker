import cv2
import numpy as np


def world_to_cam(camera_angle, point_world):
    theta = np.deg2rad(-camera_angle)
    R, _ = cv2.Rodrigues(np.array([theta, 0, 0]))
    return R.T @ point_world


def create_overlay_video(input_path, output_path, detections, map1, map2, k, camera_angle, threshold):
    """Create video with detection overlay"""
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Build trajectory for trailing effect
    trajectory = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= len(detections):
            break

        # undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
        undistorted = frame

        detection = detections[frame_idx]

        # Add to trajectory
        trajectory.append(detection['pos_2d'])
        # Keep only last 30 points
        # if len(trajectory) > 30:
        #     trajectory.pop(0)

        # Draw trajectory
        for i in range(1, len(trajectory)):
            cv2.line(undistorted, trajectory[i - 1], trajectory[i], (255, 0, 255) if detections[i]["airborne"] else ((255, 255, 0) if detections[i]["stable"] else (0, 0, 255)), 3)

        # Draw ellipse if available
        if detection['ellipse']:
            cv2.ellipse(undistorted, detection['ellipse'], (0, 255, 0), 3)

        # Draw center
        cv2.circle(undistorted, detection['pos_2d'], 8, (0, 0, 255), -1)
        cv2.circle(undistorted, detection['pos_2d'], 12, (255, 255, 255), 2)

        # Draw predicted trajectory
        t_values = np.linspace(0, 3, num=200)
        if detection["prediction"] is not None:
            points_3d = np.stack([detection["prediction"][0](t_values), detection["prediction"][1](t_values),
                                  detection["prediction"][2](t_values)], axis=1)
            points_3d_cam = np.array([p for p in points_3d])
            # Project to 2D
            projected = k @ points_3d_cam.T  # shape: (3, 100)
            projected[:2] /= projected[2]  # normalize by z

            points_2d = projected[:2].T  # shape: (100, 2)

            for pt in points_2d.astype(int):
                cv2.circle(undistorted, tuple(pt), radius=3, color=(0, 255, 255), thickness=-1)

        # Add info text
        info1 = f"Frame {frame_idx}"
        cv2.putText(undistorted, info1, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['area']:
            info2 = f" | Area: {detection['area']:.0f}"
            cv2.putText(undistorted, info2, (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['pos_2d'] is not None:
            info3 = f" | Pos 2D (m): {round(detection['pos_2d'][0], 2)}, {round(detection['pos_2d'][1], 2)} "
            cv2.putText(undistorted, info3, (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['velocity_2d'] is not None:
            info4 = f" | Velocity 2D (m): {round(detection['velocity_2d'][0], 2)}, {round(detection['velocity_2d'][1], 2)} "
            cv2.putText(undistorted, info4, (10, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['acceleration_2d'] is not None:
            info5 = f" | Acceleration 2D (m): {round(detection['acceleration_2d'][0], 2)}, {round(detection['acceleration_2d'][1], 2)} "
            info5 += str(round(np.linalg.norm(detection["acceleration_2d"]),2))
            cv2.putText(undistorted, info5, (10, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['jerk_2d'] is not None:
            info6 = f" | Jerk 2D (m): {round(detection['jerk_2d'][0], 2)}, {round(detection['jerk_2d'][1], 2)} "
            info6 += str(round(np.linalg.norm(detection["jerk_2d"]),2))
            cv2.putText(undistorted, info6, (10, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 255), 2)
        if detection['pos_3d'] is not None:
            info7 = f" | Pos 3D (m): {round(detection['pos_3d'][0], 2)}, {round(detection['pos_3d'][1], 2)}, {round(detection['pos_3d'][2], 2)} "
            cv2.putText(undistorted, info7, (10, 480),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['velocity'] is not None:
            info8 = f" | Velocity 3D (m/s): {round(detection['velocity'][0],2)}, {round(detection['velocity'][1],2)}, {round(detection['velocity'][2],2)} "
            info8 += str(round(np.linalg.norm(detection["velocity"]),2))
            cv2.putText(undistorted, info8, (10, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['acceleration'] is not None :
            info9 = f" | Acceleration 3D (m/s^2): {round(detection['acceleration'][0],2)}, {round(detection['acceleration'][1],2)}, {round(detection['acceleration'][2],2)} "
            info9 += str(round(np.linalg.norm(detection["acceleration"]),2))
            cv2.putText(undistorted, info9, (10, 600),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['force'] is not None:
            info10 = f" | Force (n): {round(detection['force'][0], 2)}, {round(detection['force'][1], 2)}, {round(detection['force'][2], 2)} "
            info10 += str(round(np.linalg.norm(detection["force"]),2))
            cv2.putText(undistorted, info10, (10, 660),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        cv2.putText(undistorted, "Stable trajectory" if detection['stable'] else "instable"
                    , (10, 780), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0) if detection['stable'] else (0, 0, 255), 2)
        cv2.putText(undistorted, "Airborne!" if detection['airborne'] else "Not Airborne"
                    , (10, 840), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 255) if detection['airborne'] else (0, 0, 255), 2)
        cv2.putText(undistorted, f"Stability threshold (Jerk): {threshold}"
                    , (10, 900), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        out.write(undistorted)
        frame_idx += 1

    cap.release()
    out.release()

    return frame_idx
