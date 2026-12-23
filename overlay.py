import cv2
import numpy as np

import transformations

debug_2D = True
debug_3D = True
show_statistics = True

def render_overlay(frame, detections, threshold, frame_idx, trajectory):
    detection = detections[-1]

    # Draw trajectory (2D)
    for i in range(1, len(trajectory)):
        # Check if both trajectory points are valid
        if trajectory[i - 1] is not None and trajectory[i] is not None:
            
            # Determine line color based on detection state
            # Try to access the detection state for this frame
            color = (255, 0, 0)  # Default blue for trajectory lines
            
            # If we have access to the full detections array, use it for colors
            if len(detections) > i and detections[i] is not None:
                if detections[i].get("airborne", False):
                    color = (255, 0, 255)  # Magenta for airborne
                elif detections[i].get("stable", False):
                    color = (255, 255, 0)  # Yellow for stable
                else:
                    color = (0, 0, 255)    # Red for unstable
            
            # Draw the line
            try:
                cv2.line(frame, 
                         (int(trajectory[i - 1][0]), int(trajectory[i - 1][1])),
                         (int(trajectory[i][0]), int(trajectory[i][1])),
                         color, 3)
            except (TypeError, ValueError, IndexError):
                # Skip invalid trajectory points
                continue

    # Draw ellipse if available
    if detection['ellipse'] and detection['ellipse'] is not None:
        try:
            cv2.ellipse(frame, detection['ellipse'], (0, 255, 0), 3)
        except (TypeError, ValueError):
            # Skip invalid ellipse
            pass

    # Draw center if available
    if detection['pos_2d'] is not None:
        try:
            center_x, center_y = int(detection['pos_2d'][0]), int(detection['pos_2d'][1])
            cv2.circle(frame, (center_x, center_y), 8, (0, 0, 255), -1)
            cv2.circle(frame, (center_x, center_y), 12, (255, 255, 255), 2)
        except (TypeError, ValueError, IndexError):
            # Skip invalid center
            pass

    # Draw predicted trajectory (temporarily disabled due to transformation matrix issues)
    # t_values = np.linspace(0, 3, num=200)
    # if detection["prediction"] is not None:
    #     points_3d = np.stack([detection["prediction"][0](t_values), detection["prediction"][1](t_values),
    #                           detection["prediction"][2](t_values)], axis=1)
    #     points_3d_cam = np.array([p for p in points_3d])
    #     # Project to 2D
    #     projected = transformations.world_to_cam(points_3d_cam)  # shape: (3, 100)
    #     projected[:2] /= projected[2]  # normalize by z

    #     points_2d = projected[:2].T  # shape: (100, 2)

    #     for pt in points_2d.astype(int):
    #         cv2.circle(frame, tuple(pt), radius=3, color=(0, 255, 255), thickness=-1)

    # Add info text
    info1 = f"Frame {frame_idx}"
    cv2.putText(frame, info1, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    
    # Show detection method (always visible)
    from detection import get_detection_method, get_last_actual_method
    method = get_detection_method()
    
    # Get the actual method used for the last detection
    actual_method = get_last_actual_method()
    if actual_method == "ellipse":
        method_text = "Method: ELLIPSE FITTING"
    else:
        method_text = "Method: OPTIMIZED EDGES"
    
    cv2.putText(frame, method_text, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    
    if debug_2D:
        
        if detection['area']:
            info2 = f" | Area: {detection['area']:.0f}"
            cv2.putText(frame, info2, (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['pos_2d'] is not None:
            info3 = f" | Pos 2D (m): {round(detection['pos_2d'][0], 2)}, {round(detection['pos_2d'][1], 2)} "
            cv2.putText(frame, info3, (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['velocity_2d'] is not None:
            info4 = f" | Velocity 2D (m): {round(detection['velocity_2d'][0], 2)}, {round(detection['velocity_2d'][1], 2)} "
            cv2.putText(frame, info4, (10, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['acceleration_2d'] is not None:
            info5 = f" | Acceleration 2D (m): {round(detection['acceleration_2d'][0], 2)}, {round(detection['acceleration_2d'][1], 2)} "
            info5 += str(round(np.linalg.norm(detection["acceleration_2d"]), 2))
            cv2.putText(frame, info5, (10, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['impulse_2d'] is not None:
            info6 = f" | Jerk 2D (m): {round(detection['impulse_2d'][0], 2)}, {round(detection['impulse_2d'][1], 2)} "
            info6 += str(round(np.linalg.norm(detection["impulse_2d"]), 2))
            cv2.putText(frame, info6, (10, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 255), 2)
    if debug_3D:
        if detection['pos_3d'] is not None:
            info7 = f" | Pos 3D (m): {round(detection['pos_3d'][0], 2)}, {round(detection['pos_3d'][1], 2)}, {round(detection['pos_3d'][2], 2)} "
            cv2.putText(frame, info7, (10, 480),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['velocity'] is not None:
            info8 = f" | Velocity 3D (m/s): {round(detection['velocity'][0], 2)}, {round(detection['velocity'][1], 2)}, {round(detection['velocity'][2], 2)} "
            info8 += str(round(np.linalg.norm(detection["velocity"]), 2))
            cv2.putText(frame, info8, (10, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['acceleration'] is not None:
            info9 = f" | Acceleration 3D (m/s^2): {round(detection['acceleration'][0], 2)}, {round(detection['acceleration'][1], 2)}, {round(detection['acceleration'][2], 2)} "
            info9 += str(round(np.linalg.norm(detection["acceleration"]), 2))
            cv2.putText(frame, info9, (10, 600),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        if detection['force'] is not None:
            info10 = f" | Force (n): {round(detection['force'][0], 2)}, {round(detection['force'][1], 2)}, {round(detection['force'][2], 2)} "
            info10 += str(round(np.linalg.norm(detection["force"]), 2))
            cv2.putText(frame, info10, (10, 660),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    cv2.putText(frame, "Stable trajectory" if detection['stable'] else "instable"
                , (10, 780), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0) if detection['stable'] else (0, 0, 255), 2)
    cv2.putText(frame, "Airborne!" if detection['airborne'] else "Not Airborne"
                , (10, 840), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 255) if detection['airborne'] else (0, 0, 255), 2)
    cv2.putText(frame, f"Stability threshold (Jerk): {threshold}"
                , (10, 900), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    return frame
