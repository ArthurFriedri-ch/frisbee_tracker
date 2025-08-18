import cv2
import numpy as np

import transformations

debug_2D = True
debug_3D = True
show_statistics = True


def render_overlay(frame, detections, threshold, frame_idx, trajectory, ui_scale = 1.0):
    detection = detections[-1]

    # Draw trajectory (2D)
    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i - 1], trajectory[i], (255, 0, 255) if detections[i]["airborne"] else (
            (255, 255, 0) if detections[i]["stable"] else (0, 0, 255)), 3)

    # Draw ellipse if available
    if detection['ellipse']:
        cv2.ellipse(frame, detection['ellipse'], (0, 255, 0), 3)

    # Draw center
    cv2.circle(frame, detection['pos_2d'], 8, (0, 0, 255), -1)
    cv2.circle(frame, detection['pos_2d'], 12, (255, 255, 255), 2)

    t_values = np.linspace(0, 3, num=200)
    if detection["prediction"] is not None:
        # Evaluate 3D trajectory in world coordinates
        points_3d = np.stack([
            detection["prediction"][0](t_values),
            detection["prediction"][1](t_values),
            detection["prediction"][2](t_values)
        ], axis=1)

        points_2d = []
        for pt in points_3d:
            # Transform world -> camera
            pc = transformations.world_to_cam(pt)  # shape (3,)
            # Project to 2D using intrinsics
            uvw = transformations.K @ pc
            u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
            points_2d.append([u, v])

        points_2d = np.array(points_2d).astype(int)

        for pt in points_2d:
            cv2.circle(frame, tuple(pt), radius=3, color=(0, 255, 255), thickness=-1)

    # Add info text
    info1 = f"Frame {frame_idx}"
    base_font_scale = 1.5
    base_thickness = 2
    line_spacing = int(60 * ui_scale)  # spacing between lines

    # --- Helper function to draw text ---
    def draw_text(frame, text, x, y, color=(255, 255, 255)):
        cv2.putText(frame, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    base_font_scale * ui_scale,
                    color,
                    int(base_thickness))

    if debug_2D:
        y = line_spacing
        draw_text(frame, info1, 10, y)
        if detection.get('area') is not None:
            y += line_spacing
            draw_text(frame, f"Area: {detection['area']:.0f}", 10, y)
        if detection.get('pos_2d') is not None:
            y += line_spacing
            draw_text(frame, f"Pos 2D (m): {detection['pos_2d'][0]:.2f}, {detection['pos_2d'][1]:.2f}", 10, y)
        if detection.get('velocity_2d') is not None:
            y += line_spacing
            draw_text(frame, f"Velocity 2D (m): {detection['velocity_2d'][0]:.2f}, {detection['velocity_2d'][1]:.2f}",
                      10, y)
        if detection.get('acceleration_2d') is not None:
            y += line_spacing
            acc_norm = np.linalg.norm(detection['acceleration_2d'])
            draw_text(frame,
                      f"Acceleration 2D (m): {detection['acceleration_2d'][0]:.2f}, {detection['acceleration_2d'][1]:.2f} | Norm: {acc_norm:.2f}",
                      10, y)
        if detection.get('impulse_2d') is not None:
            y += line_spacing
            jerk_norm = np.linalg.norm(detection['impulse_2d'])
            draw_text(frame,
                      f"Jerk 2D (m): {detection['impulse_2d'][0]:.2f}, {detection['impulse_2d'][1]:.2f} | Norm: {jerk_norm:.2f}",
                      10, y, color=(255, 0, 255))
    if debug_3D:
        y = int(480 * ui_scale)
        if detection.get('pos_3d') is not None:
            draw_text(frame,
                      f"Pos 3D (m): {detection['pos_3d'][0]:.2f}, {detection['pos_3d'][1]:.2f}, {detection['pos_3d'][2]:.2f}",
                      10, y)
        if detection.get('velocity') is not None:
            y += line_spacing
            vel_norm = np.linalg.norm(detection['velocity'])
            draw_text(frame,
                      f"Velocity 3D (m/s): {detection['velocity'][0]:.2f}, {detection['velocity'][1]:.2f}, {detection['velocity'][2]:.2f} | Norm: {vel_norm:.2f}",
                      10, y)
        if detection.get('acceleration') is not None:
            y += line_spacing
            acc_norm = np.linalg.norm(detection['acceleration'])
            draw_text(frame,
                      f"Acceleration 3D (m/s²): {detection['acceleration'][0]:.2f}, {detection['acceleration'][1]:.2f}, {detection['acceleration'][2]:.2f} | Norm: {acc_norm:.2f}",
                      10, y)
        if detection.get('force') is not None:
            y += line_spacing
            force_norm = np.linalg.norm(detection['force'])
            draw_text(frame,
                      f"Force (N): {detection['force'][0]:.2f}, {detection['force'][1]:.2f}, {detection['force'][2]:.2f} | Norm: {force_norm:.2f}",
                      10, y)
    draw_text(frame, "Stable trajectory" if detection['stable'] else "Instable",
              10, int(780 * ui_scale),
              color=(255, 255, 0) if detection['stable'] else (0, 0, 255))
    draw_text(frame, "Airborne!" if detection['airborne'] else "Not Airborne",
              10, int(840 * ui_scale),
              color=(255, 0, 255) if detection['airborne'] else (0, 0, 255))
    draw_text(frame, f"Stability threshold (Jerk): {threshold}", 10, int(900 * ui_scale))

    return frame
