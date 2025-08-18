import json
import sys
import os
import time

import cv2
import numpy as np

from analysis import analyse_trajectory
from detection import detect_frisbee
from overlay import render_overlay

mass = 0.130  # kg
airborne_threshold = 10
framerate = 30

def main(video_path, ):
    global out
    if video_path == "0" or video_path == "1" or video_path == "-1":
        print("Real time mode with camera")
    elif not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        return

    cap, map1, map2 = init_video(video_path)
    detections = []
    trajectory = []
    frame_idx = 0
    start_time = time.time()
    last_report_time = start_time
    airborne_detections = []
    statistics = {
        'top_speed_last': 0,
        'top_speed_best': 0,
        'distance_last': 0,
        'distance_best': 0,
        'airtime_last': 0,
        'airtime_best': 0,
    }
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Linearization
        undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
        # Per-frame Frisbee detection
        center, area, ellipse = detect_frisbee(undistorted)
        detections.append({
            'frame': frame_idx,
            'pos_2d': center,
            'velocity_2d': None,
            'acceleration_2d': None,
            'impulse_2d': None,
            'area': area,
            'ellipse': ellipse,
            'diameter_image': ellipse[1][0] if ellipse is not None else None,
            'pos_3d': None,
            'force': np.array([0, 0, 0]),
            'acceleration': np.array([0, 0, 0]),
            'velocity': np.array([0, 0, 0]),
            'stable': False,
            'airborne': False,
            'prediction': None
        })
        # Interpret all detections up to now
        analyse_trajectory(detections, airborne_detections, statistics, framerate, mass, airborne_threshold)
        trajectory.append(detections[-1]["pos_2d"])
        # Render data
        output_frame = render_overlay(undistorted, detections, airborne_threshold, frame_idx, trajectory, cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 3920)
        # Display feed with interactivity
        if video_path == "0" or video_path == "1" or video_path == "-1":
            cv2.imshow('output', output_frame)
            # Quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            # Reset session
            elif cv2.waitKey(1) & 0xFF == ord('r'):
                detections = []
                trajectory = []
                frame_idx = 0
            # Frisbee flight has ended, update statistics
            # if len(detections) > 2:
            #     if detections[-2]["airborne"] == True & detections[-1]["airborne"] == False:
                    # update_statistics(detections)
        else:
            out.write(output_frame)

        if frame_idx % 30 == 0 and frame_idx > 0:
            elapsed = time.time() - last_report_time
            total_elapsed = time.time() - start_time
            print(f"[Frame {frame_idx}] +{elapsed:.2f}s since last report, total {total_elapsed:.2f}s")
            last_report_time = time.time()
        frame_idx += 1
    # Teardown
    cap.release()
    if video_path == "0" or video_path == "1" or video_path == "-1":
        cv2.destroyAllWindows()
    else:
        out.release()

    total_time = time.time() - start_time
    print(f"\nProcessing finished.")
    print(f"Total frames: {frame_idx}")
    print(f"Total time: {total_time:.2f}s")
    if frame_idx > 0:
        print(f"Average per frame: {total_time / frame_idx:.4f}s")


def init_video(video_path):
    global out
    if video_path.isdigit():
        cap = cv2.VideoCapture(int(video_path))
    else:
        cap = cv2.VideoCapture(video_path)
    with open("calibration_final.json", "r") as f:
        calib_data = json.load(f)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_matrix = np.array(calib_data["camera_matrix"])
    dist_coeffs = np.array(calib_data["distortion_coefficients"])
    # init_camera(camera_matrix)
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs,
                                                           (frame_width, frame_height), 1)
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, np.eye(3, dtype=np.float64),
        new_camera_matrix, (frame_width, frame_height),
        cv2.CV_16SC2
    )

    if not (video_path == "0" or video_path == "1" or video_path == "-1"):
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter("final_output.mp4", fourcc, fps, (width, height))
    return cap, map1, map2


def show_help():
    """Show usage information"""
    print("Usage: python main.py video.mp4 [trim_mode]")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        show_help()


# def update_statistics(detections):
#     print("Updating statistics")