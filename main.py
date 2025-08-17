import json
import sys
import os
import cv2
import numpy as np

from analysis import analyse_trajectory
from detection import detect_frisbee
from overlay import render_overlay
from transformations import init_camera

mass = 0.130  # kg
airborne_threshold = 20
framerate = 30


statistics = {
    'top_speed_last': 0,
    'top_speed_best': 0,
    'distance_last': 0,
    'distance_best': 0,
    'airtime_last': 0,
    'airtime_best': 0,
}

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
        trajectory.append(center)
        # Interpret all detections up to now
        analyse_trajectory(detections, framerate, mass, airborne_threshold)
        # Render data
        output_frame = render_overlay(undistorted, detections, airborne_threshold, frame_idx, trajectory)
        # Display feed with interactivity
        if video_path == "0" or video_path == "1" or video_path == "-1":
            cv2.imshow('output', output_frame)
            # Quit
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
            # Reset session
            elif cv2.waitKey(10) & 0xFF == ord('r'):
                reset(detections)
            # Frisbee flight has ended, update statistics
            elif detections[-2]["airborne"] == True & detections[-1]["airborne"] == False:
                update_statistics(detections)
        else:
            out.write(output_frame)
        frame_idx += 1
    # Teardown
    cap.release()
    if video_path == "0" or video_path == "1" or video_path == "-1":
        cv2.destroyAllWindows()
    else:
        out.release()


def init_video(video_path):
    global out
    cap = cv2.VideoCapture(video_path)
    with open("calibration_final.json", "r") as f:
        calib_data = json.load(f)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_matrix = np.array(calib_data["camera_matrix"])
    dist_coeffs = np.array(calib_data["distortion_coefficients"])
    init_camera(camera_matrix)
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


def reset(detections):
    detections = []


def update_statistics(detections):
    print("Updating statistics")