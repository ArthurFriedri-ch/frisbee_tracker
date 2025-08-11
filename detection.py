import json

import cv2
import numpy as np

# Fixed HSV ranges for pink frisbee
PINK_RANGES = [
    ([140, 40, 40], [170, 255, 255]),
    ([130, 20, 100], [170, 100, 255]),
    ([150, 30, 150], [170, 80, 255])
]


def detect_frisbee(frame):
    """Detect pink frisbee in frame, return center and area"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create mask for pink
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in PINK_RANGES:
        mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))

    # Clean mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Find largest contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < 200:  # Min area threshold
        return None, None, None

    # Get center
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None, None, None

    center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

    # Fit ellipse if possible
    ellipse = cv2.fitEllipse(largest) if len(largest) >= 5 else None

    return center, area, ellipse

def process_video(video_path):
    """Process video and return detections"""
    cap = cv2.VideoCapture(video_path)

    """Compute distortions"""
    with open("calibration_.json", "r") as f:
        calib_data = json.load(f)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_matrix = np.array(calib_data["camera_matrix"])
    dist_coeffs = np.array(calib_data["distortion_coefficients"])

    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs,
                                                           (frame_width, frame_height), 1)
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, np.eye(3, dtype=np.float64),
        new_camera_matrix, (frame_width, frame_height),
        cv2.CV_16SC2
    )

    detections = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
        undistorted = frame

        center, area, ellipse = detect_frisbee(undistorted)
        detections.append({
            'frame': frame_idx,
            'pos_2d': center,
            'velocity_2d': None,
            'acceleration_2d': None,
            'jerk_2d': None,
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
        frame_idx += 1

    cap.release()
    return detections, map1, map2
