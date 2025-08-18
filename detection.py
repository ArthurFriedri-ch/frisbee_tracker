import json

import cv2
import numpy as np
from vtkmodules.util.colors import cyan_white

# Fixed HSV ranges for pink frisbee
PINK_RANGES = [
    ([140, 40, 40], [170, 255, 255]),
    ([130, 20, 100], [170, 100, 255]),
    ([150, 30, 150], [170, 80, 255])
]

PINK_RANGES_2 = [
    ([140, 40, 40], [179, 255, 255]),
    ([130, 20, 100], [179, 100, 255]),
    ([150, 30, 150], [179, 80, 255])
]

CYAN_RANGES = [
    ([74, 0, 173], [107, 145, 255]),   # Tight range
    ([79, 60, 220], [90, 94, 254]),    # Wider range
    ([77, 30, 190], [100, 120, 255]),  # Medium range
    ([82, 40, 200], [95, 100, 250]),   # Core range
]

def detect_frisbee(frame):
    """Detect pink frisbee in frame, return center and area"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create mask for pink
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in PINK_RANGES_2:
        mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))

    # Clean mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cv2.imshow('mask', mask)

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
