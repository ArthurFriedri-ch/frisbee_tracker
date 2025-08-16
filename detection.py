import json
import cv2
import numpy as np

# HSV color ranges for different frisbee colors
CYAN_RANGES = [
    # Generated from 2000 frisbee rectangle samples
    ([74, 0, 173], [107, 145, 255]),   # Tight range
    ([79, 60, 220], [90, 94, 254]),    # Wider range  
    # Additional ranges for robustness
    ([77, 30, 190], [100, 120, 255]),  # Medium range
    ([82, 40, 200], [95, 100, 250]),   # Core range
]

PINK_RANGES = [
    # Main pink range
    ([140, 40, 40], [170, 255, 255]),
    ([130, 20, 100], [170, 100, 255]),
    ([150, 30, 150], [170, 80, 255]),
    # Shadows and lighting variations
    ([125, 30, 30], [175, 255, 200]),
    ([135, 15, 50], [175, 150, 255]),
    ([145, 25, 80], [180, 255, 255]),
    # Color boundaries (wrapping around hue)
    ([170, 40, 60], [180, 255, 255]),
    ([0, 40, 60], [10, 255, 255]),
]

# Color selection
FRISBEE_COLOR = "cyan"  # Options: "cyan", "pink"
ACTIVE_COLOR_RANGES = CYAN_RANGES

# Detection mode configuration
USE_DUAL_METHOD = True

# Edge-on frisbee thresholds
EDGE_ASPECT_RATIO = 4.0  # Consider edge-on if aspect ratio > 4
MIN_CONTOUR_AREA = 200   # Minimum area for valid detection


def set_detection_method(use_dual=True):
    """Set detection method: dual (True) or ellipse-only (False)"""
    global USE_DUAL_METHOD
    USE_DUAL_METHOD = use_dual
    method_name = "dual method (ellipse + edge)" if use_dual else "ellipse-only"
    print(f"Detection method set to: {method_name}")


def get_detection_method():
    """Get current detection method"""
    return "dual" if USE_DUAL_METHOD else "ellipse"


def set_frisbee_color(color="cyan"):
    """Set frisbee color: 'cyan' or 'pink'"""
    global FRISBEE_COLOR, ACTIVE_COLOR_RANGES
    
    color = color.lower()
    if color == "cyan":
        FRISBEE_COLOR = "cyan"
        ACTIVE_COLOR_RANGES = CYAN_RANGES
        print(f"Frisbee color set to: cyan")
    elif color == "pink":
        FRISBEE_COLOR = "pink"
        ACTIVE_COLOR_RANGES = PINK_RANGES
        print(f"Frisbee color set to: pink")
    else:
        print(f"Warning: Unknown color '{color}'. Available colors: 'cyan', 'pink'")
        print(f"Keeping current color: {FRISBEE_COLOR}")


def get_frisbee_color():
    """Get current frisbee color"""
    return FRISBEE_COLOR


def create_color_mask(frame):
    """Create color mask with morphological cleanup"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    
    # Apply all color ranges
    for lower, upper in CYAN_RANGES:
        mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
    
    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    return mask


def fit_ellipse_adaptive(mask, contour):
    """Fit ellipse with adaptive optimization for flat frisbees"""
    if contour is None or len(contour) < 5:
        return None
    
    # Get convex hull for better coverage
    hull = cv2.convexHull(contour)
    if len(hull) < 5:
        return None
    
    # Initial ellipse fit
    try:
        ellipse = cv2.fitEllipse(hull)
        (cx, cy), (width, height), angle = ellipse
    except:
        return None
    
    # Calculate aspect ratio
    aspect_ratio = max(width, height) / min(width, height)
    
    # If flat frisbee (high aspect ratio), optimize width coverage
    if aspect_ratio > EDGE_ASPECT_RATIO:
        # Use dilated mask to ensure full width
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        
        # Find contours on dilated mask
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if len(largest) >= 5:
                try:
                    # Refit ellipse on dilated contour
                    ellipse_dilated = cv2.fitEllipse(largest)
                    (cx2, cy2), (w2, h2), angle2 = ellipse_dilated
                    
                    # Keep the larger width to ensure full coverage
                    if w2 > width or h2 > height:
                        width = max(width, w2)
                        height = max(height, h2)
                        ellipse = ((cx, cy), (width, height), angle)
                except:
                    pass
    
    return ellipse


def detect_frisbee_simple(frame):
    """Simple unified frisbee detection"""
    # Create mask
    mask = create_color_mask(frame)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, "none"
    
    # Get largest contour
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None, None, "too_small"
    
    # Calculate center
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None, None, "no_moment"
    center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    
    # Fit adaptive ellipse
    ellipse = fit_ellipse_adaptive(mask, largest)
    if ellipse is None:
        return None, None, "fit_failed"
    
    # Determine method based on aspect ratio
    _, (w, h), _ = ellipse
    aspect_ratio = max(w, h) / min(w, h)
    method = "edge" if aspect_ratio > EDGE_ASPECT_RATIO else "contour"
    
    return center, ellipse, method


def detect_frisbee_edge_optimized(frame):
    """Specialized edge-on detection using line scanning"""
    mask = create_color_mask(frame)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, "none"
    
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None, None, "too_small"
    
    # Get bounding rectangle for initial estimate
    rect = cv2.minAreaRect(largest)
    (cx, cy), (w, h), angle = rect
    
    # Ensure width > height
    if h > w:
        w, h = h, w
        angle += 90
    
    # Create ellipse from rectangle (good for edge-on)
    ellipse = ((cx, cy), (w, h), angle)
    
    return (int(cx), int(cy)), ellipse, "edge_scan"


def detect_frisbee(frame):
    """Main detection function"""
    if not USE_DUAL_METHOD:
        # Simple ellipse-only method
        return detect_frisbee_simple(frame)
    
    # Try simple detection first
    center, ellipse, method = detect_frisbee_simple(frame)
    
    # If detected as edge-on, try specialized method
    if center and ellipse and method == "edge":
        center_e, ellipse_e, method_e = detect_frisbee_edge_optimized(frame)
        if center_e and ellipse_e:
            # Use edge method if it gives larger width
            _, (w1, h1), _ = ellipse
            _, (w2, h2), _ = ellipse_e
            if max(w2, h2) > max(w1, h1):
                return center_e, ellipse_e, "edge_optimized"
    
    return center, ellipse, method


def detect_frisbee_legacy(frame):
    """Legacy function for compatibility"""
    center, ellipse, method = detect_frisbee(frame)
    return center, ellipse


def process_video(video_path, detections_output="detections.json", sample_rate=1):
    """Process video and detect frisbee in each frame"""
    import os
    
    # Load calibration
    K = np.array([[1440, 0, 720], [0, 1440, 960], [0, 0, 1]])
    dist_coeffs = np.zeros(5)
    map1, map2 = None, None
    
    calibration_path = 'calibration_.json'
    if os.path.exists(calibration_path):
        with open(calibration_path, 'r') as f:
            calib = json.load(f)
            K = np.array(calib['camera_matrix'])
            dist_coeffs = np.array(calib['distortion_coefficients'])
            
            # Generate undistortion maps
            h, w = 1920, 1440  # Video dimensions
            optimal_K, roi = cv2.getOptimalNewCameraMatrix(K, dist_coeffs, (w, h), alpha=0.0)
            map1, map2 = cv2.initUndistortRectifyMap(K, dist_coeffs, None, optimal_K, (w, h), cv2.CV_16SC2)
    
    # Video setup
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    detections = []
    frame_idx = 0
    
    while frame_idx < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % sample_rate == 0:
            center, ellipse = detect_frisbee_legacy(frame)
            detections.append({
                'frame': frame_idx,
                'pos_2d': center,
                'ellipse': ellipse,
                'diameter_image': ellipse[1][0] if ellipse else None,
                'stable': False,  # Will be computed in analysis
                'pos_3d': None,   # Will be computed in analysis
                'velocity_2d': None,
                'acceleration_2d': None,
                'jerk_2d': None,
                'velocity': None,
                'acceleration': None,
                'force': None,
                'airborne': False,
                'prediction': None,
                'area': ellipse[1][0] * ellipse[1][1] * np.pi / 4 if ellipse else None,
            })
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{total_frames} frames")
    
    cap.release()
    
    # Save detections
    with open(detections_output, 'w') as f:
        json.dump(detections, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x)
    
    print(f"Saved {len(detections)} detections to {detections_output}")
    return detections, map1, map2


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python detection.py <video_path> [sample_rate]")
        sys.exit(1)
    
    video_path = sys.argv[1]
    sample_rate = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    process_video(video_path, sample_rate=sample_rate)