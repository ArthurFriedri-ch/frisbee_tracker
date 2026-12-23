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
FRISBEE_ASPECT_RATIO = 7.0  # Standard frisbee: 175mm diameter / 25mm thickness ≈ 7:1
EDGE_TOLERANCE = 0.2  # 20% tolerance for edge detection
MIN_CONTOUR_AREA = 200   # Minimum area for valid detection

# Track which method was actually used for the last detection
LAST_ACTUAL_METHOD = "ellipse"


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


def get_active_color_ranges():
    """Get the currently active color ranges for HSV mask visualization"""
    return ACTIVE_COLOR_RANGES


def get_last_actual_method():
    """Get the last detection method that was actually used"""
    return LAST_ACTUAL_METHOD


def create_color_mask(frame):
    """Create color mask with morphological cleanup"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    
    # Apply all color ranges from the active color setting
    for lower, upper in ACTIVE_COLOR_RANGES:
        mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
    
    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    return mask


def detect_frisbee(frame):
    """Main detection function - returns (center, area, ellipse) for compatibility"""
    method = "ellipse"  # Default method
    
    # Create mask
    mask = create_color_mask(frame)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None
    
    # Get largest contour
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None, None, None
    
    # Calculate center
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None, None, None
    center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    
    if not USE_DUAL_METHOD:
        # Ellipse-only method
        try:
            ellipse = cv2.fitEllipse(largest)
            method = "ellipse"
        except:
            return None, None, None
    else:
        # Dual method: try ellipse first, then edges if needed
        try:
            ellipse = cv2.fitEllipse(largest)
            method = "ellipse"
        except:
            ellipse = None
            method = "ellipse"
        
        # If ellipse method succeeded, check if we should try edge method
        if ellipse:
            _, (w, h), _ = ellipse
            aspect_ratio = max(w, h) / min(w, h)
            
            # Check if aspect ratio is close to frisbee's expected ratio (edge-on view)
            # Standard frisbee: 175mm diameter / 25mm thickness ≈ 7:1
            expected_ratio = FRISBEE_ASPECT_RATIO
            tolerance = expected_ratio * EDGE_TOLERANCE
            
            if abs(aspect_ratio - expected_ratio) <= tolerance:
                # Aspect ratio suggests edge-on view, try edge method
                try:
                    rect = cv2.minAreaRect(largest)
                    (cx, cy), (w_rect, h_rect), angle = rect
                    
                    # Ensure width > height
                    if h_rect > w_rect:
                        w_rect, h_rect = h_rect, w_rect
                        angle += 90
                    
                    # Create ellipse from rectangle
                    ellipse_rect = ((cx, cy), (w_rect, h_rect), angle)
                    
                    # For edge-on frisbees, prefer the edge method as it's more accurate
                    # The edge method gives better shape representation for tilted frisbees
                    ellipse = ellipse_rect
                    method = "edges"
                except Exception as e:
                    # If edge method fails, keep the ellipse result
                    pass
    
    # Track which method was actually used
    global LAST_ACTUAL_METHOD
    LAST_ACTUAL_METHOD = method
    
    # Calculate area from ellipse
    area = None
    if ellipse:
        try:
            _, (width, height), _ = ellipse
            area = int((width * height * np.pi) / 4)
        except:
            area = None
    
    return center, area, ellipse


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
            center, area, ellipse = detect_frisbee(frame)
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
                'area': area,  # Use the area directly from detection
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