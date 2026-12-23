#!/usr/bin/env python3
"""
Frisbee Tracker - Main Application
Combined realtime webcam and offline video processing
"""

import json
import sys
import os
import cv2
import numpy as np
import signal

from analysis import analyse_trajectory
from detection import detect_frisbee, set_frisbee_color, set_detection_method, get_frisbee_color, get_detection_method, get_active_color_ranges
from overlay import render_overlay
from transformations import init_camera

mass = 0.130  # kg
airborne_threshold = 20
framerate = 30

# Global flags
shutdown_requested = False
show_hsv_mask = False  # Toggle for HSV mask view mode

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully"""
    global shutdown_requested
    print(f"\n🛑 Shutdown signal received ({signum})")
    shutdown_requested = True

# Register signal handlers
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def run_color_picker(webcam_id):
    """Run the color picker tool and return the selected color ranges"""
    print(f"🎨 Starting color picker for webcam {webcam_id}...")
    print("📋 Instructions:")
    print("  - Draw rectangles on the frisbee to sample colors")
    print("  - Press 'g' to generate HSV ranges")
    print("  - Press 'e' to export and use the ranges")
    print("  - Press 'q' to quit without saving")
    print()
    
    try:
        # Import and run color picker
        from color_picker import RectangleColorPicker
        picker = RectangleColorPicker(webcam_id)
        picker.run()
        
        # Check if any color files were created
        import glob
        color_files = glob.glob("frisbee_colors_*.json")
        
        if color_files:
            # Use the most recent file
            latest_file = max(color_files, key=os.path.getmtime)
            print(f"✅ Color picker completed successfully!")
            print(f"📊 Exported ranges to: {latest_file}")
            return True
        else:
            print("❌ No color ranges were exported")
            return False
            
    except Exception as e:
        print(f"❌ Error running color picker: {e}")
        return False


def create_hsv_mask_display(frame, color_ranges):
    """Create a visualization of the HSV mask for debugging"""
    if color_ranges is None or len(color_ranges) == 0:
        return frame.copy()
    
    # Convert frame to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Create combined mask from all ranges
    combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    
    for lower_hsv, upper_hsv in color_ranges:
        mask = cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))
        combined_mask = cv2.bitwise_or(combined_mask, mask)
    
    # Apply morphological operations to clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    
    # Create colored mask display
    mask_display = np.zeros_like(frame)
    mask_display[combined_mask > 0] = [0, 255, 0]  # Green for detected areas
    
    # Blend with original frame
    alpha = 0.7
    result = cv2.addWeighted(frame, 1 - alpha, mask_display, alpha, 0)
    
    # Add mask info text
    cv2.putText(result, "HSV MASK VIEW", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(result, f"Ranges: {len(color_ranges)}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    return result

def auto_load_colors(webcam_id):
    """Automatically load the most recent color calibration for a webcam"""
    import glob
    import json
    
    # Look for color files for this webcam
    pattern = f"frisbee_colors_{webcam_id}_*.json"
    color_files = glob.glob(pattern)
    
    if not color_files:
        print(f"❌ No color calibration files found for webcam {webcam_id}")
        print("💡 Run calibration first: python main.py {webcam_id} --calibrate")
        return False
    
    # Sort by modification time (newest first)
    color_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    latest_file = color_files[0]
    
    try:
        with open(latest_file, 'r') as f:
            color_data = json.load(f)
        
        # Extract the recommended ranges
        recommended_ranges = color_data.get('color_ranges', {}).get('recommended_ranges', [])
        
        if recommended_ranges:
            # Use the first recommended range
            best_range = recommended_ranges[0]
            lower_hsv = best_range[0]
            upper_hsv = best_range[1]
            
            # Calculate range width for info
            h_range = upper_hsv[0] - lower_hsv[0]
            s_range = upper_hsv[1] - lower_hsv[1]
            v_range = upper_hsv[2] - lower_hsv[2]
            print(f"✅ Selected range: H:{h_range}, S:{s_range}, V:{v_range}")
            
            print(f"🎨 Auto-loaded color ranges from: {latest_file}")
            print(f"📊 HSV Range: {lower_hsv} to {upper_hsv}")
            
            # Update the detection module with calibrated ranges
            from detection import set_custom_color_ranges
            set_custom_color_ranges(lower_hsv, upper_hsv)
            
            return True
        else:
            print(f"❌ No valid color ranges found in {latest_file}")
            return False
            
    except Exception as e:
        print(f"❌ Error loading color ranges: {e}")
        return False


def reset(detections):
    detections.clear()
    print("🔄 Session reset")


def update_statistics(detections):
    print("📊 Updating flight statistics...")
    airborne_frames = [d for d in detections if d.get('airborne', False)]
    if airborne_frames:
        print(f"✈️ Flight detected: {len(airborne_frames)} airborne frames")
    else:
        print("📍 No flight detected in this session")


def init_video(video_path):
    """Initialize video capture (webcam or file)"""
    # Convert to int if it's a webcam ID
    try:
        webcam_id = int(video_path)
        cap = cv2.VideoCapture(webcam_id)
        print(f"🎥 Initialized webcam {webcam_id}")
        is_webcam = True
    except ValueError:
        cap = cv2.VideoCapture(video_path)
        print(f"📹 Initialized video file: {video_path}")
        is_webcam = False
    
    if not cap.isOpened():
        print(f"❌ Could not open video source: {video_path}")
        return None, None, None, is_webcam
    
    with open("calibration_.json", "r") as f:
        calib_data = json.load(f)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_matrix = np.array(calib_data["camera_matrix"])
    dist_coeffs = np.array(calib_data["distortion_coefficients"])
    
    if is_webcam:
        init_camera(camera_matrix)
    
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs,
                                                           (frame_width, frame_height), 1)
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, np.eye(3, dtype=np.float64),
        new_camera_matrix, (frame_width, frame_height),
        cv2.CV_16SC2
    )
    
    return cap, map1, map2, is_webcam


def process_video_file(video_path, output_path, detection_method="dual", frisbee_color="cyan"):
    """Process a video file and create output with detections"""
    
    # Set detection parameters
    set_detection_method(detection_method)
    set_frisbee_color(frisbee_color)
    
    print(f"🎬 Processing video: {video_path}")
    print(f"🔧 Detection method: {get_detection_method()}")
    print(f"🎨 Frisbee color: {frisbee_color}")
    
    cap, map1, map2, is_webcam = init_video(video_path)
    if cap is None:
        return
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📊 Video info: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"❌ Could not create output video: {output_path}")
        cap.release()
        return
    
    # Process frames
    detections = []
    trajectory = []
    frame_idx = 0
    
    print("🔄 Processing frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Show progress
        if frame_idx % 30 == 0:  # Every 30 frames
            progress = (frame_idx / total_frames) * 100
            print(f"📹 Frame {frame_idx}/{total_frames} ({progress:.1f}%)")
        
        # Apply undistortion
        undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
        
        # Detect frisbee
        center, area, ellipse = detect_frisbee(undistorted)
        
        # Store detection data
        detection = {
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
        }
        
        detections.append(detection)
        
        # Ensure trajectory array has same length as detections
        if center is not None:
            trajectory.append(center)
        else:
            # Add None for frames without detection to maintain array alignment
            trajectory.append(None)
        
        # Render overlay - pass the full detections array and trajectory
        output_frame = render_overlay(undistorted, detections, airborne_threshold, frame_idx, trajectory)
        
        # Write frame
        out.write(output_frame)
        
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print(f"✅ Processed {len(detections)} frames")
    
    # Analyze trajectory
    if len(detections) > 5:
        print("📊 Analyzing trajectory...")
        try:
            analyse_trajectory(detections, fps, mass, airborne_threshold, 0.25, 16.5, np.eye(3))
            print("✅ Trajectory analysis completed")
        except Exception as e:
            print(f"⚠️ Trajectory analysis failed: {e}")
    
    # Print summary
    valid_detections = [d for d in detections if d['pos_2d'] is not None]
    print(f"\n📊 SUMMARY:")
    print(f"   Total frames: {len(detections)}")
    print(f"   Detections: {len(valid_detections)}")
    print(f"   Detection rate: {(len(valid_detections)/len(detections)*100):.1f}%")
    
    if valid_detections:
        airborne_frames = [d for d in detections if d.get('airborne', False)]
        print(f"   Airborne frames: {len(airborne_frames)}")
    
    print(f"   Output: {output_path}")


def process_realtime(webcam_id, detection_method="dual", frisbee_color="cyan"):
    """Process realtime webcam feed"""
    global show_hsv_mask
    
    # Set detection parameters
    set_detection_method(detection_method)
    set_frisbee_color(frisbee_color)
    
    print(f"Detection method set to: {get_detection_method()}")
    print(f"Frisbee color set to: {frisbee_color}")
    
    cap, map1, map2, is_webcam = init_video(webcam_id)
    if cap is None:
        return
        
    detections = []
    trajectory = []
    frame_idx = 0
    
    while True:
        # Check for shutdown request
        if shutdown_requested:
            print("🛑 Shutdown requested, exiting gracefully...")
            break
            
        ret, frame = cap.read()
        if not ret:
            break
            
        # Linearization
        undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
        
        # Per-frame Frisbee detection
        center, area, ellipse = detect_frisbee(undistorted)
        
        detection = {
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
        }
        
        detections.append(detection)
        
        # Ensure trajectory array has same length as detections
        if center is not None:
            trajectory.append(center)
        else:
            # Add None for frames without detection to maintain array alignment
            trajectory.append(None)
        
        # Interpret all detections up to now
        if len(detections) > 5:
            try:
                analyse_trajectory(detections, framerate, mass, airborne_threshold, 0.25, 16.5, np.eye(3))
            except:
                pass  # Skip analysis if not enough valid data
                
        # Render data
        output_frame = render_overlay(undistorted, [detection], airborne_threshold, frame_idx, trajectory)
        
        # Apply HSV mask view if enabled
        if show_hsv_mask:
            color_ranges = get_active_color_ranges()
            output_frame = create_hsv_mask_display(output_frame, color_ranges)
        
        # Add control instructions to the output frame
        height, width = output_frame.shape[:2]
        
        # Add semi-transparent background for controls
        overlay = output_frame.copy()
        cv2.rectangle(overlay, (width - 300, 10), (width - 10, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, output_frame, 0.3, 0, output_frame)
        
        # Add controls text
        cv2.putText(output_frame, "CONTROLS:", (width - 290, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(output_frame, "q - Quit", (width - 290, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(output_frame, "r - Reset", (width - 290, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(output_frame, "m - Toggle method", (width - 290, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(output_frame, "h - Toggle HSV mask", (width - 290, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Realtime Frisbee Tracker', output_frame)
        
        # Handle key presses with expanded functionality
        key = cv2.waitKey(10) & 0xFF
        
        if key == ord('q'):  # Quit
            break
        elif key == ord('r'):  # Reset everything
            reset(detections)
            trajectory.clear()
            print("🔄 Reset - cleared all data")
        elif key == ord('m'):  # Toggle detection method
            current_method = get_detection_method()
            new_method = "ellipse" if current_method == "dual" else "dual"
            set_detection_method(new_method)
            print(f"🔧 Switched to {get_detection_method()} method")
        elif key == ord('h'):  # Toggle HSV mask view
            show_hsv_mask = not show_hsv_mask
            print(f"🎭 HSV mask view: {'ON' if show_hsv_mask else 'OFF'}")
        # Frisbee flight has ended, update statistics
        elif len(detections) >= 2 and detections[-2]["airborne"] == True and detections[-1]["airborne"] == False:
            update_statistics(detections)
            
        frame_idx += 1
        
    # Teardown
    print("🔄 Shutting down gracefully...")
    try:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # Give OpenCV time to close windows
        print("✅ Cleanup completed")
    except Exception as e:
        print(f"⚠️ Warning during cleanup: {e}")


def show_help():
    """Show usage information"""
    print("🎯 FRISBEE TRACKER - MAIN APPLICATION")
    print("======================================")
    print()
    print("🔴 REALTIME WEBCAM MODE:")
    print("  python main.py 0                # Webcam with default settings")
    print("  python main.py 0 dual cyan      # Webcam, dual method, cyan frisbee")
    print("  python main.py 1 ellipse pink   # Webcam 1, ellipse-only, pink")
    print()
    print("📁 VIDEO FILE PROCESSING:")
    print("  python main.py video.mp4        # Process video with defaults")
    print("  python main.py video.mp4 --output result.mp4")
    print("  python main.py video.mp4 --method dual --color cyan")
    print()
    print("🎨 COLOR CALIBRATION:")
    print("  python main.py 0 --calibrate        # Run color picker for webcam 0")
    print("  python main.py 1 --calibrate        # Run color picker for webcam 1")
    print("  python main.py 0 --auto-load-colors # Auto-load latest calibration")
    print()
    print("⚙️  DETECTION OPTIONS:")
    print("  dual    - Dual method: ellipse + edge detection")
    print("  ellipse - Ellipse-only detection")
    print("  cyan    - Cyan/turquoise frisbee")
    print("  pink    - Pink/magenta frisbee")
    print()
    print("💡 EXAMPLES:")
    print("  # For webcam/live tracking:")
    print("  python main.py 0")
    print()
    print("  # For video file processing:")
    print("  python main.py your_video.mp4")
    print()
    print("  # For color calibration:")
    print("  python main.py 0 --calibrate")


def main():
    """Main function that routes to appropriate processing mode"""
    if len(sys.argv) < 2:
        show_help()
        return
    
    first_arg = sys.argv[1]
    
    # Check for special flags first
    if first_arg in ["--help", "-h", "help"]:
        show_help()
        return
    
    # Check if it's a webcam ID (realtime mode)
    if first_arg in ["0", "1", "2", "-1"]:
        webcam_id = first_arg
        remaining_args = sys.argv[2:] if len(sys.argv) > 2 else []
        
        # Check for calibration flags
        if "--calibrate" in remaining_args:
            if run_color_picker(webcam_id):
                print(f"\n🎯 Color calibration completed for webcam {webcam_id}!")
                print("💡 You can now run realtime tracking with the calibrated colors:")
                print(f"   python main.py {webcam_id} dual cyan")
            else:
                print(f"\n❌ Color calibration failed for webcam {webcam_id}")
            return
        elif "--auto-load-colors" in remaining_args:
            if auto_load_colors(webcam_id):
                print(f"\n🎯 Auto-loaded colors for webcam {webcam_id}!")
                print("💡 Starting realtime tracking with calibrated colors...")
                process_realtime(webcam_id, "dual", "custom")
            else:
                print(f"\n❌ Failed to auto-load colors for webcam {webcam_id}")
                print("💡 Run calibration first: python main.py {webcam_id} --calibrate")
            return
        
        # Extract detection method and color from remaining args
        detection_method = "dual"
        frisbee_color = "cyan"
        
        for arg in remaining_args:
            if arg in ["dual", "ellipse", "d", "e"]:
                detection_method = arg
            elif arg in ["cyan", "pink"]:
                frisbee_color = arg
        
        # Start realtime processing
        process_realtime(webcam_id, detection_method, frisbee_color)
        return
    
    # Check if it's a video file (offline mode)
    if os.path.exists(first_arg) and first_arg.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.mpg', '.mpeg')):
        video_path = first_arg
        remaining_args = sys.argv[2:]
        
        # Parse additional arguments
        output_path = None
        detection_method = "dual"
        frisbee_color = "cyan"
        
        # Simple argument parsing
        for i, arg in enumerate(remaining_args):
            if arg == "--output" and i + 1 < len(remaining_args):
                output_path = remaining_args[i + 1]
            elif arg == "--method" and i + 1 < len(remaining_args):
                detection_method = remaining_args[i + 1]
            elif arg == "--color" and i + 1 < len(remaining_args):
                frisbee_color = remaining_args[i + 1]
        
        # Generate output filename if not specified
        if not output_path:
            name, ext = os.path.splitext(video_path)
            output_path = f"{name}_processed{ext}"
        
        # Start offline processing
        process_video_file(video_path, output_path, detection_method, frisbee_color)
        return
    
    # If we get here, it's not recognized
    print(f"❌ Unrecognized input: {first_arg}")
    print()
    print("💡 For webcam/live processing:")
    print("   python main.py 0")
    print()
    print("💡 For video file processing:")
    print("   python main.py video.mp4")
    print()
    print("💡 For help:")
    print("   python main.py --help")


if __name__ == "__main__":
    main()


