
import sys
import os

import numpy as np

from analysis import analyse_trajectory
from detection import process_video, set_detection_method, get_detection_method, set_frisbee_color
# Trimming removed - processing full video
from overlay import create_overlay_video

frisbee_diameter = 0.25 # m
# Camera pitched down 16.5 degrees
camera_angle = 16.5 # deg
focal_length = 24 # mm
fPixels = (6.8 * 3840) / 9.8
mass = 0.130 # kg

airborne_threshold = 20
framerate = 30

synthetic_k = np.array([[fPixels, 0, 1920], [0, fPixels, 1440], [0, 0, 1]])

def main(video_path, detection_method="dual", frisbee_color="cyan"):
    """Process video through complete pipeline
    
    Args:
        video_path: Path to video file
        detection_method: "dual" for dual method, "ellipse" for ellipse-only
        frisbee_color: "cyan" or "pink"
    """
    
    # Set detection method and frisbee color
    use_dual = detection_method.lower() in ["dual", "d", "both"]
    set_detection_method(use_dual)
    set_frisbee_color(frisbee_color)
    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        return
    
    print(f"Processing: {video_path}")
    
    print("Detecting frisbee...")
    detections, map1, map2 = process_video(video_path)
    detected = sum(1 for d in detections if d['pos_2d'] is not None)
    print(f"Detected in {detected}/{len(detections)} frames")

    print("Analysing path...")
    analyse_trajectory(detections, framerate, mass, airborne_threshold, frisbee_diameter, camera_angle, synthetic_k)
    
    # Calculate duration
    duration = len(detections) / framerate
    print(f"Duration: {duration:.2f} seconds")
    
    # Create overlay for full video
    print("🎬 Creating overlay...")
    overlay_path = "final_output.mp4"
    create_overlay_video(video_path, overlay_path, detections, map1, map2, synthetic_k, camera_angle, airborne_threshold)
    print(f"Output: {overlay_path}")
    
    print("\nDone!")

def show_help():
    """Show usage information"""
    print("Minimal Frisbee Tracker")
    print("Usage: python main.py video.mp4 [detection_method] [frisbee_color]")
    print()
    print("Detection methods:")
    print("  dual    - Dual method: improved ellipse + edge detection (default)")
    print("  ellipse - Ellipse-only: improved contour fitting only")
    print()
    print("Frisbee colors:")
    print("  cyan - Cyan/turquoise frisbee (default)")
    print("  pink - Pink/magenta frisbee")
    print()
    print("Examples:")
    print("  python main.py video.mp4                # Default (dual, cyan)")
    print("  python main.py video.mp4 ellipse        # Ellipse-only, cyan")
    print("  python main.py video.mp4 dual cyan      # Dual method, cyan frisbee")
    print("  python main.py video.mp4 dual pink      # Dual method, pink frisbee")
    print("  python main.py video.mp4 ellipse pink   # Ellipse-only, pink frisbee")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        show_help()
    elif len(sys.argv) == 2:
        # Just video path
        main(sys.argv[1])
    elif len(sys.argv) == 3:
        # video + detection_method OR video + color
        arg2 = sys.argv[2]
        if arg2.lower() in ["dual", "ellipse", "d", "e"]:
            # Detection method specified
            main(sys.argv[1], detection_method=arg2)
        elif arg2.lower() in ["cyan", "pink"]:
            # Color specified
            main(sys.argv[1], frisbee_color=arg2)
        else:
            print(f"Error: '{arg2}' is not a valid detection method or color.")
            show_help()
    elif len(sys.argv) == 4:
        # video + detection_method + color
        arg2, arg3 = sys.argv[2], sys.argv[3]
        if arg2.lower() in ["dual", "ellipse", "d", "e"] and arg3.lower() in ["cyan", "pink"]:
            main(sys.argv[1], detection_method=arg2, frisbee_color=arg3)
        else:
            print(f"Error: Expected detection_method + color. Got '{arg2}' + '{arg3}'.")
            show_help()
    else:
        print(f"Error: Too many arguments ({len(sys.argv)-1} provided, expected 1-3).")
        show_help() 