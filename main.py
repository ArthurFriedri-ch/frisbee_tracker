
import sys
import os

import numpy as np

from analysis import analyse_trajectory
from detection import process_video
from trimming import find_action, trim_video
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

def main(video_path, trim_mode=2):
    """Process video through complete pipeline
    
    Args:
        video_path: Path to video file
        trim_mode: 0=none, 1=loose, 2=balanced, 3=strict
    """
    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        return
    
    mode_names = {0: "none", 1: "loose", 2: "balanced", 3: "strict"}
    print(f"Processing: {video_path}")
    print(f"Trim mode: {trim_mode} ({mode_names[trim_mode]})")
    
    print("Detecting frisbee...")
    detections, map1, map2 = process_video(video_path)
    detected = sum(1 for d in detections if d['pos_2d'])
    print(f"Detected in {detected}/{len(detections)} frames")

    print("Analysing path...")
    analyse_trajectory(detections, framerate, mass, airborne_threshold, frisbee_diameter, camera_angle, synthetic_k)
    
    # Step 2: Find action and trim
    print("Finding action sequence...")
    start, end = find_action(detections, mode=trim_mode)
    
    if trim_mode == 0:  # none
        print("No trimming - using full video")
        trimmed_path = video_path  # Use original video
        duration = len(detections) / 30  # Assume 30fps
        trimmed_detections = detections
    else:
        print(f"Action: frames {start}-{end}")
        trimmed_path = "trimmed.mp4"
        duration = trim_video(video_path, trimmed_path, start, end)
        trimmed_detections = detections[start:end+1]
    
    print(f"Duration: {duration:.2f} seconds")
    
    # Step 3: Create overlay
    print("🎬 Creating overlay...")
    overlay_path = "final_output.mp4"
    create_overlay_video(trimmed_path, overlay_path, trimmed_detections, map1, map2, synthetic_k, camera_angle, airborne_threshold)
    print(f"Output: {overlay_path}")
    
    print("\nDone!")

def show_help():
    """Show usage information"""
    print("Minimal Frisbee Tracker")
    print("Usage: python main.py video.mp4 [trim_mode]")
    print()
    print("Trim modes:")
    print("  0 - No trimming, use full video")
    print("  1 - Light trimming, keep most action")
    print("  2 - Moderate trimming (default)")
    print("  3 - Heavy trimming, only core action")
    print()
    print("Examples:")
    print("  python main.py video.mp4     # Default (mode 2)")
    print("  python main.py video.mp4 0   # No trimming")
    print("  python main.py video.mp4 3   # Strict trimming")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        show_help()
    elif len(sys.argv) == 2:
        main(sys.argv[1])
    elif len(sys.argv) == 3:
        try:
            trim_mode = int(sys.argv[2])
            if trim_mode in [0, 1, 2, 3]:
                main(sys.argv[1], trim_mode)
            else:
                print(f"Error: Invalid trim mode '{trim_mode}'. Use 0-3.")
                show_help()
        except ValueError:
            print(f"Error: Trim mode must be a number 0-3")
            show_help()
    else:
        show_help() 