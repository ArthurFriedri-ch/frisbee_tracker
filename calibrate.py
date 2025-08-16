#!/usr/bin/env python3
"""
Camera calibration utility for frisbee tracking.

Calibrates camera from a video showing a chessboard pattern.
Generates calibration_.json with camera matrix and distortion coefficients.
"""

import argparse
import json
import os
from datetime import datetime

import cv2
import numpy as np


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Calibrate camera from chessboard video"
    )
    parser.add_argument(
        "video",
        help="Path to calibration video with chessboard"
    )
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Frame sampling interval in seconds (default: 1.0)"
    )
    parser.add_argument(
        "--cols", type=int, default=6,
        help="Inner corners along columns (default: 6)"
    )
    parser.add_argument(
        "--rows", type=int, default=9,
        help="Inner corners along rows (default: 9)"
    )
    parser.add_argument(
        "--square-size", type=float, default=25.0,
        help="Square size in mm (default: 25.0)"
    )
    parser.add_argument(
        "--output", default="calibration_.json",
        help="Output file (default: calibration_.json)"
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Show corner detection preview"
    )
    parser.add_argument(
        "--confirm", action="store_true",
        help="Manually confirm each frame"
    )
    return parser.parse_args()


def create_object_points(cols, rows, square_size):
    """Create 3D object points for chessboard"""
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return objp


def detect_corners(gray, pattern_size):
    """Detect chessboard corners in grayscale image"""
    # Try both detection methods for robustness
    found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    
    if not found:
        # Try sub-pixel method
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, None)
    
    if found and corners is not None:
        # Refine corner positions
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    
    return found, corners


def is_frame_sharp(gray, threshold=50.0):
    """Check if frame is sharp enough using Laplacian variance"""
    return cv2.Laplacian(gray, cv2.CV_64F).var() > threshold


def calibrate_camera_from_video(video_path, args):
    """Main calibration function"""
    print(f"📹 Processing video: {video_path}")
    print(f"🔲 Chessboard: {args.cols}x{args.rows} inner corners")
    print(f"📏 Square size: {args.square_size} mm")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(int(fps * args.interval), 1)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📺 Resolution: {width}x{height}, FPS: {fps:.1f}")
    print(f"⏱️ Sampling every {frame_step} frames ({args.interval}s)")
    
    # Prepare calibration data
    pattern_size = (args.cols, args.rows)
    objp = create_object_points(args.cols, args.rows, args.square_size)
    
    object_points = []  # 3D points
    image_points = []   # 2D points
    
    frame_count = 0
    detected_count = 0
    
    print("\n🔍 Detecting chessboard corners...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Sample frames at specified interval
        if frame_count % frame_step != 0:
            frame_count += 1
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Skip blurry frames
        if not is_frame_sharp(gray):
            frame_count += 1
            continue
        
        # Detect corners
        found, corners = detect_corners(gray, pattern_size)
        
        if found:
            # Manual confirmation if requested
            if args.confirm:
                preview = frame.copy()
                cv2.drawChessboardCorners(preview, pattern_size, corners, found)
                cv2.putText(preview, "Accept? y/n/q", (20, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Confirm Frame", preview)
                
                key = cv2.waitKey(0) & 0xFF
                cv2.destroyAllWindows()
                
                if key == ord('q'):
                    break
                elif key != ord('y'):
                    frame_count += 1
                    continue
            
            # Store points
            object_points.append(objp)
            image_points.append(corners)
            detected_count += 1
            
            print(f"✅ Frame {frame_count}: {detected_count} detections")
            
            # Preview if requested
            if args.preview and not args.confirm:
                preview = frame.copy()
                cv2.drawChessboardCorners(preview, pattern_size, corners, found)
                cv2.imshow("Corner Detection", preview)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    cv2.destroyAllWindows()
                    break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n📊 Detection complete: {detected_count} valid frames")
    
    # Check if we have enough detections
    if detected_count < 10:
        raise RuntimeError(f"Not enough detections ({detected_count}). Need at least 10.")
    
    # Calibrate camera
    print("🔧 Calibrating camera...")
    
    flags = (cv2.CALIB_RATIONAL_MODEL | 
             cv2.CALIB_THIN_PRISM_MODEL | 
             cv2.CALIB_TILTED_MODEL)
    
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, (width, height), None, None, flags=flags
    )
    
    # Calculate reprojection error
    total_error = 0
    for i in range(len(object_points)):
        projected, _ = cv2.projectPoints(
            object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        error = cv2.norm(image_points[i], projected, cv2.NORM_L2) / len(projected)
        total_error += error
    
    mean_error = total_error / len(object_points)
    
    print(f"✅ Calibration complete!")
    print(f"📏 Reprojection error: {mean_error:.3f} pixels")
    print(f"🎯 Quality: {'Excellent' if mean_error < 0.5 else 'Good' if mean_error < 1.0 else 'Acceptable' if mean_error < 2.0 else 'Poor'}")
    
    return {
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": dist_coeffs.tolist(),
        "reprojection_error": float(mean_error),
        "image_size": [width, height],
        "calibration_date": datetime.now().isoformat(),
        "frames_used": detected_count,
        "chessboard_size": [args.cols, args.rows],
        "square_size_mm": args.square_size
    }


def save_calibration(data, output_path):
    """Save calibration data to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"💾 Saved calibration to: {output_path}")


def main():
    """Main entry point"""
    args = parse_arguments()
    
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        return
    
    try:
        # Calibrate camera
        calibration_data = calibrate_camera_from_video(args.video, args)
        
        # Save results
        save_calibration(calibration_data, args.output)
        
        print(f"\n🎉 Camera calibration successful!")
        print(f"📁 Results saved to: {args.output}")
        
    except Exception as e:
        print(f"❌ Calibration failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())