
import cv2
import numpy as np

def find_action(detections, fps=30, mode=2):
    """Find action sequence with different strictness levels
    
    Args:
        detections: List of detection dictionaries
        fps: Frames per second
        mode: 0=none, 1=loose, 2=balanced, 3=strict
    """
    if mode == 0:  # none
        return 0, len(detections) - 1
    
    # Get positions
    positions = [(d['frame'], d['pos_2d']) for d in detections if d['pos_2d'] is not None]
    if len(positions) < 10:
        return 0, len(detections) - 1
    
    # Calculate velocities
    velocities = []
    for i in range(1, len(positions)):
        frame_diff = positions[i][0] - positions[i-1][0]
        if frame_diff > 0:
            dist = np.sqrt((positions[i][1][0] - positions[i-1][1][0])**2 + 
                          (positions[i][1][1] - positions[i-1][1][1])**2)
            vel = dist * fps / frame_diff
            velocities.append((positions[i][0], vel))
    
    if not velocities:
        return 0, len(detections) - 1
    
    # Set parameters based on mode
    vel_values = [v[1] for v in velocities]
    mean_vel = np.mean(vel_values)
    std_vel = np.std(vel_values)
    peak_vel = max(vel_values)
    
    if mode == 1:  # loose
        # Very permissive - catch almost everything
        start_threshold = mean_vel + 0.1 * std_vel
        end_threshold = peak_vel * 0.1
        start_buffer = 20
        end_buffer = 15
    elif mode == 2:  # balanced
        # Moderate trimming
        start_threshold = mean_vel + 0.3 * std_vel
        end_threshold = peak_vel * 0.2
        start_buffer = 10
        end_buffer = 5
    elif mode == 3:  # strict
        # Very tight trimming
        start_threshold = mean_vel + 0.8 * std_vel
        end_threshold = peak_vel * 0.3
        start_buffer = 3
        end_buffer = 2
    
    # Find start
    start = 0
    for frame, vel in velocities:
        if vel > start_threshold:
            start = max(0, frame - start_buffer)
            break
    
    # Find end (last high velocity)
    end = len(detections) - 1
    for frame, vel in velocities:
        if vel > end_threshold:
            end = min(len(detections) - 1, frame + end_buffer)
    
    return start, end

def trim_video(input_path, output_path, start_frame, end_frame):
    """Trim video from start to end frame"""
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    for i in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
    
    cap.release()
    out.release()
    
    return (end_frame - start_frame + 1) / fps  # Duration in seconds 