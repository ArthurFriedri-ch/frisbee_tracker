# Frisbee Tracker

Advanced frisbee detection and tracking system with dual detection algorithms and multi-color support.

## Features

- **Dual Detection Algorithm**: Combines ellipse fitting and edge detection for robust tracking
- **Multi-Color Support**: Detects both cyan and pink frisbees
- **Camera Calibration**: Uses advanced calibration with distortion correction
- **3D Analysis**: Projects 2D detections to 3D space with physics analysis
- **Video Overlay**: Creates tracking visualization with detection overlays

## Setup

```bash
pip install opencv-python numpy
```

## Usage

```bash
python main.py video.mp4 [detection_method] [frisbee_color]
```

### Detection Methods
- `dual` - Dual method: ellipse fitting + edge detection (default)
- `ellipse` - Ellipse-only: improved contour fitting

### Frisbee Colors  
- `cyan` - Cyan/turquoise frisbee (default)
- `pink` - Pink/magenta frisbee

### Examples
```bash
python main.py video.mp4                # Default (dual method, cyan frisbee)
python main.py video.mp4 ellipse        # Ellipse-only detection, cyan frisbee
python main.py video.mp4 dual cyan      # Dual method, cyan frisbee
python main.py video.mp4 dual pink      # Dual method, pink frisbee
python main.py video.mp4 ellipse pink   # Ellipse-only detection, pink frisbee
```

## Output

- `detections.json` - Frame-by-frame detection data with 2D/3D positions
- `final_output.mp4` - Video with frisbee tracking overlay and trajectory visualization

## Pipeline

1. **Detection**: Detects frisbee in each frame using color masking and shape fitting
2. **Analysis**: Computes 2D/3D positions, velocities, accelerations, and physics
3. **Overlay**: Creates visualization with detection boxes, trajectories, and analysis data

## Files

- `main.py` - Main pipeline orchestrator
- `detection.py` - Frisbee detection with dual algorithm support
- `analysis.py` - 2D/3D trajectory analysis and physics computation
- `overlay.py` - Video overlay creation with tracking visualization
- `calibrate.py` - Camera calibration utility
- `calibration_.json` - Camera calibration parameters (intrinsics + distortion)

## Camera Calibration

For best results, calibrate your camera:

```bash
python calibrate.py video_with_checkerboard.mov
```

This generates `calibration_.json` with camera matrix and distortion coefficients for accurate undistortion and 3D projection.

## Algorithm Details

### Dual Detection Method
- **Ellipse Method**: Fits ellipses to color-masked contours (good for face-on views)
- **Edge Method**: Uses geometric measurements for flat/edge-on frisbees (aspect ratio > 4:1)
- **Adaptive Selection**: Automatically switches based on frisbee orientation

### Color Detection
- **Enhanced HSV Masking**: Multiple ranges handle shadows and lighting variations
- **Morphological Cleanup**: Removes noise and fills gaps in color masks
- **Robust Contour Analysis**: Validates detections using area and shape constraints