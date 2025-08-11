# Minimal Frisbee Tracker

Simple pink frisbee detection, trimming, and overlay system.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py video.mp4 [trim_mode]
```

### Trim Modes
- `0` - No trimming, use full video
- `1` - Light trimming, keep most action
- `2` - Moderate trimming (default)
- `3` - Heavy trimming, only core action

### Examples
```bash
python main.py video.mp4     # Default (mode 2)
python main.py video.mp4 0   # No trimming
python main.py video.mp4 1   # Light trimming
python main.py video.mp4 3   # Strict trimming
```

## Output
- `trimmed.mp4` - Trimmed video with just the action (if not mode 0)
- `final_output.mp4` - Video with frisbee tracking overlay

## Files
- `detection.py` - Pink frisbee detection
- `trimming.py` - Velocity-based action trimming
- `overlay.py` - Visual overlay creation
- `main.py` - Main pipeline
- `calibration.json` - Camera calibration (included but not used) 