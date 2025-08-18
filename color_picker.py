#!/usr/bin/env python3
"""
Interactive Color Picker for Frisbee Detection
Draw rectangles on frisbee to sample colors and generate optimal HSV ranges
"""

import cv2
import numpy as np
import json
import time
import os
import signal
from datetime import datetime

# Global flag for graceful shutdown
shutdown_requested = False

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully"""
    global shutdown_requested
    print(f"\n🛑 Shutdown signal received ({signum})")
    shutdown_requested = True

# Register signal handlers
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

class RectangleColorPicker:
    def __init__(self, video_path, start_frame=0):
        self.video_path = video_path
        self.start_frame = start_frame
        self.frame = None
        self.hsv_frame = None
        self.current_frame_num = start_frame
        
        # Rectangle drawing state
        self.drawing = False
        self.start_point = None
        self.end_point = None
        
        # Sampled colors
        self.hsv_samples = []
        
        # Open video or webcam
        try:
            webcam_id = int(video_path)
            self.cap = cv2.VideoCapture(webcam_id)
            print(f"🎥 Using webcam {webcam_id}")
            self.is_webcam = True
        except ValueError:
            self.cap = cv2.VideoCapture(video_path)
            self.is_webcam = False
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video/webcam: {video_path}")
        
        if self.is_webcam:
            # For webcam, set reasonable defaults
            self.total_frames = 999999  # Infinite for webcam
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            print(f"📹 Webcam: {video_path}")
            print(f"📊 Live feed @ {self.fps:.1f} FPS")
        else:
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            print(f"📹 Video: {video_path}")
            print(f"📊 {self.total_frames} frames, {self.fps:.1f} FPS")
        print("\n🎯 INSTRUCTIONS:")
        print("1. DRAG to draw TINY rectangle (10x10 pixels) on PURE frisbee color")
        print("2. Draw 8-15 tiny rectangles ONLY on solid frisbee areas")
        print("3. AVOID: shadows, highlights, edges, background, reflections")
        print("4. Press 'n' for next frame, 'b' for previous")
        print("5. Press 'g' to generate optimal HSV ranges")
        print("6. Press 'e' to export ranges to file")
        print("7. Press 'c' to clear all samples")
        print("8. Press 'r' to clear current rectangle")
        print("9. Press 'q' to quit")
        print("\n💡 TIP: TINY rectangles = ULTRA-TIGHT ranges = NO NOISE!")
        print("🎯 GOAL: H≤5, S≤15, V≤30 for perfect detection!")
        
        # Jump to start frame (only for video files)
        if not self.is_webcam:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        
        ret, self.frame = self.cap.read()
        if ret:
            self.hsv_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
        else:
            raise RuntimeError("Cannot read initial frame from webcam")
    
    def mouse_callback(self, event, x, y, flags, param):
        if self.frame is None:
            return
        
        # Convert display coordinates back to original frame coordinates
        height, width = self.frame.shape[:2]
        scale_factor = 1.0
        if width > 1280:
            scale_factor = 1280 / width
        
        # Scale mouse coordinates back to original frame size
        orig_x = int(x / scale_factor)
        orig_y = int(y / scale_factor)
        
        # Clamp to frame bounds
        orig_x = max(0, min(width-1, orig_x))
        orig_y = max(0, min(height-1, orig_y))
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Start drawing rectangle
            self.drawing = True
            self.start_point = (orig_x, orig_y)
            self.end_point = (orig_x, orig_y)
            print(f"🎯 Start drawing at ({orig_x}, {orig_y})")
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                # Update end point while drawing
                self.end_point = (orig_x, orig_y)
                self.update_display()
                
        elif event == cv2.EVENT_LBUTTONUP:
            # Finish drawing and sample colors
            self.drawing = False
            self.end_point = (orig_x, orig_y)
            print(f"🎯 End drawing at ({orig_x}, {orig_y})")
            
            if self.start_point and self.end_point:
                self.sample_rectangle_colors()
            
            self.update_display()
    
    def sample_rectangle_colors(self):
        if not self.start_point or not self.end_point:
            return
        
        # Get rectangle bounds
        x1, y1 = self.start_point
        x2, y2 = self.end_point
        
        # Ensure we have top-left and bottom-right
        left = min(x1, x2)
        right = max(x1, x2)
        top = min(y1, y2)
        bottom = max(y1, y2)
        
        # Make sure rectangle is within frame bounds
        height, width = self.frame.shape[:2]
        left = max(0, left)
        right = min(width-1, right)
        top = max(0, top)
        bottom = min(height-1, bottom)
        
        if right <= left or bottom <= top:
            print("❌ Invalid rectangle")
            return
        
        width_rect = right - left
        height_rect = bottom - top
        
        # ULTRA-PRECISE SAMPLING: Sample only the center area with aggressive filtering
        center_margin = 0.4  # Use only 60% of the center area (even more focused)
        
        center_left = int(left + width_rect * center_margin)
        center_right = int(right - width_rect * center_margin)
        center_top = int(top + height_rect * center_margin)
        center_bottom = int(bottom - height_rect * center_margin)
        
        # Ensure center area is valid
        if center_right <= center_left or center_bottom <= center_top:
            print("❌ Rectangle too small for center sampling")
            return
        
        # Sample only the center area
        center_hsv = self.hsv_frame[center_top:center_bottom, center_left:center_right]
        center_pixels = center_hsv.reshape(-1, 3)
        
        # AGGRESSIVE FILTERING: Multiple stages to remove noise
        if len(center_pixels) > 0:
            # Stage 1: Calculate median and MAD for robust statistics
            h_median = np.median(center_pixels[:, 0])
            s_median = np.median(center_pixels[:, 1])
            v_median = np.median(center_pixels[:, 2])
            
            # Stage 2: Calculate MAD for each channel
            h_mad = np.median(np.abs(center_pixels[:, 0] - h_median))
            s_mad = np.median(np.abs(center_pixels[:, 1] - s_median))
            v_mad = np.median(np.abs(center_pixels[:, 2] - v_median))
            
            # Stage 3: VERY STRICT filtering (1.5 MAD instead of 2)
            h_filter = np.abs(center_pixels[:, 0] - h_median) <= 1.5 * h_mad
            s_filter = np.abs(center_pixels[:, 1] - s_median) <= 1.5 * s_mad
            v_filter = np.abs(center_pixels[:, 2] - v_median) <= 1.5 * v_mad
            
            # Stage 4: Combine filters (pixel must pass all three)
            combined_filter = h_filter & s_filter & v_filter
            filtered_pixels = center_pixels[combined_filter]
            
            # Stage 5: Additional outlier removal using IQR method
            if len(filtered_pixels) > 10:
                h_q1 = np.percentile(filtered_pixels[:, 0], 25)
                h_q3 = np.percentile(filtered_pixels[:, 0], 75)
                h_iqr = h_q3 - h_q1
                h_filter2 = (filtered_pixels[:, 0] >= h_q1 - 1.0 * h_iqr) & (filtered_pixels[:, 0] <= h_q3 + 1.0 * h_iqr)
                
                s_q1 = np.percentile(filtered_pixels[:, 1], 25)
                s_q3 = np.percentile(filtered_pixels[:, 1], 75)
                s_iqr = s_q3 - s_q1
                s_filter2 = (filtered_pixels[:, 1] >= s_q1 - 1.0 * s_iqr) & (filtered_pixels[:, 1] <= s_q3 + 1.0 * s_iqr)
                
                v_q1 = np.percentile(filtered_pixels[:, 2], 25)
                v_q3 = np.percentile(filtered_pixels[:, 2], 75)
                v_iqr = v_q3 - v_q1
                v_filter2 = (filtered_pixels[:, 2] >= v_q1 - 1.0 * v_iqr) & (filtered_pixels[:, 2] <= v_q3 + 1.0 * v_iqr)
                
                # Apply second filter
                final_filter = h_filter2 & s_filter2 & v_filter2
                filtered_pixels = filtered_pixels[final_filter]
            
            # Stage 6: Limit to maximum 200 samples for very tight ranges
            if len(filtered_pixels) > 200:
                indices = np.random.choice(len(filtered_pixels), 200, replace=False)
                filtered_pixels = filtered_pixels[indices]
            
            # Add ultra-filtered samples
            self.hsv_samples.extend(filtered_pixels.tolist())
            
            print(f"🎯 ULTRA-PRECISE SAMPLING: ({left}, {top}) to ({right}, {bottom})")
            print(f"   Full size: {width_rect}x{height_rect} pixels")
            print(f"   Center area: {center_right-center_left}x{center_bottom-center_top} pixels")
            print(f"   Raw samples: {len(center_pixels)}")
            print(f"   Filtered samples: {len(filtered_pixels)}")
            print(f"   Total samples: {len(self.hsv_samples)}")
            
            # Show ultra-filtered stats
            if len(filtered_pixels) > 0:
                h_vals = filtered_pixels[:, 0]
                s_vals = filtered_pixels[:, 1] 
                v_vals = filtered_pixels[:, 2]
                
                print(f"   🎯 ULTRA-FILTERED HSV: H({h_vals.min()}-{h_vals.max()}) S({s_vals.min()}-{s_vals.max()}) V({v_vals.min()}-{v_vals.max()})")
                print(f"   📊 Median: H({h_median:.0f}) S({s_median:.0f}) V({v_median:.0f})")
                print(f"   🎯 Range width: H({h_vals.max()-h_vals.min()}) S({s_vals.max()-s_vals.min()}) V({v_vals.max()-v_vals.min()})")
                
                # Quality assessment
                h_range = h_vals.max() - h_vals.min()
                s_range = s_vals.max() - s_vals.min()
                v_range = v_vals.max() - v_vals.min()
                
                if h_range <= 5 and s_range <= 15 and v_range <= 30:
                    print(f"   ✅ EXCELLENT: Very tight ranges!")
                elif h_range <= 10 and s_range <= 25 and v_range <= 50:
                    print(f"   🟡 GOOD: Reasonably tight ranges")
                else:
                    print(f"   ⚠️  WIDE: Consider smaller rectangles")
        else:
            print("❌ No valid pixels in center area")
            return
        
        # Clear current rectangle
        self.start_point = None
        self.end_point = None
    
    def update_display(self):
        if self.frame is None:
            return
        
        display_frame = self.frame.copy()
        
        # Resize for display if too large
        height, width = display_frame.shape[:2]
        scale_factor = 1.0
        if width > 1280:
            scale_factor = 1280 / width
            display_width = int(width * scale_factor)
            display_height = int(height * scale_factor)
            display_frame = cv2.resize(display_frame, (display_width, display_height))
        
        # Draw current rectangle being drawn
        if self.drawing and self.start_point and self.end_point:
            # Scale coordinates for display
            start_scaled = (int(self.start_point[0] * scale_factor), int(self.start_point[1] * scale_factor))
            end_scaled = (int(self.end_point[0] * scale_factor), int(self.end_point[1] * scale_factor))
            
            cv2.rectangle(display_frame, start_scaled, end_scaled, (0, 255, 0), 2)
            cv2.putText(display_frame, "Drawing rectangle...", (start_scaled[0], start_scaled[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show size info
            w = abs(self.end_point[0] - self.start_point[0])
            h = abs(self.end_point[1] - self.start_point[1])
            cv2.putText(display_frame, f"{w}x{h}", (end_scaled[0]+10, end_scaled[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Add frame info
        cv2.putText(display_frame, f"Frame {self.current_frame_num}/{self.total_frames}", 
                   (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Samples: {len(self.hsv_samples)}", 
                   (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Add controls info in UI - positioned on the right side to avoid overlap
        display_height = display_frame.shape[0]
        controls_x = display_frame.shape[1] - 300  # Right side with margin
        controls_y_start = 30
        
        # Add semi-transparent background for better readability
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (controls_x - 10, controls_y_start - 10), 
                     (display_frame.shape[1] - 10, controls_y_start + 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
        
        cv2.putText(display_frame, "CONTROLS:", 
                   (controls_x, controls_y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display_frame, "DRAG - Select frisbee area", 
                   (controls_x, controls_y_start + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(display_frame, "n/b - Next/Previous frame", 
                   (controls_x, controls_y_start + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(display_frame, "g - Generate HSV ranges", 
                   (controls_x, controls_y_start + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(display_frame, "e - Export to file", 
                   (controls_x, controls_y_start + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(display_frame, "c - Clear samples", 
                   (controls_x, controls_y_start + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(display_frame, "r - Clear rectangle", 
                   (controls_x, controls_y_start + 125), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(display_frame, "q - Quit", 
                   (controls_x, controls_y_start + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Show current HSV statistics if we have samples
        if self.hsv_samples:
            hsv_array = np.array(self.hsv_samples)
            h_min, h_max = hsv_array[:, 0].min(), hsv_array[:, 0].max()
            s_min, s_max = hsv_array[:, 1].min(), hsv_array[:, 1].max()
            v_min, v_max = hsv_array[:, 2].min(), hsv_array[:, 2].max()
            
            cv2.putText(display_frame, f"H: {h_min}-{h_max}", 
                       (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display_frame, f"S: {s_min}-{s_max}", 
                       (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(display_frame, f"V: {v_min}-{v_max}", 
                       (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow("Frisbee Color Picker - Draw Rectangle on Frisbee", display_frame)
    
    def next_frame(self):
        if self.is_webcam:
            # For webcam, just read next frame
            ret, self.frame = self.cap.read()
            if ret:
                self.current_frame_num += 1
                self.hsv_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
                self.update_display()
                print(f"📸 Live frame {self.current_frame_num}")
        else:
            # For video, navigate normally
            if self.current_frame_num < self.total_frames - 1:
                self.current_frame_num += 1
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_num)
                ret, self.frame = self.cap.read()
                if ret:
                    self.hsv_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
                    self.update_display()
                print(f"➡️ Frame {self.current_frame_num}")
    
    def previous_frame(self):
        if self.is_webcam:
            print("⚠️ Cannot go back on live webcam feed")
        else:
            if self.current_frame_num > 0:
                self.current_frame_num -= 1
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_num)
                ret, self.frame = self.cap.read()
                if ret:
                    self.hsv_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
                    self.update_display()
                print(f"⬅️ Frame {self.current_frame_num}")
    
    def clear_samples(self):
        self.hsv_samples = []
        print("🗑️ Cleared all samples")
        self.update_display()
    
    def clear_rectangle(self):
        self.start_point = None
        self.end_point = None
        self.drawing = False
        print("🗑️ Cleared current rectangle")
        self.update_display()
    
    def generate_ranges(self):
        if len(self.hsv_samples) < 10:
            print("❌ Need at least 10 samples to generate ranges")
            return
        
        hsv_array = np.array(self.hsv_samples)
        
        # Calculate statistics
        h_vals = hsv_array[:, 0]
        s_vals = hsv_array[:, 1]
        v_vals = hsv_array[:, 2]
        
        h_mean = np.mean(h_vals)
        h_std = np.std(h_vals)
        s_mean = np.mean(s_vals)
        s_std = np.std(s_vals)
        v_mean = np.mean(v_vals)
        v_std = np.std(v_vals)
        
        print(f"\n📊 ANALYSIS FROM {len(self.hsv_samples)} RECTANGLE SAMPLES:")
        print(f"Hue: {h_vals.min()}-{h_vals.max()} (mean: {h_mean:.1f}, std: {h_std:.1f})")
        print(f"Saturation: {s_vals.min()}-{s_vals.max()} (mean: {s_mean:.1f}, std: {s_std:.1f})")
        print(f"Value: {v_vals.min()}-{v_vals.max()} (mean: {v_mean:.1f}, std: {v_std:.1f})")
        
        # Generate ranges with different strategies
        
        # Strategy 1: Min/Max with larger margin for robustness
        h_margin = max(8, h_std * 1.0)      # Increased from 3 to 8, and from 0.5 to 1.0
        s_margin = max(25, s_std * 1.0)     # Increased from 15 to 25, and from 0.5 to 1.0
        v_margin = max(35, v_std * 1.0)     # Increased from 20 to 35, and from 0.5 to 1.0
        
        h_tight_low = max(0, int(h_vals.min() - h_margin))
        h_tight_high = min(179, int(h_vals.max() + h_margin))
        s_tight_low = max(0, int(s_vals.min() - s_margin))
        s_tight_high = min(255, int(s_vals.max() + s_margin))
        v_tight_low = max(0, int(v_vals.min() - v_margin))
        v_tight_high = min(255, int(v_vals.max() + v_margin))
        
        # Strategy 2: Mean ± 2.0 std (wider than 1.5)
        h_wide_low = max(0, int(h_mean - h_std * 2.0))      # Increased from 1.5 to 2.0
        h_wide_high = min(179, int(h_mean + h_std * 2.0))
        s_wide_low = max(0, int(s_mean - s_std * 2.0))
        s_wide_high = min(255, int(s_mean + s_std * 2.0))
        v_wide_low = max(0, int(v_mean - v_std * 2.0))
        v_wide_high = min(255, int(v_mean + v_std * 2.0))
        
        print(f"\n🎯 RECOMMENDED HSV RANGES:")
        print(f"\n1. TIGHT (min/max + small margin):")
        print(f"   ([{h_tight_low}, {s_tight_low}, {v_tight_low}], [{h_tight_high}, {s_tight_high}, {v_tight_high}])")
        
        print(f"\n2. WIDER (mean ± 1.5σ):")
        print(f"   ([{h_wide_low}, {s_wide_low}, {v_wide_low}], [{h_wide_high}, {s_wide_high}, {v_wide_high}])")
        
        print(f"\n🔧 PYTHON CODE FOR DETECTION.PY:")
        print(f"CYAN_RANGES = [")
        print(f"    # Generated from {len(self.hsv_samples)} frisbee rectangle samples")
        print(f"    ([{h_tight_low}, {s_tight_low}, {v_tight_low}], [{h_tight_high}, {s_tight_high}, {v_tight_high}]),  # Tight range")
        print(f"    ([{h_wide_low}, {s_wide_low}, {v_wide_low}], [{h_wide_high}, {s_wide_high}, {v_wide_high}]),  # Wider range")
        print(f"    # Add more ranges for different lighting conditions if needed")
        print(f"]")
        
        # Test the tight range
        self.test_ranges([(h_tight_low, s_tight_low, v_tight_low), (h_tight_high, s_tight_high, v_tight_high)])
    
    def export_ranges(self):
        if len(self.hsv_samples) < 10:
            print("❌ Need at least 10 samples to export ranges")
            return
        
        hsv_array = np.array(self.hsv_samples)
        
        # Calculate statistics
        h_vals = hsv_array[:, 0]
        s_vals = hsv_array[:, 1]
        v_vals = hsv_array[:, 2]
        
        h_mean = np.mean(h_vals)
        h_std = np.std(h_vals)
        s_mean = np.mean(s_vals)
        s_std = np.std(s_vals)
        v_mean = np.mean(v_vals)
        v_std = np.std(v_vals)
        
        # Generate ranges with different strategies
        h_margin = max(8, h_std * 1.0)      # Increased from 3 to 8, and from 0.5 to 1.0
        s_margin = max(25, s_std * 1.0)     # Increased from 15 to 25, and from 0.5 to 1.0
        v_margin = max(35, v_std * 1.0)     # Increased from 20 to 35, and from 0.5 to 1.0
        
        h_tight_low = max(0, int(h_vals.min() - h_margin))
        h_tight_high = min(179, int(h_vals.max() + h_margin))
        s_tight_low = max(0, int(s_vals.min() - s_margin))
        s_tight_high = min(255, int(s_vals.max() + s_margin))
        v_tight_low = max(0, int(v_vals.min() - v_margin))
        v_tight_high = min(255, int(v_vals.max() + v_margin))
        
        h_wide_low = max(0, int(h_mean - h_std * 2.0))      # Increased from 1.5 to 2.0
        h_wide_high = min(179, int(h_mean + h_std * 2.0))
        s_wide_low = max(0, int(s_mean - s_std * 2.0))
        s_wide_high = min(255, int(s_mean + s_std * 2.0))
        v_wide_low = max(0, int(v_mean - v_std * 2.0))
        v_wide_high = min(255, int(v_mean + v_std * 2.0))
        
        # Create export data
        export_data = {
            "metadata": {
                "video_file": os.path.basename(self.video_path),
                "export_date": datetime.now().isoformat(),
                "total_samples": len(self.hsv_samples),
                "frames_sampled": f"Frame {self.current_frame_num} and others"
            },
            "statistics": {
                "hue": {"min": int(h_vals.min()), "max": int(h_vals.max()), "mean": float(h_mean), "std": float(h_std)},
                "saturation": {"min": int(s_vals.min()), "max": int(s_vals.max()), "mean": float(s_mean), "std": float(s_std)},
                "value": {"min": int(v_vals.min()), "max": int(v_vals.max()), "mean": float(v_mean), "std": float(v_std)}
            },
            "color_ranges": {
                "tight_range": [[h_tight_low, s_tight_low, v_tight_low], [h_tight_high, s_tight_high, v_tight_high]],
                "wide_range": [[h_wide_low, s_wide_low, v_wide_low], [h_wide_high, s_wide_high, v_wide_high]],
                "recommended_ranges": [
                    [[h_tight_low, s_tight_low, v_tight_low], [h_tight_high, s_tight_high, v_tight_high]],
                    [[h_wide_low, s_wide_low, v_wide_low], [h_wide_high, s_wide_high, v_wide_high]],
                    [[int(h_mean-h_std), max(0, int(s_mean-s_std)), max(0, int(v_mean-v_std))], 
                     [int(h_mean+h_std), min(255, int(s_mean+s_std)), min(255, int(v_mean+v_std))]]
                ]
            }
        }
        
        # Generate filename
        video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frisbee_colors_{video_name}_{timestamp}.json"
        
        # Export to file
        try:
            with open(filename, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            print(f"\n💾 EXPORTED COLOR RANGES TO: {filename}")
            print(f"📊 Data includes:")
            print(f"   - {len(self.hsv_samples)} color samples")
            print(f"   - Statistical analysis")
            print(f"   - 3 recommended HSV ranges")
            print(f"   - Metadata and export info")
            
            print(f"\n🔧 TO USE WITH MAIN DETECTION:")
            print(f"   python3 main.py video.mp4 --color-file {filename}")
            print(f"   (Feature to be implemented)")
            
        except Exception as e:
            print(f"❌ Failed to export: {e}")
    
    def test_ranges(self, range_vals):
        if self.frame is None:
            return
        
        lower = np.array(range_vals[0])
        upper = np.array(range_vals[1])
        
        mask = cv2.inRange(self.hsv_frame, lower, upper)
        
        # Show the mask
        mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        
        # Calculate coverage
        white_pixels = cv2.countNonZero(mask)
        total_pixels = mask.shape[0] * mask.shape[1]
        coverage = (white_pixels / total_pixels) * 100
        
        cv2.putText(mask_colored, f"Generated Color Mask - Coverage: {coverage:.1f}%", 
                   (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(mask_colored, f"Range: {range_vals[0]} - {range_vals[1]}", 
                   (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Generated Color Mask Test", mask_colored)
        print(f"🧪 Test mask coverage: {coverage:.1f}%")
    
    def run(self):
        try:
            cv2.namedWindow("Frisbee Color Picker - Draw Rectangle on Frisbee", cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback("Frisbee Color Picker - Draw Rectangle on Frisbee", self.mouse_callback)
            
            # For webcam, refresh the frame
            if self.is_webcam:
                ret, self.frame = self.cap.read()
                if ret:
                    self.hsv_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
            
            self.update_display()
            
            print("🖥️ Color picker window should be visible now!")
            print("🎯 Hold your frisbee in front of the camera and draw rectangles around it")
            
            while True:
                # Check for shutdown signal
                if shutdown_requested:
                    print("🛑 Shutdown requested, quitting gracefully...")
                    break
                
                try:
                    key = cv2.waitKey(30) & 0xFF
                    
                    if key == ord('n'):  # Next frame
                        self.next_frame()
                    elif key == ord('b'):  # Previous frame
                        self.previous_frame()
                    elif key == ord('g'):  # Generate ranges
                        self.generate_ranges()
                    elif key == ord('e'):  # Export ranges
                        self.export_ranges()
                    elif key == ord('c'):  # Clear samples
                        self.clear_samples()
                    elif key == ord('r'):  # Clear rectangle
                        self.clear_rectangle()
                    elif key == ord('q') or key == 27:  # Quit
                        print("🔄 Quitting color picker...")
                        break
                    
                    # Check if window was closed
                    try:
                        if cv2.getWindowProperty("Frisbee Color Picker - Draw Rectangle on Frisbee", cv2.WND_PROP_VISIBLE) < 1:
                            print("🔄 Window closed, quitting...")
                            break
                    except:
                        # Window property check failed, assume window is closed
                        print("🔄 Window check failed, assuming closed...")
                        break
                        
                except Exception as e:
                    print(f"❌ Error in main loop: {e}")
                    print("🔄 Forcing quit due to error...")
                    break
                    
        except Exception as e:
            print(f"❌ Error in color picker: {e}")
        finally:
            # Always cleanup
            try:
                self.cleanup()
            except Exception as cleanup_error:
                print(f"❌ Normal cleanup failed: {cleanup_error}")
                print("🚨 Using emergency exit...")
                self.emergency_exit()
    
    def emergency_exit(self):
        """Emergency exit - force quit everything"""
        print("🚨 EMERGENCY EXIT - Force quitting...")
        
        # Kill all OpenCV windows immediately
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        # Force release video capture
        try:
            if hasattr(self, 'cap') and self.cap is not None:
                self.cap.release()
        except:
            pass
        
        # Give system time to process
        import time
        time.sleep(0.2)
        
        # Final cleanup attempt
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        print("🚨 Emergency exit completed")
    
    def cleanup(self):
        """Clean up resources with aggressive cleanup"""
        try:
            print("🧹 Cleaning up color picker...")
            
            # Force close all windows first
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            
            # Release video capture
            if hasattr(self, 'cap') and self.cap is not None:
                self.cap.release()
            
            # Force close any remaining windows
            for i in range(10):  # Try multiple times
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            
            print("✅ Cleanup completed")
            
        except Exception as e:
            print(f"⚠️ Warning during cleanup: {e}")
            # Force cleanup even if errors occur
            try:
                if hasattr(self, 'cap') and self.cap is not None:
                    self.cap.release()
            except:
                pass
            
            # Force destroy all windows
            try:
                cv2.destroyAllWindows()
            except:
                pass
            
            # Give system time to process
            import time
            time.sleep(0.1)
            
            # Final attempt
            try:
                cv2.destroyAllWindows()
            except:
                pass

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python color_picker.py <video_path> [start_frame]")
        return
    
    video_path = sys.argv[1]
    start_frame = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    
    try:
        picker = RectangleColorPicker(video_path, start_frame)
        picker.run()
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()