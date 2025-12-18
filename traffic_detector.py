"""
Traffic Signal Detector Module

APPROACH:
1. Use SEGMENTED image to FIND sign location (cyan circles are unique)
2. Use RAW image to IDENTIFY arrow direction (white arrow analysis)

This avoids false positives from blue sky/buildings in raw image.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from enum import Enum


class SignalType(Enum):
    """Types of traffic signals."""
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    GO_STRAIGHT = "go_straight"
    UNKNOWN_SIGN = "unknown_sign"


@dataclass
class DetectedSignal:
    """Represents a detected traffic signal."""
    signal_type: SignalType
    position: Tuple[int, int]
    size: int
    confidence: float
    bounding_box: Tuple[int, int, int, int]


class TrafficDetector:
    """
    Detects traffic signs using two-stage approach:
    1. Segmented image → Find cyan circles (sign locations)
    2. Raw image → Analyze arrow direction
    """
    
    def __init__(self):
        # =============================================================
        # STAGE 1: SEGMENTED IMAGE - Find sign location
        # Signs appear as CYAN/TEAL color in segmented image
        # =============================================================
        
        # Cyan color in BGR (segmented image uses BGR)
        # Adjust these if the cyan color is different in your simulation
        self.cyan_lower_bgr = np.array([180, 180, 0])    # BGR
        self.cyan_upper_bgr = np.array([255, 255, 80])   # BGR
        
        # Alternative: detect in HSV for more robust color matching
        self.cyan_lower_hsv = np.array([80, 100, 150])   # HSV
        self.cyan_upper_hsv = np.array([100, 255, 255])  # HSV
        
        # =============================================================
        # STAGE 2: RAW IMAGE - Identify arrow direction
        # White arrow inside the sign
        # =============================================================
        self.white_lower = np.array([0, 0, 140])
        self.white_upper = np.array([180, 60, 255])
        
        # =============================================================
        # DETECTION SETTINGS
        # =============================================================
        self.min_area = 50         # Minimum sign area
        self.max_area = 8000       # Maximum sign area
        self.min_circularity = 0.4 # Signs are circular
        
        # Region of interest (ignore sky at top, road at bottom)
        self.roi_top = 0.05
        self.roi_bottom = 0.75
    
    def detect(self, raw_image: np.ndarray, segmented_image: np.ndarray = None) -> Dict:
        """
        Detect traffic signs.
        
        Args:
            raw_image: BGR camera image
            segmented_image: Segmented image (required for best detection)
        
        Returns:
            Detection results dictionary
        """
        results = {
            'sign_detected': False,
            'sign_type': None,
            'sign_info': None,
            'all_signals': [],
        }
        
        if raw_image is None:
            return results
        
        h, w = raw_image.shape[:2]
        roi_y_start = int(h * self.roi_top)
        roi_y_end = int(h * self.roi_bottom)
        
        # =============================================================
        # STAGE 1: Find sign locations from SEGMENTED image
        # =============================================================
        sign_locations = []
        
        if segmented_image is not None:
            seg_roi = segmented_image[roi_y_start:roi_y_end, :]
            sign_locations = self._find_cyan_circles(seg_roi, roi_y_start)
        
        # =============================================================
        # STAGE 2: For each location, analyze RAW image for direction
        # =============================================================
        signals = []
        
        for loc in sign_locations:
            x, y, bw, bh = loc['bbox']
            
            # Add padding to get slightly larger region
            pad = 2
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)
            
            # Extract region from RAW image
            sign_region = raw_image[y1:y2, x1:x2]
            
            # Determine arrow direction
            direction = self._detect_arrow_direction(sign_region)
            
            signal = DetectedSignal(
                signal_type=direction,
                position=loc['center'],
                size=loc['size'],
                confidence=loc['circularity'],
                bounding_box=(x, y, bw, bh)
            )
            signals.append(signal)
        
        # Populate results
        if signals:
            # Sort by size, take largest (closest sign)
            signals.sort(key=lambda s: s.size, reverse=True)
            results['sign_detected'] = True
            results['sign_info'] = signals[0]
            results['sign_type'] = signals[0].signal_type.value
            results['all_signals'] = signals
        
        return results
    
    def _find_cyan_circles(self, seg_roi: np.ndarray, y_offset: int) -> List[Dict]:
        """
        Find cyan circular regions in segmented image.
        These are the traffic sign locations.
        """
        locations = []
        
        # Method 1: BGR direct matching
        cyan_mask = cv2.inRange(seg_roi, self.cyan_lower_bgr, self.cyan_upper_bgr)
        
        # Method 2: HSV matching (more robust to lighting)
        hsv_roi = cv2.cvtColor(seg_roi, cv2.COLOR_BGR2HSV)
        cyan_mask_hsv = cv2.inRange(hsv_roi, self.cyan_lower_hsv, self.cyan_upper_hsv)
        
        # Combine both methods
        cyan_mask = cv2.bitwise_or(cyan_mask, cyan_mask_hsv)
        
        # Clean up mask
        kernel = np.ones((3, 3), np.uint8)
        cyan_mask = cv2.morphologyEx(cyan_mask, cv2.MORPH_OPEN, kernel)
        cyan_mask = cv2.morphologyEx(cyan_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(cyan_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            
            # Check circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < self.min_circularity:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check aspect ratio (signs are roughly square)
            aspect = w / h if h > 0 else 0
            if aspect < 0.5 or aspect > 2.0:
                continue
            
            center_x = x + w // 2
            center_y = y + h // 2 + y_offset
            
            locations.append({
                'bbox': (x, y + y_offset, w, h),
                'center': (center_x, center_y),
                'size': max(w, h),
                'circularity': circularity,
                'area': area
            })
        
        # Sort by area (largest first)
        locations.sort(key=lambda loc: loc['area'], reverse=True)
        
        return locations
    
    def _detect_arrow_direction(self, sign_region: np.ndarray) -> SignalType:
        """
        Detect arrow direction inside a sign region.
        
        Uses a simple method: find the centroid of bright pixels
        and compare to the center of the sign.
        
        LEFT arrow (←): bright pixels shifted to the LEFT
        RIGHT arrow (→): bright pixels shifted to the RIGHT
        STRAIGHT arrow (↑): bright pixels centered, shifted UP
        """
        if sign_region.size == 0:
            return SignalType.UNKNOWN_SIGN
        
        h, w = sign_region.shape[:2]
        if h < 5 or w < 5:
            return SignalType.UNKNOWN_SIGN
        
        # Find white/bright pixels (the arrow)
        gray = cv2.cvtColor(sign_region, cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
        
        # Find moments to get centroid of bright pixels
        moments = cv2.moments(bright_mask)
        
        if moments['m00'] < 10:  # Not enough bright pixels
            return SignalType.UNKNOWN_SIGN
        
        # Centroid of the arrow (bright pixels)
        arrow_cx = moments['m10'] / moments['m00']
        arrow_cy = moments['m01'] / moments['m00']
        
        # Center of the sign
        sign_cx = w / 2
        sign_cy = h / 2
        
        # How far is the arrow centroid from center?
        x_offset = arrow_cx - sign_cx  # Positive = arrow is on right, Negative = arrow is on left
        y_offset = arrow_cy - sign_cy  # Positive = arrow is below center, Negative = arrow is above
        
        # Normalize by size
        x_ratio = x_offset / (w / 2)  # -1 to +1
        y_ratio = y_offset / (h / 2)  # -1 to +1
        
        # Debug print (remove later)
        # print(f"Arrow centroid offset: x={x_ratio:.2f}, y={y_ratio:.2f}")
        
        # Determine direction
        # LEFT arrow: centroid shifted LEFT (x_ratio < 0)
        # RIGHT arrow: centroid shifted RIGHT (x_ratio > 0)
        # STRAIGHT arrow: centered horizontally, shifted UP (y_ratio < 0)
        
        threshold = 0.15  # How much offset needed to detect direction
        
        if x_ratio < -threshold:
            return SignalType.TURN_LEFT
        elif x_ratio > threshold:
            return SignalType.TURN_RIGHT
        elif y_ratio < -threshold:
            return SignalType.GO_STRAIGHT
        else:
            return SignalType.UNKNOWN_SIGN
            return SignalType.UNKNOWN_SIGN
    
    def draw_detections(self, image: np.ndarray, results: Dict) -> np.ndarray:
        """Draw detection results on image."""
        vis = image.copy()
        h_img = vis.shape[0]
        
        if results['sign_detected'] and results['all_signals']:
            for signal in results['all_signals']:
                x, y, w, h = signal.bounding_box
                
                # Draw bounding box
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
                
                # Draw label
                label = signal.signal_type.value.replace('_', ' ').upper()
                cv2.putText(vis, label, (x, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Show detected sign type at bottom
            sign_text = results['sign_type'].replace('_', ' ').upper()
            cv2.putText(vis, f"SIGN: {sign_text}", (10, h_img - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        return vis
    
    def debug_segmented(self, segmented_image: np.ndarray) -> np.ndarray:
        """
        Debug function: Show what cyan regions are being detected.
        Use this to tune the cyan color range.
        """
        if segmented_image is None:
            return None
        
        # BGR mask
        cyan_mask_bgr = cv2.inRange(segmented_image, self.cyan_lower_bgr, self.cyan_upper_bgr)
        
        # HSV mask
        hsv = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2HSV)
        cyan_mask_hsv = cv2.inRange(hsv, self.cyan_lower_hsv, self.cyan_upper_hsv)
        
        # Combined
        combined = cv2.bitwise_or(cyan_mask_bgr, cyan_mask_hsv)
        
        # Show as color image
        debug_img = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        
        return debug_img


def create_detector_for_simulation():
    """Create detector for simulation."""
    return TrafficDetector()


# =============================================================================
# COLOR TUNING HELPER
# =============================================================================

def tune_cyan_color(segmented_image_path: str):
    """
    Helper function to find the correct cyan color values.
    Run this with a screenshot of your segmented image.
    
    Usage:
        python traffic_detector.py path/to/segmented_image.png
    """
    import sys
    
    img = cv2.imread(segmented_image_path)
    if img is None:
        print(f"Could not load: {segmented_image_path}")
        return
    
    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    def on_trackbar(val):
        h_low = cv2.getTrackbarPos('H Low', 'Tuner')
        h_high = cv2.getTrackbarPos('H High', 'Tuner')
        s_low = cv2.getTrackbarPos('S Low', 'Tuner')
        s_high = cv2.getTrackbarPos('S High', 'Tuner')
        v_low = cv2.getTrackbarPos('V Low', 'Tuner')
        v_high = cv2.getTrackbarPos('V High', 'Tuner')
        
        lower = np.array([h_low, s_low, v_low])
        upper = np.array([h_high, s_high, v_high])
        
        mask = cv2.inRange(hsv, lower, upper)
        result = cv2.bitwise_and(img, img, mask=mask)
        
        cv2.imshow('Tuner', np.hstack([img, result]))
        print(f"\rHSV Lower: [{h_low}, {s_low}, {v_low}] Upper: [{h_high}, {s_high}, {v_high}]", end='')
    
    cv2.namedWindow('Tuner')
    cv2.createTrackbar('H Low', 'Tuner', 80, 180, on_trackbar)
    cv2.createTrackbar('H High', 'Tuner', 100, 180, on_trackbar)
    cv2.createTrackbar('S Low', 'Tuner', 100, 255, on_trackbar)
    cv2.createTrackbar('S High', 'Tuner', 255, 255, on_trackbar)
    cv2.createTrackbar('V Low', 'Tuner', 150, 255, on_trackbar)
    cv2.createTrackbar('V High', 'Tuner', 255, 255, on_trackbar)
    
    on_trackbar(0)
    
    print("\nAdjust sliders to isolate the cyan sign color.")
    print("Press 'q' to quit and see final values.\n")
    
    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()
    print("\n\nDone!")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        tune_cyan_color(sys.argv[1])
    else:
        print("Usage: python traffic_detector.py <segmented_image.png>")
        print("This will open a tuner to find the correct cyan color values.")