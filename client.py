"""
Autonomous Vehicle Client - Improved Control

Features:
- Multi-point look-ahead for better turn anticipation
- Predictive speed control (slows down BEFORE curves)
- Pure Pursuit inspired steering
- Curvature-based speed adjustment

Usage:
    python client_improved.py
    python client_improved.py --max-speed 35
"""

import socket
import json
import argparse
import cv2
import numpy as np
import time
from collections import deque
from traffic_detector import TrafficDetector, create_detector_for_simulation
from turn_controller import TurnController


# =============================================================================
# MULTI-POINT ROAD DETECTOR
# =============================================================================

class RoadDetector:
    """
    Detects road at multiple look-ahead distances.
    
    Returns points showing where the road is going,
    not just where it currently is.
    """
    
    def __init__(self):
        # Road color (magenta) - adjust if needed
        self.lower = np.array([240, 10, 165])
        self.upper = np.array([255, 35, 195])
        
        # Look-ahead regions - LOOK FURTHER AHEAD for early turn detection
        # Format: (start%, end%, weight)
        self.regions = [
            (0.20, 0.35, 0.6),   # FAR - see turns early! (highest weight now)
            (0.40, 0.55, 0.3),   # MID - prepare for turn
            (0.65, 0.80, 0.1),   # NEAR - small correction only
        ]
    
    def detect(self, segmented_image):
        """
        Detect road position at multiple distances.
        
        Returns:
            road_points: list of (x, y) positions at each look-ahead
            weighted_offset: single offset value for steering
            curvature: how curved the road is (0=straight, 1=sharp turn)
        """
        height, width = segmented_image.shape[:2]
        center_x = width // 2
        
        # Create road mask
        road_mask = cv2.inRange(segmented_image, self.lower, self.upper)
        
        road_points = []
        offsets = []
        weights = []
        
        for (start_pct, end_pct, weight) in self.regions:
            y_start = int(height * start_pct)
            y_end = int(height * end_pct)
            roi = road_mask[y_start:y_end, :]
            
            moments = cv2.moments(roi)
            
            if moments['m00'] > 0:
                road_x = int(moments['m10'] / moments['m00'])
                road_y = int(moments['m01'] / moments['m00']) + y_start
                road_points.append((road_x, road_y))
                offsets.append(road_x - center_x)
                weights.append(weight)
            else:
                road_points.append(None)
        
        # Calculate weighted offset
        if offsets:
            total_weight = sum(weights)
            weighted_offset = sum(o * w for o, w in zip(offsets, weights)) / total_weight
        else:
            weighted_offset = 0
        
        # Calculate curvature (how much the road bends)
        curvature = self._calculate_curvature(offsets, width)
        
        return road_points, weighted_offset, curvature
    
    def _calculate_curvature(self, offsets, width):
        """
        Calculate road curvature from offsets at different distances.
        
        High curvature = road is turning sharply
        Low curvature = road is straight
        """
        if len(offsets) < 2:
            return 0
        
        # Curvature = difference between far and near offsets
        # Normalized to 0-1 range
        offset_diff = abs(offsets[0] - offsets[-1]) if len(offsets) >= 2 else 0
        curvature = min(offset_diff / (width * 0.3), 1.0)
        
        return curvature


# =============================================================================
# PREDICTIVE SPEED CONTROLLER
# =============================================================================

class PredictiveSpeedController:
    """
    Adjusts speed based on:
    1. Current steering angle
    2. Upcoming road curvature (slows down BEFORE turns)
    3. Smooth acceleration/deceleration
    
    Strategy: FAST on straights, SLOW only on real curves
    """
    
    def __init__(self, max_speed=30, min_speed=12):
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.current_speed = min_speed
        
        # History for smooth transitions
        self.curvature_history = deque(maxlen=5)  # Shorter history = faster response
    
    def compute(self, steering_angle, curvature):
        """
        Calculate target speed.
        
        Args:
            steering_angle: current steering (-25 to 25)
            curvature: upcoming road curvature (0 to 1)
        """
        # Track curvature history
        self.curvature_history.append(curvature)
        avg_curvature = sum(self.curvature_history) / len(self.curvature_history)
        
        # Normalize steering (0 = straight, 1 = max turn)
        steering_norm = abs(steering_angle) / 25.0
        
        # Only slow down for REAL curves (threshold approach)
        # Small corrections (< 8°) = full speed
        # Medium turns (8-15°) = moderate slow
        # Sharp turns (> 15°) = significant slow
        
        if steering_norm < 0.3:  # < ~8° - straight enough
            steering_factor = 1.0
        elif steering_norm < 0.6:  # 8-15° - moderate curve
            steering_factor = 0.7
        else:  # > 15° - sharp curve
            steering_factor = 0.4
        
        # Curvature factor - only slow for significant upcoming curves
        if avg_curvature < 0.2:  # Road is mostly straight ahead
            curvature_factor = 1.0
        elif avg_curvature < 0.5:  # Moderate curve ahead
            curvature_factor = 0.75
        else:  # Sharp curve ahead
            curvature_factor = 0.5
        
        # Combined factor
        speed_factor = min(steering_factor, curvature_factor)
        
        # Calculate target speed
        speed_range = self.max_speed - self.min_speed
        target_speed = self.min_speed + speed_range * speed_factor
        
        # Smooth speed changes
        if target_speed < self.current_speed:
            # Braking - respond quickly
            alpha = 0.4
        else:
            # Accelerating - faster now (was 0.1)
            alpha = 0.25
        
        self.current_speed = alpha * target_speed + (1 - alpha) * self.current_speed
        
        return int(self.current_speed)


# =============================================================================
# PURE PURSUIT STEERING
# =============================================================================

class PurePursuitSteering:
    """
    Pure Pursuit inspired steering controller.
    
    - Fast response to big errors (obstacles, sharp turns)
    - Smooth on straights (no oscillation)
    """
    
    def __init__(self):
        self.prev_angle = 0
        self.prev_error = 0
        self.last_time = time.time()
        self.error_history = deque(maxlen=5)
    
    def compute(self, weighted_offset, road_points, image_width, curvature):
        current_time = time.time()
        dt = max(current_time - self.last_time, 0.01)
        self.last_time = current_time
        
        # Normalize offset to steering range
        max_offset = image_width / 2
        normalized_error = (weighted_offset / max_offset) * 25
        
        # Track error history to detect oscillation
        self.error_history.append(normalized_error)
        
        # Detect oscillation: error keeps changing sign
        is_oscillating = False
        if len(self.error_history) >= 3:
            signs = [np.sign(e) for e in self.error_history]
            sign_changes = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i-1])
            is_oscillating = sign_changes >= 2 and abs(normalized_error) < 8
        
        # Calculate error magnitude
        error_magnitude = abs(normalized_error)
        
        # Adaptive Kp: 
        # - High for big errors (need to turn NOW)
        # - Lower for small errors (prevent oscillation)
        if error_magnitude > 12:
            kp = 0.9  # Big error - react strongly
        elif error_magnitude > 6:
            kp = 0.7  # Medium error
        else:
            kp = 0.5  # Small error - gentle
        
        # Derivative term
        derivative = (normalized_error - self.prev_error) / dt
        kd = 0.15
        
        # Calculate raw steering
        steering = kp * normalized_error + kd * derivative
        
        # Clamp
        steering = np.clip(steering, -25, 25)
        
        # Adaptive smoothing based on situation
        if error_magnitude > 15:
            # Emergency - react immediately
            alpha = 0.9
        elif error_magnitude > 10:
            # Sharp turn - fast response
            alpha = 0.75
        elif is_oscillating:
            # Oscillating - heavy smoothing to stabilize
            alpha = 0.2
        elif error_magnitude > 5:
            # Medium correction
            alpha = 0.5
        else:
            # Small correction - smooth
            alpha = 0.35
        
        # Apply smoothing
        steering = alpha * steering + (1 - alpha) * self.prev_angle
        
        # Update state
        self.prev_error = normalized_error
        self.prev_angle = steering
        
        return int(steering)


# =============================================================================
# AV CLIENT
# =============================================================================

class AVClient:
    """Client for AV simulation."""
    
    def __init__(self, host='127.0.0.1', port=11000, timeout=5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket = None
        self.speed_cmd = 0
        self.angle_cmd = 0
    
    def connect(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.settimeout(self.timeout)
        self.socket.connect((self.host, self.port))
        print(f"Connected to {self.host}:{self.port}")
    
    def disconnect(self):
        if self.socket:
            self.socket.close()
            self.socket = None
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, *args):
        self.disconnect()
    
    def set_control(self, speed, angle):
        self.speed_cmd = max(0, min(90, speed))
        self.angle_cmd = max(-25, min(25, angle))
    
    def _send_command(self, cmd_type):
        cmd = {'Cmd': cmd_type}
        if cmd_type == 185:
            cmd['Speed'] = self.speed_cmd
            cmd['Angle'] = self.angle_cmd
        self.socket.sendall(json.dumps(cmd).encode('utf-8'))
    
    def _receive_data(self, length):
        data = b''
        while len(data) < length:
            chunk = self.socket.recv(min(65536, length - len(data)))
            if not chunk:
                raise Exception("Connection closed")
            data += chunk
        return data
    
    def get_state_data(self):
        self._send_command(185)
        length = int.from_bytes(self.socket.recv(8), "big")
        return json.loads(self._receive_data(length))
    
    def get_raw_image(self):
        self._send_command(203)
        length = int.from_bytes(self.socket.recv(8), "big")
        data = self._receive_data(length)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    
    def get_segmented_image(self):
        self._send_command(31)
        length = int.from_bytes(self.socket.recv(8), "big")
        data = self._receive_data(length)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


# =============================================================================
# VISUALIZATION
# =============================================================================

def draw_visualization(image, angle, speed, road_points, curvature):
    """Draw enhanced visualization."""
    vis = image.copy()
    h, w = vis.shape[:2]
    cx = w // 2
    
    # Draw center line
    cv2.line(vis, (cx, 0), (cx, h), (0, 255, 0), 1)
    
    # Draw look-ahead regions (matching RoadDetector)
    regions = [(0.20, 0.35), (0.40, 0.55), (0.65, 0.80)]
    colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
    
    for i, ((start, end), color) in enumerate(zip(regions, colors)):
        y1, y2 = int(h * start), int(h * end)
        cv2.rectangle(vis, (0, y1), (w, y2), color, 1)
    
    # Draw detected road points and connect them
    valid_points = [p for p in road_points if p is not None]
    for i, point in enumerate(valid_points):
        color = colors[i] if i < len(colors) else (255, 255, 255)
        cv2.circle(vis, point, 6, color, -1)
        cv2.circle(vis, point, 8, (255, 255, 255), 1)
    
    # Draw path line through points
    if len(valid_points) >= 2:
        for i in range(len(valid_points) - 1):
            cv2.line(vis, valid_points[i], valid_points[i + 1], (0, 255, 255), 2)
    
    # Draw steering arrow from bottom center to nearest road point
    if valid_points:
        cv2.arrowedLine(vis, (cx, h - 10), valid_points[-1], (0, 255, 255), 2)
    
    # Info panel
    cv2.rectangle(vis, (5, 5), (160, 100), (0, 0, 0), -1)
    cv2.rectangle(vis, (5, 5), (160, 100), (255, 255, 255), 1)
    
    cv2.putText(vis, f"Angle: {angle:+d}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(vis, f"Speed: {speed}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(vis, f"Curve: {curvature:.2f}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
    
    # Direction indicator
    if angle < -3:
        direction = "<< LEFT"
        color = (0, 165, 255)
    elif angle > 3:
        direction = "RIGHT >>"
        color = (255, 165, 0)
    else:
        direction = "STRAIGHT"
        color = (0, 255, 0)
    cv2.putText(vis, direction, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return vis


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='AV Client - Improved Control')
    parser.add_argument('port', nargs='?', type=int, default=11000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--timeout', type=float, default=5.0)
    args = parser.parse_args()
    
    # Fixed speed settings - change here manually
    MAX_SPEED = 65
    MIN_SPEED = 20
    
    # Initialize controllers
    road_detector = RoadDetector()
    speed_controller = PredictiveSpeedController(
        max_speed=MAX_SPEED, 
        min_speed=MIN_SPEED
    )
    steering_controller = PurePursuitSteering()
    traffic_detector = create_detector_for_simulation()
    turn_controller = TurnController()
    
    print(f"Speed range: {MIN_SPEED} - {MAX_SPEED}")
    print("Traffic signal detection: ENABLED")
    print("Turn execution: ENABLED")
    print("Press 'q' to quit\n")
    
    try:
        with AVClient(args.host, args.port, args.timeout) as client:
            while True:
                # Get images
                raw = client.get_raw_image()
                segmented = client.get_segmented_image()
                client.get_state_data()
                
                # Detect road at multiple points
                road_points, weighted_offset, curvature = road_detector.detect(segmented)
                
                # Detect traffic signals (use both raw and segmented)
                traffic_results = traffic_detector.detect(raw, segmented)
                
                # Calculate steering
                angle = steering_controller.compute(
                    weighted_offset, 
                    road_points, 
                    segmented.shape[1],
                    curvature
                )
                
                # Calculate speed (predictive)
                speed = speed_controller.compute(angle, curvature)
                
                # =============================================================
                # TURN CONTROLLER - Execute turns based on signs
                # =============================================================
                angle, speed = turn_controller.update(
                    angle, speed, traffic_results, segmented
                )
                
                # =============================================================
                # TRAFFIC SIGNAL RESPONSE (when not turning)
                # =============================================================
                SIGN_SPEED = 30
                
                if traffic_results['sign_detected'] and not turn_controller.is_turning():
                    speed = min(speed, SIGN_SPEED)
                
                # Send control
                client.set_control(speed=speed, angle=angle)
                
                # Display
                vis = draw_visualization(segmented, angle, speed, road_points, curvature)
                vis = turn_controller.draw_status(vis)  # Add turn status
                
                # Draw traffic detection on raw image
                raw_with_traffic = traffic_detector.draw_detections(raw, traffic_results)
                
                cv2.imshow('Camera', raw_with_traffic)
                cv2.imshow('Control', vis)
                
                if cv2.waitKey(1) == ord('q'):
                    break
                    
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()