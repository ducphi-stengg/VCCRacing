"""
Turn Controller Module

Handles the logic for actually TURNING when a turn sign is detected.

Flow:
1. Sign detected (TURN_LEFT / TURN_RIGHT) → Remember it
2. Look for side road appearing
3. When side road found → Execute turn
4. After turn complete → Clear memory
"""

import cv2
import numpy as np
from enum import Enum
from typing import Tuple, Optional, Dict
from collections import deque


class TurnState(Enum):
    """State machine for turn execution."""
    NORMAL = "normal"              # No turn pending
    SIGN_DETECTED = "sign_detected"  # Sign seen, waiting for turn
    EXECUTING_TURN = "executing"   # Currently turning
    TURN_COMPLETE = "complete"     # Turn finished


class TurnController:
    """
    Controls the car to execute turns when signs are detected.
    
    Usage:
        controller = TurnController()
        
        # In main loop:
        angle, speed = controller.update(
            current_angle, current_speed, 
            traffic_results, segmented_image
        )
    """
    
    def __init__(self):
        # State
        self.state = TurnState.NORMAL
        self.pending_turn = None  # 'turn_left', 'turn_right', or None
        self.turn_start_time = None
        self.frames_since_sign = 0
        
        # Settings - ADJUST THESE
        self.turn_speed = 15           # Speed during turn (slower for sharp turns)
        self.turn_angle_left = -25     # Steering angle for left turn (MAX LEFT)
        self.turn_angle_right = 25     # Steering angle for right turn (MAX RIGHT)
        self.max_frames_to_wait = 150  # Max frames to wait for turn (cancel after)
        self.min_frames_before_turn = 8   # Min frames after sign before turning
        self.turn_duration_frames = 60    # How long to hold the turn (longer for sharp turns)
        
        # Road detection for finding side road
        self.road_lower = np.array([240, 10, 165])  # Magenta road
        self.road_upper = np.array([255, 35, 195])
        
        # History for detecting side road appearance
        self.left_road_history = deque(maxlen=10)
        self.right_road_history = deque(maxlen=10)
        
        # Turn execution counter
        self.turn_frames = 0
    
    def update(self, 
               current_angle: int, 
               current_speed: int,
               traffic_results: Dict,
               segmented_image: np.ndarray) -> Tuple[int, int]:
        """
        Update turn controller and return modified angle/speed.
        
        Args:
            current_angle: Current steering angle from road following
            current_speed: Current speed from speed controller
            traffic_results: Results from traffic detector
            segmented_image: Segmented image for side road detection
            
        Returns:
            (angle, speed): Modified steering angle and speed
        """
        
        # Detect side roads
        left_road, right_road = self._detect_side_roads(segmented_image)
        self.left_road_history.append(left_road)
        self.right_road_history.append(right_road)
        
        # State machine
        if self.state == TurnState.NORMAL:
            return self._state_normal(current_angle, current_speed, traffic_results)
        
        elif self.state == TurnState.SIGN_DETECTED:
            return self._state_sign_detected(current_angle, current_speed, segmented_image)
        
        elif self.state == TurnState.EXECUTING_TURN:
            return self._state_executing_turn(current_angle, current_speed)
        
        elif self.state == TurnState.TURN_COMPLETE:
            return self._state_turn_complete(current_angle, current_speed)
        
        return current_angle, current_speed
    
    def _state_normal(self, angle: int, speed: int, traffic_results: Dict) -> Tuple[int, int]:
        """Normal state - check for new signs."""
        
        if traffic_results['sign_detected']:
            sign_type = traffic_results['sign_type']
            
            if sign_type in ['turn_left', 'turn_right']:
                # New turn sign detected!
                self.pending_turn = sign_type
                self.state = TurnState.SIGN_DETECTED
                self.frames_since_sign = 0
                print(f"[TURN] Sign detected: {sign_type.upper()}")
                
                # Slow down immediately
                return angle, min(speed, self.turn_speed + 5)
        
        return angle, speed
    
    def _state_sign_detected(self, angle: int, speed: int, segmented: np.ndarray) -> Tuple[int, int]:
        """Sign detected - wait for side road and execute turn."""
        
        self.frames_since_sign += 1
        
        # Timeout - cancel if waiting too long
        if self.frames_since_sign > self.max_frames_to_wait:
            print("[TURN] Timeout - canceling turn")
            self._reset()
            return angle, speed
        
        # Slow down while waiting
        speed = min(speed, self.turn_speed)
        
        # Wait minimum frames before checking for turn
        if self.frames_since_sign < self.min_frames_before_turn:
            return angle, speed
        
        # Check if side road is available
        side_road_ready = self._check_side_road(segmented)
        
        if side_road_ready:
            print(f"[TURN] Side road detected! Executing {self.pending_turn.upper()}!")
            self.state = TurnState.EXECUTING_TURN
            self.turn_frames = 0
        
        return angle, speed
    
    def _check_side_road(self, segmented: np.ndarray) -> bool:
        """
        Check if the side road is ready for turning.
        Must see road pixels on the correct side for several frames.
        """
        if segmented is None:
            return False
        
        h, w = segmented.shape[:2]
        road_mask = cv2.inRange(segmented, self.road_lower, self.road_upper)
        
        if self.pending_turn == 'turn_left':
            # Look for road on LEFT side
            # Check left 35% of image, middle to bottom area
            left_region = road_mask[h//4:3*h//4, :int(w*0.35)]
            road_pixels = np.sum(left_region > 0)
            
            # Need significant road pixels
            min_pixels = 1000
            
            # Check history - road must be visible for multiple frames
            if road_pixels > min_pixels:
                self.left_road_history.append(True)
            else:
                self.left_road_history.append(False)
            
            # Need at least 5 consecutive frames with road visible
            if len(self.left_road_history) >= 5:
                recent = list(self.left_road_history)[-5:]
                if sum(recent) >= 4:  # At least 4 out of 5 frames
                    return True
            
            return False
        
        elif self.pending_turn == 'turn_right':
            # Look for road on RIGHT side
            right_region = road_mask[h//4:3*h//4, int(w*0.65):]
            road_pixels = np.sum(right_region > 0)
            
            min_pixels = 1000
            
            if road_pixels > min_pixels:
                self.right_road_history.append(True)
            else:
                self.right_road_history.append(False)
            
            if len(self.right_road_history) >= 5:
                recent = list(self.right_road_history)[-5:]
                if sum(recent) >= 4:
                    return True
            
            return False
        
        return False
    
    def _state_executing_turn(self, angle: int, speed: int) -> Tuple[int, int]:
        """Executing the turn - override steering."""
        
        self.turn_frames += 1
        
        # Set turn angle based on direction
        if self.pending_turn == 'turn_left':
            angle = self.turn_angle_left
        else:
            angle = self.turn_angle_right
        
        # Keep speed low during turn
        speed = self.turn_speed
        
        # Check if turn is complete
        if self.turn_frames >= self.turn_duration_frames:
            print("[TURN] Turn complete!")
            self.state = TurnState.TURN_COMPLETE
        
        return angle, speed
    
    def _state_turn_complete(self, angle: int, speed: int) -> Tuple[int, int]:
        """Turn complete - return to normal."""
        self._reset()
        return angle, speed
    
    def _detect_side_roads(self, segmented: np.ndarray) -> Tuple[bool, bool]:
        """
        Detect if there's a road on the left or right side.
        
        Returns:
            (left_road_exists, right_road_exists)
        """
        if segmented is None:
            return False, False
        
        h, w = segmented.shape[:2]
        
        # Create road mask
        road_mask = cv2.inRange(segmented, self.road_lower, self.road_upper)
        
        # Check left side (left 30% of image, middle height)
        left_region = road_mask[h//3:2*h//3, :w//4]
        left_road = np.sum(left_region > 0) > 500
        
        # Check right side (right 30% of image, middle height)
        right_region = road_mask[h//3:2*h//3, 3*w//4:]
        right_road = np.sum(right_region > 0) > 500
        
        return left_road, right_road
    
    def _reset(self):
        """Reset to normal state."""
        self.state = TurnState.NORMAL
        self.pending_turn = None
        self.frames_since_sign = 0
        self.turn_frames = 0
        self.left_road_history.clear()
        self.right_road_history.clear()
    
    def get_status(self) -> str:
        """Get current status for display."""
        if self.state == TurnState.NORMAL:
            return ""
        elif self.state == TurnState.SIGN_DETECTED:
            return f"WAITING: {self.pending_turn.upper()} ({self.frames_since_sign})"
        elif self.state == TurnState.EXECUTING_TURN:
            return f"TURNING: {self.pending_turn.upper()} ({self.turn_frames})"
        else:
            return "COMPLETE"
    
    def is_turning(self) -> bool:
        """Check if currently executing a turn."""
        return self.state == TurnState.EXECUTING_TURN
    
    def draw_status(self, image: np.ndarray) -> np.ndarray:
        """Draw turn status on image."""
        vis = image.copy()
        h = vis.shape[0]
        
        status = self.get_status()
        if status:
            # Background
            cv2.rectangle(vis, (5, h - 60), (250, h - 35), (0, 0, 0), -1)
            
            # Status text
            color = (0, 255, 255) if self.state == TurnState.SIGN_DETECTED else (0, 255, 0)
            cv2.putText(vis, status, (10, h - 42),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return vis