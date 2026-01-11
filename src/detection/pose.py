"""Pose estimation using MediaPipe."""

import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import Optional, List


# MediaPipe landmark indices
class Landmarks:
    """MediaPipe pose landmark indices."""
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    NOSE = 0


@dataclass
class Point:
    """A 2D point with confidence."""
    x: float
    y: float
    confidence: float

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass
class BoxerPose:
    """Pose data for a single boxer."""
    left_shoulder: Optional[Point] = None
    right_shoulder: Optional[Point] = None
    left_elbow: Optional[Point] = None
    right_elbow: Optional[Point] = None
    left_wrist: Optional[Point] = None
    right_wrist: Optional[Point] = None
    left_hip: Optional[Point] = None
    right_hip: Optional[Point] = None
    nose: Optional[Point] = None

    def is_valid(self) -> bool:
        """Check if we have enough landmarks for punch detection."""
        required = [
            self.left_shoulder, self.right_shoulder,
            self.left_wrist, self.right_wrist,
            self.nose
        ]
        return all(p is not None and p.confidence > 0.5 for p in required)

    def get_center_x(self) -> float:
        """Get the horizontal center of the boxer."""
        if self.left_shoulder and self.right_shoulder:
            return (self.left_shoulder.x + self.right_shoulder.x) / 2
        return 0.5


class PoseEstimator:
    """Estimates poses for both boxers in a frame."""

    def __init__(self, min_detection_confidence: float = 0.5):
        """
        Initialize pose estimator.

        Args:
            min_detection_confidence: Minimum confidence for pose detection
        """
        self.mp_pose = mp.solutions.pose
        self.min_confidence = min_detection_confidence

        # Create two pose detectors - one for each half of the frame
        self.pose_left = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )
        self.pose_right = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )

    def _extract_pose(self, landmarks, offset_x: float = 0) -> BoxerPose:
        """Extract BoxerPose from MediaPipe landmarks."""
        def get_point(idx: int) -> Optional[Point]:
            if landmarks is None:
                return None
            lm = landmarks.landmark[idx]
            return Point(
                x=lm.x + offset_x,  # Adjust x for frame offset
                y=lm.y,
                confidence=lm.visibility
            )

        return BoxerPose(
            left_shoulder=get_point(Landmarks.LEFT_SHOULDER),
            right_shoulder=get_point(Landmarks.RIGHT_SHOULDER),
            left_elbow=get_point(Landmarks.LEFT_ELBOW),
            right_elbow=get_point(Landmarks.RIGHT_ELBOW),
            left_wrist=get_point(Landmarks.LEFT_WRIST),
            right_wrist=get_point(Landmarks.RIGHT_WRIST),
            left_hip=get_point(Landmarks.LEFT_HIP),
            right_hip=get_point(Landmarks.RIGHT_HIP),
            nose=get_point(Landmarks.NOSE),
        )

    def estimate(self, frame: np.ndarray) -> tuple[Optional[BoxerPose], Optional[BoxerPose]]:
        """
        Estimate poses for both boxers.

        Splits frame in half and runs pose estimation on each side.

        Args:
            frame: BGR image from video capture

        Returns:
            Tuple of (left_boxer_pose, right_boxer_pose)
        """
        height, width = frame.shape[:2]
        mid_x = width // 2

        # Split frame into left and right halves
        left_half = frame[:, :mid_x]
        right_half = frame[:, mid_x:]

        # Convert to RGB for MediaPipe
        left_rgb = left_half[:, :, ::-1]
        right_rgb = right_half[:, :, ::-1]

        # Run pose estimation on each half
        left_results = self.pose_left.process(left_rgb)
        right_results = self.pose_right.process(right_rgb)

        # Extract poses with x-offset adjustment
        left_pose = None
        right_pose = None

        if left_results.pose_landmarks:
            left_pose = self._extract_pose(left_results.pose_landmarks, offset_x=0)
            # Scale x coordinates to full frame (left half is 0-0.5)
            self._scale_pose_x(left_pose, scale=0.5, offset=0)

        if right_results.pose_landmarks:
            right_pose = self._extract_pose(right_results.pose_landmarks, offset_x=0)
            # Scale x coordinates to full frame (right half is 0.5-1.0)
            self._scale_pose_x(right_pose, scale=0.5, offset=0.5)

        return left_pose, right_pose

    def _scale_pose_x(self, pose: BoxerPose, scale: float, offset: float) -> None:
        """Scale and offset x coordinates of all points in a pose."""
        for attr in ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                     'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'nose']:
            point = getattr(pose, attr)
            if point is not None:
                point.x = point.x * scale + offset

    def close(self) -> None:
        """Release resources."""
        self.pose_left.close()
        self.pose_right.close()
