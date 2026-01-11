"""Punch detection from pose data with contact detection."""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List
from enum import Enum
from .pose import BoxerPose, Point
from .boxer import TrackedBoxer


class PunchType(Enum):
    """Types of punches."""
    JAB = "jab"
    CROSS = "cross"
    HOOK = "hook"
    UPPERCUT = "uppercut"
    UNKNOWN = "unknown"


class LandingZone(Enum):
    """Where the punch landed."""
    HEAD = "head"
    BODY = "body"
    BLOCKED = "blocked"
    MISSED = "missed"


@dataclass
class Punch:
    """A detected punch."""
    puncher: TrackedBoxer
    target: TrackedBoxer
    punch_type: PunchType
    arm: str  # "left" or "right"
    velocity: float  # Normalized velocity of the punch
    extension: float  # How extended the arm is (0-1)
    toward_opponent: bool  # Whether punch was directed at opponent
    timestamp: float
    # Contact detection fields
    landed: bool  # Did the punch actually connect?
    landing_zone: LandingZone  # Where it landed (or why it didn't)
    contact_distance: float  # How close wrist got to target (lower = closer)


class PunchDetector:
    """Detects punches from boxer pose sequences."""

    # Distance thresholds (normalized coordinates, 0-1 scale)
    HEAD_CONTACT_THRESHOLD = 0.12  # Wrist within 12% of frame to head = contact
    BODY_CONTACT_THRESHOLD = 0.15  # Wrist within 15% of frame to body = contact
    GUARD_THRESHOLD = 0.08  # Opponent's wrist within 8% of their face = guarding

    def __init__(
        self,
        velocity_threshold: float = 0.05,
        extension_threshold: float = 0.7,
        cooldown_frames: int = 5
    ):
        """
        Initialize punch detector.

        Args:
            velocity_threshold: Minimum wrist velocity to consider a punch
            extension_threshold: Minimum arm extension (0-1) to consider a punch
            cooldown_frames: Frames to wait before detecting another punch from same arm
        """
        self.velocity_threshold = velocity_threshold
        self.extension_threshold = extension_threshold
        self.cooldown_frames = cooldown_frames

        # Track cooldown per boxer per arm
        self.cooldowns: dict[str, dict[str, int]] = {}

    def _calculate_velocity(self, current: Optional[Point], previous: Optional[Point]) -> float:
        """Calculate velocity between two points."""
        if current is None or previous is None:
            return 0.0
        dx = current.x - previous.x
        dy = current.y - previous.y
        return np.sqrt(dx * dx + dy * dy)

    def _calculate_extension(self, pose: BoxerPose, arm: str) -> float:
        """
        Calculate arm extension (0-1).

        Fully bent = 0, fully extended = 1
        """
        if arm == "left":
            shoulder = pose.left_shoulder
            elbow = pose.left_elbow
            wrist = pose.left_wrist
        else:
            shoulder = pose.right_shoulder
            elbow = pose.right_elbow
            wrist = pose.right_wrist

        if not all([shoulder, elbow, wrist]):
            return 0.0

        # Calculate distances
        shoulder_to_elbow = self._distance(shoulder, elbow)
        elbow_to_wrist = self._distance(elbow, wrist)
        shoulder_to_wrist = self._distance(shoulder, wrist)

        # Max extension is when arm is straight
        max_extension = shoulder_to_elbow + elbow_to_wrist
        if max_extension == 0:
            return 0.0

        return min(1.0, shoulder_to_wrist / max_extension)

    def _distance(self, p1: Point, p2: Point) -> float:
        """Calculate distance between two points."""
        dx = p1.x - p2.x
        dy = p1.y - p2.y
        return np.sqrt(dx * dx + dy * dy)

    def _is_toward_opponent(self, puncher: BoxerPose, target: BoxerPose, arm: str) -> bool:
        """Check if punch is directed toward opponent."""
        wrist = puncher.left_wrist if arm == "left" else puncher.right_wrist
        shoulder = puncher.left_shoulder if arm == "left" else puncher.right_shoulder

        if not all([wrist, shoulder, target.nose]):
            return False

        # Direction from shoulder to wrist
        punch_dir_x = wrist.x - shoulder.x

        # Direction from puncher to target
        target_dir_x = target.nose.x - shoulder.x

        # Punch is toward opponent if they're in the same horizontal direction
        return (punch_dir_x > 0) == (target_dir_x > 0)

    def _is_guarding(self, target: BoxerPose) -> bool:
        """
        Check if opponent is in guard position (hands protecting face).

        Returns True if either hand is near the face.
        """
        if not target.nose:
            return False

        # Check if either wrist is near the face
        for wrist in [target.left_wrist, target.right_wrist]:
            if wrist:
                dist = self._distance(wrist, target.nose)
                if dist < self.GUARD_THRESHOLD:
                    return True

        return False

    def _get_body_center(self, pose: BoxerPose) -> Optional[Point]:
        """Get the center of the body (between shoulders and hips)."""
        points = []
        for p in [pose.left_shoulder, pose.right_shoulder, pose.left_hip, pose.right_hip]:
            if p:
                points.append(p)

        if not points:
            return None

        avg_x = sum(p.x for p in points) / len(points)
        avg_y = sum(p.y for p in points) / len(points)
        avg_conf = sum(p.confidence for p in points) / len(points)

        return Point(x=avg_x, y=avg_y, confidence=avg_conf)

    def _check_contact(
        self,
        puncher_wrist: Point,
        target: BoxerPose
    ) -> tuple[bool, LandingZone, float]:
        """
        Check if punch made contact and where.

        Returns:
            Tuple of (landed, landing_zone, contact_distance)
        """
        # Calculate distances to head and body
        head_dist = float('inf')
        body_dist = float('inf')

        if target.nose:
            head_dist = self._distance(puncher_wrist, target.nose)

        body_center = self._get_body_center(target)
        if body_center:
            body_dist = self._distance(puncher_wrist, body_center)

        min_dist = min(head_dist, body_dist)

        # Check if guarding (blocks the punch)
        is_guarding = self._is_guarding(target)

        # Determine landing zone
        if head_dist <= self.HEAD_CONTACT_THRESHOLD:
            if is_guarding:
                return False, LandingZone.BLOCKED, head_dist
            return True, LandingZone.HEAD, head_dist

        if body_dist <= self.BODY_CONTACT_THRESHOLD:
            # Body shots are harder to block
            return True, LandingZone.BODY, body_dist

        # Punch missed
        return False, LandingZone.MISSED, min_dist

    def _classify_punch(self, pose: BoxerPose, arm: str) -> PunchType:
        """Classify the type of punch based on arm position."""
        if arm == "left":
            wrist = pose.left_wrist
            elbow = pose.left_elbow
            shoulder = pose.left_shoulder
        else:
            wrist = pose.right_wrist
            elbow = pose.right_elbow
            shoulder = pose.right_shoulder

        if not all([wrist, elbow, shoulder]):
            return PunchType.UNKNOWN

        # Uppercut: wrist moving up significantly
        if wrist.y < elbow.y - 0.05:  # Wrist above elbow
            return PunchType.UPPERCUT

        # Hook: elbow bent and wrist moving laterally
        extension = self._calculate_extension(pose, arm)
        if extension < 0.6:
            return PunchType.HOOK

        # Jab vs Cross: based on which arm
        if arm == "left":
            return PunchType.JAB
        else:
            return PunchType.CROSS

    def _get_cooldown_key(self, boxer: TrackedBoxer) -> str:
        """Get unique key for boxer cooldown tracking."""
        return boxer.config.name

    def _is_on_cooldown(self, boxer: TrackedBoxer, arm: str) -> bool:
        """Check if arm is on cooldown."""
        key = self._get_cooldown_key(boxer)
        if key not in self.cooldowns:
            return False
        return self.cooldowns.get(key, {}).get(arm, 0) > 0

    def _set_cooldown(self, boxer: TrackedBoxer, arm: str) -> None:
        """Set cooldown for arm."""
        key = self._get_cooldown_key(boxer)
        if key not in self.cooldowns:
            self.cooldowns[key] = {}
        self.cooldowns[key][arm] = self.cooldown_frames

    def _tick_cooldowns(self) -> None:
        """Decrease all cooldowns by 1."""
        for boxer_key in self.cooldowns:
            for arm in self.cooldowns[boxer_key]:
                if self.cooldowns[boxer_key][arm] > 0:
                    self.cooldowns[boxer_key][arm] -= 1

    def detect(
        self,
        puncher: TrackedBoxer,
        target: TrackedBoxer,
        timestamp: float
    ) -> List[Punch]:
        """
        Detect punches thrown by a boxer.

        Args:
            puncher: The boxer potentially throwing punches
            target: The opponent
            timestamp: Current frame timestamp

        Returns:
            List of detected punches (only those that landed)
        """
        punches = []
        current = puncher.current_pose
        previous = puncher.previous_pose

        if not current or not current.is_valid():
            return punches

        if not previous or not previous.is_valid():
            return punches

        target_pose = target.current_pose
        if not target_pose:
            return punches

        # Check each arm
        for arm in ["left", "right"]:
            if self._is_on_cooldown(puncher, arm):
                continue

            # Get wrist points
            if arm == "left":
                current_wrist = current.left_wrist
                previous_wrist = previous.left_wrist
            else:
                current_wrist = current.right_wrist
                previous_wrist = previous.right_wrist

            if not current_wrist:
                continue

            # Calculate metrics
            velocity = self._calculate_velocity(current_wrist, previous_wrist)
            extension = self._calculate_extension(current, arm)
            toward_opponent = self._is_toward_opponent(current, target_pose, arm)

            # Detect punch if thresholds met
            if (velocity >= self.velocity_threshold and
                extension >= self.extension_threshold and
                toward_opponent):

                # Check if punch actually landed
                landed, landing_zone, contact_dist = self._check_contact(
                    current_wrist, target_pose
                )

                punch_type = self._classify_punch(current, arm)

                punches.append(Punch(
                    puncher=puncher,
                    target=target,
                    punch_type=punch_type,
                    arm=arm,
                    velocity=velocity,
                    extension=extension,
                    toward_opponent=toward_opponent,
                    timestamp=timestamp,
                    landed=landed,
                    landing_zone=landing_zone,
                    contact_distance=contact_dist
                ))

                self._set_cooldown(puncher, arm)

        self._tick_cooldowns()
        return punches
