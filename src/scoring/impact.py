"""Impact scoring for punches."""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List
from collections import deque

from src.detection.punch import Punch, PunchType, LandingZone
from src.detection.pose import BoxerPose, Point
from src.detection.boxer import TrackedBoxer


@dataclass
class ScoredPunch:
    """A punch with impact score."""
    punch: Punch
    impact_score: float
    velocity_score: float
    extension_score: float
    reaction_score: float
    punch_type_score: float
    landing_zone_score: float
    is_hard: bool
    # Why punch didn't count (if applicable)
    skip_reason: Optional[str] = None


class ImpactScorer:
    """Scores punch impact to determine if it's a 'hard' punch."""

    # Weights for different factors
    VELOCITY_WEIGHT = 0.25
    EXTENSION_WEIGHT = 0.15
    REACTION_WEIGHT = 0.35  # Most important - opponent's reaction
    PUNCH_TYPE_WEIGHT = 0.10
    LANDING_ZONE_WEIGHT = 0.15  # Head shots score higher

    # Punch type power ratings
    PUNCH_TYPE_SCORES = {
        PunchType.JAB: 0.3,        # Light punch
        PunchType.CROSS: 0.8,      # Power punch
        PunchType.HOOK: 0.9,       # Power punch
        PunchType.UPPERCUT: 1.0,   # Most powerful
        PunchType.UNKNOWN: 0.5,
    }

    # Landing zone scores
    LANDING_ZONE_SCORES = {
        LandingZone.HEAD: 1.0,     # Head shots are most impactful
        LandingZone.BODY: 0.7,     # Body shots are solid
        LandingZone.BLOCKED: 0.0,  # Blocked = no impact
        LandingZone.MISSED: 0.0,   # Missed = no impact
    }

    def __init__(
        self,
        hard_threshold: float = 0.6,
        reaction_frames: int = 5,
        max_velocity: float = 0.15
    ):
        """
        Initialize impact scorer.

        Args:
            hard_threshold: Minimum score to classify as 'hard' punch
            reaction_frames: Number of frames to analyze for opponent reaction
            max_velocity: Maximum expected velocity for normalization
        """
        self.hard_threshold = hard_threshold
        self.reaction_frames = reaction_frames
        self.max_velocity = max_velocity

        # Store recent poses for reaction analysis
        self.pose_history: dict[str, deque[BoxerPose]] = {}

    def _get_pose_history(self, boxer: TrackedBoxer) -> deque[BoxerPose]:
        """Get pose history for a boxer."""
        key = boxer.config.name
        if key not in self.pose_history:
            self.pose_history[key] = deque(maxlen=self.reaction_frames + 5)
        return self.pose_history[key]

    def update_history(self, boxer: TrackedBoxer) -> None:
        """Update pose history for a boxer."""
        if boxer.current_pose:
            history = self._get_pose_history(boxer)
            history.append(boxer.current_pose)

    def _calculate_velocity_score(self, punch: Punch) -> float:
        """Score based on punch velocity."""
        normalized = min(1.0, punch.velocity / self.max_velocity)
        return normalized

    def _calculate_extension_score(self, punch: Punch) -> float:
        """Score based on arm extension at impact."""
        # Extension of 0.7+ is considered good
        return min(1.0, (punch.extension - 0.5) / 0.5) if punch.extension > 0.5 else 0.0

    def _calculate_reaction_score(self, punch: Punch) -> float:
        """
        Score based on opponent's reaction after punch.

        Looks for head/body movement indicating impact.
        """
        target = punch.target
        history = self._get_pose_history(target)

        if len(history) < 2:
            return 0.5  # Default if no history

        # Get poses before and after punch
        poses = list(history)
        if len(poses) < 3:
            return 0.5

        # Look at head movement (nose position change)
        head_movements = []
        for i in range(1, len(poses)):
            prev_pose = poses[i - 1]
            curr_pose = poses[i]

            if prev_pose.nose and curr_pose.nose:
                dx = abs(curr_pose.nose.x - prev_pose.nose.x)
                dy = abs(curr_pose.nose.y - prev_pose.nose.y)
                head_movements.append(np.sqrt(dx * dx + dy * dy))

        if not head_movements:
            return 0.5

        # Score based on maximum head movement
        max_movement = max(head_movements)
        # Normalize: 0.02 movement = 0.5 score, 0.05+ = 1.0 score
        score = min(1.0, max_movement / 0.05)
        return score

    def _calculate_punch_type_score(self, punch: Punch) -> float:
        """Score based on punch type."""
        return self.PUNCH_TYPE_SCORES.get(punch.punch_type, 0.5)

    def _calculate_landing_zone_score(self, punch: Punch) -> float:
        """Score based on where the punch landed."""
        return self.LANDING_ZONE_SCORES.get(punch.landing_zone, 0.0)

    def score(self, punch: Punch) -> ScoredPunch:
        """
        Calculate impact score for a punch.

        Args:
            punch: The detected punch

        Returns:
            ScoredPunch with impact score and component scores.
            Punches that missed or were blocked get score 0.
        """
        # Check if punch landed
        if not punch.landed:
            reason = f"Punch {punch.landing_zone.value}"
            return ScoredPunch(
                punch=punch,
                impact_score=0.0,
                velocity_score=0.0,
                extension_score=0.0,
                reaction_score=0.0,
                punch_type_score=0.0,
                landing_zone_score=0.0,
                is_hard=False,
                skip_reason=reason
            )

        # Calculate component scores
        velocity_score = self._calculate_velocity_score(punch)
        extension_score = self._calculate_extension_score(punch)
        reaction_score = self._calculate_reaction_score(punch)
        punch_type_score = self._calculate_punch_type_score(punch)
        landing_zone_score = self._calculate_landing_zone_score(punch)

        # Calculate weighted impact score
        impact_score = (
            velocity_score * self.VELOCITY_WEIGHT +
            extension_score * self.EXTENSION_WEIGHT +
            reaction_score * self.REACTION_WEIGHT +
            punch_type_score * self.PUNCH_TYPE_WEIGHT +
            landing_zone_score * self.LANDING_ZONE_WEIGHT
        )

        return ScoredPunch(
            punch=punch,
            impact_score=impact_score,
            velocity_score=velocity_score,
            extension_score=extension_score,
            reaction_score=reaction_score,
            punch_type_score=punch_type_score,
            landing_zone_score=landing_zone_score,
            is_hard=impact_score >= self.hard_threshold,
            skip_reason=None
        )
