"""Boxer identification and tracking."""

from dataclasses import dataclass
from typing import Optional
from .pose import BoxerPose


@dataclass
class BoxerConfig:
    """Configuration for a boxer."""
    name: str
    corner: str  # "left" or "right"


@dataclass
class TrackedBoxer:
    """A boxer being tracked across frames."""
    config: BoxerConfig
    current_pose: Optional[BoxerPose] = None
    previous_pose: Optional[BoxerPose] = None


class BoxerTracker:
    """Tracks and identifies boxers across frames."""

    def __init__(self, left_boxer: str, right_boxer: str):
        """
        Initialize boxer tracker.

        Args:
            left_boxer: Name of boxer starting in left corner
            right_boxer: Name of boxer starting in right corner
        """
        self.left = TrackedBoxer(
            config=BoxerConfig(name=left_boxer, corner="left")
        )
        self.right = TrackedBoxer(
            config=BoxerConfig(name=right_boxer, corner="right")
        )
        self.swapped = False  # Track if boxers have swapped sides

    def update(self, left_pose: Optional[BoxerPose], right_pose: Optional[BoxerPose]) -> None:
        """
        Update boxer poses from new frame.

        Args:
            left_pose: Pose detected in left half of frame
            right_pose: Pose detected in right half of frame
        """
        # Store previous poses
        self.left.previous_pose = self.left.current_pose
        self.right.previous_pose = self.right.current_pose

        # Check for potential camera switch (boxers swap sides)
        if self._detect_swap(left_pose, right_pose):
            self.swapped = not self.swapped

        # Assign poses based on current swap state
        if self.swapped:
            self.left.current_pose = right_pose
            self.right.current_pose = left_pose
        else:
            self.left.current_pose = left_pose
            self.right.current_pose = right_pose

    def _detect_swap(self, left_pose: Optional[BoxerPose], right_pose: Optional[BoxerPose]) -> bool:
        """
        Detect if boxers have swapped sides (camera angle change).

        Returns True if a swap is detected.
        """
        # Simple heuristic: if we had poses before and they suddenly appear
        # on opposite sides with high confidence, it's likely a camera switch
        # For now, we don't auto-detect swaps - user can manually indicate
        return False

    def get_boxer_by_name(self, name: str) -> Optional[TrackedBoxer]:
        """Get a boxer by name."""
        if self.left.config.name.lower() == name.lower():
            return self.left
        if self.right.config.name.lower() == name.lower():
            return self.right
        return None

    def get_opponent(self, boxer: TrackedBoxer) -> TrackedBoxer:
        """Get the opponent of a boxer."""
        return self.right if boxer == self.left else self.left
