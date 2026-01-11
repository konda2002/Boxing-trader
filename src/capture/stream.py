"""Video stream capture from YouTube/local files."""

import subprocess
import cv2
import numpy as np
from typing import Generator, Optional
from dataclasses import dataclass


@dataclass
class Frame:
    """A single video frame with metadata."""
    image: np.ndarray
    timestamp: float
    frame_number: int


class VideoCapture:
    """Captures video frames from YouTube streams or local files."""

    def __init__(self, source: str, target_fps: int = 30):
        """
        Initialize video capture.

        Args:
            source: YouTube URL or path to local video file
            target_fps: Target frames per second to capture
        """
        self.source = source
        self.target_fps = target_fps
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_count = 0

    def _get_stream_url(self, youtube_url: str) -> str:
        """Extract direct stream URL from YouTube using yt-dlp."""
        cmd = [
            "yt-dlp",
            "-f", "best[height<=720]",  # 720p max for performance
            "-g",  # Get URL only
            youtube_url
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"yt-dlp failed: {result.stderr}")
        return result.stdout.strip()

    def _is_youtube_url(self, source: str) -> bool:
        """Check if source is a YouTube URL."""
        return "youtube.com" in source or "youtu.be" in source

    def open(self) -> None:
        """Open the video source."""
        if self._is_youtube_url(self.source):
            print(f"Extracting stream URL from YouTube...")
            stream_url = self._get_stream_url(self.source)
            self.cap = cv2.VideoCapture(stream_url)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        # Get actual FPS from source
        self.source_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.frame_skip = max(1, int(self.source_fps / self.target_fps))
        print(f"Source FPS: {self.source_fps}, capturing every {self.frame_skip} frame(s)")

    def close(self) -> None:
        """Release video capture resources."""
        if self.cap:
            self.cap.release()
            self.cap = None

    def frames(self) -> Generator[Frame, None, None]:
        """
        Generate video frames.

        Yields:
            Frame objects containing image data and metadata
        """
        if not self.cap:
            self.open()

        while True:
            ret, image = self.cap.read()
            if not ret:
                break

            self.frame_count += 1

            # Skip frames to match target FPS
            if self.frame_count % self.frame_skip != 0:
                continue

            timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            yield Frame(
                image=image,
                timestamp=timestamp,
                frame_number=self.frame_count
            )

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
