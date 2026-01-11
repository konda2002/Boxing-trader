"""Main pipeline orchestrator for boxing punch detection."""

import argparse
import sys
import time
from typing import Optional

from src.capture.stream import VideoCapture
from src.detection.pose import PoseEstimator
from src.detection.boxer import BoxerTracker
from src.detection.punch import PunchDetector
from src.scoring.impact import ImpactScorer
from src.signals.emitter import SignalEmitter


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Boxing punch detection for trading signals",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local video file
  python -m src.main video.mp4 --left "Canelo" --right "Crawford"

  # YouTube stream
  python -m src.main "https://youtube.com/watch?v=xyz" --left "Canelo" --right "Crawford"

  # Adjust sensitivity
  python -m src.main video.mp4 --left "A" --right "B" --threshold 0.5

  # Debug mode (show all punches including missed/blocked)
  python -m src.main video.mp4 --left "A" --right "B" --verbose
        """
    )

    parser.add_argument(
        "source",
        help="Video source: YouTube URL or local file path"
    )
    parser.add_argument(
        "--left",
        required=True,
        help="Name of boxer in left corner"
    )
    parser.add_argument(
        "--right",
        required=True,
        help="Name of boxer in right corner"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Impact threshold for 'hard' punch (0-1, default: 0.6)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target frames per second (default: 30)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show all punches including missed, blocked, and soft hits"
    )

    return parser.parse_args()


def run_pipeline(
    source: str,
    left_boxer: str,
    right_boxer: str,
    threshold: float = 0.6,
    target_fps: int = 30,
    verbose: bool = False
) -> None:
    """
    Run the punch detection pipeline.

    Args:
        source: Video source (URL or file path)
        left_boxer: Name of boxer in left corner
        right_boxer: Name of boxer in right corner
        threshold: Impact threshold for hard punches
        target_fps: Target frames per second
        verbose: If True, show all punches including missed/blocked
    """
    print(f"\nBoxing Punch Detector")
    print("=" * 50)
    print(f"Source: {source}")
    print(f"Left corner:  {left_boxer}")
    print(f"Right corner: {right_boxer}")
    print(f"Hard punch threshold: {threshold}")
    if verbose:
        print(f"Verbose mode: ON (showing all punches)")
    print("=" * 50)
    print("\nInitializing...")

    # Initialize components
    capture = VideoCapture(source, target_fps=target_fps)
    pose_estimator = PoseEstimator()
    boxer_tracker = BoxerTracker(left_boxer, right_boxer)
    punch_detector = PunchDetector()
    impact_scorer = ImpactScorer(hard_threshold=threshold)
    signal_emitter = SignalEmitter(verbose=verbose)

    print("Starting analysis... Press Ctrl+C to stop.\n")

    frame_count = 0
    start_time = time.time()

    try:
        with capture:
            for frame in capture.frames():
                frame_count += 1

                # Estimate poses for both boxers
                left_pose, right_pose = pose_estimator.estimate(frame.image)

                # Update boxer tracking
                boxer_tracker.update(left_pose, right_pose)

                # Update pose history for reaction scoring
                impact_scorer.update_history(boxer_tracker.left)
                impact_scorer.update_history(boxer_tracker.right)

                # Detect punches from both boxers
                punches = []
                punches.extend(punch_detector.detect(
                    boxer_tracker.left,
                    boxer_tracker.right,
                    frame.timestamp
                ))
                punches.extend(punch_detector.detect(
                    boxer_tracker.right,
                    boxer_tracker.left,
                    frame.timestamp
                ))

                # Score and emit signals for punches
                for punch in punches:
                    scored = impact_scorer.score(punch)
                    signal_emitter.emit(scored)

                # Progress indicator every 100 frames
                if frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    stats = signal_emitter.get_stats()
                    print(f"[Progress] Frame {frame_count}, "
                          f"FPS: {fps:.1f}, "
                          f"Signals: {stats['signals']}, "
                          f"Missed: {stats['missed']}, "
                          f"Blocked: {stats['blocked']}")

    except KeyboardInterrupt:
        print("\n\nStopped by user.")
    finally:
        pose_estimator.close()

    # Print summary
    elapsed = time.time() - start_time
    stats = signal_emitter.get_stats()

    print("\n" + "=" * 50)
    print("Session Summary")
    print("=" * 50)
    print(f"Frames processed: {frame_count}")
    print(f"Duration: {elapsed:.1f}s")
    print(f"Average FPS: {frame_count / elapsed if elapsed > 0 else 0:.1f}")
    print("-" * 50)
    print("Punch Statistics:")
    print(f"  Trade signals (hard landed): {stats['signals']}")
    print(f"  Missed punches:              {stats['missed']}")
    print(f"  Blocked punches:             {stats['blocked']}")
    total_thrown = stats['signals'] + stats['missed'] + stats['blocked']
    if total_thrown > 0:
        accuracy = stats['signals'] / total_thrown * 100
        print(f"  Landing rate:                {accuracy:.1f}%")
    print("=" * 50)


def main():
    """Main entry point."""
    args = parse_args()

    try:
        run_pipeline(
            source=args.source,
            left_boxer=args.left,
            right_boxer=args.right,
            threshold=args.threshold,
            target_fps=args.fps,
            verbose=args.verbose
        )
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
