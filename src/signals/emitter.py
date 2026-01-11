"""Trade signal emission."""

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from src.scoring.impact import ScoredPunch
from src.detection.punch import LandingZone


@dataclass
class TradeSignal:
    """A trade signal to emit."""
    timestamp: datetime
    puncher_name: str
    target_name: str
    impact_score: float
    punch_type: str
    landing_zone: str
    action_buy: str
    action_sell: str


class SignalEmitter:
    """Emits trade signals for hard punches that land."""

    def __init__(
        self,
        callback: Optional[Callable[[TradeSignal], None]] = None,
        verbose: bool = False
    ):
        """
        Initialize signal emitter.

        Args:
            callback: Optional callback function to call with each signal.
                      If None, signals are just printed to console.
            verbose: If True, also print missed/blocked punches for debugging
        """
        self.callback = callback
        self.verbose = verbose
        self.signal_count = 0
        self.missed_count = 0
        self.blocked_count = 0

    def emit(self, scored_punch: ScoredPunch) -> Optional[TradeSignal]:
        """
        Emit a trade signal for a hard punch that landed.

        Args:
            scored_punch: The scored punch to emit signal for

        Returns:
            TradeSignal if emitted, None if punch didn't land or wasn't hard
        """
        punch = scored_punch.punch

        # Track missed/blocked for stats
        if not punch.landed:
            if punch.landing_zone == LandingZone.MISSED:
                self.missed_count += 1
                if self.verbose:
                    print(f"  [MISS] {punch.puncher.config.name} {punch.punch_type.value} missed")
            elif punch.landing_zone == LandingZone.BLOCKED:
                self.blocked_count += 1
                if self.verbose:
                    print(f"  [BLOCKED] {punch.puncher.config.name} {punch.punch_type.value} blocked")
            return None

        # Only emit for hard punches
        if not scored_punch.is_hard:
            if self.verbose:
                print(f"  [SOFT] {punch.puncher.config.name} {punch.punch_type.value} "
                      f"to {punch.landing_zone.value} (impact: {scored_punch.impact_score:.2f})")
            return None

        signal = TradeSignal(
            timestamp=datetime.now(),
            puncher_name=punch.puncher.config.name,
            target_name=punch.target.config.name,
            impact_score=scored_punch.impact_score,
            punch_type=punch.punch_type.value,
            landing_zone=punch.landing_zone.value,
            action_buy=punch.puncher.config.name,
            action_sell=punch.target.config.name,
        )

        self.signal_count += 1

        if self.callback:
            self.callback(signal)
        else:
            self._print_signal(signal, scored_punch)

        return signal

    def _print_signal(self, signal: TradeSignal, scored: ScoredPunch) -> None:
        """Print trade signal to console."""
        time_str = signal.timestamp.strftime("%H:%M:%S.%f")[:-3]

        # Landing zone indicator
        zone_icon = "HEAD" if signal.landing_zone == "head" else "BODY"

        print()
        print("=" * 50)
        print(f"  TRADE SIGNAL #{self.signal_count} @ {time_str}")
        print("-" * 50)
        print(f"  Puncher:  {signal.puncher_name}")
        print(f"  Hit:      {signal.target_name}")
        print(f"  Type:     {signal.punch_type.upper()}")
        print(f"  Landing:  {zone_icon}")
        print(f"  Impact:   {signal.impact_score:.2f} / 1.00")
        print("-" * 50)
        print(f"  -> BUY  {signal.action_buy}")
        print(f"  -> SELL {signal.action_sell}")
        print("=" * 50)
        print()

    def get_stats(self) -> dict:
        """Get punch statistics."""
        return {
            "signals": self.signal_count,
            "missed": self.missed_count,
            "blocked": self.blocked_count,
        }
