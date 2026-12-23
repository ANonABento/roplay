"""Ball trackers behind one interface (`BallTracker.poll(now)` in roplay.rally.schemas).

`SimBallTracker` is the twin's eyes, built to match the G2's: frames at 30 Hz with a random phase,
each available `latency` s after capture (JPEG decode + detect + triangulate), position noise that
grows with distance from the head (narrow-baseline stereo), and a ball only seen inside the head
camera's view. The robot's `StereoTracker` (head stereo pair -> HSV + circularity -> triangulate)
comes with the Robot-day capture (docs/research/ping_pong.md); it plugs in here unchanged.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np

from roplay.rally.schemas import BallObservation


class SimBallTracker:
    def __init__(self, truth: Callable[[], np.ndarray], head_table: np.ndarray, rate_hz: float = 30.0,
                 latency_s: float = 0.05, sigma0: float = 0.004, sigma_per_m2: float = 0.003,
                 max_range: float = 4.0, seed: int = 0):
        """truth(): the ball's true position (table frame) now; head_table: the head camera's
        position in the table frame. Noise sigma = sigma0 + sigma_per_m2 * range^2 (stereo depth)."""
        self.truth, self.head = truth, np.asarray(head_table, float)
        self.period, self.latency = 1.0 / rate_hz, latency_s
        self.sigma0, self.k, self.max_range = sigma0, sigma_per_m2, max_range
        self.rng = np.random.default_rng(seed)
        self.next_capture: Optional[float] = None
        self.pending: List[BallObservation] = []

    def capture(self, now: float) -> None:
        """Called by the twin every physics tick: takes a frame when one is due."""
        if self.next_capture is None:
            self.next_capture = now + self.rng.uniform(0, self.period)
        while now >= self.next_capture:
            p = self.truth()
            r = float(np.linalg.norm(p - self.head))
            if r <= self.max_range and p[2] > -0.05:  # in view (the table hides it below its top)
                s = self.sigma0 + self.k * r * r
                self.pending.append(BallObservation(stamp_s=self.next_capture, pos_table_m=p + self.rng.normal(0, s, 3),
                                                    cov_m2=np.eye(3) * s * s, confidence=0.95, source="sim"))
            self.next_capture += self.period

    def poll(self, now: float) -> List[BallObservation]:
        ready = [o for o in self.pending if o.stamp_s + self.latency <= now]
        self.pending = [o for o in self.pending if o.stamp_s + self.latency > now]
        return ready
