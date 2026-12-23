"""A gesture's phases, found in the motion itself: a lead-in, repeated cycles, a lead-out (or one stroke).

A person's wave waves eight times; a robot that has to play it slower should take two of those cycles, not all
eight. To do that without knowing what a "wave" is, the motion is searched for a rhythm:

1. **Is it repeated?** The autocorrelation of the joint velocities (all joints together, over the part where the
   gesture is fully in force) has a clear peak at one lag: that lag is the period, the peak's height is how
   strongly the motion repeats (`strength`, 0..1). Under PERIODIC_MIN, or fewer than MIN_CYCLES cycles fit in
   the motion: one stroke, no cycles (a nod, a bow).
2. **Where are the cycles?** The motion is band-passed around the period's frequency and projected on its main
   direction (its first principal component): one number that rises and falls once per cycle. Where its
   envelope (Hilbert) is at least ENVELOPE_ON of its peak the person is cycling; each cycle runs from one
   turning point of that number to the next (a turning point is where the joints are slowest, so a cut there
   joins smoothly).
3. **The phases**: lead-in = from the start to the first turning point, the cycles, lead-out = from the last
   turning point to the end.

Everything is in frames of the signal handed in (the retargeted joint track on the source's clock: what is cut
is what the robot plays). Nothing here knows a gesture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# The fastest rhythm looked for: the track is low-passed at roplay.factory.gesture.body.SMOOTH_HZ (4 Hz), so a
# shorter period is the filter's ripple, not the person's rhythm (a fast hand wave is 3-4 Hz: 0.25-0.33 s)
PERIOD_MIN_S = 0.2
MIN_CYCLES = 2  # a "repeated" motion repeats: at least two cycles fit in it
# How strongly a motion must repeat to be cut into cycles: the autocorrelation peak of its joint velocities. A
# stated bar between the clips of the 12-09 set, measured on their retargeted joint tracks (12-10): the hand wave
# 0.51 and the head shake 0.84 repeat; look_around (two slow looks) 0.28-0.29, sad 0.18, and the nod, bow,
# shrug, thinking, happy, point 0.00-0.06 do not
PERIODIC_MIN = 0.35
BAND_SHARE = 0.35  # the band-pass keeps the period's frequency +- this share of it
BAND_ORDER = 2
# the person is cycling where the band's envelope is at least this share of its peak (a person's wave fades: in
# CMU 111_37 the hand's swing halves within 1 s of its strongest and goes on at that size for another second)
ENVELOPE_ON = 0.3
# turning points closer than this share of the period are one turning point (ripple on a slow reversal)
PEAK_SPACING_SHARE = 0.6


@dataclass
class Phases:
    """Frame indices into the signal (the composed track is cut at these)."""
    n: int  # frames in the signal
    fps: float
    period_s: Optional[float]  # None: no rhythm found
    strength: float  # 0..1, the autocorrelation peak at the period
    bounds: List[int] = field(default_factory=list)  # turning points: cycle k is bounds[k] .. bounds[k + 1]
    active: Tuple[int, int] = (0, 0)  # the frames searched (where the gesture is fully in force)
    why: str = ""  # in words: why it is or is not cut into cycles

    @property
    def cycles(self) -> int:
        return max(0, len(self.bounds) - 1)

    @property
    def periodic(self) -> bool:
        return self.cycles >= MIN_CYCLES

    @property
    def lead_in(self) -> Tuple[int, int]:
        return (0, self.bounds[0]) if self.periodic else (0, self.n - 1)

    @property
    def lead_out(self) -> Tuple[int, int]:
        return (self.bounds[-1], self.n - 1) if self.periodic else (self.n - 1, self.n - 1)

    def to_json(self) -> Dict[str, Any]:
        return {"periodic": self.periodic, "cycles": self.cycles, "period_s": None if self.period_s is None else round(self.period_s, 3),
                "strength": round(self.strength, 3), "bounds": [int(b) for b in self.bounds], "active": [int(x) for x in self.active],
                "n": self.n, "fps": self.fps, "why": self.why}

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Phases":
        return cls(int(d["n"]), float(d["fps"]), d.get("period_s"), float(d.get("strength", 0.0)), [int(b) for b in d.get("bounds", [])],
                   tuple(int(x) for x in d.get("active", (0, 0))), str(d.get("why", "")))


def autocorrelation(V: np.ndarray, max_lag: int) -> np.ndarray:
    """(max_lag + 1,) the normalised autocorrelation of the multichannel signal V (T, C), summed over channels,
    each lag over its own overlap: r(k) = sum v(t) v(t + k) / sqrt(sum v(t)^2 sum v(t + k)^2)."""
    V = np.asarray(V, float)
    out = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        a, b = V[:len(V) - k], V[k:]
        den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
        out[k] = float(np.sum(a * b)) / den if den > 1e-12 else 0.0
    return out


def find_period(V: np.ndarray, fps: float) -> Tuple[Optional[float], float]:
    """(period s or None, strength): the lag of the autocorrelation's highest peak after its first fall below
    zero, between PERIOD_MIN_S and a span that fits MIN_CYCLES of it."""
    n = len(V)
    max_lag = int(n / MIN_CYCLES)
    lo = int(np.ceil(PERIOD_MIN_S * fps))
    if max_lag <= lo + 1:
        return None, 0.0
    r = autocorrelation(V, max_lag)
    below = np.flatnonzero(r < 0.0)
    if not len(below):
        return None, 0.0
    start = max(lo, int(below[0]))
    if start >= max_lag:
        return None, 0.0
    k = start + int(np.argmax(r[start:max_lag + 1]))
    if k >= max_lag:  # (still rising at the edge: no peak inside the span)
        return None, float(max(0.0, r[k]))
    return k / fps, float(max(0.0, r[k]))


def find_phases(X: np.ndarray, fps: float, active: Optional[Tuple[int, int]] = None) -> Phases:
    """The phases of the (T, C) signal X at fps (module doc). active: the frames to search (default: all)."""
    from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

    X = np.asarray(X, float)
    T = len(X)
    a, b = (0, T - 1) if active is None else (int(active[0]), int(active[1]))
    none = lambda why, period=None, s=0.0: Phases(T, fps, period, s, [], (a, b), why)  # noqa: E731
    if b - a < 4 or not X.shape[1]:
        return none("too short to look for a rhythm")
    seg = X[a:b + 1]
    V = np.gradient(seg, axis=0) * fps
    period, strength = find_period(V, fps)
    if period is None:
        return none("no rhythm: the motion does not repeat", None, strength)
    if strength < PERIODIC_MIN:
        return none(f"one stroke: the motion repeats only weakly (autocorrelation {strength:.2f} at {period:.2f} s, "
                    f"under {PERIODIC_MIN})", period, strength)
    f0 = 1.0 / period
    nyq = fps / 2.0
    lo_hz, hi_hz = f0 * (1.0 - BAND_SHARE), min(f0 * (1.0 + BAND_SHARE), 0.95 * nyq)
    sos = butter(BAND_ORDER, [lo_hz, hi_hz], btype="bandpass", fs=fps, output="sos")
    centred = seg - seg.mean(axis=0)
    padlen = min(len(seg) - 1, 3 * (2 * BAND_ORDER + 1) * 2)
    band = sosfiltfilt(sos, centred, axis=0, padlen=padlen)
    # the band's main direction: one number per frame that rises and falls once per cycle
    _, _, vt = np.linalg.svd(band - band.mean(axis=0), full_matrices=False)
    p = band @ vt[0]
    env = np.abs(hilbert(p))
    on = np.flatnonzero(env >= ENVELOPE_ON * float(env.max()))
    if not len(on):
        return none("no cycling stretch found", period, strength)
    r0, r1 = int(on[0]), int(on[-1])
    spacing = max(1, int(PEAK_SPACING_SHARE * period * fps))
    # turning points of the main direction, both ways (a maximum and a minimum are each a cycle's start; the one
    # with more of them inside the stretch is taken: a cut where the motion turns)
    best: List[int] = []
    for sign in (1.0, -1.0):
        pk, _ = find_peaks(sign * p, distance=spacing)
        pk = [int(k) for k in pk if r0 <= k <= r1]
        if len(pk) > len(best):
            best = pk
    if len(best) - 1 < MIN_CYCLES:
        return none(f"fewer than {MIN_CYCLES} whole cycles in the cycling stretch", period, strength)
    bounds = [a + k for k in best]
    return Phases(T, fps, period, strength, bounds, (a, b),
                  f"repeated: {len(bounds) - 1} cycles of {period:.2f} s (autocorrelation {strength:.2f})")
