"""The watch's LiDAR points over the last ACC_S, not one sweep (nav-fix1, 12-22; ROPLAY_NAV_WATCH_ACCUM=1, off).

Why (sim2-world 12-22, docs/research/nav_sim2_sim2-world.md): a tripod's or a stool's 0.6-2 cm legs give a Mid-360
sweep one or two returns, often none (its non-repetitive pattern fills in over time: Livox's own figures, ~0.1 s per
sweep, coverage growing with integration time -- published). Our watch wants MIN_POINTS (8) in its strip from one
pair of sweeps: the bench drove into 1.2 cm legs 4 times. Over 0.3-0.5 s the same legs collect enough returns.

`SweepAccum.merge(scans, watch)`: each new sweep (name, stamp) once, its obstacle points (the watch's band) kept with
the base pose it arrived at (the driver's follow frame: odometry); the kept ones within ACC_S of the newest moved into
the base frame now, plus the newest. The watch then reads them as it reads one sweep (ObstacleWatch.update's
`obstacles`). An old point of something that moved since (a person) lingers ACC_S at most -- a phantom of 0.4 s.

Left to sim2-ownnav's fused local map: memory past ACC_S, glass planes, the floor watch's own accumulation.
"""

from __future__ import annotations

import math
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

FLAG_ENV = "ROPLAY_NAV_WATCH_ACCUM"
ACC_S = 0.4  # s of sweeps kept (4 sweeps a sensor at 10 Hz)


def accum_on() -> bool:
    return os.environ.get(FLAG_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


class SweepAccum:
    def __init__(self, pose: Callable[[], Optional[Tuple[float, float, float]]], acc_s: float = ACC_S):
        self.pose, self.acc_s = pose, acc_s
        self.hist: List[Tuple[float, str, Tuple[float, float, float], np.ndarray]] = []

    def merge(self, scans: Sequence, watch) -> Optional[np.ndarray]:
        """The obstacle points (base frame xy now) of the sweeps within acc_s; None: no pose (the caller reads the
        newest sweeps alone, as without the flag)."""
        p = self.pose()
        if p is None or not scans:
            return None
        have = {(n, t) for t, n, _, _ in self.hist}
        for s in scans:
            if (s.name, s.stamp) not in have:
                self.hist.append((float(s.stamp), s.name, tuple(p), watch.obstacles([s])))
        newest = max(t for t, _, _, _ in self.hist)
        self.hist = [h for h in self.hist if newest - h[0] <= self.acc_s]
        c, sn = math.cos(p[2]), math.sin(p[2])
        out = []
        for _, _, q, pts in self.hist:
            if not len(pts):
                continue
            cq, sq = math.cos(q[2]), math.sin(q[2])
            wx = q[0] + cq * pts[:, 0] - sq * pts[:, 1]
            wy = q[1] + sq * pts[:, 0] + cq * pts[:, 1]
            dx, dy = wx - p[0], wy - p[1]
            out.append(np.c_[c * dx + sn * dy, -sn * dx + c * dy])
        return np.vstack(out) if out else np.zeros((0, 2))


__all__ = ["ACC_S", "FLAG_ENV", "SweepAccum", "accum_on"]
