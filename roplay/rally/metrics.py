"""Per-ball rally metrics from the twin's truth: was each incoming ball returned, by its speed, spin,
kind and placement (where the person aimed it).

    rows = ball_rows(twin.truths)          # one dict per incoming ball
    table = breakdown(rows)                # return rate per bin
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

SPEED_BINS = (0.0, 5.0, 5.5, 6.0, 6.5, 99.0)  # m/s, the person's launch speed
SPIN_BINS = (0.0, 1.0, 60.0, 120.0, 999.0)  # rad/s (|w|; 60 rad/s ~ 10 rev/s)
Y_BINS = (-9.0, -0.25, -0.05, 0.15, 0.35, 9.0)  # m, target y relative to the robot's middle zone


def _bin(x: float, edges) -> str:
    for a, b in zip(edges[:-1], edges[1:]):
        if a <= x < b:
            return f"[{a:g},{b:g})"
    return "?"


def ball_rows(truths, mid_y: float = 0.0) -> List[Dict]:
    """One row per incoming ball (a person's shot that crossed toward the robot): returned = the paddle
    touched it and it then bounced on the person's half (x > 0)."""
    rows = []
    for tr in truths:
        s = tr.shot
        if s is None or s.kind in ("net", "long"):
            continue
        hit = tr.paddle_contact is not None
        ret = hit and any(g == "table_top" and t > tr.contact_t and x > 0 for t, g, x in tr.touch_x)
        # (stroke learning, 12-08) clean: the first table / net touch after the hit is the far half's table -- a ball
        # that bounces on the robot's own half and dribbles over later counts in `returned` but not here
        after = [(g, x) for t, g, x in tr.touch_x if t > tr.contact_t and g in ("table_top", "net")] if hit else []
        clean = bool(after) and after[0][0] == "table_top" and after[0][1] > 0
        w = 0.0 if s.spin is None else float(np.linalg.norm(s.spin))
        rows.append({"kind": s.kind, "speed": float(np.linalg.norm(s.vel)), "spin": w,
                     "target_y": None if s.target is None else float(s.target[1] - mid_y),
                     "touched": hit, "returned": bool(ret), "returned_clean": bool(hit and clean), "paddle_peak": round(float(getattr(tr, "paddle_peak", 0.0)), 3)})
    return rows


def breakdown(rows: List[Dict]) -> Dict[str, Dict[str, list]]:
    """{dimension: {bin: [returned, balls, rate]}} over kind, launch speed, spin and placement."""
    out: Dict[str, Dict[str, list]] = {}
    keys = {"kind": lambda r: r["kind"], "speed_ms": lambda r: _bin(r["speed"], SPEED_BINS),
            "spin_rad_s": lambda r: _bin(r["spin"], SPIN_BINS),
            "target_y_m": lambda r: "?" if r["target_y"] is None else _bin(r["target_y"], Y_BINS)}
    for name, f in keys.items():
        acc = defaultdict(lambda: [0, 0])
        for r in rows:
            k = f(r)
            acc[k][0] += int(r["returned"])
            acc[k][1] += 1
        out[name] = {k: [a, n, round(a / n, 3)] for k, (a, n) in sorted(acc.items())}
    return out
