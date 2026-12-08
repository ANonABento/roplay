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


def is_clean_return(tr) -> bool:
    """The clean return rule (standard since run 7, 12-08): the paddle touched the ball and the first table / net
    touch after the hit is the far (person's) half's table. A ball that bounces on the robot's own half, or clips
    the net first, is not a return (a net cord that still lands is counted out: conservative)."""
    if tr.paddle_contact is None:
        return False
    for t, g, x in tr.touch_x:
        if t > tr.contact_t and g in ("table_top", "net"):
            return g == "table_top" and x > 0
    return False


def is_loose_return(tr) -> bool:
    """The rule before run 7: touched, then *any* table touch on the far half after the hit (own-half dribbles
    that roll over count). Kept as `returned_loose` / `return_rate_loose` to compare with older numbers."""
    return tr.paddle_contact is not None and \
        any(g == "table_top" and t > tr.contact_t and x > 0 for t, g, x in tr.touch_x)


def ball_rows(truths, mid_y: float = 0.0) -> List[Dict]:
    """One row per incoming ball (a person's shot that crossed toward the robot): returned = the clean rule
    (`is_clean_return`: the first table / net touch after the hit is the person's half). `returned_loose` = the old
    rule (any far-half bounce after the hit); `returned_clean` = `returned` (the 12-08 name, kept for scripts)."""
    rows = []
    for tr in truths:
        s = tr.shot
        if s is None or s.kind in ("net", "long"):
            continue
        hit = tr.paddle_contact is not None
        clean, loose = is_clean_return(tr), is_loose_return(tr)
        w = 0.0 if s.spin is None else float(np.linalg.norm(s.spin))
        rows.append({"kind": s.kind, "speed": float(np.linalg.norm(s.vel)), "spin": w,
                     "target_y": None if s.target is None else float(s.target[1] - mid_y),
                     "touched": hit, "returned": bool(clean), "returned_loose": bool(loose), "returned_clean": bool(clean),
                     "paddle_peak": round(float(getattr(tr, "paddle_peak", 0.0)), 3)})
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
