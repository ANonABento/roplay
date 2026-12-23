"""The vendor's own turns, checked (nav-fix1, 12-22; ROPLAY_NAV_NAVI_TURN=1, off by default).

Why: under normal_navi the vendor turns on the spot at ~1 rad/s (to the path's first heading, to the goal's yaw at the
end) and arcs where its path bends. Our watch looks along the straight strip ahead only, and the vendor's own costmap
has no box under 0.10 m. With honest sensors (sim2-realism 12-22: depth holes, LiDAR dropout, the body's own shadow)
the nav sim bench ran over low boxes 6 times in goto (B1), every one a corner swinging over a 6-30 cm box beside the
base (fp(+-0.40, +-0.33) at w = +-1 rad/s, v = 0, and arcs at 0.2-0.3 rad/s). seen_sweep / the turn guard cover our
own velocity loops' turns, not the vendor's.

`NaviTurnWatch.tick(now)` (every poll of normal_navi): the base's measured (v, w) from the map pose; while it turns
(|w| >= W_ON), the area the footprint sweeps over the turn guard's roll-out is checked
- against the floor watch's low points (what neither the vendor's costmap nor the LiDAR band holds), MIN_HITS ->
  stop;
- for evidence (seen_sweep.check: seen lately / seen clear / driven), only for a turn on the spot near the goal
  (|v| <= V_SPOT, within END_NEAR of it): the vendor's end turn is then ours instead (`finish`: drive_path's one-point
  turn to the goal's yaw, which glances at the floor first and holds where it can't see).
The caller stops the vendor's task with TURN_WHY (status blocked) on a hit.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose, wrap

FLAG_ENV = "ROPLAY_NAV_NAVI_TURN"
W_ON = 0.25  # rad/s measured: the base is turning
V_SPOT = 0.08  # m/s: slower than this while turning = a turn on the spot
END_NEAR = 0.25  # m from the goal: an on-the-spot turn there is the vendor's end turn
DT_MIN = 0.15  # s between the poses the rate is measured over
TURN_WHY = "turn checked"


def navi_turn_on() -> bool:
    return os.environ.get(FLAG_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


class NaviTurnWatch:
    def __init__(self, driver, goal: Pose):
        self.d = driver
        self.goal = goal
        self.prev: Optional[Tuple[float, Pose]] = None
        self.vw = (0.0, 0.0)

    def _rate(self, now: float, p: Pose) -> Optional[Tuple[float, float]]:
        if self.prev is None:
            self.prev = (now, p)
            return None
        t0, p0 = self.prev
        dt = now - t0
        if dt < DT_MIN:
            return self.vw
        c, s = math.cos(p0[2]), math.sin(p0[2])
        dx, dy = p[0] - p0[0], p[1] - p0[1]
        self.vw = ((c * dx + s * dy) / dt, wrap(p[2] - p0[2]) / dt)
        self.prev = (now, p)
        return self.vw

    def tick(self, now: float) -> Optional[str]:
        """Why the vendor's turn must stop now (TURN_WHY: ...), or None."""
        from roplay.runtime.navigation import turn_guard

        p = self.d._follow_pose()
        if p is None:
            return None
        vw = self._rate(now, p)
        if vw is None or abs(vw[1]) < W_ON:
            return None
        v, w = vw
        pts = _low_points(self.d.guard)
        if pts is not None and len(pts):
            hits = turn_guard.sweep_hit_points(pts, max(0.0, v), w)
            if len(hits) >= turn_guard.MIN_HITS:
                return f"{TURN_WHY}: something beside the base in the vendor's turn ({len(hits)} points)"
        ss = self.d.seen_sweep
        mp = self.d.poses.pose()
        if ss is not None and abs(v) <= V_SPOT and mp is not None and math.dist(mp[:2], self.goal[:2]) <= END_NEAR:
            ss.mark_driven(now, p)
            if not ss.check(now, p, 0.0, w, count=False).ok:
                return f"{TURN_WHY}: the end turn would sweep floor not seen: ours instead"
        return None


def _low_points(guard):
    """The floor watch's low obstacles (base xy): what the vendor's costmap (>= 0.10 m) and the LiDAR band miss. The
    LiDAR band's points are the vendor's own to turn by (with them, the bench stopped 369 of 1197 gotos' turns on walls
    and noise: lock-step test_v1, 12-22)."""
    fl = getattr(guard, "floor", None) if guard is not None else None
    if fl is None:
        return None
    try:
        got = fl.obstacles((1.0, 0.0), 0.0)
    except (RuntimeError, ValueError, AttributeError):  # (no floor frame: nothing to add; the watch logs its own)
        return None
    return None if got is None else np.asarray(got, float).reshape(-1, 2)[:, :2]


def finish(driver, goal: Pose, cancel, r):
    """After the vendor's end turn was stopped (r.why starts TURN_WHY) near the goal: our own checked turn to its yaw
    (drive_path, one point: seen_sweep's glance / hold, the turn guard); done -> the navigation is done."""
    from roplay.runtime.navigation.real_nav_result import NavResult

    if r.status != "blocked" or not r.why.startswith(TURN_WHY) or cancel.is_set():
        return r
    p = driver.poses.pose()
    if p is None or math.dist(p[:2], goal[:2]) > END_NEAR:
        return r
    t = driver.drive_path([(p[0], p[1])], cancel, goal_yaw=goal[2])
    q = driver.poses.pose() or p
    ev = list(r.events) + [f"navi_turn: our end turn {t.status} ({t.why[:60]})"]
    if t.status == "done":
        return NavResult("done", f"arrived (the end turn ours) {math.dist(q[:2], goal[:2]) * 100:.1f} cm off", q,
                         (math.dist(q[:2], goal[:2]), abs(wrap(q[2] - goal[2]))), r.t + t.t, r.max_speed, events=ev)
    return NavResult(t.status, f"the end turn: {t.why}", q, events=ev)


__all__ = ["FLAG_ENV", "NaviTurnWatch", "TURN_WHY", "finish", "navi_turn_on"]
