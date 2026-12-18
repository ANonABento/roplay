"""The rally's hard safety gate: losing a point is fine; touching the table, the net, the robot or a
person is not. Every paddle pose the arm is sent to -- and every pose along the way -- passes
here first; a person near the arm stops motion before it starts and holds it if they come close.

On top of (never instead of) the robot's own checks: `Robot.servo()` still runs the profile's
position rules and speed cap, the motion gate and the reflex on every tick (RealG2 / SimRobot).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from roplay.rally.config import RallyConfig
from roplay.rally.geometry import TableFrame, clearances, paddle_corners, table_distance
from roplay.rally.paddle import PaddleKin
from roplay.rally.schemas import AbortReason, PersonPoint


PATH_STEP_RAD = 0.005  # rad (worst joint) between checked poses on a path: ~4 mm at the blade


@dataclass
class GateResult:
    ok: bool
    reason: AbortReason = "none"
    detail: str = ""
    table_clearance: float = float("inf")
    net_clearance: float = float("inf")


class SafetyGate:
    def __init__(self, cfg: RallyConfig, kin: PaddleKin, table: TableFrame):
        self.cfg, self.kin, self.table = cfg, kin, table
        # the arm's shoulder in the table frame: the centre of the person-in-reach sphere
        sh = kin.ik.cfg.get_transform_frame_to_world(kin.ik.shoulder_body, "body").translation()
        self.shoulder_table = table.to_table(kin.ik._base().inverse().apply(sh))

    def pose(self, q: Dict[str, float], extra: float = 0.0, edge: Optional[float] = None) -> GateResult:
        """Paddle box corners vs the table top and the net, for arm joints q. `extra`: more room on
        both, for fast moves (a fast arm cuts corners and trails its commands). `edge` (pp9, the swings):
        also this far from the table's body anywhere -- its end face and edges, where the over-the-table
        clearance is +inf (geometry.table_distance); the caller's number includes its own lag allowance."""
        pos, R = self.kin.fk(q)
        corners = paddle_corners(pos, R, self.cfg) @ self.table.R.T + self.table.t  # to_table, every corner at once
        tc, nc = clearances(corners)
        if tc < self.cfg.table_clearance_m + extra:
            return GateResult(False, "too_close_to_table", f"paddle {tc * 100:.0f} cm over the table "
                              f"(min {self.cfg.table_clearance_m * 100:.0f})", tc, nc)
        if edge is not None:
            td = table_distance(corners)
            if td < edge:
                return GateResult(False, "too_close_to_table", f"paddle {td * 100:.0f} cm from the table's edge "
                                  f"(min {edge * 100:.0f})", tc, nc)
        if nc < self.cfg.net_clearance_m + extra:
            return GateResult(False, "too_close_to_net", f"paddle {nc * 100:.0f} cm from the net "
                              f"(min {self.cfg.net_clearance_m * 100:.0f})", tc, nc)
        return GateResult(True, "none", "", tc, nc)

    def path(self, q0: Dict[str, float], q1: Dict[str, float], n: int = 20, extra: float = 0.0) -> GateResult:
        """Every pose on the straight joint-space line q0 -> q1 (how the arm glides): at least `n`
        samples and no two more than PATH_STEP_RAD apart (worst joint). The table clearance jumps
        where a corner crosses the table's edge (+inf behind the end line), so a coarse sampling can
        step right over the paddle entering the footprint low (12-03: n=4 between route waypoints
        missed an 11 cm entry)."""
        span = max((abs(q1[j] - q0[j]) for j in q1), default=0.0)
        n = max(n, int(np.ceil(span / PATH_STEP_RAD)))
        worst: Optional[GateResult] = None
        for k in range(n + 1):
            a = k / n
            r = self.pose({j: q0[j] + a * (q1[j] - q0[j]) for j in q1}, extra)
            if not r.ok:
                return r
            if worst is None or r.table_clearance < worst.table_clearance:
                worst = r
        return worst

    def speed_watch(self, persons, covers_m: float):
        """The two-cap speed watch (roplay.robot.speed_cap) from the rally's person watch: the nearest
        tracked point's distance from the shoulder. `covers_m`: how far it sees all round (PersonWatch with
        both LiDARs: head_depth.WATCH_RADIUS, 3.0 m; a source gone quiet already reads as a point at the
        shoulder)."""
        from roplay.robot.speed_cap import WatchReading

        def read(now: float) -> WatchReading:
            pts = list(persons.points(now))
            near = min((float(np.linalg.norm(np.asarray(p.pos_table_m) - self.shoulder_table)) for p in pts),
                       default=float("inf"))
            seen = [s for s, _ in getattr(persons, "latest", {}).values()] or [p.stamp_s for p in pts] or [now]
            return WatchReading(min(seen), near, covers_m)

        return read

    def person(self, points: Iterable[PersonPoint]) -> GateResult:
        """Anyone's tracked point within `person_reach_m` of the arm's shoulder: no motion."""
        for p in points:
            d = float(np.linalg.norm(np.asarray(p.pos_table_m) - self.shoulder_table))
            if d < self.cfg.person_reach_m:
                return GateResult(False, "person_in_reach", f"a person's {p.name} is {d:.2f} m from the arm")
        return GateResult(True)
