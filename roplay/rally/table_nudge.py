"""setup --nudge (pp6, 12-16): the robot drives itself the last few cm into its spot at the table, no hand pushing.

    pts, labels = robot_points(kin, cfg, q)                            # base outline + posed body + the paddle's box
    out = settle(measure, nudge_fn, rounds=NUDGE_ROUNDS)                 # measure, nudge, re-measure ... "good spot"

`settle` is the closed loop. Each round averages NUDGE_LOOKS measurements (12-15: single readings wander 2-5 cm), stops
with "good spot" inside setup's own tolerance (table_setup.PLACE_TOL_M / PLACE_TOL_DEG), else nudges by the averaged
advice and measures again, NUDGE_ROUNDS nudges at most. A refused or stopped nudge ends it and says why. The motion
itself and every safety rule are `roplay.runtime.navigation.nudge` (plain velocity mode at a tiny speed, the swept
keepout check, our LiDAR ring watch with the table's own points left out, the gate and the dead-man, odometry).

The interfaces are kept narrow on purpose (pp6-sensing changes setup's spot choice and its averaging in parallel):
`measure()` returns anything with `.table` (TableFrame or None) and `.move` ({"fwd", "left", "turn_left_deg"}: where
setup says to roll the robot), so it doesn't care how setup gets there.

The twin: `TwinTableBase` is the fake vendor's base (real_nav's driver on it, ray-cast LiDAR of a ping pong table at the
pose setup's twin has it), and moves the rally twin's table by what the base really drove.
"""

from __future__ import annotations

import itertools
import math
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally.ballistics import TABLE_X, TABLE_Y
from roplay.rally.geometry import TableFrame
from roplay.runtime.navigation.nudge import (NUDGE_MAX_DEG, NUDGE_MAX_M, Keepout, NudgePlan, NudgeResult, drive_nudge,
                                             footprint_points, plan_nudge)

NUDGE_ROUNDS = 3  # nudges at most per setup (each a measured correction: a 5 cm wander can need a second)
NUDGE_LOOKS = 2  # setup measurements averaged before each move (12-15: single readings wander 2-5 cm; 2 halves the
#                  variance for ~5 s more on the robot: speed above all)
NUDGE_MAX_CM = round(NUDGE_MAX_M * 100)  # (said to the operator)
POINT_STEP_M = 0.03  # m between the sampled points on a body part's box (the keepout check's resolution, under its 5 cm)


def table_keepout(table: TableFrame) -> Keepout:
    """The ping pong table as the nudge's keepout: its top's rectangle, from the floor to the top (table frame z 0)."""
    return Keepout(np.asarray(table.R, float), np.asarray(table.t, float), TABLE_X, TABLE_Y, 0.0, "the table")


def _box_surface(corners: np.ndarray, step: float) -> np.ndarray:
    """Points on the surface of a box given by its 8 corners in itertools.product((-.5, .5), repeat=3) order."""
    c = corners.reshape(2, 2, 2, 3)
    sizes = [np.linalg.norm(c[1, 0, 0] - c[0, 0, 0]), np.linalg.norm(c[0, 1, 0] - c[0, 0, 0]),
             np.linalg.norm(c[0, 0, 1] - c[0, 0, 0])]
    n = [max(2, int(math.ceil(s / step)) + 1) for s in sizes]
    u, v, w = (np.linspace(0.0, 1.0, k) for k in n)
    U, V, W = np.meshgrid(u, v, w, indexing="ij")
    on = (U == 0) | (U == 1) | (V == 0) | (V == 1) | (W == 0) | (W == 1)
    U, V, W = U[on][:, None], V[on][:, None], W[on][:, None]
    return ((1 - U) * (1 - V) * (1 - W) * c[0, 0, 0] + U * (1 - V) * (1 - W) * c[1, 0, 0]
            + (1 - U) * V * (1 - W) * c[0, 1, 0] + (1 - U) * (1 - V) * W * c[0, 0, 1]
            + U * V * (1 - W) * c[1, 1, 0] + U * (1 - V) * W * c[1, 0, 1]
            + (1 - U) * V * W * c[0, 1, 1] + U * V * W * c[1, 1, 1])


def _part(body: str) -> str:
    for key, name in (("gripper_r", "right hand"), ("gripper_l", "left hand"), ("arm_r", "right arm"),
                      ("arm_l", "left arm"), ("head", "head"), ("body", "torso"), ("chassis", "base")):
        if body.startswith(key):
            return name
    return body


def robot_points(kin, cfg, q: Dict[str, float], step: float = POINT_STEP_M) -> Tuple[np.ndarray, List[str]]:
    """The robot as base-frame points for the keepout check, labelled by part: the base footprint's outline, every
    collision geom of the posed model (its bounding box's surface: the meshes' boxes, conservative), and the paddle's
    blade and handle boxes (geometry.paddle_corners at the arm's FK: rally.paddle_out_m, 12-15's 0.116)."""
    from roplay.rally.geometry import paddle_corners

    pts: List[np.ndarray] = [footprint_points(step)]
    labels: List[str] = ["base"] * len(pts[0])
    pos, R = kin.fk(q)
    pc = paddle_corners(pos, R, cfg)
    for k in range(0, len(pc), 8):
        s = _box_surface(pc[k:k + 8], step / 2)  # the blade is thin: half the step
        pts.append(s)
        labels += ["paddle"] * len(s)
    m, d = kin.m, kin.posed(q)
    b = m.body(kin.profile.base_frame).id
    Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        body = m.body(m.geom_bodyid[g]).name
        if body == kin.profile.base_frame:
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        loc = c + signs * h  # the 8 corners, geom frame
        Rg = d.geom_xmat[g].reshape(3, 3)
        world = loc @ Rg.T + d.geom_xpos[g]
        s = _box_surface((world - pb) @ Rb, step)
        pts.append(s)
        labels += [_part(body)] * len(s)
    return np.vstack(pts), labels


# --- the closed loop ---------------------------------------------------------------------------------------------------
@dataclass
class Settled:
    ok: bool
    say: str
    rounds: List[dict] = field(default_factory=list)
    table: Optional[TableFrame] = None
    move: Dict[str, float] = field(default_factory=dict)


def _yaw(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def average(results: Sequence) -> Tuple[Optional[TableFrame], Dict[str, float], Dict[str, float]]:
    """(the mean table frame, the mean advice, the spread: max - min of each) over the results that saw a table."""
    seen = [r for r in results if getattr(r, "table", None) is not None and getattr(r, "move", None)]
    if not seen:
        return None, {}, {}
    keys = ("fwd", "left", "turn_left_deg")
    mv = {k: float(np.mean([r.move[k] for r in seen])) for k in keys}
    spread = {k: float(np.ptp([r.move[k] for r in seen])) for k in keys}
    yaw = math.atan2(np.mean([math.sin(_yaw(r.table.R)) for r in seen]), np.mean([math.cos(_yaw(r.table.R)) for r in seen]))
    # the tilt (roll / pitch) of the first fit with the mean yaw: R = Rz(yaw) Rz(-yaw0) R0
    R0 = np.asarray(seen[0].table.R, float)
    dz = yaw - _yaw(R0)
    Rz = np.array([[math.cos(dz), -math.sin(dz), 0.0], [math.sin(dz), math.cos(dz), 0.0], [0.0, 0.0, 1.0]])
    t = np.mean([np.asarray(r.table.t, float) for r in seen], axis=0)
    return TableFrame(Rz @ R0, t), mv, spread


def in_spot(move: Dict[str, float]) -> bool:
    from roplay.rally.table_setup import PLACE_TOL_DEG, PLACE_TOL_M

    return math.hypot(move["fwd"], move["left"]) <= PLACE_TOL_M and abs(move["turn_left_deg"]) <= PLACE_TOL_DEG


def settle(measure: Callable[[], object], nudge: Callable[[Dict[str, float], TableFrame], Tuple[NudgePlan, NudgeResult]],
           rounds: int = NUDGE_ROUNDS, looks: int = NUDGE_LOOKS, say: Callable[[str], None] = print) -> Settled:
    """Measure (`looks` averaged), nudge, measure again, `rounds` nudges at most. nudge(move, table) -> (plan, result)."""
    out = Settled(False, "")
    for k in range(rounds + 1):
        table, mv, spread = average([measure() for _ in range(looks)])
        rec = {"round": k, "move": {a: round(b, 4) for a, b in mv.items()},
               "spread": {a: round(b, 4) for a, b in spread.items()}}
        out.rounds.append(rec)
        if table is None:
            out.say = "I can't see the table well enough to nudge myself. Please roll me to its end, facing it."
            break
        out.table, out.move = table, mv
        if in_spot(mv):
            out.ok, out.say = True, "The robot is in a good spot." + (f" (after {k} nudge{'s' * (k != 1)})" if k else "")
            break
        if k == rounds:
            out.say = (f"I'm still {math.hypot(mv['fwd'], mv['left']) * 100:.0f} cm / {abs(mv['turn_left_deg']):.0f} deg "
                       f"off after {rounds} nudges. Please roll me the rest.")
            break
        say(f"nudging {mv['fwd'] * 100:+.1f} cm forward, {mv['left'] * 100:+.1f} cm left, "
            f"{mv['turn_left_deg']:+.1f} deg left")
        plan, res = nudge(mv, table)
        rec["plan"] = {"ok": plan.ok, "why": plan.why, "clearance_m": round(plan.clearance, 4)
                       if math.isfinite(plan.clearance) else None, "nearest": plan.nearest, "check_ms": round(plan.check_ms, 1)}
        rec["nudge"] = {"status": res.status, "why": res.why, "moved": list(res.moved), "t": round(res.t, 2),
                        "max_speed": round(res.max_speed, 4), "held_s": round(res.held_s, 2), "mode": res.mode,
                        "events": res.events}
        if res.status != "done":
            out.say = f"I won't nudge myself: {res.why}." if res.status == "refused" else \
                f"My nudge {res.status}: {res.why}. Please check around me."
            break
    return out


def make_nudge(driver, kin_fn: Callable[[TableFrame], Tuple[object, object, Dict[str, float]]],
               cancel: Optional[threading.Event] = None, log: Callable[[str], None] = print):
    """nudge(move, table) for `settle` on a real_nav driver: the robot's points from the arm's FK now (kin_fn(table) ->
    (kin, cfg, q)), the table's keepout, the plan, the drive."""
    cancel = cancel or threading.Event()

    def nudge(move: Dict[str, float], table: TableFrame) -> Tuple[NudgePlan, NudgeResult]:
        kin, cfg, q = kin_fn(table)
        pts, labels = robot_points(kin, cfg, q)
        plan = plan_nudge((move["fwd"], move["left"], math.radians(move["turn_left_deg"])), pts, labels,
                          table_keepout(table))
        log(f"[nudge] plan: {'ok' if plan.ok else 'REFUSED'}: {plan.why} ({plan.check_ms:.0f} ms, {len(pts)} points)")
        res = drive_nudge(driver, plan, cancel, log=log)
        log(f"[nudge] {res.status}: {res.why}; moved {res.moved} in {res.t:.1f} s ({res.mode})")
        return plan, res
    return nudge


# --- the bases --------------------------------------------------------------------------------------------------------
def robot_driver(g, gdk_robot, log: Callable[[str], None] = print):
    """real_nav's driver on the Thor for a nudge: the GDK base, the motion gate, our LiDAR watch, the ceiling limits.
    (Not real_nav.robot_driver: that one needs a RealG2 and the carry-pose rule, and setup moves no arm.)"""
    import motion_gate  # noqa: E402 -- roplay/runtime/g2 (on sys.path for the robot rig)
    from g2common import health  # noqa: E402

    from roplay.embodiment.profile import load_profile
    from roplay.runtime.g2 import g2base
    from roplay.runtime.navigation.base_limits import Limits
    from roplay.runtime.navigation.real_nav import RealNavDriver, base_link_z, gdk_scans
    from roplay.runtime.navigation.vendor_nav import VendorNav

    prof = load_profile("agibot_g2_omnipicker")
    vendor = VendorNav.from_gdk(g, gdk_robot)
    base = g2base.Base(g, gdk_robot, vendor.tf, vendor.pnc, motion_gate, health, log=log, who="nudge")
    return RealNavDriver(vendor, motion_gate, health=lambda: health(gdk_robot), base=base, scans=gdk_scans(vendor),
                         profile=prof, base_z=base_link_z(prof), lim=Limits.ceiling(), log=log, who="nudge",
                         start=False)


class _PersonScene:
    """A HouseSim with a person (a 0.15 m radius column, LiDAR returns on its outline) the tests can put down."""

    def __init__(self, sim):
        self.sim, self.house = sim, sim.house
        self.person: Optional[Tuple[float, float]] = None

    def lidar(self, base, name: str, base_z: float) -> np.ndarray:
        got = self.sim.lidar(base, name, base_z)
        if self.person is None:
            return got
        from roplay.perception.camera import quat_xyzw_to_mat

        a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        z = np.arange(0.1, 1.0, 0.1)
        A, Z = np.meshgrid(a, z)
        P = np.c_[self.person[0] + 0.15 * np.cos(A.ravel()), self.person[1] + 0.15 * np.sin(A.ravel()), Z.ravel()]
        c, s = math.cos(base[2]), math.sin(base[2])
        dx, dy = P[:, 0] - base[0], P[:, 1] - base[1]
        pb = np.c_[c * dx + s * dy, -s * dx + c * dy, P[:, 2] - base_z]
        lid = self.sim.profile().lidars[name]
        keep = pb[:, 0] >= 0 if name == "lidar_front" else pb[:, 0] < 0
        sens = (pb[keep] - np.array(lid.mount.t)) @ quat_xyzw_to_mat(lid.mount.q or (0, 0, 0, 1))
        return np.vstack([got, sens.astype(np.float32)])


class TwinTableBase:
    """The twin's base for setup --nudge: the fake vendor (real_nav's driver, plain velocity mode, odometry) in a room
    with a ping pong table (top + legs, ray-cast LiDAR) where `table0` (the rally twin's TableFrame at the start) says.
    `table_now()`: the table relative to where the base has really driven (the rally twin's table follows it)."""

    def __init__(self, table0: TableFrame, speedup: float = 10.0, twist_gain: float = 1.0, seed: int = 0):
        from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver
        from roplay.runtime.navigation.house_twin import House, HouseSim, Solid, _legs

        self.table0 = table0
        R0, t0 = np.asarray(table0.R, float), np.asarray(table0.t, float)
        centre = R0.T @ (-t0)  # the table's centre in the start base frame
        yaw = math.atan2(R0[0, 1], R0[0, 0])  # the table's x axis in the start base frame: R0's first row
        tx, ty = float(centre[0]), float(centre[1])
        S = [Solid("pp_top", tx, ty, TABLE_X, TABLE_Y, 0.735, 0.76, yaw=yaw, label="ping pong table")]
        legs: list = []
        _legs(legs, "pp", (0.0, 0.0, TABLE_X, TABLE_Y), 0.735, "ping pong table", (0.15, 0.15, 0.15, 1.0))
        c, s = math.cos(yaw), math.sin(yaw)
        for lg in legs:  # (made at the table's own frame, then placed)
            lx, ly = lg.x, lg.y
            lg.x, lg.y, lg.yaw = tx + c * lx - s * ly, ty + s * lx + c * ly, yaw
            S.append(lg)
        room = (-3.0, 5.0, -3.0, 3.0)
        for nm, (x0, x1, y0, y1) in {"w_s": (room[0], room[1], room[2] - 0.1, room[2]),
                                     "w_n": (room[0], room[1], room[3], room[3] + 0.1),
                                     "w_w": (room[0] - 0.1, room[0], room[2], room[3]),
                                     "w_e": (room[1], room[1] + 0.1, room[2], room[3])}.items():
            S.append(Solid(nm, (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0.0, 2.4, kind="wall"))
        house = House([room], S, [])
        self.scene = _PersonScene(HouseSim(house, seed=seed, items=()))
        self.world = FakeWorld(speedup=speedup, seed=seed)
        self.world.scene = self.scene
        self.world.twist_gain = twist_gain
        self.world.start()
        self.driver, _, self.gate = fake_driver(self.world, localised=False)

    def table_now(self) -> TableFrame:
        x, y, th = self.world.true
        c, s = math.cos(th), math.sin(th)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        R0, t0 = np.asarray(self.table0.R, float), np.asarray(self.table0.t, float)
        return TableFrame(R0 @ Rz, R0 @ np.array([x, y, 0.0]) + t0)

    def close(self) -> None:
        self.driver.close()
        self.world.close()


__all__ = ["NUDGE_LOOKS", "NUDGE_MAX_CM", "NUDGE_MAX_DEG", "NUDGE_ROUNDS", "Settled", "TwinTableBase", "average", "in_spot", "make_nudge", "robot_driver",
           "robot_points", "settle", "table_keepout"]
