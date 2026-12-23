"""Re-run only the close -> lift -> carry part of a rehearsal under other contact physics.

A rehearsal (roplay.sim.rehearse) holds an item in one nominal twin. The grip's contact numbers are
the least certain thing in that twin (docs/research/landscape/grip_realism.md: squeeze force, pad
friction, torsion), so a grip that holds only with the nominal numbers is not one to trust. This module
records the rehearsal's own commands from the moment the fingers start to close until the hand opens
over the drop (`SegmentRecorder`), then plays those same commands again from the same physics state
under other contact draws (`run_draw`): friction / squeeze / torsion / multi-point contact / item mass.
Nothing is re-planned: same arm commands, same finger commands, only the contact changes, so a draw
costs a few seconds of physics, not a whole rehearsal.

    rec = SegmentRecorder(robot, skills, "obj_3").attach()   # before the run
    ... run_pick_place(...)                                   # the nominal rehearsal
    seg = rec.segment()                                       # None: the fingers never closed on it
    res = run_draw(seg, ContactDraw(mu=0.6, squeeze_n=30, torsion=0.004))
    res.held, res.lost_at                                     # True / "lift" / "carry"

A draw's verdict is the robot's own: the item still between both fingers, and the width reading
still wider than the last close command (the real robot's `is_holding`; a slip shows as the
fingers closing on air, as on 12-05 16:41).
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

# Squeeze force at the stall per N*m of drive torque on the twin's OmniPicker (fingertip gap ~0.15 m
# per rad of the driven joint: 6 N*m ~ 40 N). Measured in the twin per segment (Segment.squeeze_n_per_nm).
SQUEEZE_N_PER_NM = 40.0 / 6.0
HOLD_TOL_M = 0.001  # the reading wider than the last close command by this much = still on the item (ParallelGripper)
LOST_SHIFT_M = 0.03  # the item moved this far in the hand = it's gone, whatever the reading says
LOST_UNPINCHED_S = 0.3  # not between both fingers this long = lost (a contact can flicker)
MAX_SEGMENT_S = 20.0  # never record more than this (a carry that never opens)


@dataclass(frozen=True)
class ContactDraw:
    """One set of grip contact physics. mu: sliding friction between pads and item (what MuJoCo uses
    for that contact); squeeze_n: the stall squeeze (N; the drive's torque limit); torsion: torsional
    friction (m, condim 4: resists twisting about the contact normal with torsion * normal force);
    multiccd: several contact points per convex pair (MuJoCo 4 default on); mass_scale: the item's mass.
    mu None: the scene's own pad-item friction (nominal_mu: from the item's band) times mu_scale."""
    mu: Optional[float]
    squeeze_n: float
    torsion: float
    multiccd: bool = True
    mass_scale: float = 1.0
    label: str = ""
    mu_scale: float = 1.0

    def short(self) -> str:
        mu = f"mu{self.mu:g}" if self.mu is not None else f"mu x{self.mu_scale:g}"
        return (self.label or f"{mu} {self.squeeze_n:g}N tor{self.torsion * 1e3:g}mm"
                + ("" if self.multiccd else " 1pt") + ("" if self.mass_scale == 1 else f" m x{self.mass_scale:g}"))


@dataclass
class Segment:
    """The recorded close -> lift -> carry: the physics state before the close and every step's controls."""
    model: mujoco.MjModel
    start: mujoco.MjData
    ctrl: np.ndarray  # (steps, nu)
    marks: Dict[str, int]  # "lift" / "carry" / "end": step index where that part starts (end: past the last step)
    item: str
    side: str  # "r" | "l"
    driver: str  # the gripper's driven joint (actuator name)
    width_of_cmd: object  # ParallelGripperSpec: width_for_command / command_for_width
    grasp_cmd: Optional[float] = None  # the last close command (driver units)
    nominal: Dict = field(default_factory=dict)  # what the nominal rehearsal said (held, stall)
    squeeze_n_per_nm: Optional[float] = None

    @property
    def secs(self) -> float:
        return len(self.ctrl) * float(self.model.opt.timestep)


@dataclass
class DrawResult:
    draw: ContactDraw
    held: bool  # still held at the end of the segment
    lost_at: Optional[str]  # "close" | "lift" | "carry": where it was first lost
    why: str  # how it was lost: "moved" (out of the hand) | "reading" (fingers closed on air) | "unpinched"
    stall_m: Optional[float]  # width reading after the close
    end_width_m: float
    shift_mm: float  # how far the item moved in the hand by the end (or when lost)
    turn_deg: float  # how far it turned in the hand
    squeeze_n: Optional[float]  # measured normal force per finger at the end of the close
    wall_s: float

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["draw"] = self.draw.short()
        return d


def _pad_geoms(m: mujoco.MjModel, side: str) -> List[int]:
    out = []
    for fs in ("inner", "outer"):
        b = m.body(f"gripper_{side}_{fs}_link4").id
        out += [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    return out


def _item_geoms(m: mujoco.MjModel, item: str) -> List[int]:
    b = m.body(item).id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]


def _finger_bodies(m: mujoco.MjModel, side: str) -> Dict[int, str]:
    out = {}
    for b in range(m.nbody):
        n = m.body(b).name
        for fs in ("inner", "outer"):
            if n.startswith(f"gripper_{side}_{fs}_link"):
                out[b] = fs
    return out


def nominal_mu(m: mujoco.MjModel, seg: "Segment") -> float:
    """The pad-item sliding friction the scene itself gives this grip: its explicit pad-item pairs'
    (g2_model.add_grip_pairs), else MuJoCo's mixing of the pad and item geoms (priority, else the larger)."""
    pads, items = set(_pad_geoms(m, seg.side)), set(_item_geoms(m, seg.item))
    for k in range(m.npair):
        a, b = int(m.pair_geom1[k]), int(m.pair_geom2[k])
        if (a in pads and b in items) or (b in pads and a in items):
            return float(m.pair_friction[k, 0])
    p, i = next(iter(pads)), next(iter(items))
    if m.geom_priority[p] != m.geom_priority[i]:
        return float(m.geom_friction[p if m.geom_priority[p] > m.geom_priority[i] else i, 0])
    return float(max(m.geom_friction[p, 0], m.geom_friction[i, 0]))


def apply_draw(m: mujoco.MjModel, seg: "Segment", draw: ContactDraw) -> None:
    """Set a draw's contact physics on a compiled model (in place). The pads take priority over the
    item for this contact (MuJoCo then uses the pads' numbers), and any explicit pad-item pairs
    get the same numbers, so `mu` is the pad-item friction whatever the scene's mixing rule is."""
    pads = _pad_geoms(m, seg.side)
    mu = draw.mu if draw.mu is not None else nominal_mu(m, seg) * draw.mu_scale
    for g in pads:
        m.geom_friction[g, 0] = mu
        m.geom_friction[g, 1] = draw.torsion
        m.geom_priority[g] = max(int(m.geom_priority[g]), 10)
    items = set(_item_geoms(m, seg.item))
    padset = set(pads)
    for k in range(m.npair):
        a, b = int(m.pair_geom1[k]), int(m.pair_geom2[k])
        if (a in padset and b in items) or (b in padset and a in items):
            m.pair_friction[k, 0] = m.pair_friction[k, 1] = mu
            m.pair_friction[k, 2] = draw.torsion
    a = m.actuator(seg.driver).id
    tq = draw.squeeze_n / SQUEEZE_N_PER_NM
    m.actuator_forcerange[a] = [-tq, tq]
    if draw.multiccd:
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    else:
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    if draw.mass_scale != 1.0:
        b = m.body(seg.item).id
        m.body_mass[b] *= draw.mass_scale
        m.body_inertia[b] *= draw.mass_scale


def _hand_frame(m, d, side) -> Tuple[np.ndarray, np.ndarray]:
    B = d.body(f"gripper_{side}_base_link")
    return B.xpos.copy(), B.xmat.reshape(3, 3).copy()


def _pinched(m, d, item_body: int, fingers: Dict[int, str]) -> bool:
    sides = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        other = b2 if b1 == item_body else b1 if b2 == item_body else None
        if other is not None and other in fingers:
            sides.add(fingers[other])
    return sides == {"inner", "outer"}


def finger_squeeze(m, d, item_body: int, fingers: Dict[int, str]) -> Optional[float]:
    """Normal force (N) the fingers press the item with, averaged over the two fingers."""
    f6 = np.zeros(6)
    per = {"inner": 0.0, "outer": 0.0}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        other = b2 if b1 == item_body else b1 if b2 == item_body else None
        if other is None or other not in fingers:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        per[fingers[other]] += abs(float(f6[0]))
    if not per["inner"] or not per["outer"]:
        return None
    return 0.5 * (per["inner"] + per["outer"])


def run_draw(seg: Segment, draw: ContactDraw) -> DrawResult:
    """Play the recorded segment again under `draw`."""
    t0 = time.perf_counter()
    m = copy.deepcopy(seg.model)
    apply_draw(m, seg, draw)
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, seg.model, seg.start)  # same sizes: only parameters differ
    item = m.body(seg.item).id
    fingers = _finger_bodies(m, seg.side)
    qa = m.jnt_qposadr[m.joint(seg.driver).id]
    lift, carry, end = seg.marks["lift"], seg.marks.get("carry", len(seg.ctrl)), len(seg.ctrl)
    ref_p = ref_R = None
    stall = squeeze = None
    lost_at = None
    shift = turn = 0.0
    unpinched = 0
    why = ""

    def in_hand():
        p, R = _hand_frame(m, d, seg.side)
        return R.T @ (d.xpos[item] - p), R.T @ d.xmat[item].reshape(3, 3)

    def holding(pinch: bool = True) -> bool:
        w = seg.width_of_cmd.width_for_command(float(d.qpos[qa]))
        target = seg.width_of_cmd.width_for_command(seg.grasp_cmd) if seg.grasp_cmd is not None else 0.0
        return w > target + HOLD_TOL_M and (not pinch or _pinched(m, d, item, fingers))

    for k in range(end):
        if k == lift:
            stall = seg.width_of_cmd.width_for_command(float(d.qpos[qa]))
            squeeze = finger_squeeze(m, d, item, fingers)
            ref_p, ref_R = in_hand()
            if not holding():
                lost_at, why = "close", "reading" if not holding(pinch=False) else "unpinched"
                break
        d.ctrl[:] = seg.ctrl[k]
        mujoco.mj_step(m, d)
        if ref_p is not None and (k + 1) % 50 == 0:  # every 0.1 s: still there?
            p, R = in_hand()
            shift = float(np.linalg.norm(p - ref_p))
            turn = float(np.degrees(np.arccos(np.clip((np.trace(ref_R.T @ R) - 1) / 2, -1, 1))))
            # gone: moved out of the hand, the fingers closed on air (the robot's own signal), or no
            # longer between both fingers for LOST_UNPINCHED_S
            unpinched = 0 if _pinched(m, d, item, fingers) else unpinched + 1
            why = ("moved" if shift > LOST_SHIFT_M else "reading" if not holding(pinch=False) else
                   "unpinched" if unpinched * 0.1 >= LOST_UNPINCHED_S - 1e-9 else "")
            if why:
                lost_at = "lift" if k < carry else "carry"
                break
    if lost_at is None and ref_p is not None and not holding():
        lost_at, why = ("carry" if end > carry else "lift"), "reading" if not holding(pinch=False) else "unpinched"
    if ref_p is not None and lost_at is None:
        p, R = in_hand()
        shift = float(np.linalg.norm(p - ref_p))
        turn = float(np.degrees(np.arccos(np.clip((np.trace(ref_R.T @ R) - 1) / 2, -1, 1))))
    return DrawResult(draw, lost_at is None, lost_at, why, stall, seg.width_of_cmd.width_for_command(float(d.qpos[qa])),
                      round(shift * 1e3, 1), round(turn, 1), None if squeeze is None else round(squeeze, 1),
                      round(time.perf_counter() - t0, 2))


class SegmentRecorder:
    """Watches a twin rehearsal (SimRobot + SimSkills) and keeps the close -> lift -> carry segment of
    the pick of `item`: the physics state as the fingers start to close and every step's controls
    until the hand opens (or MAX_SEGMENT_S)."""

    def __init__(self, robot, skills, item: str):
        self.r, self.sk, self.item = robot, skills, item
        self._prev = None
        self._start: Optional[mujoco.MjData] = None
        self._rows: List[np.ndarray] = []
        self._marks: Dict[str, int] = {}
        self._done = False
        self._side: Optional[str] = None
        self._driver: Optional[str] = None
        self._spec = None
        self._closed_cmd: Optional[float] = None

    def attach(self) -> "SegmentRecorder":
        self._prev = self.r.step_watch
        self.r.step_watch = self._on_step
        return self

    def detach(self) -> None:
        if self.r.step_watch == self._on_step:
            self.r.step_watch = self._prev

    def _on_step(self) -> None:
        if self._prev is not None:
            self._prev()
        if self._done:
            return
        r, act = self.r, getattr(self.sk, "activity", "") or ""
        if self._start is None:
            if act.startswith("pick:close") and act.endswith(f":{self.item}"):
                # the step that just ran is already a close step; near enough (2 ms)
                self._start = copy.copy(r.d)
            return
        self._rows.append(np.array(r.d.ctrl, copy=True))
        n = len(self._rows)
        if "lift" not in self._marks and act.startswith("pick:lift"):
            self._marks["lift"] = n - 1
            self._find_gripper()
        if "lift" in self._marks and "carry" not in self._marks and not act.startswith("pick:lift"):
            self._marks["carry"] = n - 1
        if self._driver is not None:
            c = float(r.d.ctrl[r.m.actuator(self._driver).id])
            if self._closed_cmd is None:
                self._closed_cmd = c
            # opening (the release over the drop, or a let-go after a failed pick): the segment ends
            if self._spec.width_for_command(c) > self._spec.width_for_command(self._closed_cmd) + 0.005:
                self._rows.pop()
                self._done = True
                return
        if n * r.m.opt.timestep > MAX_SEGMENT_S or act.startswith(("discard:lower", "place:lower", "discard:release",
                                                                    "place:release")):
            self._done = True

    def _find_gripper(self) -> None:
        """The gripper that closed: the one whose command is narrowest now vs at the start."""
        best = None
        for name, spec in self.r.profile.end_effectors.items():
            j = getattr(spec, "joint", None)
            if not j:
                continue
            a = self.r.m.actuator(j).id
            w0 = spec.width_for_command(float(self._start.ctrl[a]))
            w1 = spec.width_for_command(float(self.r.d.ctrl[a]))
            if best is None or w1 - w0 < best[0]:
                best = (w1 - w0, j, spec)
        _, self._driver, self._spec = best
        self._side = "l" if "_l_" in self._driver else "r"
        self._closed_cmd = float(self.r.d.ctrl[self.r.m.actuator(self._driver).id])

    def segment(self, nominal: Optional[Dict] = None) -> Optional[Segment]:
        if self._start is None or "lift" not in self._marks or self._driver is None:
            return None
        ctrl = np.array(self._rows)
        marks = dict(self._marks)
        marks.setdefault("carry", len(ctrl))
        seg = Segment(self.r.m, self._start, ctrl, marks, self.item, self._side, self._driver, self._spec,
                      grasp_cmd=self._closed_cmd, nominal=dict(nominal or {}))
        return seg


def calibrate_squeeze(seg: Segment) -> Optional[float]:
    """Newtons per N*m at this grasp's stall, measured in the twin (nominal contact, multiccd on)."""
    nm = float(seg.model.actuator_forcerange[seg.model.actuator(seg.driver).id][1])
    res = run_draw(Segment(seg.model, seg.start, seg.ctrl[:seg.marks["lift"] + 1],
                           {"lift": seg.marks["lift"], "carry": seg.marks["lift"] + 1}, seg.item, seg.side,
                           seg.driver, seg.width_of_cmd, seg.grasp_cmd),
                   ContactDraw(mu=float(seg.model.geom_friction[_pad_geoms(seg.model, seg.side)[0], 0]),
                               squeeze_n=nm * SQUEEZE_N_PER_NM,
                               torsion=float(seg.model.geom_friction[_pad_geoms(seg.model, seg.side)[0], 1])))
    return None if res.squeeze_n is None else res.squeeze_n / nm


def run_draws(seg: Segment, draws: Sequence[ContactDraw], stop_on_loss: bool = False) -> List[DrawResult]:
    out = []
    for dr in draws:
        out.append(run_draw(seg, dr))
        if stop_on_loss and not out[-1].held:
            break
    return out
