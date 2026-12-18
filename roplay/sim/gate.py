"""The rehearsal's clearance gate: a PASS means the real run has real room, not just no contact.

Checked on every physics step (contacts) and every CHECK_EVERY steps (clearances), whatever the robot
is doing -- servo ticks, blocking moves, waits, the gripper closing, a release, settling:

- robot vs world (table, bin, items, the eyes' obstacles): at least REHEARSE_GAP; vs the space the
  eyes didn't see within reach (roplay.sim.keepout, when the scene has its views): no entry.
  Exempt: the finger pads vs the item being picked from its grasp until it's let go; the rest of the
  gripper (and, while it's held, the arm) may touch that item but not push into it before the grasp.
- robot vs itself (an arm or gripper vs the torso, head, base or the other arm; the shoulder links
  that sit on the torso aside): at least SELF_GAP.
- the held item vs anything but the hand (table, other items, the bin before it's let go): no contact.
- a pair already closer than its gap at the start (the real crouch parks a hand 15 mm from the table
  edge) keeps that start distance less GAP_SLACK (never under GAP_MIN; `start_contact_ok`: never
  deeper than at the start, for a recovery from where a run stopped).

Clearances come from MuJoCo's own collision pipeline on a copy of the twin's model with collision
margins set (contacts are reported out to LOOK, with their signed distance): one mj_kinematics +
mj_collision per check (~20 us), not a distance query per geom pair.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Callable, Dict, Optional, Tuple

import mujoco
import numpy as np

REHEARSE_GAP = 0.020  # m: every robot part keeps this from the world in the rehearsal (else FAIL); = the IK's COLLISION_GAP
SELF_GAP = 0.008  # m: an arm / gripper keeps this from the torso, head, base and the other arm (the IK keeps 9)
# from space nobody saw (roplay.sim.keepout): no entry, no gap on top -- its edge is the camera's view
# edge, not a surface: anything in there is wholly out of view (a thing half in view is a seen obstacle,
# with the full gap); the checked distance is already short by half the surface points' spacing (1 cm)
# and the grid's cells count as unseen by their centres. The head's view edge passes the elbow's swing:
# 10 mm here failed the twin's live2 scene at the rise (8 mm).
UNSEEN_GAP = 0.0  # m
GAP_SLACK = 0.003  # m: a pair closer than its gap at the start may come this much closer still ...
GAP_MIN = 0.005  # m: ... but never under this
LOOK = 0.06  # m: clearances are measured (and reported) out to this
SELF_LOOK = 0.02
CHECK_EVERY = 5  # physics steps between clearance checks (10 ms at the twin's 2 ms step) -- at most; sooner when fast:
KEEPOUT_EVERY = 3  # clearance checks between unseen-space checks (30 ms) -- at most; sooner when fast:
KEEPOUT_STEP = 0.02  # m between the robot surface points checked against unseen space
# SIM-06 (audit 12-08): the cadence above was steps, not distance -- at the 1.5 rad/s transit class a link point moves
# 1-3 m/s, 10-30 mm between clearance checks (more than the 20 mm gap). Now a check also comes as soon as any robot
# point may have moved CHECK_SPACING_M since the last one (bound: the fastest robot joint's speed this step x
# speed_caps.lever_m_per_rad, the profile's worst link-point speed per joint rad/s), and an unseen-space check once it
# may have moved KEEPOUT_SPACING_M (half the unseen grid's 2 cm cell: a 2 cm unseen sliver can't be stepped over).
# Stricter only: never fewer checks than CHECK_EVERY / KEEPOUT_EVERY give.
CHECK_SPACING_M = REHEARSE_GAP / 2  # m
KEEPOUT_SPACING_M = 0.01  # m (= keepout.RES / 2)
LEVER_FALLBACK_M_PER_RAD = 2.14  # m/s per rad/s: the G2 profile's speed_caps.lever_m_per_rad (twin FK), for a
#                                  profile without one
# S9 (audit 12-08, SIM-01): the real arm's worst deviation from its plan by commanded joint speed, with lookahead
# (rad/s -> rad): 12-08 stop tests, 7 mrad at 1.0 and 16 mrad at 1.5 rad/s (configs/robots/agibot_g2_omnipicker.yaml,
# speed_classes comment); 5 mrad at 0.3 (docs/research/arm_lag_fit_1208.json track_rms_mrad 4.9-5.1, an rms taken as
# the worst: the only number there). Past the last point: unmeasured (speed_gap_check says so, fail closed).
TRACK_ERR_MEASURED = ((0.3, 0.005), (1.0, 0.007), (1.5, 0.016))
GAP_LEVER_M = 0.8  # m: joint -> hand lever the audit sized the deviation with (S9: "lever(0.8 m) x tracking_err")
GAP_SHARE = 0.5  # the deviation may use at most this share of REHEARSE_GAP (S9)
# The gap by phase (12-14): the real arm's deviation follows the speed it is *commanded* to run, not the session's cap.
# A gate given the session cap (ClearanceGate `cap_rad_s`) sizes its world gap at each check from the fastest joint
# command of the last SPEED_HOLD_S -- rehearsal_gap at the next measured speed at or above it (measured_speed_at: the
# same measured fit, no interpolating between its points), never above the cap's own gap -- so a slow grasp close
# (~0.1 rad/s) is held to the 20 mm it needs while a transit move over 1.0 rad/s keeps the 1.5 cap's full 25.6 mm.
# SPEED_HOLD_S: how long a commanded speed keeps sizing the gap after it. The real arm runs 55-87 ms behind its
# command and settles ~70 ms after it stops (docs/research/arm_lag_fit.md: the 11-28 bench fits, the 12-02 / 11-30
# stops): a deviation built at speed is gone ~160 ms later. 0.5 s is three times that.
SPEED_HOLD_S = 0.5
# The carry's floor (12-17, the user: "keep 20 and test lower and try to minimize"): the world gap of a carry stage
# (`<tool>:carry`, the held item on its way to the bin / place) is max(CARRY_GAP_ENV's mm, the S9 deviation term of its
# commanded speed) -- never under what the measured tracking at that speed needs (rehearsal_gap), never above the
# session's gap. Unset (the default): REHEARSE_GAP, as every other phase -- nothing changes. For robot trials of a
# candidate; the default stays 20 mm until the user picks.
CARRY_GAP_ENV = "ROPLAY_CARRY_GAP_MM"


def carry_gap_floor(env=None) -> Optional[float]:
    """The carry stage's gap floor from CARRY_GAP_ENV (m), or None (unset / unreadable: REHEARSE_GAP). Clipped to
    [GAP_MIN, REHEARSE_GAP]: a carry is never held to less than the gate's own minimum nor to more than the rest."""
    import os

    raw = (os.environ if env is None else env).get(CARRY_GAP_ENV, "").strip()
    if not raw:
        return None
    try:
        mm = float(raw)
    except ValueError:
        return None
    if not math.isfinite(mm):
        return None
    return min(REHEARSE_GAP, max(GAP_MIN, mm * 1e-3))

ROBOT = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
PAD_BODIES = ("inner_link4", "outer_link4")  # the OmniPicker's fingertips (rubber pads)

# geom classes in the gate's model
_NONE, _WORLD, _RIGHT, _LEFT, _SHOULDER, _TRUNK = 0, 1, 2, 3, 4, 5
# collision bits: world-world (items on the table, the held item), arm-world, arm-trunk, arm-arm
_BITS = {_WORLD: (1, 1), _RIGHT: (2, 1), _LEFT: (4, 1 | 2), _SHOULDER: (16, 1), _TRUNK: (8, 1 | 2 | 4)}


def _klass(name: str) -> int:
    if not name.startswith(ROBOT):
        return _WORLD
    if name.startswith(("arm_r_", "gripper_r_", "arm_l_", "gripper_l_")):
        if name.startswith(("arm_r_link1", "arm_r_link2", "arm_l_link1", "arm_l_link2")):
            return _SHOULDER  # sits on the torso
        return _RIGHT if name[name.index("_") + 1] == "r" else _LEFT
    return _TRUNK


class ClearanceGate:
    """Watch a SimRobot: `gate.attach()` hooks it into every physics step; `report()` at the end.

    item: the item being picked (its pads exemption); stage(): what the skills are doing now (their
    `activity`, "pick:grasp:obj_2"); held(): the name of the item in the hand, or None."""

    def __init__(self, robot, item: Optional[str] = None, stage: Optional[Callable[[], str]] = None,
                 held: Optional[Callable[[], Optional[str]]] = None, gap: float = REHEARSE_GAP,
                 self_gap: float = SELF_GAP, start_contact_ok: bool = False, every: int = CHECK_EVERY,
                 keepout=None, cap_rad_s: Optional[float] = None, base_gap: float = REHEARSE_GAP,
                 lever_m: float = GAP_LEVER_M):
        """keepout: a roplay.sim.keepout.KeepOut (space nobody saw): every moving robot part keeps the
        gap from it too (checked on the robot's surface points every KEEPOUT_EVERY steps).
        cap_rad_s: the session's speed cap, whose gap `gap` is (rehearsal_gap(cap_rad_s)["gap_m"]): the world gap is then
        sized at each check by the speed the joints are commanded to run (the fastest of the last SPEED_HOLD_S, at most
        the cap: rehearsal_gap(it, base_gap, lever_m)), never wider than `gap`; the start floors are still set against
        `gap`. None (default): `gap` everywhere, as ever."""
        t0 = time.perf_counter()
        self.r = robot
        m = robot.m
        self.gap, self.self_gap, self.every = float(gap), float(self_gap), max(1, int(every))
        # the gap by commanded speed (SPEED_HOLD_S): the session gap `gap` is its ceiling
        self.cap = None if cap_rad_s is None else float(cap_rad_s)
        self.base_gap, self.lever_m = float(base_gap), float(lever_m)
        self.gap_now = self.gap  # the world gap of the check being made
        self.v_now = None  # rad/s: the commanded speed that sized it (None: not sized by speed)
        self._vwin: list = []  # [(t, rad/s)] the window's commanded speeds, decreasing (its front: the peak)
        self._gap_memo: Dict[Tuple[float, float], Optional[float]] = {}
        # a carry stage's floor (CARRY_GAP_ENV; None: base_gap there too); only with the gap sized by speed
        self.carry_floor = carry_gap_floor() if self.cap is not None else None
        self.stage_gap: Dict[str, Dict] = {}  # stage -> {"gap_m": widest applied, "v": fastest command seen, "checks"}
        self._cmd_ids, self._cmd_prev, self._cmd_t = None, None, None
        prof = getattr(robot, "profile", None)
        act = getattr(robot, "_act", None)
        if self.cap is not None and prof is not None and act is not None:
            ids = [act[n] for n in prof.joints if n in act]  # arms, torso, head (the grippers aren't arm motion)
            if ids:
                self._cmd_ids = np.array(ids, int)
                self._servo_hz = float(prof.control.joint_servo_rate_hz)
        # SIM-05: the gaps must lie inside what the collision margins measure, or a pair closer than its gap but
        # beyond LOOK would never be reported (a silent pass)
        assert self.gap <= LOOK and self.self_gap <= SELF_LOOK, (self.gap, LOOK, self.self_gap, SELF_LOOK)
        # SIM-06: distance-based cadence (see CHECK_SPACING_M): the robot's dofs and its worst lever
        caps = getattr(getattr(robot, "profile", None), "speed_caps", None)
        lev = getattr(caps, "lever_m_per_rad", None)
        self.lever = float(lev) if lev else LEVER_FALLBACK_M_PER_RAD
        self._dofs = _robot_dofs(m)
        self._moved = self._ko_moved = 0.0  # m a robot point may have moved since the last check / unseen check
        self._since = 0  # physics steps since the last check
        self.max_gap_m = 0.0  # the most a robot point may have moved between two clearance checks (reported)
        self.start_contact_ok = start_contact_ok
        self.stage_fn = stage or (lambda: "")
        self.held_fn = held or (lambda: None)
        self.body_name = [m.body(b).name for b in range(m.nbody)]
        gb = m.geom_bodyid
        coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        floor = np.array([m.geom(g).name == "floor" or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                          for g in range(m.ngeom)])
        self.klass = np.array([_klass(self.body_name[gb[g]]) if coll[g] and not floor[g] else _NONE
                               for g in range(m.ngeom)], int)
        self.robot = np.isin(self.klass, (_RIGHT, _LEFT, _SHOULDER, _TRUNK))
        self.world = self.klass == _WORLD
        self.gripper = np.array([self.body_name[gb[g]].startswith("gripper_") for g in range(m.ngeom)])
        self.pad = self.gripper & np.array([self.body_name[gb[g]].endswith(PAD_BODIES) for g in range(m.ngeom)])
        self.item_body = m.body(item).id if item and _has_body(m, item) else -1
        self.bin_body = m.body("bin").id if _has_body(m, "bin") else -1
        self.geom_body = np.array(gb, int)
        # the gate's own model: bits so that only the pairs above are found, margins to measure them
        gm = copy.deepcopy(m)
        gm.geom_contype[:], gm.geom_conaffinity[:] = 0, 0
        gm.geom_margin[:], gm.geom_gap[:] = 0.0, 0.0
        for g in range(m.ngeom):
            k = int(self.klass[g])
            if k == _NONE:
                continue
            gm.geom_contype[g], gm.geom_conaffinity[g] = _BITS[k]
            gm.geom_margin[g] = LOOK if k == _WORLD else SELF_LOOK
        # the broadphase reads per-body copies of these (set at compile time): refresh them
        gm.body_contype[:], gm.body_conaffinity[:], gm.body_margin[:] = 0, 0, 0.0
        for g in range(m.ngeom):
            b = int(gb[g])
            gm.body_contype[b] |= int(gm.geom_contype[g])
            gm.body_conaffinity[b] |= int(gm.geom_conaffinity[g])
            gm.body_margin[b] = max(float(gm.body_margin[b]), float(gm.geom_margin[g]))
        self.gm, self.gd = gm, mujoco.MjData(gm)
        self.allow: Dict[Tuple[int, int], float] = {}
        self.started = False
        self.grasp_seen = False
        self.released = False
        self.n_steps = self.n_checks = 0
        self.min_world: Dict[str, Tuple[float, str]] = {}
        self.min_self: Dict[str, Tuple[float, str]] = {}
        self.violations: Dict[Tuple[str, str], Dict] = {}  # (stage, pair) -> worst
        self.hits: set = set()
        self._stage = "start"
        self._any_stage = False
        self.keepout = keepout
        self.stop_early = False  # set: the first violation interrupts the run (a try that can't pass)
        self.stopped = False
        self.ko_min: Dict[str, Tuple[float, str]] = {}
        self.ko_allow: Dict[int, float] = {}
        self.ko_note = getattr(keepout, "note", None)
        if keepout is not None:
            from roplay.sim.keepout import robot_surface

            gids, local = robot_surface(m, step=KEEPOUT_STEP, prefixes=("arm_", "gripper_", "body_", "head_"))
            self._ko_gids, self._ko_local = gids, local
            self._ko_geoms = np.unique(gids)
            self._ko_start = np.searchsorted(gids, self._ko_geoms)
            self._ko_end = np.r_[self._ko_start[1:], len(gids)]
            self._ko_last = None
            self._ko_rbound = m.geom_rbound[self._ko_geoms]
        self.cost_s = time.perf_counter() - t0

    # --- wiring ---------------------------------------------------------------------------------------
    def attach(self) -> "ClearanceGate":
        self.r.step_watch = self.on_step
        self.check(clear=True)  # the start: what's already close sets its own floor
        return self

    def detach(self) -> None:
        if getattr(self.r, "step_watch", None) == self.on_step:
            self.r.step_watch = None

    def on_step(self) -> None:
        self.n_steps += 1
        d = self.r.d
        if self._cmd_ids is not None:
            self._track_command(d)
        if d.ncon:
            t0 = time.perf_counter()
            self._classify(d.contact.geom[: d.ncon], d.contact.dist[: d.ncon], touch_only=True)
            self.cost_s += time.perf_counter() - t0
        if len(self._dofs):
            step = float(np.abs(d.qvel[self._dofs]).max()) * self.lever * float(self.r.m.opt.timestep)
            self._moved += step
            self._ko_moved += step
        self._since += 1
        if self._since >= self.every or self._moved >= CHECK_SPACING_M:
            self.check()
        if self.stop_early and self.violations and not self.stopped:
            # the verdict is already "no": end the try here (the skill stops as if held mid-move) rather
            # than running the rest of it -- a rehearsal that tries the next grip fits in the look's age limit
            from roplay.robot.interface import Interrupted

            self.stopped = True
            raise Interrupted(f"rehearsal gate: {self.why()}", self.r.now())

    # --- the gap by commanded speed ------------------------------------------------------------------------
    def _track_command(self, d) -> None:
        """After a physics step: the joints' command (their position actuators' ctrl) against the step before; a change
        is one servo tick's worth of motion, so its speed is the largest change x the servo rate. A step that follows a
        gap in time (a split rehearsal's kinematic leg: its speeds come from note_speed) only takes the command as it is."""
        c = d.ctrl[self._cmd_ids]
        t = float(d.time)
        prev, tp = self._cmd_prev, self._cmd_t
        self._cmd_prev, self._cmd_t = c.copy(), t
        if prev is None or t - tp > 1.5 * float(self.r.m.opt.timestep):
            return
        dq = float(np.abs(c - prev).max())
        if dq > 0.0:
            self.note_speed(t, dq * self._servo_hz)

    def note_speed(self, t: float, v: float) -> None:
        """A joint command at `v` rad/s at time `t` (the twin's own steps, or a planned leg's samples)."""
        w = self._vwin
        while w and w[-1][1] <= v:
            w.pop()
        w.append((float(t), float(v)))

    def speed_now(self, t: float) -> float:
        """The fastest joint command of the last SPEED_HOLD_S (rad/s; 0 when nothing moved)."""
        w = self._vwin
        while w and w[0][0] < t - SPEED_HOLD_S - 1e-9:
            w.pop(0)
        return w[0][1] if w else 0.0

    def gap_at(self, v: float, carry: bool = False) -> Optional[float]:
        """The world gap for a joint command at `v` rad/s: rehearsal_gap at the next measured speed at or above it
        (measured_speed_at: no interpolating between the measured speeds), never above the session's (`gap`, the
        cap's). A command faster than the cap is clipped to it: the twin's servo refuses a commanded step above the
        cap, so what reads faster is a hold snapping the command to where the joints are, not motion. None: the fit
        has no data for it (the caller fails closed). carry: a carry stage's check, its floor `carry_floor`
        (CARRY_GAP_ENV) in place of `base_gap` -- the S9 deviation term still holds."""
        v = min(float(v), self.cap) if self.cap is not None else float(v)
        base = self.carry_floor if carry and self.carry_floor is not None else self.base_gap
        key = (round(v, 3), round(base, 5))
        if key not in self._gap_memo:
            at = measured_speed_at(key[0])
            g = rehearsal_gap(at, base=base, lever_m=self.lever_m) if at is not None else {"ok": False}
            self._gap_memo[key] = None if not g["ok"] else min(float(g["gap_m"]), self.gap)
        return self._gap_memo[key]

    def _size_gap(self) -> None:
        """The world gap for the check about to be made (and the stage's books of it)."""
        if self._cmd_ids is None:
            return
        v = self.speed_now(self.r.now())
        st = self._phase()
        g = self.gap_at(v, carry=self.carry_floor is not None and st.split(":")[1:2] == ["carry"])
        self.v_now = v
        self.gap_now = self.gap if g is None else g
        b = self.stage_gap.get(st)  # (replaced, never changed in place: TrajectoryGate.snapshot's shallow copy keeps it)
        self.stage_gap[st] = ({"gap_m": self.gap_now, "v": v, "checks": 1} if b is None else
                              {"gap_m": max(b["gap_m"], self.gap_now), "v": max(b["v"], v), "checks": b["checks"] + 1})
        if g is None:  # no measured fit for this speed: fail closed (can't happen below a cap rehearsal_gap passed)
            key = (st, "speed|unmeasured")
            if key not in self.violations:
                self.violations[key] = {"stage": st, "pair": "speed|unmeasured", "kind": "speed", "dist_m": 0.0,
                                        "need_m": round(self.gap, 4), "t": round(self.r.now(), 2)}

    def check(self, clear: bool = False) -> None:
        """One clearance check of the robot's state now."""
        t0 = time.perf_counter()
        self._size_gap()
        d, gd = self.r.d, self.gd
        gd.qpos[:] = d.qpos
        if self.gm.nmocap:
            gd.mocap_pos[:], gd.mocap_quat[:] = d.mocap_pos, d.mocap_quat
        mujoco.mj_kinematics(self.gm, gd)
        mujoco.mj_collision(self.gm, gd)
        self.n_checks += 1
        self.max_gap_m = max(self.max_gap_m, self._moved)
        self._moved, self._since = 0.0, 0
        if gd.ncon:
            self._classify(gd.contact.geom[: gd.ncon].copy(), gd.contact.dist[: gd.ncon].copy(), start=clear)
        if self.keepout is not None and (clear or self.n_checks % KEEPOUT_EVERY == 0
                                         or self._ko_moved >= KEEPOUT_SPACING_M):
            self._ko_moved = 0.0
            self._check_keepout(start=clear)
        self.started = True
        self.cost_s += time.perf_counter() - t0

    def _check_keepout(self, start: bool = False) -> None:
        """The robot's moving parts vs space nobody saw: geoms whose bounding sphere is well clear are
        skipped, the rest are checked point by point (less half the points' spacing)."""
        from roplay.sim.keepout import world_points

        gd, ko = self.gd, self.keepout
        pos = gd.geom_xpos[self._ko_geoms]
        rot = gd.geom_xmat[self._ko_geoms]
        cen = ko.clearance(pos) - self._ko_rbound
        near = cen < UNSEEN_GAP + LOOK
        if not start and self._ko_last is not None:  # parts that haven't moved since last looked at (a still
            # torso, the idle arm): same answer as then
            moved = (np.abs(pos - self._ko_last[0]).max(1) > 5e-4) | (np.abs(rot - self._ko_last[1]).max(1) > 1e-3)
            near &= moved
        else:
            self._ko_last = (pos.copy(), rot.copy())
        near = np.flatnonzero(near)
        if not len(near):
            return
        self._ko_last[0][near], self._ko_last[1][near] = pos[near], rot[near]
        stage = self._phase()
        a, b_ = self._ko_start[near], self._ko_end[near]
        idx = np.concatenate([np.arange(x, y) for x, y in zip(a, b_)])
        c_all = ko.clearance(world_points(gd, self._ko_gids[idx], self._ko_local[idx]))
        cuts = np.r_[0, np.cumsum(b_ - a)[:-1]]
        mins = np.minimum.reduceat(c_all, cuts) - KEEPOUT_STEP / 2
        for k, c in zip(near, mins.tolist()):
            g = int(self._ko_geoms[k])
            b = int(self.geom_body[g])
            need = UNSEEN_GAP
            if start and c < need:
                self.ko_allow[b] = min(self.ko_allow.get(b, np.inf), max(GAP_MIN, c - GAP_SLACK) if not
                                       self.start_contact_ok else c - GAP_SLACK)
            if b in self.ko_allow:
                need = min(need, self.ko_allow[b])
            pn = self.body_name[b]
            if need >= UNSEEN_GAP - 1e-9 and c < self.ko_min.get(stage, (np.inf,))[0]:
                self.ko_min[stage] = (c, f"{pn}|unseen space")
            if c < need - 1e-6:
                desc = f"{pn}|unseen space"
                v = self.violations.get((stage, desc))
                if v is None or c < v["dist_m"]:
                    self.violations[(stage, desc)] = {"stage": stage, "pair": desc, "kind": "unseen",
                                                      "dist_m": round(c, 4), "need_m": round(need, 4),
                                                      "t": round(self.r.now(), 2)}

    # --- the rules --------------------------------------------------------------------------------------
    def _phase(self) -> str:
        st = self.stage_fn() or ""
        if st:
            self._any_stage = True
            parts = st.split(":")
            self._stage = ":".join(parts[:2]) if len(parts) >= 3 else st
            if len(parts) >= 3 and parts[0] == "pick" and parts[1] in ("grasp", "close", "lift") and \
                    self.item_body >= 0 and parts[2] == self.body_name[self.item_body]:
                self.grasp_seen = True
            if parts[1:2] and parts[1] in ("rise", "retreat") and self.grasp_seen:
                self.released = True
        else:
            self._stage = "home" if self._any_stage else "start"
        return self._stage

    def _classify(self, gg: np.ndarray, dist: np.ndarray, touch_only: bool = False, start: bool = False) -> None:
        if touch_only:  # (every physics step: only the touching contacts can count -- the same ones, in the same order)
            neg = dist < 0
            if not neg.any():
                return
            if not neg.all():
                gg, dist = gg[neg], dist[neg]
        g1, g2 = gg[:, 0], gg[:, 1]
        r1, r2 = self.robot[g1], self.robot[g2]
        w1, w2 = self.world[g1], self.world[g2]
        rw = (r1 & w2) | (r2 & w1)
        rr = r1 & r2
        held = self.held_fn()
        held_b = -1
        if held is not None:
            try:
                held_b = self.r.m.body(held).id
            except KeyError:
                held_b = -1
        ww = w1 & w2 & ((self.geom_body[g1] == held_b) | (self.geom_body[g2] == held_b)) if held_b >= 0 else \
            np.zeros(len(g1), bool)
        if touch_only:
            sel = (rw | ww) & (dist < 0)
            if not sel.any():
                return
        else:
            sel = rw | rr | ww
            if not sel.any():
                return
        stage = self._phase()
        in_window = self.grasp_seen and not self.released
        for k in np.flatnonzero(sel):
            a, b, dd = int(g1[k]), int(g2[k]), float(dist[k])
            if rw[k]:
                part, thing = (a, b) if self.robot[a] else (b, a)
                tb = int(self.geom_body[thing])
                # (the gap of this check, by commanded speed; the start floors are set against the session's, `gap`)
                need, top = self.gap_now, self.gap
                if tb == self.item_body:
                    if self.pad[part] and (in_window or stage.endswith("release")):
                        continue  # the fingertips on the item they're picking
                    if self.gripper[part] or in_window or tb == held_b or stage.endswith("release"):
                        need = top = 0.0  # the hand at the item it's after: may come close, not push into it
                kind = "world"
            elif rr[k]:
                part, thing = (a, b) if self.klass[a] in (_RIGHT, _LEFT) else (b, a)
                need, kind = self.self_gap, "self"
                top = need
            else:
                part, thing = (a, b) if self.geom_body[a] == held_b else (b, a)
                if stage.endswith("release"):
                    continue  # letting go: it lands in the bin (on its floor, the table under it, what's in there)
                need, kind = 0.0, "held"
                top = need
            key = (min(a, b), max(a, b))
            if start and not touch_only and dd < top:
                self.allow[key] = dd - GAP_SLACK if self.start_contact_ok else max(GAP_MIN, dd - GAP_SLACK)
                if not self.start_contact_ok:
                    self.allow[key] = min(self.allow[key], top)
            if key in self.allow and kind != "held":
                need = min(need, self.allow[key])
            pn, tn = self.body_name[self.geom_body[part]], self.body_name[self.geom_body[thing]]
            if not touch_only and kind != "held":
                book = self.min_world if kind == "world" else self.min_self
                if need >= (self.gap_now if kind == "world" else self.self_gap) - 1e-9:  # pairs held to the full gap
                    if dd < book.get(stage, (np.inf,))[0]:
                        book[stage] = (dd, f"{pn}|{tn}", need)  # (need: the gap it was held to there)
            if dd < need - 1e-6:
                desc = f"{pn}|{tn}"
                if dd < 0:
                    self.hits.add(f"{tn}|{pn}" if kind == "held" else desc)
                if kind == "held" and dd >= 0:
                    continue
                v = self.violations.get((stage, desc))
                if v is None or dd < v["dist_m"]:
                    self.violations[(stage, desc)] = {"stage": stage, "pair": desc, "kind": kind,
                                                      "dist_m": round(dd, 4), "need_m": round(need, 4),
                                                      "t": round(self.r.now(), 2)}

    # --- the verdict ----------------------------------------------------------------------------------------
    @property
    def ok(self) -> bool:
        return not self.violations

    def report(self) -> Dict:
        """min clearance per stage (world: robot vs world at the full gap; self), every violation (worst
        per stage and pair), the start-pose exceptions, and what it cost."""
        def book(b):
            return {st: {"m": round(float(v[0]), 4), "pair": v[1],
                         **({"need_m": round(float(v[2]), 4)} if len(v) > 2 else {})} for st, v in b.items()}

        worst = sorted(self.violations.values(), key=lambda v: v["dist_m"] - v["need_m"])
        names = lambda k: f"{self.body_name[self.geom_body[k[0]]]}|{self.body_name[self.geom_body[k[1]]]}"  # noqa: E731
        return {"ok": self.ok, "gap_m": self.gap, "self_gap_m": self.self_gap, "unseen_gap_m": UNSEEN_GAP,
                "min_world_m": book(self.min_world), "min_self_m": book(self.min_self),
                "min_unseen_m": book(self.ko_min), "unseen": self.ko_note,
                "violations": worst[:20], "n_violations": len(worst),
                "start_exceptions": {names(k): round(v, 4) for k, v in list(self.allow.items())[:20]},
                "steps": self.n_steps, "checks": self.n_checks, "cost_s": round(self.cost_s, 2),
                "max_move_between_checks_m": round(self.max_gap_m, 4),
                # the gap by commanded speed (cap_rad_s): per stage, the widest world gap applied and the fastest
                # joint command that sized it (of the last SPEED_HOLD_S); None: `gap_m` everywhere
                "gap_by_stage": ({st: {"gap_m": round(b["gap_m"], 4), "cmd_rad_s": round(b["v"], 3),
                                       "checks": b["checks"]} for st, b in self.stage_gap.items()}
                                 if self._cmd_ids is not None else None),
                "cap_rad_s": self.cap, "speed_hold_s": SPEED_HOLD_S if self._cmd_ids is not None else None}

    def why(self) -> str:
        if self.ok:
            return ""
        v = sorted(self.violations.values(), key=lambda v: v["dist_m"] - v["need_m"])[0]
        more = f" (+{len(self.violations) - 1} more)" if len(self.violations) > 1 else ""
        if v["kind"] == "speed":
            return (f"a joint was commanded faster than any measured tracking at {v['stage']}: the gap it needs "
                    f"is unknown{more}")
        what = "touched" if v["dist_m"] < 0 else "too close"
        return (f"{what}: {v['pair']} {v['dist_m'] * 1e3:.0f} mm (needs {v['need_m'] * 1e3:.0f}) "
                f"at {v['stage']}{more}")


def _robot_dofs(m) -> np.ndarray:
    """The dof (qvel) indices of the robot's hinge / slide joints (arms, grippers, torso, head): what moves a
    robot point (the items' free joints and the base's planar ones aside)."""
    out = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        if m.body(int(m.jnt_bodyid[j])).name.startswith(ROBOT):
            out.append(int(m.jnt_dofadr[j]))
    return np.array(out, int)


def tracking_err_at(cap_rad_s: float) -> Optional[float]:
    """The real arm's worst deviation from its plan (rad) at a commanded joint speed, from TRACK_ERR_MEASURED
    (linear between the measured speeds; the lowest one's below it). None: faster than anything measured."""
    v = float(cap_rad_s)
    xs, ys = zip(*TRACK_ERR_MEASURED)
    if v > xs[-1] + 1e-9:
        return None
    return float(np.interp(v, xs, ys))


SPEED_TOL = 1e-3  # rad/s: a command this close to a measured speed counts as it (the servo rounds to its ticks)


def measured_speed_at(v: float) -> Optional[float]:
    """The slowest measured speed of TRACK_ERR_MEASURED at or above `v` rad/s (within SPEED_TOL): the speed whose
    measured tracking covers a command at `v` without assuming anything between the measurements (the stop tests
    ran a speed class; a command between two of them is held to the faster one's error). None: faster than
    anything measured."""
    for x, _ in TRACK_ERR_MEASURED:
        if float(v) <= x + SPEED_TOL:
            return float(x)
    return None


def speed_gap_check(cap_rad_s: float, gap: float = REHEARSE_GAP, lever_m: float = GAP_LEVER_M) -> Dict:
    """S9 (audit 12-08, SIM-01): does the rehearsal's gap still cover the real arm's deviation from its plan at this
    session cap? The twin arm follows its plan exactly (no command delay), so the gap is all that covers it.
    {"ok", "cap_rad_s", "track_err_rad", "deviation_m", "limit_m", "why"} -- ok only when lever x tracking error stays
    within GAP_SHARE of the gap; an unmeasured speed is not ok (fail closed). Read-only: who calls it decides (warn,
    or refuse the CLEAR cap: the user's call)."""
    err = tracking_err_at(cap_rad_s)
    limit = GAP_SHARE * float(gap)
    if err is None:
        return {"ok": False, "cap_rad_s": float(cap_rad_s), "track_err_rad": None, "deviation_m": None,
                "limit_m": limit, "why": f"{cap_rad_s:g} rad/s is faster than any measured tracking "
                                         f"({TRACK_ERR_MEASURED[-1][0]:g} rad/s): the gap's cover is unknown"}
    dev = float(lever_m) * err
    ok = dev <= limit + 1e-12
    why = None if ok else (f"at {cap_rad_s:g} rad/s the real arm strays up to {err * 1e3:.0f} mrad from its plan, "
                           f"{dev * 1e3:.1f} mm at a {lever_m:g} m lever: more than {GAP_SHARE:.0%} of the rehearsal's "
                           f"{gap * 1e3:.0f} mm gap")
    return {"ok": ok, "cap_rad_s": float(cap_rad_s), "track_err_rad": err, "deviation_m": round(dev, 4),
            "limit_m": limit, "why": why}


def rehearsal_gap(cap_rad_s: float, base: float = REHEARSE_GAP, lever_m: float = GAP_LEVER_M) -> Dict:
    """S9, the user's "widen the allowance" (12-08): the rehearsal's world gap for a session whose real arm may run up to
    `cap_rad_s`. The twin arm follows its plan exactly, so the gap must leave room for the real arm's measured
    deviation: gap = max(base, lever x tracking_err_at(cap) / GAP_SHARE). Only ever wider than REHEARSE_GAP (a
    faster cap asks the twin for MORE clearance, never less). A cap faster than anything measured (TRACK_ERR_MEASURED)
    fails closed, as speed_gap_check does: no extrapolation, no fallback to a slower measurement -- "ok" False, gap_m
    None and a speakable `why`. Likewise a widened gap past what the gate measures (LOOK).
    {"ok", "gap_m", "base_m", "cap_rad_s", "track_err_rad", "deviation_m", "lever_m", "share", "widened", "why"}"""
    cap = float(cap_rad_s)
    err = tracking_err_at(cap)
    out = {"ok": False, "gap_m": None, "base_m": float(base), "cap_rad_s": cap, "track_err_rad": err,
           "deviation_m": None, "lever_m": float(lever_m), "share": GAP_SHARE, "widened": False, "why": None}
    if err is None:
        out["why"] = (f"the arm's speed cap of {cap:g} radians a second is faster than I have measured it track "
                      f"(up to {TRACK_ERR_MEASURED[-1][0]:g}), so I can't size the clearance it needs")
        return out
    dev = float(lever_m) * err
    gap = max(float(base), dev / GAP_SHARE)
    out.update(deviation_m=round(dev, 4), gap_m=round(gap, 4), widened=gap > float(base) + 1e-12)
    if gap > LOOK + 1e-12:  # (SIM-05: the gate couldn't see a pair that close; can't happen with today's table)
        out.update(gap_m=None, why=f"at {cap:g} radians a second the arm needs {gap * 1e3:.0f} millimetres of "
                                   f"clearance, more than the rehearsal can measure")
        return out
    out["ok"] = True
    return out


def _has_body(m, name: str) -> bool:
    try:
        m.body(name)
        return True
    except KeyError:
        return False


def min_clearance_line(rep: Dict) -> str:
    """One line: the smallest robot-world clearance per stage (mm); with the gap by commanded speed
    (rep["gap_by_stage"]), the gap that closest pair was held to after a slash ("pick:close 22/20": 22 mm kept where
    20 were needed then)."""
    w = rep.get("min_world_m") or {}
    by = rep.get("gap_by_stage") or {}

    def one(st, v):
        return f"{st} {v['m'] * 1e3:.0f}" + (f"/{v['need_m'] * 1e3:.0f}" if by and "need_m" in v else "")

    return ", ".join(one(st, v) for st, v in w.items())


def gap_by_stage_line(rep: Dict) -> str:
    """One line: the world gap each stage was held to by its commanded joint speed (rehearsal receipts / logs):
    "pick:close 20.0 mm @0.20, discard:carry 25.6 mm @1.50" (the widest of the stage, the fastest command of the
    last SPEED_HOLD_S that sized it, rad/s). "" when the gap wasn't sized by speed."""
    by = rep.get("gap_by_stage") or {}
    return ", ".join(f"{st} {b['gap_m'] * 1e3:.1f} mm @{b['cmd_rad_s']:.2f}" for st, b in by.items())

