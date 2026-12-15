"""The rehearsal's clearance gate as a function over a planned trajectory's samples (no physics).

    tg = TrajectoryGate(model, item="obj_4", keepout=ko, start_qpos=d.qpos)   # start floors, as the gate's attach()
    tg.check_leg(qpos0, samples, held=("obj_4", "right"))                       # one free-space leg
    tg.report(), tg.ok, tg.why()                                                # ClearanceGate's own report / verdict

Same rules, margins and code as the stepped gate (roplay.sim.gate.ClearanceGate: its `_classify` and
`_check_keepout` run on each sample): robot vs world >= REHEARSE_GAP (pads / gripper vs the item being
picked exempted as there), robot vs itself >= SELF_GAP, no entry into unseen space, the held item
touching nothing; pairs already closer at the start keep their start floor (less GAP_SLACK, never under
GAP_MIN). What differs from the stepped gate is only *which states* are checked:

- the stepped gate checks the twin's measured state every CHECK_EVERY physics steps (and unseen space
  every KEEPOUT_EVERY checks); this checks exactly the planned samples (commanded joints), unseen space
  at every sample by default (`keepout_every`, 1 = every sample: never fewer checks than the stepped one);
- the world is the leg's start state (`qpos0`: items, fingers, the other arm, head, torso as they were),
  with the samples' joints set over it, and the held item carried rigidly by its hand (the pose it had in
  the hand at the leg's start). No contact forces, no tracking lag, nothing settling.

For the free-space legs (reach, carry, retreat, home) a cuRobo plan (or any planner's) is verified with
this; the contact windows (close + lift, the drop) stay physics (roplay.sim.split).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.sim.gate import KEEPOUT_EVERY, ClearanceGate

Sample = Tuple[float, Mapping[str, float], str]  # (t s, {joint: rad}, activity e.g. "discard:carry:obj_4")


class _Pose:
    """What ClearanceGate reads from its robot: the model, a state and the time."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData):
        self.m, self.d, self.t = m, d, 0.0

    def now(self) -> float:
        return self.t


class TrajectoryGate:
    """A ClearanceGate driven by samples instead of physics steps. `gate`: wrap an existing one (the
    rehearsal's: its floors, stage state and report are shared, so the verdict is one), else a new one on
    `m` (needs `start_qpos` for the start floors, as ClearanceGate.attach does)."""

    def __init__(self, m: Optional[mujoco.MjModel] = None, item: Optional[str] = None, keepout=None,
                 start_qpos: Optional[np.ndarray] = None, start_mocap: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                 gate: Optional[ClearanceGate] = None, keepout_every: int = 1, start_contact_ok: bool = False):
        if gate is None:
            if m is None:
                raise ValueError("TrajectoryGate needs a model or a gate")
            pose = _Pose(m, mujoco.MjData(m))
            if start_qpos is not None:
                pose.d.qpos[:] = start_qpos
            if start_mocap is not None and m.nmocap:
                pose.d.mocap_pos[:], pose.d.mocap_quat[:] = start_mocap
            gate = ClearanceGate(pose, item=item, keepout=keepout, start_contact_ok=start_contact_ok)
            gate.check(clear=True)  # the start: what's already close sets its own floor (attach() without the hook)
        self.gate = gate
        self.m = gate.r.m
        self.keepout_every = max(1, int(keepout_every))
        self._adr: Dict[str, int] = {}
        self.n_samples = 0

    # --- the check ------------------------------------------------------------------------------------
    def _links(self) -> Dict[str, List[Tuple[int, float, float, float, float]]]:
        """driver joint -> [(linked joint's qpos adr, its qpos0, c0, c1, driver's qpos0)] (linear JOINT equalities)."""
        if getattr(self, "_link_map", None) is None:
            m = self.m
            self._link_map = {}
            for e in range(m.neq):
                if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0 and m.eq_active0[e]:
                    j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
                    a1, a2 = int(m.jnt_qposadr[j1]), int(m.jnt_qposadr[j2])
                    c = m.eq_data[e]
                    self._link_map.setdefault(m.joint(j2).name, []).append(
                        (a1, float(m.qpos0[a1]), float(c[0]), float(c[1]), float(m.qpos0[a2])))
        return self._link_map

    def _qadr(self, name: str) -> int:
        a = self._adr.get(name)
        if a is None:
            a = self._adr[name] = int(self.m.jnt_qposadr[self.m.joint(name).id])
        return a

    def check_leg(self, qpos0: np.ndarray, samples: Sequence[Sample], held: Optional[Tuple[str, str]] = None,
                  mocap: Optional[Tuple[np.ndarray, np.ndarray]] = None, phase: Optional[Dict] = None,
                  carry: bool = True) -> Dict:
        """Check one leg's samples. qpos0: the full twin state at the leg's start (sets everything the
        samples don't name). held: (item, arm) in the hand: it may touch nothing (the rehearsal's rule:
        outside the pick's own stages) and, `carry`, is carried rigidly by that arm's hand from its pose at
        qpos0 (False: the samples are full states that place it themselves). A sample naming a gripper's
        driver joint sets its linked finger joints too (the OmniPicker linkage's joint equalities).
        phase: the gate's pick-window state to start the leg from ({"grasp_seen", "released"}; default: as
        the gate has it now -- in order, after the stages before it). Returns this leg's own summary
        {"ok", "violations", "min_world_m", "min_self_m", "min_unseen_m", "samples"}; the shared gate keeps
        the whole run's books."""
        g = self.gate
        m = self.m
        d = mujoco.MjData(m)
        d.qpos[:] = qpos0
        if mocap is not None and m.nmocap:
            d.mocap_pos[:], d.mocap_quat[:] = mocap
        mujoco.mj_kinematics(m, d)
        attach = _Attach(m, d, *held) if held is not None and carry else None
        pose = _Pose(m, d)
        saved = g.r, g.stage_fn, g.held_fn
        if phase:
            g.grasp_seen = bool(phase.get("grasp_seen", g.grasp_seen))
            g.released = bool(phase.get("released", g.released))
        v0 = dict(g.violations)
        b0 = ({**g.min_world}, {**g.min_self}, {**g.ko_min})
        g.min_world, g.min_self, g.ko_min = {}, {}, {}
        cur = {"stage": ""}
        name = held[0] if held else None
        g.r, g.stage_fn = pose, (lambda: cur["stage"])
        g.held_fn = lambda: name if not cur["stage"].startswith("pick:") else None  # (as rehearse() has it)
        sized = getattr(g, "_cmd_ids", None) is not None  # (the gap by commanded speed: from the samples' own speeds)
        prev = None
        try:
            for k, (t, q, stage) in enumerate(samples):
                if sized:
                    prev = _note_sample_speed(g, prev, float(t), q)
                for j, v in q.items():
                    if not j.startswith("_"):
                        d.qpos[self._qadr(j)] = v
                        for a1, r1, c0, c1, ref in self._links().get(j, ()):
                            d.qpos[a1] = r1 + c0 + c1 * (v - ref)
                if attach is not None:
                    mujoco.mj_kinematics(m, d)
                    attach.place(d)
                pose.t, cur["stage"] = float(t), stage or ""
                self._check(k)
            self.n_samples += len(samples)
        finally:
            g.r, g.stage_fn, g.held_fn = saved
        leg = {"min_world_m": _book(g.min_world), "min_self_m": _book(g.min_self), "min_unseen_m": _book(g.ko_min)}
        for old, new in zip(b0, (g.min_world, g.min_self, g.ko_min)):  # the run's books: per-stage minimum
            for st, v in new.items():
                if st not in old or v[0] < old[st][0]:
                    old[st] = v
        g.min_world, g.min_self, g.ko_min = b0
        new = [v for k, v in g.violations.items() if v0.get(k) is not v]
        leg.update(ok=not new, violations=sorted(new, key=lambda v: v["dist_m"] - v["need_m"]), samples=len(samples))
        return leg

    def _check(self, k: int) -> None:
        """ClearanceGate.check on the sample's state, with unseen space every `keepout_every` samples."""
        import time

        g = self.gate
        t0 = time.perf_counter()
        g._size_gap()  # (the gap by commanded speed, when the gate has it: the samples' speeds, noted by check_leg)
        d, gd = g.r.d, g.gd
        gd.qpos[:] = d.qpos
        if g.gm.nmocap:
            gd.mocap_pos[:], gd.mocap_quat[:] = d.mocap_pos, d.mocap_quat
        mujoco.mj_kinematics(g.gm, gd)
        mujoco.mj_collision(g.gm, gd)
        g.n_checks += 1
        if gd.ncon:
            g._classify(gd.contact.geom[: gd.ncon].copy(), gd.contact.dist[: gd.ncon].copy())
        if g.keepout is not None and k % self.keepout_every == 0:
            g._check_keepout()
        g.started = True
        g.cost_s += time.perf_counter() - t0

    # --- a trial check (a planner's leg that may be dropped for another) -------------------------------------
    _STATE = ("violations", "hits", "allow", "ko_allow", "min_world", "min_self", "ko_min", "n_checks", "n_steps",
              "cost_s", "started", "_stage", "_any_stage", "grasp_seen", "released", "stopped", "_ko_last",
              "_vwin", "stage_gap", "gap_now", "v_now")

    def snapshot(self) -> Dict:
        """Everything a check_leg can change in the shared gate (its books, verdict, counters, stage state and
        the unseen-space cache), to put back with restore(): a leg checked in between then never happened."""
        g = self.gate
        out = {"_n_samples": self.n_samples}
        for k in self._STATE:
            if not hasattr(g, k):
                continue
            v = getattr(g, k)
            if isinstance(v, (dict, set, list)):
                v = type(v)(v)  # (the values are replaced, never changed in place: a shallow copy keeps them)
            elif k == "_ko_last" and v is not None:
                v = (v[0].copy(), v[1].copy())
            out[k] = v
        return out

    def restore(self, snap: Dict) -> None:
        g = self.gate
        self.n_samples = snap["_n_samples"]
        for k, v in snap.items():
            if k == "_n_samples":
                continue
            if isinstance(v, (dict, set, list)):
                v = type(v)(v)
            elif k == "_ko_last" and v is not None:
                v = (v[0].copy(), v[1].copy())
            setattr(g, k, v)

    # --- the verdict: the gate's own ----------------------------------------------------------------------
    @property
    def ok(self) -> bool:
        return self.gate.ok

    def report(self) -> Dict:
        return self.gate.report()

    def why(self) -> str:
        return self.gate.why()


class _Attach:
    """An item carried rigidly by an arm's hand (the body of the arm's last joint): its pose in the hand
    at the leg's start is kept for every sample."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, item: str, arm: str):
        self.hand = hand_body(m, arm)
        b = m.body(item)
        j = int(m.body_jntadr[b.id])
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{item} has no free joint to carry")
        self.qadr, self.dadr = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        R_h, p_h = d.xmat[self.hand].reshape(3, 3), d.xpos[self.hand]
        self.rel_p = R_h.T @ (d.xpos[b.id] - p_h)
        self.rel_R = R_h.T @ d.xmat[b.id].reshape(3, 3)

    def place(self, d: mujoco.MjData) -> None:
        R_h, p_h = d.xmat[self.hand].reshape(3, 3), d.xpos[self.hand]
        p = p_h + R_h @ self.rel_p
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R_h @ self.rel_R).ravel())
        d.qpos[self.qadr:self.qadr + 3] = p
        d.qpos[self.qadr + 3:self.qadr + 7] = q
        d.qvel[self.dadr:self.dadr + 6] = 0.0


def hand_body(m: mujoco.MjModel, arm: str, profile=None) -> int:
    """The body an arm's hand (gripper) hangs from: the body of the arm's last joint."""
    from roplay.embodiment.profile import load_profile

    P = profile or load_profile("agibot_g2_omnipicker")
    return int(m.jnt_bodyid[m.joint(P.arms[arm].joints[-1]).id])


def _note_sample_speed(g: ClearanceGate, prev: Optional[Tuple[float, Mapping[str, float]]], t: float,
                       q: Mapping[str, float]) -> Tuple[float, Mapping[str, float]]:
    """The gate's gap by commanded speed on a planned leg: the fastest joint (arms, torso, head; not the grippers'
    drivers) from the previous sample to this one, noted at this sample's time. A leg's first sample notes nothing
    (the gate's window still holds what came before it)."""
    if prev is not None:
        t0, q0 = prev
        dt = t - t0
        if dt > 1e-9:
            dq = max((abs(float(v) - float(q0[j])) for j, v in q.items()
                      if j in q0 and not j.startswith("_") and "gripper" not in j), default=0.0)
            if dq > 0.0:
                g.note_speed(t, dq / dt)
    return t, q


def _book(b: Dict) -> Dict:
    return {st: {"m": round(float(v[0]), 4), "pair": v[1]} for st, v in b.items()}


def samples_from_cmd(cmd: Dict, t0: float, t1: float) -> List[Sample]:
    """A recorded rehearsal's commanded ticks (traj["cmd"]) with t0 <= t < t1, as samples (the full
    commanded pose, and the activity at each)."""
    names, const = list(cmd["names"]), dict(cmd.get("const") or {})
    marks = sorted(cmd.get("marks") or [])
    out: List[Sample] = []
    st, mi = "", 0
    for k, (t, q) in enumerate(zip(cmd["t"], cmd["q"])):
        while mi < len(marks) and marks[mi][0] <= k:
            st = marks[mi][1]
            mi += 1
        if t0 - 1e-9 <= t < t1:
            out.append((t, {**const, **dict(zip(names, q))}, st))
    return out


__all__: List[str] = ["TrajectoryGate", "samples_from_cmd", "hand_body", "Sample"]
