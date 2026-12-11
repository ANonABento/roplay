"""The rehearsal split into free-space legs (kinematic, verified at their samples) and contact windows
(physics), behind a flag. Default OFF: the rehearsal is today's, bit for bit (SimRobot.step_mode None).

    ROPLAY_REHEARSAL_SPLIT=on            # or rehearse(..., split=True): reach, retreat, home kinematic
    ROPLAY_REHEARSAL_SPLIT=carry         # or split="carry": the carry too (the item rigid in the hand)

With it on, the skills run exactly as today; only how the twin advances changes, by stage:
- free-space legs (FREE_STAGES: the reach, the retreat after the drop, the way home; + CARRY_STAGES):
  no physics. Each tick puts the commanded joints straight into the twin (no tracking lag), the open hand's
  fingers at their command (the OmniPicker linkage's own equalities), the held item carried rigidly by its
  hand, and records the tick as a sample. When the leg ends, its samples go through the gate's own rules
  as a trajectory check (roplay.sim.gate_traj.TrajectoryGate on the rehearsal's ClearanceGate: one gate,
  one report, one verdict).
- contact windows (everything else: pre-grasp, grasp, close, lift, probe, put-back, lower, release, rise,
  the look): physics, stepped and watched by the gate as today.

A free-space leg changes the twin only by where it ends (the start of the next contact window is the
same whatever path got there), so another planner can supply the leg's path: `planner(leg) -> samples
| None` is asked at each leg's end with the leg's start / end state; its samples (same start and end,
within END_TOL) are what the gate checks, else the skills' own are. (The recording, traj["cmd"], keeps the
skills' commands either way: the real run replays those.) A planner with `fallback = True` puts its leg
on trial: the gate checks it and, if it refuses, the check is undone (TrajectoryGate.snapshot / restore)
and the skills' own leg is checked instead (roplay.sim.curobo_service.CuroboLegs: cuRobo, else today's).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.sim.gate_traj import Sample, TrajectoryGate, _Attach

# The carry is free space for the arm but not for the grip: on 12-05 cube_right_1641 (side25, the grip that
# slipped on the robot) the stepped rehearsal sees the cube slip in the hand during the carry and touch the
# table; carried rigidly, the same rehearsal passed. So by default the carry stays physics (the hold is a
# contact outcome), and CARRY_STAGES joins the free set only when asked (free=FREE_STAGES + CARRY_STAGES):
# for timing a planner's carry path, with the hold checked some other way (physics draws on that path).
FREE_STAGES = ("pick:reach", "discard:retreat", "place:retreat", "home")
CARRY_STAGES = ("discard:carry", "place:carry")
END_TOL = 1e-3  # rad: a substitute leg must start and end where the skills' own did


def split_mode(value=None) -> Optional[Tuple[str, ...]]:
    """The free-space stages a split rehearsal runs kinematically, or None (off: today's rehearsal).
    value: rehearse()'s `split` (True / "on", "carry", False); None: env ROPLAY_REHEARSAL_SPLIT (on/carry/off,
    1/0, true/false); default off."""
    v = os.environ.get("ROPLAY_REHEARSAL_SPLIT", "") if value is None else value
    v = str(v).strip().lower() if not isinstance(v, bool) else ("on" if v else "off")
    if v == "carry":
        return FREE_STAGES + CARRY_STAGES
    return FREE_STAGES if v in ("on", "1", "true", "yes") else None


def split_on() -> bool:
    return split_mode() is not None


@dataclass
class FreeLeg:
    """One free-space leg: its stage, start / end time, the twin's state at its start, what the hand
    carried (item, arm) and the commanded samples (t, {joint: rad}, activity)."""
    stage: str
    t0: float
    qpos0: np.ndarray
    held: Optional[Tuple[str, str]]
    phase: Dict
    samples: List[Sample] = field(default_factory=list)
    t1: float = 0.0
    source: str = "skills"
    check: Dict = field(default_factory=dict)
    alt: Optional[Dict] = None  # a planner's leg the gate refused (fallback: the skills' own was used)

    def q_start(self) -> Dict[str, float]:
        return dict(self.samples[0][1]) if self.samples else {}

    def q_end(self) -> Dict[str, float]:
        return dict(self.samples[-1][1]) if self.samples else {}

    def to_dict(self, with_samples: bool = False) -> Dict:
        out = {"stage": self.stage, "t0": round(self.t0, 3), "t1": round(self.t1, 3), "samples": len(self.samples),
               "held": list(self.held) if self.held else None, "source": self.source,
               "ok": self.check.get("ok"), "violations": self.check.get("violations", [])}
        if self.alt is not None:
            out["planner_refused"] = self.alt
        if with_samples:
            out["q"] = [[round(t, 4), {k: round(float(v), 6) for k, v in q.items()}, st] for t, q, st in self.samples]
        return out


class SplitRun:
    """Hook a SimRobot's stepping (robot.step_mode) for one rehearsal. gate: the rehearsal's ClearanceGate
    (attached: it watches the contact windows); skills: the SimSkills (activity, held)."""

    def __init__(self, robot, skills, gate, planner: Optional[Callable[[FreeLeg], Optional[Sequence[Sample]]]] = None,
                 free: Sequence[str] = FREE_STAGES):
        self.r, self.sk, self.gate = robot, skills, gate
        self.tg = TrajectoryGate(gate=gate)
        self.planner = planner
        self.free = tuple(free)
        self.legs: List[FreeLeg] = []
        self.leg: Optional[FreeLeg] = None
        self._any = False
        self._attach: Optional[_Attach] = None
        m = robot.m
        P = robot.profile
        self._joints = list(P.joints)
        self._jadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self._joints], int)
        robot_b = np.array([m.body(b).name.startswith(("arm_", "gripper_", "body_", "head_")) for b in range(m.nbody)])
        self._robot_dofs = np.array([k for k in range(m.nv) if robot_b[m.dof_bodyid[k]]], int)
        # the open hand's fingers: each gripper's driver joint at its command, its linked joints by the
        # linkage's equalities (TrajectoryGate._links: the verifier sets them the same way)
        self._drivers = {P.end_effectors[sp.end_effector].joint: robot._act[P.end_effectors[sp.end_effector].joint]
                         for sp in P.arms.values()}
        self._links = self.tg._links()
        self.cost = {"kin_steps": 0, "phys_steps": 0}
        # a planner with `fallback` True: its leg goes on trial through the gate, the skills' own leg stands
        # in when the gate refuses it; with `bind`, it is handed this run (the twin, the gate, the item)
        self.fallback = bool(getattr(planner, "fallback", False))
        if hasattr(planner, "bind"):
            planner.bind(self)

    def attach(self) -> "SplitRun":
        self.r.step_mode = self
        return self

    def detach(self) -> None:
        """End the open leg (verified like the others) and give the twin back to physics."""
        try:
            if self.leg is not None:
                self._end_leg()
        finally:
            if getattr(self.r, "step_mode", None) is self:
                self.r.step_mode = None
            if hasattr(self.planner, "unbind"):  # (a planner that hooked into the skills: out again)
                self.planner.unbind(self)

    # --- SimRobot._step's hook ---------------------------------------------------------------------------
    def take(self, n: int) -> bool:
        """True: these n steps were done here (a free-space leg); False: step physics as usual."""
        name = self._stage()
        free = self._is_free(name)
        if self.leg is not None and (not free or name != self.leg.stage):
            self._end_leg()
        if not free:
            self.cost["phys_steps"] += n
            return False
        if self.leg is None:
            self._begin_leg(name)
        self._kin(n)
        return True

    def _stage(self) -> str:
        st = getattr(self.sk, "activity", "") or ""
        if st:
            self._any = True
            parts = st.split(":")
            return ":".join(parts[:2]) if len(parts) >= 3 else st
        return "home" if self._any else "start"

    def _is_free(self, name: str) -> bool:
        if name not in self.free:
            return False
        held = getattr(self.sk, "held", None)
        if name.endswith(":carry"):
            return held is not None  # (carry with nothing in the hand: not a case the skills make)
        if name == "home" and (held is not None or getattr(self.sk, "_lift_pending", None) is not None):
            return False  # between the pick and the drop: the hand is on the item
        return held is None

    # --- the legs -----------------------------------------------------------------------------------------
    def _begin_leg(self, name: str) -> None:
        r = self.r
        h = getattr(self.sk, "held", None)
        held = (h.item, h.arm) if h is not None else None
        g = self.gate
        self.leg = FreeLeg(name, r.now(), r.d.qpos.copy(), held, {"grasp_seen": g.grasp_seen, "released": g.released})
        self._attach = _Attach(r.m, r.d, *held) if held is not None else None
        self._sample()

    def _sample(self) -> None:
        r = self.r
        q = {n: float(r._target[n]) for n in self._joints}
        if self._attach is None:  # the open hand's fingers as commanded (closed on a held item: as they are)
            q.update({j: float(r.d.ctrl[a]) for j, a in self._drivers.items()})
        self.leg.samples.append((r.now(), q, self.sk.activity or ""))

    def _kin(self, n: int) -> None:
        r = self.r
        m, d = r.m, r.d
        d.qpos[self._jadr] = [r._target[j] for j in self._joints]
        if self._attach is None:  # the open hand: fingers where they're told to be
            for j, act in self._drivers.items():
                q = float(d.ctrl[act])
                d.qpos[self.tg._qadr(j)] = q
                for a1, r1, c0, c1, ref in self._links.get(j, ()):
                    d.qpos[a1] = r1 + c0 + c1 * (q - ref)
        d.qvel[self._robot_dofs] = 0.0
        if self._attach is not None:
            mujoco.mj_kinematics(m, d)
            self._attach.place(d)
        d.time += n * m.opt.timestep
        mujoco.mj_forward(m, d)
        self.cost["kin_steps"] += n
        self._sample()
        if r.viewer is not None:
            r.viewer.sync()

    def _end_leg(self) -> None:
        leg, self.leg = self.leg, None
        self._attach = None
        r = self.r
        leg.t1 = r.now()
        r.d.qvel[self._robot_dofs] = 0.0  # (the held item, if any, sits in the hand as carried, at rest)
        checked = False
        if self.planner is not None:
            alt = self.planner(leg)
            if alt:
                alt = list(alt)
                if not (_same(alt[0][1], leg.q_start()) and _same(alt[-1][1], leg.q_end())):
                    leg.source = "skills (planner's leg didn't start / end where the skills' did)"
                elif self.fallback:
                    # the planner's leg on trial: kept if the gate passes it, else it never happened (the gate's
                    # books put back) and the skills' own leg is checked as without a planner
                    import time

                    t0 = time.perf_counter()
                    snap = self.tg.snapshot()
                    chk = self.tg.check_leg(leg.qpos0, alt, held=leg.held, phase=leg.phase)
                    if chk["ok"]:
                        leg.samples, leg.source, leg.check, checked = alt, "planner", chk, True
                    else:
                        self.tg.restore(snap)
                        leg.alt = {"samples": len(alt), "violations": chk["violations"][:3]}
                        leg.source = "skills (the planner's leg failed the gate)"
                    self.cost["trial_check_s"] = self.cost.get("trial_check_s", 0.0) + time.perf_counter() - t0
                else:
                    leg.samples, leg.source = alt, "planner"
        if not checked:
            leg.check = self.tg.check_leg(leg.qpos0, leg.samples, held=leg.held, phase=leg.phase)
        judged = getattr(self.planner, "judged", None)
        if judged is not None:  # (the planner's own books: which leg it got, and the gate's word on it)
            judged(leg)
        self.legs.append(leg)
        if self.gate.stop_early and self.gate.violations and not self.gate.stopped:
            from roplay.robot.interface import Interrupted

            self.gate.stopped = True
            raise Interrupted(f"rehearsal gate: {self.gate.why()}", r.now())

    def report(self) -> Dict:
        return {"on": True, "legs": [x.to_dict() for x in self.legs], **self.cost,
                "samples_checked": self.tg.n_samples}


def _same(a: Dict[str, float], b: Dict[str, float]) -> bool:
    return all(abs(float(a.get(k, v)) - v) <= END_TOL for k, v in b.items())


__all__: List[str] = ["CARRY_STAGES", "FREE_STAGES", "FreeLeg", "SplitRun", "split_mode", "split_on"]
