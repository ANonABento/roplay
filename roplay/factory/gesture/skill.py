"""A gesture as a registry skill: a checked tape of joint targets, fitted to the space it is run in, then played.

The code-skill form of the skill manifest (`kind: scripted`, `run(ctx) -> Receipt`), as the planner route's skill
(roplay.factory.planner.skill), and it plays through the same tape player (roplay.factory.planner.tape.play) to
the registry's GuardedRobot: every tick is checked there before it is sent. One run:

1. Read the scene the caller believes in (`ctx.scene`, manifest `needs.scene`) and the robot's joints now, and
   build a private twin of both. Nothing has moved.
2. Lead-in: if the gesture's joints are not at its neutral pose, a move there under the profile's caps
   (roplay.motion.timing.time_path, the link-point limit included): all its joints together in a straight joint
   line when that is clear in the twin, else one group of joints after the other (each arm, the torso, the head),
   in the first order that is clear. With no clear way there it does not start, and says so.
3. Fit: walk the twin kinematically along the lead-in and the whole tape with the rehearsal gate's own measure
   (roplay.factory.gesture.retarget.clearance_walk, at the planners' gaps, a little over the gate's). If the full
   gesture would touch or come too close to anything, the tape is made smaller about the neutral pose (every
   joint's excursion times one share: same shape, same rhythm, slower and smaller) and walked again: the largest
   share that is clear, found by halving down to SCALE_STEP. Under `min_scale` it does not run: "failed", stage
   "fit", nothing moved, with what was in the way. The receipt's data says the share used (`scale`).
4. Play the lead-in and the fitted tape; it ends on the neutral pose.

The tape commands only the joints of the body parts the gesture uses (`params.parts`: of torso, head, l_arm,
r_arm), so what it leaves alone is free for something else (speech, a look) once a caller layers them.

Like the planner skill it refuses a real robot (`ctx.real`) until its manifest says `real_ok`: playing a tape
open-loop is verified in the twin only.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from roplay.factory.gesture.timing import Tape, decode, encode, scaled, servo_samples
from roplay.factory.planner.skill import PROFILE
from roplay.factory.planner.tape import END_SERVO, SERVO, TapeEvent, play
from roplay.skills.manifest import SkillContext, SkillManifest, parse_manifest
from roplay.storage.schemas import Receipt

ENTRY = "roplay.factory.gesture.skill:GestureSkill"
GUARDS = ("twin_rehearsal", "speed_cap", "joint_limits")  # configs/library/actions/_guards.yaml, mode rehearse
FIT_STAGE = "fit"  # the receipt stage of a run that ended before anything moved
TOOL = "gesture"  # the tape events' tool name ("gesture:play:")
# The smallest share of itself a gesture is still made at. Stated, not fitted: under a third of its size a wave
# is a twitch of the hand and reads as nothing; the skill then says what is in the way instead
MIN_SCALE = 1.0 / 3.0
SCALE_STEP = 0.05  # the share is found to this (halving between a share that is clear and one that is not)
MAX_LEAD_WAYS = 25  # lead-in orders tried at most (all together + the orders of four groups)
START_TOL_RAD = 0.01  # a joint this close to the tape's start needs no lead-in (roplay.runtime.g2.pick_place.START_TOL)
TIMEOUT_FACTOR, TIMEOUT_LEAD_S = 1.25, 30.0  # commands.timeout_s: the tape's length x this + a lead-in's allowance
MAX_TIMEOUT_S = 600.0  # the manifest's own limit (roplay.skills.manifest.Commands.timeout_s)


class GestureParams(BaseModel):
    """The manifest's `params` for a gesture skill (strict)."""
    model_config = ConfigDict(extra="forbid")

    gesture: str
    parts: List[str]  # the body parts it moves: of torso, head, l_arm, r_arm
    joints: List[str]  # the tape's columns
    tape_hz: float = Field(gt=0)
    knots: Dict[str, Any]  # roplay.factory.gesture.timing.encode: the tape's knots, first and last the neutral pose
    neutral: Dict[str, float]  # the pose it starts from and returns to (its joints)
    duration_s: float = Field(gt=0)  # on the robot's clock, at full size
    time_scale: float = Field(ge=1)  # how many times slower than the source the whole gesture is played
    binding: str  # the cap that set the time scale
    source_s: float = Field(gt=0)  # its length on the source's clock
    min_scale: float = Field(default=MIN_SCALE, gt=0, le=1)
    source: str = ""  # where the motion came from, and its licence
    licence: str = ""
    lost: Dict[str, Any] = Field(default_factory=dict)  # what the robot does not reproduce (reported, not hidden)
    measures: Dict[str, Any] = Field(default_factory=dict)  # the plan's fidelity / jerk (the gate's are in twin_eval)


def tape_events(names: Sequence[str], Q: np.ndarray, dt: float, step: str, t0: float = 0.0) -> List[TapeEvent]:
    """Servo targets (one per tick) as tape events of the tool's `step`, the first at t0."""
    names, stage = tuple(names), f"{TOOL}:{step}:"
    return [TapeEvent(round(t0 + k * dt, 6), SERVO, stage, names, tuple(float(x) for x in q)) for k, q in enumerate(Q)]


def _twin(scene, joints: Dict[str, float]):
    """A private twin of the scene the caller believes in (a TabletopMeas of a look, or a Scene) at `joints`."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    sc = to_scene(scene) if hasattr(scene, "table") else scene
    return SimRobot(scene=sc, start_joints=dict(joints), sensor_noise=False)


class GestureSkill:
    """The registry entry (module doc). One instance per manifest; it holds no state between runs."""

    def __init__(self, manifest: SkillManifest):
        self.params = p = GestureParams.model_validate(manifest.params)
        self.names = list(p.joints)
        self.knots = decode(p.knots)
        if self.knots.shape[1] != len(self.names):
            raise ValueError(f"{manifest.name}: the tape has {self.knots.shape[1]} columns for {len(self.names)} joints")

    # --- the pieces ---------------------------------------------------------------------------------------------
    def _groups(self, profile) -> List[List[int]]:
        """The tape's columns by the group of joints they belong to (each arm, each of the profile's groups)."""
        owner = {j: f"arm:{a}" for a, spec in profile.arms.items() for j in spec.joints}
        owner.update({j: g for g, js in profile.groups.items() for j in js})
        out: Dict[str, List[int]] = {}
        for k, j in enumerate(self.names):
            out.setdefault(owner.get(j, j), []).append(k)
        return list(out.values())

    def lead_in(self, twin, cur: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """(servo targets from the commanded joints `cur` to the tape's start, rest to rest under the profile's caps
        and clear in `twin`; what was tried). (0, J) rows when the joints are already there; None when no way
        tried is clear (module doc)."""
        from itertools import permutations

        from roplay.factory.gesture.retarget import clearance_walk
        from roplay.motion import timing as mt
        from roplay.motion.ik import COLLISION_GAP, SELF_GAP

        start = self.knots[0]
        if float(np.abs(cur - start).max()) <= START_TOL_RAD:
            return np.zeros((0, len(self.names))), {"way": "none needed"}
        groups = [g for g in self._groups(twin.profile) if float(np.abs(cur[g] - start[g]).max()) > START_TOL_RAD]
        ways: List[Tuple[str, np.ndarray]] = [("together", np.vstack([cur, start]))]
        for order in permutations(range(len(groups))) if len(groups) > 1 else ():
            rows, q = [cur.copy()], cur.copy()
            for k in order:
                q = q.copy()
                q[groups[k]] = start[groups[k]]
                rows.append(q)
            ways.append(("one group after the other: " + ", ".join(self.names[groups[k][0]] for k in order), np.array(rows)))
        last = None
        for label, path in ways[:MAX_LEAD_WAYS]:
            rep = clearance_walk(twin, self.names, path, gap=COLLISION_GAP, self_gap=SELF_GAP)
            if rep["ok"]:
                Q = mt.time_path(path, mt.limits_for(twin), link=mt.link_for(twin, self.names))
                return Q, {"way": label}
            last = rep["violations"][0]
        return None, {"way": None, "tried": min(len(ways), MAX_LEAD_WAYS),
                      "pair": last["pair"], "dist_mm": round(last["dist_m"] * 1e3, 1), "need_mm": round(last["need_m"] * 1e3, 1)}

    def fit(self, twin, lead: np.ndarray, cur: np.ndarray) -> Tuple[Optional[float], Dict[str, Any]]:
        """(the largest share of the gesture that is clear in `twin`, or None; what was found)."""
        from roplay.factory.gesture.retarget import clearance_walk
        from roplay.motion.ik import COLLISION_GAP, SELF_GAP

        tried: List[Dict[str, Any]] = []

        def clear(share: float) -> bool:
            rows = np.vstack([cur[None], lead, scaled(self.knots, share)])
            rep = clearance_walk(twin, self.names, rows, gap=COLLISION_GAP, self_gap=SELF_GAP)
            v = rep["violations"][0] if rep["violations"] else None
            tried.append({"scale": round(share, 3), "ok": rep["ok"],
                          **({"pair": v["pair"], "dist_mm": round(v["dist_m"] * 1e3, 1), "need_mm": round(v["need_m"] * 1e3, 1)}
                             if v else {})})
            return bool(rep["ok"])

        lo = float(self.params.min_scale)
        if clear(1.0):
            return 1.0, {"tried": tried}
        if not clear(lo):
            return None, {"tried": tried}
        hi = 1.0
        while hi - lo > SCALE_STEP:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if clear(mid) else (lo, mid)
        return lo, {"tried": tried}

    # --- the run ------------------------------------------------------------------------------------------------
    def run(self, ctx: SkillContext) -> Receipt:
        name, p, r = ctx.manifest.name, self.params, ctx.robot

        def not_started(why: str, **data: Any) -> Receipt:
            return ctx.receipt("failed", f"Not started: {why}. Nothing moved.", FIT_STAGE, moved=False, **data)

        ver = ctx.manifest.verified_on(r.profile.embodiment_id)
        if ctx.real and not (ver is not None and ver.real_ok):
            return not_started(f"{name} plays a tape open-loop, which is verified in the twin only; it is not "
                               f"cleared for the real robot (real_ok)")
        ctx.doing("fit")
        every = list(r.profile.joints)
        try:
            twin = _twin(ctx.scene, dict(zip(every, r.joint_positions(every), strict=True)))
        except Exception as e:  # noqa: BLE001 -- no twin of where the robot stands: nothing is checked, nothing moves
            return not_started(f"no twin of the scene at the robot's joints ({type(e).__name__}: {e})"[:300])
        cur = np.array(r.commanded_positions(self.names), float)
        lead, how = self.lead_in(twin, cur)
        if lead is None:
            return not_started(
                f"no clear way from this pose to {name}'s neutral pose ({how['tried']} tried): {how['pair']} would be "
                f"{how['dist_mm']} mm apart ({how['need_mm']} needed). Bring the robot home first", lead_in=how, scale=None)
        share, found = self.fit(twin, lead, cur)
        found["lead_in"] = how
        if share is None:
            last = found["tried"][-1]
            return not_started(
                f"no room for {name} here even at {p.min_scale:.0%} of its size: {last.get('pair', 'something')} "
                f"would be {last.get('dist_mm')} mm apart ({last.get('need_mm')} needed)", fit=found, scale=None)
        dt = 1.0 / r.profile.control.joint_servo_rate_hz
        Q = servo_samples(scaled(self.knots, share), p.tape_hz, dt)
        events = tape_events(self.names, lead, dt, "lead_in")
        t0 = len(lead) * dt
        events += tape_events(self.names, Q, dt, "play", t0)
        events.append(TapeEvent(round(t0 + len(Q) * dt, 6), END_SERVO, f"{TOOL}:play:"))
        ticks = play(events, r, ctx.doing)
        smaller = "" if share >= 1.0 else f" at {share:.0%} of its size (the space is tight)"
        return ctx.receipt("done", f"Did {p.gesture}{smaller}.", None, moved=True, scale=round(share, 3),
                           ticks=ticks, played_s=round(ticks * dt, 2), lead_in_s=round(len(lead) * dt, 2),
                           time_scale=round(p.time_scale, 2), parts=list(p.parts), fit=found)


def gesture_manifest(name: str, tape: Tape, *, summary: str, parts: Sequence[str], neutral: Dict[str, float],
                     job: str = "handwritten", source: str = "", licence: str = "", lost: Optional[Dict[str, Any]] = None,
                     measures: Optional[Dict[str, Any]] = None, min_scale: float = MIN_SCALE, profile: str = PROFILE,
                     version: str = "0", commit: Optional[str] = None) -> SkillManifest:
    """The manifest of a gesture tape: a scripted skill, rehearse mode, on the twin's profile, with nothing
    measured yet (the register stage adds the gate's rates). It may command the tape's joints and nothing else."""
    from roplay.embodiment.profile import load_profile

    P = load_profile(profile)
    timeout = tape.duration_s * TIMEOUT_FACTOR + TIMEOUT_LEAD_S
    if timeout > MAX_TIMEOUT_S:
        raise ValueError(f"the gesture takes {tape.duration_s:.0f} s on the robot ({tape.time_scale:.1f}x slower than "
                         f"its {tape.source_s:.1f} s source): over what a skill may run ({MAX_TIMEOUT_S:g} s). Cut the "
                         f"clip shorter")
    params = GestureParams(
        gesture=name, parts=list(parts), joints=list(tape.names), tape_hz=tape.tape_hz, knots=encode(tape.knots),
        neutral={j: round(float(neutral[j]), 5) for j in tape.names}, duration_s=round(tape.duration_s, 2),
        time_scale=round(tape.time_scale, 3), binding=tape.binding, source_s=round(tape.source_s, 2),
        min_scale=min_scale, source=source, licence=licence, lost=dict(lost or {}), measures=dict(measures or {}))
    return parse_manifest({
        "name": name, "version": version, "summary": summary, "kind": "scripted", "entry": ENTRY, "args": [],
        "needs": {"hand": "empty", "scene": True},
        "safety": {"mode": "rehearse", "guards": list(GUARDS)},
        "commands": {"joints": list(tape.names), "end_effectors": [], "timeout_s": round(timeout, 1)},
        "params": params.model_dump(),
        "verified_embodiments": {P.embodiment_id: {"note": "twin only; not gated yet"}},
        "provenance": {"job": job, "made": _dt.date.today().isoformat(), "teacher": source or None, "commit": commit,
                       "dataset": licence or None,
                       "note": "gesture skill: nothing was trained; a person's motion retargeted to the robot's joints "
                               "(roplay.factory.gesture) and played as a tape"}},
        f"gesture_manifest({name})")
