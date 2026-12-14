"""A gesture as a registry skill: a checked clip of joint motion, started from wherever the robot is, fitted to the
space it is run in, then played.

The code-skill form of the skill manifest (`kind: scripted`, `run(ctx) -> Receipt`), as the planner route's skill
(roplay.factory.planner.skill), and it plays through the same tape player (roplay.factory.planner.tape.play) to
the registry's GuardedRobot: every tick is checked there before it is sent.

There is no home pose the robot must be in. The tape was made from a reference pose (the retarget's), but what
is played is the gesture itself, the part of the tape its manifest's `span` names:

- `main` (what the factory writes): the gesture's main phase only (roplay.factory.gesture.modular.main_times): a
  repeated gesture's cycles, from the first turning point to the last one played; one stroke between its two holds.
  The person's own lead-in and lead-out around the cycles (raising the arm before a wave, holding it up and
  lowering it after) are not played: the skill's own way in and way out (below) take the robot to the cycles'
  first pose and back to where it started;
- `clip` (a manifest without `span`, made before spans; or a job that declares it, for a gesture whose lead-in and
  lead-out belong to it): everything between the two holds (`params.core`), the person's lead-in and lead-out too.

In either span:

- the torso's and the head's part is a change from where they are when the gesture starts (they are changes
  from rest by nature: a nod is a nod from any head pose);
- the arms' part is where the person's arms were (a hand by the head is by the head);
- the joints it does not use are not commanded: they keep doing what they were doing.

One run:
1. Build a private twin of the scene the caller believes in (`ctx.scene`, manifest `needs.scene`) at the robot's
   joints. Nothing has moved.
2. A way in: from the commanded joints to the clip's first pose, rest to rest under the caps of the speed class the
   clip is timed under (`class_caps`; timing.way_samples: bell-shaped, the link-point limit the robot enforces
   included; before 12-12 the planners' `approach` class whatever the clip's): all its joints in a straight joint line when
   that is clear in the twin, else one group of joints after the other (each arm, the torso, the head) in the
   first order that is clear.
3. The clip, and a way out made the same way: back to the pose the joints came from (default), to the pose given
   in the `return_to` argument (a JSON object {joint: value, or null for "stay where the clip ends"}), or none
   with `end: stay`. `sequence` uses this to run gestures one after the other with no rest pose between them.
4. Fit: the twin is walked kinematically along all three with the rehearsal gate's own measure
   (roplay.factory.gesture.retarget.clearance_walk, at the planners' gaps, a little over the gate's). If that
   would touch or come too close to anything, the clip is made smaller (every joint's excursion times one share,
   about its first pose; the form "from its reference pose" about that pose: same shape, same rhythm, smaller and
   slower) and walked again: the largest share
   that is clear, by halving to SCALE_STEP. If the gesture cannot be played "from here" (a torso / neck joint
   would leave its range, a way is blocked), the span as it was made (from its reference pose: the torso's and
   the head's part not shifted; span clip: the whole tape, holds included) is tried the same way. Under
   `min_scale` it does not run: "failed", stage "fit", nothing moved, with what was in the way. The receipt says
   the share (`scale`), the form played, and what the ways in and out cost (`lead_in_s`, `lead_out_s`).

A tape is timed under a speed class (roplay.factory.gesture.speeds; `params.speed` says which and what the tape
reaches). On a robot that enforces less it is refused whole, before anything moves (the registry on the joint cap,
the skill on the link-point speed); it is not re-timed at run time, because the tape is what the gate checked.

Like the planner skill it refuses a real robot (`ctx.real`) until its manifest says `real_ok`: playing a tape
open-loop is verified in the twin only.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from roplay.factory.gesture.timing import Tape, decode, ease_part, encode, scaled, servo_samples, way_samples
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
MAX_WAYS = 26  # ways tried at most for a way in / out (all together, through the reference pose, the orders of four groups)
END_ARG, END_RETURN, END_STAY = "end", "return", "stay"  # the optional `end` argument
RETURN_ARG = "return_to"  # the optional argument: a JSON object {joint: value or null}
SAFE_EDGE_RAD = 0.0005  # rad a servo target keeps inside a safe range's edge
START_TOL_RAD = 0.01  # a joint this close to the tape's start needs no step of its own (roplay.runtime.g2.pick_place.START_TOL)
SAME_POSE_RAD = 1e-6  # rad: two poses this close are the same (no way between them); any more is moved under the caps
TIMEOUT_FACTOR, TIMEOUT_LEAD_S = 1.25, 30.0  # commands.timeout_s: the tape's length x this + a lead-in's allowance
MAX_TIMEOUT_S = 600.0  # the manifest's own limit (roplay.skills.manifest.Commands.timeout_s)
TIMEOUT_DECIMALS = 10  # commands.timeout_s to 0.1 s, rounded up
PARAMS_ARG = "params"  # the optional argument: a JSON object {name: value} of the gesture's declared parameters
CLOCK_UNIT_S = 1e-3  # the tape's clock (the person's time per knot), to a millisecond: a step between two knots may jump
# over the cycles left out (seconds of the person's clip), and an int16 of this unit holds up to 32 s
# the part of the tape that is played (`GestureParams.span`, module doc): the gesture's main phase only, or all of
# the person's clip between the two holds
SPAN_MAIN, SPAN_CLIP = "main", "clip"
SPANS = (SPAN_MAIN, SPAN_CLIP)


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
    # the speed class the tape was timed under (roplay.factory.gesture.speeds) and what it reaches: class,
    # joint_speed_rad_s, joint_acc_rad_s2, link_speed_m_s. Empty: the NEAR caps (tapes made before classes)
    speed: Dict[str, Any] = Field(default_factory=dict)
    # [first, last] knot of the gesture itself on the tape (between the two holds that tie it to the reference
    # pose). Empty: the whole tape
    core: List[int] = Field(default_factory=list)
    # which part of the tape is played (module doc): SPAN_MAIN the main phase only (its knots found from `clock` and
    # the motion record's phases), SPAN_CLIP all of `core`. Absent: SPAN_CLIP, what a manifest made before spans
    # played and its gate checked
    span: Literal["main", "clip"] = SPAN_CLIP
    # THE CONSOLE'S CONTRACT (round 3): the parameters this gesture takes, as data, {name: {min, max, default, step,
    # unit, doc}} (roplay.factory.gesture.modular: cycles, amplitude, tempo; only those that mean something for it).
    # A caller gives values as the `params` argument (a JSON object); they are checked against this. Empty: none
    params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    values: Dict[str, float] = Field(default_factory=dict)  # the values the stored tape (`knots`) was made with
    # what the skill re-times the gesture from for other values: the retargeted joint track on the person's clock and
    # where it repeats (`motion_record`). Empty: the tape only (no parameters)
    motion: Dict[str, Any] = Field(default_factory=dict)
    # the moment of the person's clip each knot shows (timing.encode of seconds, CLOCK_UNIT_S). Empty: knot k shows
    # k / tape_hz / time_scale
    clock: Dict[str, Any] = Field(default_factory=dict)
    # where a tape that is not a person's motion came from (a joint trajectory's file, robot type, dt, sha256,
    # licence: roplay.factory.gesture.vendor.VendorTrajectory.provenance). Empty: a person's (`source`)
    origin: Dict[str, Any] = Field(default_factory=dict)
    # the clip's phases (character controller M1, roplay.factory.gesture.clip_phases): {"ready", "stroke_peak",
    # "relax"} as knots of `knots` (in = [0, ready], stroke = [ready, relax], hold = the pose at relax, out = [relax,
    # last]). Empty: none written (the config's hand-picked cut, the motion's own, or one stroke: clip_phases.phases_of)
    phases: Dict[str, int] = Field(default_factory=dict)


def motion_record(Q: np.ndarray, fps: float, phases, holds: Sequence[int],
                  mirror: Optional[Dict[str, Tuple[str, float]]] = None) -> Dict[str, Any]:
    """What a manifest keeps to re-time its gesture for other parameter values (GestureParams.motion): the
    retargeted joint track on the person's clock (timing.encode), its phases, the frames of its two holds, and
    where the gesture can be mirrored (the `side` parameter) each column's mirror joint and sign
    (roplay.factory.gesture.retarget.mirror_map)."""
    out = {"fps": float(fps), "track": encode(Q), "phases": phases.to_json(), "holds": [int(holds[0]), int(holds[1])]}
    if mirror:
        out["mirror"] = {j: [m, float(s)] for j, (m, s) in mirror.items()}
    return out


SIDE_PARAM = "side"  # 0: the arm the person used; 1: the other one (the whole gesture mirrored)
MIRROR_PART = {"l_arm": "r_arm", "r_arm": "l_arm"}


def clock_of(p: "GestureParams") -> Optional[np.ndarray]:
    """The person's clip time per knot of the stored tape (None: none kept)."""
    return decode(p.clock)[:, 0] if p.clock else None


def span_times(p: "GestureParams", values: Optional[Dict[str, float]] = None) -> Optional[Tuple[float, float]]:
    """(first, last) moment of the person's clip, s, the played span shows at these parameter values (default: the
    stored tape's): the main phase (modular.main_times) for SPAN_MAIN, between the two holds for SPAN_CLIP. None
    when the manifest keeps no motion record to find it in (then `core` is played as stored)."""
    from roplay.factory.gesture.modular import main_times
    from roplay.factory.gesture.phases import Phases

    mo = p.motion
    if not mo or "holds" not in mo:
        return None
    fps, holds = float(mo["fps"]), (int(mo["holds"][0]), int(mo["holds"][1]))
    if p.span == SPAN_CLIP:
        return holds[0] / fps, holds[1] / fps
    return main_times(Phases.from_json(mo["phases"]), holds, {**p.values, **(values or {})}, fps)


def cuts_clip(p: "GestureParams") -> bool:
    """Does the span played leave out part of the person's clip (span main of a repeated gesture: the person's own
    lead-in and lead-out)? One stroke's main phase is its whole clip: only the robot's two holds lie outside it,
    and the form from its reference pose plays them as the tape was made."""
    from roplay.factory.gesture.phases import Phases

    mo = p.motion
    return p.span == SPAN_MAIN and bool(mo) and "phases" in mo and Phases.from_json(mo["phases"]).periodic


def played_span(p: "GestureParams", n_knots: int) -> Tuple[int, int]:
    """[first, last] knot of the stored tape the skill plays (`span`, module doc): the main phase's knots (found on
    the tape's clock) for SPAN_MAIN, `core` for SPAN_CLIP; the whole tape when the manifest keeps neither."""
    from roplay.factory.gesture.modular import knots_between

    k = n_knots - 1
    whole = (int(np.clip(p.core[0], 0, k)), int(np.clip(p.core[1], 0, k))) if len(p.core) == 2 else (0, k)
    clock, at = clock_of(p), span_times(p) if p.span == SPAN_MAIN else None
    if clock is None or at is None or len(clock) != n_knots:
        return whole
    got = knots_between(clock, *at)
    return (got[0], got[1]) if got else whole


def tape_events(names: Sequence[str], Q: np.ndarray, dt: float, step: str, t0: float = 0.0) -> List[TapeEvent]:
    """Servo targets (one per tick) as tape events of the tool's `step`, the first at t0."""
    names, stage = tuple(names), f"{TOOL}:{step}:"
    return [TapeEvent(round(t0 + k * dt, 6), SERVO, stage, names, tuple(float(x) for x in q)) for k, q in enumerate(Q)]


def _twin(scene, joints: Dict[str, float], profile, vendor_caps: Optional[Dict[str, float]] = None):
    """A private twin of the scene the caller believes in (a TabletopMeas of a look, or a Scene) at `joints`,
    enforcing what the robot's own profile enforces, and the robot's per-joint vendor limits when it runs under them
    (`vendor_caps`: SimRobot.vendor_caps / RealG2.vendor_caps)."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    sc = to_scene(scene) if hasattr(scene, "table") else scene
    t = SimRobot(scene=sc, start_joints=dict(joints), sensor_noise=False, profile=profile)
    t.vendor_caps = dict(vendor_caps) if vendor_caps else None
    return t


class GestureSkill:
    """The registry entry (module doc). One instance per manifest; it holds no state between runs."""

    def __init__(self, manifest: SkillManifest):
        self.params = p = GestureParams.model_validate(manifest.params)
        self.names = list(p.joints)
        self.knots = decode(p.knots)
        if self.knots.shape[1] != len(self.names):
            raise ValueError(f"{manifest.name}: the tape has {self.knots.shape[1]} columns for {len(self.names)} joints")
        self.core = played_span(p, len(self.knots))  # the knots played (`span`)

    # --- parameters ---------------------------------------------------------------------------------------------
    def values_from(self, ctx: SkillContext) -> Dict[str, float]:
        """The parameter values asked for (the `params` argument, a JSON object), with the declaration's defaults for
        the rest, checked against the declaration (modular.ParamError, a ValueError, when they do not fit it)."""
        from roplay.factory.gesture.modular import ParamError, validate

        raw = ctx.args.get(PARAMS_ARG)
        given = {} if raw in (None, "") else (json.loads(raw) if isinstance(raw, str) else dict(raw))
        if not isinstance(given, dict):
            raise ParamError(f"{PARAMS_ARG} is a JSON object of parameter values, got {type(given).__name__}")
        if given and not self.params.params:
            raise ParamError(f"{self.params.gesture} takes no parameters (its manifest declares none)")
        return validate(self.params.params, given)

    def mirrored(self) -> "GestureSkill":
        """The same gesture seen in a mirror: every column on its mirror joint at its sign (the motion record's
        `mirror`), the arm's part on the other arm, the torso's and head's turns the other way. ParamError when the
        manifest keeps no mirror."""
        import copy

        from roplay.factory.gesture.modular import ParamError

        p = self.params
        mm = p.motion.get("mirror") if p.motion else None
        if not mm or any(j not in mm for j in self.names):
            raise ParamError(f"{p.gesture} cannot be mirrored (its manifest keeps no mirror of its joints)")
        signs = np.array([float(mm[j][1]) for j in self.names])
        out = copy.copy(self)
        out.names = [str(mm[j][0]) for j in self.names]
        out.knots = self.knots * signs
        motion = {**p.motion, "track": encode(decode(p.motion["track"]) * signs),
                  "mirror": {str(m): [j, s] for j, (m, s) in mm.items()}}
        out.params = p.model_copy(update={"joints": out.names, "parts": [MIRROR_PART.get(x, x) for x in p.parts],
                                          "values": {**p.values, SIDE_PARAM: 1.0}, "motion": motion})
        return out

    def retime(self, values: Dict[str, float], profile, twin) -> Tuple[np.ndarray, Tuple[int, int], Dict[str, Any]]:
        """(knots, core, what was reached) of the gesture at these parameter values: composed from the person's
        phases and timed under the caps of the speed class the stored tape was timed under (and the twin's ceilings
        it recorded), exactly as the factory timed the stored one. The stored values give the stored tape itself
        (what the gate checked)."""
        from roplay.factory.gesture import modular as M
        from roplay.factory.gesture.phases import Phases
        from roplay.factory.gesture.timing import check_caps
        from roplay.robot.speed_cap import LinkSpeed

        p = self.params
        if not p.motion or all(abs(float(values.get(k, 0.0)) - float(v)) < 1e-9 for k, v in p.values.items()):
            return self.knots, self.core, {"stored": True, **dict(p.speed)}
        mo = p.motion
        Q, fps = decode(mo["track"]), float(mo["fps"])
        caps, klass = self.class_caps(profile)
        ls, qpos = LinkSpeed.for_profile(twin.m, profile), np.array(twin.d.qpos)  # (the one measure: speed_cap.LinkSpeed)
        link = lambda rows: ls.path_steps(self.names, rows, qpos)  # noqa: E731
        holds = (int(mo["holds"][0]), int(mo["holds"][1]))
        tape, _ = M.tape_for(self.names, Q, fps, Phases.from_json(mo["phases"]), holds, values, caps, link)
        core = M.core_knots(tape, *span_times(p, values))
        k = len(tape.knots) - 1
        chk = check_caps(servo_samples(tape.knots, tape.tape_hz, caps.dt), tape.knots[0], caps, link)
        reached = {"stored": False, "class": klass, "joint_speed_rad_s": round(chk["top_speed_rad_s"], 4),
                   "link_speed_m_s": round(chk.get("top_link_m_s", 0.0), 4), "tempo_reached": M.reached_tempo(tape),
                   "phase_s": M.phase_times(tape), "duration_s": round(tape.duration_s, 2)}
        return tape.knots, ((core[0], core[1]) if core else (0, k)), reached

    def class_caps(self, profile):
        """(the caps of the speed class the tape was timed under, the class's name): `params.speed` -- a class
        (roplay.factory.gesture.speeds.caps; none recorded: NEAR) or one joint speed (`speeds.caps_at`, the console's
        bench) -- with the twin's own per-joint ceilings it recorded (`track_limit_rad_s`). The clip and its ways in
        and out are timed under these (`retime`, `way`)."""
        from roplay.factory.gesture import speeds

        p = getattr(self, "params", None)
        sp = dict(p.speed) if p is not None else {}  # (a skill made without a manifest: no class recorded)
        klass = str(sp.get("class", speeds.NEAR))
        at = sp.get(speeds.SPEED_KEY)  # a tape re-timed at one joint speed (the console's bench)
        caps, _ = speeds.caps_at(profile, float(at), self.names) if at else speeds.caps(profile, klass, self.names)
        return speeds.with_track_limits(caps, self.names, dict(sp.get("track_limit_rad_s") or {})), klass

    # --- the pieces ---------------------------------------------------------------------------------------------
    def _groups(self, profile) -> Dict[str, List[int]]:
        """The tape's columns by the group of joints they belong to ("arm:<name>", the profile's groups)."""
        owner = {j: f"arm:{a}" for a, spec in profile.arms.items() for j in spec.joints}
        owner.update({j: g for g, js in profile.groups.items() for j in js})
        out: Dict[str, List[int]] = {}
        for k, j in enumerate(self.names):
            out.setdefault(owner.get(j, j), []).append(k)
        return out

    def way(self, twin, a: np.ndarray, b: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """(servo targets from pose `a` to pose `b` of the tape's joints, rest to rest under the caps the robot
        enforces and clear in `twin`; how). All joints together in a straight joint line when that is clear, else
        through the arms' reference pose (where the tape's own holds take them: the pose the gesture was made from,
        clear of the body; the torso and head on their straight line), else one group of joints after the other in
        the first order that is clear. (0, J) rows when a is b; None when no way tried is clear."""
        from itertools import permutations

        from roplay.factory.gesture.retarget import clearance_walk
        from roplay.motion import timing as mt
        from roplay.motion.ik import COLLISION_GAP, SELF_GAP

        if float(np.abs(a - b).max()) <= SAME_POSE_RAD:
            return np.zeros((0, len(self.names))), {"way": "none needed", "s": 0.0}
        # (a group nearer than START_TOL_RAD gets no step of its own, but every way ends exactly at b: the clip's
        # first servo target follows the way's last, and even a few mrad in one tick is over the cap)
        groups = [g for g in self._groups(twin.profile).values() if float(np.abs(a[g] - b[g]).max()) > START_TOL_RAD]
        ways: List[Tuple[str, np.ndarray]] = [("together", np.vstack([a, b]))]
        arms = [c for g, cs in self._groups(twin.profile).items() if g.startswith("arm:") for c in cs]
        via = 0.5 * (a + b)
        via[arms] = self.knots[0, arms]
        if arms and float(np.abs(via - a).max()) > SAME_POSE_RAD and float(np.abs(via - b).max()) > SAME_POSE_RAD:
            ways.append(("through the arms' reference pose", np.vstack([a, via, b])))
        for order in permutations(range(len(groups))) if len(groups) > 1 else ():
            rows, q = [a.copy()], a.copy()
            for k in order:
                q = q.copy()
                q[groups[k]] = b[groups[k]]
                rows.append(q)
            if float(np.abs(rows[-1] - b).max()) > SAME_POSE_RAD:
                rows.append(b.copy())
            ways.append(("one group after the other: " + ", ".join(self.names[groups[k][0]] for k in order), np.array(rows)))
        last = None
        caps, klass = self.class_caps(twin.profile)
        base = mt.limits_for(twin)  # (the planners' default class: only for a class that rates no acceleration)
        for label, path in ways[:MAX_WAYS]:
            rep = clearance_walk(twin, self.names, path, gap=COLLISION_GAP, self_gap=SELF_GAP)
            if rep["ok"]:
                # at the clip's own speed class (plan 12-12, decision 2), bell-shaped (way_samples)
                Q = way_samples(path, caps, base.jerk_time, link=mt.link_for(twin, self.names), fallback_acc=base.acc)
                return Q, {"way": label, "class": klass, "s": round(len(Q) / twin.profile.control.joint_servo_rate_hz, 2)}
            last = rep["violations"][0]
        return None, {"way": None, "tried": min(len(ways), MAX_WAYS), "pair": last["pair"],
                      "dist_mm": round(last["dist_m"] * 1e3, 1), "need_mm": round(last["need_m"] * 1e3, 1)}

    def clips(self, profile, cur: np.ndarray, knots: Optional[np.ndarray] = None,
              core: Optional[Tuple[int, int]] = None) -> List[Tuple[str, np.ndarray, float, np.ndarray]]:
        """The forms the gesture can be played in from the commanded joints `cur`, best first, as (label, knots,
        the clip's own time at its first knot, the pose a smaller one is made smaller about). Each plays the span
        (`core`: module doc) from rest to rest along the tape's own path (timing.ease_part):
        - "from here": the span with the torso's and the head's part as a change from where they are now (they are
          changes from rest by nature: the tape's change from its reference pose, added to where they are) and the
          arms' part where the person's arms were; smaller about its first
          pose. A torso / neck joint that would leave its safe range from here starts the least bit off where it
          is that keeps the whole clip in range (the way in takes it there); left out only when its range is too
          narrow for the clip at all;
        - "from its reference pose": the tape as it was made, nothing shifted: the whole tape, its two holds
          included, unless the span leaves part of the person's clip out (`cuts_clip`), then the span; smaller about
          the reference pose (the tape's first knot), toward which every excursion of the person's shrinks."""
        from roplay.factory.gesture.retarget import RANGE_EDGE

        knots = self.knots if knots is None else knots
        k_in, k_out = self.core if core is None else core
        hz = self.params.tape_hz
        out: List[Tuple[str, np.ndarray, float, np.ndarray]] = []
        if k_out > k_in:
            clip, t0 = ease_part(knots, hz, k_in, k_out)  # (from rest to rest along the tape's own path)
            groups = self._groups(profile)
            rel = [c for g in profile.groups for c in groups.get(g, [])]
            # (a change from rest: from the tape's reference pose, its first knot, where the person's motion is measured
            # from; not from the span's first pose, which for a main phase is already part-way into the gesture)
            clip[:, rel] += cur[rel] - knots[0, rel]
            for c in rel:
                a, b = profile.safe_range(self.names[c])
                a, b = a + RANGE_EDGE, b - RANGE_EDGE
                if clip[:, c].max() - clip[:, c].min() <= b - a:
                    clip[:, c] += min(0.0, b - clip[:, c].max()) + max(0.0, a - clip[:, c].min())
            if self._in_range(profile, clip):
                out.append(("from here", clip, t0, clip[0].copy()))
        a, b = (k_in, k_out) if self.cuts_clip() and k_out > k_in else (0, len(knots) - 1)
        whole, t0 = ease_part(knots, hz, a, b)
        if self._in_range(profile, whole):  # (a tape made for wider ranges than the robot's today is not offered)
            out.append(("from its reference pose", whole, t0, knots[0].copy()))
        return out

    def cuts_clip(self) -> bool:
        return cuts_clip(self.params)

    def _in_range(self, profile, clip: np.ndarray) -> bool:
        """Every joint of `clip` inside the profile's safe ranges and coupled limits (what the guard refuses), at
        its lowest and its highest."""
        from roplay.robot.safety import position_violations

        return not any(position_violations(profile, dict(zip(self.names, x))) for x in (clip.min(axis=0), clip.max(axis=0)))

    def plan(self, twin, cur: np.ndarray, back: Optional[np.ndarray], clip: np.ndarray, share: float,
             about: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """One candidate run: the way in, the clip at `share` of its size (about the pose `about`, default its first),
        the way out (to `back`; NaN entries stay where the clip ends; None: no way out), checked whole in `twin`.
        {"ok", "lead", "Q", "out", ...}."""
        from roplay.factory.gesture.retarget import clearance_walk
        from roplay.motion.ik import COLLISION_GAP, SELF_GAP
        from roplay.robot.safety import project_to_safe
        from roplay.robot.speed_cap import current_link_limit, link_speed_for

        dt = 1.0 / twin.profile.control.joint_servo_rate_hz
        rows = scaled(clip, share, about)
        why: Dict[str, Any] = {"scale": round(share, 3), "ok": False}
        lead, how_in = self.way(twin, cur, rows[0])
        if lead is None:
            return {**why, "at": "the way in", **how_in}
        end = rows[-1]
        out, how_out = (np.zeros((0, len(self.names))), {"way": "stays", "s": 0.0})
        if back is not None:
            target = np.where(np.isfinite(back), back, end)
            out, how_out = self.way(twin, end, target)
            if out is None:
                return {**why, "at": "the way out", **how_out}
        Q = servo_samples(rows, self.params.tape_hz, dt)
        # (a spline through knots that ride a joint's limit can step a hair past it between two of them: every
        # target goes back inside, by the same projection a recorded path is replayed with)
        Q = np.array([[q[j] for j in self.names] for q in
                      (project_to_safe(twin.profile, dict(zip(self.names, row)), margin=SAFE_EDGE_RAD) for row in Q)])
        # (a part of the tape starts and ends at rest here where the whole tape did not: its ticks must still be
        # under what the robot enforces, or this form is not played)
        per = np.abs(np.diff(np.vstack([rows[:1], Q]), axis=0)).max(axis=0) / dt
        step = float(per.max())
        ls, lim = link_speed_for(twin), current_link_limit(twin)
        link = float(np.max(ls.path_steps(self.names, np.vstack([rows[:1], Q]), np.array(twin.d.qpos)))) / dt if ls and lim else 0.0
        if self.over_joint_caps(twin, per) or (lim and link > lim + 1e-9):
            return {**why, "at": "the caps", "joint_speed_rad_s": round(float(step), 3), "link_speed_m_s": round(link, 3)}
        rep = clearance_walk(twin, self.names, np.vstack([cur[None], lead, rows, out]), gap=COLLISION_GAP, self_gap=SELF_GAP)
        if not rep["ok"]:
            v = rep["violations"][0]
            return {**why, "at": "the gesture", "pair": v["pair"], "dist_mm": round(v["dist_m"] * 1e3, 1),
                    "need_mm": round(v["need_m"] * 1e3, 1)}
        return {"scale": round(share, 3), "ok": True, "lead": lead, "Q": Q, "out": out, "way_in": how_in, "way_out": how_out}

    def fit(self, twin, cur: np.ndarray, back: Optional[np.ndarray], knots: Optional[np.ndarray] = None,
            core: Optional[Tuple[int, int]] = None) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """(the run to play, or None; what was tried). Per form of the clip (`clips`, of the stored tape or of
        `knots` / `core` when given): the largest share of the gesture that is clear with its ways in and out, by
        halving to SCALE_STEP down to `min_scale`. The form with the larger share is played ("from here" on a tie)."""
        tried: List[Dict[str, Any]] = []
        best: Optional[Dict[str, Any]] = None
        forms = self.clips(twin.profile, cur, knots, core)
        if not forms:  # (no form keeps inside the joints' safe ranges: refused before anything moves)
            tried.append({"form": None, "scale": None, "ok": False, "at": "the joints' safe ranges"})
        for label, clip, t0, about in forms:
            def attempt(share: float) -> Dict[str, Any]:
                p = self.plan(twin, cur, back, clip, share, about)
                tried.append({"form": label, **{k: v for k, v in p.items() if k not in ("lead", "Q", "out")}})
                return p

            got = attempt(1.0)
            if not got["ok"]:
                lo, hi = float(self.params.min_scale), 1.0
                low = attempt(lo)
                if low["ok"]:
                    got = low
                    while hi - lo > SCALE_STEP:
                        half = 0.5 * (lo + hi)
                        mid = attempt(half)
                        if mid["ok"]:
                            lo, got = half, mid
                        else:
                            hi = half
            if got["ok"] and (best is None or got["scale"] > best["scale"] + 1e-9):
                best = {**got, "form": label, "clip_t0_s": t0}
            if best is not None and best["scale"] >= 1.0:
                break
        return best, {"tried": tried}

    def over_joint_caps(self, robot, per: np.ndarray) -> List[str]:
        """The tape's joints whose speeds `per` (rad/s, one per joint of the tape) are over what `robot` enforces:
        under the vendor's limits (`vendor_caps`: SimRobot / RealG2) each joint against its own vendor limit (a joint
        without one may not move), else every joint against the one cap in force (speed_cap.current_cap)."""
        from roplay.robot.speed_cap import current_cap

        vc = getattr(robot, "vendor_caps", None)
        caps = [float(vc.get(j, 0.0)) for j in self.names] if vc is not None else [current_cap(robot)] * len(self.names)
        return [f"{j} {float(v):.2f} > {c:g} rad/s" for j, v, c in zip(self.names, per, caps) if float(v) > c + 1e-9]

    def joint_peaks(self, knots: np.ndarray, dt: float) -> np.ndarray:
        """Per joint of the tape, the top speed (rad/s) of its servo targets `knots` at the tape's rate, from the first
        knot on (what the skill streams of it: servo_samples)."""
        Q = servo_samples(knots, self.params.tape_hz, dt)
        return np.abs(np.diff(np.vstack([knots[:1], Q]), axis=0)).max(axis=0) / dt

    def too_fast_for(self, robot, twin, speed: Optional[Dict[str, Any]] = None,
                     knots: Optional[np.ndarray] = None) -> Optional[str]:
        """Why this tape may not play on `robot` (None: it may): it was timed under a speed class, and a robot
        that enforces less than the tape reaches would refuse it part-way. It is refused whole instead, before
        anything moves; it is not re-timed here (a tape is what the gate checked: for a slower robot, register the
        gesture's job at that robot's class). speed: what the tape to play reaches (default: the stored one's)."""
        from roplay.robot.speed_cap import current_link_limit

        from roplay.factory.gesture.speeds import VENDOR_LIMITS

        sp = {**self.params.speed, **(speed or {})}
        if not sp:
            return None
        vc = getattr(robot, "vendor_caps", None)
        if sp.get("class") == VENDOR_LIMITS and vc is not None and getattr(twin, "vendor_caps", None) is not None:
            # (the robot runs under the vendor's per-joint limits and no link-point limit, its twin too: each joint of
            # the tape -- `knots`, default the stored one -- against its own vendor limit, as the robot checks a tick)
            dt = 1.0 / float(robot.profile.control.joint_servo_rate_hz)
            per = self.joint_peaks(self.knots if knots is None else np.asarray(knots, float), dt)
            if over := self.over_joint_caps(robot, per):
                return (f"{self.params.gesture} was timed under the 'vendor_limits' speed class and a joint goes past its "
                        f"vendor limit ({'; '.join(over[:3])})")
            return None
        cap = float(getattr(robot, "cap", robot.profile.control.max_joint_vel_rad_s))
        top = float(sp.get("joint_speed_rad_s") or 0.0)
        if top > cap + 1e-9:
            return (f"{self.params.gesture} was timed under the {sp.get('class')!r} speed class and reaches {top:.2f} "
                    f"rad/s; this robot enforces {cap:g} rad/s")
        link, lim = sp.get("link_speed_m_s"), current_link_limit(twin)
        if link and lim and float(link) > float(lim) + 1e-9:
            return (f"{self.params.gesture} was timed under the {sp.get('class')!r} speed class and a link point "
                    f"reaches {float(link):.2f} m/s; this robot enforces {float(lim):g} m/s")
        return None

    def back_pose(self, ctx: SkillContext, cur: np.ndarray) -> Optional[np.ndarray]:
        """Where the gesture's joints go when it is over (module doc: `end`, `return_to`)."""
        if str(ctx.args.get(END_ARG, END_RETURN)) == END_STAY:
            return None
        back = cur.copy()
        if ctx.args.get(RETURN_ARG):
            given = json.loads(ctx.args[RETURN_ARG])
            for k, j in enumerate(self.names):
                if j in given:
                    back[k] = np.nan if given[j] is None else float(given[j])
        return back

    # --- the run ------------------------------------------------------------------------------------------------
    def run(self, ctx: SkillContext) -> Receipt:
        name, p, r = ctx.manifest.name, self.params, ctx.robot

        def not_started(why: str, **data: Any) -> Receipt:
            return ctx.receipt("failed", f"Not started: {why}. Nothing moved.", FIT_STAGE, moved=False, **data)

        ver = ctx.manifest.verified_on(r.profile.embodiment_id)
        if ctx.real and not (ver is not None and ver.real_ok):
            return not_started(f"{name} plays a tape open-loop, which is verified in the twin only; it is not "
                               f"cleared for the real robot (real_ok)")
        try:
            values = self.values_from(ctx)
            if values.get(SIDE_PARAM, 0.0) >= 1.0:  # the other arm: the whole gesture mirrored, played as itself
                return self.mirrored()._run(ctx, values, not_started)
        except (ValueError, TypeError) as e:  # (json's and the declaration's: nothing moves)
            return not_started(f"parameters not accepted: {e}"[:300], params=dict(p.params))
        return self._run(ctx, values, not_started)

    def _run(self, ctx: SkillContext, values: Dict[str, float], not_started) -> Receipt:
        """The run (module doc) of this gesture at these (checked) parameter values."""
        name, p, r = ctx.manifest.name, self.params, ctx.robot
        ctx.doing("fit")
        every = list(r.profile.joints)
        try:
            twin = _twin(ctx.scene, dict(zip(every, r.joint_positions(every), strict=True)), r.profile,
                         getattr(r, "vendor_caps", None))
        except Exception as e:  # noqa: BLE001 -- no twin of where the robot stands: nothing is checked, nothing moves
            return not_started(f"no twin of the scene at the robot's joints ({type(e).__name__}: {e})"[:300])
        try:
            knots, core, timed = self.retime(values, r.profile, twin)
        except (ValueError, RuntimeError) as e:
            return not_started(f"the gesture could not be timed at {values}: {e}"[:300])
        if slow := self.too_fast_for(r, twin, None if timed.get("stored") else timed, knots):
            return not_started(slow, speed=dict(p.speed))
        long_s = (len(knots) - 1) / p.tape_hz * TIMEOUT_FACTOR + TIMEOUT_LEAD_S
        if long_s > ctx.manifest.commands.timeout_s:
            return not_started(f"at {values} {p.gesture} takes {(len(knots) - 1) / p.tape_hz:.0f} s, more than the skill may "
                               f"run ({ctx.manifest.commands.timeout_s:g} s with the ways in and out): fewer cycles or a "
                               f"higher tempo", timed=timed)
        cur = np.array(r.commanded_positions(self.names), float)
        try:
            back = self.back_pose(ctx, cur)
        except (ValueError, TypeError) as e:
            return not_started(f"{RETURN_ARG} is not a JSON object of joint values ({e})")
        run, found = self.fit(twin, cur, back, knots, core)
        if run is None:
            last = found["tried"][-1]
            what = (f"{last.get('pair', 'something')} would be {last.get('dist_mm')} mm apart ({last.get('need_mm')} needed) "
                    f"on {last.get('at')}" if last.get("pair") else f"{last.get('at')} do not allow it")
            return not_started(f"no room for {name} here even at {p.min_scale:.0%} of its size: {what}", fit=found, scale=None)
        dt = 1.0 / r.profile.control.joint_servo_rate_hz
        lead, Q, out = run["lead"], run["Q"], run["out"]
        events = tape_events(self.names, lead, dt, "lead_in")
        events += tape_events(self.names, Q, dt, "play", len(lead) * dt)
        events += tape_events(self.names, out, dt, "lead_out", (len(lead) + len(Q)) * dt)
        events.append(TapeEvent(round((len(lead) + len(Q) + len(out)) * dt, 6), END_SERVO, f"{TOOL}:lead_out:"))
        ticks = play(events, r, ctx.doing)
        share = float(run["scale"])
        smaller = "" if share >= 1.0 else f" at {share:.0%} of its size (the space is tight)"
        return ctx.receipt("done", f"Did {p.gesture}{smaller}.", None, moved=True, scale=round(share, 3), form=run["form"],
                           ticks=ticks, played_s=round(ticks * dt, 2), lead_in_s=round(len(lead) * dt, 2),
                           clip_s=round(len(Q) * dt, 2), lead_out_s=round(len(out) * dt, 2),
                           lead_ticks=len(lead), clip_ticks=len(Q), clip_t0_s=round(run["clip_t0_s"], 3),
                           way_in=run["way_in"], way_out=run["way_out"],
                           time_scale=round(p.time_scale, 2), parts=list(p.parts), fit=found,
                           params=values, timed=timed)


# --- rest: back to the start pose -------------------------------------------------------------------------------
# Character controller plan 12-12, decision 4: after a stop the robot holds where it is; `rest` takes it to the start
# pose the operator set in the console, by the same rehearse -> check -> play path as every gesture.
REST = "rest"
REST_ENTRY = "roplay.factory.gesture.skill:RestSkill"
# its "clip" is the start pose itself, held for one knot interval (1 / TAPE_HZ = 0.05 s): the skill's run is a way in,
# a clip and a way out, and rest is all way in
REST_KNOTS = 2
REST_PARTS = ("torso", "head", "l_arm", "r_arm")  # what a rest pose may move: every part a gesture moves


def rest_joints(profile) -> List[str]:
    """The joints a rest pose sets: every arm joint, the torso (the profile's `body` group) and the head, as RESET
    brings them back (roplay.runtime.g2.home: arms, torso, head; never the base nor the grippers)."""
    return ([j for a in profile.arms.values() for j in a.joints] + list(profile.groups.get("body", []))
            + list(profile.groups.get("head", [])))


def rest_manifest(pose: Dict[str, float], profile: str = PROFILE) -> SkillManifest:
    """The `rest` skill for a start pose ({joint: rad}; the joints of `rest_joints` it names): a gesture manifest whose
    tape is the pose held (RestSkill plays it with a way in from wherever the robot is and no way out)."""
    return pose_manifest(REST, pose, summary="Back to the start pose set in the console.", parts=list(REST_PARTS),
                         kind=REST, profile=profile,
                         note="rest: the console's start pose held; the way there from wherever the robot is is the run")


def pose_manifest(name: str, pose: Dict[str, float], *, summary: str, parts: Sequence[str], kind: str,
                  profile: str = PROFILE, note: str = "", speed: Optional[Dict[str, Any]] = None) -> SkillManifest:
    """A RestSkill manifest that goes to `pose` ({joint: rad}; the arm, torso and head joints it names) from wherever
    the robot is and stays there: `rest`, and a phased gesture's way in / way out / hold (character controller M1,
    roplay.runtime.g2.chain). speed: the speed record of the clip it joins (its twin's track limits stay in force)."""
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture.timing import TAPE_HZ

    P = load_profile(profile)
    names = [j for j in rest_joints(P) if j in pose]
    if not names:
        raise ValueError("the pose names none of the arm, torso or head joints")
    knots = np.repeat(np.array([[float(pose[j]) for j in names]]), REST_KNOTS, axis=0)
    tape = Tape(names, knots, TAPE_HZ, 1.0, "none", (REST_KNOTS - 1) / TAPE_HZ)
    m = gesture_manifest(name, tape, summary=summary, parts=list(parts), neutral={j: float(pose[j]) for j in names},
                         job=kind, min_scale=1.0, profile=profile, core=[0, REST_KNOTS - 1], span=SPAN_CLIP,
                         origin={"kind": kind}, note=note or f"{kind}: a pose held; the way there is the run",
                         speed=_track_only(speed))
    return m.model_copy(update={"entry": REST_ENTRY})


def _track_only(speed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Of a clip's speed record, what a piece made from it keeps: the twin's per-joint ceilings it was timed under
    (`track_limit_rad_s`, speeds.with_track_limits); the class's own numbers are measured again when it is timed."""
    t = (speed or {}).get("track_limit_rad_s")
    return {"track_limit_rad_s": dict(t)} if t else {}


# --- a phased clip's pieces (character controller M1) -----------------------------------------------------------
PIECE_ENTRY = "roplay.factory.gesture.skill:PieceSkill"
PIECE_SEP = "__"  # a piece's manifest name: <gesture>__<phase> (a manifest name is [a-z0-9_]: roplay.skills.manifest)


def piece_manifest(parent: SkillManifest, phase: str, knots: np.ndarray, profile: str = PROFILE) -> SkillManifest:
    """One phase of a gesture (roplay.factory.gesture.clip_phases.piece_knots: rest to rest, the torso and head
    anchored at the rest pose) as its own manifest: the parent's joints, tape rate, time scale and origin (a robot's
    recorded clip keeps its own timing as the reference: bench.run.retimed), played whole, at full size, from its
    first knot, with no way out (PieceSkill). It is rehearsed from its join pose like any gesture."""
    p = GestureParams.model_validate(parent.params)
    knots = np.asarray(knots, float)
    dur = (len(knots) - 1) / p.tape_hz
    tape = Tape(list(p.joints), knots, p.tape_hz, p.time_scale, p.binding, max(dur / p.time_scale, 1.0 / p.tape_hz))
    m = gesture_manifest(f"{parent.name}{PIECE_SEP}{phase}", tape, summary=f"{phase} of {parent.name}",
                         parts=list(p.parts), neutral={j: float(v) for j, v in zip(p.joints, knots[0])},
                         job=f"piece:{parent.name}", min_scale=1.0, profile=profile, core=[0, len(knots) - 1],
                         span=SPAN_CLIP, origin=dict(p.origin), source=p.source, licence=p.licence,
                         speed=_track_only(p.speed), note=f"the {phase} phase of {parent.name}, rehearsed as a piece")
    return m.model_copy(update={"entry": PIECE_ENTRY})


LAYER_SEP = "__over__"  # a head layer's manifest name: <head gesture>__over__<held gesture> (session names, M3)


def layer_manifest(name: str, head: SkillManifest, head_knots: np.ndarray, hold: SkillManifest,
                   profile: str = PROFILE) -> SkillManifest:
    """A head clip played over a held pose (character controller M3, roplay.runtime.g2.head_layer): the hold piece's
    pose (`hold`, a pose_manifest) on every joint it sets, its head joints moved by `head_knots` -- the head clip's
    own head columns as a change from its first knot, ending at no change (head_layer.layer_deltas) -- on the head
    clip's tape rate and time scale. Played whole as a piece (PieceSkill: rest to rest from its first knot, which is
    the hold pose itself) and rehearsed from the hold pose like any piece: the twin sees the head move while the arms
    and torso hold, so its contact and clearance checks judge the pair (the thinking hand sits near the chin)."""
    hp, op = GestureParams.model_validate(head.params), GestureParams.model_validate(hold.params)
    D = np.asarray(head_knots, float)
    heads = [j for j in hp.joints if j in op.joints]
    if not heads or D.shape != (len(D), len(hp.joints)):
        raise ValueError(f"{head.name} moves no joint {hold.name} holds")
    base = decode(op.knots)[0]
    knots = np.repeat(base[None], len(D), axis=0)
    for j in heads:
        knots[:, op.joints.index(j)] += D[:, hp.joints.index(j)]
    dur = (len(knots) - 1) / hp.tape_hz
    tape = Tape(list(op.joints), knots, hp.tape_hz, hp.time_scale, hp.binding, max(dur / hp.time_scale, 1.0 / hp.tape_hz))
    m = gesture_manifest(name, tape, summary=f"{head.name} over {hold.name}",
                         parts=sorted(set(op.parts) | set(hp.parts)), neutral=dict(zip(op.joints, base.tolist())),
                         job=f"layer:{head.name}", min_scale=1.0, profile=profile, core=[0, len(knots) - 1],
                         span=SPAN_CLIP, origin=dict(hp.origin), source=hp.source, licence=hp.licence,
                         speed=_track_only(hp.speed), note=f"{head.name}'s head over the held pose of {hold.name}")
    return m.model_copy(update={"entry": PIECE_ENTRY})


class RestSkill(GestureSkill):
    """`rest` (above): the gesture skill's run -- a private twin at the robot's joints, the fit, the guard, the tape
    player -- with one form, the pose as it is (no part of it a change from here: the torso and the head go to the
    pose too), at full size (a pose is not made smaller), and no way out (it ends there)."""

    def clips(self, profile, cur: np.ndarray, knots: Optional[np.ndarray] = None,
              core: Optional[Tuple[int, int]] = None) -> List[Tuple[str, np.ndarray, float, np.ndarray]]:
        knots = self.knots if knots is None else knots
        whole, t0 = ease_part(knots, self.params.tape_hz, 0, len(knots) - 1)
        return [("to the start pose", whole, t0, knots[0].copy())] if self._in_range(profile, whole) else []

    def back_pose(self, ctx: SkillContext, cur: np.ndarray) -> Optional[np.ndarray]:
        return None


class PieceSkill(RestSkill):
    """One phase of a gesture (`piece_manifest`): the gesture skill's run with one form, the tape as it is (its torso
    and head already anchored at the rest pose: nothing shifted "from here"), at full size (a smaller piece would not
    meet the next one's join pose), and no way out (the next piece starts where it ends). Rehearsed from its first
    knot, the way in is none."""

    def clips(self, profile, cur: np.ndarray, knots: Optional[np.ndarray] = None,
              core: Optional[Tuple[int, int]] = None) -> List[Tuple[str, np.ndarray, float, np.ndarray]]:
        knots = self.knots if knots is None else knots
        whole, t0 = ease_part(knots, self.params.tape_hz, 0, len(knots) - 1)
        return [("piece", whole, t0, knots[0].copy())] if self._in_range(profile, whole) else []


def sequence(registry, robot, names: Sequence[str], scene, **kw: Any) -> List[Receipt]:
    """Gestures one after the other without a rest pose between them: each ends where the next one's joints are
    about to be taken over (those stay where its clip ends; its other joints go back to where they were before
    the sequence), and the last one goes back to where the robot was before the first. Stops at the first
    gesture that does not run."""
    every = list(robot.profile.joints)
    origin = dict(zip(every, robot.commanded_positions(every), strict=True))
    out: List[Receipt] = []
    for k, name in enumerate(names):
        mine = list(GestureParams.model_validate(registry.manifest(name).params).joints)
        nxt = set(GestureParams.model_validate(registry.manifest(names[k + 1]).params).joints) if k + 1 < len(names) else set()
        target = {j: (None if j in nxt else origin[j]) for j in mine}
        rc = registry.run(name, robot, {}, {RETURN_ARG: json.dumps(target)}, scene=scene, **kw)
        out.append(rc)
        if rc.status != "done":
            break
    return out


def gesture_manifest(name: str, tape: Tape, *, summary: str, parts: Sequence[str], neutral: Dict[str, float],
                     job: str = "handwritten", source: str = "", licence: str = "", lost: Optional[Dict[str, Any]] = None,
                     measures: Optional[Dict[str, Any]] = None, min_scale: float = MIN_SCALE, profile: str = PROFILE,
                     speed: Optional[Dict[str, Any]] = None, max_joint_vel_rad_s: Optional[float] = None,
                     core: Optional[Sequence[int]] = None, declared: Optional[Dict[str, Dict[str, Any]]] = None,
                     values: Optional[Dict[str, float]] = None, motion: Optional[Dict[str, Any]] = None,
                     version: str = "0", commit: Optional[str] = None, span: str = SPAN_MAIN,
                     origin: Optional[Dict[str, Any]] = None, note: Optional[str] = None) -> SkillManifest:
    """The manifest of a gesture tape: a scripted skill, rehearse mode, on the twin's profile, with nothing
    measured yet (the register stage adds the gate's rates). It may command the tape's joints and nothing else.
    span: the part of the tape it plays (module doc; SPAN_MAIN unless the job declares otherwise). origin: where a
    tape that is not a person's motion came from; note: the provenance note (default: a person's motion retargeted)."""
    from roplay.embodiment.profile import load_profile

    # (a gesture that can be mirrored may command its columns' mirror joints too: the registry's guard refuses any
    # joint the manifest does not name)
    mirror = (motion or {}).get("mirror") or {}
    commanded = list(dict.fromkeys(list(tape.names) + ([str(m) for m, _ in mirror.values()]
                                                        if SIDE_PARAM in (declared or {}) else [])))

    P = load_profile(profile)
    timeout = tape.duration_s * TIMEOUT_FACTOR + TIMEOUT_LEAD_S
    if declared:  # (room for the parameters' larger corners, up to the manifest's own limit; run() refuses beyond)
        timeout = max(timeout, MAX_TIMEOUT_S)
    if tape.duration_s * TIMEOUT_FACTOR + TIMEOUT_LEAD_S > MAX_TIMEOUT_S:
        raise ValueError(f"the gesture takes {tape.duration_s:.0f} s on the robot ({tape.time_scale:.1f}x slower than "
                         f"its {tape.source_s:.1f} s source): over what a skill may run ({MAX_TIMEOUT_S:g} s). Cut the "
                         f"clip shorter")
    params = GestureParams(
        gesture=name, parts=list(parts), joints=list(tape.names), tape_hz=tape.tape_hz, knots=encode(tape.knots),
        neutral={j: round(float(neutral[j]), 5) for j in tape.names}, duration_s=round(tape.duration_s, 2),
        time_scale=round(tape.time_scale, 3), binding=tape.binding, source_s=round(tape.source_s, 2),
        min_scale=min_scale, source=source, licence=licence, lost=dict(lost or {}), measures=dict(measures or {}),
        speed=dict(speed or {}), core=[int(k) for k in (core or [])], span=span, params=dict(declared or {}),
        values={k: float(v) for k, v in (values or {}).items()}, motion=dict(motion or {}),
        clock={} if tape.clock is None else encode(np.asarray(tape.clock)[:, None], CLOCK_UNIT_S), origin=dict(origin or {}))
    return parse_manifest({
        "name": name, "version": version, "summary": summary, "kind": "scripted", "entry": ENTRY, "args": [],
        "needs": {"hand": "empty", "scene": True},
        "safety": {"mode": "rehearse", "guards": list(GUARDS)},
        # (max_joint_vel_rad_s: the class's cap, for a tape timed over NEAR: the registry refuses the skill on a
        # robot whose own cap is lower, before anything loads)
        # (rounded up to TIMEOUT_DECIMALS: never under what run() asks of the tape -- rounded to the nearest, a tape
        # without parameters could be refused by its own timeout by a few hundredths of a second)
        "commands": {"joints": commanded, "end_effectors": [], "timeout_s": math.ceil(timeout * TIMEOUT_DECIMALS) / TIMEOUT_DECIMALS,
                     **({"max_joint_vel_rad_s": float(max_joint_vel_rad_s)} if max_joint_vel_rad_s else {})},
        "params": params.model_dump(),
        "verified_embodiments": {P.embodiment_id: {"note": "twin only; not gated yet"}},
        "provenance": {"job": job, "made": _dt.date.today().isoformat(), "teacher": source or None, "commit": commit,
                       "dataset": licence or None,
                       "note": note or ("gesture skill: nothing was trained; a person's motion retargeted to the robot's "
                                        "joints (roplay.factory.gesture) and played as a tape")}},
        f"gesture_manifest({name})")
