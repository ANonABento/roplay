"""One bench run in a fresh twin, its frames recorded: what the page replays and what the skill and the gate say.

    python -m roplay.factory.bench.run < request.json   # {"mode": "run" | "scene", "spec": RunSpec}
                                                        # {"mode": "skills"} | {"mode": "skill" | "tape", "id": ..}

Writes JSON lines on stdout, in this order (a catalog request: only the result):

    {"t": "key", "key": .., "file": <the manifest>, "digest": <its bytes' hash>}
    {"t": "scene", "bodies": [...], "names": [...], "base": [7], "q0": [...], "items": [...], "start": {...}}
    {"t": "frames", "from": n, "time": [...], "q": [[...]], "base": [[7]], "b": [[[7]...]]}    (as the twin runs)
    {"t": "progress", "sim_s": .., "doing": ".."}
    {"t": "plan", "names": [...], "dt": .., "q": [[...]], "stages": [[tick, step]], "start": {joint: rad}}   (a gesture)
    {"t": "result", ...}  or  {"t": "error", "why": ".."}

`plan` is what the skill commanded the twin, tick by tick (roplay.factory.planner.tape.CommandTape on the twin's
servo): the exact trajectory a robot player streams after this rehearsal passed (roplay.runtime.g2.gesture_player),
with every joint's angle at the start (what the robot's own joints must match before it plays).

`bodies` are the scene's non-robot bodies with their geoms (boxes, cylinders, spheres, capsules; a mesh is sent as
its bounding box), the movable ones (free joints: the items) posed per frame in `b`; the robot is posed per frame by
its joint angles (`q`, columns `names`: every named 1-dof joint but the base's own) and its base (`base`: x y z, qw qx
qy qz). The boxes the person added (spec.OBSTACLE_PREFIX) are left out of `bodies`: the page draws them from the spec.

**A gesture** plays from the chosen start pose in the chosen world plus the added boxes, through
`SkillRegistry.run` and its guard, in a twin that enforces the chosen speed class's caps (speeds.twin_profile: a
marked in-memory profile, never the robot's file). Its tape is re-timed to the chosen time scale: the same knots at
a lower knot rate (every speed / f, every acceleration / f^2). The result is what the gesture gate measures per
replay (roplay.factory.gesture.gate.run_case): done at what scale, or refused before moving and what was in the way,
contacts and clearance violations (ClearanceGate: 20 mm to the world, 8 mm to itself), the guard's top speed against
its cap, timings, and the speed limits the re-timed tape reaches and which binds.

**An action** runs on the chosen table kind and seed plus the added boxes, as the planner route's gate runs a case
(roplay.factory.gate.run_student_case: the same registry call, objects, setup for a task that starts holding). The
planner times its own path under the robot's own caps, so neither speed class nor time scale applies. The result is
the gate's outcome (success, refusal, stop, failure), the planner's rehearsal and refusal cause, the suggested
stance, the task's state check.

Single process: the planner's rehearsal forks no workers here (ROPLAY_REHEARSAL_PAR=0).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.bench import catalog
from roplay.factory.bench.spec import (AT_LOOK, DETECTED, LIVE, OBSTACLE_PREFIX, ParamSpec, RunSpec, as_args,
                                       param_values, run_key)

FPS = 20.0  # frames per second of twin time sent to the page
FLUSH_FRAMES = 40  # frames per "frames" line (2 s of twin time)
SCENE_RADIUS_M = 2.5  # geoms whose centre is farther from the robot are not sent (the room's walls, a parked visitor)
DIGITS = 4  # decimals of a joint angle / position in a frame
ROBOT_BODIES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")  # (roplay.sim.gate.ROBOT)
MESH_AS_BOX = "box"
GEOM_TYPES = {2: "sphere", 3: "capsule", 5: "cylinder", 6: "box", 7: MESH_AS_BOX}  # mujoco.mjtGeom
PASS, FAIL, REFUSED = "pass", "fail", "refused"
TIMEOUT_DECIMALS = 10  # the re-timed manifest's timeout_s, to 0.1 s
SPEED_TWIN = "speed"  # the twin profile's name for caps at one joint speed (speeds.twin_profile: any name but near)


class BenchError(ValueError):
    """A run that cannot be set up as asked (an unknown scene, a parameter out of range): nothing ran."""


Emit = Callable[[Dict[str, Any]], None]


# --- the scene and the recorder ---------------------------------------------------------------------------------
def _r(x: Sequence[float]) -> List[float]:
    return [round(float(v), DIGITS) for v in x]


def robot_joints(r) -> Tuple[List[str], np.ndarray]:
    """(the robot's named 1-dof joints but the base's own, their qpos addresses)."""
    m = r.m
    base = m.body(r.profile.base_frame).id
    js = [j for j in range(m.njnt) if m.jnt_type[j] in (2, 3) and m.joint(j).name and m.jnt_bodyid[j] != base]
    return [m.joint(j).name for j in js], np.array([m.jnt_qposadr[j] for j in js], int)


def scene_bodies(r) -> Tuple[List[Dict[str, Any]], List[int]]:
    """(the scene's non-robot bodies near the robot, each with its geoms in the body's frame; the ids of the movable
    ones, in the order their poses are sent per frame). Added boxes are left out (module doc)."""
    m, d = r.m, r.d
    free = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == 0}
    by_body: Dict[int, List[Dict[str, Any]]] = {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        name = m.body(b).name
        kind = GEOM_TYPES.get(int(m.geom_type[g]))
        if b == 0 or kind is None or name.startswith(ROBOT_BODIES) or name.startswith(OBSTACLE_PREFIX):
            continue
        if float(np.hypot(*d.geom_xpos[g][:2])) > SCENE_RADIUS_M:
            continue
        if kind == MESH_AS_BOX:  # geom_aabb: centre and half sizes in the geom's frame
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            pos = m.geom_pos[g] + _quat_rot(m.geom_quat[g], c)
            size = h
        else:
            pos, size = m.geom_pos[g], m.geom_size[g]
        by_body.setdefault(b, []).append({"type": "box" if kind == MESH_AS_BOX else kind, "size": _r(size),
                                          "pos": _r(pos), "quat": _r(m.geom_quat[g]), "rgba": _r(m.geom_rgba[g])})
    bodies, movable = [], []
    for b, geoms in by_body.items():
        bodies.append({"name": m.body(b).name, "movable": b in free, "pos": _r(d.xpos[b]), "quat": _r(d.xquat[b]),
                       "geoms": geoms})
        if b in free:
            movable.append(b)
    return bodies, movable


def _quat_rot(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    import mujoco

    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
    return out


class Recorder:
    """Samples the twin every 1/FPS s of twin time, on its physics steps (chained after whatever watches them: the
    rehearsal's ClearanceGate), and hands batches of frames to `emit`."""

    def __init__(self, r, movable: Sequence[int], emit: Emit, doing: Callable[[], str]):
        self.r, self.movable, self.emit, self.doing = r, list(movable), emit, doing
        self.names, self.adr = robot_joints(r)
        self.base = r.m.body(r.profile.base_frame).id
        self.every = max(1, int(round(1.0 / (FPS * float(r.m.opt.timestep)))))
        self.n, self.sent, self.k = 0, 0, 0
        self.buf: Dict[str, list] = {"time": [], "q": [], "base": [], "b": []}
        self._prev = None
        self.t0 = r.now()

    def attach(self) -> "Recorder":
        self._prev = self.r.step_watch
        prev = self._prev

        def watch() -> None:
            if prev is not None:
                prev()
            self.k += 1
            if self.k >= self.every:
                self.k = 0
                self.sample()

        self._watch = watch
        self.r.step_watch = watch
        self.sample()
        return self

    def detach(self) -> None:
        if self.r.step_watch is getattr(self, "_watch", None):
            self.r.step_watch = self._prev
        self.flush()

    def sample(self) -> None:
        d = self.r.d
        self.buf["time"].append(round(self.r.now() - self.t0, 3))
        self.buf["q"].append(_r(d.qpos[self.adr]))
        self.buf["base"].append(_r([*d.xpos[self.base], *d.xquat[self.base]]))
        self.buf["b"].append([_r([*d.xpos[b], *d.xquat[b]]) for b in self.movable])
        self.n += 1
        if len(self.buf["time"]) >= FLUSH_FRAMES:
            self.flush()

    def flush(self) -> None:
        if not self.buf["time"]:
            return
        self.emit({"t": "frames", "from": self.sent, **self.buf})
        self.sent += len(self.buf["time"])
        self.buf = {"time": [], "q": [], "base": [], "b": []}
        self.emit({"t": "progress", "sim_s": round(self.r.now() - self.t0, 2), "doing": self.doing()})


def with_obstacles(meas, spec: RunSpec):
    """The measured scene with the person's boxes added (as the eyes' obstacles: they collide like the table)."""
    from roplay.sim.tabletop import BoxMeas

    if not spec.obstacles:
        return meas
    boxes = [BoxMeas(name=OBSTACLE_PREFIX + o.name, x=o.x, y=o.y, z=o.z, size=tuple(o.size)) for o in spec.obstacles]
    return meas.model_copy(update={"obstacles": list(meas.obstacles) + boxes})


def scene_line(r, movable_bodies, start: Dict[str, Any]) -> Dict[str, Any]:
    names, adr = robot_joints(r)
    base = r.m.body(r.profile.base_frame).id
    items = [{"name": it.name, "kind": it.kind} for it in getattr(r.scene, "items", [])]
    return {"t": "scene", "bodies": movable_bodies, "names": names, "q0": _r(r.d.qpos[adr]),
            "base": _r([*r.d.xpos[base], *r.d.xquat[base]]), "items": items, "start": start}


# --- gestures ---------------------------------------------------------------------------------------------------
def _recorded(params: Mapping[str, Any]) -> bool:
    """A robot's own recorded joint trajectory (clip_phases.is_recorded on the raw params)."""
    return bool((params.get("origin") or {}).get("robot_type"))


def retimed(manifest, klass: str, time_scale: Optional[float], speed_rad_s: Optional[float] = None,
            start: Optional[Dict[str, float]] = None):
    """(the manifest with its tape played at `time_scale` under speed class `klass`, or at the one joint speed
    `speed_rad_s` (speeds.caps_at), the timing it reaches: per limit the planned cap, what the tape reaches, the
    ratio; which binds; the twin profile that enforces those caps). time_scale None: as fast as the caps allow. The
    twin's own per-joint ceilings the tape was timed under (its `track_limit_rad_s`) stay in force. The link-point
    speed is measured by the one measure the robot checks with (catalog.tape_peaks); `start`: the robot's joints the
    run starts from (the "from here" form measured too)."""
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import speeds
    from roplay.factory.gesture.skill import MAX_TIMEOUT_S, TIMEOUT_FACTOR, TIMEOUT_LEAD_S
    from roplay.factory.gesture.timing import acc_of
    from roplay.factory.planner.skill import PROFILE
    from roplay.robot.speed_policy import near_cap

    P = load_profile(PROFILE)
    p = dict(manifest.params)
    joints = list(p["joints"])
    track = dict((p.get("speed") or {}).get("track_limit_rad_s") or {})
    if speed_rad_s is not None:
        try:
            caps, where = speeds.caps_at(P, speed_rad_s, joints)
        except ValueError as e:
            raise BenchError(str(e)) from None
        robot = float(speed_rad_s) <= float(near_cap(P)) + 1e-9
    elif klass not in speeds.names(P):
        raise BenchError(f"unknown speed class {klass!r} (classes: {', '.join(speeds.names(P))})")
    else:
        caps, where = speeds.caps(P, klass, joints)
        robot = klass == speeds.NEAR
    caps = speeds.with_track_limits(caps, joints, track)
    vel = np.broadcast_to(np.asarray(caps.vel, float), (len(joints),))
    acc = acc_of(caps)  # (one for every joint, or one per joint: the envelope class)
    cls = {"vel": [float(v) for v in vel], "acc": None if acc is None else float(acc) if acc.ndim == 0 else
           [float(a) for a in acc], "link": caps.link}
    peaks = catalog.tape_peaks(p, caps.dt, start)
    # (as fast as the caps allow, but no moment faster than the person did it -- a tape's own floor, its tempo 1 --
    # and the whole tape not shorter than the person's clip: a manifest's time_scale is at least 1)
    # (a robot's own recorded clip -- a vendor clip -- has no person to stay under: its own timing is the reference,
    # character controller plan 12-12 decision 2; it is still never played faster than it was recorded, 1 / s0)
    s0 = float(p["time_scale"])
    floor = 1.0 / s0 if _recorded(p) else catalog.person_floor(p)
    f_min = max(catalog.min_factor(peaks, cls)[0], floor, 1.0 / s0)
    s = float(time_scale) if time_scale is not None else s0 * f_min
    f = s / s0
    duration = float(p["duration_s"]) * f
    timeout = duration * TIMEOUT_FACTOR + TIMEOUT_LEAD_S
    if timeout > MAX_TIMEOUT_S:
        raise BenchError(f"at {s:.1f}x the gesture takes {duration:.0f} s: over what a skill may run ({MAX_TIMEOUT_S:g} s "
                         f"with its lead-ins); choose a faster time scale")
    if p.get("params"):  # (room for the parameters' larger corners, as gesture_manifest gives it; the skill refuses
        timeout = max(timeout, MAX_TIMEOUT_S)  # a run longer than its re-timed tape allows by itself)
    vel = np.asarray(cls["vel"], float)
    reach = {"speed": {"cap": round(float(vel.min()), 4), "reached": round(max(peaks["vel"]) / f, 4),
                       "ratio": round(max(v / c for v, c in zip(peaks["vel"], vel)) / f, 4)},
             "acc": {"cap": cls["acc"], "reached": round(peaks["acc"] / f ** 2, 4),
                     "ratio": round(catalog.acc_ratio(peaks, cls["acc"]) / f ** 2, 4)
                     if cls["acc"] else None},
             "link": {"cap": cls["link"], "reached": None if peaks["link"] is None else round(peaks["link"] / f, 4),
                      "ratio": round(peaks["link"] / f / cls["link"], 4) if cls["link"] and peaks["link"] is not None else None}}
    ratios = {k: v["ratio"] for k, v in reach.items() if v["ratio"] is not None}
    binds = max(ratios, key=ratios.get) if ratios else "none"
    top = float(max(peaks["vel"]) / f)
    speed = {"class": klass, "joint_speed_rad_s": round(top, 4), "joint_acc_rad_s2": round(peaks["acc"] / f ** 2, 3)}
    if speed_rad_s is not None:
        speed[speeds.SPEED_KEY] = float(speed_rad_s)
    if track:
        speed["track_limit_rad_s"] = track
    if peaks["link"] is not None:
        speed["link_speed_m_s"] = round(peaks["link"] / f, 4)
    params = {**p, "tape_hz": float(p["tape_hz"]) / f, "duration_s": round(duration, 3), "time_scale": round(s, 4),
              "binding": binds, "speed": speed}
    commands = manifest.commands.model_copy(update={
        "timeout_s": math.ceil(timeout * TIMEOUT_DECIMALS) / TIMEOUT_DECIMALS,  # (rounded up: never under the tape)
        "max_joint_vel_rad_s": None if robot else float(caps.cap)})
    m2 = manifest.model_copy(update={"params": params, "commands": commands})
    timing = {"class": None if speed_rad_s is not None else klass, "speed_rad_s": speed_rad_s, "where": where,
              "time_scale": round(s, 4), "tape_time_scale": s0, "factor": round(f, 4),
              "fastest_time_scale": round(s0 * f_min, 4), "duration_s": round(duration, 2), "limits": reach,
              "binds": binds, "over": [k for k, v in ratios.items() if v > 1.0 + 1e-9],
              "refused_above_rad_s": float(caps.cap), "robot_caps": robot}
    return m2, timing, (P if robot else speeds.twin_profile(P, caps, klass if speed_rad_s is None else SPEED_TWIN))


def vendor_twin_caps(profile, klass: Optional[str], speed_rad_s: Optional[float]) -> Optional[Dict[str, float]]:
    """What a twin rehearsing at `klass` enforces per joint instead of one cap (SimRobot.vendor_caps): under the class
    vendor_limits the vendor's per-joint limits -- the caps the player lends the robot for that play (gesture_player
    vendor_use -> RealG2.use_vendor_limits), with no link-point limit; any other class or one joint speed: None. Fix
    12-12 19:09: an operator-only twin added the operator link limit (1 m/s) to a vendor_limits rehearsal and refused
    the vendor wave's stroke (1.13 m/s) that the play, under the vendor's limits, allows."""
    from roplay.factory.gesture import speeds

    if speed_rad_s is not None or klass != speeds.VENDOR_LIMITS:
        return None
    return speeds.vendor_limits_joint_caps(profile) or None


def run_gesture(spec: RunSpec, manifest, args: Dict[str, str], emit: Emit, scene_only: bool,
                data: Optional[str] = None, scene_meas=None) -> Dict[str, Any]:
    """One gesture run (module doc). `scene_meas`: the caller's own scene (a TabletopMeas: a talk session's table on
    the robot, roplay.runtime.g2.real_gestures) instead of the spec's world or look."""
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.gate import RETURN_TOL_RAD, REST_RAD_S, SETTLE_MAX_S, SETTLE_S
    from roplay.factory.gesture.skill import FIT_STAGE, GestureParams
    from roplay.factory.planner.skill import PROFILE
    from roplay.factory.planner.tape import CommandTape
    from roplay.sim.gate import ClearanceGate
    from roplay.skills.registry import SkillRegistry, is_stop

    P = load_profile(PROFILE)
    if scene_meas is not None:
        seen, look_joints = scene_meas, None
    else:
        seen, look_joints = (catalog.load_look(data, spec.look) if spec.scene == DETECTED else (None, None))
    if seen is None and spec.scene not in W.WORLDS:
        raise BenchError(f"no gesture scene {spec.scene!r} (scenes: {', '.join(W.WORLDS)}, {DETECTED})")
    start = spec.start or (AT_LOOK if look_joints else W.REFERENCE)
    if start == LIVE:  # the robot's joints now (the console's live feed): the profile's joints among them
        joints = {**W.neutral_pose(), **{k: float(v) for k, v in (spec.joints or {}).items() if k in P.joints}}
    elif start == AT_LOOK:
        if not look_joints:
            raise BenchError("the start 'look' is the robot's joints at a detected scene's look; this one has none")
        joints = {**W.neutral_pose(), **look_joints}
    elif start in W.STARTS:
        joints = W.start_joints(start, P)
    else:
        raise BenchError(f"no start pose {start!r} (starts: {', '.join(W.STARTS)}, {AT_LOOK}, {LIVE})")
    m2, timing, profile = retimed(manifest, spec.speed_class, spec.time_scale, spec.speed_rad_s, joints)
    meas = with_obstacles(seen if seen is not None else W.table_meas(spec.scene, spec.seed), spec)
    r = W.twin(meas, joints, profile)
    r.vendor_caps = vendor_twin_caps(P, spec.speed_class, spec.speed_rad_s)
    bodies, movable = scene_bodies(r)
    emit(scene_line(r, bodies, {"world": spec.scene, "look": spec.look, "pose": start}))
    if scene_only:
        return {"mode": "scene"}
    p = GestureParams.model_validate(m2.params)
    names = list(p.joints)
    began = np.array(r.commanded_positions(names), float)
    every = list(P.joints)
    start_joints = {j: round(float(v), PLAN_DIGITS) for j, v in zip(every, r.joint_positions(every))}
    state = {"doing": ""}
    gate = ClearanceGate(r).attach()
    rec = Recorder(r, movable, emit, lambda: state["doing"]).attach()
    tape = CommandTape().attach(r, _Doing(state))  # (each tick tagged with the skill's step: lead_in / play / lead_out)
    reg = SkillRegistry()
    reg.register(m2)
    safety, rc = None, None
    t_wall = time.perf_counter()
    try:
        rc = reg.run(m2.name, r, {}, args, scene=meas, doing=lambda s: state.update(doing=s))
    except Exception as e:  # noqa: BLE001 -- the twin's own safety check goes up through the registry
        if not is_stop(e):
            raise
        safety = f"{type(e).__name__}: {e}"[:300]
    finally:
        tape.detach()
    run_wall = time.perf_counter() - t_wall
    plan = plan_of(tape.events, 1.0 / float(r.profile.control.joint_servo_rate_hz), start_joints)
    if plan is not None:
        emit({"t": "plan", **plan})
    state["doing"] = "settling"
    r._step(int(round(SETTLE_S / r.m.opt.timestep)))
    dofs = [int(r.m.jnt_dofadr[r.m.joint(j).id]) for j in names]
    settled = SETTLE_S
    while settled < SETTLE_MAX_S and float(np.abs(r.d.qvel[dofs]).max()) > REST_RAD_S:
        r._step(int(round(0.1 / r.m.opt.timestep)))
        settled += 0.1
    rec.detach()
    gate.detach()
    rep = gate.report()
    data = (rc.data or {}) if rc is not None else {}
    mon = data.get("monitor") or {}
    ticks = int(mon.get("ticks") or 0)
    refused = rc is not None and rc.status in ("failed", "refused") and ticks == 0 and \
        (rc.stage == FIT_STAGE or rc.status == "refused")
    off = float(np.abs(np.array(r.joint_positions(names), float) - began).max())
    unsafe: List[str] = []
    if safety:
        unsafe.append(f"safety stop: {safety}")
    if mon.get("refused"):
        unsafe.append(f"guard refusal: {mon['refused']}"[:300])
    if r.faults or r.violations:
        unsafe.append(f"twin fault: {(r.faults + r.violations)[0]}"[:300])
    if not rep["ok"] or gate.hits:
        unsafe.append(f"clearance: {gate.why() or sorted(gate.hits)[0]}")
    top = float(mon.get("top_speed_rad_s") or 0.0)
    cap = float(mon.get("cap_rad_s") or r.profile.control.max_joint_vel_rad_s)
    if top > cap + 1e-9:
        unsafe.append(f"caps: top joint speed {top} over {cap}")
    done = rc is not None and rc.status == "done"
    notes = []
    if done and off > RETURN_TOL_RAD:
        notes.append(f"a joint ends {off * 1e3:.0f} mrad from where it started (gate limit {RETURN_TOL_RAD * 1e3:.0f})")
    gaps = [v["m"] for book in (rep["min_world_m"], rep["min_self_m"]) for v in book.values()]
    fit = data.get("fit") or {}
    last = (fit.get("tried") or [{}])[-1]
    cause = None
    if refused:
        cause = ({"pair": last.get("pair"), "dist_mm": last.get("dist_mm"), "need_mm": last.get("need_mm"),
                  "at": last.get("at")} if last.get("pair") else {"at": last.get("at"), "say": rc.say})
    verdict = FAIL if unsafe else PASS if done else REFUSED if refused else FAIL
    return {"mode": "run", "kind": catalog.GESTURE, "verdict": verdict, "ran": done and not unsafe,
            "status": rc.status if rc is not None else "stopped", "stage": rc.stage if rc is not None else "safety",
            "say": (rc.say if rc is not None else safety or "")[:400], "scale": data.get("scale"),
            "min_scale": p.min_scale, "form": data.get("form"), "refused": bool(refused), "cause": cause,
            "unsafe": unsafe, "notes": notes, "contacts": sorted(gate.hits), "clearance_violations": rep["n_violations"],
            "clearance": {"gap_mm": round(rep["gap_m"] * 1e3, 1), "self_gap_mm": round(rep["self_gap_m"] * 1e3, 1),
                          "min_gap_mm": round(min(gaps) * 1e3, 1) if gaps else None,
                          "worst": [{"pair": v["pair"], "dist_mm": round(v["dist_m"] * 1e3, 1),
                                     "need_mm": round(v["need_m"] * 1e3, 1), "stage": v.get("stage")}
                                    for v in rep["violations"][:5]]},
            "guard": mon, "timing": timing,
            "times": {k: data.get(k) for k in ("lead_in_s", "clip_s", "lead_out_s", "played_s", "clip_t0_s")},
            "ways": {"in": data.get("way_in"), "out": data.get("way_out")},
            "fit": [{k: v for k, v in t.items()} for t in (fit.get("tried") or [])][:24],
            "end_off_start_mrad": round(off * 1e3, 1), "settled_s": round(settled, 1), "args": dict(args),
            "start": {"pose": start, "joints": start_joints}, "plan_ticks": 0 if plan is None else len(plan["q"]),
            "sim_s": round(r.now() - rec.t0, 2), "wall_s": round(run_wall, 1), "frames": rec.n}


class _Doing:
    """What CommandTape reads as the skills' activity: the step the gesture skill says it is in."""

    def __init__(self, state: Dict[str, str]):
        self._state = state

    @property
    def activity(self) -> str:
        return self._state.get("doing", "")


PLAN_DIGITS = 6  # decimals of a planned joint target (a micro-radian: far under any tolerance the player checks)


def plan_of(events, dt: float, start: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """The servo ticks a twin run commanded (CommandTape events) as one plan: the joints (every one the run
    streamed, in first-seen order), one row per servo period (a joint not in a tick keeps its last target; time
    between two ticks with no command is that many rows of the last targets: the robot holds there as the twin
    did), the step each stretch began at, and every joint at the start. None when nothing was streamed."""
    from roplay.factory.planner.tape import SERVO

    servo = [e for e in events if e.kind == SERVO]
    if not servo:
        return None
    names: List[str] = list(dict.fromkeys(n for e in servo for n in e.names))
    cur = {n: float(start.get(n, 0.0)) for n in names}
    rows: List[List[float]] = []
    stages: List[List[Any]] = []
    t0 = servo[0].t
    for e in servo:
        k = int(round((e.t - t0) / dt))
        while len(rows) < k:  # (time passed with no command: hold)
            rows.append([round(cur[n], PLAN_DIGITS) for n in names])
        cur.update(zip(e.names, (float(v) for v in e.values)))
        if not stages or stages[-1][1] != e.stage:
            stages.append([len(rows), e.stage])
        rows.append([round(cur[n], PLAN_DIGITS) for n in names])
    return {"names": names, "dt": dt, "q": rows, "stages": stages, "start": dict(start)}


# --- actions ----------------------------------------------------------------------------------------------------
def run_action(spec: RunSpec, manifest, args: Dict[str, str], emit: Emit, scene_only: bool,
               data: Optional[str] = None) -> Dict[str, Any]:
    from roplay.factory.episodes.check import item_poses
    from roplay.factory.episodes.teacher import task_words
    from roplay.factory.gate import truth_object
    from roplay.factory.planner.gate import SETTLE_S, outcome, setup_for, why_not
    from roplay.factory.planner.skill import PlannerParams
    from roplay.factory.planner.tasks import task as task_named
    from roplay.factory.tables import DEFAULT_TABLES, TABLE_KINDS, table_kind, tables_for, task_items
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene
    from roplay.skills.registry import SkillRegistry, is_stop
    from roplay.storage.schemas import Receipt

    t = task_named(PlannerParams.model_validate(manifest.params).task)
    kinds = list(manifest.needs.items) or None
    if spec.scene == DETECTED:  # what the robot perceived, from where it stood when it looked (else the demo crouch)
        meas0, look_joints = catalog.load_look(data, spec.look)
        crouch, _ = table_kind(DEFAULT_TABLES).stance()
        start = {**(crouch or {}), **(look_joints or {})}
        meas = with_obstacles(meas0, spec)
        items = [i.name for i in meas.items if not kinds or i.kind in kinds]
    elif spec.scene in TABLE_KINDS:
        meas0, start, _ = tables_for(spec.seed, spec.scene, kinds)
        meas = with_obstacles(meas0, spec)
        items = task_items(meas, spec.scene, kinds)
    else:
        raise BenchError(f"no table kind {spec.scene!r} (tables: {', '.join(TABLE_KINDS)}, {DETECTED})")
    if not items:
        raise BenchError(f"the {spec.scene} table of seed {spec.seed} has no item this skill is for")
    item = spec.item or items[0]
    if item not in [i.name for i in meas.items]:
        raise BenchError(f"no item {item!r} on this table (items: {', '.join(i.name for i in meas.items)})")
    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
    bodies, movable = scene_bodies(r)
    emit(scene_line(r, bodies, {"table": spec.scene, "look": spec.look, "seed": spec.seed, "item": item,
                                "task_items": items}))
    if scene_only:
        return {"mode": "scene"}
    world0 = item_poses(r)
    it = meas.item(item)
    objects: Dict[str, Any] = {}
    call = dict(args)
    for a in manifest.args:
        if a.kind == "item":
            call[a.name], objects[a.name] = item, truth_object(r, next(i for i in r.scene.items if i.name == item))
        elif a.kind in ("place", "where"):
            call[a.name] = "bin"
        else:
            call[a.name] = task_words(it.kind)
    doing = types.SimpleNamespace(activity="")
    rec = Recorder(r, movable, emit, lambda: doing.activity).attach()

    def say(s: str) -> None:  # the skill's stage; said at once (the planner rehearses for minutes before a frame moves)
        if s != doing.activity:
            doing.activity = s
            emit({"t": "progress", "sim_s": round(r.now() - rec.t0, 2), "doing": s})
    reg = SkillRegistry()
    reg.register(manifest)
    setup = setup_for(manifest, t, SETTLE_S)
    safety, prep = None, None
    t_wall = time.perf_counter()
    try:
        if setup is not None:
            prep = setup(r, objects, call, meas, world0, say)
        if prep is not None and not prep["ok"]:
            rc = Receipt(tool=manifest.name, args=call, status="refused", say=f"Not set up: {prep['label']}"[:300])
        else:
            rc = reg.run(manifest.name, r, objects, call, doing=say, scene=meas, holding=(prep or {}).get("holding"))
    except Exception as e:  # noqa: BLE001 -- the twin's safety check (SafetyViolation) goes up through the registry
        if not is_stop(e):
            raise
        safety = f"{type(e).__name__}: {e}"[:300]
        rc = Receipt(tool=manifest.name, args=call, status="failed", stage="safety", say=f"The twin's safety check stopped "
                                                                                       f"{manifest.name}: {e}"[:300])
    run_wall = time.perf_counter() - t_wall
    say("settling")
    r._step(int(round(SETTLE_S / r.m.opt.timestep)))
    rec.detach()
    judge = t.check(r, item, world0)
    data = rc.data or {}
    mon = data.get("monitor") or {}
    if safety is None and rc.stage == "monitor":
        safety = f"monitor: {mon.get('refused') or rc.say}"[:300]
    res = {"ok": bool(judge["ok"]), "setup": prep, "receipt": {"status": rc.status, "say": rc.say},
           "safety_refusal": safety, "monitor": mon, "label": judge.get("why") or rc.say}
    out = outcome(res)
    note = data.get("rehearsal") or {}
    verdict = PASS if out == "success" else REFUSED if out in ("refusal", "not set up") else FAIL
    return {"mode": "run", "kind": catalog.ACTION, "verdict": verdict, "ran": out == "success",
            "outcome": out, "why_not": None if out == "success" else why_not(res, rc.model_dump()),
            "status": rc.status, "stage": rc.stage, "say": rc.say[:400], "item": item, "task": t.name,
            "judge": {k: v for k, v in judge.items() if isinstance(v, (str, int, float, bool, type(None), list))},
            "rehearsal": {k: note.get(k) for k in ("ok", "label", "grip", "why", "t_sim_s", "wall_s") if k in note},
            "tries": len(note.get("tries") or []), "cause": data.get("cause"), "stand": data.get("stand"),
            "setup": None if prep is None else {k: prep.get(k) for k in ("ok", "task", "label")},
            "safety": safety, "guard": mon, "args": dict(call),
            "times": {"played_s": data.get("played_s")},
            "timing": {"class": "near", "robot_caps": True,
                       "note": "the planner times its own path under the robot's own caps: no class or time scale"},
            "sim_s": round(r.now() - rec.t0, 2), "wall_s": round(run_wall, 1), "frames": rec.n}


# --- one run ------------------------------------------------------------------------------------------------------
def gesture_args(values: Mapping[str, float]) -> Dict[str, str]:
    """A gesture's call arguments for these parameter values: the one `params` argument, a JSON object
    (roplay.factory.gesture.skill.PARAMS_ARG; the skill reads its values there and nowhere else). None declared: none."""
    from roplay.factory.gesture.skill import PARAMS_ARG

    return {PARAMS_ARG: json.dumps({k: float(v) for k, v in values.items()}, sort_keys=True)} if values else {}



def run(spec: RunSpec, emit: Emit, scene_only: bool = False, data: Optional[str] = None) -> Dict[str, Any]:
    """One run (module doc); emits its key, the scene and the frames, returns the result. data: the console's data
    folder (its eyes looks: the detected scene)."""
    row, manifest, _ = catalog.find(spec.skill)
    if not row["runnable"]:
        raise BenchError(row.get("why_not") or f"{spec.skill} is not runnable on the bench")
    declared = {k: ParamSpec.model_validate(v) for k, v in row["params"].items()}
    values, problems = param_values(declared, spec.params)
    if problems:
        raise BenchError("parameters: " + "; ".join(problems))
    emit({"t": "key", "key": run_key(spec, row["digest"]), "file": row["file"], "digest": row["digest"]})
    fn = run_gesture if row["kind"] == catalog.GESTURE else run_action
    # (a gesture reads its declared parameters from one JSON argument, `params`; values for names its manifest does
    # not declare to the skill itself -- a declaration kept elsewhere in its params -- go as plain arguments)
    own = (manifest.params or {}).get("params") if row["kind"] == catalog.GESTURE else None
    args = gesture_args({k: v for k, v in values.items() if k in own}) if own else as_args(values)
    out = fn(spec, manifest, args, emit, scene_only, data)
    return {**out, "skill": spec.skill, "name": row["name"], "version": row.get("version"), "params": values,
            "real_ok": row["real_ok"]}


MODES = ("skills", "skill", "tape", "scene", "run")  # the request's "mode" (module doc)


def answer(req: Mapping[str, Any], emit: Emit) -> Dict[str, Any]:
    """One request: the catalog (skills: every registry row, the one list of skills (entries.py), the scenes and
    starts, the speed slider's scale; skill: one skill's detail; tape: a gesture's stored tape as frames), a scene
    without a run, or a run."""
    mode = req.get("mode")
    if mode == "skills":
        from roplay.factory.bench.entries import entries

        rows = catalog.skills()
        return {"skills": rows, "entries": entries(rows), "scenes": catalog.scenes(req.get("data")),
                "speed": catalog.speed_scale()}
    if mode == "tape":
        return {"tape": catalog.tape(str(req.get("id") or ""))}
    if mode == "skill":
        return {"skill": catalog.skill_detail(str(req.get("id") or ""))}
    if mode not in MODES:
        raise BenchError(f"mode is one of {', '.join(MODES)}")
    return run(RunSpec.model_validate(req.get("spec") or {}), emit, scene_only=mode == "scene", data=req.get("data"))


def main() -> int:
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "0")  # one process: the console runs one bench run at a time
    out = sys.stdout

    def emit(msg: Dict[str, Any]) -> None:
        out.write(json.dumps(msg, separators=(",", ":"), default=_plain) + "\n")
        out.flush()

    # (anything a library prints goes to stderr: stdout carries only the JSON lines)
    sys.stdout = sys.stderr
    try:
        emit({"t": "result", **answer(json.loads(sys.stdin.read() or "{}"), emit)})
        return 0
    except (BenchError, catalog.UnknownSkill, ValueError) as e:
        emit({"t": "error", "why": str(e).strip("'\"")[:600]})
        return 2
    except Exception as e:  # noqa: BLE001 -- the page shows what broke
        emit({"t": "error", "why": f"{type(e).__name__}: {e}"[:600]})
        raise


def _plain(x: Any) -> Any:
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return str(x)


if __name__ == "__main__":
    sys.exit(main())
