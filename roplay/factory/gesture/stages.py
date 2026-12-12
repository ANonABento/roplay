"""The gesture route's stages: a person's motion in, a registered scripted skill out. No items, no contact.

| slot | stage | what it does |
|---|---|---|
| evidence | `PoseEvidence` | reads the pose source (video / mocap / a saved track: one door, roplay.factory.gesture.track.source), smooths and trims it, says what moves and what a robot cannot keep |
| sim_build | `GestureWorlds` | builds the scenes the gesture is judged and characterised in (roplay.factory.gesture.worlds: the empty one, then the obstacle scenes) from every start pose and checks they stand clear |
| teacher | `RetargetTeacher` | the person is the teacher: their motion retargeted to the robot's joints (roplay.factory.gesture.retarget), nothing trained |
| student | `GestureSkillStage` | one time scale under the robot's caps, the tape, the manifest (roplay.factory.gesture.skill) |
| gate | `roplay.factory.gesture.gate:GestureGate` | replays through the registry and its guard; absolute bars |
| register | `roplay.factory.planner.stages:RegisterSkill` | the planner route's, unchanged |

    stage_options:
      evidence:  source {kind: asf_amc | video | track, ...}, start_s / end_s (cut the clip; default: the part
                 where the upper body moves), rest_s (when the person stands at rest; default: found);
                 or {kind: vendor_joints, path: <file or name>}: a joint trajectory already in the robot's joints
                 (the robot maker's own gestures, roplay.factory.gesture.vendor): its columns mapped to our joints and
                 checked against our ranges, nothing retargeted (the teacher passes it on as it is), played at its
                 own recorded timing (no parameters to adapt; the student re-times it down only where the speed
                 class's caps are lower, and the manifest's time_scale says by how much)
      sim_build: worlds (default: every scene of roplay.factory.gesture.worlds), seed
      teacher:   parts (move only these of torso, head, l_arm, r_arm; default: those that move), hold_s
      student:   speed (the speed class the tape is timed under, roplay.factory.gesture.speeds: near (default),
                 transit / approach / contact (the profile's classes) or vendor; above near: TWIN ONLY),
                 name (the skill's; default the task id), summary (what the decider reads; default the request),
                 min_scale (the smallest share of itself the skill may shrink to in a tight space),
                 span (the part of the tape the skill plays, roplay.factory.gesture.skill: main (default) the
                 gesture's main phase only, its cycles or its one stroke, with the skill's own ways in and out;
                 clip all of the person's clip between the two holds, for a gesture whose own lead-in and lead-out
                 belong to it)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np

from roplay.factory.gesture import worlds as W
from roplay.factory.stage import Stage, StageResult

ROUTE = frozenset({"gesture"})
TRACK, EVIDENCE, WORLDS_FILE = "track.npz", "evidence.json", "worlds.json"
JOINT_TRACK = "joints.npz"  # a joint-trajectory source's evidence: the moving joints' rows, names, rate
REF_ROWS = 5  # a joint trajectory's own reference and clearance walk: every this-many rows (20 Hz at 100 Hz: TAPE_HZ)
RETARGET, REFERENCE, RETARGET_REPORT = "retarget.npz", "reference.npz", "retarget.json"
MANIFEST, TAPE_REPORT = "manifest.yaml", "tape.json"
AS_RECORDED_NOTE = ("gesture skill: nothing was trained or retargeted; a joint trajectory already in the robot's joints "
                    "(its origin in params.origin), played as a tape at its own timing, slower only where the caps need it")
# s on the source's clock, at least: the hold at either end in which the robot goes between its neutral pose and the
# person's first / last pose (made longer when that move would be the fastest thing in the track: retarget_held)
HOLD_S = 0.5
PARTS = ("torso", "head", "l_arm", "r_arm")


class PoseEvidence(Stage):
    """Evidence slot: the pose track of the clip, smoothed and trimmed, and what it shows (module doc)."""

    name = "evidence"
    needs = ("intake",)
    routes = ROUTE
    version = "1"

    def extra_inputs(self, job) -> Dict[str, Any]:
        from roplay.factory.gesture import vendor
        from roplay.factory.gesture.track import source

        spec = job.options(self.name).get("source") or {}
        try:
            if spec.get("kind") == vendor.SOURCE_KIND:
                return {"source": vendor.describe(spec)}
            return {"source": source(spec).describe()}
        except Exception as e:  # noqa: BLE001 -- run() reports it
            return {"source_error": f"{type(e).__name__}: {e}"}

    def run(self, job) -> StageResult:
        from roplay.factory.gesture.body import MIN_FRAMES, active_span, arms_seen, body_motion, smooth
        from roplay.factory.gesture.track import HEAD_POINTS, KNUCKLES, SIDES, save_track, source

        from roplay.factory.gesture import vendor

        o = job.options(self.name)
        if (o.get("source") or {}).get("kind") == vendor.SOURCE_KIND:
            return self.joint_source(job, o["source"])
        if not o.get("source"):
            return StageResult(verdict="fail", reason=(
                "no pose source: set stage_options.evidence.source, e.g. {\"kind\": \"video\", \"path\": \"clip.mp4\"} "
                "or {\"kind\": \"asf_amc\", \"asf\": ..., \"amc\": ...}"))
        try:
            raw = source(o["source"]).read()
        except (OSError, ValueError, RuntimeError) as e:
            return StageResult(verdict="fail", reason=f"the pose source could not be read: {e}"[:400])
        if miss := raw.missing():
            return StageResult(verdict="fail", reason=(
                f"the clip does not show the person's {', '.join(miss)}: film at least the shoulders and the chest, "
                f"facing the camera (the arms too for a gesture of the arms)"))
        if not raw.licence:
            return StageResult(verdict="fail", reason="the pose source has no licence stated (source.licence): say "
                                                      "whose clip it is (e.g. \"own recording\")")
        sm = smooth(raw)
        auto = active_span(sm)
        a = float(o["start_s"]) if o.get("start_s") is not None else auto[0]
        b = float(o["end_s"]) if o.get("end_s") is not None else auto[1]
        tr = sm.cut(a, b)
        if len(tr) < MIN_FRAMES:
            return StageResult(verdict="fail", reason=f"the cut {a:.2f}-{b:.2f} s leaves {len(tr)} frames: too short")
        rest = None if o.get("rest_s") is None else int(round((float(o["rest_s"]) - a) * tr.fps))
        mo = body_motion(tr, None if rest is None else int(np.clip(rest, 0, len(tr) - 1)))
        d = job.stage_dir(self.name)
        save_track(tr, d / TRACK)
        ev = {"source": raw.source, "licence": raw.licence, "meta": raw.meta, "source_fps": raw.fps,
              "source_s": round(raw.duration_s, 2), "cut_s": [a, b], "cut_by": "the job" if o.get("start_s") is not None
              or o.get("end_s") is not None else "where the upper body moves", "frames": len(tr), "fps": tr.fps,
              "moves": mo.uses, "ranges": mo.ranges, "rest_s": mo.lost.get("rest_s"),
              "has": {"head": all(tr.has(n) for n in HEAD_POINTS), "arms": arms_seen(tr),
                      "hands": {s: tr.has(*(f"{s}_{k}" for k in KNUCKLES)) for s in SIDES}},
              "robot_cannot_keep": mo.lost}
        (d / EVIDENCE).write_text(json.dumps(ev, indent=1, default=str))
        if not mo.uses:
            return StageResult(verdict="fail", files=[TRACK, EVIDENCE], outputs={"moves": []}, reason=(
                f"nothing in the clip moves enough to be a gesture (ranges: {mo.ranges})"))
        return StageResult(
            verdict="pass", files=[TRACK, EVIDENCE],
            reason=f"{raw.source}: {tr.duration_s:.1f} s of {raw.duration_s:.1f} s kept ({ev['cut_by']}); moves: "
                   f"{', '.join(mo.uses)}; licence: {raw.licence}"[:600],
            outputs={"track": TRACK, "evidence": EVIDENCE, "moves": mo.uses, "ranges": mo.ranges, "source": raw.source,
                     "licence": raw.licence, "duration_s": round(tr.duration_s, 2), "lost": mo.lost})

    def joint_source(self, job, spec) -> StageResult:
        """A joint trajectory already in the robot's joints (module doc): read onto our joint names, the joints that
        move kept, every row checked against what the guard accepts."""
        from roplay.embodiment.profile import load_profile
        from roplay.factory.gesture import vendor
        from roplay.factory.planner.skill import PROFILE

        P = load_profile(PROFILE)
        cfg = vendor.load_config()
        if not spec.get("path"):
            return StageResult(verdict="fail", reason=f"a {vendor.SOURCE_KIND} source names its file (path)")
        try:
            traj = vendor.read(vendor.resolve(str(spec["path"]), cfg), P, cfg)
        except (OSError, ValueError, UnicodeDecodeError) as e:
            return StageResult(verdict="fail", reason=f"the joint trajectory could not be read: {e}"[:400])
        moving = traj.moving(float(cfg["moving_rad"]))
        if not moving:
            return StageResult(verdict="fail", reason=f"{traj.name}: no joint moves more than {cfg['moving_rad']} rad")
        if bad := vendor.range_problems(traj, P, moving):
            return StageResult(verdict="fail", reason=(f"{traj.name} leaves what the guard accepts: " + "; ".join(bad))[:600])
        cols = [traj.names.index(j) for j in moving]
        parts = vendor.gesture_parts(moving, P)
        d = job.stage_dir(self.name)
        np.savez_compressed(d / JOINT_TRACK, Q=traj.Q[:, cols], names=np.array(moving), fps=np.array(traj.fps))
        prov = traj.provenance(cfg)
        label = f"{traj.name} ({prov['thor']}, {traj.robot_type}, dt {traj.dt:g} s)"
        lost = {"dropped_blocks": list(traj.dropped)} if traj.dropped else {}
        ev = {"source": label, "licence": cfg["licence"], "provenance": prov, "frames": len(traj.Q), "fps": traj.fps,
              "moves": parts, "joints": moving, "held": [j for j in traj.names if j not in moving],
              "robot_cannot_keep": lost}
        (d / EVIDENCE).write_text(json.dumps(ev, indent=1, default=str))
        return StageResult(
            verdict="pass", files=[JOINT_TRACK, EVIDENCE],
            reason=(f"{label}: {traj.duration_s:.1f} s, {len(moving)} joints move ({', '.join(parts)}), inside the guard's "
                    f"ranges; licence: {cfg['licence']}")[:600],
            outputs={"joint_track": JOINT_TRACK, "evidence": EVIDENCE, "moves": parts, "source": label,
                     "licence": cfg["licence"], "duration_s": round(traj.duration_s, 2), "lost": lost, "provenance": prov})


class GestureWorlds(Stage):
    """Sim-build slot: the twins the gesture will be replayed in, built once here and checked (module doc)."""

    name = "sim_build"
    needs = ("intake",)
    routes = ROUTE
    version = "1"

    def run(self, job) -> StageResult:
        o = job.options(self.name)
        worlds = [str(x) for x in o.get("worlds", W.DEFAULT_WORLDS)]
        seed = int(o.get("seed", 0))
        if bad := [w for w in worlds if w not in W.WORLDS]:
            return StageResult(verdict="fail", reason=f"unknown gesture worlds {bad} (worlds: {', '.join(W.WORLDS)})")
        if not any(not W.WORLDS[w].constrained for w in worlds):
            return StageResult(verdict="fail", reason=f"a gesture is judged in an empty scene first (asked: {worlds}; "
                                                      f"empty: {', '.join(W.GENERATION_WORLDS)})")
        rows, bad = [], []
        for world, start in W.cases(worlds):
            r = W.build(world, start, seed)
            bumps = r.bumps()
            rows.append({"world": world, "start": start, "bumps": bumps, "faults": list(r.faults),
                         "obstacles": [o_.name for o_ in r.scene.obstacles]})
            if bumps or r.faults:
                bad.append(f"{world}/{start}: {(bumps or r.faults)[0]}")
        out = {"worlds": worlds, "seed": seed, "neutral": W.neutral_pose(), "retarget_world": W.RETARGET_WORLD,
               "cases": rows, "about": {w: W.WORLDS[w].summary for w in worlds},
               "starts": {s: W.STARTS[s].summary for s in sorted({s for _, s in W.cases(worlds)})}}
        (job.stage_dir(self.name) / WORLDS_FILE).write_text(json.dumps(out, indent=1))
        if bad:
            return StageResult(verdict="fail", files=[WORLDS_FILE], reason="a twin does not stand clear at rest: " + "; ".join(bad))
        return StageResult(verdict="pass", files=[WORLDS_FILE], outputs={"worlds": worlds, "seed": seed, "scene": WORLDS_FILE},
                           reason=f"{len(rows)} twins built and clear at rest: " + ", ".join(f"{w}/{s}" for w, s in W.cases(worlds)))


class RetargetTeacher(Stage):
    """Teacher slot: the person's motion on the robot's joints (module doc). Nothing is trained."""

    name = "teacher"
    needs = ("evidence", "sim_build")
    routes = ROUTE
    version = "2"  # round 3: the palm followed (hand frames as data), the hand straight at rest, phases

    def run(self, job) -> StageResult:
        from roplay.factory.gesture.body import body_motion
        from roplay.factory.gesture.modular import hold_frames
        from roplay.factory.gesture.phases import find_phases
        from roplay.factory.gesture.retarget import Retargeter, retarget_held
        from roplay.factory.gesture.timing import reference
        from roplay.factory.gesture.track import load_track

        o = job.options(self.name)
        ev = job.result("evidence").outputs
        sb = job.result("sim_build").outputs
        if ev.get("joint_track"):
            return self.as_recorded(job, ev, sb)
        tr = load_track(job.stage_dir("evidence", create=False) / ev["track"])
        rest_s = ev["lost"].get("rest_s")
        rest = None if rest_s is None else int(round(float(rest_s) * tr.fps))
        mo = body_motion(tr, rest)
        parts: List[str] = list(o["parts"]) if o.get("parts") else list(mo.uses)
        if bad := [p for p in parts if p not in PARTS]:
            return StageResult(verdict="fail", reason=f"unknown parts {bad} (parts: {', '.join(PARTS)})")
        if gone := [p for p in parts if p.endswith("_arm") and p[0] not in mo.arms]:
            return StageResult(verdict="fail", reason=f"{', '.join(gone)} asked for but the clip does not show that arm")
        if "head" in parts and mo.head is None:
            return StageResult(verdict="fail", reason="the head is asked for but the clip does not show the nose and both ears")
        if not parts:
            return StageResult(verdict="fail", reason="no part of the body to move")
        neutral = W.neutral_pose()
        rt = Retargeter(W.build(W.RETARGET_WORLD, W.REFERENCE, int(sb.get("seed", 0))), neutral, palm=bool(o.get("palm", True)))
        res, rep, env, padded, hold_s = retarget_held(rt, mo, parts, float(o.get("hold_s", HOLD_S)))
        n_pad = (len(padded) - len(mo)) // 2
        # where the motion repeats (roplay.factory.gesture.phases), on the joints the robot plays
        phases = find_phases(res.Q, res.fps, hold_frames(env))
        d = job.stage_dir(self.name)
        np.savez_compressed(d / RETARGET, Q=res.Q, names=np.array(res.names), fps=np.array(res.fps), env=env)
        np.savez_compressed(d / REFERENCE, **reference(padded, env, (mo.lost.get("rest_s") or 0.0) * mo.fps + n_pad))
        report = {**res.report, "part_joints": res.part_joints, "not_moved": [p for p in PARTS if p not in res.parts],
                  "robot_cannot_keep": mo.lost, "hold_s": round(hold_s, 2), "phases": phases.to_json(),
                  "hand_rest_bend_deg": {s: a.rest_bend_deg for s, a in mo.arms.items() if f"{s}_arm" in res.parts},
                  "peak_joint_speed_rad_s_on_source_clock": round(float(np.abs(np.diff(res.Q, axis=0)).max() * res.fps), 2)
                  if len(res.Q) > 1 else 0.0}
        (d / RETARGET_REPORT).write_text(json.dumps(report, indent=1, default=str))
        files = [RETARGET, REFERENCE, RETARGET_REPORT]
        # (a track that is not clear of the robot itself at full size is still handed on: the gate's generation part
        # judges every gesture, and there the skill will make it smaller, which fails "ran whole" with the reason)
        tight = ""
        if not rep["ok"]:
            v = rep["violations"][0]
            tight = (f"; NOT clear of the robot itself at full size: {v['pair']} {v['dist_m'] * 1e3:.0f} mm apart "
                     f"({v['need_m'] * 1e3:.0f} needed)")
        ik = "; ".join(f"{k} wrist off {v['wrist_err_mm']['median']} mm (median)" for k, v in res.report["ik"].items()
                       if isinstance(v, dict))
        amp = res.report["amplitude"]
        cut = ", ".join(f"{k} at {v:.0%}" for k, v in amp.items() if v < 1.0)
        return StageResult(
            verdict="pass", files=files,
            reason=(f"retargeted {', '.join(res.parts)} ({len(res.names)} joints, {res.duration_s:.1f} s on the source's "
                    f"clock); {phases.why}" + (f"; {ik}" if ik else "") + (f"; made smaller to clear the robot itself: {cut}" if cut else "")
                    + tight)[:600],
            outputs={"retarget": RETARGET, "reference": REFERENCE, "report": RETARGET_REPORT, "parts": res.parts,
                     "phases": phases.to_json(), "hold_s": round(hold_s, 3), "clear_at_full_size": bool(rep["ok"]),
                     "joints": res.names, "amplitude": amp, "range_fit": res.report["range_fit"], "trained": False})

    def as_recorded(self, job, ev, sb) -> StageResult:
        """A joint-trajectory source (module doc): nothing retargeted. Its rows are the tape's key frames as they are
        (one stroke, its own timing), and the reference the gate measures fidelity against is the trajectory itself on
        the robot's body (roplay.factory.gesture.timing.robot_series, from its first row)."""
        from roplay.embodiment.profile import load_profile
        from roplay.factory.gesture.phases import Phases
        from roplay.factory.gesture.retarget import RobotBody, clearance_walk
        from roplay.factory.gesture.timing import robot_series
        from roplay.factory.planner.skill import PROFILE

        with np.load(job.stage_dir("evidence", create=False) / ev["joint_track"], allow_pickle=False) as z:
            Q, names, fps = z["Q"], [str(x) for x in z["names"]], float(z["fps"])
        parts = list(ev["moves"])
        twin = W.build(W.RETARGET_WORLD, W.REFERENCE, int(sb.get("seed", 0)))
        rest = {j: float(q) for j, q in zip(names, Q[0])}
        body = RobotBody(load_profile(PROFILE), twin.m, np.array(twin.d.qpos))
        series = robot_series(body, names, Q, rest, parts)
        n = len(Q)
        ref: Dict[str, Any] = {"env": np.ones(n), "fps": np.array(fps), "rest": np.array(0)}
        for p in parts:
            ref[p] = series[p]
            if p.endswith("_arm"):
                ref[f"{p}_w"] = np.ones(n)
        rep = clearance_walk(twin, names, Q[::REF_ROWS], start=rest)
        phases = Phases(n, fps, None, 0.0, why="a joint trajectory played as recorded: one stroke at its own timing")
        d = job.stage_dir(self.name)
        np.savez_compressed(d / RETARGET, Q=Q, names=np.array(names), fps=np.array(fps), env=np.ones(n))
        np.savez_compressed(d / REFERENCE, **ref)
        report = {"as_recorded": True, "joints": names, "parts": parts, "phases": phases.to_json(),
                  "clearance": {k: rep[k] for k in ("ok", "n_violations") if k in rep}}
        (d / RETARGET_REPORT).write_text(json.dumps(report, indent=1, default=str))
        tight = "" if rep["ok"] else f"; NOT clear of the robot itself as recorded: {rep['violations'][0]['pair']}"
        return StageResult(
            verdict="pass", files=[RETARGET, REFERENCE, RETARGET_REPORT],
            reason=(f"as recorded: {len(names)} joints ({', '.join(parts)}), {(n - 1) / fps:.1f} s; nothing retargeted"
                    + tight)[:600],
            outputs={"retarget": RETARGET, "reference": REFERENCE, "report": RETARGET_REPORT, "parts": parts,
                     "phases": phases.to_json(), "hold_s": 0.0, "clear_at_full_size": bool(rep["ok"]), "joints": names,
                     "amplitude": {}, "range_fit": {}, "trained": False, "adapt": False})


class GestureSkillStage(Stage):
    """Student slot: no training. The retargeted key frames become a tape under the robot's caps and a manifest."""

    name = "student"
    needs = ("evidence", "teacher")
    routes = ROUTE
    # round 3: phases, parameters (the console's contract), one clock per phase, twin track limits; 3 (12-12): the
    # played span (main: the main phase only)
    version = "3"

    def run(self, job) -> StageResult:
        from roplay.embodiment.profile import load_profile
        from roplay.factory.gesture import modular as M
        from roplay.factory.gesture import speeds
        from roplay.factory.gesture.phases import Phases
        from roplay.factory.gesture.retarget import RobotBody, mirror_map
        from roplay.factory.gesture.skill import (ENTRY, MIN_SCALE, MIRROR_PART, SIDE_PARAM, SPAN_MAIN, SPANS,
                                                  GestureParams, gesture_manifest, motion_record, played_span)
        from roplay.factory.gesture.timing import build_tape, check_caps, joint_jerk, motion_measures, robot_series, servo_samples
        from roplay.factory.planner.skill import PROFILE
        from roplay.factory.planner.stages import code_commit, write_manifest
        from roplay.robot.speed_cap import LinkSpeed
        from roplay.skills.manifest import ManifestError
        from roplay.skills.registry import SkillRegistry
        from roplay.vid2sim.regress import code_state

        o = job.options(self.name)
        ev, te = job.result("evidence").outputs, job.result("teacher").outputs
        name = str(o.get("name", job.spec.task_id))
        with np.load(job.stage_dir("teacher", create=False) / te["retarget"], allow_pickle=False) as z:
            Q, names, fps, env = z["Q"], [str(x) for x in z["names"]], float(z["fps"]), z["env"]
        with np.load(job.stage_dir("teacher", create=False) / te["reference"], allow_pickle=False) as z:
            ref = {k: z[k] for k in z.files}
        P = load_profile(PROFILE)
        # the tape's reference pose: its own first row (a retargeted track starts at the retarget's neutral pose; a
        # joint trajectory where it was recorded), the joints it does not move at the retarget's
        neutral = {**W.neutral_pose(), **{j: float(q) for j, q in zip(names, Q[0])}}
        twin = W.build(W.RETARGET_WORLD, W.REFERENCE)
        qpos = np.array(twin.d.qpos)
        ls = LinkSpeed.for_profile(twin.m, P)  # (the one measure the robot's checks use: speed_cap.LinkSpeed)
        klass = str(o.get("speed", speeds.NEAR))
        span = str(o.get("span", SPAN_MAIN))
        if span not in SPANS:
            return StageResult(verdict="fail", reason=f"no gesture skill written: span {span!r} is not one of {', '.join(SPANS)}")
        try:
            caps, where = speeds.caps(P, klass, names)
        except ValueError as e:
            return StageResult(verdict="fail", reason=f"no gesture skill written: {e}")
        # the twin's own ceilings (a joint whose damper eats its force), unless the job turns them off
        limits = speeds.track_limits(twin.m, names) if o.get("track_limit", True) else {}
        caps = speeds.with_track_limits(caps, names, limits)
        link_steps = lambda rows: ls.path_steps(names, rows, qpos)  # noqa: E731
        phases = Phases.from_json(te["phases"]) if te.get("phases") else Phases(len(Q), fps, None, 0.0)
        holds = M.hold_frames(env)
        # round 2's rule for comparison: the whole track at one time scale
        uniform = build_tape(names, Q, fps, caps, link_steps)
        if te.get("adapt", True):
            decl, how = M.adapt(names, Q, fps, phases, holds, caps, link_steps)
        else:  # (a trajectory as recorded: no person's size or pace to adapt, played at its own timing)
            decl, how = {}, {"rule": "as recorded: no parameters; each moment at its own timing, slower only where the "
                                     "caps need it", "phases": phases.to_json()}
        body = RobotBody(P, twin.m, qpos)
        mirror = None
        arms = [x for x in te["parts"] if x.endswith("_arm")]
        if len(arms) == 1:  # one arm: which arm is a parameter (the other one is the whole gesture mirrored)
            try:
                mirror = mirror_map(body, names)
            except ValueError as e:  # (an embodiment whose arms are not mirror images: no `side`)
                how["side"] = f"not offered: {e}"
            else:
                decl[SIDE_PARAM] = M.spec(0, 1, 0, 1, f"0 = {arms[0]} (as filmed), 1 = {MIRROR_PART[arms[0]]}",
                                          "which arm does it: 0 the one the person used, 1 the other (the whole "
                                          "gesture mirrored: the head's and torso's turns go the other way too)")
        values = M.defaults(decl)
        tape, comp = M.tape_for(names, Q, fps, phases, holds, values, caps, link_steps)
        S = servo_samples(tape.knots, tape.tape_hz, caps.dt)
        chk = check_caps(S, tape.knots[0], caps, link_steps)
        # the gesture itself on the tape: between the two holds (on the person's clock: the knots that show it)
        core = M.core_knots(tape, holds[0] / fps, holds[1] / fps)
        reached = {"class": klass, "slower_than_source": round(tape.time_scale, 3),
                   "joint_speed_rad_s": round(chk["top_speed_rad_s"], 4),
                   "joint_acc_rad_s2": round(chk["top_acc_rad_s2"], 3), "link_speed_m_s": round(chk["top_link_m_s"], 4),
                   "track_limit_rad_s": {j: round(v, 4) for j, v in limits.items()}}
        t = np.arange(1, len(S) + 1) * caps.dt
        plan = motion_measures(ref, robot_series(body, names, S[::5], {j: neutral[j] for j in names}, te["parts"]),
                               t[::5], tape.time_scale, te["parts"], tau=tape.source_time(t[::5]))
        try:
            m = gesture_manifest(name, tape, summary=str(o.get("summary", job.spec.request)), parts=te["parts"],
                                 neutral=neutral, job=job.id, source=ev["source"], licence=ev["licence"], lost=ev["lost"],
                                 measures=plan, min_scale=float(o.get("min_scale", MIN_SCALE)), version=code_state(),
                                 commit=code_commit(), speed=reached, core=core,
                                 max_joint_vel_rad_s=None if klass == speeds.NEAR else caps.cap,
                                 declared=decl, values=values, motion=motion_record(Q, fps, phases, holds, mirror),
                                 span=span, origin=ev.get("provenance"),
                                 note=None if te.get("adapt", True) else AS_RECORDED_NOTE)
            SkillRegistry().register(m)
        except (ValueError, ManifestError) as e:
            return StageResult(verdict="fail", reason=f"no gesture skill written: {e}"[:500])
        d = job.stage_dir(self.name)
        write_manifest(d / MANIFEST, m, f"Gesture skill written by factory job {job.id} (student slot, nothing trained). "
                                        f"Not registered until the gate passes.")
        phase_s = M.phase_times(tape)
        k_in, k_out = played_span(GestureParams.model_validate(m.params), len(tape.knots))
        played = {"span": span, "knots": [k_in, k_out], "s": round((k_out - k_in) / tape.tape_hz, 2)}
        report = {"skill": name, "duration_s": round(tape.duration_s, 2), "source_s": round(tape.source_s, 2),
                  "played": played,
                  "time_scale": round(tape.time_scale, 3), "binding": tape.binding, **tape.info,
                  "params": decl, "values": values, "adaptation": how, "phase_s": phase_s,
                  "tempo_reached": M.reached_tempo(tape), "phases": phases.to_json(),
                  "one_time_scale": {"duration_s": round(uniform.duration_s, 2), "time_scale": round(uniform.time_scale, 3),
                                     "binding": uniform.binding, "source_peak": uniform.info["source_peak"]},
                  "speed_class": where, "reached": reached,
                  "joint_jerk_rms_rad_s3": round(joint_jerk(S, caps.dt), 3), "plan_measures": plan,
                  "knots": len(tape.knots), "joints": names}
        (d / TAPE_REPORT).write_text(json.dumps(report, indent=1, default=str))
        shape = (f"{int(values['cycles'])} of the person's {phases.cycles} cycles" if phases.periodic else "one stroke")
        return StageResult(
            verdict="pass", files=[MANIFEST, TAPE_REPORT],
            reason=(f"no training: {name} is a tape of {len(names)} joints ({', '.join(te['parts'])}), {tape.duration_s:.1f} s "
                    f"on the robot ({shape}, amplitude {values.get('amplitude', 1.0):g}, the {', '.join(f'{k} {v:.1f} s' for k, v in phase_s.items())}); "
                    f"one time scale for all of it would take {uniform.duration_s:.1f} s; speed class {klass}; "
                    f"plays its {'main phase' if span == SPAN_MAIN else 'whole clip'}: {played['s']:.1f} s of the tape"),
            outputs={"manifest": MANIFEST, "skill": name, "entry": ENTRY, "kind": m.kind, "trained": False,
                     "duration_s": round(tape.duration_s, 2), "time_scale": round(tape.time_scale, 3),
                     "binding": tape.binding, "plan_measures": plan, "params": decl, "values": values,
                     "phase_s": phase_s, "tempo_reached": M.reached_tempo(tape),
                     "one_time_scale_s": round(uniform.duration_s, 2),
                     "speed": reached, "source_peak": uniform.info["source_peak"], "played": played,
                     "skill_version": m.version})
