"""Gestures through the factory's gesture route: make jobs from clips, run a set, render what was made.

    # one clip you filmed (upper body from the hips up, facing the camera), start to finish:
    python scripts/factory/gesture.py new my_wave "Wave hello." --video ~/roplay_data/gestures/clips/my_wave.mp4 \
        --licence "own recording" [--start 1.0 --end 4.5] [--parts r_arm head] [--registry DIR]
    python scripts/factory/job.py --root ~/roplay_data/gestures/jobs run my_wave
    python scripts/factory/gesture.py render my_wave

    # a mocap motion (ASF/AMC, e.g. CMU):
    python scripts/factory/gesture.py new bow "Bow." --asf 111.asf --amc 111_02.amc [--fps 120]

    # a set of them from a JSON list (scripts/factory/gesture_set_1209.json), one after the other, then a table:
    python scripts/factory/gesture.py run-set scripts/factory/gesture_set_1209.json [--only wave nod] [--force]
    python scripts/factory/gesture.py table

    # the same at another speed class (TWIN ONLY above near: roplay/factory/gesture/speeds.py), kept apart:
    python scripts/factory/gesture.py --speed transit run-set scripts/factory/gesture_set_1209.json
    python scripts/factory/gesture.py --speed transit table
    python scripts/factory/gesture.py --speed transit stop wave      # a reflex hold at the tape's fastest moment

    # what skills play (the bench's plan: way in, gesture, way out), side by side, at a joint speed or a speed class,
    # with the person:
    python scripts/factory/gesture.py --renders ~/roplay_data/gestures/renders_modular_core render-plan \
        gestures_modular/wave gestures_modular_core/wave [--at 1.5 | --class envelope] [--person] [--source] [--tag _vs]

    # the robot maker's own gestures (configs/gestures/vendor_gestures.yaml, local copy of the Thor's files) as library
    # entries, timed under the operator mode's vendor envelope (class envelope), gated in the twin like ours:
    python scripts/factory/gesture.py vendor-import [waveOneHand bow_v1 ...] [--force]
        # jobs ~/roplay_data/gestures/jobs_vendor_agibot, manifests ~/roplay_data/gestures/registry_vendor (real_ok false)
    # the same under the vendor's own limits only (class vendor_limits: no link limit, no 1.5 / 2.0 caps), kept apart:
    python scripts/factory/gesture.py --speed vendor_limits --root ~/roplay_data/gestures/jobs_vendor_full \
        --registry ~/roplay_data/gestures/registry_vendor_full vendor-import

With --speed X (not near) the defaults become jobs_X, registry_X and renders_X.
Jobs live under --root (default ~/roplay_data/gestures/jobs); skills are registered into --registry (default
~/roplay_data/gestures/registry; pass configs/skill_manifests to put one in the repo's registry). Renders go to
~/roplay_data/gestures/renders/<job>.png (a contact sheet: the person above, the twin below) and .mp4 (the twin
playing the tape on the robot's clock). Nothing here touches a robot.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DATA = Path.home() / "roplay_data" / "gestures"
ROUTE_REASON = "a non-contact body motion: taken from a person's motion and retargeted, nothing to train"
CHECK = ("replayed in the twin through the registry guard: no refusals, no contacts, caps held, back at neutral, "
         "the person's motion reproduced")
SHEET_FRAMES, SHEET_W, SHEET_H = 8, 320, 360
VIDEO_FPS, VIDEO_MAX_S = 10, 120.0
CAMERA = {"azimuth": 155.0, "elevation": -12.0, "distance": 3.0, "lookat": (0.1, 0.0, 1.0)}  # front, a little to one side
FFMPEG = Path.home() / "bin" / "ffmpeg"


def spec_of(e: dict, registry: str, speed: str = "near") -> dict:
    """A factory task spec from one entry: {task_id, request, source{...}, start_s?, end_s?, rest_s?, parts?}."""
    ev = {"source": e["source"], **{k: e[k] for k in ("start_s", "end_s", "rest_s") if e.get(k) is not None}}
    opts = {"evidence": ev, "register": {"registry": registry, "replace": True}}
    # (an entry's own teacher / student options: e.g. {"palm": false}, {"track_limit": false})
    teacher = {**dict(e.get("teacher") or {}), **({"parts": e["parts"]} if e.get("parts") else {})}
    student = {**dict(e.get("student") or {}), **({"speed": speed} if speed != "near" else {})}
    if teacher:
        opts["teacher"] = teacher
    if student:
        opts["student"] = student
    return {"task_id": e["task_id"], "request": e["request"], "items": [], "success_check": CHECK, "route": "gesture",
            "route_reason": ROUTE_REASON, "stage_options": opts, "notes": e.get("notes", "")}


VENDOR_ROOT, VENDOR_REGISTRY = DATA / "jobs_vendor_agibot", DATA / "registry_vendor"


def vendor_entry(file_name: str) -> dict:
    """A set entry for one of the robot maker's gesture files (roplay.factory.gesture.vendor): a joint-trajectory
    source, its library name, what the decider reads."""
    from roplay.factory.gesture.vendor import SOURCE_KIND, skill_name

    return {"task_id": skill_name(file_name), "request": f"AgiBot's own '{file_name}' gesture, as the robot's maker made it.",
            "source": {"kind": SOURCE_KIND, "path": file_name}}


def make_job(e: dict, root: Path, registry: str, fresh: bool = False, speed: str = "near"):
    import shutil

    from roplay.factory import TaskSpec, create_job, open_job

    d = root / e["task_id"]
    spec = TaskSpec.model_validate(spec_of(e, registry, speed))
    if d.exists() and fresh:
        shutil.rmtree(d)
    if d.exists():
        (d / "spec.json").write_text(spec.model_dump_json(indent=1))  # (an edited entry re-runs what it changes)
        return open_job(d)
    return create_job(spec, root=root, job_id=e["task_id"])


def row_of(job) -> dict:
    """One line of the results table from a job's stage results."""
    from roplay.factory import Runner

    st = Runner.for_job(job).status()
    res = {n: job.result(n) for n in ("evidence", "teacher", "student", "gate", "register")}
    out = {"gesture": job.spec.task_id, "state": st["state"], "stopped_at": st["stopped_at"], "reason": st["reason"][:300]}
    if res["evidence"]:
        o = res["evidence"].outputs
        out.update(source=o.get("source"), licence=o.get("licence"), source_s=o.get("duration_s"), lost=o.get("lost"))
    if res["teacher"]:
        o = res["teacher"].outputs
        out.update(parts=o.get("parts"), amplitude=o.get("amplitude"), range_fit=o.get("range_fit"))
    if res["student"]:
        o = res["student"].outputs
        out.update(duration_s=o.get("duration_s"), time_scale=o.get("time_scale"), binding=o.get("binding"),
                   what_if=o.get("what_if"), speed=o.get("speed"), source_peak=o.get("source_peak"),
                   params=o.get("params"), values=o.get("values"), phase_s=o.get("phase_s"),
                   tempo_reached=o.get("tempo_reached"), one_time_scale_s=o.get("one_time_scale_s"))
    if res["teacher"]:
        ph = res["teacher"].outputs.get("phases") or {}
        out.update(cycles_found=ph.get("cycles"), period_s=ph.get("period_s"), periodic=ph.get("periodic"))
    if res["gate"]:
        o = res["gate"].outputs
        out.update(gate=res["gate"].verdict, fidelity=o.get("fidelity"),
                   scales={w: [c["scale"] for c in cs] for w, cs in (o.get("adaptation") or {}).items()},
                   starts=o.get("starts"), gate_reason=res["gate"].reason[:400])
        rep = job.stage_dir("gate", create=False) / "report.json"
        if rep.is_file():
            cases = json.loads(rep.read_text())["cases"]
            m = next((c["measures"] for c in cases if c["measures"]), {})
            out["measures"] = m
            out["contacts"] = sum(len(c["contacts"]) + c["clearance_violations"] for c in cases)
            out["guard_top_speed_rad_s"] = max((c.get("top_speed_rad_s") or 0.0) for c in cases)
    out["registered"] = bool(res["register"] and res["register"].verdict == "pass")
    return out


def print_table(rows) -> None:
    for r in rows:
        fid = ", ".join(f"{k} {v:.2f}" for k, v in (r.get("fidelity") or {}).items()) or "-"
        sc = "; ".join(f"{w} {'/'.join('refused' if s is None else f'{s:.2f}' for s in v)}" for w, v in (r.get("scales") or {}).items()) or "-"
        print(f"{r['gesture']:<14} gate={r.get('gate', '-'):<5} registered={str(r['registered']):<5} "
              f"{r.get('source_s', '-')} s -> {r.get('duration_s', '-')} s (x{r.get('time_scale', '-')}, {r.get('binding', '-')}) "
              f"parts={','.join(r.get('parts') or [])} fidelity[{fid}] scale[{sc}] starts["
              + ", ".join(f"{k} {'ok' if v['ok'] else 'FAIL'} in {v.get('lead_in_s')} out {v.get('lead_out_s')} s"
                          for k, v in (r.get("starts") or {}).items()) + "]"
              + (f" reached[{sp.get('joint_speed_rad_s')} rad/s, {sp.get('joint_acc_rad_s2')} rad/s2, "
                 f"{sp.get('link_speed_m_s')} m/s]" if (sp := r.get("speed")) else "")
              + (f" values{r['values']} phases{r.get('phase_s')} (one time scale: {r.get('one_time_scale_s')} s)"
                 if r.get("values") else ""))
        if r.get("gate") != "pass":
            print(f"    {r.get('gate_reason') or r['reason']}")


# --- rendering --------------------------------------------------------------------------------------------------
def _stick(ax, joints: dict, k: int) -> None:
    """One frame of the person as a stick figure, seen from the front (their left on the picture's right)."""
    bones = [("l_sho", "r_sho"), ("l_hip", "r_hip"), ("l_sho", "l_elb"), ("l_elb", "l_wri"), ("r_sho", "r_elb"),
             ("r_elb", "r_wri"), ("l_sho", "l_hip"), ("r_sho", "r_hip"), ("l_ear", "nose"), ("r_ear", "nose"),
             ("l_wri", "l_index"), ("r_wri", "r_index"), ("l_hip", "l_knee"), ("r_hip", "r_knee")]
    for a, b in bones:
        if a in joints and b in joints:
            ax.plot([joints[a][k][1], joints[b][k][1]], [joints[a][k][2], joints[b][k][2]], "-", color="0.15", lw=2)
    ax.set_aspect("equal")
    ax.axis("off")


def stop_test(job, world: str = "open") -> dict:
    """A reflex hold at the fastest moment of a replay, in the twin with the measured arm response
    (SimRobot.use_measured_arm_response): how long and how far the arm runs on after the hold. The gesture is
    replayed once whole to find when its joints are fastest, then again in a fresh twin and held there."""
    import numpy as np

    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import speeds
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.planner.skill import PROFILE
    from roplay.factory.planner.stages import read_manifest
    from roplay.robot.speed_cap import SpeedGovernor
    from roplay.skills.registry import SkillRegistry

    m = read_manifest(job.stage_dir("student", create=False) / "manifest.yaml")
    p = GestureParams.model_validate(m.params)
    klass = str(p.speed.get("class", "near"))
    P = load_profile(PROFILE)
    names = list(p.joints)

    def twin():
        r = W.build(world, W.REFERENCE, 0, speeds.twin_profile(P, speeds.caps(P, klass, names)[0], klass))
        r.use_measured_arm_response()
        return r, [int(r.m.jnt_dofadr[r.m.joint(j).id]) for j in names], \
            [b for b in range(r.m.nbody) if r.m.body(b).name.startswith(("arm_", "gripper_", "head_", "body_"))]

    reg = SkillRegistry()
    reg.register(m)
    r, dofs, bodies = twin()
    fastest = {"v": 0.0, "t": 0.0}
    t0 = r.now()

    def look(_names, _q):
        v = float(np.abs(r.d.qvel[dofs]).max())
        if v > fastest["v"]:
            fastest.update(v=v, t=r.now() - t0)

    reg.run(m.name, r, {}, {}, scene=W.table_meas(world), watches=[look])
    r, dofs, bodies = twin()
    t0, seen = r.now(), {}

    def reflex(now):
        if now - t0 >= fastest["t"] and not seen:
            seen.update(v=float(np.abs(r.d.qvel[dofs]).max()), p=r.d.xpos[bodies].copy(), q=np.array(r.joint_positions(names)))
            return "stop test"
        return None

    r.reflex = reflex
    rc = reg.run(m.name, r, {}, {}, scene=W.table_meas(world))
    r.reflex = None
    r._step(int(round(1.0 / r.m.opt.timestep)))  # (to full rest)
    travel = float(np.linalg.norm(r.d.xpos[bodies] - seen["p"], axis=1).max()) if seen else None
    angle = float(np.abs(np.array(r.joint_positions(names)) - seen["q"]).max()) if seen else None
    stop = SpeedGovernor.from_profile(P).stop
    v = float(seen.get("v", 0.0))
    return {"gesture": m.name, "speed_class": klass, "held_at_s": round(fastest["t"], 2), "status": rc.status,
            "joint_speed_at_hold_rad_s": round(v, 3), "twin_settle_s": (rc.data or {}).get("settled_s"),
            "twin_worst_joint_travel_after_hold_rad": None if angle is None else round(angle, 4),
            "twin_worst_link_travel_after_hold_m": None if travel is None else round(travel, 4),
            "profile_stop_model_at_that_speed": {
                "stop_time_s": round(stop.stop_time_s(v), 3), "worst_joint_travel_rad": round(stop.stop_angle_rad(v), 3),
                "stop_distance_worst_link_m": round(stop.stop_distance_m(v), 3),
                "note": "roplay.robot.speed_cap.StopModel from the profile's speed_caps: lag 78 ms, then braking at the "
                        "lowest measured peak, or an even deceleration from stops measured at <= 0.25 rad/s, whichever "
                        "is longer; the worst link is every arm joint at that speed at once"}}


def render(job, out_dir: Path, video: bool = True) -> list:
    """The contact sheet (person above, twin below) and the twin's video for a job that has a manifest."""
    import mujoco
    import numpy as np
    from PIL import Image

    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.body import body_motion
    from roplay.factory.gesture.skill import GestureParams, clock_of
    from roplay.factory.gesture.timing import decode, servo_samples
    from roplay.factory.gesture.track import load_track
    from roplay.factory.planner.stages import read_manifest
    from roplay.sim import gl

    m = read_manifest(job.stage_dir("student", create=False) / "manifest.yaml")
    p = GestureParams.model_validate(m.params)
    knots = decode(p.knots)
    r = W.build("open")
    dt = 1.0 / r.profile.control.joint_servo_rate_hz
    S = servo_samples(knots, p.tape_hz, dt)
    adr = [int(r.m.jnt_qposadr[r.m.joint(j).id]) for j in p.joints]
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = CAMERA["azimuth"], CAMERA["elevation"], CAMERA["distance"]
    cam.lookat[:] = CAMERA["lookat"]
    ren = gl.renderer(r.m, SHEET_H, SHEET_W)

    def shot(row) -> np.ndarray:
        r.d.qpos[adr] = row
        mujoco.mj_kinematics(r.m, r.d)
        mujoco.mj_camlight(r.m, r.d)
        ren.update_scene(r.d, cam)
        return ren.render().copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    # the sheet: SHEET_FRAMES moments spread over the robot's tape between its two holds, and the person at the
    # moment of their clip each one shows (the tape's clock: a robot that plays two of eight cycles shows two)
    tr = load_track(job.stage_dir("evidence", create=False) / "track.npz")
    rest_s = job.result("evidence").outputs["lost"].get("rest_s")
    body_motion(tr, None if rest_s is None else int(round(rest_s * tr.fps)))  # (the track reads as the teacher read it)
    hold = json.loads((job.stage_dir("teacher", create=False) / "retarget.json").read_text()).get("hold_s", 0.5)
    clock = clock_of(p)
    k_in, k_out = p.core if len(p.core) == 2 else (0, len(knots) - 1)
    t_robot = np.linspace(k_in, k_out, SHEET_FRAMES) / p.tape_hz
    src = (np.interp(t_robot, np.arange(len(clock)) / p.tape_hz, clock) if clock is not None
           else t_robot / p.time_scale)
    taus = np.clip(src - hold, 0.0, tr.duration_s)  # (the person's clip time: the tape's source clock less the hold)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, SHEET_FRAMES, figsize=(SHEET_FRAMES * SHEET_W / 100, SHEET_H / 100), dpi=100)
    hip = 0.5 * (tr.joints["l_hip"] + tr.joints["r_hip"])
    J = {k: v - hip for k, v in tr.joints.items()}
    for ax, tau, tr_s in zip(axes, taus, t_robot):
        _stick(ax, J, int(round(tau * tr.fps)))
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(-0.6, 1.0)
        ax.set_title(f"person {tau:.2f} s / robot {tr_s:.1f} s", fontsize=8)
    fig.subplots_adjust(0, 0, 1, 0.92, 0.02, 0)
    fig.canvas.draw()
    top = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    frames = [shot(S[min(len(S) - 1, max(0, int(round(tr_s / dt)) - 1))]) for tr_s in t_robot]
    bottom = np.concatenate(frames, axis=1)
    top = np.asarray(Image.fromarray(top).resize((bottom.shape[1], SHEET_H)))
    sheet = out_dir / f"{job.id}.png"
    Image.fromarray(np.concatenate([top, bottom], axis=0)).save(sheet)
    made.append(sheet)
    if video and FFMPEG.is_file():
        step = max(1, int(round(1.0 / VIDEO_FPS / dt)))
        rows = S[::step][: int(VIDEO_MAX_S * VIDEO_FPS)]
        mp4 = out_dir / f"{job.id}.mp4"
        ff = subprocess.Popen([str(FFMPEG), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{SHEET_W}x{SHEET_H}", "-r", str(VIDEO_FPS), "-i", "-", "-pix_fmt", "yuv420p", str(mp4)],
                              stdin=subprocess.PIPE)
        for row in rows:
            ff.stdin.write(shot(row).tobytes())
        ff.stdin.close()
        if ff.wait() == 0:
            made.append(mp4)
    return made


# --- what a skill plays, rendered: the bench's plan (the ticks a robot player streams) ------------------------------
PANEL_BG = (24, 26, 31)  # the person's panel (the twin's own background is the renderer's)
TEXT = (235, 235, 235)
STAGE_WORDS = {"lead_in": "way in", "play": "gesture", "lead_out": "way out"}  # the skill's steps (skill.tape_events)
BONES = [("l_sho", "r_sho"), ("l_hip", "r_hip"), ("l_sho", "l_elb"), ("l_elb", "l_wri"), ("r_sho", "r_elb"),
         ("r_elb", "r_wri"), ("l_sho", "l_hip"), ("r_sho", "r_hip"), ("l_ear", "nose"), ("r_ear", "nose"),
         ("l_wri", "l_index"), ("r_wri", "r_index"), ("l_hip", "l_knee"), ("r_hip", "r_knee")]  # (as _stick)
PERSON_VIEW_M = (-0.9, 0.9, -0.6, 1.0)  # the person's panel: y left..right, z low..high, m from the hips (as the sheet)


def _job_of(manifest_job: str):
    """The factory job a manifest was made by, among the gesture data's job folders (None: not found)."""
    from roplay.factory import open_job

    for root in sorted(DATA.glob("jobs*")):
        if (root / manifest_job / "spec.json").is_file():
            return open_job(root / manifest_job)
    return None


def _person(job):
    """(the person's keypoints from the hips, the clip's fps, its length s, the hold s the tape's clock adds before it)."""
    from roplay.factory.gesture.body import body_motion
    from roplay.factory.gesture.track import load_track

    tr = load_track(job.stage_dir("evidence", create=False) / "track.npz")
    rest_s = job.result("evidence").outputs["lost"].get("rest_s")
    body_motion(tr, None if rest_s is None else int(round(rest_s * tr.fps)))
    hold = json.loads((job.stage_dir("teacher", create=False) / "retarget.json").read_text()).get("hold_s", 0.5)
    hip = 0.5 * (tr.joints["l_hip"] + tr.joints["r_hip"])
    return {k: v - hip for k, v in tr.joints.items()}, tr.fps, tr.duration_s, hold


def _draw_person(J: dict, k: int, title: str):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (SHEET_W, SHEET_H), PANEL_BG)
    d = ImageDraw.Draw(im)
    y0, y1, z0, z1 = PERSON_VIEW_M
    px = lambda p: ((p[1] - y0) / (y1 - y0) * SHEET_W, (z1 - p[2]) / (z1 - z0) * SHEET_H)  # noqa: E731 (front view)
    for a, b in BONES:
        if a in J and b in J:
            d.line([px(J[a][k]), px(J[b][k])], fill=TEXT, width=3)
    d.text((6, 6), title, fill=TEXT)
    return im


def render_plan(ids, out: Path, speed=None, start="reference", person=False, source=False, tag="",
                speed_class: str = "near") -> Path:
    """One video of what each skill (bench catalog ids, side by side, time-aligned from their start) plays from the
    start pose `start` in the empty space at joint speed `speed` (None: speed class `speed_class`): the exact plan
    the bench's twin run commands (roplay.factory.bench.run: way in, gesture, way out), each frame labelled with its
    step. person: a panel of the person at the moment of their clip the first skill shows (its tape's clock); source:
    a panel of the person's clip in real time, looping (how fast the person did it). Writes <out>/<name><tag>.mp4."""
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    from roplay.factory.bench import catalog
    from roplay.factory.bench import run as R
    from roplay.factory.bench.spec import RunSpec
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import GestureParams, clock_of
    from roplay.sim import gl

    r = W.build("open")
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = CAMERA["azimuth"], CAMERA["elevation"], CAMERA["distance"]
    cam.lookat[:] = CAMERA["lookat"]
    ren = gl.renderer(r.m, SHEET_H, SHEET_W)
    runs = []
    for sid in ids:
        got = {}
        res = R.run(RunSpec(skill=sid, scene=W.GENERATION_WORLDS[0], start=start, speed_rad_s=speed,
                            speed_class=speed_class),
                    lambda m: got.update(plan=m) if m["t"] == "plan" else None)
        if got.get("plan") is None:
            raise SystemExit(f"{sid}: no plan ({res['verdict']}: {res['say']})")
        plan = got["plan"]
        stages = [(k, s.split(":")[1]) for k, s in plan["stages"]]
        start_adr = {}
        for j, v in plan["start"].items():
            try:
                start_adr[int(r.m.jnt_qposadr[r.m.joint(j).id])] = float(v)
            except KeyError:  # (a profile joint the twin's model does not name)
                pass
        runs.append({"id": sid, "plan": plan, "res": res, "stages": stages, "start": start_adr,
                     "adr": [int(r.m.jnt_qposadr[r.m.joint(j).id]) for j in plan["names"]]})
    dt = runs[0]["plan"]["dt"]
    n = max(len(x["plan"]["q"]) for x in runs)
    step = max(1, int(round(1.0 / VIDEO_FPS / dt)))
    pr = None
    if person or source:
        _, m0, _ = catalog.find(ids[0])
        job = _job_of(str(m0.provenance.job))
        if job is None:
            print(f"   (no job of {ids[0]} found under {DATA}: no person panel)")
        else:
            p0 = GestureParams.model_validate(m0.params)
            J, fps, dur, hold = _person(job)
            res0 = runs[0]["res"]
            f = float(res0["timing"].get("factor") or 1.0)
            # (the tape's clock of the re-timed tape the run played: knots at tape_hz / its factor; the clip's first
            # tick shows tape time clip_t0_s; before it the way in, after it the way out)
            out_at = [k for k, s in runs[0]["stages"] if s == "lead_out"]
            pr = {"J": J, "fps": fps, "dur": dur, "hold": hold, "clock": clock_of(p0), "hz": p0.tape_hz / f,
                  "t0": float(res0["times"].get("clip_t0_s") or 0.0),
                  "lead_ticks": next((k for k, s in runs[0]["stages"] if s == "play"), 0),
                  "out_tick": out_at[0] if out_at else len(runs[0]["plan"]["q"])}

    def shot(x, k):
        q = x["plan"]["q"][min(k, len(x["plan"]["q"]) - 1)]
        for a, v in x["start"].items():
            r.d.qpos[a] = v
        r.d.qpos[x["adr"]] = q
        mujoco.mj_kinematics(r.m, r.d)
        mujoco.mj_camlight(r.m, r.d)
        ren.update_scene(r.d, cam)
        im = Image.fromarray(ren.render().copy())
        stage = next((s for kk, s in reversed(x["stages"]) if kk <= k), x["stages"][0][1]) if k < len(x["plan"]["q"]) else "done"
        sp = x["res"]["timing"].get("speed_rad_s")
        cls = x["res"]["timing"].get("class")
        d = ImageDraw.Draw(im)
        for xy, s in (((6, 6), x["id"]),
                      ((6, 20), f"{cls if sp is None else f'{sp:g} rad/s'} · {STAGE_WORDS.get(stage, stage)}"),
                      ((6, SHEET_H - 18), f"{min(k, len(x['plan']['q'])) * dt:5.1f} / {len(x['plan']['q']) * dt:.1f} s")):
            d.rectangle(d.textbbox(xy, s), fill=PANEL_BG)  # (readable over the twin's light floor)
            d.text(xy, s, fill=TEXT)
        return np.asarray(im)

    def person_at(k):
        if k < pr["lead_ticks"]:
            t_tape = pr["t0"]
        elif k >= pr["out_tick"]:
            t_tape = pr["t0"] + (pr["out_tick"] - pr["lead_ticks"]) * dt
        else:
            t_tape = pr["t0"] + (k - pr["lead_ticks"]) * dt
        c = pr["clock"]
        src = float(np.interp(t_tape, np.arange(len(c)) / pr["hz"], c)) if c is not None else t_tape
        tau = float(np.clip(src - pr["hold"], 0.0, pr["dur"]))
        return np.asarray(_draw_person(pr["J"], min(int(round(tau * pr["fps"])), len(pr["J"]["l_hip"]) - 1),
                                       f"person at {tau:.2f} s (what the robot shows)"))

    def source_at(k):
        tau = (k * dt) % pr["dur"]
        return np.asarray(_draw_person(pr["J"], min(int(round(tau * pr["fps"])), len(pr["J"]["l_hip"]) - 1),
                                       f"person, real time ({pr['dur']:.1f} s clip, looping)"))

    out.mkdir(parents=True, exist_ok=True)
    name = ids[0].split("/")[-1]
    mp4 = out / f"{name}{tag}.mp4"
    width = SHEET_W * (len(runs) + (pr is not None and person) + (pr is not None and source))
    ff = subprocess.Popen([str(FFMPEG), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{width}x{SHEET_H}", "-r", str(VIDEO_FPS), "-i", "-", "-pix_fmt", "yuv420p", str(mp4)],
                          stdin=subprocess.PIPE)
    for k in range(0, n + int(VIDEO_FPS * step), step):  # (a second of the end pose after the last one ends)
        tiles = [shot(x, k) for x in runs]
        if pr is not None and person:
            tiles.append(person_at(k))
        if pr is not None and source:
            tiles.append(source_at(k))
        ff.stdin.write(np.concatenate(tiles, axis=1).astype(np.uint8).tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit(f"ffmpeg failed writing {mp4}")
    for x in runs:
        t = x["res"]["times"]
        print(f"   {x['id']}: {x['res']['verdict']} {x['res'].get('form')} scale {x['res'].get('scale')}: in {t.get('lead_in_s')} s, "
              f"gesture {t.get('clip_s')} s, out {t.get('lead_out_s')} s, all {t.get('played_s')} s; ends "
              f"{x['res']['end_off_start_mrad']} mrad from its start")
    return mp4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", default="near", help="speed class of the tapes (roplay/factory/gesture/speeds.py)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--renders", default=None, help="where renders go (default ~/roplay_data/gestures/renders[_<class>])")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="a job from one clip")
    n.add_argument("task_id")
    n.add_argument("request", help="what the decider reads: \"Wave hello.\"")
    n.add_argument("--video")
    n.add_argument("--asf")
    n.add_argument("--amc")
    n.add_argument("--track")
    n.add_argument("--fps", type=float, default=None, help="mocap frame rate (default 120)")
    n.add_argument("--licence", default=None)
    n.add_argument("--start", type=float, default=None)
    n.add_argument("--end", type=float, default=None)
    n.add_argument("--rest", type=float, default=None)
    n.add_argument("--parts", nargs="*", default=None)
    s = sub.add_parser("run-set", help="make and run every job of a set file")
    s.add_argument("set")
    s.add_argument("--only", nargs="*", default=None)
    s.add_argument("--force", action="store_true")
    s.add_argument("--no-render", action="store_true")
    rd = sub.add_parser("render", help="contact sheet + video of a job's tape")
    rd.add_argument("job", nargs="+")
    rd.add_argument("--no-video", action="store_true")
    tb = sub.add_parser("table", help="the results of every job under --root")
    tb.add_argument("--json", action="store_true")
    stp = sub.add_parser("stop", help="a reflex hold at the tape's fastest moment, in the twin")
    stp.add_argument("job", nargs="+")
    rp = sub.add_parser("render-plan", help="video of what skills play (the bench's plan), side by side")
    rp.add_argument("skill", nargs="+", help="bench catalog ids, e.g. gestures_modular/wave gestures_modular_core/wave")
    rp.add_argument("--at", type=float, default=None, help="joint speed rad/s (default: --class)")
    rp.add_argument("--class", dest="klass", default="near", help="speed class when no --at (e.g. envelope: operator)")
    rp.add_argument("--start", default="reference", help="the start pose (roplay.factory.gesture.worlds.STARTS)")
    rp.add_argument("--person", action="store_true", help="a panel of the person at the moment the first one shows")
    rp.add_argument("--source", action="store_true", help="a panel of the person's clip in real time")
    rp.add_argument("--tag", default="", help="added to the file name")
    vi = sub.add_parser("vendor-import", help="the robot maker's own gestures as library entries (class envelope)")
    vi.add_argument("names", nargs="*", help="vendor file names (default: the config's import list)")
    vi.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    tag = "" if a.speed == "near" else f"_{a.speed}"
    a.root = a.root or str(DATA / f"jobs{tag}")
    a.registry = a.registry or str(DATA / f"registry{tag}")
    renders = Path(a.renders).expanduser() if a.renders else DATA / f"renders{tag}"

    from roplay.factory import Runner, list_jobs, open_job

    root = Path(a.root).expanduser()
    if a.cmd == "new":
        if a.video:
            src = {"kind": "video", "path": a.video, "licence": a.licence or ""}
        elif a.asf and a.amc:
            src = {"kind": "asf_amc", "asf": a.asf, "amc": a.amc, **({"fps": a.fps} if a.fps else {}),
                   **({"licence": a.licence} if a.licence else {})}
        elif a.track:
            src = {"kind": "track", "path": a.track}
        else:
            ap.error("give --video, --asf and --amc, or --track")
        job = make_job({"task_id": a.task_id, "request": a.request, "source": src, "start_s": a.start, "end_s": a.end,
                        "rest_s": a.rest, "parts": a.parts}, root, a.registry, speed=a.speed)
        print(f"{job.dir}\nrun it: python scripts/factory/job.py --root {root} run {job.id}")
        return 0
    if a.cmd == "run-set":
        entries = json.loads(Path(a.set).read_text())["gestures"]
        rows = []
        for e in entries:
            if a.only and e["task_id"] not in a.only:
                continue
            job = make_job(e, root, a.registry, speed=a.speed)
            st = Runner(job).run(force=a.force)
            print(f"== {job.id}: {st['state']}" + (f" at {st['stopped_at']}: {st['reason'][:300]}" if st["stopped_at"] else ""), flush=True)
            if not a.no_render and job.result("student") is not None and job.result("student").verdict == "pass":
                try:
                    print("   rendered:", ", ".join(str(x) for x in render(job, renders)), flush=True)
                except Exception as ex:  # noqa: BLE001 -- a render is for the eye; the job's verdict stands without it
                    print(f"   no render ({type(ex).__name__}: {ex})", flush=True)
            rows.append(row_of(job))
        print_table(rows)
        (root / "table.json").write_text(json.dumps(rows, indent=1, default=str))
        return 0
    if a.cmd == "render":
        for ref in a.job:
            print(", ".join(str(x) for x in render(open_job(ref, root), renders, video=not a.no_video)))
        return 0
    if a.cmd == "stop":
        for ref in a.job:
            print(json.dumps(stop_test(open_job(ref, root)), indent=1))
        return 0
    if a.cmd == "render-plan":
        print(render_plan(a.skill, renders, a.at, a.start, a.person, a.source, a.tag, a.klass))
        return 0
    if a.cmd == "vendor-import":
        from roplay.factory.gesture.speeds import ENVELOPE
        from roplay.factory.gesture.vendor import load_config

        klass = ENVELOPE if a.speed == "near" else a.speed  # (--speed vendor_limits: the vendor's limits only)

        vroot = Path(a.root).expanduser() if a.root != str(DATA / f"jobs{tag}") else VENDOR_ROOT
        vreg = a.registry if a.registry != str(DATA / f"registry{tag}") else str(VENDOR_REGISTRY)
        rows = []
        for name in a.names or load_config()["import"]:
            job = make_job(vendor_entry(name), vroot, vreg, speed=klass)
            st = Runner(job).run(force=a.force)
            print(f"== {job.id}: {st['state']}" + (f" at {st['stopped_at']}: {st['reason'][:300]}" if st["stopped_at"] else ""), flush=True)
            rows.append(row_of(job))
        print_table(rows)
        (vroot / "table.json").write_text(json.dumps(rows, indent=1, default=str))
        return 0
    rows = [row_of(open_job(p)) for p in list_jobs(root)]
    print(json.dumps(rows, indent=1, default=str)) if a.json else print_table(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
