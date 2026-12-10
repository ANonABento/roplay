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


def spec_of(e: dict, registry: str) -> dict:
    """A factory task spec from one entry: {task_id, request, source{...}, start_s?, end_s?, rest_s?, parts?}."""
    ev = {"source": e["source"], **{k: e[k] for k in ("start_s", "end_s", "rest_s") if e.get(k) is not None}}
    opts = {"evidence": ev, "register": {"registry": registry, "replace": True}}
    if e.get("parts"):
        opts["teacher"] = {"parts": e["parts"]}
    return {"task_id": e["task_id"], "request": e["request"], "items": [], "success_check": CHECK, "route": "gesture",
            "route_reason": ROUTE_REASON, "stage_options": opts, "notes": e.get("notes", "")}


def make_job(e: dict, root: Path, registry: str, fresh: bool = False):
    import shutil

    from roplay.factory import TaskSpec, create_job, open_job

    d = root / e["task_id"]
    spec = TaskSpec.model_validate(spec_of(e, registry))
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
                   what_if=o.get("what_if"))
    if res["gate"]:
        o = res["gate"].outputs
        out.update(gate=res["gate"].verdict, fidelity=o.get("fidelity"),
                   scales={w: b["scales"] for w, b in (o.get("tables") or {}).items()}, gate_reason=res["gate"].reason[:400])
        rep = job.stage_dir("gate", create=False) / "report.json"
        if rep.is_file():
            cases = json.loads(rep.read_text())["cases"]
            m = next((c["measures"] for c in cases if c["measures"]), {})
            out["measures"] = m
            out["contacts"] = sum(len(c["contacts"]) + c["clearance_violations"] for c in cases)
    out["registered"] = bool(res["register"] and res["register"].verdict == "pass")
    return out


def print_table(rows) -> None:
    for r in rows:
        fid = ", ".join(f"{k} {v:.2f}" for k, v in (r.get("fidelity") or {}).items()) or "-"
        sc = "; ".join(f"{w} {'/'.join('refused' if s is None else f'{s:.2f}' for s in v)}" for w, v in (r.get("scales") or {}).items()) or "-"
        print(f"{r['gesture']:<14} gate={r.get('gate', '-'):<5} registered={str(r['registered']):<5} "
              f"{r.get('source_s', '-')} s -> {r.get('duration_s', '-')} s (x{r.get('time_scale', '-')}, {r.get('binding', '-')}) "
              f"parts={','.join(r.get('parts') or [])} fidelity[{fid}] scale[{sc}]")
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


def render(job, out_dir: Path, video: bool = True) -> list:
    """The contact sheet (person above, twin below) and the twin's video for a job that has a manifest."""
    import mujoco
    import numpy as np
    from PIL import Image

    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.body import body_motion
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.gesture.timing import decode, servo_samples
    from roplay.factory.gesture.track import load_track
    from roplay.factory.planner.stages import read_manifest
    from roplay.sim import gl

    m = read_manifest(job.stage_dir("student", create=False) / "manifest.yaml")
    p = GestureParams.model_validate(m.params)
    knots = decode(p.knots)
    r = W.build("open", "neutral")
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
    # the sheet: SHEET_FRAMES moments spread over the person's clip (the robot's tape minus its two holds)
    tr = load_track(job.stage_dir("evidence", create=False) / "track.npz")
    rest_s = job.result("evidence").outputs["lost"].get("rest_s")
    body_motion(tr, None if rest_s is None else int(round(rest_s * tr.fps)))  # (the track reads as the teacher read it)
    hold = json.loads((job.stage_dir("teacher", create=False) / "retarget.json").read_text()).get("hold_s", 0.5)
    taus = np.linspace(0.0, tr.duration_s, SHEET_FRAMES)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, SHEET_FRAMES, figsize=(SHEET_FRAMES * SHEET_W / 100, SHEET_H / 100), dpi=100)
    hip = 0.5 * (tr.joints["l_hip"] + tr.joints["r_hip"])
    J = {k: v - hip for k, v in tr.joints.items()}
    for ax, tau in zip(axes, taus):
        _stick(ax, J, int(round(tau * tr.fps)))
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(-0.6, 1.0)
        ax.set_title(f"person {tau:.1f} s", fontsize=8)
    fig.subplots_adjust(0, 0, 1, 0.92, 0.02, 0)
    fig.canvas.draw()
    top = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    frames = [shot(S[min(len(S) - 1, int(round((hold + tau) * p.time_scale / dt)))]) for tau in taus]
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DATA / "jobs"))
    ap.add_argument("--registry", default=str(DATA / "registry"))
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
    a = ap.parse_args(argv)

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
                        "rest_s": a.rest, "parts": a.parts}, root, a.registry)
        print(f"{job.dir}\nrun it: python scripts/factory/job.py --root {root} run {job.id}")
        return 0
    if a.cmd == "run-set":
        entries = json.loads(Path(a.set).read_text())["gestures"]
        rows = []
        for e in entries:
            if a.only and e["task_id"] not in a.only:
                continue
            job = make_job(e, root, a.registry)
            st = Runner(job).run(force=a.force)
            print(f"== {job.id}: {st['state']}" + (f" at {st['stopped_at']}: {st['reason'][:300]}" if st["stopped_at"] else ""), flush=True)
            if not a.no_render and job.result("student") is not None and job.result("student").verdict == "pass":
                try:
                    print("   rendered:", ", ".join(str(x) for x in render(job, DATA / "renders")), flush=True)
                except Exception as ex:  # noqa: BLE001 -- a render is for the eye; the job's verdict stands without it
                    print(f"   no render ({type(ex).__name__}: {ex})", flush=True)
            rows.append(row_of(job))
        print_table(rows)
        (root / "table.json").write_text(json.dumps(rows, indent=1, default=str))
        return 0
    if a.cmd == "render":
        for ref in a.job:
            print(", ".join(str(x) for x in render(open_job(ref, root), DATA / "renders", video=not a.no_video)))
        return 0
    rows = [row_of(open_job(p)) for p in list_jobs(root)]
    print(json.dumps(rows, indent=1, default=str)) if a.json else print_table(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
