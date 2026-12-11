"""The eyes in place of the tape: a fresh head look -> the scene file pick_place takes, with the item
the person named picked out. Runs on the Mac (eyes venv: SAM 3 + Gemma, frame pulled over ssh) or on
the Thor itself (--local: torch SAM 3 on CUDA, Edge-LLM for the words, frame grabbed right there).
Grabbing is read-only: nothing moves.

    E=~/.venvs/roplay-eyes/bin/python
    $E scripts/eyes_scene.py --grab "the red can"                  # Mac: fresh frame from the robot
    $E scripts/eyes_scene.py data/robot/a1/live2 "the red can"     # a saved look
    $E scripts/eyes_scene.py --grab "the mushroom" --push          # also copy the scene to the Thor

    # on the Thor (checkout ~/roplay_git, venv /data/roplay/eyes-venv; weights: $ROPLAY_SAM3 or facebook/sam3)
    /data/roplay/eyes-venv/bin/python scripts/eyes_scene.py --local "the red can"
    # (a --local look by hand asks the warm worker the session and the console's LOOK NOW share -- started if none
    #  runs, idles out after 600 s; --one-shot: in this process)
    # the warm worker the voice session uses (SAM 3 loaded once; roplay/runtime/g2/eyes_server.py)
    /data/roplay/eyes-venv/bin/python scripts/eyes_scene.py --serve /data/roplay/eyes/worker.sock --local

Then, on the Thor (the item name is printed, e.g. obj_3):
    python -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_3 [--real]

Engines: --seg torch|mlx (default $ROPLAY_EYES_SEG, else mlx on macOS, torch elsewhere); --vlm mlx
(Gemma on the Mac), edge (Edge-LLM, http://127.0.0.1:18090/v1, model "local"), any OpenAI-style
chat URL, or none. A chat endpoint is checked first: it sees images -> set-of-marks; it answers but
takes no images -> the objects described in words (choose_text); unreachable -> no VLM step. The
log line "VLM: ..." and result.json's `vlm` say which happened.

Writes out/eyes/<stamp>/: the look (record.py: frames, masks, look.json), scene.yaml, marked.png
(every object numbered, the chosen one in red). A tie or nothing found prints why and exits 2
(the robot should ask, not guess); --vlm none skips Gemma (SAM 3 + geometry words only).
No table in view: "NO TABLE: I can't see the table", the look saved (look.json / result.json with its checks,
`no_table`), no scene.yaml, exit 2. The self-checks (roplay/perception/eyes/checks.py: S1 items on the table plane
left off the twin's table, S2 the table rectangle, S3 the surface and the bin, CAL the head calibration) print as
"CHECK <id> <LEVEL>: ..." lines and go in look.json / result.json `checks` (+ `say`: what to tell the person) and
the scene's obstacle_note.checks. No bin: the scene's bin is a placeholder marked `fit.absent` (never a target).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: see roplay/__init__.py (Thor, 3 busy cores)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# where --grab / --push talk to (EYE-79: robot 2 or a new address is an env var, not a code edit; these defaults are
# robot 1's, robot day 12-05)
THOR = os.environ.get("ROPLAY_THOR", "agi@10.42.1.101")
_KEY = os.environ.get("ROPLAY_THOR_KEY", str(Path.home() / ".ssh" / "id_ed25519_personal"))
SSH = ["ssh", "-i", _KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
SCP = ["scp", "-q", "-i", _KEY, "-o", "BatchMode=yes"]
THOR_LOOKS = os.environ.get("ROPLAY_THOR_LOOKS", "/data/roplay/eyes")
REPO = Path(__file__).resolve().parents[1]
# the code folder on the Thor that --grab runs capture_view.py from (robot-day step 0 sets ~/roplay_git)
THOR_ROOT = os.environ.get("ROPLAY_THOR_ROOT", "~/roplay_git").replace(str(Path.home()), "~", 1)  # "~" = the Thor's home


def capture_args(aim=None, frames=None) -> str:
    """capture_view.py's flags for a closer look: --aim <turn>,<pitch> (MOVES THE HEAD there and back), --frames n."""
    out = ""
    if aim:
        out += f" --aim={shlex.quote(str(aim))}"  # one token: a turn to the right is negative ("-0.33,0.52")
    if frames and int(frames) > 1:
        out += f" --frames {int(frames)}"
    return out


def grab(out: Path, label: str = "look", aim=None, frames=None) -> Path:
    """One head colour + depth frame and the joints from the robot (capture_view.py on the Thor)."""
    remote = f"{THOR_LOOKS}/raw"
    cmd = (f"source ~/app/env.sh ~/app >/dev/null 2>&1; cd {THOR_ROOT}/roplay/runtime/g2 && "
           f"python3 capture_view.py {remote} {shlex.quote(label)} --note eyes_scene{capture_args(aim, frames)}")
    r = subprocess.run(SSH + [THOR, cmd], capture_output=True, text=True, timeout=60)
    if r.returncode and f"saved {label} " not in r.stdout:  # died after saving (the GDK teardown): frames kept
        raise SystemExit(f"capture on the Thor failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    out.mkdir(parents=True, exist_ok=True)
    files = [f"{remote}/{label}_head_color.jpg", f"{remote}/{label}_head_depth.npy", f"{remote}/{label}.json"]
    subprocess.run(SCP + [f"{THOR}:{f}" for f in files] + [str(out)], check=True, timeout=60)
    return out / label  # capture_view layout: <label>_head_*.{jpg,npy} + <label>.json


def _local_capture(out: Path, label: str, flags: str):
    """capture_view.py from this checkout, under the robot's own env (~/app/env.sh) and system python3, not this
    venv: the bash command and its environment."""
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(sys.prefix))
    py = os.environ.get("ROPLAY_CAPTURE_PY", "python3")
    cmd = (f"source ~/app/env.sh ~/app >/dev/null 2>&1; cd {shlex.quote(str(REPO / 'roplay/runtime/g2'))} && "
           f"{py} capture_view.py {shlex.quote(str(out.resolve()))} {shlex.quote(label)} --note eyes_scene{flags}")
    return cmd, env


def grab_local(out: Path, label: str = "look", aim=None, frames=None) -> Path:
    """The same capture, run on this machine (we are the Thor): capture_view.py from this checkout,
    under the robot's own env (~/app/env.sh) and system python3, not this venv."""
    cmd, env = _local_capture(out, label, capture_args(aim, frames))
    for attempt in range(1, CAPTURE_TRIES + 1):  # a GDK crash before the shot was saved: a fresh process
        since = time.time()
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=60, env=env)
        if captured(out, label, since):
            if r.returncode:  # 12-05: abort (134) / segfault (139) in the GDK teardown, after "saved look"
                print(f"capture process died after saving (rc {r.returncode}): its frames are whole, kept")
            return out / label
        if attempt < CAPTURE_TRIES:
            print(f"capture failed (rc {r.returncode}): trying again in a fresh process")
            time.sleep(0.3)
    raise SystemExit(f"capture here failed (rc {r.returncode}):\n{r.stdout[-800:]}\n{r.stderr[-800:]}")


CAPTURE_TRIES = 3  # capture processes per look (each one a fresh GDK session)
# what one request to the warm worker may add to its flags (a closer look: --aim / --frames, and the first look's side
# shots: --side; the side sweep: --sweep; where the look is written: --out -- the console's LOOK NOW, 12-11)
REQUEST_FLAGS = ("--aim", "--frames", "--sweep", "--side", "--out")

# The side sweep (--sweep): right after the shot ahead, the head turns to each yaw for a shot there and comes back
# (capture_view.py --sweep --sweep-only, the motion gate checked before each head move, 0.3 rad/s), in a process of
# its own while this look segments and fits the shot ahead -- the head is idle then. Its shots join the scene as
# side looks (--side: seen space + obstacles, eyes/sweep.py). Why: the rehearsal keeps out of space no camera saw,
# and a reach to the table's side swings the forearm through space beside the table outside the view ahead (12-10:
# a can 35 cm right refused "into space the eyes didn't see"; with the side views added it reached cleanly).
SIDE_LABEL = "side"
SWEEP_WAIT_S = float(os.environ.get("ROPLAY_EYES_SWEEP_WAIT_S", "45"))  # s the look waits for the sweep at most


SWEEP_LOG = "sweep.log"  # in the raw folder: the sweep process's output (a file, not a pipe: it outlives the look)


def _popen_logged(cmd: str, env, log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:  # the child keeps its own copy of the descriptor
        return subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env)


def sweep_local(out: Path, turns: str):
    """MOVES THE HEAD. Start the side sweep (head yaws `turns`, rad, comma-separated, + = left) in its own
    process; returns (process, start time). `sweep_finish` collects its shots."""
    cmd, env = _local_capture(out, SIDE_LABEL, f" --sweep={shlex.quote(turns)} --sweep-only")
    since = time.time()
    return _popen_logged(cmd, env, out / SWEEP_LOG), since


def grab_sweep_local(out: Path, turns: str, label: str = "look"):
    """MOVES THE HEAD. The shot ahead and the side sweep in ONE capture process (one GDK start: ~2.5 s less before
    the head moves; 12-11): capture_view.py --sweep without --sweep-only, the side shots labelled SIDE_LABEL. Returns
    (the look ahead, the process, its start time) as soon as the shot ahead is whole -- the head turns on while the
    look is processed. A process that dies before the shot ahead is retried in a fresh one (as grab_local)."""
    cmd, env = _local_capture(out, label, f" --sweep={shlex.quote(turns)} --side-label {SIDE_LABEL}")
    for attempt in range(1, CAPTURE_TRIES + 1):
        since = time.time()
        p = _popen_logged(cmd, env, out / SWEEP_LOG)
        while not captured(out, label, since) and p.poll() is None and time.time() - since < 60:
            time.sleep(SWEEP_POLL_S)
        if captured(out, label, since):
            return out / label, p, since
        if p.poll() is None:  # no shot ahead in 60 s: the process is stuck before any head move
            p.kill()
            p.wait()
        if attempt < CAPTURE_TRIES:
            print(f"capture failed (rc {p.returncode}): trying again in a fresh process")
            time.sleep(0.3)
    raise SystemExit(f"capture here failed (rc {p.returncode}):\n{_log_tail(out / SWEEP_LOG)}")


def _log_tail(path: Path, n: int = 800) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except OSError:
        return ""


# sweeps whose head is still on its way back when their look returned (the warm worker reaps them at the next look;
# the next capture and any arm move wait for the head themselves: motion_gate.wait_head)
_RETURNING: list = []


def reap_sweeps() -> None:
    _RETURNING[:] = [p for p in _RETURNING if p.poll() is None]


def sweep_shots(out: Path, since: float) -> list:
    """The side sweep's whole shots in `out` from this sweep (<SIDE_LABEL>_yaw+0.60 ...), as --side paths."""
    labels = sorted(f.stem for f in out.glob(f"{SIDE_LABEL}_yaw*.json"))
    return [out / lb for lb in labels if captured(out, lb, since)]


SWEEP_POLL_S = 0.05  # s between checks for a side shot that landed (each is a small json read)


def sweep_finish(proc, out: Path, since: float, wait_s: float = SWEEP_WAIT_S, n=None, on_shot=None):
    """Wait for the side sweep (at most `wait_s`) and return (its shots, a line saying what happened). A sweep
    still running after that is left to finish (it brings the head back itself; killed mid-move the head would
    stay turned): the look goes on with the shots there are.
    n: the shots the sweep takes -- with it, this returns once all n are in, while the head is still on its way
    back (12-11: ~0.6 rad at the 0.3 rad/s peak, ~4-5 s the look then spends on the side scenes and the fit; `look`
    waits for the head before it returns). on_shot(path): called on each shot as it lands (the side scene is built
    while the head turns to the next one)."""
    seen: list = []

    def take():
        shots = sweep_shots(out, since)
        if on_shot is not None:
            for s in shots:
                if s not in seen:
                    seen.append(s)
                    on_shot(s)
        return shots

    rc, out_text = None, ""
    if n is None and on_shot is None:
        try:
            out_text, _ = proc.communicate(timeout=max(0.0, wait_s))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            pass
        out_text = out_text or _log_tail(out / SWEEP_LOG, 300)
    else:
        t_end = time.time() + max(0.0, wait_s)
        while True:
            shots = take()
            if n is not None and len(shots) >= n:
                break
            if proc.poll() is not None:
                out_text, _ = proc.communicate()
                out_text = out_text or _log_tail(out / SWEEP_LOG, 300)
                rc = proc.returncode
                break
            if time.time() >= t_end:
                break
            time.sleep(SWEEP_POLL_S)
    shots = take()
    if rc is None and n is not None and len(shots) >= n:
        note = f"side sweep: {len(shots)} shot(s) in {time.time() - since:.1f} s (the head on its way back)"
    elif rc is None:
        note = f"side sweep still running after {wait_s:.0f} s: {len(shots)} shot(s) used"
    elif rc and not shots:
        note = f"side sweep failed (rc {rc}): {(out_text or '').strip()[-300:]}"
    else:
        note = f"side sweep: {len(shots)} shot(s) in {time.time() - since:.1f} s" + (f" (rc {rc})" if rc else "")
    return shots, note


def captured(out: Path, label: str, since: float = 0.0) -> bool:
    """Is the shot `label` in `out` whole and from this attempt? Its record (<label>.json, written last
    and atomically by capture_view.py, "t" at or after `since`) names a head colour and depth image, the
    joints are in it, and both files are there. A process that crashed after this (the GDK teardown)
    took a good shot; one that crashed before left no record (or an older one) and is retried."""
    try:
        meta = json.loads((out / f"{label}.json").read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(meta, dict) and float(meta.get("t") or 0) >= since - 1.0 and bool(meta.get("joints"))
            and all(isinstance(meta.get(k), dict) for k in ("head_color", "head_depth"))
            and (out / f"{label}_head_color.jpg").exists() and (out / f"{label}_head_depth.npy").exists())


# the VLM checks a warm worker passed, kept: each look used to send the test image first (an Edge-LLM call
# per look, in the queue with the brain's own); a check that failed, or a VLM that fails in a look, is redone
VLM_RECHECK_S = float(os.environ.get("ROPLAY_EYES_VLM_RECHECK_S", "600"))
_VLM_OK: dict = {}  # kind -> (checked at, vlm, what happened)


def make_vlm_kept(kind: str):
    """make_vlm, its answer kept for VLM_RECHECK_S when the VLM is there (the warm worker's looks)."""
    kept = _VLM_OK.get(kind)
    if kept is not None and time.time() - kept[0] < VLM_RECHECK_S:
        return kept[1], kept[2] + " (checked before)"
    vlm, said = make_vlm(kind)
    if vlm is not None:
        _VLM_OK[kind] = (time.time(), vlm, said)
    else:
        _VLM_OK.pop(kind, None)
    return vlm, said


def warm_up(seg, vlm_kind=None, log=print) -> dict:
    """The first call into each model pays its one-off costs (CUDA / Metal kernels, cuDNN autotune, lazy
    init): 12-05 Mac bench, the first look's first text prompt 1.6 s vs 0.33 s after. The warm worker
    runs one of each here, at load, on a noise frame the head camera's size (nothing is saved), and the
    robot's surface points (obstacles.robot_points: sampled once per process) and the VLM check too.
    Failures are logged, never raised: the first look then pays as before."""
    out = {}
    t0 = time.perf_counter()
    try:
        from roplay.embodiment import load_profile
        from roplay.perception.eyes.scene import PROFILE

        w, h = load_profile(PROFILE).cameras["head_color"].size  # (EYE-80: the head camera's own size, not 640x400)
        rgb = np.random.default_rng(0).integers(0, 255, (int(h), int(w), 3), dtype=np.uint8)
        enc = seg.encode(rgb)
        seg.text(enc, "person")
        seg.boxes(enc, [(200, 100, 440, 300)])
        out["seg_s"] = round(time.perf_counter() - t0, 2)
    except Exception as e:  # noqa: BLE001
        log(f"warm-up: segmenter call failed ({type(e).__name__}: {e})")
    t1 = time.perf_counter()
    try:
        from roplay.perception.eyes.obstacles import robot_points

        robot_points({})
        out["robot_points_s"] = round(time.perf_counter() - t1, 2)
    except Exception as e:  # noqa: BLE001
        log(f"warm-up: robot points failed ({type(e).__name__}: {e})")
    if vlm_kind:
        t2 = time.perf_counter()
        try:
            _, said = make_vlm_kept(vlm_kind)
            out["vlm_s"], out["vlm"] = round(time.perf_counter() - t2, 2), said
        except Exception as e:  # noqa: BLE001
            log(f"warm-up: VLM check failed ({type(e).__name__}: {e})")
    log(f"warm-up: {out}")
    return out


def make_vlm(kind: str):
    """(vlm or None, what happened): mlx, edge, a chat URL, or none. Chat endpoints are checked."""
    if kind == "none":
        return None, "none (--vlm none)"
    from roplay.models import spec
    from roplay.models.registry import make, registry

    if kind == "mlx":
        return make("vlm", "mlx"), "mlx (Gemma on the Mac, images)"
    edge = spec("vlm", "edge")  # a URL: the same chat adapter, its model $ROPLAY_VLM_MODEL or the served name
    v = registry("vlm").build(edge) if kind == "edge" else \
        registry("vlm").build(edge, url=kind, model=os.environ.get("ROPLAY_VLM_MODEL", edge["served_name"]))
    mode = v.check()
    if mode == "images":
        return v, f"{v.url}: images ({v.why})"
    if mode == "text":
        return v, f"{v.url}: TEXT ONLY, objects described in words ({v.why})"
    return None, f"{v.url}: SKIPPED, not reachable ({v.why})"


def mark_png(ov, chosen, path: Path):
    from PIL import Image, ImageDraw

    img = np.array(ov.scene.frames.color).copy()
    for o in ov.objects:
        c = np.array((255, 40, 40) if o.oid == chosen else ((90, 90, 255) if o.label == "bin" else (0, 220, 220)))
        img[o.mask] = (img[o.mask] * 0.5 + c * 0.5).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for o in ov.objects:
        v, u = np.nonzero(o.mask)
        if len(u):
            d.text((u.mean() - 10, v.mean() - 6), o.oid.replace("obj_", ""), fill=(255, 255, 255))
    im.save(path)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="*", help="[look] phrase  (with --grab: phrase only)")
    ap.add_argument("--serve", default=None, metavar="SOCK",
                    help="the warm worker: SAM 3 loaded once, looks over this socket (eyes_server.py); the other "
                         "flags are every look's")
    ap.add_argument("--grab", action="store_true", help="take a fresh head frame from the robot first (over ssh)")
    ap.add_argument("--local", action="store_true",
                    help=f"we are on the Thor: grab the frame here (no ssh), write under {THOR_LOOKS}")
    ap.add_argument("--seg", default=None, help="torch | mlx (default $ROPLAY_EYES_SEG, else mlx on macOS, torch elsewhere)")
    ap.add_argument("--vlm", default=None,
                    help="mlx (Gemma on the Mac), edge (Edge-LLM 127.0.0.1:18090), a chat URL, or none "
                         "(default: mlx on macOS, edge elsewhere)")
    ap.add_argument("--out", default=None, help=f"default out/eyes ({THOR_LOOKS} with --local)")
    ap.add_argument("--push", action="store_true", help=f"copy scene.yaml to the Thor ({THOR_LOOKS}/<stamp>/)")
    ap.add_argument("--aim", default=None, metavar="TURN,PITCH",
                    help="a closer look: MOVES THE HEAD to this turn, pitch (rad) for the capture, then back "
                         "(capture_view.py --aim; the voice session's closer look, roplay/runtime/g2/closer_look.py)")
    ap.add_argument("--frames", type=int, default=None, help="depth frames in the capture (their per-pixel median)")
    ap.add_argument("--sweep", default=None, metavar="YAWS",
                    help="MOVES THE HEAD (with --local): after the shot ahead the head turns to each yaw (rad, "
                         "comma-separated, + = left, e.g. 0.6,-0.6) for a side shot and back, while the look is "
                         "processed; the shots join the scene as side looks")
    ap.add_argument("--side", nargs="*", default=[], action="extend",
                    help="side looks of the same scene, head turned (capture_view.py --sweep: <dir>/look_yaw+0.60 ...): "
                         "their obstacles and views join the scene (eyes/sweep.py)")
    ap.add_argument("--one-shot", action="store_true",
                    help="with --local: run the look in this process, not in the warm worker (SAM 3 loaded here)")
    return ap


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.serve:
        return serve(a, list(sys.argv[1:] if argv is None else argv))
    if not a.args:
        ap.error("give a phrase")
    if a.local and not a.one_shot:
        rc = via_worker(a)
        if rc is not None:
            return rc
    return look(ap, a)


def via_worker(a):
    """A look run by hand on the Thor (--local, a fresh frame), answered by the warm worker the sessions and the
    console's LOOK NOW share -- started now if none runs; it stays 600 s -- so SAM 3 isn't loaded again (12-11:
    every hand-run look paid seg_load 7.5-10 s + the robot model 1.6-2.5 s). The worker's output and exit code, or
    None: run it here (a saved look, other engines / --push than the worker's, ROPLAY_EYES_SERVER=off, no worker)."""
    if a.push or a.seg or a.vlm or a.serve or (len(a.args) >= 2 and Path(a.args[0]).exists()):
        return None
    from roplay.runtime.g2 import eyes_server as es
    from roplay.runtime.g2.eyes_look import EYES_TIMEOUT_S, SERVER_CONNECT_S, EyesProcess, worker_sock

    sock = worker_sock()
    if not sock:
        return None
    e = EyesProcess(python=sys.executable, script=str(Path(__file__).resolve()), server=sock)
    if e.worker_pid() is None and (why := e.warm()):
        print(f"eyes worker: {why}: the look runs here")
        return None
    more = ([f"--out={a.out}"] if a.out else []) + ([f"--aim={a.aim}"] if a.aim else []) + \
        (["--frames", str(int(a.frames))] if a.frames else []) + ([f"--sweep={a.sweep}"] if a.sweep else []) + \
        [f"--side={p}" for p in a.side]
    req = {"phrase": " ".join(a.args), "flags": e.cmd[2:], "more": more}
    t0 = time.time()
    while True:
        try:
            reply = es.ask(sock, req, EYES_TIMEOUT_S)
            break
        except es.NoWorker:  # just started: binds its socket, then loads while this waits
            if e.worker_pid() is None or time.time() - t0 > SERVER_CONNECT_S:
                print("eyes worker: not answering: the look runs here")
                return None
            time.sleep(0.2)
        except TimeoutError as ex:  # the worker may still be looking (the camera): no second look beside it
            print(f"eyes worker: {ex}")
            return 1
        except ConnectionError as ex:
            print(f"eyes worker: {ex}: the look runs here")
            return None
    if reply.get("rc") == 99:  # a worker started with other flags
        print(f"eyes worker: {reply.get('out')}: the look runs here")
        return None
    print(str(reply.get("out") or ""), end="")
    print(f"(answered by the warm eyes worker, pid {e.worker_pid()}, in {time.time() - t0:.1f} s; --one-shot: here)")
    return int(reply.get("rc") or 0)


def serve(a, argv) -> int:
    """The warm worker: the segmenter loaded once, then each request a look as `main` runs it (same
    prints, same exit code), until idle (roplay.runtime.g2.eyes_server)."""
    import contextlib
    import io

    from roplay.runtime.g2.eyes_server import serve as serve_socket

    k = argv.index("--serve")
    flags = argv[:k] + argv[k + 2:]  # every look's flags (the request's must be these)
    seg = {}

    def load():
        from roplay.perception.eyes.segment import make_segmenter

        t0 = time.perf_counter()
        seg["seg"] = make_segmenter(a.seg)
        # the robot model (profile, compiled MuJoCo model, camera geometry, self-filter) too: ~24 s of every
        # one-shot look on the Thor (eyes_score 12-05: scene_load 24.2 s mean), cached for the process -- here
        # it comes off the first look as well
        from roplay.perception.eyes.scene import PROFILE, _Robot

        _Robot.get(PROFILE).self_filter
        # one call into each model (kernels, autotune) and the VLM check: off the first look as well
        from roplay.models import default

        warm_up(seg["seg"], a.vlm or default("vlm"), log=lambda m: print(m, flush=True))
        seg["load_s"] = time.perf_counter() - t0

    def handle(req):
        ap = parser()
        more = [str(x) for x in (req.get("more") or [])]
        if any(x.startswith("--") and x.split("=")[0] not in REQUEST_FLAGS for x in more):  # a request may add capture flags only
            return 2, f"eyes worker: a request may add {REQUEST_FLAGS} only, not {more}"
        la = ap.parse_args(flags + more + [str(req.get("phrase") or "")])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                rc = look(ap, la, seg=seg.get("seg"), warm_load_s=seg.get("load_s"))
            except SystemExit as e:  # a capture that failed twice, a bad phrase: the look's result
                print(e.code if not isinstance(e.code, int) else f"exit {e.code}")
                rc = e.code if isinstance(e.code, int) else 1
        return rc, buf.getvalue()

    serve_socket(a.serve, handle, flags=flags, load=load, log=lambda m: print(m, flush=True))
    return 0


def look(ap, a, seg=None, warm_load_s=None) -> int:
    """One look (`_look`). A side sweep it started may still be bringing the head back when it returns (12-11: the
    look goes on at the last side shot): that capture process holds motion_gate's head-moving record until the head
    is back, and the next capture, another head move and any arm or gripper command wait for it
    (motion_gate.wait_head). The warm worker reaps the process at its next look."""
    reap_sweeps()
    a.sweep_run = None
    try:
        return _look(ap, a, seg=seg, warm_load_s=warm_load_s)
    finally:
        run = getattr(a, "sweep_run", None)
        if run is not None and run[0].poll() is None:
            _RETURNING.append(run[0])
            print("side sweep: the head is on its way back (the next capture / arm move waits for it)")


def _look(ap, a, seg=None, warm_load_s=None) -> int:
    """One look (a one-shot run, or one request in the warm worker: `seg` loaded before, in
    `warm_load_s`). Every stage's time goes into result.json (`stages`, `calls`) and look.json
    (`timings`, `calls`), and one "timing:" line is printed (eyes/timing.py)."""
    from roplay.models import default
    from roplay.perception.eyes.timing import Stages, TimedSegmenter, TimedVlm

    st = Stages()

    a.vlm = a.vlm or default("vlm")  # mlx on macOS, edge elsewhere (configs/models.yaml)
    a.out = a.out or (THOR_LOOKS if a.local else "out/eyes")
    if a.local and a.push:
        ap.error("--local already writes on the Thor: no --push")
    if a.grab or (a.local and not (len(a.args) >= 2 and Path(a.args[0]).exists())):  # --local + a saved look: no grab
        look, phrase = None, " ".join(a.args)
    elif len(a.args) >= 2:
        look, phrase = a.args[0], " ".join(a.args[1:])
    else:
        ap.error("give a look and a phrase, or --grab / --local and a phrase")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    while (Path(a.out) / stamp).exists():  # two looks in one second (a warm worker is quick): the next second
        time.sleep(0.2)
        stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path(a.out) / stamp
    t0 = time.time()
    if look is None:
        sweep_here = bool(a.sweep) and a.local and not a.aim
        if a.sweep and not sweep_here:
            print("side sweep: skipped (" + ("only with --local" if not a.local else "not with --aim") + ")")
        with st("capture"):
            if sweep_here:  # the shot ahead and the sweep in one capture process (one GDK start, 12-11)
                look, p, since = grab_sweep_local(d / "raw", a.sweep)
                a.sweep_run = (p, since, d / "raw")
            else:
                look = grab_local(d / "raw", aim=a.aim, frames=a.frames) if a.local else \
                    grab(d / "raw", aim=a.aim, frames=a.frames)
        print(f"frame from the robot in {time.time() - t0:.1f} s")
        if sweep_here:
            print(f"side sweep: head to {a.sweep} rad while this look is processed")

    from roplay.perception.eyes.objects import RELATIONS, find, look_objects, to_tabletop
    from roplay.perception.eyes.record import add_result, add_timings, save_look
    from roplay.perception.eyes.scene import build_scene, load_head_frames
    from roplay.perception.eyes.segment import make_segmenter

    t1 = time.time()
    warm = seg is not None
    with st("seg_load"):
        seg = seg if warm else make_segmenter(a.seg)
    print(f"segmenter: {type(seg).__name__}{' on ' + seg.device if hasattr(seg, 'device') else ''} "
          + ("(warm worker: loaded before)" if warm else f"(loaded in {time.time() - t1:.1f} s)"))
    seg_name, seg = type(seg).__name__, TimedSegmenter(seg, st)  # the same answers, each call timed
    with st("frames"):
        frames = load_head_frames(look)
    view = build_scene(frames)
    st.update(view.timings, "scene_")
    ov = look_objects(view, seg)
    st.update(ov.timings, "objects_")
    from roplay.perception.eyes.checks import lines as check_lines
    from roplay.perception.eyes.checks import say as check_say

    s = view.work_surface
    if s is None:  # (EYE-38 / EYE-81: was an AttributeError on s.height) -- an honest answer, the look kept
        print(f"table: NONE SEEN; bin {'none seen' if ov.bin is None else 'seen'}")
        for line in check_lines(ov.checks):
            print(line)
        saved = save_look(ov, d, tag="look", phrase=phrase, hits=[], chosen=None)
        add_result(saved, chosen=None, secs=round(time.time() - t0, 1), segmenter=seg_name, checks=ov.checks,
                   no_table=True, say=check_say(ov.checks))
        print(f"NO TABLE: {check_say(ov.checks) or 'I cannot see the table'} (look: {saved}; no scene written)")
        return 2
    print(f"table: height {s.height:.3f} m, near edge {s.near_x:.3f} m{'' if s.near_edge_seen else ' (NOT SEEN: chassis fallback)'}"
          f"{f', turned {np.degrees(s.yaw):+.1f} deg' if s.yaw else ''}"
          f"; bin {'NONE SEEN' if ov.bin is None else f'{ov.bin.pose[0]:.2f}, {ov.bin.pose[1]:+.2f}'}")
    for o in ov.objects:
        x, y = o.pose[:2]
        flags = " held" * o.held + (f" hidden by {','.join(o.occluded_by)}" if o.occluded_by else "")
        print(f"  {o.oid:7s} {o.label or '':4s} {o.shape:8s} x {x:.3f} y {y:+.3f}  "
              f"{o.extents[0] * 100:.1f} x {o.extents[1] * 100:.1f} x {o.extents[2] * 100:.1f} cm{flags}")
    if ov.scenery:
        print(f"  not items ({len(ov.scenery)}, their points stay obstacles): "
              + ", ".join(f"{o.oid} {why}" for o, why in ov.scenery))

    with st("vlm_check"):
        vlm, vlm_said = make_vlm_kept(a.vlm) if warm else make_vlm(a.vlm)
    vlm = TimedVlm(vlm, st) if vlm is not None else None
    print(f"VLM: {vlm_said}")
    with st("find"):
        try:
            hits = find(ov, seg, phrase, vlm=vlm)
        except Exception as e:  # noqa: BLE001 -- a VLM failing mid-call: SAM 3 + geometry words alone
            if vlm is None:
                raise
            vlm_said += f"; FAILED in the call ({type(e).__name__}: {e}), found without it"
            _VLM_OK.pop(a.vlm, None)  # checked again on the next look
            print(f"VLM: failed ({type(e).__name__}: {e}): finding without it")
            hits = find(ov, seg, phrase, vlm=None)
    chosen = hits[0].oid if len(hits) == 1 and hits[0].oid else None
    for h in hits:
        print(f"  find {phrase!r}: {h.oid or '-'} {h.score:.2f}  {h.why}")

    # the person's words name the item they picked out ("the red can"), not one in a relation ("left of the cup")
    named = {chosen: phrase} if chosen and not RELATIONS.search(phrase.lower()) else {}
    from roplay.perception.eyes.vlm import physics_for_chosen

    with st("vlm_physics"):
        asked = physics_for_chosen(ov, vlm, chosen, named.get(chosen, "")) if chosen else {"asked": False, "why": "nothing chosen"}
    if asked["asked"]:
        print(f"VLM physics for {chosen}: {asked['why']} in {asked['secs']:.1f} s {asked.get('said', '')}")
    with st("side_looks"):
        side = [build_scene(load_head_frames(p), geometry_only=True) for p in a.side]
    run = getattr(a, "sweep_run", None)
    if run is not None:
        built = {"s": 0.0}

        def side_scene(p):
            # a side shot that landed: its scene (and the robot's surface at its joints, for the obstacles' robot
            # cut) built now, while the head turns on to the next one -- off the look's critical path
            t = time.perf_counter()
            try:
                v = build_scene(load_head_frames(p), geometry_only=True)
                from roplay.perception.eyes.obstacles import robot_tree

                robot_tree(v.frames.joints)
                side.append(v)
            except Exception as e:  # noqa: BLE001 -- one bad side shot: the look goes on without it (as no shot)
                print(f"side look {p.name}: not used ({type(e).__name__}: {e})")
            built["s"] += time.perf_counter() - t

        t = time.perf_counter()
        shots, note = sweep_finish(run[0], run[2], run[1], n=len([y for y in a.sweep.split(",") if y.strip()]),
                                   on_shot=side_scene)
        st.add("side_looks", built["s"])
        st.add("sweep_wait", time.perf_counter() - t - built["s"])
        print(note)
        a.side = list(a.side) + [str(p) for p in shots]
    tt: dict = {}
    meas = to_tabletop(ov, named=named, side=side, timings=tt)
    st.update(tt, "tabletop_")
    # the self-checks (eyes/checks.py S1-S3, CAL): printed, in look.json / result.json / the scene's obstacle_note
    for line in check_lines(ov.checks):
        print(line)
    if side:
        print(f"side looks: {', '.join(v.source for v in meas.views[1:])} ({meas.obstacle_note['seen_boxes']} seen boxes)")
    physics = {}
    for it in meas.items:
        physics[it.name] = dict(source=it.physics_source, note=it.physics_note, mass=it.mass, mass_std=it.mass_std,
                                friction=it.friction, friction_std=it.friction_std, pose_std=it.pose_std)
        print(f"  physics {it.name:7s} {it.physics_source:9s} mass {it.mass:.3f} +- {it.mass_std:.3f} kg, "
              f"mu {it.friction:.2f} +- {it.friction_std:.2f}  ({it.physics_note})")
    from roplay.sim.tabletop import conservative_meas

    with st("fail_safe"):
        fail_safe = conservative_meas(meas)[1]
    for line in fail_safe:
        print(f"  rehearsal fail-safe {line}")
    with st("write_look"):
        saved = save_look(ov, d, tag="look", phrase=phrase, hits=hits, chosen=chosen)
    with st("write_scene"):
        from roplay.perception.eyes.record import _jsonable  # numpy scalars in the free-form notes (fit,
        # obstacle_note) broke safe_dump (12-11, a look with no bin seen: np.float64 -> RepresenterError)

        (d / "scene.yaml").write_text(f"# eyes_scene.py {stamp}: {phrase!r} -> {chosen}. Robot frame, metres.\n"
                                      + yaml.safe_dump(_jsonable(meas.model_dump()), sort_keys=False))
    with st("write_marked"):
        mark_png(ov, chosen, d / "marked.png")
    with st("write_result"):
        add_result(saved, scene=str(d / "scene.yaml"), chosen=chosen, secs=round(time.time() - t0, 1),
                   segmenter=seg_name, vlm=vlm_said, physics=physics,
                   vlm_physics=asked, rehearsal_fail_safe=fail_safe, checks=ov.checks, say=check_say(ov.checks),
                   bin_absent=ov.bin is None)
    # the time each stage took (eyes/timing.py): result.json `stages` / `calls`, look.json `timings` / `calls`
    add_result(saved, stages=st.stages(), calls=st.calls(), stages_total=round(st.total(), 3),
               warm={"worker": warm, "worker_load_s": None if warm_load_s is None else round(warm_load_s, 3)})
    add_timings(saved, st.stages(), st.calls())
    print(f"scene: {d / 'scene.yaml'}  ({len(meas.items)} items)  picture: {d / 'marked.png'}  [{time.time() - t0:.1f} s]")
    print(st.summary())

    if chosen is None:
        why = "nothing matches" if not hits else f"{len(hits)} could be it: {', '.join(h.oid or '?' for h in hits)}"
        s1 = [c for c in ov.checks if c["id"] == "S1" and c["level"] in ("warn", "error")]
        if s1:  # nothing found, and the table rectangle left things on the plane out: say that, not just "no match"
            why += f"; but {len(s1[0].get('offenders', []))} thing(s) on the table were left out by the table outline"
        print(f"NOT CHOSEN ({why}): ask the person.")
        return 2
    if a.push:
        rd = f"{THOR_LOOKS}/{stamp}"
        subprocess.run(SSH + [THOR, f"mkdir -p {rd}"], check=True, timeout=30)
        subprocess.run(SCP + [str(d / "scene.yaml"), f"{THOR}:{rd}/"], check=True, timeout=30)
        print(f"on the Thor: python -m roplay.runtime.g2.pick_place {rd}/scene.yaml {chosen}")
    else:
        print(f"pick: python -m roplay.runtime.g2.pick_place {(d / 'scene.yaml').resolve()} {chosen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
