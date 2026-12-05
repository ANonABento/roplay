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
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THOR = "agi@10.42.1.101"
SSH = ["ssh", "-i", str(Path.home() / ".ssh" / "id_ed25519_personal"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
SCP = ["scp", "-q", "-i", str(Path.home() / ".ssh" / "id_ed25519_personal"), "-o", "BatchMode=yes"]
THOR_LOOKS = "/data/roplay/eyes"
REPO = Path(__file__).resolve().parents[1]
# the code folder on the Thor that --grab runs capture_view.py from (robot-day step 0 sets ~/roplay_git)
THOR_ROOT = os.environ.get("ROPLAY_THOR_ROOT", "~/roplay_src").replace(str(Path.home()), "~", 1)  # "~" = the Thor's home


def grab(out: Path, label: str = "look") -> Path:
    """One head colour + depth frame and the joints from the robot (capture_view.py on the Thor)."""
    remote = f"{THOR_LOOKS}/raw"
    cmd = (f"source ~/app/env.sh ~/app >/dev/null 2>&1; cd {THOR_ROOT}/roplay/runtime/g2 && "
           f"python3 capture_view.py {remote} {shlex.quote(label)} --note eyes_scene")
    r = subprocess.run(SSH + [THOR, cmd], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise SystemExit(f"capture on the Thor failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    out.mkdir(parents=True, exist_ok=True)
    files = [f"{remote}/{label}_head_color.jpg", f"{remote}/{label}_head_depth.npy", f"{remote}/{label}.json"]
    subprocess.run(SCP + [f"{THOR}:{f}" for f in files] + [str(out)], check=True, timeout=60)
    return out / label  # capture_view layout: <label>_head_*.{jpg,npy} + <label>.json


def grab_local(out: Path, label: str = "look") -> Path:
    """The same capture, run on this machine (we are the Thor): capture_view.py from this checkout,
    under the robot's own env (~/app/env.sh) and system python3, not this venv."""
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(sys.prefix))
    py = os.environ.get("ROPLAY_CAPTURE_PY", "python3")
    cmd = (f"source ~/app/env.sh ~/app >/dev/null 2>&1; cd {shlex.quote(str(REPO / 'roplay/runtime/g2'))} && "
           f"{py} capture_view.py {shlex.quote(str(out.resolve()))} {shlex.quote(label)} --note eyes_scene")
    for attempt in (1, 2):  # the GDK can segfault (rc 139) in the capture: once more, then give up
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=60, env=env)
        if not r.returncode and (out / f"{label}_head_depth.npy").exists():
            return out / label
        if attempt == 1:
            print(f"capture failed (rc {r.returncode}): trying once more")
    raise SystemExit(f"capture here failed (rc {r.returncode}):\n{r.stdout[-800:]}\n{r.stderr[-800:]}")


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
    ap.add_argument("--side", nargs="*", default=[],
                    help="side looks of the same scene, head turned (capture_view.py --sweep: <dir>/look_yaw+0.60 ...): "
                         "their obstacles and views join the scene (eyes/sweep.py)")
    return ap


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.serve:
        return serve(a, list(sys.argv[1:] if argv is None else argv))
    if not a.args:
        ap.error("give a phrase")
    return look(ap, a)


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
        seg["load_s"] = time.perf_counter() - t0

    def handle(req):
        ap = parser()
        la = ap.parse_args(flags + [str(req.get("phrase") or "")])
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
        with st("capture"):
            look = grab_local(d / "raw") if a.local else grab(d / "raw")
        print(f"frame from the robot in {time.time() - t0:.1f} s")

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
    s = view.work_surface
    print(f"table: height {s.height:.3f} m, near edge {s.near_x:.3f} m{'' if s.near_edge_seen else ' (NOT SEEN: chassis fallback)'}"
          f"; bin {'none seen' if ov.bin is None else f'{ov.bin.pose[0]:.2f}, {ov.bin.pose[1]:+.2f}'}")
    for o in ov.objects:
        x, y = o.pose[:2]
        flags = " held" * o.held + (f" hidden by {','.join(o.occluded_by)}" if o.occluded_by else "")
        print(f"  {o.oid:7s} {o.label or '':4s} {o.shape:8s} x {x:.3f} y {y:+.3f}  "
              f"{o.extents[0] * 100:.1f} x {o.extents[1] * 100:.1f} x {o.extents[2] * 100:.1f} cm{flags}")
    if ov.scenery:
        print(f"  not items ({len(ov.scenery)}, their points stay obstacles): "
              + ", ".join(f"{o.oid} {why}" for o, why in ov.scenery))

    with st("vlm_check"):
        vlm, vlm_said = make_vlm(a.vlm)
    vlm = TimedVlm(vlm, st) if vlm is not None else None
    print(f"VLM: {vlm_said}")
    with st("find"):
        try:
            hits = find(ov, seg, phrase, vlm=vlm)
        except Exception as e:  # noqa: BLE001 -- a VLM failing mid-call: SAM 3 + geometry words alone
            if vlm is None:
                raise
            vlm_said += f"; FAILED in the call ({type(e).__name__}: {e}), found without it"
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
        side = [build_scene(load_head_frames(p)) for p in a.side]
    tt: dict = {}
    meas = to_tabletop(ov, named=named, side=side, timings=tt)
    st.update(tt, "tabletop_")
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
        (d / "scene.yaml").write_text(f"# eyes_scene.py {stamp}: {phrase!r} -> {chosen}. Robot frame, metres.\n"
                                      + yaml.safe_dump(meas.model_dump(), sort_keys=False))
    with st("write_marked"):
        mark_png(ov, chosen, d / "marked.png")
    with st("write_result"):
        add_result(saved, scene=str(d / "scene.yaml"), chosen=chosen, secs=round(time.time() - t0, 1),
                   segmenter=seg_name, vlm=vlm_said, physics=physics,
                   vlm_physics=asked, rehearsal_fail_safe=fail_safe)
    # the time each stage took (eyes/timing.py): result.json `stages` / `calls`, look.json `timings` / `calls`
    add_result(saved, stages=st.stages(), calls=st.calls(), stages_total=round(st.total(), 3),
               warm={"worker": warm, "worker_load_s": None if warm_load_s is None else round(warm_load_s, 3)})
    add_timings(saved, st.stages(), st.calls())
    print(f"scene: {d / 'scene.yaml'}  ({len(meas.items)} items)  picture: {d / 'marked.png'}  [{time.time() - t0:.1f} s]")
    print(st.summary())

    if chosen is None:
        why = "nothing matches" if not hits else f"{len(hits)} could be it: {', '.join(h.oid or '?' for h in hits)}"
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
