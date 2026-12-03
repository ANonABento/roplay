"""The eyes in place of the tape: a fresh head look -> the scene file pick_place takes, with the item
the person named picked out. Runs on the Mac (eyes venv: SAM 3 + Gemma); the frame comes from the
robot (read-only, nothing moves).

    E=~/.venvs/roplay-eyes/bin/python
    $E scripts/eyes_scene.py --grab "the red can"                  # fresh frame from the robot
    $E scripts/eyes_scene.py data/robot/a1/live2 "the red can"     # a saved look
    $E scripts/eyes_scene.py --grab "the mushroom" --push          # also copy the scene to the Thor

Then, on the Thor (the item name is printed, e.g. obj_3):
    python -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_3 [--real]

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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="+", help="[look] phrase  (with --grab: phrase only)")
    ap.add_argument("--grab", action="store_true", help="take a fresh head frame from the robot first")
    ap.add_argument("--vlm", default="mlx", help="mlx (Gemma on the Mac), an OpenAI-style chat URL, or none")
    ap.add_argument("--out", default="out/eyes")
    ap.add_argument("--push", action="store_true", help=f"copy scene.yaml to the Thor ({THOR_LOOKS}/<stamp>/)")
    a = ap.parse_args(argv)
    if a.grab:
        look, phrase = None, " ".join(a.args)
    elif len(a.args) >= 2:
        look, phrase = a.args[0], " ".join(a.args[1:])
    else:
        ap.error("give a look and a phrase, or --grab and a phrase")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path(a.out) / stamp
    t0 = time.time()
    if a.grab:
        look = grab(d / "raw")
        print(f"frame from the robot in {time.time() - t0:.1f} s")

    from roplay.perception.eyes.objects import find, look_objects, to_tabletop
    from roplay.perception.eyes.record import add_result, save_look
    from roplay.perception.eyes.scene import build_scene, load_head_frames
    from roplay.perception.eyes.segment import MlxSam3

    seg = MlxSam3()
    view = build_scene(load_head_frames(look))
    ov = look_objects(view, seg)
    s = view.work_surface
    print(f"table: height {s.height:.3f} m, near edge {s.near_x:.3f} m{'' if s.near_edge_seen else ' (NOT SEEN: chassis fallback)'}"
          f"; bin {'none seen' if ov.bin is None else f'{ov.bin.pose[0]:.2f}, {ov.bin.pose[1]:+.2f}'}")
    for o in ov.objects:
        x, y = o.pose[:2]
        flags = " held" * o.held + (f" hidden by {','.join(o.occluded_by)}" if o.occluded_by else "")
        print(f"  {o.oid:7s} {o.label or '':4s} {o.shape:8s} x {x:.3f} y {y:+.3f}  "
              f"{o.extents[0] * 100:.1f} x {o.extents[1] * 100:.1f} x {o.extents[2] * 100:.1f} cm{flags}")

    vlm = None
    if a.vlm == "mlx":
        from roplay.perception.eyes.vlm import MlxVlm

        vlm = MlxVlm()
    elif a.vlm != "none":
        from roplay.perception.eyes.vlm import ChatVlm

        vlm = ChatVlm(a.vlm)
    hits = find(ov, seg, phrase, vlm=vlm)
    chosen = hits[0].oid if len(hits) == 1 and hits[0].oid else None
    for h in hits:
        print(f"  find {phrase!r}: {h.oid or '-'} {h.score:.2f}  {h.why}")

    meas = to_tabletop(ov)
    saved = save_look(ov, d, tag="look", phrase=phrase, hits=hits, chosen=chosen)
    (d / "scene.yaml").write_text(f"# eyes_scene.py {stamp}: {phrase!r} -> {chosen}. Robot frame, metres.\n"
                                  + yaml.safe_dump(meas.model_dump(), sort_keys=False))
    mark_png(ov, chosen, d / "marked.png")
    add_result(saved, scene=str(d / "scene.yaml"), chosen=chosen, secs=round(time.time() - t0, 1))
    print(f"scene: {d / 'scene.yaml'}  ({len(meas.items)} items)  picture: {d / 'marked.png'}  [{time.time() - t0:.1f} s]")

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
        print(f"pick: python -m roplay.runtime.g2.pick_place {d / 'scene.yaml'} {chosen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
