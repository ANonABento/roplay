"""The first stage of the Ray-Ban pipeline: a video-language model labels a recording.

Qwen3-VL-8B-Instruct (Apache-2.0; the cached copy and Person A's loader in ~/Workspace/Dae, read-only)
gets frames with their times and returns JSON the draft maker reads:

    {"takes": [{"start_s", "end_s", "item", "sam3_prompts": [...],
                "steps": [{"name": "reach|grasp|lift|carry|place|release|other", "start_s", "end_s"}],
                "what": {"part": "...", "approach": "from above|from the side|from the front|...",
                         "grip": "pinch|wrap|...", "placed": "..."},
                "success": true|false, "why": "...", "label": "<one line a person would write>"}]}

It (1) cuts a recording into takes and steps, (2) names the items and gives SAM 3 its prompts,
(3) says the coarse what (which part, from where, where it went), (4) judges success, (5) writes the
take's label. Geometry still checks every claim downstream (the draft maker's lift test).

Two steps, two interpreters:
    frames (hand_tracking_toolkit):  python vlm_label.py frames out/vlm/frames data/hot3d/aria/clip-0019*.tar --every 6
    label  (Dae env, GPU):           python vlm_label.py label out/vlm/frames out/vlm/labels.jsonl [--concat 4]
    score:                           python vlm_label.py score out/vlm/labels.jsonl out/hot3d_aria/rows_noise0.000_mesh.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROMPT_STRICT = """These are {n} frames from a first-person video (a camera on the person's glasses), in order, \
with their times in seconds.

Count a take ONLY if, in these frames, an object that starts out resting on the table is grasped by the hand and \
lifted off the table. An object that is already in the hand at the first frame, or is only touched, pushed or \
pointed at, is NOT a take.

Answer with JSON only:
{{"takes": [{{"start_s": <s>, "end_s": <s>,
   "item": "<short noun phrase naming the object, e.g. 'white mug', 'ranch dressing bottle'>",
   "sam3_prompts": ["<1-3 short phrases a segmenter can find it with, most specific first>"],
   "steps": [{{"name": "reach" | "grasp" | "lift" | "carry" | "place" | "release" | "other", "start_s": <s>, "end_s": <s>}}],
   "what": {{"part": "<which part of the object the hand took>",
             "approach": "from above" | "from the side" | "from the front" | "from behind",
             "grip": "pinch" | "wrap" | "other",
             "placed": "<where it went, or 'still held at the end'>"}},
   "success": true | false,
   "why": "<if not a success: why>",
   "label": "<one line>"}}]}}

If no object is picked up off the table in these frames, return {{"takes": []}}. Times must come from the frame \
times shown."""

PROMPT = """These are {n} frames from a first-person video (a camera on the person's glasses), in order, \
with their times in seconds. The person may pick up, move or put down objects on a table, or do nothing.

Answer with JSON only:
{{"takes": [{{"start_s": <s>, "end_s": <s>,
   "item": "<short noun phrase naming the object picked up, e.g. 'white mug', 'ranch dressing bottle'>",
   "sam3_prompts": ["<1-3 short phrases a segmenter can find it with, most specific first>"],
   "steps": [{{"name": "reach" | "grasp" | "lift" | "carry" | "place" | "release" | "other", "start_s": <s>, "end_s": <s>}}],
   "what": {{"part": "<which part of the object the hand took, e.g. 'the handle', 'the body near the top', 'the rim'>",
             "approach": "from above" | "from the side" | "from the front" | "from behind",
             "grip": "pinch" | "wrap" | "other",
             "placed": "<where it went, or 'still held at the end'>"}},
   "success": true | false,
   "why": "<if not a success: why>",
   "label": "<one line, e.g. 'pick up the white mug by its handle and hold it'>"}}]}}

A take is one object being picked up (and maybe put down). If nothing is picked up, return {{"takes": []}}. \
Times must come from the frame times shown."""

# Ray-Ban option 1: the glasses give the task's structure (items, steps, order, where, which hand), not grasps
PROMPT_TASK = """These are {n} frames from a first-person video (a camera on the person's glasses), in order, \
with their times in seconds. The person's own hands are seen from behind: the hand on the left of the image is \
their LEFT hand, on the right their RIGHT hand.

List what the hands do to objects, as steps in time order. Only count an object as picked if it starts out \
resting somewhere and is lifted. Answer with JSON only:
{{"steps": [{{"action": "pick" | "place" | "drop" | "open" | "close" | "scoop" | "pour" | "press" | "hold" | "hand_over" | "other",
   "item": "<short noun phrase naming the object>",
   "target": "<where it is put, or what it is put in or on; '' if none>",
   "hand": "left" | "right" | "both",
   "start_s": <s>, "end_s": <s>}}],
 "success": true | false,
 "label": "<one line describing the whole task>"}}

"place" = set down gently; "drop" = let go above the spot so it falls. If the hands do nothing to any object, \
return {{"steps": []}}. Times must come from the frame times shown."""


def frames(out_dir: str, tars, every: int = 6, size: int = 640, f: float = 300.0, roll: float = -90.0,
           stream: str = "214-1"):
    """Undistorted, upright frames of whole clips (no labels needed), every `every`-th at 30 fps."""
    import io
    import tarfile

    import cv2
    from PIL import Image
    from hand_tracking_toolkit import camera as htc
    from hand_tracking_toolkit.dataset import warp_image

    for t in tars:
        tar = tarfile.open(t)
        clip = Path(t).stem
        d = Path(out_dir) / clip
        d.mkdir(parents=True, exist_ok=True)
        ids = sorted({n.split(".")[0] for n in tar.getnames() if n[0].isdigit()})
        c = (size - 1) / 2
        for i, fid in enumerate(ids[::every]):
            cams = json.load(tar.extractfile(f"{fid}.cameras.json"))
            src = htc.from_json(cams[stream])
            Rz = np.eye(4)
            a = np.radians(roll)
            Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            dst = htc.PinholePlaneCameraModel(width=size, height=size, f=(f, f), c=(c, c), distort_coeffs=[],
                                              T_world_from_eye=np.asarray(src.T_world_from_eye) @ Rz)
            img = np.asarray(Image.open(io.BytesIO(tar.extractfile(f"{fid}.image_{stream}.jpg").read())).convert("RGB"))
            cv2.imwrite(str(d / f"{i:04d}.jpg"), cv2.cvtColor(warp_image(src, dst, img), cv2.COLOR_RGB2BGR))
        (d / "info.json").write_text(json.dumps({"clip": clip, "fps": 30.0 / every, "every": every}))
        tar.close()
        print("frames", clip, len(ids[::every]))


def label(frames_dir: str, out_path: str, n_frames: int = 16, concat: int = 1, max_new_tokens: int = 1500,
          strict: bool = False, task: bool = False):
    """Label each clip (or `concat` consecutive clips joined into one recording)."""
    import time

    from PIL import Image

    dae = Path.home() / "Workspace" / "Dae" / "src"
    sys.path.insert(0, str(dae))
    from vid2sim.backends import vlm_qwen as V

    cfg = V.VLMConfig(max_new_tokens=max_new_tokens)
    clips = sorted(p for p in Path(frames_dir).iterdir() if (p / "info.json").exists())
    groups = [clips[i:i + concat] for i in range(0, len(clips), concat)]
    done = {json.loads(line)["clips"][0] for line in open(out_path)} if Path(out_path).exists() else set()
    for g in groups:
        if g[0].name in done:
            continue
        fs, ts, t0 = [], [], 0.0
        for d in g:
            info = json.loads((d / "info.json").read_text())
            imgs = sorted(d.glob("*.jpg"))
            fs += imgs
            ts += [t0 + i / info["fps"] for i in range(len(imgs))]
            t0 += len(imgs) / info["fps"]
        idx = np.unique(np.linspace(0, len(fs) - 1, min(n_frames * concat, len(fs))).round().astype(int))
        content = []
        for i in idx:
            content.append({"type": "text", "text": f"t = {ts[i]:.1f} s:"})
            content.append({"type": "image", "image": Image.open(fs[i]).convert("RGB")})
        content.append({"type": "text", "text": (PROMPT_TASK if task else PROMPT_STRICT if strict else PROMPT).format(n=len(idx))})
        t1 = time.time()
        raw = V._ask(content, cfg)
        try:
            out = V.parse_json(raw)
        except ValueError:
            out = {"takes": [], "steps": [], "unparsed": raw[:500]}
        row = {"clips": [d.name for d in g], "clip_starts_s": [0.0] + list(np.cumsum([len(list(d.glob('*.jpg'))) / json.loads((d / 'info.json').read_text())['fps'] for d in g])[:-1]),
               "model": cfg.hf_repo, "frames_shown": len(idx), "wall_s": round(time.time() - t1, 1), **out}
        with open(out_path, "a") as fo:
            fo.write(json.dumps(row, default=float) + "\n")
        print(g[0].name, [(t.get("action"), t.get("item"), t.get("hand")) for t in out.get("steps", [])] if task
              else [t.get("item") for t in out.get("takes", [])], flush=True)


def _match(name: str, truth: str) -> bool:
    """A named item matches the dataset's name if they share a content word (singular, lower case)."""
    stop = {"the", "a", "an", "of", "with", "and", "small", "large", "white", "black", "red", "gray", "grey", "patterned"}
    w = lambda s: {x.rstrip("s") for x in s.lower().replace("-", " ").split() if x not in stop}  # noqa: E731
    syn = {"aria": {"glasses", "case", "box"}, "holder": {"holder", "stand", "pen", "cup"}, "flask": {"bottle", "thermos", "flask"},
           "pot": {"pot", "kettle", "moka", "coffee"}, "masher": {"masher", "utensil", "tool"}, "toy": {"toy", "puzzle", "cube", "block"},
           "food": {"box", "package", "food", "waffle"}, "plate": {"plate", "board", "tray"}, "can": {"can", "tin"}}
    a, b = w(name), w(truth)
    for t in list(b):
        b |= {x.rstrip("s") for x in syn.get(t, set())}
    return bool(a & b)


def score(labels_path: str, rows_path: str, fps: float = 30.0, rgb_rows: str = ""):
    """Against HOT3D: was a pick found where there is one (and none where there isn't), is the item
    named right, how far off is the grasp time, did it say success."""
    rows = {r["clip"]: r for r in map(json.loads, open(rows_path))}
    labs = [json.loads(line) for line in open(labels_path)]
    tp = fp = fn = tn = 0
    names, t_err, lab_rows = [], [], []
    for lab in labs:
        for clip, start in zip(lab["clips"], lab["clip_starts_s"]):
            r = rows.get(clip, {})
            is_pick = "skill" in r
            takes = [t for t in lab.get("takes", []) if start - 0.5 <= float(t.get("start_s", -1)) < start + 5.5]
            said = any(t.get("success") for t in takes)
            tp += is_pick and said
            fn += is_pick and not said
            fp += (not is_pick) and said
            tn += (not is_pick) and not said
            if is_pick and takes:
                t = takes[0]
                names.append((r["item"], t.get("item", ""), _match(t.get("item", ""), r["item"])))
                g = next((s for s in t.get("steps", []) if s.get("name") == "grasp"), None)
                if g is not None and "gt" in r:
                    t_err.append(abs(float(g["start_s"]) - start - r["gt"]["t_grasp"] / fps))
                lab_rows.append({"clip": clip, "item": r["item"], "vlm": t})
    n_pick = tp + fn
    if rgb_rows:  # the approach the model names vs the labelled hand's (its palm path's downward angle)
        tilt = {r["clip"]: r["person_tilt_deg"] for r in map(json.loads, open(rgb_rows)) if "person_tilt_deg" in r}
        agree = []
        for lr in lab_rows:
            if lr["clip"] in tilt:
                said_above = "above" in str((lr["vlm"].get("what") or {}).get("approach", "")).lower()
                agree.append(said_above == (tilt[lr["clip"]] > 45.0))
        print(f"  approach from above vs side agrees with the hand's path: {sum(agree)}/{len(agree)}")
    print(f"clips: {tp + fn + fp + tn}; picks {n_pick}, no pick {fp + tn}")
    print(f"  pick found: {tp}/{n_pick}; false picks on no-pick clips: {fp}/{fp + tn}")
    print(f"  item named right: {sum(m for *_, m in names)}/{len(names)}")
    if t_err:
        print(f"  grasp time error: median {np.median(t_err):.2f} s, <= 0.5 s {sum(e <= 0.5 for e in t_err)}/{len(t_err)}")
    for n in names:
        print("   ", n)
    return lab_rows


def score_task(labels_path: str, rows_path: str):
    """Task-structure labels (PROMPT_TASK) against HOT3D, one clip per label: a pick step where the clip has
    a pick off the table (and none where it hasn't), the item named, and the hand that did it (the
    labelled hand nearest the item at the grasp)."""
    rows = {r["clip"]: r for r in map(json.loads, open(rows_path))}
    tp = fp = fn = tn = 0
    hand_ok, name_ok, puts = [], [], Counter()
    for lab in map(json.loads, open(labels_path)):
        clip = lab["clips"][0]
        r = rows.get(clip, {})
        is_pick = "skill" in r
        picks = [s for s in lab.get("steps", []) if s.get("action") == "pick"]
        tp += is_pick and bool(picks)
        fn += is_pick and not picks
        fp += (not is_pick) and bool(picks)
        tn += (not is_pick) and not picks
        puts.update(s.get("action") for s in lab.get("steps", []) if s.get("action") in ("place", "drop"))
        if is_pick and picks:
            named = [s for s in picks if _match(s.get("item", ""), r["item"])]
            name_ok.append(bool(named))
            s = (named or picks)[0]
            hand_ok.append(s.get("hand") == r["side"])
    n = tp + fn
    print(f"clips {tp + fn + fp + tn}: pick found {tp}/{n}; false picks {fp}/{fp + tn}")
    print(f"  item named right {sum(name_ok)}/{len(name_ok)}; hand right {sum(hand_ok)}/{len(hand_ok)}"
          f" (left/right of the labelled grasping hand); puts said: {dict(puts)}")


def score_names(labels_path: str, gt_path: str):
    """Item names on DexYCB (one grasped YCB item per clip): named right, and was a take found at all."""
    gt = json.loads(Path(gt_path).read_text())
    ok, n, found = 0, 0, 0
    for lab in map(json.loads, open(labels_path)):
        truth = gt[lab["clips"][0]].split("_", 1)[1].replace("_", " ")
        takes = lab.get("takes", [])
        found += bool(takes)
        name = takes[0].get("item", "") if takes else ""
        m = _match(name, truth)
        ok += m
        n += 1
        print(f"   {truth:22s} -> {name!r} {'ok' if m else ''}")
    print(f"DexYCB: take found {found}/{n}, item named right {ok}/{n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("frames", "label", "score", "names", "task"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--n-frames", type=int, default=16)
    ap.add_argument("--strict", action="store_true", help="only takes that lift an object off the table")
    ap.add_argument("--task", action="store_true", help="label: task structure (steps with item, target, hand)")
    a = ap.parse_args()
    if a.mode == "frames":
        frames(a.args[0], a.args[1:], every=a.every)
    elif a.mode == "label":
        label(a.args[0], a.args[1], n_frames=a.n_frames, concat=a.concat, strict=a.strict, task=a.task)
    elif a.mode == "task":
        score_task(a.args[0], a.args[1])
    elif a.mode == "names":
        score_names(a.args[0], a.args[1])
    else:
        score(a.args[0], a.args[1], rgb_rows=a.args[2] if len(a.args) > 2 else "")
