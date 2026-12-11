"""The eyes bench: the whole look (scene -> segmenter -> objects -> tidy -> find) run offline on the saved
12-05 real looks, timed per stage (capture excluded), and scored against per-look labels. Every change to
the eyes (a segmenter engine, a depth source, a speed fix) must pass it: same or better scores.

    # labels (once; semi-automatic: today's saved masks + the checked labels_1205.yaml, fixed by eye)
    python scripts/eyes_bench.py labels                      # writes data/robot/eyes/labels_v1/<stamp>.json
    python scripts/eyes_bench.py sheets out/bench/sheets     # contact sheets of the labels, to check by eye

    # a run: one engine combination over all labelled looks -> out/bench/<name>.json + masks
    python scripts/eyes_bench.py run --seg replay   --name replay    # the saved masks (no model): geometry only
    python scripts/eyes_bench.py run --seg torch    --name torch     # SAM 3 on torch (today's engine)
    python scripts/eyes_bench.py run --seg trt      --name trt       # SAM 3 TensorRT (eyes/segment_trt.py)
    python scripts/eyes_bench.py run --seg torch --depth lingbot --name torch_lingbot
    python scripts/eyes_bench.py compare torch trt                   # mask IoU per object + score deltas

Per look it reports:
    table      the work surface's height and tilt; error vs the label's height (labels: the 12-05 table, one
               height for the day, checked across the looks; no tape on 12-05)
    bin        found (an object labelled bin within 12 cm of the label), its tub rim vs the real tub
    target     find(phrase) picked one object and it is the labelled item (asking counts right where the label
               says asking is right); `t_iou` = mask IoU of the picked object vs the label's mask
    items      labelled items found (x-y within 5 cm), their mask IoU; `extra` = items (after tidy) that are no
               labelled thing (fragments, clutter); `pieces` = other objects lying mostly on a labelled thing's
               mask (the same thing in fragments)
    centre     the target's centre vs the grasp-proven centre (where a real grasp held it), and the cube's size
               vs its known 7.3-7.6 cm; the bin's rim vs 37.5 x 27.5 cm
    holes      share of the target's mask pixels without a depth reading
    stages     seconds per stage (scene_*, objects_*, find; seg_* = segmenter calls) and the one-off loads
               (load_seg, load_robot: paid once per process, i.e. once per look in a one-shot run)

Labels: data/robot/eyes/labels_v1/<stamp>.json (masks run-length coded, see rle_encode). Looks: --root
(default ~/roplay_agents/looks1205: <stamp>/<stamp_ms>_look/ with head_color.jpg, head_depth.npy, pose_tf.json,
look.json, masks.npz).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ROPLAY_LOOKS_1205", Path.home() / "roplay_agents" / "looks1205"))
LABELS = REPO / "data" / "robot" / "eyes" / "labels_v1"
OUT = REPO / "out" / "bench"
MATCH_M = 0.05  # m: a seen item this close (x-y) to a labelled one is it
BIN_MATCH_M = 0.12
TABLE_TOL_M = 0.01
CUBE_M = (0.073, 0.076)
BIN_RIM_M = (0.375, 0.275)
# The bench gate (see docs/research/vision_run1.md): what a new engine must keep, over the labelled looks.
GATE = dict(target_right_min=0.92, items_recall_min=0.96, bin_found_min=0.92, extra_per_look_max=0.10,
            table_err_max_m=0.01, centre_err_max_m=0.012, cube_size_err_mean_max_m=0.004,
            bin_rim_err_mean_max_m=0.012, target_iou_mean_min=0.80)


# --- masks as small json ---------------------------------------------------------------------------
def rle_encode(m: np.ndarray) -> Dict:
    """Bool HxW -> {"size": [H, W], "counts": [run, run, ...]} (row-major, runs alternate 0s then 1s)."""
    f = np.asarray(m, bool).ravel()
    edges = np.flatnonzero(np.diff(f.astype(np.int8))) + 1
    bounds = np.concatenate([[0], edges, [f.size]])
    runs = np.diff(bounds).tolist()
    if f.size and f[0]:
        runs = [0] + runs
    return {"size": list(m.shape), "counts": [int(r) for r in runs]}


def rle_decode(r: Dict) -> np.ndarray:
    H, W = r["size"]
    vals = np.zeros(len(r["counts"]), bool)
    vals[1::2] = True
    return np.repeat(vals, r["counts"]).reshape(H, W)


def iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# --- looks and labels ------------------------------------------------------------------------------
def find_looks(root: Path = ROOT) -> Dict[str, Path]:
    out = {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        looks = sorted(d.glob("*_look"))
        if looks:
            out[d.name] = looks[0]
    return out


def load_labels(path: Path = LABELS) -> Dict[str, Dict]:
    out = {}
    for f in sorted(Path(path).glob("*.json")):
        lab = json.loads(f.read_text())
        for it in lab.get("items", []):
            if it.get("mask"):
                it["mask_arr"] = rle_decode(it["mask"])
        if lab.get("bin") and lab["bin"].get("mask"):
            lab["bin"]["mask_arr"] = rle_decode(lab["bin"]["mask"])
        out[lab["stamp"]] = lab
    return out


def make_labels(root: Path, out: Path, old: Path) -> None:
    """Labels from the checked labels_1205.yaml (what is on the table, the bin, the phrase's item, grasp
    centres) and each look's saved masks (the oid it names). Fixes by eye go in FIXES (re-run to apply)."""
    import yaml

    from roplay.perception.eyes.record import replay_look

    lab = yaml.safe_load(Path(old).read_text())
    out.mkdir(parents=True, exist_ok=True)
    heights = {}
    rows = {}
    for stamp, d in find_looks(root).items():
        lk = (lab.get("looks") or {}).get(stamp)
        if lk is None:
            print(f"{stamp}: no label in {old.name}: skipped")
            continue
        ov, look = replay_look(d)
        masks = look["masks"]
        s = ov.scene.work_surface
        heights[stamp] = float(s.height)
        fix = FIXES.get(stamp, {})
        items = []
        for it in lk.get("items") or []:
            m = masks.get(it.get("oid")) if it.get("oid") else None
            e = dict(name=it["name"], kind=it.get("kind"), xy=it["xy"])
            if m is not None:
                e["mask"] = rle_encode(m)
                e["mask_from"] = f"12-05 live SAM 3 mask {it['oid']}"
            items.append(e)
        b = fix.get("bin", lk.get("bin"))
        bin_ = None
        if b is not None:
            bin_ = dict(xy=b["xy"])
            bos = fix.get("bin_oids") or ([b["oid"]] if b.get("oid") else [])
            if bos and all(k in masks for k in bos):
                bin_["mask"] = rle_encode(np.logical_or.reduce([masks[k] for k in bos]))
                bin_["mask_from"] = f"12-05 live SAM 3 mask {'+'.join(bos)}"
        rows[stamp] = dict(stamp=stamp, look=f"{stamp}/{d.name}", phrase=look.get("phrase") or lk.get("phrase"),
                           items=items, bin=bin_, target=lk.get("target"), ask_ok=bool(lk.get("ask_ok")),
                           also=lk.get("also") or [], grasp=lk.get("grasp"), ignore_y_min=lab.get("ignore_y_min"),
                           notes=[n for n in (lk.get("unsure"), fix.get("note")) if n])
    med = float(np.median(list(heights.values())))
    for stamp, r in rows.items():
        r["table"] = dict(height_m=round(med, 4), source=f"median of the {len(heights)} looks' work surface "
                          f"(12-05, one table; spread {min(heights.values()):.4f}-{max(heights.values()):.4f} m); no tape")
        (out / f"{stamp}.json").write_text(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"{len(rows)} labels -> {out}; table {med:.4f} m (looks {min(heights.values()):.4f}-{max(heights.values()):.4f})")


# By-eye corrections after the contact sheets (2026-12-06): stamp -> {"bin": {...}, "bin_oids": [...], "note": ...}
FIXES: Dict[str, Dict] = {
    # the dark tub is there (the cube sits in it); labels_1205 had no bin: its live mask obj_2 (0.925, -0.019)
    "20261205_123907": dict(bin=dict(xy=[0.9251, -0.0195], oid="obj_2"),
                            note="dark tub, cube inside it: bin label added (live obj_2)"),
    # the dark tub pushed left, seen live as three pieces: the label mask is their union
    "20261205_144228": dict(bin=dict(xy=[0.93, 0.10]), bin_oids=["obj_1", "obj_6", "obj_8"],
                            note="dark tub in three live pieces (obj_1+obj_6+obj_8): label mask = their union"),
}


def sheets(labels: Dict[str, Dict], root: Path, out: Path, per: int = 4) -> None:
    from PIL import Image, ImageDraw

    looks = find_looks(root)
    out.mkdir(parents=True, exist_ok=True)
    pics = []
    for stamp, lab in labels.items():
        img = np.asarray(Image.open(looks[stamp] / "head_color.jpg").convert("RGB")).copy()
        for it in lab["items"]:
            if "mask_arr" in it:
                img[it["mask_arr"]] = (img[it["mask_arr"]] * 0.4 + np.array([255, 40, 40]) * 0.6).astype(np.uint8)
        if lab.get("bin") and "mask_arr" in lab["bin"]:
            m = lab["bin"]["mask_arr"]
            img[m] = (img[m] * 0.5 + np.array([60, 60, 255]) * 0.5).astype(np.uint8)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, 260, 14), fill=(0, 0, 0))
        dr.text((3, 2), f"{stamp} '{lab['phrase']}' {'; '.join(lab['notes'])[:30]}", fill=(255, 255, 255))
        pics.append(im)
    for k in range(0, len(pics), per):
        g = pics[k:k + per]
        w, h = g[0].size
        sh = Image.new("RGB", (2 * w, 2 * h))
        for i, im in enumerate(g):
            sh.paste(im, ((i % 2) * w, (i // 2) * h))
        sh.save(out / f"labels_{k // per:02d}.png")
    print(f"{len(pics)} looks -> {out}")


# --- engines -----------------------------------------------------------------------------------------
def make_seg(kind: str):
    if kind == "replay":
        return None
    from roplay.perception.eyes.segment import make_segmenter

    return make_segmenter(kind)


def depth_source(kind: str):
    """frames -> frames with the depth replaced (sensor: as is)."""
    if kind == "sensor":
        return None
    from roplay.perception.eyes.depth import make_depth

    return make_depth(kind)


# --- one look ----------------------------------------------------------------------------------------
def run_look(d: Path, lab: Dict, seg, depth, stages_cls, timed_seg_cls) -> Dict:
    from roplay.perception.eyes.objects import bin_meas, find
    from roplay.perception.eyes.record import load_look
    from roplay.perception.eyes.scene import build_scene

    st = stages_cls()
    frames, look = load_look(d)
    if depth is not None:
        with st("depth"):
            frames = depth(frames)
    view = build_scene(frames)
    st.update(view.timings, "scene_")
    phrase = lab["phrase"]
    if seg is None:  # the saved masks: geometry only (what record.replay_look does), and the live choice
        from roplay.perception.eyes.objects import objects_from_masks
        from roplay.perception.eyes.tidy import tidy

        t0 = time.perf_counter()
        flat = [o["oid"] for o in look["objects"] + look.get("scenery", []) if o.get("flat")]
        ov = objects_from_masks(view, look["masks"], look.get("bin"), flat)
        ov.tidy_note = tidy(ov)
        st.add("objects_replay", time.perf_counter() - t0)
        chosen = look.get("chosen")
        hits_s = []
    else:
        from roplay.perception.eyes.objects import look_objects

        tseg = timed_seg_cls(seg, st)
        ov = look_objects(view, tseg)
        st.update(ov.timings, "objects_")
        with st("find"):
            hits = find(ov, tseg, phrase, vlm=None)
        chosen = hits[0].oid if len(hits) == 1 and hits[0].oid else None
        hits_s = [(h.oid, round(h.score, 3), h.why) for h in hits]
    # the hand-over the live look makes next (eyes_scene.py: to_tabletop -> scene.yaml: items, obstacles, views)
    from roplay.perception.eyes.objects import RELATIONS, to_tabletop

    named = {chosen: phrase} if chosen and not RELATIONS.search(phrase.lower()) else {}
    tt: Dict[str, float] = {}
    meas = to_tabletop(ov, named=named, timings=tt)
    st.update(tt, "tabletop_")
    return dict(ov=ov, chosen=chosen, hits=hits_s, stages=st.stages(), calls=st.calls(), bin_meas=bin_meas,
                depth=frames.depth_median(), seen_boxes=int((meas.obstacle_note or {}).get("seen_boxes", 0)))


def score(lab: Dict, res: Dict, d: Path) -> Dict:
    ov, chosen = res["ov"], res["chosen"]
    s = ov.scene.work_surface
    out = dict(stamp=lab["stamp"], phrase=lab["phrase"], chosen=chosen, hits=res["hits"])
    out["table_h"] = round(float(s.height), 4)
    out["table_err"] = round(abs(float(s.height) - lab["table"]["height_m"]), 4)
    n = np.asarray(s.normal, float)
    out["table_tilt_deg"] = round(math.degrees(math.acos(min(1.0, abs(n[2]) / np.linalg.norm(n)))), 2)
    items = [o for o in ov.objects if o.label != "bin"]
    truth = lab["items"]
    y_min = lab.get("ignore_y_min")
    also = lab.get("also") or []

    # items: nearest-first matching by x-y
    pairs = sorted((_dist(o.pose[:2], t["xy"]), i, j) for i, o in enumerate(items) for j, t in enumerate(truth))
    up, ut, match = set(), set(), {}
    for dd, i, j in pairs:
        if dd <= MATCH_M and i not in up and j not in ut:
            up.add(i), ut.add(j)
            match[j] = i
    out["truth"], out["found"] = len(truth), len(match)
    out["missed"] = [truth[j]["name"] for j in range(len(truth)) if j not in match]
    out["item_iou"] = [round(iou(items[match[j]].mask, truth[j].get("mask_arr")), 3) for j in sorted(match)
                       if truth[j].get("mask_arr") is not None]

    def dont_care(o):
        return (y_min is not None and o.pose[1] >= y_min) or any(_dist(o.pose[:2], q["xy"]) <= MATCH_M for q in also)

    out["extra"] = [o.oid for i, o in enumerate(items) if i not in up and not dont_care(o)]
    # pieces: objects (not the matched one) mostly lying on a labelled thing's mask
    lab_masks = [t.get("mask_arr") for t in truth] + [(lab.get("bin") or {}).get("mask_arr")]
    matched_oids = {items[i].oid for i in match.values()}
    bo = ov.bin
    if bo is not None:
        matched_oids.add(bo.oid)
    pieces = 0
    for o in ov.objects:
        if o.oid in matched_oids or not o.mask.any():
            continue
        if any(m is not None and (o.mask & m).sum() > 0.5 * o.mask.sum() for m in lab_masks):
            pieces += 1
    out["pieces"] = pieces
    out["n_objects"] = len(ov.objects)
    out["n_scenery"] = len(ov.scenery or [])
    out["scenery"] = [[o.oid, [round(float(o.pose[0]), 3), round(float(o.pose[1]), 3)], why] for o, why in (ov.scenery or [])]

    # the bin
    lb = lab.get("bin")
    if lb is None:
        out["bin_found"] = None
        out["bin_extra"] = bo is not None
    else:
        bm = res["bin_meas"](bo, ov.scene.T_color[:3, 3]) if bo is not None else None
        out["bin_found"] = bool(bm is not None and _dist((bm.x, bm.y), lb["xy"]) <= BIN_MATCH_M)
        out["bin_extra"] = False
        if out["bin_found"]:
            rim = sorted([float(v) for v in bm.size[:2]], reverse=True)
            out["bin_rim"] = [round(v, 4) for v in rim]
            out["bin_rim_err"] = round(max(abs(a - b) for a, b in zip(rim, BIN_RIM_M)), 4)
            out["bin_xy_err"] = round(_dist((bm.x, bm.y), lb["xy"]), 4)
            if lb.get("mask_arr") is not None:
                out["bin_iou"] = round(iou(bo.mask, lb["mask_arr"]), 3)

    # the target: find()'s pick
    tgt = lab.get("target")
    by_oid = {o.oid: o for o in items}
    if chosen is None:
        out["target_ok"] = bool(lab.get("ask_ok")) or tgt is None
        out["target_why"] = "asked" + (" (right to)" if out["target_ok"] else " (should have chosen)")
    elif chosen not in by_oid:
        out["target_ok"], out["target_why"] = False, f"{chosen} is no item after tidy"
    elif tgt is None:
        out["target_ok"], out["target_why"] = False, f"chose {chosen}, the phrase means nothing there"
    else:
        dd = _dist(by_oid[chosen].pose[:2], truth[tgt]["xy"])
        out["target_ok"] = dd <= MATCH_M
        out["target_why"] = f"{chosen} {dd * 100:.1f} cm from the label"
        if truth[tgt].get("mask_arr") is not None:
            out["target_iou"] = round(iou(by_oid[chosen].mask, truth[tgt]["mask_arr"]), 3)

    # the target as seen (matched by place): centre, size, holes
    if tgt is not None and tgt in match:
        o = items[match[tgt]]
        g = lab.get("grasp")
        if g:
            out["centre_err"] = round(_dist(o.pose[:2], g["xy"]), 4)
        out["xy_vs_label"] = round(_dist(o.pose[:2], truth[tgt]["xy"]), 4)
        if truth[tgt].get("kind") == "cube":
            out["cube_extents"] = [round(float(e), 4) for e in o.extents]
            out["cube_size_err"] = round(max(max(0.0, CUBE_M[0] - e, e - CUBE_M[1]) for e in o.extents), 4)
        dep = res.get("depth")
        dep = np.load(Path(d) / "head_depth.npy") if dep is None else dep  # the depth this run used
        if dep.shape == o.mask.shape and o.mask.any():
            out["holes"] = round(float((dep[o.mask] == 0).mean()), 4)
        out["target_pts"] = int(len(o.points))
    out["seen_boxes"] = res.get("seen_boxes")
    if res.get("depth") is not None:
        out["holes_image"] = round(float((res["depth"] == 0).mean()), 4)
    out["stages"] = res["stages"]
    out["calls"] = res["calls"]
    return out


def summary(rows: List[Dict], loads: Dict) -> Dict:
    n = len(rows)
    mean = lambda xs: round(float(np.mean(xs)), 4) if xs else None  # noqa: E731
    pick = lambda k: [r[k] for r in rows if r.get(k) is not None]  # noqa: E731
    bins = [r["bin_found"] for r in rows if r["bin_found"] is not None]
    truth = sum(r["truth"] for r in rows)
    st: Dict[str, List[float]] = {}
    for r in rows:
        for k, v in r["stages"].items():
            st.setdefault(k, []).append(v)
    per_look = [sum(r["stages"].values()) for r in rows]
    return dict(
        looks=n, target_right=round(sum(r["target_ok"] for r in rows) / n, 3),
        target_iou_mean=mean(pick("target_iou")), target_iou_min=min(pick("target_iou"), default=None),
        items_recall=round(sum(r["found"] for r in rows) / truth, 3) if truth else None,
        item_iou_mean=mean([v for r in rows for v in r["item_iou"]]),
        extra=sum(len(r["extra"]) for r in rows), extra_per_look=round(sum(len(r["extra"]) for r in rows) / n, 3),
        pieces=sum(r["pieces"] for r in rows), objects_per_look=mean(pick("n_objects")),
        bin_found=round(sum(bins) / len(bins), 3) if bins else None, bin_extra=sum(bool(r["bin_extra"]) for r in rows),
        bin_iou_mean=mean(pick("bin_iou")), bin_rim_err_mean=mean(pick("bin_rim_err")), bin_rim_err_max=max(pick("bin_rim_err"), default=None),
        table_err_max=max(pick("table_err"), default=None), table_tilt_mean=mean(pick("table_tilt_deg")),
        centre_err=pick("centre_err"), centre_err_max=max(pick("centre_err"), default=None),
        cube_size_err_mean=mean(pick("cube_size_err")), cube_size_err_max=max(pick("cube_size_err"), default=None),
        holes_mean=mean(pick("holes")), holes_image_mean=mean(pick("holes_image")),
        seen_boxes_mean=mean(pick("seen_boxes")),
        look_s_mean=round(float(np.mean(per_look)), 3), look_s_max=round(float(np.max(per_look)), 3),
        stage_mean={k: round(float(np.mean(v)), 4) for k, v in sorted(st.items(), key=lambda kv: -np.mean(kv[1]))},
        loads=loads)


def gate(sm: Dict, g: Dict = GATE) -> List[str]:
    chk = [("target_right", ">=", "target_right_min"), ("items_recall", ">=", "items_recall_min"),
           ("bin_found", ">=", "bin_found_min"), ("extra_per_look", "<=", "extra_per_look_max"),
           ("table_err_max", "<=", "table_err_max_m"), ("centre_err_max", "<=", "centre_err_max_m"),
           ("cube_size_err_mean", "<=", "cube_size_err_mean_max_m"), ("bin_rim_err_mean", "<=", "bin_rim_err_mean_max_m"),
           ("target_iou_mean", ">=", "target_iou_mean_min")]
    bad = []
    for k, op, gk in chk:
        v = sm.get(k)
        if v is None:
            continue
        if (op == ">=" and v < g[gk]) or (op == "<=" and v > g[gk]):
            bad.append(f"{k} {v} (gate {op} {g[gk]})")
    return bad


def _cm(v) -> str:
    return "-" if v is None else f"{v * 100:.1f}"


def table(rows: List[Dict]) -> str:
    h = (f"{'look':16s} {'tbl cm':>6s} {'obj':>3s} {'found':>5s} {'xtra':>4s} {'pcs':>3s} {'bin':>4s} {'rim':>4s} "
         f"{'b.iou':>5s} {'target':>6s} {'t.iou':>5s} {'ctr':>4s} {'cube':>4s} {'holes':>5s} {'look s':>6s}  note")
    lines = [h, "-" * len(h)]
    for r in rows:
        b = "-" if r["bin_found"] is None else ("yes" if r["bin_found"] else "NO")
        note = [] if r["target_ok"] else [r["target_why"]]
        if r["extra"]:
            note.append("extra " + ",".join(r["extra"]))
        holes = "-" if r.get("holes") is None else f"{r['holes'] * 100:.0f}%"
        lines.append(
            f"{r['stamp']:16s} {_cm(r['table_err']):>6s} {r['n_objects']:3d} {r['found']:3d}/{r['truth']:<1d} {len(r['extra']):4d} "
            f"{r['pieces']:3d} {b:>4s} {_cm(r.get('bin_rim_err')):>4s} {r.get('bin_iou', 0):5.2f} "
            f"{'ok' if r['target_ok'] else 'WRONG':>6s} {r.get('target_iou', 0):5.2f} {_cm(r.get('centre_err')):>4s} "
            f"{_cm(r.get('cube_size_err')):>4s} {holes:>5s} "
            f"{sum(r['stages'].values()):6.2f}  {'; '.join(note)}")
    return "\n".join(lines)


class SyncSeg:
    """A segmenter whose calls wait for the GPU before returning (--sync): each call's time is its own, not
    hidden in the next stage that touches the GPU (CUDA calls return before the work is done)."""

    def __init__(self, seg):
        import torch

        self.seg, self.sync = seg, torch.cuda.synchronize

    def encode(self, rgb):
        out = self.seg.encode(rgb)
        self.sync()
        return out

    def boxes(self, enc, boxes, points=None):
        out = self.seg.boxes(enc, boxes, points)
        self.sync()
        return out

    def text(self, enc, phrase, threshold=0.3):
        out = self.seg.text(enc, phrase, threshold)
        self.sync()
        return out


def run(a) -> int:
    import torch  # noqa: F401  (before the eyes: cuda init order)

    from roplay.perception.eyes.scene import PROFILE, _Robot
    from roplay.perception.eyes.timing import Stages, TimedSegmenter

    labels = load_labels(Path(a.labels))
    looks = find_looks(Path(a.root))
    stamps = [s for s in labels if s in looks and (not a.looks or s in a.looks)]
    loads = {}
    t0 = time.perf_counter()
    seg = make_seg(a.seg)
    loads["load_seg"] = round(time.perf_counter() - t0, 2)
    if seg is not None and a.sync:
        seg = SyncSeg(seg)
    t0 = time.perf_counter()
    depth = depth_source(a.depth)
    loads["load_depth"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    _Robot.get(PROFILE).self_filter
    loads["load_robot"] = round(time.perf_counter() - t0, 2)
    if seg is not None and not a.cold:  # warm-up as the warm worker does (kernels, autotune): off the looks
        t0 = time.perf_counter()
        rgb = np.random.default_rng(0).integers(0, 255, (400, 640, 3), dtype=np.uint8)
        enc = seg.encode(rgb)
        seg.text(enc, "person")
        seg.boxes(enc, [(200, 100, 440, 300)])
        from roplay.perception.eyes.obstacles import robot_points

        robot_points({})
        loads["warm_up"] = round(time.perf_counter() - t0, 2)
    print(f"loads: {loads}", flush=True)
    out_dir = OUT / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in stamps:
        d = looks[s]
        res = run_look(d, labels[s], seg, depth, Stages, TimedSegmenter)
        r = score(labels[s], res, d)
        rows.append(r)
        ov = res["ov"]
        np.savez_compressed(out_dir / f"{s}.npz", **{o.oid: np.packbits(o.mask) for o in ov.objects},
                            _shape=np.array(ov.scene.frames.color.shape[:2]),
                            _meta=np.frombuffer(json.dumps(dict(
                                chosen=res["chosen"], bin=ov.bin.oid if ov.bin is not None else None,
                                xy={o.oid: [float(o.pose[0]), float(o.pose[1])] for o in ov.objects})).encode(), np.uint8))
        print(f"  {s}: target {'ok' if r['target_ok'] else 'WRONG'} iou {r.get('target_iou', 0):.2f}, bin "
              f"{r['bin_found']}, extra {len(r['extra'])}, {sum(r['stages'].values()):.2f} s", flush=True)
    sm = summary(rows, loads)
    sm["seg"], sm["depth"] = a.seg, a.depth
    if torch.cuda.is_available():
        sm["gpu_max_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print()
    print(table(rows))
    print()
    print("summary: " + json.dumps({k: v for k, v in sm.items() if k != "stage_mean"}))
    print("stages (mean s per look): " + ", ".join(f"{k} {v:.3f}" for k, v in sm["stage_mean"].items() if v >= 0.01))
    bad = gate(sm)
    print("gate: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
    (OUT / f"{a.name}.json").write_text(json.dumps(dict(summary=sm, gate=GATE, gate_failed=bad, looks=rows), indent=1))
    print(f"-> {OUT / (a.name + '.json')}")
    return 1 if (a.gate and bad) else 0


def _load_masks(f: Path):
    z = np.load(f)
    H, W = z["_shape"]
    meta = json.loads(bytes(z["_meta"]).decode())
    return {k: np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in z.files if not k.startswith("_")}, meta


def compare(a) -> int:
    """Mask agreement between two runs (objects paired greedily by mask IoU), and the score deltas."""
    A, B = json.loads((OUT / f"{a.a}.json").read_text()), json.loads((OUT / f"{a.b}.json").read_text())
    ious, chosen_iou, same_choice, unpaired = [], [], 0, 0
    lines = []
    for ra in A["looks"]:
        s = ra["stamp"]
        rb = next((r for r in B["looks"] if r["stamp"] == s), None)
        if rb is None:
            continue
        ma, meta_a = _load_masks(OUT / a.a / f"{s}.npz")
        mb, meta_b = _load_masks(OUT / a.b / f"{s}.npz")
        pairs = sorted(((iou(ma[i], mb[j]), i, j) for i in ma for j in mb), reverse=True)
        ua, ub, look_ious = set(), set(), []
        for v, i, j in pairs:
            if v > 0.1 and i not in ua and j not in ub:
                ua.add(i), ub.add(j)
                look_ious.append(v)
        unpaired += (len(ma) - len(ua)) + (len(mb) - len(ub))
        ious += look_ious
        ca, cb = meta_a.get("chosen"), meta_b.get("chosen")
        ci = iou(ma.get(ca), mb.get(cb)) if ca and cb else None
        if ci is not None:
            chosen_iou.append(ci)
        same_choice += int(ra["target_ok"] == rb["target_ok"])
        lines.append(f"  {s}: objects {len(ma)}/{len(mb)}, paired IoU mean {np.mean(look_ious) if look_ious else 0:.3f}, "
                     f"chosen IoU {'-' if ci is None else f'{ci:.3f}'}, target {ra['target_ok']}/{rb['target_ok']}")
    print("\n".join(lines))
    print(f"paired masks: {len(ious)}, IoU mean {np.mean(ious):.3f}, median {np.median(ious):.3f}, >=0.9: "
          f"{np.mean(np.array(ious) >= 0.9) * 100:.0f} %; unpaired {unpaired}; chosen-object IoU mean "
          f"{np.mean(chosen_iou) if chosen_iou else float('nan'):.3f} (min {min(chosen_iou) if chosen_iou else float('nan'):.3f}); "
          f"same target verdict {same_choice}/{len(A['looks'])}")
    sa, sb = A["summary"], B["summary"]
    for k in ("target_right", "target_iou_mean", "items_recall", "item_iou_mean", "extra_per_look", "pieces",
              "bin_found", "bin_iou_mean", "bin_rim_err_mean", "table_err_max", "centre_err_max", "cube_size_err_mean",
              "holes_mean", "holes_image_mean", "seen_boxes_mean", "look_s_mean"):
        print(f"  {k:20s} {sa.get(k)!s:>10s} {sb.get(k)!s:>10s}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--out", default=str(LABELS))
    p.add_argument("--old", default=str(REPO / "data" / "robot" / "eyes" / "labels_1205.yaml"))
    p = sub.add_parser("sheets")
    p.add_argument("out")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--labels", default=str(LABELS))
    p = sub.add_parser("run")
    p.add_argument("--seg", default="replay", help="replay (saved masks) | torch | trt | ... (make_segmenter)")
    p.add_argument("--depth", default="sensor", help="sensor | lingbot")
    p.add_argument("--name", default=None)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--labels", default=str(LABELS))
    p.add_argument("--looks", nargs="*", default=None)
    p.add_argument("--cold", action="store_true", help="no warm-up call before the first look")
    p.add_argument("--sync", action="store_true", help="wait for the GPU after each segmenter call (honest call times)")
    p.add_argument("--gate", action="store_true")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "labels":
        make_labels(Path(a.root), Path(a.out), Path(a.old))
        return 0
    if a.cmd == "sheets":
        sheets(load_labels(Path(a.labels)), Path(a.root), Path(a.out))
        return 0
    if a.cmd == "run":
        a.name = a.name or f"{a.seg}_{a.depth}"
        return run(a)
    return compare(a)


if __name__ == "__main__":
    sys.exit(main())
