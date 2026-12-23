"""The stage sweep: every saved real look through the pipeline one stage at a time, each stage scored on its own.

The demo is not the test of a stage. This runs capture -> segment -> naming -> 3D -> fit -> twin -> rehearse offline
over a set of real looks and says, per stage, how many pass, how long it took and why the rest failed -- so a weak
stage shows up here, not as a failed pick on the robot. Offline only: nothing contacts a robot, nothing moves.

    E=~/.venvs/roplay-eyes/bin/python ; P=.venv/bin/python ; RUN=out/stages/items_1130
    $E scripts/stage_sweep.py eyes --key data/robot/items_1130/answers.yaml --out $RUN     # SAM 3 on every frame
    $E scripts/stage_sweep.py eyes --looks ~/roplay_agents/looks1205 --out out/stages/looks1205   # saved masks
    $P scripts/stage_sweep.py rehearse --out $RUN [--workers 3] [--frames a,b]             # a pick per keyed item
    $P scripts/stage_sweep.py report --out $RUN                                            # summary.json / .md

Layout (one folder per look, named by the frame's capture time so the console's look routes read it):
    <out>/eyes/<YYYYmmdd_HHMMSS>/   scene.yaml  marked.png  stages.json  rehearse.json  <time>_look/ (record.py)
    <out>/summary.json  summary.md

Stages and what each is scored on (bars in BARS; docs/roadmap.md has the table):
    capture   the frames load; share of the image without a depth reading
    segment   key items with an item mask on their pixel (answers.yaml gives one pixel per item)
    naming    find(phrase) vs the wanted answer, per kind of phrase (scripts/grade_eyes.py's rules)
    3d        a work surface found; its height against the set's median (one table per set, no tape)
    fit       each key item's shape, size (against the key's `kinds:` where measured) and position: repeat across
              frames, and the centre against the tape where the key has `at:`

The answer key (answers.yaml; scripts/grade_eyes.py reads the same file) may add, beyond items / phrases per frame:
    kinds:                      # what each item is, by tape (cm, a number or [lo, hi]); a frame's 'red can 2' uses 'red can'
      red can: {shape: cylinder, diameter_cm: 6.6, height_cm: 12.2}
      white cube: {shape: box, side_cm: 7.4}
      tissue box: {shape: box, size_cm: [24, 12, 9]}     # two sides in any order, then the height
    origin_m: [0.70, 0.0]       # optional: the tape's origin in the robot frame (x ahead, y left of the base), if measured
    frames:
      mix_00:
        items: {red can: [u, v]}
        at: {red can: [12.5, -8.0]}   # cm from the tape's origin to the item's centre, x straight ahead, y to the robot's left
        layout: A                     # optional: frames whose robot or tape origin moved get their own offset
        origin_m: [0.68, 0.02]        # optional: this frame's own origin
    twin      the scene file written (to_tabletop), the bin, items overlapping
    rehearse  a pick + drop rehearsed for every key item from the look's own joints: verdict, grip, seconds, why not

A set without a bin (items_1130 has none on the table) gets a real fitted tub borrowed from another look
(--bin-from, default the 12-08 can look) at this table's height, where it stands clear of everything seen; the scene
says so (`bin.fit.borrowed`). That is a bench stand-in so the reach can be scored: never read by robot code.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

BIN_FROM = REPO / "data" / "robot" / "a1" / "can_1208_155643" / "scene.yaml"
# What an item is, when the key has no `kinds:` for it (the 11-30 set): shape, and sizes by tape (cm, a number or [lo, hi]).
KINDS = {
    "white cube": dict(shape="box", side_cm=[7.3, 7.6]),  # scripts/eyes_bench.py CUBE_M
    "red can": dict(shape="cylinder", diameter_cm=[6.4, 6.8]),  # roadmap A0: 6.6 cm by tape
    "blue can": dict(shape="cylinder"),
    "gold can": dict(shape="cylinder"),
}
# The bar each stage must clear before the next one is worth tuning (docs/roadmap.md).
BARS = {
    "capture": 1.00,  # every frame loads
    "segment": 0.95,  # key items found
    "naming": 0.90,  # names / asks / absent / geometry phrases right (A2's 9 in 10)
    "3d": 1.00,  # a work surface in every look, within 1 cm of the set's median
    "fit": 0.90,  # key items in the scene, the right shape where known (kinds), size within SIZE_TOL_M where known
    "twin": 1.00,  # a scene file from every look
    "rehearse": 0.80,  # key items with a passing rehearsal (A3's twin bar)
}
# The eyes' position spread is a formula (eyes/physics.pose_std: 8 mm + 2 x the fit's residual + terms for blobs,
# hidden and flat items), not a measurement; the fingers open 2 sigma wider a side. grasp_search_1208.md: at <= 8 mm
# the grips hold the item deep, at 18 mm it sits at the fingertips and squeezes out. 12 mm = a fit residual of 2 mm.
# Provisional until the spread is checked against measured centre errors (12-05 cube: 2.4 mm mean).
POSE_STD_M = 0.012  # reported only (12-09): the scene's position spread is a formula (eyes/physics.pose_std, 8 mm floor +
#   2 x fit rms), not a measurement, so it is no bar. What is measured: `repeat` below (the same unmoved item across
#   frames). The true centre error needs a key with taped positions (the capture session).
REPEAT_PX = 4  # px: a key item marked within this of the same pixel in two frames did not move between them
CENTRE_MIN_N = 3  # taped items sharing one origin before an offset between tape and eyes is worth taking out
SIZE_TOL_M = 0.005
TABLE_TOL_M = 0.01
REHEARSE_S = 60.0  # a rehearsal slower than this is flagged (the 12-08 refusals took 79 s and 213 s)


def _stamp(t: float) -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(t))


def _row(state: str, detail: str = "", **kw) -> Dict:
    return dict(state=state, detail=detail, **kw)


# --- eyes: capture, segment, naming, 3d, fit, twin ---------------------------------------------------------------
def _sources(a) -> List[Dict]:
    """The looks of this run: frames of an answer key (segmented afresh) or saved looks (their own masks)."""
    out = []
    if a.key:
        doc = yaml.safe_load(Path(a.key).read_text())
        key = doc["frames"]
        root = Path(a.key).parent
        for name in (a.frames.split(",") if a.frames else list(key)):
            meta = json.loads((root / f"{name}.json").read_text())
            k = key[name] or {}
            out.append(dict(name=name, path=root / name, key=k, t=float(meta.get("t") or 0), saved=False,
                            kinds=doc.get("kinds") or {}, origin=k.get("origin_m", doc.get("origin_m")),
                            layout=str(k.get("layout", ""))))
    for d in sorted(Path(a.looks).expanduser().rglob("masks.npz")) if a.looks else []:
        d = d.parent
        m = re.search(r"(\d{8})_(\d{6})", str(d))
        t = time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")) if m else d.stat().st_mtime
        if not a.frames or d.name in a.frames.split(",") or d.parent.name in a.frames.split(","):
            out.append(dict(name=d.parent.name if d.name.endswith("_look") else d.name, path=d, key=None, t=t, saved=True))
    return out


def side_paths(frame: Path) -> List[Path]:
    """A key frame's side shots, as capture_view --sweep writes them beside it (<frame>_yaw+0.60.json, ...), sorted;
    [] when it has none (only a sweep's look ahead has them)."""
    frame = Path(frame)
    return sorted(p.with_suffix("") for p in frame.parent.glob(f"{frame.name}_yaw*.json"))


def _borrow_bin(meas, src: Path):
    """A real tub from another look, put on this table where it stands clear of the items and of everything seen.
    None when there is no room."""
    from roplay.sim.tabletop import BinMeas, load

    b = load(src).bin
    half = max(b.size[0], b.size[1]) / 2 + 0.05
    spots = [(b.x, b.y)] + [(x, y) for x in np.arange(meas.table.near_x + 0.30, meas.table.near_x + meas.table.depth, 0.05)
                            for y in np.arange(-0.35, 0.36, 0.05)]
    for x, y in spots:
        if not meas.table.contains(x, y, margin=-half + 0.05):
            continue
        if any(np.hypot(it.x - x, it.y - y) < half + max(it.dims[:2]) for it in meas.items):
            continue
        if any(abs(o.x - x) < half + o.size[0] / 2 and abs(o.y - y) < half + o.size[1] / 2
               and o.z + o.size[2] / 2 > meas.table.height + 0.01 for o in meas.obstacles):
            continue
        fit = dict(how=f"borrowed from {src.parent.name} for the stage sweep (bench only)", borrowed=True)
        return BinMeas(x=float(x), y=float(y), size=b.size, z=meas.table.height, yaw=b.yaw, bottom=b.bottom, wall=b.wall, fit=fit)
    return None


def _fit_why(i: Dict) -> List[str]:
    """Why a fitted key item fails the fit stage (from its row: applied in the report, so limits can change)."""
    why = [] if i.get("in_scene", True) else ["not an item in the scene"]
    if (i.get("size_err_mm") or 0) > SIZE_TOL_M * 1e3:
        why.append(f"size {i['size_cm']} cm off by {i['size_err_mm']:.0f} mm")
    want = i.get("shape_wanted") or KINDS.get(i.get("item"), {}).get("shape")
    if want and i.get("shape") != want:
        why.append(f"shape {i.get('shape')}, is a {want}")
    return why


def repeatability(looks: List[Dict]) -> Dict[str, Any]:
    """How far the fitted centre of an unmoved key item moves between frames (mm from its group's mean): the same
    item marked within REPEAT_PX of the same pixel. Noise only: a constant offset doesn't show."""
    groups: Dict[Tuple, List[Dict]] = {}
    for lk in looks:
        for i in (lk["stages"].get("fit") or {}).get("items", []):
            if i.get("xy") and i.get("px"):
                groups.setdefault((i["item"], round(i["px"][0] / REPEAT_PX), round(i["px"][1] / REPEAT_PX)), []).append(i)
    dev, flips = [], 0
    for g in groups.values():
        if len(g) < 2:
            continue
        mx, my = statistics.mean(i["xy"][0] for i in g), statistics.mean(i["xy"][1] for i in g)
        dev += [1e3 * math.hypot(i["xy"][0] - mx, i["xy"][1] - my) for i in g]
        flips += len({i["shape"] for i in g}) > 1
    if not dev:
        return {}
    dev.sort()
    return dict(n=len(dev), groups=sum(len(g) >= 2 for g in groups.values()), median_mm=round(statistics.median(dev), 1),
                p90_mm=round(dev[int(0.9 * (len(dev) - 1))], 1), max_mm=round(dev[-1], 1), shape_flips=flips)


def centre_error(looks: List[Dict]) -> Dict[str, Any]:
    """The fitted centre against the tape (key `at:`), in mm. One offset per origin is taken out first (the median of
    eyes minus tape over the items sharing it): what the tape's origin and the camera's calibration get wrong together,
    reported as `offset_mm`; what is left is the eyes' own error per item. Where the origin was measured in the robot
    frame (`origin_m`), the error before taking the offset out is reported too. Writes `centre_mm` on each item."""
    groups: Dict[str, List[Dict]] = {}
    for lk in looks:
        for i in (lk["stages"].get("fit") or {}).get("items", []):
            if i.get("at") and i.get("xy"):
                groups.setdefault(i.get("origin") or "unknown", []).append(i)
    left, absolute, offsets, by_shape = [], [], {}, {}
    for g, its in groups.items():
        if not g.endswith("unknown"):
            absolute += [1e3 * math.hypot(i["xy"][0] - i["at"][0], i["xy"][1] - i["at"][1]) for i in its]
        if len(its) < CENTRE_MIN_N:
            continue
        dx = statistics.median(i["xy"][0] - i["at"][0] for i in its)
        dy = statistics.median(i["xy"][1] - i["at"][1] for i in its)
        offsets[g] = [round(dx * 1e3, 1), round(dy * 1e3, 1)]
        for i in its:
            i["centre_mm"] = round(1e3 * math.hypot(i["xy"][0] - i["at"][0] - dx, i["xy"][1] - i["at"][1] - dy), 1)
            left.append(i["centre_mm"])
            by_shape.setdefault(i.get("shape") or "?", []).append(i["centre_mm"])
    if not left and not absolute:
        return {}

    def stats(v):
        v = sorted(v)
        return dict(n=len(v), median_mm=round(statistics.median(v), 1), p90_mm=round(v[int(0.9 * (len(v) - 1))], 1),
                    max_mm=round(v[-1], 1)) if v else {}

    return dict(**stats(left), offset_mm=offsets, absolute=stats(absolute),
                by_shape={s: stats(v) for s, v in sorted(by_shape.items())})


def _size_check(ext, kind: Dict) -> Optional[Tuple[Any, float]]:
    """The fitted size against the tape: (what was fitted, cm; the worst error, m) over what the kind says was measured
    (side_cm: a cube; diameter_cm, height_cm; size_cm: [side, side, height], the two sides in any order). A measure is a
    number or [lo, hi]. None when nothing was measured."""
    def rng(v):
        lo, hi = (v, v) if isinstance(v, (int, float)) else v
        return lo / 100, hi / 100

    foot = sorted(float(e) for e in ext[:2])
    pairs = []  # (fitted m, lo m, hi m)
    if "side_cm" in kind:
        pairs.append((float(np.mean(ext)), *rng(kind["side_cm"])))
    if "diameter_cm" in kind:
        pairs.append((float(np.mean(foot)), *rng(kind["diameter_cm"])))
    if "size_cm" in kind:
        s = kind["size_cm"]
        a, b = sorted(s[:2], key=lambda v: rng(v)[0])
        pairs += [(foot[0], *rng(a)), (foot[1], *rng(b)), (float(ext[2]), *rng(s[2]))]
    if "height_cm" in kind:
        pairs.append((float(ext[2]), *rng(kind["height_cm"])))
    if not pairs:
        return None
    got = [round(p[0] * 100, 1) for p in pairs]
    return (got[0] if len(got) == 1 else got), max(max(lo - g, g - hi, 0.0) for g, lo, hi in pairs)


def _kind(name: str, kinds: Optional[Dict]) -> Dict:
    """What the key says the item is (`kinds:`, by name, or by its name without a trailing number: 'red can 2'),
    else what was measured for the 11-30 set (KINDS), else nothing."""
    kinds = kinds or {}
    return kinds.get(name) or kinds.get(re.sub(r"\s*\d+$", "", name)) or KINDS.get(name) or {}


def _fit_rows(ov, meas, on_item: Dict[str, str], px: Optional[Dict[str, Tuple]] = None, kinds: Optional[Dict] = None,
              at: Optional[Dict[str, List[float]]] = None, origin: Optional[List[float]] = None, layout: str = "") -> List[Dict]:
    rows = []
    for name, oid in on_item.items():
        o = ov.get(oid)
        it = next((i for i in (meas.items if meas else []) if i.name == oid), None)
        std = it.pose_std[0] if it is not None and it.pose_std else None
        r = dict(item=name, oid=oid, shape=o.shape, extents_cm=[round(float(e) * 100, 1) for e in o.extents],
                 pose_std_mm=None if std is None else round(std * 1e3, 1), in_scene=it is not None,
                 xy=[round(float(o.pose[0]), 4), round(float(o.pose[1]), 4)], px=list((px or {}).get(name) or []) or None)
        k = _kind(name, kinds)
        if k.get("shape"):
            r["shape_wanted"] = k["shape"]
        size = _size_check(o.extents, k)
        if size is not None:
            r.update(size_cm=size[0], size_err_mm=round(size[1] * 1e3, 1))
        if (at or {}).get(name):  # taped: cm from the tape's origin, x straight ahead of the robot, y to its left
            ox, oy = origin or (0.0, 0.0)
            r.update(at=[round(ox + at[name][0] / 100, 4), round(oy + at[name][1] / 100, 4)],
                     origin=f"{layout}|" + (f"{ox:.3f},{oy:.3f}" if origin else "unknown"))
        why = _fit_why(r)
        r.update(ok=not why, why="; ".join(why))
        rows.append(r)
    return rows


def eyes(a) -> int:
    from eyes_scene import mark_png
    from grade_eyes import grade, item_of

    from roplay.perception.eyes.objects import find, look_objects, to_tabletop
    from roplay.perception.eyes.record import replay_look, save_look
    from roplay.perception.eyes.scene import build_scene, load_head_frames

    out = Path(a.out) / "eyes"
    out.mkdir(parents=True, exist_ok=True)
    srcs = _sources(a)
    seg = None
    if any(not s["saved"] for s in srcs) or a.reseg:
        from roplay.perception.eyes.segment import make_segmenter

        t0 = time.time()
        seg = make_segmenter(a.seg)
        print(f"segmenter {type(seg).__name__} loaded in {time.time() - t0:.1f} s", flush=True)
    vlm = None
    if a.vlm == "mlx":  # the live path's fallback when SAM 3's text finds nothing (Gemma on the Mac)
        from roplay.perception.eyes.vlm import MlxVlm

        vlm = MlxVlm()
    elif a.vlm:
        from roplay.perception.eyes.vlm import ChatVlm

        vlm = ChatVlm(a.vlm, model=a.vlm_model, timeout=a.vlm_timeout, extra=json.loads(a.vlm_extra or "{}"))
    for s in srcs:
        d = out / _stamp(s["t"])
        if (d / "stages.json").exists() and not a.redo:
            continue
        d.mkdir(parents=True, exist_ok=True)
        st: Dict[str, Dict] = {}
        t0 = time.perf_counter()
        try:
            saved_look = None
            if s["saved"] and not a.reseg:
                ov, saved_look = replay_look(s["path"])
                view = ov.scene
            else:
                view = build_scene(load_head_frames(s["path"]))
                ov = None
        except Exception as e:  # noqa: BLE001 -- a look that won't load is the capture stage's failure
            st["capture"] = _row("failed", f"{type(e).__name__}: {e}")
            (d / "stages.json").write_text(json.dumps(dict(name=s["name"], stages=st), indent=1))
            print(f"{s['name']:28s} capture failed: {type(e).__name__}: {str(e)[:300]}", flush=True)  # (was silent)
            continue
        dep = view.frames.depth_median()
        holes = float((dep == 0).mean())
        st["capture"] = _row("ok", f"{dep.shape[1]}x{dep.shape[0]}, {holes * 100:.0f} % of pixels without depth",
                             holes=round(holes, 3), secs=round(view.timings.get("total", 0.0), 2) if view.timings else None)
        t1 = time.perf_counter()
        if ov is None:
            ov = look_objects(view, seg)
        seg_s = time.perf_counter() - t1
        key = s["key"] or {}
        items = {k: tuple(v) for k, v in (key.get("items") or {}).items()}
        on_item: Dict[str, str] = {}
        extra = []
        for o in ov.objects:
            if o.label == "bin":
                continue
            n = item_of(o.mask, items) if items else "other"
            if n != "other" and n not in on_item:
                on_item[n] = o.oid
            elif n != "other":
                extra.append(f"{o.oid} (a second piece of {n})")
            else:
                extra.append(o.oid)
        if saved_look and saved_look.get("chosen") and not items:  # a robot-day look: the item it chose then is the key
            ch = saved_look["chosen"]
            if any(o.oid == ch for o in ov.objects):
                on_item[str(saved_look.get("phrase") or ch)] = ch
        missed = [n for n in items if n not in on_item]
        # a missed item: masked but put with the scenery (eyes/tidy.py, with its reason), or never masked at all
        why_missed = {}
        for o, why in (getattr(ov, "scenery", None) or []):
            n = item_of(o.mask, {k: v for k, v in items.items() if k in missed})
            if n != "other":
                why_missed.setdefault(n, f"tidied away: {why}")
        for n in missed:
            if n not in why_missed:
                u, v = items[n]
                near = [o for o in ov.objects if o.label != "bin" and o.mask[max(0, v - 12):v + 13, max(0, u - 12):u + 13].any()]
                why_missed[n] = "under a neighbour's mask" if near else "no mask"
        unmasked = [n for n in missed if not why_missed[n].startswith("tidied away")]
        st["segment"] = _row("ok" if not unmasked else "failed",
                             (f"{len(items) - len(unmasked)}/{len(items)} key items masked, {len(on_item)} offered as items"
                              if items else f"{len(ov.objects)} objects, no key")
                             + (f"; not offered: {', '.join(f'{n} ({why_missed[n]})' for n in missed)}" if missed else ""),
                             found=len(on_item), masked=len(items) - len(unmasked), passed=len(items) - len(unmasked),
                             total=len(items), missed=missed,
                             why_missed=why_missed,
                             objects=len(ov.objects), other=extra,
                             scenery=[f"{o.oid}: {why}" for o, why in (getattr(ov, "scenery", None) or [])],
                             secs=round(seg_s, 2), map=on_item)
        # naming
        res = []
        t1 = time.perf_counter()
        for ph in key.get("phrases", []) if seg is not None else []:
            if ph.get("kind") == "relation" or ph["want"] == "held":
                continue  # the VLM's and the held check's: scored apart (grade_eyes.py)
            hits = find(ov, seg, ph["say"], vlm=vlm)
            # a named thing set aside as out of reach is reported, not offered (Hit.far): graded as what it named
            far = {h.far: o for h in hits if h.far for o, _ in ov.scenery if o.oid == h.far}
            got = [(item_of(far[h.far].mask, items) if h.far in far else "" if not h.oid else item_of(ov.get(h.oid).mask, items))
                   for h in hits]
            g = grade(ph["want"], ph.get("kind"), got)
            kind = "geometry" if ph["say"].split()[-1] == "one" else "ask" if isinstance(ph["want"], list) else \
                "absent" if ph["want"] == "none" else "name"
            wants = ph["want"] if isinstance(ph["want"], list) else [ph["want"]]
            res.append(dict(say=ph["say"], want=ph["want"], got=got, grade=g, kind=kind, far=bool(far), why=[h.why for h in hits],
                            offered=all(w in on_item for w in wants if w != "none")))
        if res:
            ok = sum(r["grade"] == "pass" for r in res)
            bad = [f"'{r['say']}' -> {r['got'] or 'nothing'}" for r in res if r["grade"] != "pass"]
            st["naming"] = _row("ok" if ok == len(res) else "failed", f"{ok}/{len(res)} phrases" + (": " + "; ".join(bad) if bad else ""),
                                passed=ok, total=len(res), phrases=res, secs=round(time.perf_counter() - t1, 2))
        else:
            st["naming"] = _row("pending", "no phrases in the key" if seg is not None else "saved masks: no segmenter to ask")
        # 3d
        w = view.work_surface
        if w is None:
            st["3d"] = _row("failed", "no work surface seen")
        else:
            st["3d"] = _row("ok", f"table {w.height:.3f} m, near edge {w.near_x:.3f} m" + ("" if w.near_edge_seen else " (edge not seen)"),
                            height=round(float(w.height), 4), near_x=round(float(w.near_x), 4), near_edge_seen=bool(w.near_edge_seen),
                            bin_seen=ov.bin is not None)
        # twin (the scene file), then fit (which wants the scene's position spread)
        meas = None
        if w is not None:
            try:
                side = []  # --side: the look's own side shots (capture_view --sweep), as the live look adds them
                src = s["path"] if not getattr(a, "side_from", None) else \
                    Path(s["path"]).parent / a.side_from.format(layout=s.get("layout", ""))
                for p in (side_paths(src) if getattr(a, "side", False) and not s["saved"] else []):
                    side.append(build_scene(load_head_frames(p), geometry_only=True))
                meas = to_tabletop(ov, side=side)
                note = f"{len(meas.items)} items, {len(meas.obstacles)} seen boxes" + (
                    f", {len(side)} side looks ({', '.join(v.source for v in meas.views[1:])})" if side else "")
                if meas.bin.absent:
                    b = _borrow_bin(meas, Path(a.bin_from)) if a.bin_from else None
                    if b is not None:
                        meas = meas.model_copy(update=dict(bin=b))
                        note += f"; no bin seen: a tub borrowed at {b.x:.2f}, {b.y:+.2f}"
                    else:
                        note += "; no bin seen and no room for a borrowed one (no rehearsal)"
                (d / "scene.yaml").write_text(f"# stage_sweep.py {s['name']}. Robot frame, metres. Bench only.\n"
                                              + yaml.safe_dump(meas.model_dump(), sort_keys=False))
                st["twin"] = _row("ok", note, items=len(meas.items), bin="absent" if meas.bin.absent else
                                  "borrowed" if (meas.bin.fit or {}).get("borrowed") else "seen")
            except Exception as e:  # noqa: BLE001 -- the hand-over failing is this stage's result
                st["twin"] = _row("failed", f"{type(e).__name__}: {e}")
        else:
            st["twin"] = _row("pending", "waits for a table")
        fits = _fit_rows(ov, meas, on_item, items, kinds=s.get("kinds"), at=key.get("at"), origin=s.get("origin"),
                         layout=s.get("layout", ""))
        if fits:
            bad = [f"{r['item']}: {r['why']}" for r in fits if not r["ok"]]
            st["fit"] = _row("ok" if not bad else "failed", f"{len(fits) - len(bad)}/{len(fits)} key items" + (": " + "; ".join(bad) if bad else ""),
                             passed=len(fits) - len(bad), total=len(fits), items=fits)
        else:
            st["fit"] = _row("pending", "no key items found" if items else "no key")
        st["rehearse"] = _row("pending", "not rehearsed")
        for old in d.glob("*_look"):  # a redo: one look folder per stamp
            import shutil

            shutil.rmtree(old)
        saved = save_look(ov, d, tag="look", meta=dict(sweep=str(a.out), frame=s["name"], source=str(s["path"])))
        mark_png(ov, None, d / "marked.png")
        (d / "stages.json").write_text(json.dumps(dict(
            name=s["name"], stamp=d.name, source=str(s["path"]), look=saved.name, key_items=on_item,
            joints=view.frames.joints, secs=round(time.perf_counter() - t0, 2), stages=st), indent=1, default=str))
        print(f"{s['name']:28s} " + "  ".join(f"{k} {v['state']}" for k, v in st.items() if k != "rehearse")
              + f"  ({time.perf_counter() - t0:.1f} s)", flush=True)
    return 0


# --- rehearse -------------------------------------------------------------------------------------------------------
def bucket(why: Optional[str]) -> str:
    """One word for why a rehearsal said no (the text stays in rehearse.json)."""
    w = (why or "").lower()
    for name, pat in (("no bin", r"see the bin|no bin"), ("timeout", r"timed out"), ("error", r"^error|exception|traceback"),
                      ("unseen space", r"didn't see|did not see|unseen|couldn't see|not seen"),
                      ("bin too far", r"bin is out of reach"), ("too far", r"too far|out of reach for every grip"),
                      ("slip", r"slip|at lift|dropped|fell"),
                      ("too close", r"too close|clearance|mm into|touch|collid|\bhit"),
                      ("reach", r"misses by|no reachable|no way to|can't reach|cannot reach"), ("drop", r"bin|drop")):
        if re.search(pat, w):
            return name
    return "other" if w else "ok"


def _contact(kind: str):
    """The gripper contact model the rehearsals run with (bench only): built = the twin's own; cad = the same with
    the CAD fingertip pads; fit = Track C's bench fit (roplay/sim/calib/bench.BENCH_FIT)."""
    from dataclasses import replace

    from roplay.sim import g2_model

    if kind == "cad":
        return g2_model.use_grip_contact(replace(g2_model.DEFAULT_GRIP, pad_mesh="cad"))
    if kind == "fit":
        from roplay.sim.calib.bench import BENCH_FIT

        return g2_model.use_grip_contact(BENCH_FIT)
    if kind != "built":
        raise ValueError(f"--contact {kind}: built | cad | fit")
    return g2_model.use_grip_contact(g2_model._grip)


def grip_geom_brief(r: Dict) -> Optional[Dict]:
    """The last pick's finger fit, in mm (rehearsal result -> {back, side, open, stall, width}): how deep the item
    sits in the hand (back > 0: backed out toward the fingertips) and the clearance a side. None without a fit."""
    g = (((r or {}).get("pick") or {}).get("data") or {}).get("grip_geom")
    if not isinstance(g, dict):
        return None
    mm = lambda v: None if v is None else round(float(v) * 1e3, 1)  # noqa: E731
    return dict(grip=g.get("name"), back_mm=mm(g.get("back_m")), side_mm=mm(g.get("side_m")), open_mm=mm(g.get("open_m")),
                stall_mm=mm(g.get("stall_m")), width_mm=mm(g.get("width")))


def _rehearse_one(job) -> Dict:
    d, item, oid, arms, torso = job
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "off")  # the pool is the parallelism (the Mac is shared)
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    st = json.loads((Path(d) / "stages.json").read_text())
    t0 = time.perf_counter()
    try:
        with _contact(os.environ.get("ROPLAY_SWEEP_CONTACT", "built")):
            r = rehearse_grips(load(Path(d) / "scene.yaml"), oid, st["joints"], arms=arms, torso=torso)
        grip = ((r.get("pick") or {}).get("data") or {}).get("grip")
        out = dict(ok=bool(r.get("ok")), why=None if r.get("ok") else str(r.get("why")), grip=grip,
                   tries=[dict(grip=t.get("grip"), ok=t.get("ok"), why=str(t.get("why"))[:300]) for t in r.get("tries", [])],
                   timing=r.get("timing") if isinstance(r.get("timing"), dict) else None,
                   geom=grip_geom_brief(r), slip_risk=r.get("slip_risk"))
    except Exception as e:  # noqa: BLE001 -- a crash is a result here (the runtime turns it into a refusal)
        out = dict(ok=False, why=f"error: {type(e).__name__}: {e}", grip=None, tries=[])
    out.update(item=item, oid=oid, secs=round(time.perf_counter() - t0, 1))
    out["bucket"] = bucket(out["why"])
    return dict(dir=str(d), **out)


def rehearse(a) -> int:
    import multiprocessing as mp

    os.environ["ROPLAY_SWEEP_CONTACT"] = a.contact  # read by each worker (spawned: they inherit the environment)
    jobs = []
    dirs = sorted(p.parent for p in (Path(a.out) / "eyes").glob("*/stages.json"))
    for d in dirs:
        st = json.loads((d / "stages.json").read_text())
        if a.frames and st["name"] not in a.frames.split(","):
            continue
        if (d / "rehearse.json").exists() and not a.redo:
            continue
        if not (d / "scene.yaml").exists() or (st["stages"].get("twin") or {}).get("bin") == "absent":
            (d / "rehearse.json").write_text(json.dumps(dict(skipped="no scene or no bin", picks=[])))
            continue
        scene = yaml.safe_load((d / "scene.yaml").read_text())
        names = {i["name"] for i in scene.get("items", [])}
        todo = st.get("key_items") or {n: n for n in sorted(names)}
        for item, oid in todo.items():
            if oid in names:
                jobs.append((str(d), item, oid, ["left", "right"] if a.arms == "both" else [a.arms], a.torso))
    print(f"{len(jobs)} rehearsals over {len({j[0] for j in jobs})} looks, {a.workers} at a time", flush=True)
    done: Dict[str, List[Dict]] = {}
    left = Counter(j[0] for j in jobs)
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_rehearse_one, jobs):
            d = r.pop("dir")
            done.setdefault(d, []).append(r)
            print(f"{Path(d).name} {r['item']:18s} {'PASS' if r['ok'] else 'FAIL ' + r['bucket']:14s} {r['secs']:6.1f} s  "
                  f"{r['grip'] or ''} {'' if r['ok'] else (r['why'] or '')[:140]}", flush=True)
            left[d] -= 1
            if not left[d]:
                (Path(d) / "rehearse.json").write_text(json.dumps(dict(picks=sorted(done[d], key=lambda x: x["item"])), indent=1, default=str))
    return 0


# --- report ---------------------------------------------------------------------------------------------------------
def report(a) -> int:
    looks = []
    for f in sorted((Path(a.out) / "eyes").glob("*/stages.json")):
        st = json.loads(f.read_text())
        rj = f.parent / "rehearse.json"
        picks = json.loads(rj.read_text()).get("picks", []) if rj.exists() else []
        if picks:
            for p in picks:
                p["bucket"] = bucket(p.get("why"))
            ok = sum(p["ok"] for p in picks)
            bad = [f"{p['item']}: {p['bucket']}" for p in picks if not p["ok"]]
            st["stages"]["rehearse"] = _row("ok" if ok == len(picks) else "failed",
                                            f"{ok}/{len(picks)} picks" + (": " + "; ".join(bad) if bad else ""),
                                            passed=ok, total=len(picks), picks=picks, secs=round(sum(p["secs"] for p in picks), 1))
        elif rj.exists():
            st["stages"]["rehearse"] = _row("pending", json.loads(rj.read_text()).get("skipped", "nothing to rehearse"))
        st.pop("joints", None)
        looks.append(st)
    S = lambda k: [lk["stages"][k] for lk in looks if k in lk["stages"]]  # noqa: E731
    heights = [r["height"] for r in S("3d") if r["state"] == "ok"]
    med = statistics.median(heights) if heights else None
    for lk in looks:  # one table per set: a height off the set's median is the 3D stage's failure
        r = lk["stages"].get("3d") or {}
        if med is not None and r.get("state") == "ok" and abs(r["height"] - med) > TABLE_TOL_M:
            r.update(state="failed", detail=r["detail"] + f"; {abs(r['height'] - med) * 1e3:.0f} mm off the set's median {med:.3f} m")

    def frac(n, d):
        return dict(passed=n, total=d, rate=round(n / d, 3) if d else None)

    stages: Dict[str, Dict] = {}
    cap = S("capture")
    stages["capture"] = dict(**frac(sum(r["state"] == "ok" for r in cap), len(cap)), unit="looks",
                             note=f"median {statistics.median([r['holes'] for r in cap if 'holes' in r]) * 100:.0f} % of pixels without depth" if cap else "")
    seg = [r for r in S("segment") if r.get("total")]
    stages["segment"] = dict(**frac(sum(r["masked"] for r in seg), sum(r["total"] for r in seg)), unit="key items",
                             offered=frac(sum(r["found"] for r in seg), sum(r["total"] for r in seg)),
                             note=f"{sum(r['found'] for r in seg)}/{sum(r['total'] for r in seg)} offered as items after the tidy",
                             buckets=dict(Counter(re.sub(r"[\d.]+", "N", w) for r in seg for w in (r.get("why_missed") or {}).values()).most_common()),
                             by_item={n: frac(sum(n in r["map"] for r in seg), sum(n in r["map"] or n in r["missed"] for r in seg))
                                      for n in sorted({m for r in seg for m in list(r["map"]) + r["missed"]})},
                             secs_median=round(statistics.median([r["secs"] for r in S("segment")]), 2) if S("segment") else None)
    phr = [p for r in S("naming") for p in r.get("phrases", [])]
    by_kind = {k: frac(sum(p["grade"] == "pass" for p in phr if p["kind"] == k), sum(p["kind"] == k for p in phr))
               for k in sorted({p["kind"] for p in phr})}
    off = [p for p in phr if p.get("offered")]
    stages["naming"] = dict(**frac(sum(p["grade"] == "pass" for p in phr), len(phr)), unit="phrases", by_kind=by_kind,
                            offered=frac(sum(p["grade"] == "pass" for p in off), len(off)),
                            note=f"{sum(p['grade'] == 'pass' for p in off)}/{len(off)} where the wanted item was offered"
                                 + (f"; {sum(bool(p.get('far')) and p['grade'] == 'pass' for p in phr)} named right but out of reach "
                                    f"(seen, said too far, not picked)" if any(p.get("far") for p in phr) else ""),
                            buckets=dict(Counter(f"{p['kind']}: " + (p["grade"] if p.get("offered") else "wanted item not offered")
                                                 for p in phr if p["grade"] != "pass").most_common()))
    d3 = S("3d")
    stages["3d"] = dict(**frac(sum(r["state"] == "ok" for r in d3), len(d3)), unit="looks",
                        note=f"table {med:.3f} m (median)" if med is not None else "",
                        buckets=dict(Counter("bin seen" if r.get("bin_seen") else "no bin seen" for r in d3)))
    for lk in looks:  # the limits are applied here, so a changed limit needs no new eyes run
        r = lk["stages"].get("fit") or {}
        for i in r.get("items", []):
            why = _fit_why(i)
            i.update(ok=not why, why="; ".join(why))
        if r.get("items"):
            bad = [f"{i['item']}: {i['why']}" for i in r["items"] if not i["ok"]]
            r.update(state="ok" if not bad else "failed", passed=len(r["items"]) - len(bad),
                     detail=f"{len(r['items']) - len(bad)}/{len(r['items'])} key items" + (": " + "; ".join(bad) if bad else ""))
    fit = [i for r in S("fit") for i in r.get("items", [])]
    rep = repeatability(looks)
    cen = centre_error(looks)
    stds = [i["pose_std_mm"] for i in fit if i.get("pose_std_mm") is not None]
    stages["fit"] = dict(**frac(sum(i["ok"] for i in fit), len(fit)), unit="key items",
                         buckets=dict(Counter(re.sub(r"[\d.]+(-[\d.]+)?", "N", w.strip()) for i in fit if not i["ok"] for w in i["why"].split(";")).most_common()),
                         by_item={n: frac(sum(i["ok"] for i in fit if i["item"] == n), sum(i["item"] == n for i in fit))
                                  for n in sorted({i["item"] for i in fit})},
                         shapes={n: dict(Counter(i["shape"] for i in fit if i["item"] == n)) for n in sorted({i["item"] for i in fit})},
                         repeat=rep, centre=cen,
                         note="; ".join(x for x in (
                             f"unmoved items repeat to {rep['median_mm']} mm median, {rep['p90_mm']} mm p90 (n {rep['n']}; "
                             f"{rep['shape_flips']} of {rep['groups']} changed shape between frames)" if rep else "",
                             f"centres against the tape: {cen['median_mm']} mm median, {cen['p90_mm']} mm p90 (n {cen['n']}) "
                             f"after the shared offset {list(cen['offset_mm'].values())} mm" if cen.get("n") else "",
                             f"against the tape before any offset: {cen['absolute']['median_mm']} mm median"
                             if (cen.get("absolute") or {}).get("n") else "",
                             f"the scene's own position spread (a formula, no bar): median {statistics.median(stds):.1f} mm" if stds else "") if x))
    tw = S("twin")
    stages["twin"] = dict(**frac(sum(r["state"] == "ok" for r in tw), len(tw)), unit="looks",
                          buckets=dict(Counter(f"bin {r.get('bin')}" for r in tw if r["state"] == "ok")))
    picks = [p for r in S("rehearse") for p in r.get("picks", [])]
    secs = sorted(p["secs"] for p in picks)
    stages["rehearse"] = dict(**frac(sum(p["ok"] for p in picks), len(picks)), unit="picks",
                              buckets=dict(Counter(p["bucket"] for p in picks if not p["ok"]).most_common()),
                              by_item={n: frac(sum(p["ok"] for p in picks if p["item"] == n), sum(p["item"] == n for p in picks))
                                       for n in sorted({p["item"] for p in picks})},
                              secs_median=secs[len(secs) // 2] if secs else None, secs_p90=secs[int(len(secs) * 0.9)] if secs else None,
                              slow=sum(s > REHEARSE_S for s in secs))
    for k, v in stages.items():
        v["bar"] = BARS[k]
        v["state"] = "pending" if not v["total"] else "ok" if v["rate"] >= BARS[k] else "failed"
    out = dict(run=Path(a.out).name, made=time.strftime("%Y-%m-%d %H:%M:%S"), n_looks=len(looks), stages=stages, looks=looks,
               limits=dict(pose_std_mm=POSE_STD_M * 1e3, size_tol_mm=SIZE_TOL_M * 1e3, table_tol_mm=TABLE_TOL_M * 1e3, rehearse_s=REHEARSE_S))
    (Path(a.out) / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    md = [f"# Stage sweep: {out['run']} ({len(looks)} looks, {out['made']})", "",
          "| stage | passed | rate | bar | | why not (count) |", "|---|---|---|---|---|---|"]
    for k, v in stages.items():
        why = ", ".join(f"{b} {n}" for b, n in list((v.get("buckets") or {}).items())[:6])
        rate = "-" if v["rate"] is None else f"{v['rate'] * 100:.0f} %"
        md.append(f"| {k} | {v['passed']}/{v['total']} {v['unit']} | {rate} | {v['bar'] * 100:.0f} % | "
                  f"{ {'ok': 'PASS', 'failed': 'BELOW', 'pending': 'not run'}[v['state']] } | {why} |")
    md += ["", "| look | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
    mark = {"ok": "ok", "failed": "**FAIL**", "pending": "-", "running": "-"}
    for lk in looks:
        md.append(f"| {lk['name']} | " + " | ".join(mark[(lk["stages"].get(k) or {}).get("state", "pending")] for k in stages) + " |")
    (Path(a.out) / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:11]))
    print(f"\n{Path(a.out) / 'summary.json'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eyes")
    e.add_argument("--key", default=None, help="an answer key (answers.yaml): its frames, segmented afresh")
    e.add_argument("--looks", default=None, help="a folder of saved looks (record.py): their own masks, no key")
    e.add_argument("--reseg", action="store_true", help="segment saved looks afresh too")
    e.add_argument("--seg", default=None, help="torch | mlx | trt (default: the machine's)")
    e.add_argument("--vlm", default=None, help="naming's fallback: 'mlx' (Gemma on the Mac) or an OpenAI-style chat URL")
    e.add_argument("--vlm-model", default="local", help="with a chat URL: the served model name (ollama: gemma4:26b)")
    e.add_argument("--vlm-extra", default="", help='with a chat URL: more request fields as JSON, e.g. \'{"reasoning_effort": "none"}\' '
                                                   "(ollama's Gemma 4 thinks by default: its answers then come back empty)")
    e.add_argument("--vlm-timeout", type=float, default=60.0)
    e.add_argument("--bin-from", default=str(BIN_FROM), help="scene.yaml to borrow a tub from when none is seen ('' = don't)")
    e.add_argument("--side", action="store_true", help="add each frame's side shots (<frame>_yaw+0.60 ...: capture_view "
                                                        "--sweep) as side looks: seen space + obstacles, as the live look does")
    e.add_argument("--side-from", default=None, help="with --side: whose side shots, a key frame name pattern with "
                                                     "{layout} (e.g. '{layout}_sweep/look': every frame of a layout takes "
                                                     "its sweep's side shots; same robot pose, same items)")
    r = sub.add_parser("rehearse")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--arms", default="both")
    r.add_argument("--torso", action="store_true")
    r.add_argument("--contact", default="built", help="gripper contact model: built | cad (CAD fingertip pads) | fit (Track C's bench fit)")
    p = sub.add_parser("report")
    for s in (e, r, p):
        s.add_argument("--out", required=True)
        s.add_argument("--frames", default=None, help="comma list of frame names")
        s.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    return {"eyes": eyes, "rehearse": rehearse, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
