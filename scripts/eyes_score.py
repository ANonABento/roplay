"""Score the eyes on saved real looks: the gate a new vision model (segmenter, depth) must pass.

Each labelled look (data/robot/eyes/labels_1205.yaml: what is really on the work table, the bin, the
phrase, the item it means, and -- where the real robot grasped it -- the centre the grasp proved) is
replayed from its saved masks through the current geometry (record.replay_look: build_scene ->
objects_from_masks -> tidy, no model) and scored:

    items    found / missed / extra: the look's items (after tidy) matched to the labelled ones by
             centre (within MATCH_M); extra = items that are not on the table (fragments, clutter)
    bin      found, and its rim (the tub fit the twin gets) vs the real tub (BIN_RIM_M)
    target   the look's chosen object (look.json `chosen`, what SAM 3 / the VLM picked live) is an item
             and is the labelled one; a look that asked instead counts right only where the label says
             asking was right (`ask_ok`)
    centre   the target's centre vs the grasp-proven centre (A1 logs / a3 grips.jsonl: where the real
             gripper closed on it and held; good to ~1 cm, the label's `tol_m`)
    cube     size error: each side's distance outside the cube's known 7.3-7.6 cm (0 inside)
    holes    share of the target's mask pixels with no depth reading (raw head depth, colour grid)
    time     the stages the look recorded live (look.json timings; result.json secs) and this replay

    python scripts/eyes_score.py                            # all labelled looks: table + out/eyes_score.json
    python scripts/eyes_score.py --looks 20261205_171028    # some
    python scripts/eyes_score.py --gate                     # exit 1 when the summary misses GATE (below)
    python scripts/eyes_score.py --propose PROPOSED.yaml --sheets DIR   # label proposals + contact sheets
                                                            # (today's tidy output) to confirm by eye

Looks folder: --root (default ~/roplay_data/thor_1205/roplay/eyes: <stamp>/<stamp_ms>_look/ with
look.json, masks.npz, head_*; stamps with only raw/ were never segmented and are listed as unscorable).
A new model scores the same way: run it on each look's frames, build its ObjectView, and pass it to
`score_look(d, label, ov=...)` in place of the replay (configs/models.yaml segmenter / depth slots).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]
ROOT = Path.home() / "roplay_data" / "thor_1205" / "roplay" / "eyes"
LABELS = REPO / "data" / "robot" / "eyes" / "labels_1205.yaml"
MATCH_M = 0.05  # m: a seen item this close (centre, x-y) to a labelled one is it
BIN_MATCH_M = 0.12  # m: the bin's centre (a 37.5 x 27.5 cm tub)
# The gate (summary over the 43 labelled looks) a change to the eyes must keep: today's scores (12-05
# SAM 3 masks + the tidy / tub geometry of 12-05 evening) with a little slack, and the centre within the
# grasp-proven truth (~1 cm). Tighten as the eyes improve; never loosen it to let a model in. Sizes are
# means (the max is one cube half hidden in the bin, one bin behind a person's hands).
GATE = dict(items_recall_min=0.97, extra_per_look_max=0.05, bin_found_min=0.93, target_right_min=0.90,
            centre_err_max_m=0.012, cube_size_err_mean_max_m=0.003, bin_rim_err_mean_max_m=0.010)


# --- looks ----------------------------------------------------------------------------------------
def find_looks(root: Path) -> Dict[str, Optional[Path]]:
    """{stamp: its saved look folder, or None (raw frames only: never segmented)}."""
    out: Dict[str, Optional[Path]] = {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir() and re.fullmatch(r"\d{8}_\d{6}", p.name)):
        looks = sorted(d.glob("*_look"))
        out[d.name] = looks[0] if looks else None
    return out


def _xy(o) -> List[float]:
    return [round(float(o.pose[0]), 4), round(float(o.pose[1]), 4)]


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def measure(ov) -> Dict:
    """What the eyes' geometry says about a look: items (after tidy), the bin (and its tub fit), scenery."""
    from roplay.perception.eyes.objects import bin_meas

    items = [dict(oid=o.oid, xy=_xy(o), extents=[round(float(e), 4) for e in o.extents], shape=o.shape,
                  **({"roundness": list(o.roundness)} if getattr(o, "roundness", None) else {}),
                  **({"fits": o.fits} if getattr(o, "fits", None) else {}))
             for o in ov.objects if o.label != "bin"]
    b = ov.bin
    bin_ = None
    if b is not None:
        bm = bin_meas(b, ov.scene.T_color[:3, 3])
        bin_ = dict(oid=b.oid, xy=[round(float(bm.x), 4), round(float(bm.y), 4)],
                    rim=[round(float(v), 4) for v in bm.size[:2]], fit=(bm.fit or {}).get("how", "box"))
    scenery = [dict(oid=o.oid, xy=_xy(o), why=why) for o, why in (getattr(ov, "scenery", None) or [])]
    return dict(items=items, bin=bin_, scenery=scenery)


def holes_in(look_dir: Path, mask: Optional[np.ndarray]) -> Optional[float]:
    """Share of a colour-grid mask's pixels with no depth reading (None: no mask / grids differ)."""
    if mask is None or not mask.any():
        return None
    dep = np.load(Path(look_dir) / "head_depth.npy")
    if dep.shape != mask.shape:
        return None
    return round(float((dep[mask] == 0).mean()), 4)


# --- scoring --------------------------------------------------------------------------------------
def _match(pred: List[Dict], truth: List[Dict], tol: float):
    """Greedy nearest-first matching by x-y centre: [(pred_i, truth_j, dist)]."""
    pairs = sorted(((_dist(p["xy"], t["xy"]), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)))
    used_p, used_t, out = set(), set(), []
    for d, i, j in pairs:
        if d <= tol and i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            out.append((i, j, d))
    return out


def cube_size_err(extents, lo: float, hi: float) -> float:
    """Largest distance of a side outside [lo, hi] (0: every side within the cube's known size)."""
    return round(max(max(0.0, lo - e, e - hi) for e in extents), 4)


def score_look(d: Path, label: Dict, cfg: Dict, ov=None) -> Dict:
    """One look against its label. `ov`: an ObjectView from another pipeline (default: the replay)."""
    from roplay.perception.eyes.record import replay_look

    t0 = time.perf_counter()
    look = json.loads((Path(d) / "look.json").read_text())
    if ov is None:
        ov, look = replay_look(d)
    replay_s = time.perf_counter() - t0
    m = measure(ov)
    truth = label.get("items") or []
    pairs = _match(m["items"], truth, MATCH_M)
    found = len(pairs)
    also = label.get("also") or []  # real things neither required nor wrong to offer (a cube in the hand)
    y_min = cfg.get("ignore_y_min")  # the far-left end of the table (clutter pile): not scored

    def dont_care(p):
        return (y_min is not None and p["xy"][1] >= y_min) or any(_dist(p["xy"], q["xy"]) <= MATCH_M for q in also)

    matched = {p for p, _, _ in pairs}
    extra = [p["oid"] for i, p in enumerate(m["items"]) if i not in matched and not dont_care(p)]
    missed = [truth[j].get("name", f"#{j}") for j in range(len(truth)) if j not in {t for _, t, _ in pairs}]
    out = dict(stamp=label["stamp"], phrase=look.get("phrase"), n_seen=len(look.get("objects", [])),
               n_items=len(m["items"]), truth=len(truth), found=found, missed=missed, extra=extra)

    # the bin
    lb = label.get("bin")
    out["bin_found"] = None if lb is None else bool(m["bin"] is not None and _dist(m["bin"]["xy"], lb["xy"]) <= BIN_MATCH_M)
    if lb is not None and m["bin"] is None:
        out["bin_found"] = False
    out["bin_extra"] = bool(lb is None and m["bin"] is not None)
    if out["bin_found"]:
        rim = sorted(m["bin"]["rim"], reverse=True)
        real = sorted(cfg["bin_rim_m"], reverse=True)
        out["bin_rim"] = rim
        out["bin_rim_err"] = round(max(abs(a - b) for a, b in zip(rim, real)), 4)

    # the target: what the look chose, against what the phrase means
    tgt = label.get("target")  # index into items, or None (the phrase means nothing there)
    chosen = look.get("chosen")
    by_oid = {p["oid"]: p for p in m["items"]}
    if chosen is None:
        out["target_ok"] = bool(label.get("ask_ok")) or tgt is None
        out["target_why"] = "asked" + (" (right to)" if out["target_ok"] else " (should have chosen)")
    elif chosen not in by_oid:
        out["target_ok"], out["target_why"] = False, f"{chosen} is no item after tidy"
    elif tgt is None:
        out["target_ok"], out["target_why"] = False, f"chose {chosen}, the phrase means nothing there"
    else:
        dd = _dist(by_oid[chosen]["xy"], truth[tgt]["xy"])
        out["target_ok"] = dd <= MATCH_M
        out["target_why"] = f"{chosen} {dd * 100:.1f} cm from the labelled one"

    # the target as seen (matched by place, whatever was chosen): centre, size, depth holes
    seen_t = next((m["items"][i] for i, j, _ in pairs if j == tgt), None) if tgt is not None else None
    if seen_t is not None:
        g = label.get("grasp")
        if g:
            out["centre_err"] = round(_dist(seen_t["xy"], g["xy"]), 4)
            out["centre_tol"] = g.get("tol_m", 0.01)
        if truth[tgt].get("kind") == "cube":
            out["cube_extents"] = seen_t["extents"]
            out["cube_size_err"] = cube_size_err(seen_t["extents"], *cfg["cube_size_m"])
        mk = next((o.mask for o in ov.objects if o.oid == seen_t["oid"]), None)
        out["holes"] = holes_in(d, mk)

    # time: what the look recorded live, and this replay here
    tm = look.get("timings") or {}
    res = Path(d) / "result.json"
    out["live_secs"] = json.loads(res.read_text()).get("secs") if res.exists() else None
    out["live_stages"] = tm
    out["replay_s"] = round(replay_s, 2)
    out["seen"] = m
    return out


def summary(rows: List[Dict]) -> Dict:
    s = [r for r in rows if "found" in r]
    n = len(s)
    truth = sum(r["truth"] for r in s)
    ce = [r["centre_err"] for r in s if "centre_err" in r]
    cs = [r["cube_size_err"] for r in s if "cube_size_err" in r]
    br = [r["bin_rim_err"] for r in s if "bin_rim_err" in r]
    ho = [r["holes"] for r in s if r.get("holes") is not None]
    bins = [r["bin_found"] for r in s if r["bin_found"] is not None]
    live = [r["live_secs"] for r in s if r.get("live_secs")]
    stages: Dict[str, List[float]] = {}
    for r in s:
        for k, v in (r.get("live_stages") or {}).items():
            stages.setdefault(k, []).append(v)
    return dict(
        looks=n, items_truth=truth, items_found=sum(r["found"] for r in s),
        items_recall=round(sum(r["found"] for r in s) / truth, 3) if truth else None,
        extra=sum(len(r["extra"]) for r in s), extra_per_look=round(sum(len(r["extra"]) for r in s) / n, 3) if n else None,
        bin_found=round(sum(bins) / len(bins), 3) if bins else None, bin_extra=sum(r["bin_extra"] for r in s),
        target_right=round(sum(r["target_ok"] for r in s) / n, 3) if n else None,
        centre_err_mean=round(float(np.mean(ce)), 4) if ce else None, centre_err_max=round(max(ce), 4) if ce else None,
        n_centre=len(ce),
        cube_size_err_mean=round(float(np.mean(cs)), 4) if cs else None, cube_size_err_max=round(max(cs), 4) if cs else None,
        bin_rim_err_mean=round(float(np.mean(br)), 4) if br else None, bin_rim_err_max=round(max(br), 4) if br else None,
        holes_mean=round(float(np.mean(ho)), 4) if ho else None,
        live_secs_mean=round(float(np.mean(live)), 1) if live else None,
        live_stage_mean={k: round(float(np.mean(v)), 3) for k, v in stages.items()},
        replay_s_mean=round(float(np.mean([r["replay_s"] for r in s])), 2) if s else None)


def gate(sm: Dict, g: Dict = GATE) -> List[str]:
    """What the summary misses of the gate ([] = passes)."""
    bad = []
    chk = [("items_recall", ">=", g["items_recall_min"]), ("extra_per_look", "<=", g["extra_per_look_max"]),
           ("bin_found", ">=", g["bin_found_min"]), ("target_right", ">=", g["target_right_min"]),
           ("centre_err_max", "<=", g["centre_err_max_m"]),
           ("cube_size_err_mean", "<=", g["cube_size_err_mean_max_m"]),
           ("bin_rim_err_mean", "<=", g["bin_rim_err_mean_max_m"])]
    for k, op, lim in chk:
        v = sm.get(k)
        if v is None:
            continue
        if (op == ">=" and v < lim) or (op == "<=" and v > lim):
            bad.append(f"{k} {v} (gate {op} {lim})")
    return bad


def _cm(v) -> str:
    return "-" if v is None else f"{v * 100:.1f}"


def table(rows: List[Dict]) -> str:
    h = (f"{'look':16s} {'seen':>4s} {'items':>5s} {'found':>5s} {'miss':>4s} {'extra':>5s} {'bin':>4s} {'rim':>5s} "
         f"{'target':>6s} {'ctr cm':>6s} {'cube cm':>7s} {'holes':>5s} {'live s':>6s}  note")
    lines = [h, "-" * len(h)]
    for r in rows:
        if "found" not in r:
            lines.append(f"{r['stamp']:16s} {'':>4s} {'(not scored: ' + r['why'] + ')'}")
            continue
        b = "-" if r["bin_found"] is None else ("yes" if r["bin_found"] else "NO")
        if r["bin_extra"]:
            b = "x"
        note = [] if r["target_ok"] else [r["target_why"]]
        if r["extra"]:
            note.append("extra " + ",".join(r["extra"]))
        if r["missed"]:
            note.append("missed " + ",".join(r["missed"]))
        if r.get("unsure"):
            note.append("label unsure")
        holes = "-" if r.get("holes") is None else f"{r['holes'] * 100:.0f}%"
        lines.append(f"{r['stamp']:16s} {r['n_seen']:4d} {r['n_items']:5d} {r['found']:3d}/{r['truth']:<1d} {len(r['missed']):4d} "
                     f"{len(r['extra']):5d} {b:>4s} {_cm(r.get('bin_rim_err')):>5s} {'ok' if r['target_ok'] else 'WRONG':>6s} "
                     f"{_cm(r.get('centre_err')):>6s} {_cm(r.get('cube_size_err')):>7s} "
                     f"{holes:>5s} "
                     f"{r['live_secs'] or 0:6.1f}  {'; '.join(note)}")
    return "\n".join(lines)


# --- label proposals ------------------------------------------------------------------------------
def propose(looks: Dict[str, Optional[Path]], out: Path, sheets: Optional[Path]) -> None:
    """Label proposals from today's tidy: every item and the bin as found, the chosen one as the target.
    To be confirmed by eye on the sheets (green items, blue bin, red chosen, grey scenery) before use."""
    from roplay.perception.eyes.record import replay_look

    props, pics = {}, []
    for stamp, d in looks.items():
        if d is None:
            continue
        ov, look = replay_look(d)
        m = measure(ov)
        chosen = look.get("chosen")
        items = [dict(name="?", oid=p["oid"], xy=p["xy"], extents=p["extents"]) for p in m["items"]]
        props[stamp] = dict(look=f"{stamp}/{d.name}", phrase=look.get("phrase"), recorded_chosen=chosen,
                            items=items, bin=None if m["bin"] is None else dict(oid=m["bin"]["oid"], xy=m["bin"]["xy"]),
                            target=next((i for i, p in enumerate(items) if p["oid"] == chosen), None),
                            scenery=[f"{s['oid']} {s['why']}" for s in m["scenery"]])
        if sheets is not None:
            pics.append((stamp, _picture(ov, chosen)))
        print(f"{stamp}: {len(items)} items {[p['oid'] for p in items]}, bin {m['bin'] and m['bin']['oid']}, chose {chosen}")
    out.write_text(yaml.safe_dump(props, sort_keys=False, width=140))
    if sheets is not None:
        _sheets(pics, sheets)


def _picture(ov, chosen):
    from PIL import Image, ImageDraw

    img = np.array(ov.scene.frames.color).copy()
    marks = [(o, (255, 40, 40) if o.oid == chosen else ((60, 60, 255) if o.label == "bin" else (0, 230, 0)))
             for o in ov.objects] + [(o, (150, 150, 150)) for o, _ in (ov.scenery or [])]
    for o, c in marks:
        img[o.mask] = (img[o.mask] * 0.45 + np.array(c) * 0.55).astype(np.uint8)
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for o, c in marks:
        v, u = np.nonzero(o.mask)
        if len(u):
            dr.text((u.mean() - 8, v.mean() - 6), o.oid.replace("obj_", ""), fill=(255, 255, 0) if c != (150, 150, 150) else (230, 230, 230))
    return im


def _sheets(pics, out: Path, per: int = 4) -> None:
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(pics), per):
        group = pics[k:k + per]
        w, h = group[0][1].size
        sheet = Image.new("RGB", (2 * w, 2 * h), (0, 0, 0))
        for i, (stamp, im) in enumerate(group):
            x, y = (i % 2) * w, (i // 2) * h
            sheet.paste(im, (x, y))
            ImageDraw.Draw(sheet).rectangle((x, y, x + 150, y + 14), fill=(0, 0, 0))
            ImageDraw.Draw(sheet).text((x + 3, y + 2), stamp, fill=(255, 255, 255))
        sheet.save(out / f"sheet_{k // per:02d}.png")


# --- main -----------------------------------------------------------------------------------------
def load_labels(path: Path) -> Dict:
    lab = yaml.safe_load(Path(path).read_text())
    for stamp, lk in (lab.get("looks") or {}).items():
        lk["stamp"] = stamp
    return lab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="the looks (<stamp>/<stamp_ms>_look/)")
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--looks", nargs="*", default=None, help="only these stamps")
    ap.add_argument("--json", default=str(REPO / "out" / "eyes_score.json"), help="where the scores go")
    ap.add_argument("--gate", action="store_true", help="exit 1 when the summary misses the gate")
    ap.add_argument("--propose", default=None, metavar="YAML", help="write label proposals (today's tidy) here")
    ap.add_argument("--sheets", default=None, metavar="DIR", help="with --propose: contact sheets to check them by eye")
    a = ap.parse_args(argv)

    looks = find_looks(Path(a.root))
    if a.looks:
        looks = {k: v for k, v in looks.items() if k in a.looks}
    if a.propose:
        propose(looks, Path(a.propose), Path(a.sheets) if a.sheets else None)
        return 0

    lab = load_labels(Path(a.labels))
    cfg = dict(cube_size_m=lab.get("cube_size_m", [0.073, 0.076]), bin_rim_m=lab.get("bin_rim_m", [0.375, 0.275]),
               ignore_y_min=lab.get("ignore_y_min"))
    rows = []
    for stamp, d in looks.items():
        lk = (lab.get("looks") or {}).get(stamp)
        if d is None:
            rows.append(dict(stamp=stamp, why="raw frames only, never segmented"))
            continue
        if lk is None:
            rows.append(dict(stamp=stamp, why="no label"))
            continue
        r = score_look(d, lk, cfg)
        r["unsure"] = lk.get("unsure")
        rows.append(r)
        print(f"  {stamp}: found {r['found']}/{r['truth']}, extra {len(r['extra'])}, target "
              f"{'ok' if r['target_ok'] else 'WRONG'} ({r['replay_s']:.1f} s)", flush=True)
    sm = summary(rows)
    print()
    print(table(rows))
    print()
    print("summary: " + json.dumps({k: v for k, v in sm.items() if k != "live_stage_mean"}))
    if sm["live_stage_mean"]:
        st = sorted(sm["live_stage_mean"].items(), key=lambda kv: -kv[1])
        print("live stages (mean s, recorded on the robot): " + ", ".join(f"{k} {v:.2f}" for k, v in st if v >= 0.05))
    bad = gate(sm)
    print("gate: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(dict(summary=sm, gate=GATE, gate_failed=bad, looks=rows), indent=1))
    print(f"scores: {a.json}")
    return 1 if (a.gate and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
