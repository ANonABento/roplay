"""Clip-level scoring of the asset benchmark: obs.jsonl (asset_bench.py observe) -> one estimate per clip and item
through roplay.factory.assets.clip, scored against the truth mesh; plus the studies behind its choices.

    python scripts/factory/asset_clip_score.py OUT/obs.jsonl [--chamfer] [--write OUT/clip_rows.jsonl] > clip_summary.md

Sections printed (markdown):
  1. frame selection evidence: single-frame error by hand contact, image edge, resting, angular size
  2. before / after: single frames vs the clip estimate, per clip-item and per item, with the held-out half
  3. scale anchors: what is left of the depth-scale error after each anchor (all / near / handled frames), and the
     clip estimate's error with the anchor applied
  4. shape: frame-majority class vs always-box vs always-cylinder vs residual vote, on dimension error (and Chamfer
     with --chamfer, which needs the truth meshes on this machine)

"Held-out half": thresholds were looked at on clips with an even index only (sorted by name); the odd half is
reported separately so the gain is not just from tuning on the test data.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from typing import Sequence
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from roplay.factory.assets import clip as CL  # noqa: E402

NEAR_M = 0.45  # "near" as in the 2026-12-08 report: closer than this the single-frame scale error was worst
HANDLED_HIDDEN = 0.15  # truth: this share hidden by something that is not an item = a hand is on it (as in asset_bench.py)
MIN_BASELINE_M = 0.03  # camera-pose anchor: the camera must have moved at least this far between the frames used
MIN_UP_AGREEMENT_M = 0.01  # HOT3D table: still items' lowest points must agree to 1 cm along the world's up axis


# --- two scale anchors that were tried and not kept in the library (they made the scale worse) ----------------------
def hand_scale(points_map: np.ndarray, joints_px: np.ndarray, bone_pairs: Sequence[tuple[int, int]],
               bone_lengths_m: Sequence[float]) -> CL.ScaleAnchor | None:
    """The hand as a ruler in one frame: 2-D hand keypoints lifted with the depth model's points, against known
    lengths between rigid pairs of them (palm bones; the wearer's own, or a population mean)."""
    h, w = points_map.shape[:2]
    ratios = []
    for (a, b), true_len in zip(bone_pairs, bone_lengths_m):
        pa, pb = np.round(joints_px[a]).astype(int), np.round(joints_px[b]).astype(int)
        if not (0 <= pa[0] < w and 0 <= pa[1] < h and 0 <= pb[0] < w and 0 <= pb[1] < h):
            continue
        qa, qb = points_map[pa[1], pa[0]], points_map[pb[1], pb[0]]
        if np.isfinite(qa).all() and np.isfinite(qb).all():
            ratios.append(true_len / max(float(np.linalg.norm(qa - qb)), 1e-9))
    return CL._anchor("hand", ratios)


def anchor_from_camera_poses(centroids_cam_m: np.ndarray, T_world_from_cam: np.ndarray) -> CL.ScaleAnchor | None:
    """A still item seen from a moving camera with known metric poses: find the scale s and world point c with
    R_i (s p_i) + t_i = c for every frame (least squares). Needs real camera translation between the frames."""
    p, T = np.asarray(centroids_cam_m, dtype=float), np.asarray(T_world_from_cam, dtype=float)
    n = len(p)
    if n < 2:
        return None
    A, b = np.zeros((3 * n, 4)), np.zeros(3 * n)
    for i in range(n):
        A[3 * i:3 * i + 3, 0] = T[i, :3, :3] @ p[i]
        A[3 * i:3 * i + 3, 1:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -T[i, :3, 3]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    if not np.isfinite(sol[0]) or sol[0] <= 0:
        return None
    return CL.ScaleAnchor("camera_poses", float(sol[0]), n, 0.0)


def load(path: str) -> list[dict]:
    op = gzip.open if path.endswith(".gz") else open
    return [json.loads(line) for line in op(path, "rt")]


def fit_of(row: dict, key: str = "fit") -> CL.FrameFit:
    d = dict(row[key])
    for k in ("dims_m", "dims_round_m", "dims_boxy_m", "cylinder_size_m", "box_size_m", "centroid_m"):
        d[k] = tuple(d[k])
    return CL.FrameFit(**d)


def err_mm(dims_m, truth_mm) -> np.ndarray:
    return np.abs(np.sort(np.asarray(dims_m))[::-1] * 1000 - np.asarray(truth_mm))


def line(label: str, errs: list[np.ndarray], extra: str = "") -> str:
    if not errs:
        return f"| {label} | 0 | | | | |{extra}"
    e = np.array(errs)
    w = e.max(axis=1)
    return (f"| {label} | {len(e)} | {np.median(e):.1f} / {np.percentile(e, 90):.1f} | {np.median(w):.1f} / {np.percentile(w, 90):.1f} "
            f"| {np.mean(e < 5):.0%} / {np.mean(e < 10):.0%} | {np.mean(w < 5):.0%} / {np.mean(w < 10):.0%} |{extra}")


HEAD = "| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |"
SEP = "|---|---|---|---|---|---|"


def scale_line(label: str, residual: np.ndarray) -> str:
    r = residual[np.isfinite(residual)]
    if len(r) == 0:
        return f"| {label} | 0 | | | | |"
    d = np.abs(r - 1)
    return (f"| {label} | {len(r)} | {np.median(r):.3f} | {np.percentile(r, 10):.3f} / {np.percentile(r, 90):.3f} | {np.median(d):.3f} / {np.percentile(d, 90):.3f} "
            f"| {np.mean(d < 0.05):.0%} / {np.mean(d < 0.10):.0%} |")


SCALE_HEAD = ("| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |\n|---|---|---|---|---|---|")


def table_plane_height(rows: list[dict]) -> dict[str, float]:
    """HOT3D: the camera's true height above the table per frame, from the truth poses. Up is the world axis along
    which the still items' lowest points agree best in a clip; frames of clips where they do not agree get none."""
    out: dict[str, float] = {}
    by_clip = defaultdict(list)
    for r in rows:
        if "world_min" in r:
            by_clip[r["clip"]].append(r)
    for rs in by_clip.values():
        still = defaultdict(list)
        for r in rs:
            if not r["moving"]:
                still[r["obj"]].append(r)
        if len(still) < 2:
            continue
        best = None
        for axis in range(3):
            for sign, key in ((1, "world_min"), (-1, "world_max")):  # up = +axis: tables touch the items' minimum
                lows = [sign * np.median([r[key][axis] for r in v]) for v in still.values()]
                spread = float(np.ptp(lows))
                if best is None or spread < best[0]:
                    best = (spread, axis, sign, float(np.median(lows)))
        if best is None or best[0] > MIN_UP_AGREEMENT_M:
            continue
        _, axis, sign, level = best
        for r in rs:
            cam = np.array(r["T_world_from_cam"])[axis, 3]
            h = sign * cam - level
            if h > 0.05:
                out[r["sample"]] = float(h)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("obs")
    ap.add_argument("--chamfer", action="store_true", help="also Chamfer of the clip's primitive against the truth mesh (needs the meshes)")
    ap.add_argument("--write", default=None, help="write one row per clip and item here")
    a = ap.parse_args()
    rows = load(a.obs)
    P = print
    if a.write:
        open(a.write, "w").close()  # start the per-clip rows afresh; each dataset appends below
    for ds in sorted({r["dataset"] for r in rows}):
        R = [r for r in rows if r["dataset"] == ds]
        clips = sorted({r["clip"] for r in R})
        tune = set(clips[0::2])
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in R:
            groups[(r["clip"], r["obj"])].append(r)
        for g in groups.values():
            g.sort(key=lambda r: r["frame_index"])
        P(f"\n## {ds}: {len(R)} frame-items, {len(groups)} clip-items, {len(clips)} clips, {len({r['obj'] for r in R})} items\n")

        # ---- 1. frame selection evidence (single frames, MoGe-2) ----
        ok = [r for r in R if not r["fit"]["error"]]
        E = lambda rs: [err_mm(r["fit"]["dims_m"], r["truth_dims_mm"]) for r in rs]  # noqa: E731

        def sc_txt(rs):
            s = np.array([r["depth_scale"] for r in rs if r.get("depth_scale")])
            return f" {np.median(np.abs(s - 1)):.3f} / {np.percentile(np.abs(s - 1), 90):.3f} |" if len(s) else " |"

        P(f"### {ds}: single frames, by what the frame selection measures (tuning half: {len(tune)} clips)\n")
        P(HEAD + " depth scale off by: median / P90 |\n" + SEP + "---|")
        T = [r for r in ok if r["clip"] in tune]
        P(line("all frames with a fit (tuning half)", E(T), sc_txt(T)))
        for lo, hi in ((0, 0.0001), (0.0001, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01)):
            sel = [r for r in T if r["fit"]["hand_contact"] is not None and lo <= r["fit"]["hand_contact"] < hi]
            P(line(f"hand contact {lo:.0%}-{min(hi, 1):.0%}", E(sel), sc_txt(sel)))
        for name, sel in (("cut off by the image edge", [r for r in T if r["fit"]["touches_border"]]),
                          ("whole in the image", [r for r in T if not r["fit"]["touches_border"]]),
                          ("resting on a seen plane", [r for r in T if r["fit"]["resting"]]),
                          ("not resting", [r for r in T if not r["fit"]["resting"]]),
                          ("truth: moving", [r for r in T if r["moving"]]), ("truth: still", [r for r in T if not r["moving"]])):
            P(line(name, E(sel), sc_txt(sel)))
        free = [r for r in T if r["fit"]["hand_contact"] is not None and r["fit"]["hand_contact"] <= CL.MAX_HAND_CONTACT and not r["fit"]["touches_border"]]
        for lo, hi in ((0, 0.008), (0.008, 0.03), (0.03, 0.06), (0.06, 9)):
            sel = [r for r in free if lo <= r["fit"]["solid_angle_sr"] < hi]
            P(line(f"hand-free, whole, angular size {lo}-{hi} sr", E(sel), sc_txt(sel)))
        for name, sel in ((f"hand contact at or under {CL.MAX_HAND_CONTACT:.0%} (the rule)", [r for r in T if r["fit"]["hand_contact"] is not None and r["fit"]["hand_contact"] <= CL.MAX_HAND_CONTACT]),
                          (f"hand contact over {CL.MAX_HAND_CONTACT:.0%}", [r for r in T if r["fit"]["hand_contact"] is not None and r["fit"]["hand_contact"] > CL.MAX_HAND_CONTACT])):
            P(line(name, E(sel), sc_txt(sel)))
        good_all = [r for r in ok if not fit_of(r).reject_reasons()]
        P(line("ALL clips: frames the selection keeps", E(good_all), sc_txt(good_all)))
        bad_all = [r for r in ok if fit_of(r).reject_reasons()]
        P(line("ALL clips: frames the selection rejects", E(bad_all), sc_txt(bad_all)))
        mv = [r for r in good_all if r["moving"]]
        P(f"\nOf the {len(good_all)} kept frames, {len(mv)} are of an item that is in fact moving (truth); of the {len(bad_all)} rejected, "
          f"{sum(r['moving'] for r in bad_all)} are.")

        # ---- 2. before / after ----
        true_h = table_plane_height(R) if ds == "hot3d" else {}
        est: dict[tuple, CL.ClipEstimate] = {}
        est_render: dict[tuple, CL.ClipEstimate] = {}
        for key, g in groups.items():
            est[key] = CL.estimate_from_fits([fit_of(r) for r in g])
            est_render[key] = CL.estimate_from_fits([fit_of(r, "fit_render") for r in g])
        truth = {key: g[0]["truth_dims_mm"] for key, g in groups.items()}
        tclass = {key: g[0]["truth_class"] for key, g in groups.items()}
        okk = [k for k in groups if est[k].ok]
        P(f"\n### {ds}: before / after\n")
        P(f"Clip-items with an estimate: {len(okk)} of {len(groups)} ({len(okk) / len(groups):.0%}); the rest say \"not enough good frames\". "
          f"Items covered: {len({k[1] for k in okk})} of {len({k[1] for k in groups})}. Frames used per estimate: median "
          f"{np.median([len(est[k].frames_used) for k in okk]):.0f}.\n")
        P(HEAD + "\n" + SEP)
        first = [g[0] for g in groups.values() if not g[0]["fit"]["error"]]
        P(line("before: one frame (the clip's first), every clip-item", E(first)))
        P(line("before: every single frame", E(ok)))
        first_ok = [groups[k][0] for k in okk if not groups[k][0]["fit"]["error"]]
        P(line("before: the clip's first frame, clip-items that get an estimate", E(first_ok)))
        allmed = {}
        for key, g in groups.items():
            fits = [r for r in g if not r["fit"]["error"]]
            if len(fits) >= CL.MIN_GOOD_FRAMES:
                allmed[key] = np.median(np.array([np.sort(r["fit"]["dims_m"])[::-1] for r in fits]), axis=0)
        P(line("median over all the clip's frames (no selection)", [err_mm(v, truth[k]) for k, v in allmed.items()]))
        P(line("median over all frames, clip-items that get an estimate", [err_mm(allmed[k], truth[k]) for k in okk if k in allmed]))
        P(line("AFTER: clip estimate (selection + median)", [err_mm(est[k].dims_m, truth[k]) for k in okk]))
        P(line("AFTER, held-out half of the clips", [err_mm(est[k].dims_m, truth[k]) for k in okk if k[0] not in tune]))
        P(line("AFTER, tuning half", [err_mm(est[k].dims_m, truth[k]) for k in okk if k[0] in tune]))
        for cls in ("round", "boxy", "irregular"):
            P(line(f"AFTER, truth {cls}", [err_mm(est[k].dims_m, truth[k]) for k in okk if tclass[k] == cls]))
        okr = [k for k in groups if est_render[k].ok]
        P(line("same clip estimate on truth depth (upper bound)", [err_mm(est_render[k].dims_m, truth[k]) for k in okr]))
        P(line("truth depth, clip-items that get a MoGe estimate", [err_mm(est_render[k].dims_m, truth[k]) for k in okk if est_render[k].ok]))
        # per item: median over its clips
        by_item = defaultdict(list)
        for k in okk:
            by_item[k[1]].append(np.array(est[k].dims_m))
        P(line("AFTER, per item (median of its clips' estimates)", [err_mm(np.median(v, axis=0), truth[next(k for k in okk if k[1] == o)]) for o, v in by_item.items()]))
        by_item_f = defaultdict(list)
        for r in ok:
            by_item_f[r["obj"]].append(np.sort(r["fit"]["dims_m"])[::-1])
        P(line("before, per item (median of all its single frames)", [err_mm(np.median(v, axis=0), next(r["truth_dims_mm"] for r in ok if r["obj"] == o)) for o, v in by_item_f.items()]))
        # uncertainty: does the reported spread say when the estimate is off?
        sp = np.array([max(est[k].dims_spread_m) * 1000 for k in okk])
        wr = np.array([err_mm(est[k].dims_m, truth[k]).max() for k in okk])
        if len(okk) > 10:
            lo_half, hi_half = wr[sp <= np.median(sp)], wr[sp > np.median(sp)]
            P(f"\nReported spread (largest of the three, robust SD across frames): median {np.median(sp):.1f} mm, P90 {np.percentile(sp, 90):.1f} mm. "
              f"Worst-dimension error where the spread is below its median: {np.median(lo_half):.1f} mm; above: {np.median(hi_half):.1f} mm. "
              f"Share of clip-items whose worst error is within 2 x the spread: {np.mean(wr <= 2 * sp):.0%} (the spread is frame-to-frame "
              f"agreement; a scale error common to all frames is not in it).")
        agree = np.mean([est[k].shape_class == tclass[k] for k in okk]) if okk else float("nan")
        P(f"Class agrees with the truth mesh's class: clip estimate {agree:.0%} (n {len(okk)}); single frames {np.mean([r['fit']['shape_class'] == r['truth_class'] for r in ok]):.0%} (n {len(ok)}).")

        # ---- 3. scale anchors ----
        P(f"\n### {ds}: scale anchors (MoGe depth / truth depth under the item's mask, after each anchor)\n")
        fr = [r for r in ok if r.get("depth_scale")]
        sc = np.array([r["depth_scale"] for r in fr])
        near = np.array([r["depth_m"] < NEAR_M for r in fr])
        handled = np.array([r["moving"] or r["hidden_by_other"] > HANDLED_HIDDEN for r in fr])
        kept = np.array([not fit_of(r).reject_reasons() for r in fr])

        def report(name: str, corr: np.ndarray) -> None:
            res = sc * corr
            P(f"\n**{name}** (frames where the anchor exists: {int(np.isfinite(corr).sum())} of {len(fr)})\n\n{SCALE_HEAD}")
            for label, sel in (("all", np.ones(len(fr), bool)), (f"near (< {NEAR_M} m)", near), ("handled (moving or hand on it)", handled),
                               ("still and hand-free (truth)", ~handled), ("frames the selection keeps", kept)):
                have = sel & np.isfinite(corr)
                P(scale_line(f"{label}: no anchor, same frames", sc[have]))
                P(scale_line(f"{label}: with the anchor", res[have]))

        report("no anchor", np.ones(len(fr)))
        frame_scale: dict[str, dict[str, float]] = defaultdict(dict)  # anchor name -> sample -> correction
        # (a) plane height
        corr = np.full(len(fr), np.nan)
        for i, r in enumerate(fr):
            true = r.get("plane_true_m") if ds == "dexycb" else true_h.get(r["sample"])
            if true and r["fit"]["plane_distance_m"]:
                corr[i] = true / r["fit"]["plane_distance_m"]
                frame_scale["plane"][r["sample"]] = corr[i]
        report("support-plane height (true camera height above the table known)", corr)
        # one scale per clip, by the library's anchor_from_plane_height (good frames with the item resting on the plane)
        clip_plane = {}
        for key, g in groups.items():
            heights = {r["frame"]: (r.get("plane_true_m") if ds == "dexycb" else true_h.get(r["sample"])) for r in g}
            an = CL.anchor_from_plane_height([fit_of(r) for r in g if not r["fit"]["error"]], {k: v for k, v in heights.items() if v})
            if an is not None:
                clip_plane[key] = an.scale
        corr = np.array([clip_plane.get((r["clip"], r["obj"]), np.nan) for r in fr])
        report("support-plane height, one scale per clip (the library's anchor: median over good resting frames)", corr)
        # (b) known item: ideal = the other items' own depth scale in the same frame
        by_frame = defaultdict(list)
        for r in fr:
            by_frame[r["frame"]].append(r)
        corr = np.full(len(fr), np.nan)
        for i, r in enumerate(fr):
            o = [x["depth_scale"] for x in by_frame[r["frame"]] if x["obj"] != r["obj"] and not x["moving"]]
            if o:
                corr[i] = 1.0 / np.median(o)
        report("known item, ideal (the still other items' true depth scale in the same frame)", corr)
        # realistic: another item's clip estimate against its known size
        ref_scale = {}
        for key in groups:
            refs = [CL.anchor_from_known_item(est[k].dims_m, np.array(truth[k]) / 1000).scale for k in okk if k[0] == key[0] and k[1] != key[1]]
            if refs:
                ref_scale[key] = float(np.median(refs))
        corr = np.array([ref_scale.get((r["clip"], r["obj"]), np.nan) for r in fr])
        report("known item, realistic (other items' clip estimates vs their known sizes; median over them)", corr)
        # (c) hand as a ruler
        if any(r.get("hand") for r in fr):
            corr = np.array([(r["hand"]["scale"] if r.get("hand") and r["hand"]["scale"] and r["hand"]["pairs"] >= 2 else np.nan) for r in fr])
            report("hand as a ruler, true palm lengths, labelled 2-D keypoints (>= 2 palm pairs seen)", corr)
            close = np.array([bool(r.get("hand")) and r["hand"]["to_item_m"] < 0.15 for r in fr])
            have = np.isfinite(corr) & close
            P(f"\nHand within 15 cm of the item ({int(have.sum())} frames):\n\n{SCALE_HEAD}")
            P(scale_line("no anchor", sc[have]))
            P(scale_line("with the hand anchor", (sc * corr)[have]))
            dr = np.array([(r["hand"]["depth_ratio"] if r.get("hand") and r["hand"]["depth_ratio"] else np.nan) for r in fr])
            P(scale_line("hand's own depth scale / item's depth scale (is the hand at the item's scale?)", (dr / sc)[have]))
            for r in fr:
                if r.get("hand") and r["hand"]["scale"] and r["hand"]["pairs"] >= 2:
                    frame_scale["hand"][r["sample"]] = r["hand"]["scale"]
        # (d) camera poses
        if ds == "hot3d":
            pose_scale = {}
            for key, g in groups.items():
                use = [r for r in g if not r["fit"]["error"] and not fit_of(r).reject_reasons() and "T_world_from_cam" in r]
                if len(use) < CL.MIN_GOOD_FRAMES:
                    continue
                Ts = np.array([r["T_world_from_cam"] for r in use])
                base = float(np.linalg.norm(Ts[:, :3, 3] - Ts[:, :3, 3].mean(axis=0), axis=1).max())
                an = anchor_from_camera_poses(np.array([r["fit"]["centroid_m"] for r in use]), Ts)
                if an is not None and base >= MIN_BASELINE_M:
                    pose_scale[key] = (an.scale, base, bool(any(r["moving"] for r in use)))
            corr = np.array([pose_scale.get((r["clip"], r["obj"]), (np.nan,))[0] for r in fr])
            report(f"camera poses (device poses known; kept frames, camera moved >= {MIN_BASELINE_M * 100:.0f} cm)", corr)
            b = np.array([v[1] for v in pose_scale.values()])
            if len(b):
                P(f"\nCamera movement within the frames used: median {np.median(b) * 100:.0f} cm, P10 {np.percentile(b, 10) * 100:.0f} cm, P90 {np.percentile(b, 90) * 100:.0f} cm "
                  f"({len(b)} clip-items; {sum(v[2] for v in pose_scale.values())} include a frame where the item in fact moved).")
                for lo, hi in ((0.03, 0.10), (0.10, 0.20), (0.20, 9)):
                    keys = {k for k, v in pose_scale.items() if lo <= v[1] < hi}
                    sel = np.array([(r["clip"], r["obj"]) in keys for r in fr]) & kept
                    P(scale_line(f"camera moved {lo * 100:.0f}-{hi * 100:.0f} cm: with the anchor, kept frames", (sc * corr)[sel]))
        else:
            pose_scale = {}
        # anchors applied to the clip estimate
        P(f"\n**Clip estimate with each anchor applied** (clip-items where both exist)\n\n{HEAD}\n{SEP}")

        def clip_with(name: str, scales: dict[tuple, float]) -> None:
            keys = [k for k in okk if k in scales]
            P(line(f"{name}: without", [err_mm(est[k].dims_m, truth[k]) for k in keys]))
            P(line(f"{name}: with", [err_mm(np.array(est[k].dims_m) * scales[k], truth[k]) for k in keys]))

        clip_with("plane height (per clip)", clip_plane)
        clip_with("known item, realistic", ref_scale)
        clip_with("camera poses", {k: v[0] for k, v in pose_scale.items()})
        ideal = {}
        for k in okk:
            v = [r["depth_scale"] for r in groups[k] if r["frame"] in est[k].frames_used and r.get("depth_scale")]
            if v:
                ideal[k] = 1.0 / float(np.median(v))
        clip_with("perfect scale (the item's own true depth scale; the bound for any anchor)", ideal)
        if frame_scale["hand"]:  # the hand anchor is per frame and exists mostly in frames the selection rejects
            keys, with_, without = [], [], []
            for key, g in groups.items():
                hf = [r for r in g if r["sample"] in frame_scale["hand"] and not r["fit"]["error"] and not r["fit"]["touches_border"]]
                if len(hf) >= CL.MIN_GOOD_FRAMES:
                    d = np.array([np.sort(r["fit"]["dims_m"])[::-1] for r in hf])
                    s = np.array([frame_scale["hand"][r["sample"]] for r in hf])
                    keys.append(key)
                    without.append(err_mm(np.median(d, axis=0), truth[key]))
                    with_.append(err_mm(np.median(d * s[:, None], axis=0), truth[key]))
            P(line("frames with the hand visible (item usually in the hand), median over them: without", without))
            P(line("frames with the hand visible, each scaled by its hand anchor: with", with_))

        # ---- 4. shape ----
        P(f"\n### {ds}: shape (clip-items with an estimate, n {len(okk)})\n")
        P(HEAD + " class agrees |\n" + SEP + "---|")

        def variant(k, mode):
            g = [fit_of(r) for r in groups[k] if r["frame"] in est[k].frames_used]
            rd = np.median(np.array([f.dims_round_m for f in g]), axis=0)
            bx = np.median(np.array([f.dims_boxy_m for f in g]), axis=0)
            rc, rb = est[k].rel_residual_cylinder, est[k].rel_residual_box
            if mode == "library":
                return np.array(est[k].dims_m), est[k].shape_class
            if mode == "box":
                return bx, "boxy"
            if mode == "round":
                return rd, "round"
            if mode == "residual":  # the single-frame rule applied to the clip's median residuals
                from roplay.factory.assets import shape as S
                if min(rc, rb) > S.IRREGULAR_REL_RESIDUAL:
                    return bx, "irregular"
                return (rd, "round") if rc < S.ROUND_WIN_RATIO * rb else (bx, "boxy")
            if mode == "oracle":
                return (rd, "round") if err_mm(rd, truth[k]).max() < err_mm(bx, truth[k]).max() else (bx, "boxy")
            return (rd if est[k].shape_class == "round" else bx), est[k].shape_class  # the frames' majority class picks

        chosen = {}
        for mode, label in (("majority", "frames' majority class picks the completion"), ("residual", "clip's median residuals, single-frame rule"),
                            ("library", f"cylinder completion only if over {CL.ROUND_DIMS_SHARE:.0%} of frames say round (the library's rule)"),
                            ("box", "always the box completion"), ("round", "always the cylinder completion"),
                            ("oracle", "the better of the two per clip-item (bound: a perfect class call)")):
            vs = {k: variant(k, mode) for k in okk}
            chosen[mode] = vs
            ag = np.mean([v[1] == tclass[k] for k, v in vs.items()]) if mode in ("majority", "residual") else float("nan")
            P(line(label, [err_mm(v[0], truth[k]) for k, v in vs.items()], f" {ag:.0%} |" if np.isfinite(ag) else " |"))
        for cls in ("round", "boxy", "irregular"):
            ks = [k for k in okk if tclass[k] == cls]
            P(line(f"truth {cls}: majority class", [err_mm(chosen["majority"][k][0], truth[k]) for k in ks]))
            P(line(f"truth {cls}: always box", [err_mm(chosen["box"][k][0], truth[k]) for k in ks]))
        if a.chamfer:
            import trimesh

            from asset_datasets.common import load_mesh_m
            from roplay.factory.assets import metrics as M

            meshes: dict[str, np.ndarray] = {}
            ch = defaultdict(list)
            mesh_of = {(r["clip"], r["obj"]): r.get("mesh") for r in R}
            if not all(mesh_of.values()):  # rows written before they carried the mesh: take it from the samples
                for sp in Path(a.obs).parent.glob("samples_*.jsonl"):
                    for s in map(json.loads, sp.read_text().splitlines()):
                        if "clip" in s and not mesh_of.get((s["clip"], s["obj"])):
                            mesh_of[(s["clip"], s["obj"])] = s["mesh"]
            for k in okk:
                path = mesh_of.get(k)
                if not path:
                    continue
                if path not in meshes:
                    meshes[path] = M.sample_surface(load_mesh_m(path))
                e = est[k]
                cyl = trimesh.creation.cylinder(radius=e.cylinder_size_m[0] / 2, height=max(e.cylinder_size_m[1], 1e-3), sections=48)
                box = trimesh.creation.box(extents=np.maximum(e.box_size_m, 1e-3))
                c_cyl = M.surface_distance(M.sample_surface(cyl), meshes[path]).chamfer_mm
                c_box = M.surface_distance(M.sample_surface(box), meshes[path]).chamfer_mm
                ch["majority class primitive"].append(c_cyl if e.shape_class == "round" else c_box)
                ch["always the box"].append(c_box)
                ch["always the cylinder"].append(c_cyl)
                ch["lower residual of the two"].append(c_cyl if e.rel_residual_cylinder < e.rel_residual_box else c_box)
                ch["better of the two (bound)"].append(min(c_cyl, c_box))
            P("\n| primitive kept for the clip-item | n | Chamfer median / P90 mm |\n|---|---|---|")
            for name, v in ch.items():
                P(f"| {name} | {len(v)} | {np.median(v):.1f} / {np.percentile(v, 90):.1f} |")
        if a.write:
            with open(a.write, "a") as f:
                for k in groups:
                    e = est[k]
                    f.write(json.dumps({"dataset": ds, "clip": k[0], "obj": k[1], "name": groups[k][0]["name"], "truth_class": tclass[k],
                                        "truth_dims_mm": truth[k], "frames": len(groups[k]), **e.as_dict(),
                                        "err_mm": None if not e.ok else [round(float(x), 2) for x in err_mm(e.dims_m, truth[k])],
                                        "render": est_render[k].as_dict()}) + "\n")


if __name__ == "__main__":
    main()
