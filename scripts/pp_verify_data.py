"""Training patches for the candidate verifier (roplay.rally.ball_verify) from the SAM-checked ball truth (12-18,
pp-detect2). For every pair of the given runs: the whole-frame colour candidates exactly as the tracker's search makes
them (the looser TRACK rule: a superset of the strict one), each labelled from SAM and the truth only:

  ball      within LABEL_PX (+ its radius) of a truth `visible` ball (the scorecard's truth pixel) or of any SAM ball
            >= SAM_POS seen in that frame (crops around the flights, the SAM tracker, crops at live sightings, the
            whole-frame samples): a ball in play, held, rolling or at rest -- the verifier says "ball", the tracker's
            rules decide play
  not ball  inside a window SAM looked at (a crop, or a whole-frame sample) with no SAM ball >= SAM_NEG within NEG_PX
            and no truth ball within NEG_PX: the counter edge, faces, arms, the shirt logo, ...
  (unsure: neither -- not used)

    PP_TRUTH=~/roplay_data/pp_truth2 PYTHONPATH=. .venv/bin/python scripts/pp_verify_data.py <runs> --out <npz>

The held-out runs (scripts/pp_detect_score.py HOLDOUT) are refused unless --allow-holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

LABEL_PX = 8.0
SAM_POS = 0.5
SAM_NEG = 0.2
NEG_PX = 30.0
CROP = 336
CAP = 96  # candidates per frame (stereo.DETECT2_ON search_cap)
WHOLE_MIN_R = 10.0  # full-res px


def run_patches(run: str):
    import cv2

    import pp_truth_label as T
    from roplay.rally import stereo as S
    from roplay.rally.ball_verify import patches

    run = Path(run)
    d = T.OUT / run.name
    truth = json.loads((d / "truth.json").read_text())
    sam = json.loads((d / "sam.json").read_text())
    ev = T.sam_evidence(d)
    for jid, dets in sam["crops"].items():  # crops at live sightings: SAM's own judgement of those pixels
        if jid.startswith("live_"):
            ev.setdefault((int(jid.split("_")[1]), "l"), []).extend(dets)
    for jid, dets in sam["frames"].items():
        ev.setdefault((int(jid.split("_")[0]), "l"), []).extend(dets)
    win = {}
    for j in json.loads((d / "sam_jobs.json").read_text())["crops"]:
        if j["side"] == "l" and j["id"] in sam["crops"]:
            i = int(j["id"].split("_")[1]) if j["id"].startswith("live") else int(j["id"].split("_")[0])
            x0 = min(max(int(round(j["u"] - CROP / 2)), 0), 1920 - CROP)
            y0 = min(max(int(round(j["v"] - CROP / 2)), 0), 1536 - CROP)
            win.setdefault(i, []).append((x0, y0, x0 + CROP, y0 + CROP))
    whole = {int(j.split("_")[0]) for j in sam["frames"]}
    idx = T.index(run)
    X, y, meta = [], [], []
    prev = None
    for fr, rec in zip(truth["frames"], idx):
        i = fr["i"]
        L = cv2.imread(str(run / "stereo" / f"{rec['n']:06d}_l.jpg"), cv2.IMREAD_REDUCED_COLOR_2)[:, :, ::-1]
        bls = S.blobs_in_mask(S.orange_mask_near(L), 2, max_blobs=CAP)
        tb = []
        if fr["state"] == "visible" and fr.get("uvl"):
            e = (fr.get("ev") or {}).get("l") or {}
            tb.append(e["sam_uv"] if e.get("sam_uv") and e.get("sam") and e["sam"][0] >= 0.5 else fr["uvl"])
        if fr["state"] == "occluded" and fr.get("uvl"):
            tb.append(fr["uvl"])  # (unsure near it: never a negative)
        dets = ev.get((i, "l"), [])
        keep = []
        for b in bls:
            near_t = [np.hypot(b.u - u, b.v - v) for u, v in tb]
            pos = any(dd <= LABEL_PX + b.r_px for dd in near_t[:1] if fr["state"] == "visible") or any(
                s >= SAM_POS and np.hypot(b.u - u, b.v - v) <= LABEL_PX + max(r, b.r_px) for s, u, v, r in dets)
            if pos:
                keep.append((b, 1))
                continue
            # a whole-frame sample (1/2 scale: a far ball is 2-5 px there) vouches only for blobs big enough for SAM to
            # judge at that scale (v1 of this data took far balls for 'not ball': the verifier then dropped them)
            covered = (i in whole and b.r_px >= WHOLE_MIN_R) or any(
                x0 + 16 <= b.u < x1 - 16 and y0 + 16 <= b.v < y1 - 16 for x0, y0, x1, y1 in win.get(i, []))
            if not covered:
                continue
            if any(dd <= NEG_PX for dd in near_t) or any(s >= SAM_NEG and np.hypot(b.u - u, b.v - v) <= NEG_PX + r
                                                         for s, u, v, r in dets):
                continue
            keep.append((b, 0))
        if keep:
            X.append(patches(L, prev, [(b.u, b.v) for b, _ in keep], 2))
            y += [c for _, c in keep]
            meta += [[i, b.u, b.v, b.r_px] for b, _ in keep]
        prev = L
    X = np.concatenate(X) if X else np.zeros((0, 32, 32, 6), np.uint8)
    return run.name, X, np.array(y, np.uint8), np.array(meta, np.float32)


def main(argv=None) -> int:
    from pp_detect_score import HOLDOUT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--allow-holdout", action="store_true")
    a = ap.parse_args(argv)
    runs = [r for r in a.runs if (Path(r) / "stereo" / "index.jsonl").exists()]
    bad = [r for r in runs if Path(r).name in HOLDOUT]
    if bad and not a.allow_holdout:
        raise SystemExit(f"held-out runs given: {bad}")
    out = {}
    with Pool(min(a.workers, 3)) as pool:
        for name, X, y, meta in pool.imap_unordered(run_patches, runs):
            out[name] = (X, y, meta)
            print(f"{name}: {len(y)} patches, ball {int(y.sum())}, not ball {int((y == 0).sum())}", flush=True)
    names = sorted(out)
    np.savez_compressed(a.out, X=np.concatenate([out[n][0] for n in names]), y=np.concatenate([out[n][1] for n in names]),
                        meta=np.concatenate([out[n][2] for n in names]),
                        run=np.concatenate([np.full(len(out[n][1]), k) for k, n in enumerate(names)]), names=np.array(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
