"""What the live tracker still misses (12-18, pp-detect2): the truth-visible frames a scorecard variant missed, grouped
(range, speed, a sighting elsewhere / none), with montage sheets of examples for a person to look at.

    PP_TRUTH=~/roplay_data/pp_truth2 PYTHONPATH=. .venv/bin/python scripts/pp_detect_misses.py <runs> --variant V \
        [--split heldout] [--out DIR]
Reads the scorecard's replay cache for the variant (scripts/pp_detect_score.py fills it); writes DIR/misses.json,
DIR/README.md and DIR/sheet_*.jpg (green ring = the truth pixel, red cross = the live sighting, if any).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main(argv=None) -> int:
    import cv2

    import pp_truth_label as T
    from pp_detect_score import HOLDOUT, MATCH_PX

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--variant", default="base")
    ap.add_argument("--split", default="heldout", choices=["all", "heldout", "train"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-group", type=int, default=4)
    a = ap.parse_args(argv)
    runs = [r for r in T.runs_of(a.runs) if (T.OUT / r.name / "truth.json").exists()]
    runs = [r for r in runs if a.split == "all" or (r.name in HOLDOUT) == (a.split == "heldout")]
    cache = T.OUT / "live_cache" if a.variant == "base" else T.OUT / "live_cache" / a.variant.replace("/", "_")
    out = Path(a.out or T.OUT / f"misses_{a.variant.replace('/', '_').replace(':', '_')}")
    out.mkdir(parents=True, exist_ok=True)
    misses = []
    for run in runs:
        t = json.loads((T.OUT / run.name / "truth.json").read_text())
        live = json.loads((cache / f"{run.name}.json").read_text())["live"]
        rig, Th = T.geometry(run)
        idx = T.index(run)
        for fr, lv in zip(t["frames"], live):
            if fr["state"] != "visible" or (fr["conf"] or 0) < 0.5:
                continue
            e = (fr.get("ev") or {}).get("l") or {}
            tuv = e["sam_uv"] if e.get("sam_uv") and e.get("sam") and e["sam"][0] >= 0.5 else fr["uvl"]
            P = np.array(fr["P"])
            if lv is not None and (np.hypot(lv["uv"][0] - tuv[0], lv["uv"][1] - tuv[1]) <= MATCH_PX + 8
                                   or np.linalg.norm(np.array(lv["P"]) - P) <= 0.15):
                continue
            d = float(np.linalg.norm(P - Th[:3, 3]))
            sp = fr.get("speed") or 0.0
            grp = "on / near the floor (z < -0.6 m)" if P[2] < -0.6 else \
                ("far >2.5 m" if d > 2.5 else "mid 1.5-2.5 m" if d > 1.5 else "near <1.5 m") + \
                  (", slow <0.8 m/s" if sp < 0.8 else "") + (", sighting elsewhere" if lv is not None else ", no sighting")
            misses.append({"run": run.name, "i": fr["i"], "n": idx[fr["i"]]["n"], "uv": tuv, "dist": round(d, 2),
                           "speed": sp, "group": grp, "live_uv": None if lv is None else lv["uv"], "z": round(float(P[2]), 2)})
    groups = {}
    for m in misses:
        groups.setdefault(m["group"], []).append(m)
    lines = [f"# Missed truth frames, variant `{a.variant}` ({a.split} runs, truth {T.OUT.name})", "",
             f"{len(misses)} missed frames. Green ring = the truth ball, red cross = the live sighting (elsewhere).", "",
             "| group | n | examples (run frame-index) | sheet |", "|---|---|---|---|"]
    tiles, labels = [], []
    for g, ms in sorted(groups.items(), key=lambda x: -len(x[1])):
        ex = [ms[k] for k in np.linspace(0, len(ms) - 1, min(a.per_group, len(ms))).astype(int)]
        for m in ex:
            img = cv2.imread(str(Path(next(r for r in runs if r.name == m["run"])) / "stereo" / f"{m['n']:06d}_l.jpg"))
            u, v = m["uv"]
            x0, y0 = int(min(max(u - 160, 0), 1920 - 320)), int(min(max(v - 160, 0), 1536 - 320))
            cr = img[y0:y0 + 320, x0:x0 + 320].copy()
            cv2.circle(cr, (int(u - x0), int(v - y0)), 18, (0, 255, 0), 2)
            if m["live_uv"] is not None:
                lu, lv_ = m["live_uv"][0] - x0, m["live_uv"][1] - y0
                if 0 <= lu < 320 and 0 <= lv_ < 320:
                    cv2.drawMarker(cr, (int(lu), int(lv_)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cr = cv2.resize(cr, (240, 240))
            cv2.putText(cr, f"{m['run'][9:15]} #{m['i']} {m['dist']}m", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1)
            tiles.append(cr)
            labels.append(f"{m['run'][9:15]} {m['i']}")
        exs = ", ".join("%s %d" % (m["run"][9:15], m["i"]) for m in ex)
        lines.append(f"| {g} | {len(ms)} | {exs} | sheet_{(len(tiles) - 1) // 20}.jpg |")
    for p in range(0, len(tiles), 20):
        tl = tiles[p:p + 20] + [np.zeros_like(tiles[0])] * (20 - len(tiles[p:p + 20]))
        cv2.imwrite(str(out / f"sheet_{p // 20}.jpg"), np.vstack([np.hstack(tl[r * 5:(r + 1) * 5]) for r in range(4)]))
    (out / "misses.json").write_text(json.dumps(misses))
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
