"""Where the asset benchmark's gap comes from: paired comparisons over rows.jsonl (see asset_bench.py).

For each dataset, on the same samples: MoGe-2 fit vs the same fit on truth depth, with and without the depth-scale
error; depth scale by distance / hand / motion; class confusion; zoomed view vs frame; loose vs tight mask; depth
camera vs truth depth; the generated meshes (dimensions, proportions, pieces).

    python scripts/factory/asset_bench_gap.py results/asset_bench/2026-12-08/rows.jsonl.gz
"""
import collections
import gzip
import json
import sys

import numpy as np

HAND_HIDDEN_MIN = 0.15  # as in asset_bench.py
_open = gzip.open if sys.argv[1].endswith(".gz") else open
rows = [json.loads(line) for line in _open(sys.argv[1], "rt")]
ok = [r for r in rows if "err_mm" in r]
bad = [r for r in rows if "error" in r]
print("rows", len(rows), "ok", len(ok), "errors", len(bad), collections.Counter((r["dataset"], r["method"]) for r in bad))
print("error kinds", collections.Counter(r["error"][:40] for r in bad).most_common(5))
by = collections.defaultdict(dict)
for r in ok:
    by[r["sample"]][r["method"]] = r
def med(x): return float(np.median(x)) if len(x) else float("nan")
for ds in ("hot3d", "dexycb"):
    S = {k: v for k, v in by.items() if k.startswith(ds)}
    print("==", ds, len(S))
    # paired: samples with all of moge_plane, moge_noplane, render_noplane
    need = ("moge_plane", "moge_noplane", "render_noplane")
    P = [v for v in S.values() if all(m in v for m in need)]
    if P:
        e = {m: np.array([v[m]["err_mm"] for v in P]) for m in need}
        sc = np.array([v["moge_plane"]["depth_scale"] or np.nan for v in P])
        fixed = np.abs(np.array([v["moge_noplane"]["dims_mm"] for v in P]) / sc[:, None] - np.array([v["moge_noplane"]["truth_dims_mm"] for v in P]))
        print(" paired n", len(P), {m: (round(med(e[m]), 1), round(float(np.percentile(e[m], 90)), 1)) for m in need},
              "moge_noplane scale-fixed", round(float(np.nanmedian(fixed)), 1), round(float(np.nanpercentile(fixed, 90)), 1))
        # scale vs distance / size / hand
        d = np.array([v["moge_plane"]["depth_m"] for v in P]); px = np.array([v["moge_plane"]["mask_px"] for v in P])
        hand = np.array([v["moge_plane"]["hidden_by_other"] > HAND_HIDDEN_MIN for v in P]); mov = np.array([v["moge_plane"]["moving"] for v in P])
        for name, sel in (("depth<0.45", d < 0.45), ("0.45-0.7", (d >= 0.45) & (d < 0.7)), (">=0.7", d >= 0.7), ("hand", hand), ("no hand", ~hand), ("moving", mov), ("still", ~mov)):
            if sel.sum():
                s = sc[sel]
                print(f"  scale {name:10s} n {int(sel.sum()):3d} median {np.nanmedian(s):.3f} P10 {np.nanpercentile(s,10):.3f} P90 {np.nanpercentile(s,90):.3f} | |scale-1| median {np.nanmedian(np.abs(s-1)):.3f}"
                      f" | moge_plane err med {med(e['moge_plane'][sel]):.1f} render err med {med(e['render_noplane'][sel]):.1f}")
        w = e["moge_plane"].max(1)
        from scipy.stats import spearmanr
        print("  spearman worst-dim err vs |log scale|:", spearmanr(w, np.abs(np.log(sc)), nan_policy="omit")[0].round(2), " vs mask_px:", spearmanr(w, px)[0].round(2),
              " vs visible:", spearmanr(w, [v["moge_plane"]["visible_fraction"] for v in P])[0].round(2))
        # class confusion
        for m in ("moge_plane", "render_noplane"):
            c = collections.Counter((v[m]["truth_class"], v[m]["est_class"]) for v in P)
            print("  confusion", m, {f"{a[:3]}->{b[:3]}": n for (a, b), n in sorted(c.items())})
    # zoom paired
    Z = [v for v in S.values() if "mogezoom_plane" in v and "moge_plane" in v]
    if Z:
        print(" zoom paired n", len(Z), "moge_plane", round(med(np.array([v["moge_plane"]["err_mm"] for v in Z])), 1), "zoom", round(med(np.array([v["mogezoom_plane"]["err_mm"] for v in Z])), 1),
              "scale wide", round(med([v["moge_plane"]["depth_scale"] for v in Z if v["moge_plane"]["depth_scale"]]), 3), "zoom", round(med([v["mogezoom_plane"]["depth_scale"] for v in Z if v["mogezoom_plane"]["depth_scale"]]), 3),
              "|scale-1| wide", round(med([abs(v["moge_plane"]["depth_scale"] - 1) for v in Z if v["moge_plane"]["depth_scale"]]), 3), "zoom", round(med([abs(v["mogezoom_plane"]["depth_scale"] - 1) for v in Z if v["mogezoom_plane"]["depth_scale"]]), 3))
        small = [v for v in Z if v["moge_plane"]["mask_px"] < 2500]
        print("  small items (<2500 px) n", len(small), "moge_plane", round(med(np.array([v["moge_plane"]["err_mm"] for v in small])), 1), "zoom", round(med(np.array([v["mogezoom_plane"]["err_mm"] for v in small])), 1))
    # loose mask paired
    Lm = [v for v in S.values() if "moge_loosemask" in v and "moge_plane" in v]
    if Lm:
        print(" loose mask paired n", len(Lm), "tight", round(med(np.array([v["moge_plane"]["err_mm"] for v in Lm])), 1), "loose", round(med(np.array([v["moge_loosemask"]["err_mm"] for v in Lm])), 1))
    # sensor vs render paired
    Q = [v for v in S.values() if "sensor_noplane" in v and "render_noplane" in v]
    if Q:
        print(" sensor paired n", len(Q), {m: (round(med(np.array([v[m]["err_mm"] for v in Q if m in v])), 1), round(float(np.percentile(np.array([v[m]["err_mm"] for v in Q if m in v]), 90)), 1)) for m in ("render_noplane", "sensor_noplane", "sensor_plane", "moge_plane", "moge_noplane", "mogezoom_plane")  if any(m in v for v in Q)})
    # trellis
    T = [v for v in S.values() if "trellis_oracle" in v]
    if T:
        for m in ("trellis_moge", "trellis_oracle", "moge_plane", "render_noplane"):
            rr = [v[m] for v in T if m in v]
            print(f"  trellis subset {m:15s} n {len(rr)} dim err med {med(np.array([r['err_mm'] for r in rr])):.1f} P90 {np.percentile(np.array([r['err_mm'] for r in rr]), 90):.1f} chamfer med {med([r['chamfer_mm'] for r in rr]):.1f} F5 {med([r['f_tight'] for r in rr]):.2f} class agree {np.mean([r['est_class'] == r['truth_class'] for r in rr]):.2f}")
        # proportions: longest/middle ratio, generated vs truth
        ro = [v["trellis_oracle"] for v in T]
        rat = np.array([(r["dims_mm"][0] / r["dims_mm"][1]) / (r["truth_dims_mm"][0] / r["truth_dims_mm"][1]) for r in ro])
        rat2 = np.array([(r["dims_mm"][1] / max(r["dims_mm"][2], 1e-6)) / (r["truth_dims_mm"][1] / r["truth_dims_mm"][2]) for r in ro])
        print("  trellis long/mid ratio vs truth: median", round(med(rat), 2), "P10", round(float(np.percentile(rat, 10)), 2), "P90", round(float(np.percentile(rat, 90)), 2), "within 10%:", round(float(np.mean(np.abs(rat - 1) < 0.1)), 2),
              "| mid/short: median", round(med(rat2), 2), "P10", round(float(np.percentile(rat2, 10)), 2), "P90", round(float(np.percentile(rat2, 90)), 2))
        print("  trellis pieces median", med([r["pieces"] for r in ro]), "watertight", sum(r["watertight"] for r in ro), "of", len(ro))
