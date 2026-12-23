"""Training curves of scripts/warp/stroke_train.py runs (PPO logs) against sim-seconds, for
docs/research/stroke_learning_warp.md: Warp validation return rate (exact launch and 4 jittered repeats) vs the
planner's, the paired training return (residual vs the planner on the same jittered balls), and contact-pose U.

    $PY scripts/warp/stroke_curves.py --log v1=out/strokes/ppo_c2.0.log --log v2=out/strokes/ppo2_c2.0.log \
        --out docs/research/ping_pong_learned_1208/ppo_curves_c2.0.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3 (fixed order)
TEXT2, GRID, BASE = "#666666", "#e6e6e6", "#9c9c9c"


def load(path):
    head, rows = {}, []
    for line in open(path):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if "it" in d:
            rows.append(d)
        elif "base_val" in d:
            head = d
    return head, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True, help="name=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="PPO stroke residual on WarpRally, cap 2.0 (twin only)")
    a = ap.parse_args()
    runs = [(s.split("=", 1)[0], *load(s.split("=", 1)[1])) for s in a.log]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, (name, head, rows) in enumerate(runs):
        c = SERIES[i]
        v = [r for r in rows if r.get("val")]
        x = [r["sim_s"] / 1e3 for r in v]
        ax[0].plot(x, [r["val"]["return_rate"] for r in v], color=c, lw=2, marker="o", ms=4, label=f"{name}: exact launch")
        ax[0].plot(x, [r["val"]["jitter4"] for r in v], color=c, lw=2, ls=":", label=f"{name}: jittered x4")
        ax[2].plot(x, [r["val"]["U"] for r in v], color=c, lw=2, marker="o", ms=4, label=name)
        xs = [r["sim_s"] / 1e3 for r in rows]
        if "paired_base_returned" in rows[0]:
            k = 10  # 10-iteration running mean (each iteration: n/2 jittered balls)
            sm = lambda y: [sum(y[max(0, j - k + 1): j + 1]) / len(y[max(0, j - k + 1): j + 1]) for j in range(len(y))]
            ax[1].plot(xs, sm([r["returned"] for r in rows]), color=c, lw=2, label=f"{name}: residual")
            ax[1].plot(xs, sm([r["paired_base_returned"] for r in rows]), color=BASE, lw=2, ls="--", label=f"{name}: planner, same balls")
    hv = runs[-1][1]["base_val"]  # the last run's planner baseline (the jittered draw differs per run)
    ax[0].axhline(hv["return_rate"], color=BASE, lw=1.5, ls="--", label="planner: exact launch")
    ax[0].axhline(hv["jitter4"], color=BASE, lw=1.5, ls=":", label="planner: jittered x4")
    ax[2].axhline(hv["U"], color=BASE, lw=1.5, ls="--", label="planner")
    ax[0].set_title(f"Validation return rate (Warp, {hv['n']} held-out strokes)", fontsize=10)
    ax[1].set_title("Training return, paired (10-it running mean)", fontsize=10)
    ax[2].set_title("Contact-pose unnaturalness U (lower = more human)", fontsize=10)
    for x in ax:
        x.set_xlabel("simulated seconds (thousands)", color=TEXT2)
        x.grid(color=GRID, lw=0.8)
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(colors=TEXT2)
        x.legend(fontsize=7, frameon=False)
    for x, span in zip(ax, (0.15, 0.15, 0.05)):  # minimum axis spans, so noise doesn't look like a trend
        lo, hi = x.get_ylim()
        if hi - lo < span:
            m = (lo + hi) / 2
            x.set_ylim(m - span / 2, m + span / 2)
    fig.suptitle(a.title, fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(a.out)


if __name__ == "__main__":
    main()
