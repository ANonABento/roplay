"""Pre-planning (ready plans) on the twin bench: words -> first motion and words -> in the bin, per item, with and
without ready plans, on the kept demo scenes (roplay.orchestrator.three_twin, mode after). TWIN ONLY.

    .venv/bin/python scripts/analysis/preplanning_bench.py --ready --requests single --out results/preplan_1210/ready_single
    .venv/bin/python scripts/analysis/preplanning_bench.py --requests single --out results/preplan_1210/base_single

Speed: operator (ROPLAY_OPERATOR_ONLY=1, the profile's own link limit), as the 12-10 baseline's `op_h1`. Takes the
shared Mac's sweep lock (~/roplay_data/factory/sweep.lock) for the whole run; one process (the ready loop forks one
niced worker at a time; the session's own rehearsals use rehearse_par's 2 at most: 3 processes).
`--summarize DIR...`: the table of finished runs (no bench)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LOCK = Path("~/roplay_data/factory/sweep.lock").expanduser()
LOCK_WAIT_S = 60.0


class SweepLock:
    """The shared Mac's one-sweep-at-a-time lock (a directory: mkdir is atomic; as scripts/factory/asset_shape_gate)."""

    def __enter__(self):
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                LOCK.mkdir(parents=False)
                return self
            except FileExistsError:
                print(f"sweep lock held by another agent; waiting {LOCK_WAIT_S:.0f} s", flush=True)
                time.sleep(LOCK_WAIT_S)

    def __exit__(self, *exc):
        try:
            LOCK.rmdir()
        except OSError:
            pass
        return False


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def _p90(xs):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 1) if xs else None


def summarize(dirs):
    """One row per run folder: runs with three in the bin, items in, and per item the robot's time words -> first
    motion and words -> in the bin (medians; first items of a request apart: what pre-planning is for)."""
    rows = []
    for d in dirs:
        runs = [json.loads(p.read_text()) for p in sorted(Path(d).glob("*_after*.json"))]
        if not runs:
            continue
        fm, ib, fm_ready, fm_cold, first_fm, fetch_fm = [], [], [], [], [], []
        used = n_items = 0
        for r in runs:
            for k, (w, tl) in enumerate(sorted((r.get("timeline") or {}).items(), key=lambda kv: kv[1].get("fetch_t") or 0)):
                n_items += 1
                f = tl.get("words_to_first_motion_s")
                fm.append(f)
                ib.append(tl.get("words_to_in_bin_s"))
                fetch_fm.append(tl.get("fetch_to_first_motion_s"))
                if r.get("requests") == "single" or k == 0:
                    first_fm.append(f)
                if tl.get("ready_used"):
                    used += 1
                    fm_ready.append(f)
                else:
                    fm_cold.append(f)
        rows.append({"run": str(d), "n": len(runs), "three": sum(bool(r.get("three")) for r in runs),
                     "in_bin": sum(len(r.get("in_bin") or []) for r in runs), "items": 3 * len(runs),
                     "ready_used": f"{used}/{n_items}",
                     "words_to_first_motion_med_s": _med(first_fm), "words_to_first_motion_p90_s": _p90(first_fm),
                     "first_motion_ready_med_s": _med(fm_ready), "first_motion_ready_max_s": max([x for x in fm_ready if x is not None], default=None),
                     "first_motion_cold_med_s": _med(fm_cold),
                     "fetch_to_first_motion_med_s": _med(fetch_fm),
                     "words_to_in_bin_med_s": _med(ib), "words_to_in_bin_p90_s": _p90(ib),
                     "motion_s_per_item": round(sum(r.get("motion_total_s") or 0 for r in runs) / max(1, 3 * len(runs)), 1),
                     "safety_ok": all((r.get("safety") or {}).get("ok", True) for r in runs),
                     "idle_wait_med_s": _med([w.get("waited_s") for r in runs for w in r.get("idle_waits") or []])})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ready", action="store_true")
    ap.add_argument("--requests", choices=("order", "single"), default="order")
    ap.add_argument("--tables", nargs="+", default=["cube_right", "demo_table"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out")
    ap.add_argument("--speed", choices=("near", "operator"), default="operator")
    ap.add_argument("--summarize", nargs="*")
    a = ap.parse_args(argv)
    if a.summarize is not None:
        print(json.dumps(summarize(a.summarize), indent=1))
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.speed == "operator":
        os.environ["ROPLAY_OPERATOR_ONLY"] = "1"
    else:
        os.environ.pop("ROPLAY_OPERATOR_ONLY", None)
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    from roplay.orchestrator import three_twin

    with SweepLock():
        for table in a.tables:
            three_twin.seed_kept(out, table, a.seeds, three_twin.KEPT_SCENES)
            for seed in a.seeds:
                t0 = time.time()
                r = three_twin.run(table, seed, "after", out, ready=a.ready, requests=a.requests)
                print(json.dumps({"table": table, "seed": seed, "in_bin": len(r["in_bin"]), "three": r["three"],
                                  "wall_s": round(time.time() - t0, 1), "timeline": r["timeline"],
                                  "error": r.get("error")}), flush=True)
    print(json.dumps(summarize([out]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
