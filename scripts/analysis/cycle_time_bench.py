"""Demo-1 cycle time on the twin bench (12-21): where each item's seconds go, and twin-only speed what-ifs. TWIN ONLY.

Runs roplay.orchestrator.three_twin (mode after, the kept 12-06 scenes) once per (config, table, seed), each in its own
process (the bench patches module globals), at most --workers at a time, under the shared Mac's sweep lock
(~/roplay_data/factory/sweep.lock). Every run's JSON carries `budget` (three_twin.phase_budget: per item, motion per
phase split by what bound it, waits per phase, look / rehearse / check spans). `--summarize` prints the table.

    P=/Users/bentomac/roplay/.venv/bin/python
    $P scripts/analysis/cycle_time_bench.py --configs op near --out results/cycle_1221/base
    $P scripts/analysis/cycle_time_bench.py --grid --tables demo_table --out results/cycle_1221/whatif
    $P scripts/analysis/cycle_time_bench.py --summarize results/cycle_1221/base

Configs (none changes a robot setting; the what-ifs are three_twin's twin-only --twin-cap / --twin-accel / --twin-link):
    op      ROPLAY_OPERATOR_ONLY=1: the class speeds (transit 1.5 rad/s, 2.0 rad/s^2; approach 0.4 / 1.0; contact
            0.2 / 1.0), link points <= 1.5 m/s -- what the voice session runs on the robot
    op_lx<s> op with every eyes look <s> s longer (three_twin --look-extra-s: a stand-in for the Thor's 8-24 s looks)
    near    NEAR as the profile has it: every class <= 0.3 rad/s and 0.5 rad/s^2, link points <= 0.25 m/s
    c<cap>_a<acc>_l<on|off>   NEAR at a twin-only cap / accel, NEAR's 0.25 m/s link limit on or off (--grid: caps
            0.3 / 0.75 / 1.0 x accels 0.5 / 2 / 5 x link on / off)
Extra env for every run: --env K=V (e.g. a default-off flag under test)."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# (the Spark: $CYCLE_BENCH_LOCK / $CYCLE_BENCH_PY / $CYCLE_BENCH_MAX_WORKERS -- its own lock, venv and core share)
LOCK = Path(os.environ.get("CYCLE_BENCH_LOCK") or "~/roplay_data/factory/sweep.lock").expanduser()
PY = Path(os.environ.get("CYCLE_BENCH_PY") or "/Users/bentomac/roplay/.venv/bin/python")
MAX_WORKERS = int(os.environ.get("CYCLE_BENCH_MAX_WORKERS") or 3)  # the shared Mac: 3
# the cycle-time cuts of 12-21 as config suffixes (each a default-off flag; docs/research/cycle_time_1221.md "Cuts")
CUTS = {"p1": {"ROPLAY_NEAR_ACCEL": "2.0"}, "p2": {"ROPLAY_APPROACH_ACCEL": "2.0"}, "p3": {"ROPLAY_NEXT_AHEAD": "1"},
        "p5": {"ROPLAY_FAST_WAITS": "1"}, "p6": {"ROPLAY_EARLY_LOOK": "1"}}
CUTS["all"] = {k: v for c in ("p1", "p3", "p5", "p6") for k, v in CUTS[c].items()}
PHASES = ("reach", "pre", "grasp", "close", "lift", "carry", "lower", "release", "rise", "retreat", "home")


class SweepLock:
    """The shared Mac's one-sweep-at-a-time lock (a directory: mkdir is atomic; as preplanning_bench)."""

    def __enter__(self):
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                LOCK.mkdir(parents=False)
                return self
            except FileExistsError:
                print("sweep lock held by another agent; waiting 60 s", flush=True)
                time.sleep(60)

    def __exit__(self, *exc):
        try:
            LOCK.rmdir()
        except OSError:
            pass
        return False


def config_args(name: str):
    """(three_twin args, env) of a config name; "<op|near>_<cut>[_<cut>...]" adds the cuts' flags (CUTS)."""
    base, *cuts = name.split("_")
    if cuts and base in ("op", "near") and all(c in CUTS for c in cuts):
        args, env = config_args(base)
        for c in cuts:
            env = dict(env, **CUTS[c])
        return args, env
    if name == "op":
        return [], {"ROPLAY_OPERATOR_ONLY": "1"}
    if name.startswith("op_lx"):  # op with every look this much longer (a stand-in for the Thor's 8-24 s looks)
        return ["--look-extra-s", name[len("op_lx"):]], {"ROPLAY_OPERATOR_ONLY": "1"}
    if name == "near":
        return [], {"ROPLAY_OPERATOR_ONLY": ""}
    if name.startswith("c"):
        c, a, l_ = name[1:].split("_")
        args = ["--twin-cap", c, "--twin-accel", a[1:]]
        args += ["--twin-link", "0.25" if l_ == "lon" else "off"]
        return args, {"ROPLAY_OPERATOR_ONLY": ""}
    raise ValueError(name)


def grid():
    return [f"c{c}_a{a}_{lk}" for c, a, lk in itertools.product(("0.3", "0.75", "1.0"), ("0.5", "2", "5"), ("lon", "loff"))]


def run_one(cfg: str, table: str, seed: int, out: Path, extra_env, code: Path) -> dict:
    args, env = config_args(cfg)
    d = out / cfg
    d.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ, PYTHONPATH=str(code), **extra_env)
    for k, v in env.items():
        if v:
            e[k] = v
        else:
            e.pop(k, None)
    cmd = [str(PY), "-m", "roplay.orchestrator.three_twin", "--mode", "after", "--table", table, "--seeds", str(seed),
           "--out", str(d)] + args
    t0 = time.time()
    p = subprocess.run(cmd, env=e, cwd=str(code), capture_output=True, text=True)
    rec = {"cfg": cfg, "table": table, "seed": seed, "rc": p.returncode, "wall_s": round(time.time() - t0, 1)}
    if p.returncode:
        rec["err"] = p.stderr[-800:]
    print(json.dumps(rec), flush=True)
    return rec


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def summarize(dirs):
    """Per config folder: success, and per item that went in the bin the mean seconds by phase and by bound."""
    rows = []
    for d in dirs:
        for cfgdir in sorted(p for p in Path(d).iterdir() if p.is_dir() and p.name != "scenes"):
            runs = [json.loads(f.read_text()) for f in sorted(cfgdir.glob("*_after*.json"))]
            if not runs:
                continue
            items_in, n_items, threes = 0, 0, 0
            per = []  # budgets of items that went in
            first = []  # words -> first motion of each run's first item
            three_s = []  # words -> last item in the bin (runs with three in)
            for r in runs:
                n_items += 3
                items_in += len(r["in_bin"])
                threes += bool(r["three"])
                tl = r.get("timeline") or {}
                b = r.get("budget") or {}
                order = sorted(tl, key=lambda w: tl[w].get("fetch_t") or 1e9)
                if order and tl[order[0]].get("words_to_first_motion_s") is not None:
                    first.append(tl[order[0]]["words_to_first_motion_s"])
                if r["three"]:
                    three_s.append(max(t.get("in_bin_t") or 0 for t in tl.values()))
                for w, t in tl.items():
                    if t.get("in_bin_t") is None or w not in b:
                        continue
                    bb = b[w]
                    one = {"fetch_to_in_bin_s": bb.get("fetch_to_in_bin_s"), "motion_s": bb["motion_s"],
                           "waits_s": bb["waits_s"], "first": w == (order[0] if order else None)}
                    for k in ("look", "rehearse", "check"):
                        one[k] = bb["compute"].get(k, 0.0)
                    one["gap"] = (bb.get("fetch_to_in_bin_s") or 0) - bb["motion_s"] - bb["waits_s"] - bb["compute_s"]
                    for ph in PHASES:
                        m = bb["motion"].get(ph) or {}
                        one[f"m_{ph}"] = m.get("s", 0.0)
                        one[f"w_{ph}"] = bb["waits"].get(ph, 0.0)
                    for k in ("cap", "accel", "slow", "still"):
                        one[f"b_{k}"] = sum((m.get(k) or 0.0) for m in bb["motion"].values())
                    per.append(one)
            row = {"cfg": cfg_label(cfgdir.name), "runs": len(runs), "three": threes, "in_bin": f"{items_in}/{n_items}",
                   "words_to_first_motion_s": _med(first), "three_item_run_s": _med(three_s)}
            for k in ("fetch_to_in_bin_s", "motion_s", "waits_s", "look", "rehearse", "check", "gap",
                      *[f"m_{p}" for p in PHASES], *[f"w_{p}" for p in PHASES], "b_cap", "b_accel", "b_slow", "b_still"):
                row[k] = _mean([o[k] for o in per])
            row["items_counted"] = len(per)
            # the cuts' own receipts: later picks that used the next-ahead rehearsal, the early look's watch
            na = [x for r in runs for x in (r.get("next_ahead") or [])]
            row["ahead_started"] = len(na)
            row["ahead_handed"] = sum(1 for x in na if x.get("handed"))
            row["ahead_used"] = sum(1 for r in runs for x in (r.get("rehearsals") or []) if x.get("ready_plan"))
            row["ahead_not_used"] = [w for r in runs for x in (r.get("rehearsals") or [])
                                     for w in (x.get("ready_plan_not_used") or [])][:8]
            ew = [x for r in runs for x in (r.get("early_look_watch") or [])]
            row["early_watch"] = {"drops": len(ew), "clear_ticks": sum(x.get("clear_ticks", 0) for x in ew),
                                  "fired": sum(1 for x in ew if x.get("fired_tick") is not None)} if ew else None
            # safety refusals: RealG2's violations + stops; a false "in the bin": a drop said done in the bin for more
            # items than the hardware twin has in it
            row["safety_refused"] = sum(len((r.get("safety") or {}).get("violations") or [])
                                        + len((r.get("safety") or {}).get("stops") or []) for r in runs)
            row["false_in_bin"] = sum(max(0, sum(1 for rc in (r.get("receipts") or []) if rc.get("tool") == "discard"
                                                 and rc.get("status") == "done" and "in the bin" in (rc.get("say") or ""))
                                          - len(r.get("in_bin") or [])) for r in runs)
            rows.append(row)
    return rows


def cfg_label(name: str) -> str:
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--configs", nargs="*", default=["op"])
    ap.add_argument("--grid", action="store_true", help="add the cap x accel x link what-if grid")
    ap.add_argument("--tables", nargs="+", default=["demo_table", "cube_right"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out")
    ap.add_argument("--code", default=str(ROOT), help="the checkout to run (default: this one)")
    ap.add_argument("--env", nargs="*", default=[], help="K=V for every run")
    ap.add_argument("--summarize", nargs="*")
    a = ap.parse_args(argv)
    if a.summarize is not None:
        print(json.dumps(summarize(a.summarize), indent=1))
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = list(a.configs) + (grid() if a.grid else [])
    extra = dict(kv.split("=", 1) for kv in a.env)
    from roplay.orchestrator import three_twin

    jobs = [(c, t, s) for c in cfgs for t in a.tables for s in a.seeds]
    for c in cfgs:
        for t in a.tables:
            three_twin.seed_kept(out / c, t, a.seeds, three_twin.KEPT_SCENES)
    with SweepLock(), ThreadPoolExecutor(max_workers=min(MAX_WORKERS, a.workers)) as ex:
        list(ex.map(lambda j: run_one(*j, out, extra, Path(a.code)), jobs))
    print(json.dumps(summarize([out]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
