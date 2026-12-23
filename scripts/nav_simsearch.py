#!/usr/bin/env python3
"""Failure-seeking search over the nav sim bench's knobs (sim2-infra, 12-22): random search first, then CMA-ES toward
the episodes that fail; every failure goes to the failure bank with its knobs, a one-line cause and a first
classification (real bug / impossible scene / fake-vendor artefact; simbench_jobs.classify).

    python scripts/nav_simsearch.py --random 24 --cma-gens 3 --pop 8 --tasks goto,follow --workers 3 --out out/sim2/search.json
    python scripts/nav_simsearch.py ... --runner spark --workers 6        # the batches on the Spark (nav_simremote.py)

**The space**: the bench physics (simbench_jobs.PHYS_RANGES: LiDAR / depth noise, command latency, brake) and the
world's knobs when sim2-world exposes them (WorldKnobs ranges: {name: [lo, hi]} numbers, or {name: [choices]}). Each
sample also draws a room seed (the train split: never the frozen test set) and a task.

**The score** of an episode (higher = nearer a failure): (1 - success) + 2 x contacts + 2 x run-overs + 0.5 x phantom
stops + 3 x max(0, 0.15 - min clearance to obstacles) -- the last term pulls the search toward near misses before it
finds a hit. Errors score 0 (they are banked, not searched toward). CMA-ES (the `cma` package; a diagonal ES when it
isn't installed) minimises -score over the numeric knobs in [0, 1]; categorical ones are drawn at random each time.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

SEED_LO, SEED_HI = 0, 10_000  # the train split (simbench_jobs.SPLITS)


def space() -> Tuple[Dict[str, Tuple[float, float, str]], Dict[str, list]]:
    """(numeric {name: (lo, hi, group)}, categorical {name: choices}); group = knobs (physics) or world."""
    from roplay.runtime.navigation.simbench_jobs import knob_ranges

    r = knob_ranges()
    num = {k: (float(v[0]), float(v[1]), "knobs") for k, v in r["physics"].items()}
    cat: Dict[str, list] = {}
    for k, v in (r.get("world") or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                 for x in v):
            num[f"world.{k}"] = (float(v[0]), float(v[1]), "world")
        elif isinstance(v, (list, tuple)) and v:
            cat[f"world.{k}"] = list(v)
    return num, cat


def make_job(x: Sequence[float], names: Sequence[str], num, cat, rng, tasks: Sequence[str], sources: Sequence[str]) -> Dict:
    from roplay.runtime.navigation.simbench_jobs import HOLDOUT_HOUSE, N_SMALL_HOUSES

    src = str(rng.choice(sources))
    seed = int(rng.integers(SEED_LO, SEED_HI))
    while src in ("procthor", "procthor2") and seed % N_SMALL_HOUSES >= HOLDOUT_HOUSE:
        seed = int(rng.integers(SEED_LO, SEED_HI))
    job: Dict = {"task": str(rng.choice(tasks)), "source": src, "seed": seed, "knobs": {}, "set": "search"}
    for xi, n in zip(x, names):
        lo, hi, grp = num[n]
        v = round(lo + float(np.clip(xi, 0.0, 1.0)) * (hi - lo), 4)
        if grp == "world":
            job.setdefault("world", {})[n.split(".", 1)[1]] = v
        else:
            job["knobs"][n] = v
    for n, ch in cat.items():
        job.setdefault("world", {})[n.split(".", 1)[1]] = ch[int(rng.integers(len(ch)))]
    if job["task"] == "doorway":
        job["variant"] = "tight" if seed % 2 else "default"
    return job


def score(rows: List[Dict]) -> float:
    from roplay.runtime.navigation.simcard import contacts_of, runovers_of

    best = 0.0
    for r in rows:
        if r.get("task") == "look" or r.get("status") in ("error", "skipped"):
            continue
        s = (1 - int(r.get("success") or 0)) + 2 * (contacts_of(r) or 0) + 2 * (runovers_of(r) or 0) \
            + 0.5 * (r.get("phantom_stops") or 0)
        mc = r.get("min_clear_obst", r.get("min_clear"))
        if mc is not None and math.isfinite(mc):
            s += 3 * max(0.0, 0.15 - mc)
        best = max(best, s)
    return best


def run_batch(jobs: List[Dict], a, tag: str) -> List[Dict]:
    """Run jobs (each with a jid) on the runner; rows back."""
    d = Path(a.workdir)
    d.mkdir(parents=True, exist_ok=True)
    jf, of = d / f"{tag}_jobs.json", d / f"{tag}_out.json"
    jf.write_text(json.dumps(jobs))
    py = sys.executable
    if a.runner == "local":
        cmd = [py, str(ROOT / "scripts/nav_simbench.py"), "--jobs", str(jf), "--workers", str(a.workers), "--out", str(of)]
    else:
        cmd = [py, str(ROOT / "scripts/nav_simremote.py"), "--host", a.runner, "--jobs", str(jf), "--workers",
               str(a.workers), "--out", str(of), "--label", tag]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL if not a.verbose else None)
    return json.loads(of.read_text()).get("rows", [])


def _by_jid(rows: List[Dict]) -> Dict[int, List[Dict]]:
    out: Dict[int, List[Dict]] = {}
    for r in rows:
        out.setdefault(int(r.get("jid", -1)), []).append(r)
    return out


def _evaluate(jobs: List[Dict], a, tag: str, log: List[Dict]) -> List[float]:
    from roplay.runtime.navigation.simbench_jobs import bank_add

    for k, j in enumerate(jobs):
        j["jid"] = len(log) + k
    rows = run_batch(jobs, a, tag)
    by = _by_jid(rows)
    n_new = bank_add(rows, source=f"search:{tag}") if a.bank else 0
    scores = []
    for j in jobs:
        rs = by.get(j["jid"], [])
        s = score(rs)
        scores.append(s)
        log.append({"job": j, "score": s, "statuses": [r.get("status") for r in rs if r.get("task") != "look"],
                    "failed": any(r.get("success") == 0 or r.get("status") == "error" for r in rs if r.get("task") != "look")})
    print(f"[search] {tag}: {len(jobs)} episodes, {sum(s > 0 for s in scores)} near / failing, {n_new} new in the bank, "
          f"best {max(scores):.2f}", flush=True)
    return scores


class _DiagES:
    """A small diagonal evolution strategy (CMA-ES's mean / step-size update without the covariance) for when the
    `cma` package isn't installed."""

    def __init__(self, x0, sigma, pop, seed):
        self.m, self.s, self.pop = np.array(x0, float), np.full(len(x0), sigma), pop
        self.rng = np.random.default_rng(seed)

    def ask(self):
        self._x = [np.clip(self.m + self.s * self.rng.standard_normal(len(self.m)), 0, 1) for _ in range(self.pop)]
        return self._x

    def tell(self, xs, fs):
        idx = np.argsort(fs)[: max(1, self.pop // 2)]
        elite = np.array([xs[i] for i in idx])
        self.m = elite.mean(axis=0)
        self.s = np.maximum(0.05, 0.7 * self.s + 0.3 * elite.std(axis=0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--random", type=int, default=24, help="random-search episodes first")
    ap.add_argument("--cma-gens", type=int, default=3)
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--tasks", default="goto,follow,giveway,doorway")
    ap.add_argument("--sources", default="office,cafe,corridor,lobby,warehouse,proc2,procthor2",
                    help="room sources (the world knobs apply to sim2-world's: these)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--runner", choices=("local", "spark", "desktop"), default="local")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-bank", dest="bank", action="store_false")
    ap.add_argument("--workdir", default=str(ROOT / "out" / "sim2_search"))
    ap.add_argument("--out", default="")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    num, cat = space()
    names = sorted(num)
    tasks, sources = a.tasks.split(","), a.sources.split(",")
    log: List[Dict] = []
    t0 = time.time()
    xs = [rng.random(len(names)) for _ in range(a.random)]
    fs = _evaluate([make_job(x, names, num, cat, rng, tasks, sources) for x in xs], a, "random", log)
    # CMA-ES from the worst episode found so far (the random phase's best score)
    x0 = xs[int(np.argmax(fs))] if fs else np.full(len(names), 0.5)
    try:
        import cma

        es = cma.CMAEvolutionStrategy(list(np.clip(x0, 0.05, 0.95)), 0.25,
                                      {"bounds": [0, 1], "popsize": a.pop, "seed": a.seed + 1, "verbose": -9})
        how = "cma"
    except ImportError:
        es, how = _DiagES(x0, 0.25, a.pop, a.seed + 1), "diag-es"
    for g in range(a.cma_gens):
        cand = es.ask()
        f = _evaluate([make_job(x, names, num, cat, rng, tasks, sources) for x in cand], a, f"{how}{g}", log)
        es.tell(cand, [-v for v in f])
    out = {"space": {"numeric": {k: list(v) for k, v in num.items()}, "categorical": cat}, "how": how,
           "episodes": len(log), "failed": sum(e["failed"] for e in log), "wall_s": round(time.time() - t0, 1),
           "log": log}
    print(f"[search] {len(log)} episodes, {out['failed']} failed, {out['wall_s']} s")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
