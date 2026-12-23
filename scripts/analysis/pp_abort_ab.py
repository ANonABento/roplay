"""pp-robotpath3 (12-22): paired A/B of in-rally aborts between two arms of rally_eval lowcap runs.

    python scripts/analysis/pp_abort_ab.py --a DIR_OR_JSON... --b DIR_OR_JSON... [--names minjerk smooth] [--out x.json]

Each argument is a rally_eval output json or a directory of them (searched recursively). Runs are paired on
(cell, seed), cell = the json's shots + cap. Per arm: balls, clean returns, aborts per 1000 balls with a 95 % CI
(exact Poisson on the count), the aborts split by kind (the gate's back-to-ready refusal "min 12" vs the in-swing
"dropping" stop vs other) and by the robot's hits before the abort, and faults. Paired: B - A per (cell, seed) of
aborts per 1000 balls and of the clean return rate (mean +- SE over pairs, a seed-level bootstrap CI), and the exact
conditional test of the abort counts (given n = a + b aborts over balls Na / Nb, a ~ Binomial(n, Na / (Na + Nb)) under
equal rates; two-sided p).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def _jsons(args) -> list:
    out = []
    for a in args:
        p = Path(a)
        out += sorted(p.rglob("*.json")) if p.is_dir() else [p]
    return [f for f in out if ".tmp." not in f.name]  # a run still writing


def kind(notes: str) -> str:
    n = notes or ""
    if "dropping" in n:
        return "in_swing_dropping"
    if "(min " in n:
        return "gate_refusal"
    return "other"


def load(args) -> dict:
    """{(cell, seed): {balls, clean, aborts: [(reason, kind, hits)], faults}}."""
    runs = {}
    for f in _jsons(args):
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(d, dict) or "seeds" not in d or "args" not in d:
            continue
        cell = f"{d['args'].get('shots')}_c{d['args'].get('cap')}"
        faults = d.get("summary", {}).get("faults") or []
        for sd in d["seeds"]:
            balls = sd.get("balls") or []
            ab = [(r.get("reason"), kind(r.get("notes")), r.get("returns", 0))
                  for r in sd.get("rallies", []) if r.get("outcome") == "aborted"]
            nf = sum(1 for x in faults if str(sd["seed"]) in json.dumps(x)) if len(d["seeds"]) > 1 else len(faults)
            runs[(cell, int(sd["seed"]))] = {"balls": len(balls), "aborts": ab, "faults": nf,
                                             "clean": sum(bool(b.get("returned_clean", b.get("returned"))) for b in balls)}
    return runs


def poisson_ci(k: int, n_balls: int, z: float = 1.96) -> tuple:
    """95 % CI of the rate per 1000 balls: Wilson-Hilferty approximation of the exact Poisson interval."""
    if n_balls <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else k * (1 - 1 / (9 * k) - z / (3 * math.sqrt(k))) ** 3
    k1 = k + 1
    hi = k1 * (1 - 1 / (9 * k1) + z / (3 * math.sqrt(k1))) ** 3
    return (1000 * lo / n_balls, 1000 * hi / n_balls)


def binom_two_sided(a: int, n: int, p: float) -> float:
    """Exact two-sided binomial p (sum of outcomes no likelier than the observed one)."""
    pmf = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(x for x in pmf if x <= pmf[a] * (1 + 1e-9)))


def _ms(xs: list) -> tuple:
    n = len(xs)
    if n == 0:
        return (float("nan"), float("nan"))
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return (m, sd / math.sqrt(n))


def _boot(pairs: list, reps: int = 4000) -> tuple:
    """Seed-level bootstrap 95 % CI of (sum b aborts / sum b balls - sum a aborts / sum a balls) * 1000."""
    import random

    rng = random.Random(0)
    seeds = sorted({s for _, s in pairs})
    by = {s: [p for p in pairs if p[1] == s] for s in seeds}
    vals = []
    for _ in range(reps):
        pick = [p for _ in seeds for p in by[rng.choice(seeds)]]
        na = sum(PA[p]["balls"] for p in pick)
        nb = sum(PB[p]["balls"] for p in pick)
        ka = sum(len(PA[p]["aborts"]) for p in pick)
        kb = sum(len(PB[p]["aborts"]) for p in pick)
        vals.append(1000 * (kb / max(nb, 1) - ka / max(na, 1)))
    vals.sort()
    return (vals[int(0.025 * reps)], vals[int(0.975 * reps)])


PA: dict = {}
PB: dict = {}


def arm_summary(runs: dict, keys: list) -> dict:
    balls = sum(runs[k]["balls"] for k in keys)
    ab = [x for k in keys for x in runs[k]["aborts"]]
    return {"balls": balls, "clean_rate": sum(runs[k]["clean"] for k in keys) / max(balls, 1),
            "aborts": len(ab), "per_1000": 1000 * len(ab) / max(balls, 1), "ci95": poisson_ci(len(ab), balls),
            "by_kind": dict(Counter(x[1] for x in ab)), "by_hits": dict(sorted(Counter(x[2] for x in ab).items())),
            "by_reason": dict(Counter(x[0] for x in ab)), "faults": sum(runs[k]["faults"] for k in keys)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    PA.update(load(a.a))
    PB.update(load(a.b))
    keys = sorted(k for k in PA if k in PB and PA[k]["balls"] and PB[k]["balls"])
    na, nb = a.names
    res = {"pairs": len(keys), "seeds": len({s for _, s in keys}), na: arm_summary(PA, keys), nb: arm_summary(PB, keys)}
    d_ab = [1000 * (len(PB[k]["aborts"]) / PB[k]["balls"] - len(PA[k]["aborts"]) / PA[k]["balls"]) for k in keys]
    d_ret = [100 * (PB[k]["clean"] / PB[k]["balls"] - PA[k]["clean"] / PA[k]["balls"]) for k in keys]
    ka, kb = res[na]["aborts"], res[nb]["aborts"]
    res["paired"] = {"aborts_per_1000": _ms(d_ab), "aborts_per_1000_boot95": _boot(keys) if keys else None,
                     "clean_return_pts": _ms(d_ret),
                     "rate_ratio": (kb / res[nb]["balls"]) / (ka / res[na]["balls"]) if ka else None,
                     "p_exact": binom_two_sided(kb, ka + kb, res[nb]["balls"] / (res[na]["balls"] + res[nb]["balls"]))
                     if ka + kb else 1.0}
    unpaired = sorted(set(PA) ^ set(PB))
    if unpaired:
        res["unpaired"] = [f"{c} s{s}" for c, s in unpaired]
    txt = json.dumps(res, indent=1, default=lambda x: round(x, 4) if isinstance(x, float) else str(x))
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
