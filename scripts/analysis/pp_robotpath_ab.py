"""pp-robotpath (12-22): paired twin A/B of play_rally_robot.py returns --twin runs (one run dir per arm and seed).

    python scripts/analysis/pp_robotpath_ab.py ROOT --arms C,A,B [--base C] [--out results/pp_1222/pp-robotpath/x.json]

ROOT/<arm>_s<seed>/ping_pong/*_returns/summary.json (+ points/*.npz): per arm the twin's returns (twin_balls: the clean
rule), the plan jobs (submitted / applied / late, the charged plan time p50 / p90), the commanded arm acceleration over
every logged tick (p99 / max, rad/s^2: second difference of the command at 100 Hz), in-point aborts and faults. Paired:
each arm minus the base per seed, mean +- SE.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


GLIDE = ("RallyPhase.SETTING", "RallyPhase.INTERMISSION")  # Rally.glide (route to ready) / outside play_rally


def cmd_acc(run: Path, drive_only: bool = True) -> np.ndarray:
    """|commanded acceleration| (rad/s^2), worst joint, every tick with two 10 ms neighbours. drive_only: the ticks the
    rally's Drive commands (READY / POINT / POST / ABORTING), not Rally.glide's route to ready (SETTING), whose
    waypoint corners are their own source of steps (reported apart)."""
    out = []
    for f in sorted((run / "points").glob("p*.npz")):
        z = np.load(f)
        t, c = z["t"], z["cmd"]
        if len(t) < 3:
            continue
        dt = np.diff(t)
        ok = (dt[:-1] > 0.005) & (dt[:-1] < 0.015) & (dt[1:] > 0.005) & (dt[1:] < 0.015)
        v = np.diff(c, axis=0) / np.maximum(dt, 1e-6)[:, None]
        a = np.abs(np.diff(v, axis=0)) / np.maximum(0.5 * (dt[:-1] + dt[1:]), 1e-6)[:, None]
        if "phase" in z.files:
            glide = np.isin(z["phase"][1:-1], GLIDE)
            ok &= ~glide if drive_only else glide
        out.append(a.max(axis=1)[ok])
    return np.concatenate(out) if out else np.zeros(0)


def glide_times(run: Path) -> list:
    """pp-robotpath2: each point's glide to ready (Rally.glide in SETTING), first to last tick (s)."""
    out = []
    for f in sorted((run / "points").glob("p*.npz")):
        z = np.load(f)
        if "phase" not in z.files or len(z["t"]) < 2:
            continue
        i = np.flatnonzero(z["phase"] == "RallyPhase.SETTING")
        if i.size > 1:
            out.append(float(z["t"][i[-1]] - z["t"][i[0]]) + 0.01)
    return out


def one(run: Path) -> dict:
    s = json.loads((run / "summary.json").read_text())
    ex = s.get("extra", s)
    tb = ex.get("twin_balls") or {}
    pj = ex.get("plan_jobs") or {}
    pts = ex.get("points") or []
    a = cmd_acc(run)
    g = cmd_acc(run, drive_only=False)
    sub, app, late = (sum((pj.get(k) or {}).values()) for k in ("submitted", "applied", "late"))
    return {"balls": tb.get("balls", 0), "returned": tb.get("returned", 0), "jobs": pj.get("jobs", 0),
            "submitted": sub, "applied": app, "late": late, "plan_p50": pj.get("p50"), "plan_p90": pj.get("p90"),
            "acc_p99": float(np.percentile(a, 99)) if a.size else None, "acc_p999": float(np.percentile(a, 99.9)) if a.size else None,
            "acc_max": float(a.max()) if a.size else None, "ticks": int(a.size),
            "glide_acc_p99": float(np.percentile(g, 99)) if g.size else None, "glide_acc_max": float(g.max()) if g.size else None,
            "glide_s": float(np.mean(glide_times(run))) if glide_times(run) else None,
            "aborts": sum(p["outcome"] == "aborted" for p in pts),
            "no_swing": sum("no swing" in (p.get("notes") or "") for p in pts),
            "faults": ex.get("ended") or 0, "motion": (ex.get("config") or {}).get("motion")}


def find(root: Path, arm: str) -> dict:
    out = {}
    for d in sorted(root.glob(f"{arm}_s*")):
        m = re.fullmatch(rf"{re.escape(arm)}_s(\d+)", d.name)
        runs = sorted(d.glob("ping_pong/*_returns"))
        if m and runs and (runs[-1] / "summary.json").exists():
            out[int(m[1])] = one(runs[-1])
    return out


def mse(x) -> list:
    x = np.asarray([v for v in x if v is not None], float)
    if not x.size:
        return [None, None, 0]
    return [round(float(x.mean()), 3), round(float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0, 3), int(x.size)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    arms = a.arms.split(",")
    data = {arm: find(root, arm) for arm in arms}
    base = a.base or arms[0]
    rep = {"root": str(root), "base": base, "arms": {}}
    for arm in arms:
        d = data[arm]
        seeds = sorted(d)
        ret = [d[s]["returned"] / max(d[s]["balls"], 1) * 100 for s in seeds]
        row = {"seeds": seeds, "returns_pct": mse(ret),
               "returned_balls": [sum(d[s]["returned"] for s in seeds), sum(d[s]["balls"] for s in seeds)],
               "late_jobs": sum(d[s]["late"] for s in seeds), "submitted_jobs": sum(d[s]["submitted"] for s in seeds),
               "applied_jobs": sum(d[s]["applied"] for s in seeds),
               "plan_p90_ms": mse([d[s]["plan_p90"] for s in seeds]),
               "acc_p99": mse([d[s]["acc_p99"] for s in seeds]), "acc_p999": mse([d[s]["acc_p999"] for s in seeds]),
               "acc_max": round(max([d[s]["acc_max"] or 0 for s in seeds] or [0]), 1),
               "glide_acc_p99": mse([d[s]["glide_acc_p99"] for s in seeds]),
               "glide_acc_max": round(max([d[s]["glide_acc_max"] or 0 for s in seeds] or [0]), 1),
               "glide_s": mse([d[s].get("glide_s") for s in seeds]),
               "aborts": sum(d[s]["aborts"] for s in seeds), "no_swing": sum(d[s]["no_swing"] for s in seeds),
               "faults": [d[s]["faults"] for s in seeds if d[s]["faults"]], "per_seed": d}
        if arm != base:
            paired = [s for s in seeds if s in data[base]]
            db = data[base]
            row["paired_vs_base"] = {
                "seeds": paired,
                "returns_pts": mse([d[s]["returned"] / max(d[s]["balls"], 1) * 100 - db[s]["returned"] / max(db[s]["balls"], 1) * 100
                                    for s in paired]),
                "acc_p99": mse([(d[s]["acc_p99"] or 0) - (db[s]["acc_p99"] or 0) for s in paired]),
                "glide_acc_p99": mse([(d[s]["glide_acc_p99"] or 0) - (db[s]["glide_acc_p99"] or 0) for s in paired]),
                "glide_s": mse([(d[s].get("glide_s") or 0) - (db[s].get("glide_s") or 0) for s in paired])}
        rep["arms"][arm] = row
    txt = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)
    for arm, r in rep["arms"].items():
        print(f"{arm:>6}: returns {r['returns_pct']} ({r['returned_balls'][0]}/{r['returned_balls'][1]}) late {r['late_jobs']}/"
              f"{r['submitted_jobs']} plan p90 {r['plan_p90_ms']} acc p99 {r['acc_p99']} p99.9 {r['acc_p999']} max "
              f"{r['acc_max']} (glide p99 {r['glide_acc_p99'][0]} max {r['glide_acc_max']} time {r['glide_s'][0]} s) aborts "
              f"{r['aborts']} no-swing {r['no_swing']} faults {len(r['faults'])}"
              + (f"  paired {r['paired_vs_base']['returns_pts']}" if "paired_vs_base" in r else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
