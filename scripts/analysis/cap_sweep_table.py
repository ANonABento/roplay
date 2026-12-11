"""Run 4: tables and a plot from the cap sweep (scripts/rally_cap_sweep.sh, rally_eval --diag) and the cap study
(scripts/rally_cap_study.py). Twin only.

    PYTHONPATH=. python scripts/analysis/cap_sweep_table.py out/ping_pong/cap_1207 --out docs/research/ping_pong_cap_1207
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CAPS = (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
WHY = ("too_fast", "out_of_reach", "cap_bound", "aborted", "no_swing", "missed", "net_or_wide")
J = ("j1", "j2", "j3", "j4", "j5", "j6", "j7")


def load(d: Path, shots: str, cap: float, tag: str = ""):
    for name in (f"{shots}_c{cap}{tag}.json", f"{shots}_c{cap}_s10{tag}.json"):
        f = d / name
        if f.exists():
            return json.loads(f.read_text())
    return None


def three(run):
    """The seeds 2 / 7 / 11 subset of a run (the 10-seed runs contain them)."""
    seeds = [s for s in run["seeds"] if int(s["seed"]) in (2, 7, 11)]
    balls = [b for s in seeds for b in s["balls"]]
    per = [sum(b["returned"] for b in s["balls"]) / max(1, len(s["balls"])) for s in seeds]
    why = Counter(b.get("why") for b in balls if not b["returned"])
    return {"n": len(balls), "ret": sum(b["returned"] for b in balls), "rate": sum(b["returned"] for b in balls) / max(1, len(balls)),
            "min": min(per), "per": per, "why": why,
            "bound": sum(b.get("cap_react", 99) <= run["args"]["cap"] + 1e-9 for b in balls) / max(1, len(balls)),
            "aborts": sum(1 for s in seeds for x in s["rallies"] if x["outcome"] == "aborted"),
            "faults": sum(len(s["faults"]) for s in seeds)}


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tag", default="", help="file suffix of a variant (e.g. _ready)")
    ap.add_argument("--out", default="docs/research/ping_pong_cap_1207")
    a = ap.parse_args()
    d, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md, summ = [], {}
    md.append("| cap rad/s | gentle: returned (3 x 30) | seeds | 10 seeds (min seed) | bound, same balls | DeepMind: returned | seeds | 10 seeds (min seed) | bound | faults | safety aborts (g / dm) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for cap in CAPS:
        g, m = load(d, "gentle", cap, a.tag), load(d, "dm", cap, a.tag)
        if g is None and m is None:
            continue
        row = [f"{cap}" + (" (profile)" if cap == 0.3 else "")]
        faults = 0
        ab = []
        for run in (g, m):
            if run is None:
                row += ["--"] * 4
                ab.append("--")
                continue
            t = three(run)
            s = run["summary"]
            row += [f"{pct(t['rate'])} ({t['ret']}/{t['n']})", " / ".join(f"{100 * p:.0f}" for p in t["per"]),
                    f"{pct(s['return_rate'])} ({100 * s['per_seed_min']:.0f}%)" if len(run["seeds"]) > 3 else "",
                    pct(t["bound"])]
            faults += len(s["faults"])
            ab.append(str(t["aborts"]))
            summ.setdefault(str(cap), {})["gentle" if run is g else "dm"] = {
                "three_seeds": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in t.items()},
                "all_seeds": {k: s.get(k) for k in ("balls", "returned", "return_rate", "per_seed", "per_seed_min", "faults", "aborts",
                                                    "why_not_returned", "bound_same_balls", "paddle_peak_in_play_ms",
                                                    "contact_paddle_speed_ms", "min_table_clear_m", "longest_rally")},
                "arm_dyn": s.get("arm_dyn"), "planner_top": dict(list(s["planner_stats"].items())[:6])}
        row += [str(faults), " / ".join(ab)]
        md.append("| " + " | ".join(row) + " |")
    md.append("")
    # arm use per cap (gentle; DeepMind in the json)
    md.append("| cap | peak joint speed (worst joint, share of URDF) | peak accel rad/s^2 | peak motor torque (worst joint, share of URDF effort) | torque-limit ticks | lag max / p99 mrad (vs 100 mrad tube) | paddle peak / contact median m/s |")
    md.append("|---|---|---|---|---|---|---|")
    for cap in CAPS:
        ent = summ.get(str(cap), {})
        rows = [e for e in (ent.get("gentle"), ent.get("dm")) if e and e["arm_dyn"]]
        if not rows:
            continue
        v = [max(r["arm_dyn"]["vmax"][k] for r in rows) for k in range(7)]
        vf = [max(r["arm_dyn"]["vmax_frac_urdf"][k] for r in rows) for k in range(7)]
        ac = [max(r["arm_dyn"]["amax"][k] for r in rows) for k in range(7)]
        tf = [max(r["arm_dyn"]["tau_motor_frac_urdf"][k] for r in rows) for k in range(7)]
        tq = [max(r["arm_dyn"]["tau_motor"][k] for r in rows) for k in range(7)]
        kv, kt = max(range(7), key=lambda k: vf[k]), max(range(7), key=lambda k: tf[k])
        sat = sum(sum(r["arm_dyn"]["sat_ticks"]) for r in rows)
        lag = max(r["arm_dyn"]["lag_max_mrad"] for r in rows), max(r["arm_dyn"]["lag_p99_mrad"] for r in rows)
        pp = max(r["all_seeds"]["paddle_peak_in_play_ms"] for r in rows)
        cm = [r["all_seeds"]["contact_paddle_speed_ms"]["median"] for r in rows]
        md.append(f"| {cap} | {v[kv]:.2f} rad/s {J[kv]} ({100 * vf[kv]:.0f}%) | {max(ac):.0f} | {tq[kt]:.1f} N*m {J[kt]} ({100 * tf[kt]:.0f}%) | "
                  f"{sat} | {lag[0]:.0f} / {lag[1]:.0f} | {pp:.2f} / " + " , ".join(f"{x:.2f}" if x else "0" for x in cm) + " |")
    md.append("")
    md.append("| cap | braking 25 rad/s^2: stop time / blade travel max (p99) | 5 rad/s^2: stop time / blade travel max (p99) | stop poses breaking the gate (25 / 5) | farthest paddle corner from shoulder: play / after a 5 rad/s^2 stop | person-rule margin (1.1 m) |")
    md.append("|---|---|---|---|---|---|")
    for cap in CAPS:
        ent = summ.get(str(cap), {})
        rows = [e for e in (ent.get("gentle"), ent.get("dm")) if e and e["arm_dyn"]]
        if not rows:
            continue
        st = lambda a, k: max(r["arm_dyn"]["stop"][a][k] for r in rows)  # noqa: E731
        reach = max(r["arm_dyn"]["reach_max_m"] for r in rows)
        md.append(f"| {cap} | {1000 * st('25.0', 'stop_time_max_s'):.0f} ms / {100 * st('25.0', 'blade_max_m'):.1f} ({100 * st('25.0', 'blade_p99_m'):.1f}) cm | "
                  f"{1000 * st('5.0', 'stop_time_max_s'):.0f} ms / {100 * st('5.0', 'blade_max_m'):.1f} ({100 * st('5.0', 'blade_p99_m'):.1f}) cm | "
                  f"{sum(r['arm_dyn']['stop']['25.0']['gate_fail_ticks'] for r in rows)} / {sum(r['arm_dyn']['stop']['5.0']['gate_fail_ticks'] for r in rows)} ticks | "
                  f"{reach:.3f} / {st('5.0', 'reach_max_m'):.3f} m | {100 * (1.1 - st('5.0', 'reach_max_m')):.0f} cm |")
    md.append("")
    md.append("| cap | shots | " + " | ".join(WHY) + " | returned |")
    md.append("|---|---|" + "---|" * (len(WHY) + 1))
    for cap in CAPS:
        for sh in ("gentle", "dm"):
            e = summ.get(str(cap), {}).get(sh)
            if not e:
                continue
            w = e["three_seeds"]["why"]
            md.append(f"| {cap} | {sh} | " + " | ".join(str(w.get(k, 0)) for k in WHY) + f" | {e['three_seeds']['ret']} |")
    (out / f"tables{a.tag}.md").write_text("\n".join(md) + "\n")
    (out / f"summary{a.tag}.json").write_text(json.dumps(summ, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
