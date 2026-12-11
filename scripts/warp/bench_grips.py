"""Step 3 (GPU half): every grip candidate's close -> lift -> carry x contact draws as one MuJoCo Warp batch,
against the CPU's run_draw one at a time (docs/research/mujoco_warp_5090.md section 4).

    $PY scripts/warp/bench_grips.py --segs results/warp/grip_segments.pkl --out results/warp/grip_batch.json
    $PY scripts/warp/bench_grips.py --segs ... --grid fine --only r:side25@f1^12~ --out results/warp/grip_grid.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import warp as wp


def compare(cpu, gpu):
    keys = ("held", "lost_at", "why")
    same = all(cpu[k] == gpu[k] for k in keys)
    return {"same_verdict": cpu["held"] == gpu["held"], "same_where": same,
            "stall_mm": None if cpu["stall_m"] is None or gpu["stall_m"] is None else round((gpu["stall_m"] - cpu["stall_m"]) * 1e3, 2),
            "end_width_mm": None if gpu["end_width_m"] is None else round((gpu["end_width_m"] - cpu["end_width_m"]) * 1e3, 2),
            "shift_mm": round(gpu["shift_mm"] - cpu["shift_mm"], 1), "turn_deg": round(gpu["turn_deg"] - cpu["turn_deg"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segs", default="results/warp/grip_segments.pkl")
    ap.add_argument("--grid", default=None, choices=[None, "quick", "fine", "full"])
    ap.add_argument("--only", nargs="*", default=None, help="grips to use (default: every segment)")
    ap.add_argument("--noslip", type=int, default=None, help="Warp only: noslip_iterations override (speed what-if)")
    ap.add_argument("--nconmax", type=int, default=96)
    ap.add_argument("--njmax", type=int, default=768)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--det", type=int, default=3, help="MuJoCo Warp DeterminismType bits (0 none, 1 contacts, 3 + constraint rows)")
    ap.add_argument("--cpu-max", type=int, default=None, help="CPU reference on at most this many pairs (spread evenly)")
    ap.add_argument("--out", default="results/warp/grip_batch.json")
    a = ap.parse_args()
    wp.config.quiet = True
    from roplay.sim.grip_draws import run_draw
    from roplay.sim.rehearse import PESSIMISTIC_DRAWS, default_draw
    from roplay.sim.warp_grips import run_batch

    d = pickle.load(open(a.segs, "rb"))
    segs = [s for s in d["segments"] if a.only is None or s.nominal.get("grip") in a.only or _grip(s) in a.only]
    if a.grid:
        from roplay.sim.calib import grip_grid as gg

        draws = gg.grid_draws({"quick": gg.QUICK, "fine": gg.FINE, "full": gg.GRID}[a.grid])
    else:
        draws = [default_draw()] + list(PESSIMISTIC_DRAWS)
    pairs = [(s, dr) for s in segs for dr in draws]
    print(f"{len(segs)} segments x {len(draws)} draws = {len(pairs)} pairs; steps per segment "
          f"{[len(s.ctrl) for s in segs]}", flush=True)
    # GPU: the whole batch (first call includes compile + graph capture; second is the steady state)
    timing1, timing2 = {}, {}
    t0 = time.perf_counter()
    gpu = run_batch(pairs, nconmax=a.nconmax, njmax=a.njmax, noslip_iterations=a.noslip, timing=timing1, deterministic=a.det)
    gpu_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    gpu = run_batch(pairs, nconmax=a.nconmax, njmax=a.njmax, noslip_iterations=a.noslip, timing=timing2, deterministic=a.det)
    gpu_wall = time.perf_counter() - t0
    print(f"warp: first call {gpu_first:.1f} s, then {gpu_wall:.1f} s ({timing2})", flush=True)
    # CPU: run_draw one pair at a time (the sequential path), on all pairs or an even subset
    idx = [] if a.no_cpu else list(range(len(pairs)))
    if a.cpu_max and len(idx) > a.cpu_max:
        step = len(idx) / a.cpu_max
        idx = sorted({int(i * step) for i in range(a.cpu_max)})
    rows = []
    t0 = time.perf_counter()
    cpu_walls = []
    for i in idx:
        s, dr = pairs[i]
        t1 = time.perf_counter()
        c = run_draw(s, dr).to_dict()
        cpu_walls.append(time.perf_counter() - t1)
        rows.append({"grip": _grip(s), "draw": dr.short(), "multiccd": dr.multiccd, "steps": len(s.ctrl), "cpu": c, "warp": gpu[i],
                     "diff": compare(c, gpu[i])})
    cpu_wall = time.perf_counter() - t0
    if not idx:
        Path(a.out).write_text(json.dumps({"summary": {"pairs": len(pairs), "warp_first_call_s": gpu_first, "warp_wall_s": gpu_wall,
                                                       "warp_timing": timing2, "noslip_override": a.noslip,
                                                       "warp_held": sum(g["held"] for g in gpu)}}, indent=1))
        return
    cpu_all_est = cpu_wall / len(idx) * len(pairs)
    same = sum(r["diff"]["same_verdict"] for r in rows)
    same_where = sum(r["diff"]["same_where"] for r in rows)
    summ = {"segments": len(segs), "draws": len(draws), "pairs": len(pairs), "cpu_checked": len(idx),
            "same_verdict": same, "same_where": same_where,
            "cpu_held": sum(r["cpu"]["held"] for r in rows), "warp_held": sum(r["warp"]["held"] for r in rows),
            "cpu_wall_s_checked": cpu_wall, "cpu_wall_s_all_est": cpu_all_est,
            "cpu_s_per_pair_median": sorted(cpu_walls)[len(cpu_walls) // 2],
            "warp_first_call_s": gpu_first, "warp_wall_s": gpu_wall, "warp_timing": timing2,
            "speedup_vs_cpu_1core": cpu_all_est / gpu_wall, "noslip_override": a.noslip, "determinism": a.det,
            "mismatches": [{k: r[k] for k in ("grip", "draw", "steps")} | {"cpu": {k: r["cpu"][k] for k in ("held", "lost_at", "why", "shift_mm")},
                                                                         "warp": {k: r["warp"][k] for k in ("held", "lost_at", "why", "shift_mm")}}
                           for r in rows if not r["diff"]["same_where"]]}
    print(json.dumps(summ, indent=1), flush=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1, default=str))


def _grip(seg):
    return (seg.nominal or {}).get("grip")


if __name__ == "__main__":
    main()
