"""How fast and how smoothly the demo-1 pick moves, on the robot-day 12-05 looks (twin rehearsal).

    python scripts/analysis/motion_timing_report.py                 # table of the three looks
    python scripts/analysis/motion_timing_report.py --json out.json # + every number and the trajectories

Per look: the rehearsal's verdict / grip / drop, total time, time per phase (approach: reach..grasp,
close, transport: lift..lower, release, return: rise..home), the lead joint's mean speed while moving as
% of the 0.3 rad/s cap, full stops (lead joint under 0.01 rad/s between motion, >= 0.1 s), and how many
joints move together (>= 50 % of the lead joint's speed, while it moves > 0.05 rad/s). From the
recorded twin trajectory (25 Hz measured joints, arms + torso), and the per-tick commands' peak speed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOOKS = {"cube_1205/right": ("cube_1205/scene.yaml", "obj_4", None, "right"),
         "cube_right_1641/right": ("cube_right_1641/scene.yaml", "obj_2", "cube_right_1641/start_joints.json", "right"),
         "cube_left_1446/left": ("cube_left_1305/scene_mirror_1446.yaml", "obj_4", "cube_left_1305/start_joints.json", "left")}
PHASES = {"reach": "approach", "pre": "approach", "grasp": "approach", "back_off": "approach", "close": "close",
          "lift": "transport", "carry": "transport", "lower": "transport", "release": "release",
          "rise": "return", "retreat": "return", "home": "return"}
CAP = 0.3


def metrics(traj: dict, t_sim: float) -> dict:
    t = np.asarray(traj["t"], float)
    names = traj["names"]
    cols = [k for k, n in enumerate(names) if ("_arm_" in n or "_body_" in n) and "gripper" not in n]
    q = np.asarray(traj["q"], float)[:, cols]
    v = np.abs(np.diff(q, axis=0)) / np.maximum(np.diff(t), 1e-9)[:, None]
    lead = v.max(axis=1)
    moving = lead > 0.02
    tm = t[:-1]
    # stops: the lead joint drops under 0.01 rad/s for >= 0.1 s between two moving stretches
    still = lead < 0.01
    stops, k = 0, 0
    first, last = (np.argmax(moving), len(moving) - 1 - np.argmax(moving[::-1])) if moving.any() else (0, -1)
    while k <= last:
        if still[k] and k > first:
            j = k
            while j <= last and still[j]:
                j += 1
            if j <= last and t[j] - t[k] >= 0.1:
                stops += 1
            k = j
        else:
            k += 1
    fast = lead > 0.05
    together = (v[fast] >= 0.5 * lead[fast, None]).sum(axis=1) if fast.any() else np.zeros(1)
    phases: dict = {}
    st = list(traj.get("stages") or []) + [[float(t[-1]), "END"]]
    for (a, name), (b, _) in zip(st, st[1:]):
        p = PHASES.get(name.split(":")[1] if name.count(":") >= 2 else "", "other")
        phases[p] = phases.get(p, 0.0) + (b - a)
    return {"total_s": round(t_sim, 1), "moving_s": round(float(moving.sum() * np.median(np.diff(t))), 1),
            "phases_s": {k: round(v_, 1) for k, v_ in phases.items()},
            "lead_mean_pct_cap": round(100 * float(lead[moving].mean()) / CAP, 0) if moving.any() else 0.0,
            "lead_peak_rad_s": round(float(lead.max()), 3),
            "stops": int(stops), "joints_together": round(float(together.mean()), 2),
            "joints_moving_gt_0p03": round(float((v[moving] > 0.03).sum(axis=1).mean()), 2) if moving.any() else 0.0}


def run(look: str) -> dict:
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    a1 = ROOT / "data" / "robot" / "a1"
    sf, item, jf, arm = LOOKS[look]
    meas = load(a1 / sf)
    joints = json.loads((a1 / jf).read_text()) if jf else dict(meas.views[0].joints)
    out = rehearse_grips(meas, item, joints, arms=[arm], record=True, prior=False)
    tr = out.get("traj") or {}
    c = out.get("clearance") or {}
    m = metrics(tr, out.get("t_sim_s") or 0.0)
    cmd = tr.get("cmd") or {}
    if cmd.get("q"):
        Q = np.asarray(cmd["q"], float)
        T = np.asarray(cmd["t"], float)
        dq = np.abs(np.diff(Q, axis=0)).max(axis=1)
        dt = np.diff(T)
        tick = (dt > 0.0095) & (dt < 0.0105)
        m["cmd_peak_rad_s"] = round(float((dq[tick] / dt[tick]).max()), 4) if tick.any() else None
        # where the commands themselves come to rest between the first and the last move (and the stage there)
        rest = (dq < 2e-5) | (dt > 0.015)
        moving = np.flatnonzero(~rest)
        stops = []
        if len(moving):
            k = int(moving[0])
            while k < int(moving[-1]):
                if rest[k]:
                    j = k
                    while rest[j]:
                        j += 1
                    st = [n for i, n in cmd.get("marks") or [] if i <= k]
                    stops.append(st[-1].split(":")[1] if st and st[-1].count(":") >= 2 else "?")
                    k = j
                else:
                    k += 1
        m["cmd_stops"] = stops
    m.update(ok=out.get("ok"), why=out.get("why"), grip=((out.get("pick") or {}).get("data") or {}).get("grip"),
             drop=((out.get("drop") or {}).get("data") or {}).get("spot"), gate_ok=c.get("ok"),
             violations=c.get("violations"), tries=[x.get("grip") for x in out.get("tries") or []],
             min_world_mm=min((v["m"] for v in (c.get("min_world_m") or {}).values()), default=None))
    if m["min_world_mm"] is not None:
        m["min_world_mm"] = round(1e3 * m["min_world_mm"], 1)
    return {"metrics": m, "traj": tr}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--looks", nargs="*", default=list(LOOKS))
    args = ap.parse_args()
    res = {}
    for look in args.looks:
        r = run(look)
        res[look] = r
        m = r["metrics"]
        print(f"{look:24s} {'PASS' if m['ok'] else 'FAIL'} {m['grip']} {m['drop']} total {m['total_s']} s "
              f"phases {m['phases_s']} lead mean {m['lead_mean_pct_cap']:.0f}% cap, peak {m['lead_peak_rad_s']} "
              f"(cmd {m.get('cmd_peak_rad_s')}) stops {m['stops']} together {m['joints_together']} "
              f"moving>0.03 {m['joints_moving_gt_0p03']} min world {m['min_world_mm']} mm "
              f"commanded stops {m.get('cmd_stops')}", flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
