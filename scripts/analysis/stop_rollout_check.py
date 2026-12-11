"""Offline: the ramp check's stop rollout (scripts/speed_ramp_check.py, 12-08) against every stop test with a
--track trace, old rule vs rollout, and a twin sanity check on known dynamics. No robot.

    .venv/bin/python scripts/analysis/stop_rollout_check.py [--out docs/research/stop_rollout_1208.json] [--no-twin]

Real: each data/robot/a1/stop_test_*_trace.json's stop test, at its own cap, --from-trace (arm speed backfill),
--lag-vs-plan when it ran with --lookahead, --max-hand-m 1.0 (the ramp's empty workspace; the hand rule is not
what is compared here). Per stop: measured travel / halt vs the old rule's allowance and the rollout's prediction;
per file: the old verdict and the new one, with the reasons.
Twin (unless --no-twin): the stop test's swing (joints 1 + 4, +-0.15 rad, peak 5/6 of the cap, with and without
the 78 ms lookahead) on two plants with known dynamics -- "so": the 12-08 SO+D fits themselves (the rollout's own
response model; the hold then pulls back with the same linear PD, no braking limit), "twin": the MuJoCo hardware
twin (SimRobot.use_measured_arm_response) -- held at random ticks the way the Servo holds (the command reset to the
arm's reading), traced like stop_test.py --track, then judged by the same check.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import speed_ramp_check as rc  # noqa: E402
from roplay.embodiment.profile import load_profile  # noqa: E402
from roplay.robot.speed_cap import StopModel  # noqa: E402

PROFILE = load_profile("agibot_g2_omnipicker")
SC = PROFILE.speed_caps
MODEL = StopModel(SC.envelope_decel_rad_s2, SC.tracking_lag_s, SC.lever_m_per_rad)
HAND = 1.0


def judge(stops, cap, lag_vs_plan):
    bad, summ = rc.check(stops, cap, MODEL, 0.20, HAND, lag_vs_plan)
    return ("PASS" if not bad else "ABORT"), bad, summ


def real_file(f: str) -> dict:
    d = json.loads(Path(f).read_text())
    tr = json.loads(Path(f[:-5] + "_trace.json").read_text())
    cap, la = float(d["speed_cap_rad_s"]), bool(d.get("lookahead"))
    old = [dict(s) for s in d["stops"]]
    for st, (v, _) in zip(old, rc.arm_speeds_from_trace(old, tr)):
        if st.get("arm_speed") is None and v is not None:
            st["arm_speed"] = v
    new = [dict(s) for s in old]
    ros = rc.rollouts_from_trace(new, tr, MODEL.brake_accel_rad_s2)
    rows = []
    for so, sn, (ro, how) in zip(old, new, ros):
        if ro is not None:
            sn["rollout"] = ro
        v = rc.stop_speed(so)
        ang = v * MODEL.tracking_lag_s + v * v / (2 * MODEL.brake_accel_rad_s2)
        rows.append({
            "kind": so["kind"], "cmd_speed": round(float(so["speed"]), 2), "arm_speed": None if so.get("arm_speed") is None else round(so["arm_speed"], 2),
            "travel_mrad": round(float(so["travel_mrad"]), 1), "halt_ms": round(float(so["halt_ms"])),
            "lag_mrad": round(float(so["lag"]) * 1e3, 1),
            "old_pred_mrad": round(max(ang, float(so["lag"])) * 1e3, 1), "old_time_ms": round(MODEL.stop_time_s(v) * 1e3),
            "new_pred_mrad": None if ro is None else round(ro["travel_rad"] * 1e3, 1),
            "new_time_ms": None if ro is None else round(float(so.get("seen_ms", 0.0)) + ro["time_s"] * 1e3),
            "how": how})
    vo, bo, _ = judge(old, cap, la)
    vn, bn, sn_ = judge(new, cap, la)
    return {"file": Path(f).name, "cap": cap, "lookahead": la, "stops": rows, "old": [vo, bo], "new": [vn, bn],
            "summary_new": sn_}


# --- twin ------------------------------------------------------------------------------------------------------
def so_plant(names, brake=None):
    """The SO+D fits as a plant in the fit's own convention (arm_lag_fit.sim: the command linear between ticks,
    delayed by the dead time), 1 ms steps inside each 10 ms tick: step(cmd, q_init, held) -> q. `brake` (rad/s^2):
    once a joint's delayed command starts moving toward a held tick's (the last command before the hold has
    arrived), it brakes at this constant decel to rest and stays there (the rollout's own assumption: the check
    should then predict it closely); None: the linear PD pulls it back to the held pose."""
    fits = [rc.ARM_SO[n] for n in names]
    st = {"t": 0.0, "q": None, "v": [0.0] * len(names), "hist": []}

    def step(cmd, q_init, held=False):
        if st["q"] is None:
            st["q"] = list(q_init)
        st["hist"].append((st["t"], list(cmd), held))
        H = st["hist"]
        for _ in range(10):
            st["t"] += 1e-3
            for j, (wn, z, dead) in enumerate(fits):
                td = st["t"] - dead
                k = next((i for i in range(len(H) - 1, -1, -1) if H[i][0] <= td + 1e-9), None)
                if k is None:
                    u, h = q_init[j], False
                elif k + 1 < len(H):
                    w = (td - H[k][0]) / (H[k + 1][0] - H[k][0])
                    u, h = H[k][1][j] + w * (H[k + 1][1][j] - H[k][1][j]), H[k + 1][2] or H[k][2]
                else:
                    u, h = H[k][1][j], H[k][2]
                if brake is not None and h:
                    v = st["v"][j]
                    st["v"][j] = 0.0 if abs(v) <= brake * 1e-3 else v - math.copysign(brake * 1e-3, v)
                else:
                    st["v"][j] += (wn * wn * (u - st["q"][j]) - 2 * z * wn * st["v"][j]) * 1e-3
                st["q"][j] += st["v"][j] * 1e-3
        return list(st["q"])
    return step


def mujoco_plant(names, q_init, cap):
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    import arm_lookahead_twin as T

    hw = T.hw_twin(1e3)  # twin-only study: the hold's reset jumps the command back to the arm, as the real Servo's
    del cap
    js = hw.joint_positions(names)
    hw.servo(names, js)

    def step(cmd, _q):
        # twin-only: the hold's reset jumps the command back to the arm (the real Servo's, which the HAL takes);
        # the twin's own per-tick step rule would refuse that jump, so its target is set first (a zero step)
        for n, c in zip(names, cmd):
            hw._target[n] = float(c)
        hw.servo(names, [float(c) for c in cmd])
        return hw.joint_positions(names)
    return step, js


def twin_run(plant: str, cap: float, lookahead: bool, seed: int, n_holds: int = 6) -> dict:
    from roplay.runtime.g2 import arm_lookahead as LA

    names = ["idx61_arm_r_joint1", "idx64_arm_r_joint4"]
    amp = 0.15
    period = 2 * math.pi * amp / (cap * 5 / 6)
    tau = LA.TAU_UNIFORM if lookahead else 0.0
    if plant in ("so", "so_brake"):
        q_init = [-1.3, -1.5]
        step = so_plant(names, MODEL.brake_accel_rad_s2 if plant == "so_brake" else None)
    else:
        step, q_init = mujoco_plant(names, None, cap)
    rng = random.Random(seed)
    hold_at, k_t = [], 4.0
    for _ in range(n_holds):
        k_t += rng.uniform(0.8, 2.2)
        hold_at.append(k_t)
        k_t += 1.2
    rows, stops, q = [], [], list(q_init)
    clock, wall, prev_cmd, cmd = 0.0, 0.0, list(q_init), list(q_init)
    held_until, probe, tick = -1.0, None, 0
    t_end = hold_at[-1] + 1.0
    while wall < t_end:
        tick += 1
        t_row, q_read = clock, list(q)  # the tick's clock (its command's time) and the arm as read in it
        if probe is None and hold_at and wall >= hold_at[0]:  # the Servo's _close: hold where the arm is
            hold_at.pop(0)
            p_cmd = cmd
            speed = max(abs(a - b) for a, b in zip(cmd, prev_cmd)) / 0.01
            plan = [LA.sine_command(clock, q0, amp, period, tau, 1.0, 2.0)[0] for q0 in q_init]
            lag = max(abs(a - b) for a, b in zip(p_cmd, q))
            probe = {"q0": list(q), "t0": wall, "trace": [], "s": {"kind": "pause", "seen_ms": 0.0, "speed": speed,
                     "lag": lag, "lag_plan": max(abs(a - b) for a, b in zip(plan, q))}}
            held_until = wall + 1.2
            prev_cmd, cmd = cmd, list(q)
        elif probe is None and wall < held_until:
            prev_cmd = cmd
        elif probe is None:
            pc = [LA.sine_command(clock, q0, amp, period, tau, 1.0, 2.0) for q0 in q_init]
            plan = [p for p, _ in pc]
            prev_cmd, cmd = cmd, [c for _, c in pc]
            clock += 0.01
        held = probe is not None or wall < held_until
        q = step(cmd, q_init, held) if plant != "twin" else step(cmd, q_init)
        if tick % 2 == 0 or (probe is not None and wall == probe["t0"]):  # (stop_test.py logs the hold's row)
            pl = plan if not held else [LA.sine_command(t_row, q0, amp, period, tau, 1.0, 2.0)[0] for q0 in q_init]
            rows.append([round(t_row, 4), held] + pl + list(cmd) + q_read)
        wall += 0.01
        if probe is not None:  # the Servo's probe: furthest from the hold's reading, settle within 1 mrad
            d = max(abs(a - b) for a, b in zip(q, probe["q0"]))
            probe["trace"].append((wall - probe["t0"], d))
            if wall - probe["t0"] >= 0.6 - 1e-9:
                pk = max(x for _, x in probe["trace"])
                settle = next(t for t, x in probe["trace"] if x >= pk - 0.001)
                s = probe["s"]
                s.update(travel_mrad=pk * 1e3, settle_ms=settle * 1e3, halt_ms=settle * 1e3)
                stops.append(s)
                probe = None
    trace = {"joints": names, "rows": rows}
    out = [dict(s) for s in stops]
    for st, (ro, how) in zip(out, rc.rollouts_from_trace(out, trace, MODEL.brake_accel_rad_s2)):
        if ro is not None:
            st["rollout"] = ro
    v, bad, summ = judge(out, cap, lookahead)
    return {"plant": plant, "cap": cap, "lookahead": lookahead, "verdict": v, "why": bad,
            "stops": [{"travel_mrad": round(s["travel_mrad"], 1), "halt_ms": round(s["halt_ms"]),
                       "pred_mrad": round(s["rollout"]["travel_rad"] * 1e3, 1) if "rollout" in s else None,
                       "pred_ms": round(s["rollout"]["time_s"] * 1e3) if "rollout" in s else None,
                       "cmd_speed": round(s["speed"], 2)} for s in out],
            "ratio_median": summ.get("rollout_ratio_median"), "ratio_max": summ.get("rollout_ratio_max")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-twin", action="store_true")
    a = ap.parse_args(argv)
    files = sorted(f[:-11] + ".json" for f in glob.glob(str(ROOT / "data/robot/a1/stop_test_*_trace.json")))
    res = {"real": [real_file(f) for f in files], "twin": []}
    ratios = []
    for r in res["real"]:
        print(f"\n{r['file']}  cap {r['cap']}  {'lookahead' if r['lookahead'] else 'no lookahead'}:  "
              f"old {r['old'][0]}  new {r['new'][0]}")
        print("  kind  cmd  arm  | travel  old_allow new_pred ratio | halt old_t new_t | lag")
        for s in r["stops"]:
            np_ = s["new_pred_mrad"]
            if np_:
                ratios.append(s["travel_mrad"] / np_)
            print(f"  {s['kind'][:5]:5s} {s['cmd_speed']:4.2f} {s['arm_speed'] if s['arm_speed'] is not None else '-':>4} | "
                  f"{s['travel_mrad']:6.1f} {1.2 * s['old_pred_mrad'] + 2:8.1f} {np_ if np_ is not None else '-':>8} "
                  f"{(s['travel_mrad'] / np_) if np_ else float('nan'):5.2f} | {s['halt_ms']:4d} {1.2 * s['old_time_ms']:5.0f} "
                  f"{1.2 * s['new_time_ms'] if s['new_time_ms'] is not None else float('nan'):5.0f} | {s['lag_mrad']:5.1f}"
                  + ("" if np_ is not None else f"   ({s['how']})"))
        for b in r["old"][1]:
            print("  old ABORT:", b)
        for b in r["new"][1]:
            print("  new ABORT:", b)
    ratios.sort()
    res["ratio_all"] = {"n": len(ratios), "median": round(ratios[len(ratios) // 2], 2),
                        "p90": round(ratios[int(0.9 * (len(ratios) - 1))], 2), "max": round(ratios[-1], 2),
                        "over_1": sum(x > 1 for x in ratios), "over_1_2": sum(x > 1.2 for x in ratios)}
    print("\nmeasured / rollout travel over every rollout stop:", res["ratio_all"])
    if not a.no_twin:
        for plant in ("so_brake", "so", "twin"):
            for cap in (1.0, 2.0):
                for la in (False, True):
                    try:
                        t = twin_run(plant, cap, la, seed=int(cap * 10) + la)
                    except Exception as e:  # the twin is a sanity check: report, don't hide
                        t = {"plant": plant, "cap": cap, "lookahead": la, "error": repr(e)}
                    res["twin"].append(t)
                    print(f"twin {plant:4s} cap {cap} lookahead {la}: " + (
                        t.get("error") or f"{t['verdict']} ratio median {t['ratio_median']} max {t['ratio_max']} "
                                          f"{[(s['travel_mrad'], s['pred_mrad']) for s in t['stops']]} {t['why']}"))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("->", a.out)


if __name__ == "__main__":
    main()
