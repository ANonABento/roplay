"""Ping pong robot day in one walk (12-06): every measurement the twin is waiting for, in order, each step
PASS / FAIL with where its data went. On the Thor in the voice env; `--twin` rehearses the whole walk on
the twin (no robot, no GDK) -- that is how it was tested.

    source roplay/runtime/g2/voice/env.sh
    python scripts/robot_day_pingpong.py                 # the whole walk (Enter between steps)
    python scripts/robot_day_pingpong.py --from r1_table # resume at a step (earlier runs are found on disk)
    python scripts/robot_day_pingpong.py --only check sensors eye_replay
    MUJOCO_GL=egl PYTHONPATH=. python scripts/robot_day_pingpong.py --twin   # the dry-run

Steps (docs/research/ping_pong_r1_protocol.md; each is an existing script run as its own process -- this
file sends no arm command itself):

  check       play_rally_robot.py check     0a: every source delivers, the stereo lens saved          no motion
  sensors     play_rally_robot.py sensors   0b: guided recording (stereo pairs, table, joints)        no motion
  eye_replay  ball_eye_eval.py replay       the ball-eye protocol on the 0b recording: colour / net / robust
  eye_latency ball_eye_eval.py latency      the eye's time per pair on this machine (protocol step 6)
  r1_eyes     rally_r1_kit.py eyes          the still ball at 1-4 m: found / noise vs range (colour tracker)
  paddle      play_rally_robot.py paddle    1a: paddle model vs tape (< 1 cm): the rubber fit uses it  no motion
  glide       play_rally_robot.py glide     1b: 0.3 rad/s glides, every stop tested                   MOTION
  r1_table    rally_r1_kit.py table         table bounce (tosses on the robot's half)                 no motion
  r1_rubber   rally_r1_kit.py rubber        our rubber (tosses at the held paddle)                    MOTION (glide, hold)
  r1_arm      rally_r1_kit.py arm           arm lag, pushes, sweeps and braking at 0.3 rad/s          MOTION

Safety: the motion steps run only after `glide` passed (this walk or an earlier glide run on disk), and
only through the existing stack -- the profile's 0.3 rad/s cap (RealG2's Servo cap, the motion gate, the
watchdog), the rally's gate and swing.check_plan on every pose / plan, person watch and the stop word
(`stop` + Enter) live. Nothing here changes a limit. After each motion step that logs its commands (the
arm step: arm_log.npz) the walk checks every commanded joint step stayed within 0.3 rad/s (`cap_check`).
A failing *measurement* line is not a safety event (re-do the step); `check` failing stops the walk
(every later step reads its stereo calibration).

Output: each step's own run dir ($ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json), and the walk's
$ROPLAY_DATA/ping_pong/<time>_robot_day/summary.json (every step: pass, run dir, exit code, its lines).
Copy back: $ROPLAY_DATA/ping_pong/* -> data/robot/ping_pong/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
PY = sys.executable
CAP_RAD_S = 0.3  # the robot profile's control cap (read, never changed)

# name: (script, args, run-dir stage suffix, needs motion, needs these steps passed first)
STEPS = {
    "check": ("scripts/play_rally_robot.py", ["check"], "check", False, []),
    "sensors": ("scripts/play_rally_robot.py", ["sensors"], "sensors", False, ["check"]),
    "eye_replay": ("scripts/ball_eye_eval.py", ["replay"], None, False, ["sensors"]),
    "eye_latency": ("scripts/ball_eye_eval.py", ["latency"], None, False, []),
    "r1_eyes": ("scripts/rally_r1_kit.py", ["eyes"], "r1_eyes", False, ["check"]),
    "paddle": ("scripts/play_rally_robot.py", ["paddle"], "paddle", False, ["check"]),
    "glide": ("scripts/play_rally_robot.py", ["glide"], "glide", True, ["check", "paddle"]),
    "r1_table": ("scripts/rally_r1_kit.py", ["table", "--secs", "120"], "r1_table", False, ["check"]),
    "r1_rubber": ("scripts/rally_r1_kit.py", ["rubber", "--zone", "middle", "--secs", "240"], "r1_rubber", True, ["glide", "paddle"]),
    "r1_arm": ("scripts/rally_r1_kit.py", ["arm", "--ball-on-blade"], "r1_arm", True, ["glide"]),
}
ORDER = list(STEPS)
TWIN_ARGS = {  # the dry-run: shorter recordings (the steps' logic is the same)
    "sensors": ["--secs-clear", "15", "--secs-walk", "8"],
    "r1_table": ["--tosses", "16"],
    "r1_rubber": ["--tosses", "40"],  # ~1 in 2 tosses gives a usable impact (20: 14 impacts, 2-4 consistent)
    "eye_latency": ["--reps", "50"],
}
EYE_LAT_PASS = {"net_pair_p90_ms": 30.0, "net_roi256_pair_p90_ms": 15.0}  # ping_pong_ball_eye.md protocol step 6


def newest(stage: str):
    runs = sorted(p for p in (DATA / "ping_pong").glob(f"*_{stage}") if p.is_dir())
    return runs[-1] if runs else None


def summary_of(d):
    f = d / "summary.json" if d else None
    if f is None or not f.exists():
        return None
    s = json.loads(f.read_text())
    refits = sorted(d.glob("refit_*/summary.json"))
    return json.loads(refits[-1].read_text()) if refits else s


def cap_check(run: Path, cap: float = CAP_RAD_S):
    """Every commanded joint step in the run's arm_log.npz within `cap` (rad/s); None if no log."""
    import numpy as np

    f = run / "arm_log.npz"
    if not f.exists():
        return None
    z = np.load(f)
    t, cmd = z["t"], z["cmd"]
    if len(t) < 2:
        return None
    dt = np.diff(t)
    ok = dt > 1e-6
    v = np.abs(np.diff(cmd, axis=0))[ok] / dt[ok, None]
    vmax = float(v.max()) if v.size else 0.0
    return {"max_cmd_rad_s": round(vmax, 4), "cap_rad_s": cap, "ok": vmax <= cap * 1.001, "ticks": int(ok.sum())}


def run_step(name: str, a, results: dict):
    script, args, stage, motion, needs = STEPS[name]
    missing = [n for n in needs if not passed(n, results)]
    if missing:
        return {"pass": False, "skipped": f"needs {', '.join(missing)} passed first", "motion": motion}
    argv = [PY, str(ROOT / script)] + args
    if script.endswith("ball_eye_eval.py"):
        if name == "eye_replay":
            d = results.get("sensors", {}).get("run") or (str(newest("sensors")) if newest("sensors") else None)
            if d is None:
                return {"pass": False, "skipped": "no sensors run"}
            argv += [d]
            chk = results.get("check", {}).get("run") or (str(newest("check")) if newest("check") else None)
            if chk:
                argv += ["--calib", str(Path(chk) / "stereo_calib.json")]
        else:
            out = DATA / "ping_pong" / f"{time.strftime('%Y%m%d_%H%M%S')}_eye_latency.json"
            argv += ["--out", str(out)]
    else:
        if a.twin:
            argv.append("--twin")
        if a.yes:
            argv.append("--yes")
    if a.twin:
        argv += TWIN_ARGS.get(name, [])
    if name == "r1_rubber":
        prm = DATA / "ping_pong" / "ball_params_r1.json"
        if prm.exists():
            argv += ["--params", str(prm)]
    print(f"\n{'=' * 100}\n>>> {name}: {' '.join(argv[1:])}\n{'=' * 100}", flush=True)
    t0 = time.time()
    rc = subprocess.call(argv, cwd=str(ROOT))
    res = {"exit": rc, "secs": round(time.time() - t0, 1), "motion": motion}
    if name == "eye_replay":
        f = Path(argv[argv.index("replay") + 1]) / "ball_eye_replay.json"
        res["run"], res["data"] = str(f.parent), str(f)
        rep = json.loads(f.read_text()) if f.exists() else {}
        res["value"] = {k: {kk: v.get(kk) for kk in ("pairs", "fixes", "flights", "fit_rms_mm_med", "ms_med")} for k, v in rep.items()}
        res["pass"] = rc == 0 and bool(rep)  # no labels: the numbers are read by a person (protocol steps 1-3)
    elif name == "eye_latency":
        f = Path(argv[argv.index("--out") + 1])
        res["data"] = str(f)
        lat = json.loads(f.read_text()) if f.exists() else {}
        vals = {"net_pair_p90_ms": lat.get("net_pair", {}).get("p90"), "net_roi256_pair_p90_ms": lat.get("net_roi256_pair", {}).get("p90"),
                "decode_pair_p90_ms": lat.get("decode_pair", {}).get("p90"), "decode_pair_full_p90_ms": lat.get("decode_pair_full", {}).get("p90")}
        res["value"] = vals
        res["pass"] = rc == 0 and all(vals[k] is not None and vals[k] <= v for k, v in EYE_LAT_PASS.items())
    else:
        d = newest(stage)
        s = summary_of(d) if d and d.stat().st_mtime >= t0 - 1 else None
        res["run"] = str(d) if s is not None else None
        res["pass"] = rc == 0 and bool(s and s.get("pass"))
        if s:
            res["lines"] = {k: v.get("ok") for k, v in s.get("lines", {}).items()}
        if motion and d is not None and s is not None:
            cc = cap_check(d)
            if cc is not None:
                res["cap_check"] = cc
                res["pass"] = res["pass"] and cc["ok"]
    return res


def passed(name: str, results: dict) -> bool:
    if name in results:
        return bool(results[name].get("pass"))
    stage = STEPS[name][2]  # not run in this walk: an earlier run on disk
    s = summary_of(newest(stage)) if stage else None
    return bool(s and s.get("pass"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", action="store_true", help="rehearse the whole walk on the twin: no robot, no GDK")
    ap.add_argument("--yes", action="store_true", help="don't wait for Enter inside the steps (twin: always)")
    ap.add_argument("--from", dest="start", default=None, choices=ORDER, help="start at this step")
    ap.add_argument("--only", nargs="+", default=None, choices=ORDER, help="only these steps")
    a = ap.parse_args(argv)
    if a.twin:
        a.yes = True
    steps = a.only if a.only else ORDER[ORDER.index(a.start):] if a.start else ORDER
    out = DATA / "ping_pong" / f"{time.strftime('%Y%m%d_%H%M%S')}_robot_day"
    out.mkdir(parents=True, exist_ok=True)
    print(f"robot day ({'TWIN dry-run' if a.twin else 'ROBOT'}): {', '.join(steps)}\ndata: {DATA / 'ping_pong'}\n"
          f"the arm moves only in glide / r1_rubber / r1_arm, at the profile's {CAP_RAD_S} rad/s; `stop` + Enter holds it", flush=True)
    results = {}
    for name in steps:
        if not a.yes and STEPS[name][3]:
            ans = input(f"\nnext: {name} (MOTION). Console page open, START pressed, everyone > 2 m from the right arm? "
                        f"Enter = go, s = skip, q = quit: ").strip().lower()
            if ans in ("s", "q"):
                results[name] = {"pass": False, "skipped": "by the operator"}
                if ans == "q":
                    break
                continue
        try:
            results[name] = run_step(name, a, results)
        except KeyboardInterrupt:
            results[name] = {"pass": False, "skipped": "quit by the operator"}
            break
        r = results[name]
        print(f"\n--- {name}: {'PASS' if r.get('pass') else 'FAIL'}"
              f"{' (' + r['skipped'] + ')' if r.get('skipped') else ''} -> {r.get('data') or r.get('run')}", flush=True)
        (out / "summary.json").write_text(json.dumps({"twin": a.twin, "steps": results}, indent=1, default=str))
        if name == "check" and not r.get("pass"):
            print("check failed: every later step reads its stereo calibration -- stopping the walk", flush=True)
            break
    ok = all(results.get(n, {}).get("pass") for n in steps)
    print(f"\n{'=' * 100}\nrobot day {'(twin) ' if a.twin else ''}summary")
    for n in steps:
        r = results.get(n)
        if r is None:
            print(f"  ----  {n}: not run")
            continue
        extra = r.get("skipped") or (f"cap_check max {r['cap_check']['max_cmd_rad_s']} rad/s" if r.get("cap_check") else "")
        print(f"  {'PASS' if r.get('pass') else 'FAIL'}  {n:12s} {r.get('data') or r.get('run') or ''}  {extra}")
    print(f"\n{'ALL PASS' if ok else 'NOT PASSED'} -> {out / 'summary.json'}", flush=True)
    (out / "summary.json").write_text(json.dumps({"twin": a.twin, "pass": ok, "steps": results}, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
