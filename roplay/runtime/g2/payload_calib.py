"""Payload weighing calibration: the empty arm's torque bias and its joint friction (runs ON the Thor; the arm
moves a little). Robot day only, never run by an agent.

    source ~/app/env.sh ~/app && python3 payload_calib.py --side right             # then type "CALIB EMPTY"
    python3 payload_calib.py --side right --poses /data/roplay/payload/poses.json   # poses of your own

What it does: from where the arm is now (the session's start pose, gripper EMPTY and open), it visits a
small set of poses (`plan_poses`: joints 1-4 each +-AMP, and a few pairs; or the --poses file), each one
twice: coming in from below (every joint from pose - DELTA) and from above (pose + DELTA). At each it holds
HOLD_S and logs the measured joints and efforts (the GDK's `effort`) at 50 Hz. Back to the start pose at
the end. Saved to $ROPLAY_DATA/payload/calib_<time>.json: one row per hold (mean q, mean / std effort, n,
dir = +1 from below / -1 from above) plus the raw samples.

Then, on the Mac or the Thor (no motion):

    python3 -m roplay.motion.payload fit /data/roplay/payload/calib_<time>.json     # -> arm_bias.json

fits, per joint, effort - twin gravity = (k - 1) G(q) + b + dir * f (roplay.motion.payload.fit_bias):
k the torque constant's error, b an offset, f the static friction (half the from-below / from-above
hysteresis). The weighing uses f for its friction band and (k, b) for weighing without a reference window.

The usual rules, nothing new: g2common.Servo (the profile's NEAR cap, <= 0.3 rad/s, never ramped; the
motion gate on every tick; the console's dead-man, opt-out ROPLAY_NO_DEADMAN=1 only for a bench run with
someone at the E-stop; one mover). Every pose is within AMP_MAX of the start pose, joints 1-4 only (the
wrist stays), and inside the safe limits (Servo clamps too). The operator confirms the workspace is empty
(nobody near the arm, nothing it can reach, the gripper empty) by typing the phrase; stdin must be a terminal.
Stops on the first health problem, PAUSE / STOP as every motion script.

Validation with weighed items (after the fit): pick the demo items as usual (voice / table_live) with the
lift probe on; each pick's `payload` record (robot log, grips.jsonl, the item memory) carries the estimate
and its windows. `python3 -m roplay.motion.payload report weighed.yaml` compares the item memory's weighings
with kitchen-scale weights (weighed.yaml: {item name as said: grams}).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence

AMP = 0.15  # rad: default offset of joints 1-4 from the start pose
AMP_MAX = 0.25  # rad: no pose further than this from the start pose, any joint
DELTA = 0.05  # rad: each pose is entered from this far below / above
HOLD_S = 1.5  # s held still at each pose (the first HOLD_SKIP_S not used)
HOLD_SKIP_S = 0.5
SAMPLE_EVERY = 2  # ticks (100 Hz): 50 Hz readings
PHRASE = "CALIB EMPTY"


def plan_poses(q0: Sequence[float], amp: float = AMP) -> List[List[float]]:
    """Poses around q0 (7 arm joints): q0, each of joints 1-4 at +-amp, and joints (2, 4) and (1, 3) together.
    Only joints 1-4 move; every pose within amp of q0."""
    assert 0 < amp <= AMP_MAX, f"amp {amp} outside (0, {AMP_MAX}]"
    q0 = [float(x) for x in q0]
    out = [list(q0)]
    for j in range(4):
        for s in (+1, -1):
            q = list(q0)
            q[j] += s * amp
            out.append(q)
    for a, b in ((1, 3), (0, 2)):
        for s in (+1, -1):
            q = list(q0)
            q[a] += s * amp
            q[b] += s * amp
            out.append(q)
    return out


def check_poses(q0: Sequence[float], poses: Sequence[Sequence[float]], lim: Sequence[Sequence[float]]) -> None:
    """Refuses (AssertionError) a pose too far from q0, moving a wrist joint, or (with DELTA) past a limit."""
    for q in poses:
        assert len(q) == len(q0), "a pose needs all 7 arm joints"
        for i, (a, b) in enumerate(zip(q, q0, strict=True)):
            assert abs(a - b) <= AMP_MAX + 1e-9, f"joint {i + 1} {a - b:+.3f} rad from the start pose (max {AMP_MAX})"
            if i >= 4:
                assert abs(a - b) < 1e-9, f"joint {i + 1}: the calibration moves joints 1-4 only"
            lo, hi = lim[i]
            assert lo + DELTA <= a <= hi - DELTA, f"joint {i + 1} at {a:+.3f} too close to its limit [{lo:+.3f}, {hi:+.3f}]"


def summarize(samples: Sequence[Dict], skip_s: float = HOLD_SKIP_S) -> Dict:
    """One hold's samples ({t, q, eff}) -> mean q, mean / std effort, n (after skip_s)."""
    import numpy as np

    t0 = samples[0]["t"]
    use = [s for s in samples if s["t"] - t0 >= skip_s] or list(samples)
    Q = np.array([s["q"] for s in use])
    E = np.array([s["eff"] for s in use])
    return {"q": Q.mean(0).tolist(), "tau": E.mean(0).tolist(),
            "tau_std": (E.std(0, ddof=1) if len(E) > 1 else np.zeros(E.shape[1])).tolist(), "n": len(use),
            "q_span": float((Q.max(0) - Q.min(0)).max())}


def main(argv=None) -> int:  # pragma: no cover -- the robot
    from g2common import ARM_L, ARM_R, NEAR_VEL, Servo, gdk, health, joints, safe_limits

    ap = argparse.ArgumentParser(description="payload weighing calibration (empty arm)")
    ap.add_argument("--side", choices=["left", "right"], default="right")
    ap.add_argument("--amp", type=float, default=AMP)
    ap.add_argument("--poses", default="", help="JSON list of 7-joint poses (arm joints 1-7) instead of the grid")
    ap.add_argument("--hold", type=float, default=HOLD_S)
    a = ap.parse_args(argv)
    if not sys.stdin.isatty():
        print("refused: the confirmation must be typed at a terminal")
        return 2
    arm = ARM_R if a.side == "right" else ARM_L
    out_dir = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "payload")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("calib_%Y%m%d_%H%M%S.json"))
    with gdk() as g:
        robot = g.Robot()
        bad = health(robot)
        assert not bad, bad
        js = joints(robot)
        q0 = [float(js[n]["position"]) for n in arm]
        assert all(js[n].get("effort") is not None for n in arm), "the GDK reports no effort for this arm"
        lim = safe_limits(robot)
        poses = json.load(open(a.poses)) if a.poses else plan_poses(q0, a.amp)
        check_poses(q0, poses, [lim[n] for n in arm])
        print(f"{len(poses)} poses x 2 directions, joints 1-4 within {max(abs(p[i] - q0[i]) for p in poses for i in range(7)):.3f} "
              f"rad of the start pose, at the NEAR cap ({NEAR_VEL} rad/s). The gripper must be EMPTY and the "
              f"workspace clear (nobody near the arm, nothing it can reach).")
        if input(f'type "{PHRASE}" to start: ').strip() != PHRASE:
            print("not confirmed: nothing moved")
            return 1
        servo = Servo(robot, arm, max_vel=NEAR_VEL)
        rows, raw, aborted, k = [], [], None, 0

        def go(target: Sequence[float]) -> None:
            nonlocal k
            while max(abs(c - t) for c, t in zip(servo.cmd, target, strict=True)) > 1e-4:
                servo.send(list(target))
                k += 1
                if k % 20 == 0 and (bad := health(robot)):
                    raise RuntimeError(f"health: {bad}")

        def hold(target: Sequence[float], dur: float) -> List[Dict]:
            nonlocal k
            got, t0 = [], servo.clock()
            while servo.clock() - t0 < dur:
                servo.send(list(target))
                k += 1
                if k % SAMPLE_EVERY == 0:
                    s = joints(robot)
                    got.append({"t": servo.clock() - t0, "q": [float(s[n]["position"]) for n in arm],
                                "eff": [float(s[n]["effort"]) for n in arm]})
                if k % 20 == 0 and (bad := health(robot)):
                    raise RuntimeError(f"health: {bad}")
            return got

        try:
            for i, q in enumerate(poses):
                for d in (+1, -1):  # from below (q - DELTA), then from above (q + DELTA), joints 1-4
                    go([x - d * DELTA if j < 4 else x for j, x in enumerate(q)])
                    go(q)
                    s = hold(q, a.hold)
                    row = dict(summarize(s), dir=d, pose=i, target=list(q))
                    rows.append(row)
                    raw.append(s)
                    print(f"pose {i} dir {d:+d}: effort j1-4 {[round(x, 3) for x in row['tau'][:4]]} "
                          f"(std {[round(x, 3) for x in row['tau_std'][:4]]}), still {row['q_span'] * 1e3:.1f} mrad",
                          flush=True)
            go(q0)
        except Exception as ex:  # noqa: BLE001
            aborted = repr(ex)
            print("ABORT:", aborted, flush=True)
        json.dump({"side": a.side, "joints": list(arm), "q0": q0, "delta": DELTA, "hold_s": a.hold, "rows": rows,
                   "raw": raw, "aborted": aborted, "stops": servo.stops, "t": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(path, "w"))
        print("RESULT:", "ABORTED -- " + aborted if aborted else "completed", "->", path)
        print(f"next: python3 -m roplay.motion.payload fit {path}")
    return 0 if aborted is None else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
