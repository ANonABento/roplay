"""A fake ping-pong stage for the console on a desk (no robot, no twin): the Rally layout's UI check and its tests (plan
console_redesign_1213 M11).

    python -m roplay.runtime.g2.console.fake_rally --data $W/data [--stage zone] [--points 4] [--fail] [--secs-per-point 2.5]

It plays the zone game's shape (docs/research/ping_pong_robot_day.md stage 2): per point the paddle glides to a zone
and holds (the planned stroke), a ball flies from the person's end toward it (roplay.rally.ballistics.fly: the twin's
own flight model; the track grows at the stereo's rate, the prediction is the rest of the flight), the person watch
reads its three sources; one point a person steps within reach (the stop). It publishes through rally_status.Publisher
(the contract the stage scripts will call), reports itself on the motion gate's activity as the script would (the
owner chip: "script: play_rally_robot"), and ends by writing the run's summary.json with the stage script's own
`out_dir` / `line` / `report` (scripts/play_rally_robot.py: read, not changed), so the console reads the real format.
`--fail`: one line fails (the stop latency), as a bad day would.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STEREO_HZ = 30.0  # the head stereo pairs a second (play_rally_robot.PASS pairs_per_s: 25 needed of 30)
PUBLISH_HZ = 10.0
MISS_POINT = 2  # the third ball passes the paddle: a miss with its reason (the Rally card's counts)
PRED_STRIDE = 25  # the prediction sent: every 25th of the flight model's 2 ms steps (50 ms apart)
ZONES = {"forehand": -0.45, "middle": -0.15, "backhand": 0.15}  # y of the blade centre (the robot's right arm; twin-like)
READY = np.array([-1.62, -0.25, 0.22])  # the blade's ready point, just behind the end line (table frame)
HOLD_X, HOLD_Z = -1.56, 0.20  # where a zone holds: behind the end line (the runbook: "never over the table", ~19 cm)
PERSON_FAR_M, PERSON_NEAR_M = 2.6, 0.9
SILENT_S = 0.5  # play_rally_robot.WATCH_KEEP_S


def stroke_plan(zone: str, n: int = 12) -> np.ndarray:
    tgt = np.array([HOLD_X, ZONES[zone], HOLD_Z])
    s = np.linspace(0.0, 1.0, n)[:, None]
    path = READY + (tgt - READY) * (3 * s ** 2 - 2 * s ** 3)  # a smooth glide
    path[:, 2] += 0.04 * np.sin(math.pi * s[:, 0])  # (lifted a little on the way: the route's clearance)
    return path


def flight(zone: str, rng: np.random.Generator):
    from roplay.rally.ballistics import fly

    p0 = np.array([1.6, rng.uniform(-0.3, 0.3), 0.35])
    tgt_y = ZONES[zone] + rng.uniform(-0.05, 0.05)
    v0 = np.array([-5.2, (tgt_y - p0[1]) / 0.62, 1.1])
    ts, ps, vs, _ = fly(p0, v0, 1.2)
    keep = ps[:, 0] > HOLD_X - 0.05
    return ts[keep], ps[keep], vs[keep]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--stage", default="zone")
    ap.add_argument("--points", type=int, default=4)
    ap.add_argument("--secs-per-point", type=float, default=2.5)
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args(argv)
    os.environ["ROPLAY_DATA"] = a.data
    sys.path.insert(0, str(ROOT / "scripts"))
    import play_rally_robot as stage  # noqa: E402 -- (reads $ROPLAY_DATA at import)
    from roplay.runtime.g2 import motion_gate, rally_status

    d = stage.out_dir(a.stage)
    pub = rally_status.Publisher(a.stage, d.name)
    rng = np.random.default_rng(a.seed)
    zones = list(ZONES)
    agree, judged = 0, 0
    lines: dict = {}
    rows: list = []  # one per ball, as the zone stage's summary.json `points` (rally_status.tally reads them)
    score = None
    for k in range(a.points):
        zone = zones[k % len(zones)]
        plan = stroke_plan(zone)
        ts, ps, vs = flight(zone, rng)
        person_near = k == 1  # the second point: a person steps in (the point is called off, not a fault)
        t0, next_ball = time.time(), 0.0
        pub.track = []
        while (el := time.time() - t0) < a.secs_per_point:
            motion_gate.active("play_rally_robot.py")
            glide = min(1.0, el / (0.35 * a.secs_per_point))
            blade = plan[min(len(plan) - 1, int(glide * (len(plan) - 1)))]
            fly_t = el - 0.45 * a.secs_per_point  # the ball comes once the paddle holds
            in_flight = 0 <= fly_t <= ts[-1]
            while next_ball <= min(fly_t, ts[-1]):  # the stereo's samples so far, at its own rate
                i = min(len(ts) - 1, int(np.searchsorted(ts, next_ball)))
                pub.ball(t0 + 0.45 * a.secs_per_point + ts[i], ps[i])
                next_ball += 1 / STEREO_HZ
            pred = ps[int(np.searchsorted(ts, fly_t))::PRED_STRIDE] if in_flight else np.zeros((0, 3))
            near = PERSON_NEAR_M if person_near and 0.5 * a.secs_per_point < el < 0.8 * a.secs_per_point else PERSON_FAR_M
            stop = near < 1.1
            pub.offer(state="holding" if stop else "point" if fly_t >= 0 else "running",
                      step=f"point {k + 1}/{a.points}: " + ("a person within reach: holding" if stop else f"{zone}: " + ("ball in flight" if in_flight else "hold")),
                      stroke={"plan": plan.round(3).tolist(), "zone": zone, "kind": "hold"},
                      paddle={"p": blade.round(3).tolist(), "table_clear_m": None, "table_dist_m": round(0.19 + 0.01 * math.sin(el), 3),
                              "net_clear_m": round(1.5, 3)},
                      ball={"pred": np.asarray(pred).round(3).tolist(), "seen_age_s": 0.03 if in_flight else None},
                      person={"near_m": near, "stop": stop, "sources": {"head": 0.03, "lidar_f": 0.05, "lidar_b": 0.06}, "silent_s": SILENT_S},
                      lines=dict(lines), **({"score": score} if score else {}))
            time.sleep(1 / PUBLISH_HZ)
        # the ball's row: the person's point is called off (no fair shot); the third ball passes the paddle (a miss)
        rows.append({"zone": zone, "outcome": "aborted", "abort": "person", "notes": "a person within reach", "hit": None} if person_near
                    else {"zone": zone, "outcome": "passed", "abort": None, "notes": "the ball passed wide of the paddle", "hit": False} if k == MISS_POINT
                    else {"zone": zone, "outcome": "blocked", "abort": None, "notes": "", "hit": True})
        t = rally_status.tally(rows)
        # the live score as the contract proposes it (rally_status doc: asked of the rally side; the real stage has none yet)
        score = t and {"rally_hits": t["streak"], "best_rally": t["best"], "returns": t["returns"], "balls": t["balls"], "last_miss": t["last_miss"]}
        if not person_near:
            judged += 1
            agree += 1
        lines = {"zone_calls_agree": stage.line(f"{agree}/{judged}", f">= {stage.PASS['zone_calls_agree']:.0%} of >= 10 judged points", judged >= 1 and agree == judged)}
    motion_gate.active("play_rally_robot.py", force=True)
    lines = {
        "zone_calls_agree": stage.line(f"{agree}/{judged}", f">= {stage.PASS['zone_calls_agree']:.0%} of >= 2 judged points (fake)", agree == judged and judged >= 2),
        "no_faults": stage.line(0, "0 points ended by a safety check other than a stop word / person", True),
        "min_table_clear_m": stage.line("inf (never over the table) (120 ticks sampled)", f">= {stage.PASS['min_table_clear_m']} over the table, > 0 samples", True),
        "min_table_distance_m": stage.line(0.183, f">= {stage.PASS['min_table_distance_m']}", True),
        "stop: person": stage.line(0.41 if a.fail else 0.21, f"stopped, <= {stage.PASS['stop_latency_s']} s after the first person point", not a.fail),
        "watch_ready": stage.line(True, "every person-watch source delivering before the first move", True),
        "robot_receipt": stage.line("fake: no robot", "RealG2: no violations, top speed <= 0.315 rad/s", True),
    }
    pub.offer(force=True, lines=lines, state="done", step="the stage ended: see the pass lines")
    pub.offer(force=True, **({"score": score} if score else {}))
    stage.report(d, lines, {"fake": True, "points": rows, "blocked": sum(r["outcome"] == "blocked" for r in rows)})
    pub.writer.wait_idle() if pub.writer else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
