"""Replay robot logs through the nav-gaze policies (docs/research/nav_gaze_intent.md).

gaze-live (12-17, robot 1, base still): the person track as logged; 'periodic' = the 12-17 schedule with its pretended
0.3 m/s cruise all along (what ran); 'intent' = a shadow FollowController on the still base decides when the base
would move and how fast (through the gaze's start gate and speed cap), the floor's clock runs only while it would.
follow (12-17 094357, fixed head): the real drive (pose, commanded speed, the controller's want, the person) through
each policy. The floor is marked by the twin camera model at robot 1's crouch; "on person" = their body 0.15-0.75 m
in that camera's frame (on the 12-17 log the robot's head detector saw them 75.5 % of such ticks, 2.2 % of the rest).

    python scripts/gaze_replay.py [--data /path/to/roplay/data]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roplay.runtime.navigation import nav_gaze as ng  # noqa: E402
from roplay.runtime.navigation.base_limits import Limits  # noqa: E402
from roplay.runtime.navigation.follow import FollowController  # noqa: E402

LIVE = "robot/nav_1217/nav/20261218_104130_gaze-live/summary.json"
LIVE2 = "robot/nav_1217/nav/20261218_111325_gaze-live/summary.json"  # 12-18, the intent policy (114d103)
FOLLOW = "robot/nav_1217/nav/20261218_094357_follow/summary.json"
LIVE_POSE = (-2.306, 1.044, -0.487)  # the still base, fitted from the logged aim targets (residual 0.0007 rad)
CZ, OFF = 1.60, 0.12  # robot 1's crouch: the judge's camera (12-16 person-view)


def aimed(pose, yaw, pitch, p):
    return all(ng.in_view(pose, yaw, pitch + OFF, (p[0], p[1], z), CZ) for z in (0.15, 0.75))


def still_pose(log) -> tuple:
    """The still base's pose: fitted to the logged bearings (12-18 logs) or aim targets (12-17)."""
    import numpy as np
    from scipy.optimize import least_squares

    rows = [(x['person'], x['bearing']) for x in log if x.get('person') and x.get('bearing') is not None]
    if not rows:
        rows = [(x['person'], x['target'][0]) for x in log if x.get('person') and x['mode'] == 'up'
                and abs(x['target'][0]) < 1.2]
    P = np.array([r[0] for r in rows])
    B = np.array([r[1] for r in rows])

    def res(q):
        return np.angle(np.exp(1j * (np.arctan2(P[:, 1] - q[1], P[:, 0] - q[0]) - q[2] - B)))
    return tuple(least_squares(res, [0.0, 0.0, 0.0]).x)


def live(path: Path, kind: str):
    log = json.loads(path.read_text())['live']['log']
    pose = still_pose(log)
    sched = ng.GazeScheduler(pitch=log[0]['pitch'], yaw=log[0]['yaw'],
                             policy=ng.PERIODIC if kind == "periodic" else ng.INTENT)
    ctl = FollowController(Limits.ceiling())
    t0 = log[0]['t']
    ctl.start(0.0, tuple(log[0]['person']))
    virt, last, v_exec = 0.0, None, 0.0
    n = floor = aim = wants = held = idle = 0
    prev = None
    for x in log[1:]:
        t = x['t'] - t0
        dt = 0.05 if last is None else max(1e-3, t - last)
        p = tuple(x['person']) if x['person'] else None
        cmd = ctl.step(t, dt, pose, p if x['seen'] else None)
        if kind == "periodic":
            v = want = 0.3
        else:
            want = cmd.v
            fp_now = (pose[0] + virt * math.cos(pose[2]), pose[1] + virt * math.sin(pose[2]), pose[2])
            v = min(want, sched.speed_cap(t, fp_now, 0.3, v_now=v_exec)) if want > 0 else 0.0
            held += want > ng.MOVING_V and v < 1e-6
            ctl.v = v
        wants += want > ng.MOVING_V
        if last is not None:
            virt += v * (t - last)
        last = t
        v_exec = v
        fp = (pose[0] + virt * math.cos(pose[2]), pose[1] + virt * math.sin(pose[2]), pose[2])
        sched.floor.mark_view(t, fp, sched.head.yaw.p, sched.head.pitch.p + OFF, CZ)
        pv = None
        if p and prev:
            pv = ((p[0] - prev[1][0]) / max(t - prev[0], 1e-3), (p[1] - prev[1][1]) / max(t - prev[0], 1e-3))
        prev = (t, p) if p else prev
        was = sched.mode
        o = sched.step(t, dt, ng.GazeIn(pose, v, v_want=want, person=p, person_v=pv, vmax=0.3, floor_pose=fp))
        idle += o.mode == 'floor' and was != 'floor' and want <= ng.MOVING_V and v <= ng.MOVING_V and o.why != 'antic'
        n += 1
        floor += o.mode == 'floor'
        aim += bool(p) and aimed(pose, o.yaw, o.pitch, p)
    tick = (log[-1]['t'] - t0) / max(1, len(log) - 1)
    return {"head_down": round(floor / n, 3), "on_person": round(aim / n, 3), "looks": sched.stats.floor_looks,
            "would_move": round(wants / n, 3), "start_held_s": round(held * tick, 1), "standing_looks": idle}


def live_robot(path: Path):
    """What the robot's own log says (as it ran)."""
    log = json.loads(path.read_text())['live']['log']
    pose = still_pose(log)
    a = [aimed(pose, x['yaw'], x['pitch'], x['person']) for x in log if x['person']]
    return {"head_down": round(sum(x['mode'] == 'floor' for x in log) / len(log), 3),
            "on_person": round(sum(a) / len(log), 3),
            "head_seen": round(sum(x['src'] in ('head', 'head+lidar') for x in log) / len(log), 3)}


def follow(path: Path, kind: str):
    ticks = json.loads(path.read_text())['ticks']
    sched = ng.GazeScheduler(policy=ng.PERIODIC if kind == "periodic" else ng.INTENT)
    last = None
    n = floor = aim = gate_ticks = 0
    for x in ticks:
        t = x['t']
        dt = 0.05 if last is None else max(1e-3, t - last)
        last = t
        pose = tuple(x['pose'])
        v = x['cmd'][0]
        want = x.get('want', v) or 0.0
        p = tuple(x['person']) if x.get('person') else None
        sched.floor.mark_view(t, pose, sched.head.yaw.p, sched.head.pitch.p + OFF, CZ)
        cap = sched.speed_cap(t, pose, 0.3, v_now=v)
        gate_ticks += want > ng.MOVING_V and cap + 1e-9 < min(want, 0.3)
        pv = tuple(x['person_v']) if x.get('person_v') else None
        o = sched.step(t, dt, ng.GazeIn(pose, v, v_want=want, w=x['cmd'][2], person=p, person_v=pv, vmax=0.3))
        n += 1
        floor += o.mode == 'floor'
        aim += bool(p) and aimed(pose, o.yaw, o.pitch, p)
    states = {}
    for x in ticks:
        states[x.get('state')] = states.get(x.get('state'), 0) + 1
    return {"head_down": round(floor / n, 3), "on_person": round(aim / n, 3), "looks": sched.stats.floor_looks,
            "gate_would_slow_s": round(gate_ticks * 0.05, 1),
            "states_as_run": {k: round(c / len(ticks), 3) for k, c in states.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"), help="the roplay data folder (holds robot/nav_1217)")
    a = ap.parse_args(argv)
    data = Path(a.data)
    print("gaze-live, robot as run (12-17 schedule):", live_robot(data / LIVE))
    for k in ("periodic", "intent"):
        print(f"gaze-live replay, {k}:", live(data / LIVE, k))
    if (data / LIVE2).exists():
        print("gaze-live 12-18, robot as run (intent, 114d103):", live_robot(data / LIVE2))
        print("gaze-live 12-18 replay, intent now:", live(data / LIVE2, "intent"))
    for k in ("periodic", "intent"):
        print(f"follow 094357 replay, {k}:", follow(data / FOLLOW, k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
