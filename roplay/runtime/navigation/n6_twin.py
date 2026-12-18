"""N6 in the twin (docs/research/navigation_plan_1212.md §5, §9): the person tracker on the head camera (+ the LiDARs'
torso points), the base still, the user walking about in front of the robot for 2 minutes while someone else crosses once.
Pass bar: keeps the user the whole 2 min (one crossing), range within +-10 cm.

The scene: an empty room, the robot at its middle. The user (twin_walker on twin_person's capsule body) walks
between random spots 1.6-3.2 m ahead within +-55 deg, at 0.6-1.0 m/s, standing 2-6 s at each. At CROSS_AT s a second
person walks straight across, CROSS_GAP in front of the user (between them and the robot: they hide the user for a
moment), or behind when the user is too near the robot for that. Each 0.1 s (the head feed's 10 Hz): a head frame -> people
(table_eyes.people_seen) and a LiDAR sweep -> torso clumps (person_tracker.lidar_people) -> the tracker -> the head turns
toward the track (at HEAD_TRACK_VEL). Graded every frame on the twin's truth (the user's hip middle):
kept = the track within KEEP_M of the user, every frame; range = |track range - true range| on frames the user was
seen (head and head+LiDAR runs both reported).

    python -m roplay.runtime.navigation.n6_twin --seconds 120 --out results/nav_twin/n6.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.person_tracker import PersonTracker, lidar_people
from roplay.runtime.navigation.table_eyes import camera_floor_xy, head_points, people_seen

RATE_HZ = 10.0  # the head feed (configs/social/head.yaml near.rate_hz; follow.SENSE_LAG)
DURATION_S = 120.0  # the bar's 2 minutes
KEEP_M = 0.5  # m: the track is "on the user" this close to their hip middle (a person's own footprint)
RANGE_BAR = 0.10  # m, the bar
USER_RANGE, USER_BEARING = (1.6, 3.2), math.radians(55.0)  # where the user walks (head yaw 1.22 + half the FOV: 92 deg)
USER_SPEED, USER_PAUSE = (0.6, 1.0), (2.0, 6.0)  # m/s, s
CROSS_AT, CROSS_Y, CROSS_SPEED = 60.0, 4.0, 1.2  # s, from +y m to the room's -y side, m/s
CROSS_GAP = 0.7  # m between the crosser's line and the user (people pass each other, they don't walk through)
CROSS_MIN_X = 0.9  # m ahead of the robot at least (its front is at 0.40 m; the crosser keeps a step clear of it)
START_S = 1.0  # s: the user stands still this long at the start (enrolled on the first frame)
HEAD_TRACK_VEL = 1.0  # rad/s: the head follows at this at most (a person crossing at 1 m/s 1.5 m away needs ~0.7
#                       rad/s; the vendor head's own limit is 2.5 rad/s: profile gesture_envelope head), and never above
#                       the robot's joint speed cap now (speed_cap.current_cap: the twin's NEAR cap is 0.3 rad/s)
ROOM = (12.0, 12.0)  # m


def user_path(rng: np.random.Generator, seconds: float) -> Tuple[List[Tuple[float, float]], List[Tuple[int, float]], float]:
    """Random spots ahead, walked in turn (waypoints, pauses at them, speed)."""
    pts, pauses, t, speed = [], [], 0.0, float(rng.uniform(*USER_SPEED))
    r, b = float(np.mean(USER_RANGE)), 0.0
    pts.append((r * math.cos(b), r * math.sin(b)))
    pauses.append((0, START_S))
    t += START_S
    while t < seconds + 10.0:
        r, b = rng.uniform(*USER_RANGE), rng.uniform(-USER_BEARING, USER_BEARING)
        p = (r * math.cos(b), r * math.sin(b))
        if math.dist(p, pts[-1]) < 0.8:
            continue
        t += math.dist(p, pts[-1]) / speed
        pts.append(p)
        hold = float(rng.uniform(*USER_PAUSE))
        pauses.append((len(pts) - 1, hold))
        t += hold
    return pts, pauses, speed


def crossing_line(user) -> Tuple[float, str]:
    """The crosser's line (x ahead of the robot) and which side of the user it passes: in front (between the robot and
    the user: they hide the user for a moment) when there is room, else behind; CROSS_GAP from the user either way,
    over the whole time the crosser is within reach of them."""
    from roplay.social import twin_walker

    span = (CROSS_Y + ROOM[1] / 2) / CROSS_SPEED
    xs = [twin_walker.hip_xy(user.at(CROSS_AT + k * 0.1))[0] for k in range(int(span * 10) + 1)]
    front = min(xs) - CROSS_GAP
    return (front, "front") if front >= CROSS_MIN_X else (max(xs) + CROSS_GAP, "behind")


def _scene(seed: int):
    from roplay.runtime.navigation.n5_twin import _scene as scene
    from roplay.sim.venue import Bin, Pose2D, Station, Venue

    v = Venue(venue_id="n6_twin", size=ROOM, wall_height=1.0, standoff=0.46, home=Pose2D(x=0.0, y=0.0, yaw=0.0),
              tables={}, bin=Bin(pose=Pose2D(x=-ROOM[0] / 2 + 0.3, y=-ROOM[1] / 2 + 0.3, yaw=0.0), size=(0.3, 0.3, 0.5)),
              stations={"home": Station(name="home", role="counter", stand=Pose2D(x=0.0, y=0.0, yaw=0.0))})
    return scene(v, seed)


def run(seed: int = 0, seconds: float = DURATION_S, cross: bool = True, pitch: Optional[float] = None) -> Dict:
    """`pitch`: the head's (None: the social gaze, greeting.GAZE_PITCH; floor_watch.DRIVE_HEAD_PITCH: the robot's
    drive posture, where the view cuts a standing person off at their chest or lower)."""
    import mujoco

    from roplay.perception.eyes.sweep import HEAD_YAW, twin_grab
    from roplay.perception.eyes.twin import look_pose
    from roplay.perception.lidar import scan_to_base
    from roplay.runtime.navigation.table_eyes import HEAD_PITCH
    from roplay.sim.robot import SimRobot
    from roplay.social import twin_walker
    from roplay.social.greeting import GAZE_PITCH
    from roplay.social.twin_person import Choreography, TwinPerson

    rng = np.random.default_rng(seed)
    pts, pauses, speed = user_path(rng, seconds)
    user = Choreography(absent_before=False)
    user.add("walk", 0.0, twin_walker.walk_frames(pts, speed, pauses=pauses), twin_walker.FPS)
    people = [TwinPerson(user)]
    cross_x, cross_side = None, None
    if cross:
        cross_x, cross_side = crossing_line(user)
        cr = Choreography()
        cr.add("cross", CROSS_AT, twin_walker.walk_frames([(cross_x, CROSS_Y), (cross_x, -ROOM[1] / 2 + 0.5)],
                                                          CROSS_SPEED), twin_walker.FPS)
        people.append(TwinPerson(cr, prefix="crosser_"))
    start = {**look_pose(), HEAD_PITCH: GAZE_PITCH if pitch is None else pitch, HEAD_YAW: 0.0}
    r = SimRobot(scene=_scene(seed), start_joints=start, sensor_noise=True, scene_extras=[p.add_to for p in people])
    from roplay.runtime.navigation.real_nav import TrackerSource

    now_seen: Dict = {}
    # (12-14) the robot's follow source (real_nav.TrackerSource): the same tracker, its own enrolment rule (the person
    # nearest a point ENROL_AHEAD in front of the robot, not the truth), fed the same detections
    via_robot = TrackerSource(lambda pose: (now_seen["people"], now_seen["bodies"]))
    trackers = {"head+lidar": PersonTracker(use_lidar=True), "head": PersonTracker(use_lidar=False),
                "real_nav": via_robot.tracker}
    rows: List[Dict] = []
    from roplay.robot.speed_cap import current_cap

    head_vel = min(HEAD_TRACK_VEL, current_cap(r))
    t0, dt = r.now(), 1.0 / RATE_HZ
    wall = time.perf_counter()
    while r.now() - t0 < seconds:
        t = r.now() - t0
        for p in people:
            p.pose(r.m, r.d, t)
        mujoco.mj_forward(r.m, r.d)
        r._frames.clear()
        r._scans.clear()
        f = twin_grab(r, "n6")
        pose = r.base_pose()
        bodies, lid = [], []
        for name in r.profile.lidars:
            b = scan_to_base(r.lidar_scan(name), r.profile)
            bodies += lidar_people(b, r.base_z, pose)
            lid.append(b)
        pts, uv = head_points(f)  # (as real_nav.head_lidar_detect: the LiDAR judges a body the view cuts off)
        seen = people_seen(pts, (), pose, camera_floor_xy(f), uv=uv, lidar=np.concatenate(lid) + [0.0, 0.0, r.base_z])
        truth = twin_walker.hip_xy(user.at(t))
        row = {"t": round(t, 2), "truth": truth, "people": len(seen), "lidar_bodies": len(bodies)}
        outs = {}
        now_seen.update(people=seen, bodies=bodies)
        for k, tr in trackers.items():
            if k == "real_nav":
                if tr.track is None:
                    via_robot.start(t, pose)
                via_robot.update(t, pose)
                o = via_robot.last
            else:
                if tr.track is None:
                    tr.start(t, seen, truth)  # enrolled on the user (the one who said "follow me": they are the truth)
                o = tr.update(t, pose, seen, bodies)
            outs[k] = o
            est = o.xy
            det = tr.last_det
            row[k] = {"xy": est, "seen": o.seen, "src": o.source, "det": det,
                      "det_range_err": (math.hypot(det[0] - pose[0], det[1] - pose[1])
                                        - math.hypot(truth[0] - pose[0], truth[1] - pose[1])) if det else None,
                      "err": math.dist(est, truth) if est else None,
                      "range_err": (math.hypot(est[0] - pose[0], est[1] - pose[1])
                                    - math.hypot(truth[0] - pose[0], truth[1] - pose[1])) if est else None}
        rows.append(row)
        want = outs["head+lidar"].head_yaw
        q = float(r.joint_positions([HEAD_YAW])[0])
        step = max(-head_vel * dt, min(head_vel * dt, want - q))
        t_tick = r.now()
        if abs(step) > 1e-4:
            r.move_joints([HEAD_YAW], [q + step], head_vel)
        r.wait(max(0.0, dt - (r.now() - t_tick)))
    return {"seed": seed, "seconds": seconds, "cross": cross, "cross_x": cross_x, "cross_side": cross_side,
            "head_vel": head_vel, "rows": rows, "wall_s": time.perf_counter() - wall,
            "summary": summary(rows)}


def summary(rows: List[Dict]) -> Dict:
    out = {}
    for k in [k for k in ("head+lidar", "head", "real_nav") if rows and k in rows[0]]:
        err = np.array([r[k]["err"] if r[k]["err"] is not None else np.inf for r in rows])
        seen = np.array([r[k]["seen"] for r in rows])
        rng = np.abs(np.array([r[k]["range_err"] for r in rows if r[k]["seen"] and r[k]["range_err"] is not None]))
        lost_at = next((r["t"] for r, e in zip(rows, err) if e > KEEP_M), None)
        out[k] = {"kept": bool(np.all(err <= KEEP_M)), "first_off_s": lost_at,
                  "frames": len(rows), "seen_frames": int(seen.sum()),
                  "longest_unseen_s": _longest(seen) / RATE_HZ,
                  "pos_err_m": {"p50": float(np.median(err)), "p95": float(np.quantile(err, 0.95)), "max": float(err.max())},
                  "range_err_m": {"p50": float(np.median(rng)), "p95": float(np.quantile(rng, 0.95)),
                                  "max": float(rng.max())} if len(rng) else None,
                  "range_within_bar": float(np.mean(rng <= RANGE_BAR)) if len(rng) else None,
                  "lidar_share": float(np.mean([r[k]["src"] == "head+lidar" for r in rows if r[k]["seen"]] or [0.0]))}
        out[k]["pass"] = out[k]["kept"] and out[k]["range_err_m"] is not None and out[k]["range_err_m"]["p95"] <= RANGE_BAR
    return out


def _longest(seen: np.ndarray) -> int:
    best = cur = 0
    for s in seen:
        cur = 0 if s else cur + 1
        best = max(best, cur)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=DURATION_S)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default="")
    ap.add_argument("--pitch", type=float, default=None, help="head pitch (rad; default: the social gaze)")
    a = ap.parse_args(argv)
    res = [run(int(s), a.seconds, pitch=a.pitch) for s in a.seeds.split(",")]
    for r in res:
        print(f"seed {r['seed']}: {r['seconds']:.0f} s twin in {r['wall_s']:.0f} s wall; crossing {r['cross_side']} at "
              f"x {r['cross_x']:.2f} m")
        for k, v in r["summary"].items():
            print(f"  {k:10s} kept {v['kept']} (first off {v['first_off_s']}), seen {v['seen_frames']}/{v['frames']}, "
                  f"longest unseen {v['longest_unseen_s']:.1f} s, pos p50/p95/max {v['pos_err_m']['p50'] * 100:.1f}/"
                  f"{v['pos_err_m']['p95'] * 100:.1f}/{v['pos_err_m']['max'] * 100:.1f} cm, range p50/p95/max "
                  f"{v['range_err_m']['p50'] * 100:.1f}/{v['range_err_m']['p95'] * 100:.1f}/"
                  f"{v['range_err_m']['max'] * 100:.1f} cm, within 10 cm {v['range_within_bar']:.3f}, "
                  f"lidar share {v['lidar_share']:.2f} -> {'PASS' if v['pass'] else 'FAIL'}")
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps([{k: v for k, v in r.items()} for r in res], default=str))
    return 0 if all(r["summary"]["head+lidar"]["pass"] for r in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
