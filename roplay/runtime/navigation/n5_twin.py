"""N5 in the twin (docs/research/navigation_plan_1212.md §1, §9): places from what the eyes see, said as people say
them, then driven to and docked at. Pass bar: the right spot 9 of 10 times, docked to 5 mm.

One trial = one MuJoCo scene (a table at a random pose in front of the robot, maybe a person), one head look:

    the eyes' table (table_eyes.seen_table / pingpong_table) -> PlaceMap.add_table -> the words resolve a spot:
        "the edge of the table" / "the left end of the table" / "the far side of the table"        (family `table`)
        "take position at that end of the ping pong table": the end nearest the speaker, found by
        the head camera (table_eyes.people_seen; a head sweep if they are out of the first look)  (family `pingpong`)
    -> the trip there on the robot's belief (the eyes' table in the planner, not the twin's truth;
       trip.go_to_station: approach, arms, the LiDAR dock) -> graded on the twin's TRUE table:
       right spot = the face the words meant, the eyes' spot within RIGHT_POS / RIGHT_YAW of the true one;
       docked = off the true face by at most DOCK_POS along its normal (dock.DONE_POS), plus the side and yaw.

The person (twin_walker: twin_person's capsule body standing; no CMU clips on this desktop) steps away before the
drive (`twin_walker.park`): the dock at an end isn't graded with someone standing in it. The robot's pose on the map
is the twin's true pose (localisation is robot-day N2).

    python -m roplay.runtime.navigation.n5_twin --trials 10 --out results/nav_twin/n5.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.places import (EDGE, FAR_SIDE, LEFT_END, RIGHT_END, STANDOFF, PlaceMap, TableBox,
                                              table_spots, wrap)
from roplay.runtime.navigation.table_eyes import (PP_LENGTH, PP_TOP, PP_WIDTH, face_error, people_look, pingpong_table,
                                                  seen_table)

RIGHT_POS = 0.10  # m: the eyes' spot this close to the true one is "the right spot" (the dock's own reach: it fits
#                   the face within dock.EXPECT_TOL 0.10 m of where navigation put it)
RIGHT_YAW = math.radians(5.0)  # rad: same (the dock squares up from a few degrees: dock.measure's fit)
DOCK_POS = 0.005  # m: the bar, = dock.DONE_POS
NAV_SIGMA = 0.03  # m: where navigation stops, 1 sigma (the vendor's arrival bar is 5 cm: base_limits.ARRIVE_POS)
NAV_YAW_SIGMA = math.radians(1.5)  # rad: same (ARRIVE_YAW 3 deg)
ROOM = (9.0, 9.0)  # m, the twin room (the robot at its middle)
PLAN_MARGIN = 0.05  # m added round the eyes' table for the route: the eyes' spot error (<= 3.1 cm over 20 looks, this
#                     bench) plus a margin; without it a route round a corner met the real corner inside the LiDAR
#                     watch's stop distance (3 of 10 ping pong trips held "something stayed in the way")
TABLE_PHRASES = (("the edge of the table", EDGE), ("the left end of the table", LEFT_END),
                 ("the right end of the table", RIGHT_END), ("the far side of the table", FAR_SIDE))
PP_PHRASE = "take position at that end of the ping pong table"
PP_NAME, TABLE_NAME = "ping pong table", "table"
# a random table in front of the robot (`table` family): its size, the near face's distance and side offset, its turn
DEPTH_RANGE, LENGTH_RANGE, HEIGHT_RANGE = (0.5, 0.8), (0.9, 1.6), (0.72, 0.78)
NEAR_RANGE, SIDE_RANGE, YAW_RANGE = (1.0, 1.4), (-0.25, 0.25), (-12.0, 12.0)
# the ping pong table, long side to the robot, and the speaker beyond one end
PP_NEAR_RANGE, PP_SIDE_RANGE, PP_YAW_RANGE = (1.3, 1.7), (-0.3, 0.3), (-8.0, 8.0)
PERSON_OUT_RANGE, PERSON_ALONG_RANGE = (0.5, 0.9), (-0.4, 0.6)  # m past the end face; along it from the middle


@dataclass
class Trial:
    family: str
    seed: int
    phrase: str
    want: str  # the spot the words mean (truth)
    got: Optional[str] = None  # the spot resolved from the eyes
    spot_off: Tuple[float, float] = (math.inf, math.inf)  # m, rad: the eyes' spot vs the true one
    right: bool = False
    person_seen: Optional[Tuple[float, float]] = None
    person_true: Optional[Tuple[float, float]] = None
    dock: Tuple[float, float, float] = (math.inf, math.inf, math.inf)  # m along the normal, m along the face, rad
    docked: bool = False
    dock_ok: Optional[bool] = None  # dock.py's own verdict
    notes: List[str] = field(default_factory=list)
    seconds: float = 0.0


def _venue(table, name: str):
    from roplay.sim.venue import Bin, Pose2D, Station, Venue

    return Venue(venue_id="n5_twin", size=ROOM, wall_height=1.0, standoff=STANDOFF, home=Pose2D(x=0.0, y=0.0, yaw=0.0),
                 tables={name: table}, bin=Bin(pose=Pose2D(x=-ROOM[0] / 2 + 0.3, y=-ROOM[1] / 2 + 0.3, yaw=0.0),
                                               size=(0.3, 0.3, 0.5)),
                 stations={"home": Station(name="home", role="counter", stand=Pose2D(x=0.0, y=0.0, yaw=0.0))})


def _scene(venue, seed: int):
    from roplay.sim.scene import Light, RobotErrors, Scene, SensorNoise
    from roplay.sim.venue import Pose2D

    return Scene(seed=seed, venue=venue, items=[], robot_start=Pose2D(x=0.0, y=0.0, yaw=0.0),
                 lights=[Light(pos=(1.0, 0.5, 3.0), diffuse=0.6)], floor_rgb=[0.78, 0.78, 0.76],
                 noise=SensorNoise(depth_sigma_at_1m=0.002, depth_hole_frac=0.02, rgb_gain=1.0,
                                   cam_pos_err=(0.0, 0.0, 0.0), cam_rot_err=(0.0, 0.0, 0.0)),
                 robot_errors=RobotErrors(base_stop_sigma=NAV_SIGMA, base_yaw_sigma=NAV_YAW_SIGMA), events=[])


def _table(near: float, side: float, yaw_deg: float, depth: float, length: float, height: float, name: str):
    """A venue Table whose near face's middle is `near` ahead of the robot, `side` to its left, turned `yaw_deg`."""
    from roplay.sim.venue import Pose2D, Table

    yaw = math.radians(yaw_deg)
    cx, cy = near + depth / 2 * math.cos(yaw), side + depth / 2 * math.sin(yaw)
    return Table(name=name, pose=Pose2D(x=cx, y=cy, yaw=yaw), size=(depth, length), height=height)


def _truth(table) -> TableBox:
    return TableBox(table.pose.x, table.pose.y, table.pose.yaw, table.size[0], table.size[1])


def _look(r):
    from roplay.perception.eyes.sweep import twin_grab

    return twin_grab(r, "n5")


def _robot(scene, extras=()):
    from roplay.perception.eyes.twin import look_pose
    from roplay.sim.robot import SimRobot

    return SimRobot(scene=scene, start_joints=look_pose(), sensor_noise=True, scene_extras=list(extras))


def _drive_and_dock(r, venue, true_name: str, belief: TableBox, place, tr: Trial) -> None:
    """The trip to the eyes' spot on the eyes' table (the planner's belief), then grade on the truth."""
    from roplay.robot.interface import PathBlocked
    from roplay.runtime.navigation.trip import go_to_station
    from roplay.sim.venue import Pose2D, Station, Table

    truth = venue.tables[true_name]
    venue.tables.clear()  # plan on what the eyes saw (MuJoCo keeps the real table: the LiDAR docks on it)
    venue.tables["seen"] = Table(name="seen", pose=Pose2D(x=belief.x, y=belief.y, yaw=belief.yaw),
                                 size=(belief.depth + 2 * PLAN_MARGIN, belief.length + 2 * PLAN_MARGIN),
                                 height=truth.height)
    x, y, yaw = place.pose
    venue.stations["spot"] = Station(name="spot", role="table", stand=Pose2D(x=x, y=y, yaw=yaw), table="seen")
    face = belief.length if place.anchor.get("spot") in (EDGE, FAR_SIDE) else belief.depth  # the eyes' face length

    def dock_at(station: str, _r=r):  # the dock on the eyes' face length (the planner's table has the margin round it)
        from roplay.runtime.navigation.dock import scan_dock
        from roplay.sim.robot import _wrap

        st = venue.stations[station]
        bx, by, byaw = _r.base_pose()
        c, s = math.cos(byaw), math.sin(byaw)
        ex, ey = st.stand.x - bx, st.stand.y - by
        res = scan_dock(_r, _r.base_z, STANDOFF, face, (c * ex + s * ey, -s * ex + c * ey, _wrap(st.stand.yaw - byaw)))
        tr.dock_ok = res.ok
        tr.notes += list(res.notes)
        return res
    r.dock_at = dock_at
    try:
        rep = go_to_station(r, "spot")
        tr.notes += [n for n in rep.notes if n not in tr.notes]
    except PathBlocked as e:
        tr.notes.append(f"trip blocked: {e}")
    finally:
        venue.tables.clear()
        venue.tables[true_name] = truth
    tr.dock = face_error(r.base_pose(), _truth(truth), tr.want, STANDOFF)
    tr.docked = abs(tr.dock[0]) <= DOCK_POS


def _grade_spot(tr: Trial, place, truth: TableBox) -> None:
    tr.got = (place.anchor or {}).get("spot") if place is not None else None
    if place is None:
        return
    want = table_spots(truth)[tr.want]
    tr.spot_off = (math.dist(place.pose[:2], want[:2]), abs(wrap(place.pose[2] - want[2])))
    tr.right = tr.got == tr.want and tr.spot_off[0] <= RIGHT_POS and tr.spot_off[1] <= RIGHT_YAW


def table_trial(seed: int, drive: bool = True) -> Trial:
    """A random table; the words name one of its spots (TABLE_PHRASES in turn)."""
    from roplay.perception.eyes.scene import build_scene

    t0 = time.perf_counter()
    rng = np.random.default_rng(1000 + seed)
    phrase, want = TABLE_PHRASES[seed % len(TABLE_PHRASES)]
    tr = Trial("table", seed, phrase, want)
    tb = _table(rng.uniform(*NEAR_RANGE), rng.uniform(*SIDE_RANGE), rng.uniform(*YAW_RANGE),
                rng.uniform(*DEPTH_RANGE), rng.uniform(*LENGTH_RANGE), rng.uniform(*HEIGHT_RANGE), "work")
    venue = _venue(tb, "work")
    r = _robot(_scene(venue, seed))
    frames = _look(r)
    seen = seen_table(build_scene(frames), r.base_pose())
    if seen is None:
        tr.notes.append("no table seen")
        return tr
    pm = PlaceMap("n5")
    pm.add_table(TABLE_NAME, seen)
    place = pm.resolve(phrase)
    _grade_spot(tr, place, _truth(tb))
    if drive and place is not None:
        _drive_and_dock(r, venue, "work", seen, place, tr)
    tr.seconds = time.perf_counter() - t0
    return tr


def pingpong_trial(seed: int, drive: bool = True) -> Trial:
    """The ping pong table, long side to the robot; the speaker stands past one end: "that end"."""
    import mujoco

    from roplay.perception.eyes.scene import build_scene
    from roplay.social import twin_walker
    from roplay.social.twin_person import Choreography, TwinPerson

    t0 = time.perf_counter()
    rng = np.random.default_rng(2000 + seed)
    tb = _table(rng.uniform(*PP_NEAR_RANGE), rng.uniform(*PP_SIDE_RANGE), rng.uniform(*PP_YAW_RANGE),
                PP_WIDTH, PP_LENGTH, PP_TOP, "pingpong")
    truth = _truth(tb)
    end = LEFT_END if seed % 2 == 0 else RIGHT_END
    sign = 1.0 if end == LEFT_END else -1.0
    out, along = rng.uniform(*PERSON_OUT_RANGE), rng.uniform(*PERSON_ALONG_RANGE)
    spot = truth.to_map(along - truth.depth / 2 + 0.2, sign * (truth.length / 2 + out))  # toward the robot's side
    tr = Trial("pingpong", seed, PP_PHRASE, end, person_true=(float(spot[0]), float(spot[1])))
    face = math.atan2(truth.y - spot[1], truth.x - spot[0])  # facing the table
    ch = Choreography()
    ch.add("stand", 0.0, twin_walker.standing_frames(spot, face, 2.0), twin_walker.FPS)
    person = TwinPerson(ch)
    venue = _venue(tb, "pingpong")
    r = _robot(_scene(venue, seed), [person.add_to])
    person.pose(r.m, r.d, 0.5)
    mujoco.mj_forward(r.m, r.d)
    r._frames.clear()
    frames = _look(r)
    seen = pingpong_table(build_scene(frames), frames, r.base_pose())
    if seen is None:
        tr.notes.append("no ping pong table seen")
        return tr
    people, looks = people_look(r, [seen])  # who said it: the social gaze, ahead then to the sides
    if len(looks) > 1:
        tr.notes.append(f"speaker found by a head turn ({len(looks)} looks)")
    if not people:
        tr.notes.append("no speaker seen")
        return tr
    who = min(people, key=lambda p: math.dist(p, (r.base_pose()[0], r.base_pose()[1])))
    tr.person_seen = who
    pm = PlaceMap("n5")
    pm.add_table(PP_NAME, seen)
    place = pm.resolve_end(PP_NAME, who)
    _grade_spot(tr, place, truth)
    if drive and place is not None:
        twin_walker.park(person, r.m, r.d)  # they step aside for the robot
        mujoco.mj_forward(r.m, r.d)
        _drive_and_dock(r, venue, "pingpong", seen, place, tr)
    tr.seconds = time.perf_counter() - t0
    return tr


def run(trials: int, families=("table", "pingpong"), drive: bool = True) -> Dict:
    out: Dict = {}
    for fam in families:
        f = table_trial if fam == "table" else pingpong_trial
        rows = [f(s, drive) for s in range(trials)]
        dock = [abs(t.dock[0]) for t in rows if math.isfinite(t.dock[0])]
        out[fam] = {"right": sum(t.right for t in rows), "n": len(rows),
                    "docked_5mm": sum(t.docked for t in rows if t.right),
                    "dock_normal_mm": {"median": 1e3 * float(np.median(dock)) if dock else None,
                                       "max": 1e3 * float(np.max(dock)) if dock else None},
                    "trials": [asdict(t) for t in rows]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--families", default="table,pingpong")
    ap.add_argument("--no-drive", action="store_true", help="the spots only (no trip, no dock)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    r = run(a.trials, tuple(a.families.split(",")), drive=not a.no_drive)
    for fam, v in r.items():
        print(f"{fam}: right spot {v['right']}/{v['n']}, docked to 5 mm {v['docked_5mm']}/{v['right']} "
              f"(along the normal: median {v['dock_normal_mm']['median']} mm, max {v['dock_normal_mm']['max']} mm)")
        for t in v["trials"]:
            print(f"  {t['seed']:2d} {t['phrase'][:40]:40s} want {t['want']:9s} got {str(t['got']):9s} "
                  f"off {t['spot_off'][0] * 100:5.1f} cm {math.degrees(t['spot_off'][1]):4.1f} deg "
                  f"dock {t['dock'][0] * 1e3:6.1f} / {t['dock'][1] * 1e3:6.1f} mm {math.degrees(t['dock'][2]):5.2f} deg "
                  f"dock_ok {t['dock_ok']} {t['seconds']:5.1f} s {'; '.join(t['notes'])[:90]}")
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    ok = all(v["right"] >= 0.9 * v["n"] and v["docked_5mm"] >= 0.9 * v["right"] for v in r.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
