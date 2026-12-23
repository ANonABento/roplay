"""Look around once (room-1 T1, user 12-17): the robot turns on the spot in TURNS steps, one head look at each heading
(SAM 3's text head on the robot, the twin detector in the twin), and the landmarks it saw become **suggested places**
on the map (`landmarks.json`), ready for the operator to accept on the Places page or with
`scripts/nav_robot.py places accept ...`. The items it saw go into the object memory (`objects.json`): "seen once".

    res = look_around(driver, rig, cancel)            # LookAround: the suggestions, looks, turns, the LiDAR points
    persist(res, map_id, root)                        # landmarks.json (the console's Suggested places)

Why a turn on the spot and not the step pad (runbook L1 before): one command, ~45-50 s, the same in the twin and on
the robot. TURNS = 12 (30 deg apart): the head colour camera sees ~92 deg across, so everything round the robot is in
three looks (landmarks.MIN_HITS 2 before anything is suggested: a far thing missed in one look still gets in).

**Where a suggestion's stand spot may be** (`standable_from`): its stand spot is the face of the thing nearest where the
robot looked from among those the base fits on. The robot has no occupancy grid with cells from the vendor (the GDK's
map carries none: explore.vendor_grid), so it is the LiDAR's own obstacle points gathered at each heading (map frame,
the base's whole height): a spot TURN_CLEAR from all of them. A table against a wall: its wall-side spot is never
offered. Unknown floor counts as free (a spot behind the wall is behind the wall's points too).

The turn is `driver.drive_path([here], goal_yaw=...)`: our velocity drive, the smart mode, the turn guard (no room to
turn: the look-around ends there and says so), the gate, the dead-man and the stop word, as every velocity stage.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from roplay.runtime.navigation.places import Pose, wrap

TURNS = 12  # headings, 30 deg apart (module doc; 8 at 45 deg missed a shelf 4.7 m away in 1 of 3 twin runs: in 2 looks
#            only, one of them a miss)
STAND_CLEAR = 0.58  # m: a stand spot keeps this from every obstacle point (explore.TURN_CLEAR: the base turns there)
OBST_BAND = (0.05, 1.80)  # m over the floor: what counts (real_nav.STANDOFF_BAND: the base, the arms, a table top)
OBST_RANGE = 6.0  # m: LiDAR points nearer than this are kept (the room; the watch's 3 m is for driving)


@dataclass
class LookAround:
    suggestions: List = field(default_factory=list)
    looks: int = 0
    items: List[str] = field(default_factory=list)  # item words seen (into the object memory)
    turns: List[str] = field(default_factory=list)  # each turn's status
    status: str = "done"  # done / stopped / blocked
    why: str = ""
    points: Optional[np.ndarray] = None  # map xy of the obstacles seen (the standable test's)
    t: float = 0.0


def scan_points_map(driver, band=OBST_BAND, max_range: float = OBST_RANGE) -> np.ndarray:
    """The LiDAR's obstacle points now, map frame (N, 2): both sweeps, the base's whole height."""
    from roplay.perception.lidar import blocks_base, scan_to_base
    from roplay.runtime.navigation.arrive import base_to_map
    from roplay.runtime.navigation.watch import drop_tether

    p = driver.poses.pose()
    g = getattr(driver, "guard", None)
    if p is None or g is None:
        return np.zeros((0, 2))
    out = []
    for sc in g.scans() or []:
        if not len(sc.points):
            continue
        b = scan_to_base(sc, g.watch.profile)
        if g.watch.tether:
            b = drop_tether(b, g.watch.base_z)
        keep = blocks_base(b, g.watch.base_z, band, max_range)
        out.append(base_to_map(b[keep], p))
    return np.vstack(out) if out else np.zeros((0, 2))


def standable_from(points: np.ndarray, clear: float = STAND_CLEAR) -> Callable[[Pose], bool]:
    """A stand-spot test from obstacle points (map xy): nothing nearer than `clear` (module doc)."""
    if points is None or not len(points):
        return lambda p: True
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(points, float)[:, :2])

    def ok(p: Pose) -> bool:
        d, _ = tree.query((float(p[0]), float(p[1])), k=1)
        return bool(d > clear)
    return ok


def look_around(driver, rig, cancel: Optional[threading.Event] = None, turns: int = TURNS,
                turn: Optional[Callable[[float, threading.Event], str]] = None, pitch: Optional[float] = None,
                clock: Callable[[], float] = lambda: 0.0, log: Callable[[str], None] = lambda s: None) -> LookAround:
    """Turn on the spot in `turns` steps, a look at each heading (`rig.look_now`), LiDAR points gathered; the
    suggestions with stand spots the base fits on. `turn(yaw, cancel)` -> status (default: drive_path on the spot)."""
    cancel = cancel or threading.Event()
    res = LookAround()
    t0 = clock()
    p0 = driver.poses.pose()
    if p0 is None:
        res.status, res.why = "refused", "no map pose (relocalise first)"
        return res
    if turn is None:
        def turn(yaw: float, ev: threading.Event) -> str:
            p = driver.poses.pose() or p0
            r = driver.drive_path([tuple(p[:2])], ev, goal_yaw=yaw)
            if r.status != "done":
                res.why = r.why
            return r.status
    pts: List[np.ndarray] = []
    seen: List[str] = []
    for k in range(max(1, turns)):
        if cancel.is_set():
            res.status, res.why = "stopped", "stop"
            break
        sights = rig.look_now(0.0, pitch) if pitch is not None else rig.look_now(0.0)
        res.looks += 1
        seen += [s.label for s in sights if getattr(s, "kind", "") == "item"]
        pts.append(scan_points_map(driver))
        log(f"[look] heading {k + 1}/{turns}: {sorted({s.label for s in sights}) or 'nothing'}")
        if k == turns - 1:
            break
        st = turn(wrap(p0[2] + (k + 1) * 2 * math.pi / turns), cancel)
        res.turns.append(st)
        if st != "done":
            res.status = "stopped" if st == "stopped" else "blocked"
            res.why = res.why or st
            log(f"[look] the turn {k + 1} ended {st}: {res.why} (the looks so far are kept)")
            break
    res.points = np.vstack(pts) if pts else np.zeros((0, 2))
    res.suggestions = rig.lmap.suggestions(standable_from(res.points))
    cfg = getattr(rig, "naming", None)
    if cfg is not None and cfg.vlm and getattr(rig, "namer", None) is not None and res.suggestions:
        res.suggestions = name_landmarks(rig, res.suggestions, log)
    res.items = sorted(set(seen))
    res.t = clock() - t0
    return res


def name_landmarks(rig, sugg: Sequence, log: Callable[[str], None] = lambda s: None) -> List:
    """naming.py's second opinion (ROPLAY_LOOK_NAMING with vlm): once per look-around, each suggestion's best crop to
    the on-board VLM; its class checked, its natural name kept (`Suggestion.name`)."""
    import time as _time

    from roplay.runtime.navigation.detect import LANDMARKS
    from roplay.runtime.navigation.naming import name_suggestions

    t0 = _time.perf_counter()
    out = name_suggestions(sugg, {e.eid: e for e in rig.lmap.entries}, rig.namer, LANDMARKS, rig.naming, log=log)
    log(f"[naming] {len(sugg)} suggestions -> {len(out)} in {_time.perf_counter() - t0:.1f} s: "
        f"{[(s.label, s.name) for s in out]}")
    return out


def persist(res: LookAround, map_id: str, root) -> List[dict]:
    """The suggestions into the map's landmarks.json (statuses and names kept: LandmarkStore.update)."""
    from roplay.runtime.navigation.landmarks import LandmarkStore

    return LandmarkStore(map_id, root).update(res.suggestions)


def accept(map_id: str, root, places, which: Sequence[str] = (), names: Optional[dict] = None) -> List[str]:
    """Accept suggestions without the console: `which` = ids (lm1) or labels (table); empty = every suggested one.
    `names`: id or label -> the name to give it. Returns what was said for each (landmarks.landmark_cmd)."""
    from roplay.runtime.navigation.landmarks import SUGGESTED, LandmarkStore, landmark_cmd

    names = names or {}
    st = LandmarkStore(map_id, root)
    out = []
    for o in st.items:
        if o["status"] != SUGGESTED:
            continue
        if which and o["id"] not in which and o["label"] not in which:
            continue
        nm = names.get(o["id"]) or names.get(o["label"])
        status, said = landmark_cmd(root, places, "accept", o["id"], nm)
        out.append(f"{o['id']} ({o['label']}): {status}: {said}")
    return out


__all__ = ["LookAround", "TURNS", "accept", "look_around", "name_landmarks", "persist", "scan_points_map", "standable_from"]
