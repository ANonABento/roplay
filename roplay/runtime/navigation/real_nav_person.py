"""The person for follow: the tracker source and its head + LiDAR detector (split out of real_nav.py, which
re-exports them)."""

from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.real_nav_settings import FOLLOW_LIDAR_ALONE_S, LIDAR_ALONE_ENV
from roplay.runtime.g2.swallowed import swallowed


# --- the person for follow --------------------------------------------------------------------------------------------
class TrackerSource:
    """Follow's person on the robot: `detect(pose)` -> (people seen by the head, map/odom xy; LiDAR torso clumps
    (x, y, n)) fed to `person_tracker.PersonTracker` (enrol the nearest to the robot's front, keep them through
    crossings). `head(yaw)`: turns the head (None: the head stays; the base turns toward them)."""

    ENROL_AHEAD = 1.5  # m ahead of the robot: who "follow me" means when nobody is pointed out (the nearest to it)
    ENROL_EVERY_S = 0.1  # s between looks while enrolling (the tracker's feed gives each frame once: 10 Hz)

    def __init__(self, detect: Callable[[Pose], Tuple[Sequence[Tuple[float, float]], Sequence]],
                 head: Optional[Callable[[float], None]] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        from roplay.runtime.navigation.person_tracker import PersonTracker

        self.detect, self.head, self.sleep, self.clock = detect, head, sleep, clock
        self.tracker = PersonTracker(lidar_alone_s=float(os.environ.get(LIDAR_ALONE_ENV, FOLLOW_LIDAR_ALONE_S)))
        self._t = 0.0
        self.last = None  # the tracker's last TrackOut
        self.before_enrol: Optional[Callable[[], object]] = None  # nav_gaze: the head looks up at who's ahead first
        self.enrol_tries = 0

    ENROL_WAIT_S = 8.0  # s "follow me" keeps looking for the person before it says it can't see them (12-17 robot:
    #                     a single look at start failed twice -- the first frame had nobody in it yet)

    def start(self, t: float, pose: Pose) -> bool:
        if self.before_enrol is not None:  # nav-gaze: the head looks up at who's ahead first (base still)
            try:
                self.before_enrol()
            except Exception as swx:  # noqa: BLE001 -- enrol at the head's pose as it is
                swallowed("nav follow: head look before enrol", swx, logger="roplay.nav")
        ahead = (pose[0] + self.ENROL_AHEAD * math.cos(pose[2]), pose[1] + self.ENROL_AHEAD * math.sin(pose[2]))
        self._t = t
        t_begin = self.clock()
        t_end = t_begin + self.ENROL_WAIT_S
        self.enrol_tries = 0
        while True:
            self.enrol_tries += 1
            look = self.clock()
            people, _ = self.detect(pose)
            # stamped when they were really seen (nav-follow2: the 8 s wait stamped a look 2 s in as t = 0, so the
            # first tick found them "unseen for 2 s": a grown gate and a search before the first frame was read).
            # The first look keeps `t` itself (a caller on another clock -- the twin's -- is not shifted by our ms)
            if self.tracker.start(t + (look - t_begin), list(people), ahead):
                return True
            if self.clock() >= t_end:
                return False
            self.sleep(self.ENROL_EVERY_S)  # the base is still: nothing moves while it looks

    def where(self) -> Tuple[float, float]:
        tr = self.tracker.track
        return (tr.x, tr.y)

    def last_seen(self) -> float:
        return self.tracker.track.last_seen if self.tracker.track else -math.inf

    def update(self, t: float, pose: Pose) -> Optional[Tuple[float, float]]:
        people, clumps = self.detect(pose)
        out = self.last = self.tracker.update(t, pose, list(people), list(clumps))
        return self.tracker.last_det if out.seen else None


def head_lidar_detect(frames: Callable[[], Any], scans: Callable[[], Sequence], profile, base_z: float):
    """The robot's detect for TrackerSource: head depth people (table_eyes.people_seen on `frames()` -> HeadFrames)
    + LiDAR torso clumps (person_tracker.lidar_people), both in the frame of the pose given."""
    from roplay.perception.lidar import scan_to_base

    def detect(pose: Pose):
        lid = [scan_to_base(s, profile) for s in scans() or [] if len(s.points)]
        return detect_people(frames(), lid, pose, base_z)
    return detect


def detect_people(f, lidar_base: Sequence[np.ndarray], pose: Pose, base_z: float):
    """head_lidar_detect's work on one tick's inputs: `f` a HeadFrames or None (no new frame), `lidar_base` each
    LiDAR's sweep in base_link -> (people seen by the head, LiDAR torso clumps), both in the frame of `pose`. The
    replay bench (follow_replay) runs the same function on a recording."""
    from roplay.runtime.navigation.person_tracker import lidar_people
    from roplay.runtime.navigation.table_eyes import camera_floor_xy, head_points, people_seen

    clumps, lid = [], []
    for b in lidar_base:
        if len(b):
            clumps += lidar_people(b, base_z, pose)
            lid.append(b)
    people = []
    if f is not None:
        # the LiDAR (z over the floor) judges a person the head's view cuts off at its top (people_seen doc)
        lidar = np.concatenate(lid) + [0.0, 0.0, base_z] if lid else None
        pts, uv = head_points(f)
        people = people_seen(pts, (), pose, camera_floor_xy(f), uv=uv, lidar=lidar)
    return people, clumps
