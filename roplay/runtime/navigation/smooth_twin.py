"""Smoothness bench (nav-smooth): the user's 12-18 report -- "when there's an object ahead the wheels wiggle around a
lot, like it's trying to go left, trying to go right, not really going" -- on the robot's whole code path (fake vendor
-> real_nav's velocity loops), with the vendor's smart-mode hold + MPPI dither and the steerable wheels modelled
(fake_vendor `smart_hold`, `steer_model`; the numbers there come from the 12-15 / 12-18 robot runs).

    python -m roplay.runtime.navigation.smooth_twin --out results/nav_twin/smooth.json [--seeds 3] [--workers 3]
    ROPLAY_NAV_SMOOTH=0 python -m roplay.runtime.navigation.smooth_twin ...      # the old behaviour (before)

**Scenarios** (all in the fake's room, our 0.3 m/s ceiling):
- `box_ahead`: drive_path 3 m straight, a 30 cm box on the line 2 m out (the 12-18 brake run, by our path follower);
- `table_end`: drive_path 2 m toward a table whose edge is 0.25 m past where the bumper ends (12-18 083656: crawled
  0.9 m in 38 s, then "blocked 0.58 m ahead");
- `person_in`: drive_path 3 m, someone steps in 1.1 m ahead at 2 s and walks off at 6 s (drive on after);
- `around_box`: go_around a 40 cm box in a 2.8 m passage (1.2 m each side; under ~1 m beside a wall the watch and
  the turn guard can't pass: replan_twin `around_tight`) to a goal past it (the replanning core);
- `doorway`: go_around through a 0.9 m door to a goal in the next room;
- `follow_room`: follow-me (FollowController and, `follow_planned`, the replanning core) round a furnished 7 x 7 m room.
- nav-follow2 (12-17 robot follow, follow_replay): `*_dropout` -- the head misses the person as on robot 1 at the drive
  pitch (seen in 93 % of 0.5 s blocks under 1.2 m, 56 % at 1.2-1.6 m, 33 % at 1.6-2.0 m, 90 % past), the LiDAR's torso
  clump always there (+-3 cm); `follow_box_side` / `follow_box_ahead` -- the person walks round a box beside / on the
  robot's way, so a turn toward them sweeps the footprint into it (the turn guard's scenes; contacts = min_clear <= 0).

**Measures** per run (the fake's 50 Hz trace of what reached the vendor and what the base did):
- `cmd_wz_flips_s` / `base_wz_flips_s` / `base_vy_flips_s`: sign reversals per second of our commanded turn, the
  base's turn and its sideways speed (each only counted over its deadband: 0.02 rad/s, 0.01 rad/s, 0.005 m/s);
- `steer_revs_s`: steering reversals per second (a wheel steered back by > 2 deg), and `steer_rad` steered in all;
- `push_held_s`: s we commanded forward (> 0.03 m/s) while the base stood (< 0.02 m/s): pushing into a hold;
- `dither_s`: s the vendor's MPPI dithered (our forward command inside its hold);
- `jerk_rms`: m/s^3 of the base's forward speed at 10 Hz;
- `verdict_s`: s from the first stand-still near something (< 0.6 m ahead) to the drive's verdict (blocked / asked);
- `min_clear`: the least footprint-to-obstacle clearance (truth) -- safety: must never shrink;
- `t`, `status`, `why`, `progress` (m of straight-line progress per s).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.fake_vendor import FOOTPRINT, Box, FakeWorld, fake_driver

SPEEDUP = 6.0
MON_DT = 0.1  # s of sim time between the monitor's samples (clearance, scripted people)
NEAR_M = 0.6  # m ahead: a stand-still this near something starts the verdict clock
WZ_DEAD, BWZ_DEAD, BVY_DEAD = 0.02, 0.01, 0.005
DETECT_LAG = float(os.environ.get("SMOOTH_TWIN_DETECT_LAG", "0.3"))  # s: the head detection's age on the robot (GUESS:
#   a 10 Hz feed + the person model's ms + the DDS hop; follow.SENSE_LAG assumes 0.1)


def flips(x: Sequence[float], dead: float) -> int:
    """Sign reversals of `x` among the samples over `dead` (a pass through the deadband counts if the sign differs)."""
    last, n = 0, 0
    for v in x:
        if abs(v) <= dead:
            continue
        s = 1 if v > 0 else -1
        if last and s != last:
            n += 1
        last = s
    return n


def footprint_clear(w: FakeWorld) -> float:
    """Least distance from the footprint's outline (every 5 cm) to an obstacle box (truth)."""
    if not w.obstacles:
        return math.inf
    x, y, th = w.true
    fx, bx, sy = FOOTPRINT
    c, s = math.cos(th), math.sin(th)
    pts = []
    for u in np.arange(-bx, fx + 1e-9, 0.05):
        pts += [(u, -sy), (u, sy)]
    for v in np.arange(-sy, sy + 1e-9, 0.05):
        pts += [(-bx, v), (fx, v)]
    best = math.inf
    for u, v in pts:
        px, py = x + c * u - s * v, y + s * u + c * v
        for b in w.obstacles:
            ex, ey = abs(px - b.x) - b.hx, abs(py - b.y) - b.hy
            d = math.hypot(max(ex, 0.0), max(ey, 0.0)) if (ex > 0 or ey > 0) else -min(-ex, -ey)
            best = min(best, d)
    return best


def measure(trace: List[Tuple], w: FakeWorld, t_run: float, clears: List[float], near_still: Optional[float],
            t_end: float) -> Dict:
    tr = np.asarray(trace, float) if trace else np.zeros((0, 8))
    dt = np.diff(tr[:, 0], prepend=tr[0, 0]) if len(tr) else np.zeros(0)
    speed = np.hypot(tr[:, 4], tr[:, 5]) if len(tr) else np.zeros(0)
    push = float(np.sum(dt[(tr[:, 1] > 0.03) & (speed < 0.02)])) if len(tr) else 0.0
    jerk = 0.0
    if len(tr) > 20:
        k = max(1, int(round(0.1 / np.median(np.diff(tr[:, 0])))))
        v10 = tr[::k, 4]
        a = np.diff(v10) / 0.1
        j = np.diff(a) / 0.1
        jerk = float(np.sqrt(np.mean(j ** 2))) if len(j) else 0.0
    T = max(t_run, 1e-6)
    return {
        "cmd_wz_flips_s": round(flips(tr[:, 3], WZ_DEAD) / T, 3) if len(tr) else 0.0,
        "base_wz_flips_s": round(flips(tr[:, 6], BWZ_DEAD) / T, 3) if len(tr) else 0.0,
        "base_vy_flips_s": round(flips(tr[:, 5], BVY_DEAD) / T, 3) if len(tr) else 0.0,
        "steer_revs_s": round(w.steer_revs / T, 3),
        "steer_rad": round(w.steer_rad, 2),
        "push_held_s": round(push, 2),
        "dither_s": round(w.dither_s, 2),
        "jerk_rms": round(jerk, 2),
        "verdict_s": None if near_still is None else round(t_end - near_still, 2),
        "min_clear": round(min(clears), 3) if clears else None,
        "reversed_m": round(float(np.sum(np.clip(-tr[:, 4], 0.0, None) * dt)), 3) if len(tr) else 0.0,
        "rev_max": round(float(max(0.0, -tr[:, 4].min())), 3) if len(tr) else 0.0,
    }


# --- scenarios ---------------------------------------------------------------------------------------------------------
def _walls_y(half: float, x0: float = -1.0, x1: float = 5.0, t: float = 0.05) -> List[Box]:
    return [Box((x0 + x1) / 2, half + t, (x1 - x0) / 2, t, 1.0), Box((x0 + x1) / 2, -half - t, (x1 - x0) / 2, t, 1.0)]


class Scene:
    def __init__(self, kind: str, boxes: List[Box], arg, timeline: Sequence[Tuple[float, str, Box]] = (),
                 start=(0.0, 0.0, 0.0), secs: float = 60.0, walk: Optional[List[Tuple[float, float]]] = None,
                 speed: float = 0.6, lead: float = 2.0, dropout: bool = False, smart_side: Optional[float] = None,
                 past_x: Optional[float] = None):
        self.kind, self.boxes, self.arg, self.timeline = kind, boxes, arg, list(timeline)
        self.start, self.secs, self.walk, self.speed, self.lead = start, secs, walk, speed, lead
        self.dropout = dropout
        self.smart_side = smart_side  # nav-doorway: the vendor envelope a side (None: SMOOTH_TWIN_SMART_SIDE or 0)
        self.past_x = past_x  # nav-doorway: "passed" = the base's centre got past this world x


def _door(x: float, width: float, reach: float = 3.5, t: float = 0.05) -> List[Box]:
    """A wall across the way at `x` (2 t thick) with a door `width` wide centred on y = 0 (the jambs' faces)."""
    h = width / 2
    return [Box(x, (h + reach) / 2, t, (reach - h) / 2, 2.0), Box(x, -(h + reach) / 2, t, (reach - h) / 2, 2.0)]


def doorway_scenes() -> Dict[str, Scene]:
    """nav-doorway (docs/research/nav_doorway.md): the user's 12-17 goal -- through a normal door, past a box in the
    open -- with the vendor's smart-mode envelope modelled SMART_SIDE_GUESS wider than the chassis a side."""
    from roplay.runtime.navigation.fake_vendor import SMART_SIDE_GUESS as G

    a = math.radians(30)
    s30 = (1.8 - 0.7 - 1.2 * math.cos(a), -1.2 * math.sin(a), a)
    out = {}
    for w_cm in (80, 76):
        w = w_cm / 100
        out[f"door{w_cm}_straight"] = Scene("path", _door(1.8, w), [(0.0, 0.0), (3.0, 0.0)], secs=60, smart_side=G,
                                            past_x=1.8 + 0.05 + FOOTPRINT[1])
        out[f"door{w_cm}_30deg"] = Scene("path", _door(1.8, w), [s30[:2], (1.1, 0.0), (3.0, 0.0)], start=s30, secs=70,
                                         smart_side=G, past_x=1.8 + 0.05 + FOOTPRINT[1])
        out[f"door{w_cm}_around"] = Scene("around", _door(1.6, w), ((3.0, 0.2, 0.0), None), start=(0.0, -0.9, 0.3),
                                          secs=90, smart_side=G, past_x=1.6 + 0.05 + FOOTPRINT[1])
    for c_cm in (15, 20):  # a 30 cm box beside the way, its near face c cm from the footprint's side
        y = FOOTPRINT[2] + c_cm / 100 + 0.15
        out[f"box_pass{c_cm}"] = Scene("path", [Box(1.6, y, 0.15, 0.15, 0.4)], [(0.0, 0.0), (3.0, 0.0)], secs=50,
                                       smart_side=G, past_x=1.6 + 0.15 + FOOTPRINT[1])
    # overhangs (coordinator 12-17): what the vendor's 3-D check sees and our 0.05-0.6 m watch doesn't -- a squeeze must
    # never switch the vendor's check off under them (contact = the footprint under the top: the arms / torso hit)
    out["table_across"] = Scene("path", [Box(1.9, 0.0, 0.4, 0.6, 0.75, z0=0.72)], [(0.0, 0.0), (3.0, 0.0)], secs=40,
                                smart_side=G, past_x=1.9 + 0.4 + FOOTPRINT[1])
    out["table_over_side"] = Scene("path", [Box(1.9, FOOTPRINT[2] - 0.03 + 0.4, 0.4, 0.4, 0.75, z0=0.72)],
                                   [(0.0, 0.0), (3.0, 0.0)], secs=40, smart_side=G, past_x=1.9 + 0.4 + FOOTPRINT[1])
    out["shelf_over_side"] = Scene("path", [Box(1.9, FOOTPRINT[2] - 0.05 + 0.15, 0.5, 0.15, 1.02, z0=0.98)],
                                   [(0.0, 0.0), (3.0, 0.0)], secs=40, smart_side=G, past_x=1.9 + 0.5 + FOOTPRINT[1])
    out["table_beside7"] = Scene("path", [Box(1.9, FOOTPRINT[2] + 0.07 + 0.4, 0.4, 0.4, 0.75, z0=0.72)],
                                 [(0.0, 0.0), (3.0, 0.0)], secs=40, smart_side=G, past_x=1.9 + 0.4 + FOOTPRINT[1])
    out["corridor90"] = Scene("path", _walls_y(0.45, 0.6, 2.4), [(0.0, 0.0), (3.0, 0.0)], secs=90, smart_side=G,
                              past_x=2.4 + FOOTPRINT[1])
    # nav-overnight: follow-me through a normal 0.80 m door (the squeeze in _follow_smart): the person leads it through,
    # straight on the door's axis and 12 cm off it at 10 deg; "passed" = the base's centre past the door
    for w_cm in (80,):
        w = w_cm / 100
        out[f"follow_door{w_cm}"] = Scene("follow", _door(1.8, w), None, secs=50, lead=1.6, speed=0.4, smart_side=G,
                                         walk=[(3.7, 0.0)], past_x=1.8 + 0.05 + FOOTPRINT[1])
        out[f"follow_door{w_cm}_off"] = Scene("follow", _door(1.8, w), None, secs=50, lead=1.6, speed=0.4, smart_side=G,
                                             start=(0.0, -0.12, math.radians(10)), walk=[(3.7, 0.0)],
                                             past_x=1.8 + 0.05 + FOOTPRINT[1])
    return out


def scenes() -> Dict[str, Scene]:
    person = Box(1.1 + 0.4 + 0.6, 0.0, 0.2, 0.2, 1.7)  # (placed at the step: 1.1 m ahead of the bumper)
    room = [Box(1.2, 1.4, 0.4, 0.6, 0.75), Box(-1.5, -1.2, 0.5, 0.3, 0.45), Box(0.3, -2.4, 0.25, 0.25, 1.0),
            Box(-2.6, 2.0, 0.3, 0.3, 0.8)]
    walk = [(2.2, 0.0), (2.4, -1.6), (0.5, -1.0), (-1.0, 0.2), (-2.4, 0.4), (-1.0, 2.4), (1.0, 2.8), (2.6, 2.6)]
    door = [Box(1.6, (0.45 + 3.5) / 2, 0.05, (3.5 - 0.45) / 2, 2.0), Box(1.6, -(0.45 + 3.5) / 2, 0.05, (3.5 - 0.45) / 2, 2.0)]
    strap = np.array([[x, y, z] for x in np.arange(0.04, 0.11, 0.01) for y in (0.345, 0.355, 0.365)
                      for z in (0.37, 0.40, 0.42)])
    out = {
        "box_ahead": Scene("path", [Box(2.0 + 0.15, 0.0, 0.15, 0.15, 0.4)], [(0.0, 0.0), (3.0, 0.0)], secs=40),
        "table_end": Scene("path", [Box(2.0 + 0.40 + 0.25 + 0.4, 0.0, 0.4, 0.6, 0.75)], [(0.0, 0.0), (2.0, 0.0)], secs=50),
        "person_in": Scene("path", [], [(0.0, 0.0), (3.0, 0.0)], timeline=[(2.0, "in", person), (6.0, "out", person)],
                           secs=40),
        "around_box": Scene("around", [Box(1.8, 0.0, 0.2, 0.2, 0.5)] + _walls_y(1.4), ((3.6, 0.0, 0.0), (1.8, 0.0)),
                            secs=90),
        "doorway": Scene("around", door, ((3.0, 0.2, 0.0), None), start=(0.0, -0.9, 0.3), secs=90),
        "follow_room": Scene("follow", room, None, secs=45, walk=walk),
        "follow_planned": Scene("follow_planned", room, None, secs=45, walk=walk),
        # the 12-18 follow run (closest 0.64 m, bar 1.15): a walk straight away at the robot's pace, then a dead stop; the head's
        # detection DETECT_LAG old (the follow controller assumes SENSE_LAG 0.1)
        "follow_stop": Scene("follow", [], None, start=(-3.2, 0.0, 0.0), secs=24, walk=[(2.6, 0.0)], speed=0.28,
                             lead=1.4),
        "follow_stop_planned": Scene("follow_planned", [], None, start=(-3.2, 0.0, 0.0), secs=24, walk=[(2.6, 0.0)],
                                     speed=0.28, lead=1.4),
        # nav-follow2: the head's misses at the drive pitch (12-17), the LiDAR torso always there
        "follow_room_dropout": Scene("follow", room, None, secs=45, walk=walk, dropout=True),
        "follow_stop_dropout": Scene("follow", [], None, start=(-3.2, 0.0, 0.0), secs=24, walk=[(0.6, 0.0)], speed=0.5,
                                     lead=1.6, dropout=True),
        # nav-follow2: a box beside / on the way while the person walks round it (the turn guard)
        # (the box at the robot's left flank where it stops behind the person, who then turns left: an on-the-spot
        # turn swings the front-left corner into it; run() shifts the box along x by seed)
        "follow_box_side": Scene("follow", [Box(1.75, 0.58, 0.15, 0.15, 0.5)], None, secs=30, lead=1.6,
                                 walk=[(3.0, 0.0), (3.0, 2.0), (0.5, 2.2)], speed=0.3),
        "follow_box_side_planned": Scene("follow_planned", [Box(1.75, 0.58, 0.15, 0.15, 0.5)], None, secs=30, lead=1.6,
                                         walk=[(3.0, 0.0), (3.0, 2.0), (0.5, 2.2)], speed=0.3),
        # 12-17 run c (robot 1): a 0.3 m box 0.4 m ahead of the bumper, a bit off-centre; the person 2 m out behind it
        # walks away -- a person would step round the box at once
        "follow_box_front": Scene("follow", [Box(0.4 + 0.4 + 0.15, 0.10, 0.15, 0.15, 0.5)], None, secs=30, lead=2.0,
                                  walk=[(3.3, 0.2), (3.4, -1.6)], speed=0.5),
        "follow_box_front_planned": Scene("follow_planned", [Box(0.4 + 0.4 + 0.15, 0.10, 0.15, 0.15, 0.5)], None,
                                          secs=30, lead=2.0, walk=[(3.3, 0.2), (3.4, -1.6)], speed=0.5),
        # 12-17 gaze run: the person, ahead, turns and crosses back in toward the robot at ~1.2 m/s
        "follow_cross_in": Scene("follow", [], None, secs=16, lead=2.0, walk=[(2.8, 0.0), (1.2, -0.5), (-1.5, -1.4)],
                                 speed=1.2),
        # nav-follow2 backing (docs/research/nav_backing.md): give way -- they lead it 2 m, turn and walk back at it
        "follow_walk_in": Scene("follow", [], None, secs=26, lead=1.6, walk=[(3.6, 0.0), (0.8, 0.0)], speed=0.45),
        # ... and a 0.5 m box put down 0.45 m behind the base while it follows (the rear watch must hold the reverse)
        "follow_walk_in_box": Scene("follow", [], None, secs=26, lead=1.6, walk=[(3.6, 0.0), (0.8, 0.0)], speed=0.45,
                                    timeline=[(9.0, "behind", Box(0.0, 0.0, 0.15, 0.25, 0.5))]),
        # guided back the way it came: 3 m in, then walked back 2.5 m
        "follow_guided_back": Scene("follow", [], None, secs=40, lead=1.6, walk=[(4.6, 0.0), (1.2, 0.0)], speed=0.4),
        # boxed in (12-17 run d): it follows into a 0.95 m nook (a wall ahead, walls each side); the person steps out of
        # a gap in its left wall near the end and walks off back along the outside -- it can't turn in the nook: back out
        # along the trail, turn, follow
        "follow_dead_end": Scene("follow", [Box(3.05, 0.0, 0.05, 0.8, 1.0), Box(1.7, 0.525, 0.5, 0.05, 1.0),
                                            Box(2.95, 0.525, 0.1, 0.05, 1.0), Box(2.1, -0.525, 0.9, 0.05, 1.0)], None,
                                 secs=50, lead=1.6, walk=[(2.75, 0.0), (2.5, 0.0), (2.5, 1.4), (0.4, 1.4), (-0.8, 1.2)],
                                 speed=0.35),
        # 12-18 R1: something hanging on the robot's left (returns 1-4 cm outside the footprint's side, 0.37-0.42 m up,
        # riding with it) -- the turn guard refused 79 % of the turns; the person leads it round a corner
        "follow_strap": Scene("follow", [], None, secs=30, lead=1.8, walk=[(2.6, 0.0), (2.6, 1.8), (0.6, 2.2)], speed=0.4),
        "follow_box_ahead": Scene("follow", [Box(1.3, 0.0, 0.15, 0.25, 0.5)], None, secs=30, lead=2.2,
                                  walk=[(2.2, 0.0), (2.2, 1.4), (0.9, 1.7), (-0.6, 1.2)], speed=0.5),
        **doorway_scenes(),
    }
    out["follow_strap"].attached = strap
    # 12-18 run 140957 (user: "a weird dance... I want it to drive directly at me; completely empty space"): an empty
    # room, the person walks away, comes back toward it, walks round it
    out["follow_empty"] = Scene("follow", [], None, secs=40, lead=1.6, speed=0.5,
                                walk=[(3.2, 0.0), (1.6, 0.0), (1.6, 1.8), (-1.0, 1.8), (-1.0, -1.0), (1.5, -1.2)])
    out["person_behind_close"] = Scene("follow", [], None, secs=30, lead=1.6, speed=0.4,
                                       walk=[(1.0, 0.9), (-0.2, 1.0), (-1.0, 0.35)])
    out["person_behind_close"].head_fov = True  # (12-18 clear_r1b: they walked round to its left-rear at 0.8-1.5 m)
    return out


SEEN_P = ((1.2, 0.93), (1.6, 0.56), (2.0, 0.33), (math.inf, 0.90))  # 12-17 robot 1: head people per range (replay)
WALKER_MIN_GAP = 0.70  # m: a walker stops short of the robot (centre to centre: its 0.4 m front + a step)
HEAD_SEES = 1.2217 + 0.6  # rad off the base's heading the head can see a person (yaw limit + half its 70 deg view)
SEEN_BLOCK_S = 0.5  # s: the head's misses come in runs (a body at the view's edge stays there a while)


def head_seen_p(r: float) -> float:
    return next(p for hi, p in SEEN_P if r < hi)


class Walker:
    """A person walking `walk` at `speed`, waiting while the robot is more than 3 m behind; seen by the head always
    (the fake LiDAR doesn't see them: their legs aren't in the strip)."""

    def __init__(self, w: FakeWorld, walk, speed: float = 0.6, lag: float = 0.0, lead: float = 2.0):
        self.w, self.walk, self.speed, self.lag = w, list(walk), speed, lag
        x, y, th = w.true
        self.xy = (x + lead * math.cos(th), y + lead * math.sin(th))
        self.k, self.t = 0, None
        self.hist: List[Tuple[float, Tuple[float, float]]] = []

    def seen(self) -> Tuple[float, float]:
        """Where the head's detection puts them: `lag` s ago."""
        if not self.hist or self.lag <= 0:
            return self.xy
        want = self.hist[-1][0] - self.lag
        for t, xy in reversed(self.hist):
            if t <= want:
                return xy
        return self.hist[0][1]

    def advance(self, t: float) -> None:
        self.hist.append((t, self.xy))
        del self.hist[:-50]
        if self.t is None:
            self.t = t
            return
        dt, self.t = t - self.t, t
        if self.k >= len(self.walk) or math.dist(self.xy, self.w.true[:2]) > 3.0:
            return
        tx, ty = self.walk[self.k]
        d = math.dist(self.xy, (tx, ty))
        step = self.speed * dt
        rx, ry = self.w.true[:2]
        nx, ny = (tx, ty) if d <= step else (self.xy[0] + step * (tx - self.xy[0]) / d, self.xy[1] + step * (ty - self.xy[1]) / d)
        if math.dist((nx, ny), (rx, ry)) < WALKER_MIN_GAP and math.dist((nx, ny), (rx, ry)) < math.dist(self.xy, (rx, ry)):
            return  # (a person doesn't walk into the robot: they wait for it to give way)
        if d <= step:
            self.xy, self.k = (tx, ty), self.k + 1
        else:
            self.xy = (self.xy[0] + step * (tx - self.xy[0]) / d, self.xy[1] + step * (ty - self.xy[1]) / d)


def run(name: str, seed: int, speedup: float = SPEEDUP) -> Dict:
    from roplay.runtime.navigation import real_nav

    sc = scenes()[name]
    w = FakeWorld(speedup=speedup, start=sc.start, seed=seed)
    w.obstacles = list(sc.boxes)
    if getattr(sc, "attached", None) is not None:
        w.attached = sc.attached
    if name.startswith("follow_box_side"):  # (where the box sits along the robot's flank: -0.24 .. +0.24 m by seed)
        b = sc.boxes[0]
        w.obstacles = [Box(b.x + 0.12 * (seed % 5) - 0.24, b.y, b.hx, b.hy, b.h)]
    w.walls = FakeWorld._walls((0.0, 0.0, 0.0))  # (the room round the origin, wherever the base starts)
    side = sc.smart_side if sc.smart_side is not None else float(os.environ.get("SMOOTH_TWIN_SMART_SIDE") or 0.0)
    w.smart_side = side
    if sc.past_x is not None:  # (nav-doorway scenes: paths and goals in world coordinates -- the map at the origin)
        w.map_origin = (0.0, 0.0, 0.0)
    w.start()
    walker = None
    person = None
    if sc.kind.startswith("follow"):
        walker = Walker(w, sc.walk, sc.speed, DETECT_LAG, sc.lead)

        rng = np.random.default_rng(1000 + seed)
        blocks: Dict[int, float] = {}

        def detect(pose):
            # follow's frame is odometry (a Base): the world xy into it
            from roplay.runtime.navigation.fake_vendor import ODOM_ORIGIN
            from roplay.runtime.navigation.twin_hw import compose, inverse
            xy = walker.seen()
            q = compose(inverse(ODOM_ORIGIN), (xy[0], xy[1], 0.0))
            if getattr(sc, "head_fov", False):  # the head can't see behind: past its yaw limit + half its view
                x0, y0, th0 = w.true
                b = math.atan2(xy[1] - y0, xy[0] - x0) - th0
                b = math.atan2(math.sin(b), math.cos(b))
                n = rng.normal(0.0, 0.03, 2)
                clumps = [(q[0] + n[0], q[1] + n[1], 40, 1.5)]
                return ([(q[0], q[1])] if abs(b) < HEAD_SEES else []), clumps
            if not sc.dropout:
                return [(q[0], q[1])], []
            k = int(w.clock() / SEEN_BLOCK_S)
            if k not in blocks:
                blocks[k] = float(rng.random())
            r = math.dist(xy, w.true[:2])
            n = rng.normal(0.0, 0.03, 2)
            clumps = [(q[0] + n[0], q[1] + n[1], 40)] if r < 5.0 else []
            return ([(q[0], q[1])] if blocks[k] < head_seen_p(r) else []), clumps
        person = real_nav.TrackerSource(detect)
    if sc.kind == "follow_planned":
        os.environ["ROPLAY_NAV_REPLAN"] = "1"
    d, _, gate = fake_driver(world=w, person=person)
    cancel = threading.Event()
    clears: List[float] = []
    gaps: List[float] = []
    state = {"near_still": None, "done": False}
    t0 = w.clock()

    def monitor():
        ev = threading.Event()
        pending = list(sc.timeline)
        while not state["done"]:
            w.wait(ev, MON_DT)
            t = w.clock() - t0
            with w.lock:
                while pending and t >= pending[0][0]:
                    _, what, b = pending.pop(0)
                    if what == "behind":  # (dropped on the floor just behind the base: on its trail)
                        x, y, th = w.true
                        a = -(FOOTPRINT[1] + 0.45 + b.hx)
                        b.x, b.y = x + a * math.cos(th), y + a * math.sin(th)
                        w.obstacles.append(b)
                    elif what == "in":
                        x, y, th = w.true
                        a = FOOTPRINT[0] + 1.1 + b.hx
                        b.x, b.y = x + a * math.cos(th), y + a * math.sin(th)
                        w.obstacles.append(b)
                    elif b in w.obstacles:
                        w.obstacles.remove(b)
                clears.append(footprint_clear(w))
                spd = math.hypot(w.vx, w.vy)
                ahead = w.ahead((1.0, 0.0))
            if walker is not None:
                walker.advance(t)
                gaps.append(math.dist(walker.xy, w.true[:2]))
            if state["near_still"] is None and spd < 0.02 and ahead < NEAR_M and t > 1.0:
                state["near_still"] = t
            if t > sc.secs:
                cancel.set()
    w.trace = []
    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    wall0 = time.perf_counter()
    try:
        if sc.kind == "path":
            r = d.drive_path(sc.arg, cancel)
        elif sc.kind == "around":
            goal, blocker = sc.arg
            r = d.go_around(goal, cancel, blocker=blocker)
        else:
            r = d.follow(cancel)
    finally:
        state["done"] = True
        os.environ.pop("ROPLAY_NAV_REPLAN", None)
    t_end = w.clock() - t0
    trace = [row for row in w.trace if row[0] >= t0]
    trace = [(row[0] - t0,) + tuple(row[1:]) for row in trace]
    m = measure(trace, w, t_end, clears, state["near_still"], t_end)
    p0, p1 = sc.start, w.true
    if gaps:
        m["min_gap_person"] = round(min(gaps[20:] or gaps), 3)  # (truth; after the first 2 s: the start's own gap)
        m["end_gap_person"] = round(gaps[-1], 3)
    if walker is not None:
        x0, y0, th0 = w.true
        b = math.atan2(walker.xy[1] - y0, walker.xy[0] - x0) - th0
        m["end_bearing"] = round(abs(math.atan2(math.sin(b), math.cos(b))), 3)
    if walker is not None and d.ticks:
        from roplay.runtime.navigation.follow_replay import closest_robot_caused, state_share

        ticks = list(d.ticks)
        st = state_share([tk.get("state", "?") for tk in ticks])
        fol = [tk for tk in ticks if tk.get("state") == "following"]
        m["throttled"] = round(sum(1 for tk in fol if tk.get("desire", 0.0) - tk["cmd"][0] > 0.05) / max(1, len(fol)), 3)
        m["unnamed"] = sum(1 for tk in ticks if tk.get("desire", 0.0) - tk["cmd"][0] > 0.02 and not tk.get("held"))
        m.update(following=st.get("following", 0.0), holding=st.get("holding", 0.0),
                 searching=st.get("searching", 0.0) + st.get("lost", 0.0), closest_robot=closest_robot_caused(ticks))
        from roplay.runtime.navigation.nav_card import settle_gaps, tick_metrics  # (nav-overnight: the scorecard's)

        tm = tick_metrics(ticks)
        sg = settle_gaps(ticks)
        m.update(following_open=tm["following_open"], cmd_desire_open=tm["cmd_desire_open"], spin_open=tm["spin_open"],
                 swivels=tm["swivels"],
                 settle_gap=sg[-1] if sg else None)
    m["contact"] = int(m.get("min_clear") is not None and m["min_clear"] <= 0.0)
    if sc.past_x is not None:  # nav-doorway: through (the base's centre past the door / box / corridor)
        m["passed"] = int(w.true[0] > sc.past_x)
    sqz = [e for e in r.events if e.startswith("squeezes ")]
    if sqz:
        m["squeezes"] = int(sqz[-1].split()[1])
    m.update(scene=name, seed=seed, status=r.status, why=r.why[:120], t=round(t_end, 2),
             progress=round(math.dist(p0[:2], p1[:2]) / max(t_end, 1e-6), 3), wall_s=round(time.perf_counter() - wall0, 1),
             events=[e for e in r.events if "smooth" in e or "held" in e or "stall" in e][-6:])
    d.close()
    w.close()
    return m


KEYS = ("passed", "squeezes", "contact", "end_bearing", "reversed_m", "rev_max", "following", "following_open",
        "cmd_desire_open", "spin_open", "swivels", "settle_gap", "unnamed", "holding", "searching", "closest_robot", "min_gap_person", "end_gap_person", "cmd_wz_flips_s", "base_wz_flips_s", "base_vy_flips_s", "steer_revs_s", "steer_rad", "push_held_s", "dither_s",
        "jerk_rms", "verdict_s", "min_clear", "t", "progress")


def summarise(rows: List[Dict]) -> Dict:
    out = {}
    for name in dict.fromkeys(r["scene"] for r in rows):
        rs = [r for r in rows if r["scene"] == name]
        s = {"status": [r["status"] for r in rs]}
        for k in KEYS:
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                s[k] = round(float(min(v) if k in ("min_clear", "min_gap_person", "closest_robot") else
                                   sum(v) if k in ("contact", "passed") else np.mean(v)), 3)
        out[name] = s
    return out


def _star(j):
    return run(*j)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scenes", default="")
    a = ap.parse_args(argv)
    names = [s for s in a.scenes.split(",") if s] or list(scenes())
    jobs = [(n, s) for n in names for s in range(a.seeds)]
    with ProcessPoolExecutor(max_workers=min(a.workers, 3)) as ex:
        rows = list(ex.map(_star, jobs))
    summ = summarise(rows)
    smooth = os.environ.get("ROPLAY_NAV_SMOOTH", "1") != "0"
    print(f"smooth={'on' if smooth else 'off'}")
    for n, s in summ.items():
        print(f"{n:15s} " + " ".join(f"{k}={s.get(k)}" for k in ("status",) + KEYS))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"smooth": smooth, "summary": summ, "rows": rows}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
