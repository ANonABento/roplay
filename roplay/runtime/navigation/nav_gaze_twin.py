"""nav-gaze twin bench: the head while driving -- today's fixed drive pitch vs follow_head's yaw-only turn vs the gaze
scheduler (nav_gaze.py), the same scenes and seeds.

    python -m roplay.runtime.navigation.nav_gaze_twin --out results/nav_twin/nav_gaze.json [--seeds 6] [--workers 3]

**Scenes** (replan_twin's 2-D world and sensors: ray-cast LiDAR on the tall boxes and the people, the watch on LiDAR +
floor points, the person a disc walking waypoints on a leash):
- `room7`: follow-me round a furnished 7 x 7 m room (a table, a sofa, a tall shelf that hides people, an armchair),
  two laps with two stops, 2-3 low boxes (10-21 cm: under the LiDARs) near the person's route, where a robot cutting a
  corner meets them.
- `turn_box`: go_to along an L path (PathFollower, our velocity drive), a low box on the leg after the turn: it can be
  seen only once the base (or the head) looks round the corner.
- `enrol`: a standing start, the person 1.5-3 m out within +-20 deg, upright and crouched (robot 1's lower stance:
  camera 15 cm lower, its view 0.12 rad further down), one look.

**The head camera** is house_twin's (FK at the gaze pitch: 1.75 m, 24 deg down at pitch 0, 92 x 67 deg). A person is
**detectable** when their body from 0.15 m to 0.75 m over the floor is in the frame (people_seen's cut-off rule: the
LiDAR judges their top) and in line of sight; their **face** (1.6 m) is counted apart. The **floor watch** sees the low
boxes' outline points inside the camera's floor footprint and the floor watch's region, remembers them FLOOR_MEMORY_S
where the camera doesn't see now (the "seen" replace rule nav_gaze sets on the robot's FloorWatch).

**Measures**: person detectable / face in view (% of ticks), floor misses (ticks where a low box point is inside the
stopping zone -- the footprint's travel to contact <= the stopping distance at the speed -- and the watch doesn't
have it; the bar is 0), contacts, follow success / mean speed, the head's peak speed / acceleration and jerk (p99),
enrol success.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation import nav_gaze as ng
from roplay.runtime.navigation.base_limits import PED_RESUME, Limits
from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, FLOOR_MEMORY_S, FLOOR_REACH, FLOOR_SIDE
from roplay.runtime.navigation.follow import LOST, FollowController
from roplay.runtime.navigation.follow_head import FOLLOW_HEAD_VEL, HeadSlew
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.replan_twin import (DETECT_SIGMA, LIDAR_EVERY, Person, Scene, World, _seg_hits, _to_base,
                                                   box)
from roplay.runtime.navigation.twin_drive import DT, KinematicBase
from roplay.runtime.navigation.watch import STOP_MARGIN, ObstacleWatch, stopping_distance, travel_to_contact

MODES = ("fixed", "yaw", "gaze_periodic", "gaze")  # gaze: the intent policy (12-18); gaze_periodic: the 12-17 schedule
H = 3.5  # m: the room's half size
LIDAR_TORSO_RANGE = (0.5, 5.0)  # m: the Mid-360s' torso clumps (person_tracker.lidar_people)
CROUCH = (1.60, 0.12)  # camera height (m), extra pitch down (rad): robot 1's lower stance (12-16 person-view)
BODY = (0.15, 0.75)  # m: the part people_seen needs in the frame when the view cuts a person off at its top
FACE = 1.6  # m


def room7(rng: np.random.Generator, traj: Optional[np.ndarray] = None, block: bool = False) -> Scene:
    """The room; low boxes placed off the robot's own path (`traj`: its base_link trace in the same room without them,
    run_follow fixed) -- beside it (0.65-1.1 m from the centre line: in the floor watch's region, not in the way), or
    with `block` one right on it (the follow must stop short of it)."""
    walls = [box("w_s", -H - 0.1, H + 0.1, -H - 0.1, -H), box("w_n", -H - 0.1, H + 0.1, H, H + 0.1),
             box("w_w", -H - 0.1, -H, -H, H), box("w_e", H, H + 0.1, -H, H)]
    furn = [box("table", -0.6, 0.6, 2.5, 3.3, 0.75), box("sofa", -3.0, -1.0, -3.4, -2.6, 0.85),
            box("shelf", -3.4, -2.8, 0.8, 2.4, 1.8), box("armchair", 2.4, 3.2, -3.2, -2.4, 0.9)]
    lap = [(1.8, -1.0), (2.0, 1.6), (-0.5, 1.8), (-1.8, 0.0), (-1.6, -1.8), (0.8, -1.8)]
    route = [(-1.0, 0.0)] + lap + lap[1:] + [(0.0, 0.0)]
    lows = []
    if traj is not None and len(traj) > 40:
        want = 1 if block else int(rng.integers(2, 4))
        tries = 0
        while len(lows) < want and tries < 400:
            tries += 1
            i = int(rng.integers(40, len(traj) - 10))
            x, y, th = traj[i]
            off = 0.0 if block else rng.uniform(0.65, 1.1) * (1 if rng.random() < 0.5 else -1)
            ahead = 0.9 if block else 0.0
            cx, cy = x + ahead * math.cos(th) - off * math.sin(th), y + ahead * math.sin(th) + off * math.cos(th)
            hw = float(rng.uniform(0.10, 0.20))
            if abs(cx) > H - 0.4 or abs(cy) > H - 0.4 or math.dist((cx, cy), (-2.5, 0.0)) < 1.2:
                continue
            if any(math.dist((cx, cy), w) < 0.5 for w in route):
                continue
            if not block and float(np.min(np.hypot(traj[:, 0] - cx, traj[:, 1] - cy))) < 0.45 + hw + 0.05:
                continue
            lows.append(box(f"low{len(lows)}", cx - hw, cx + hw, cy - hw, cy + hw, float(rng.uniform(0.10, 0.21))))
    return Scene("room7_block" if block else "room7", walls + furn + lows, route, (-2.5, 0.0, 0.0),
                 pauses={3: 2.0, 9: 2.0}, limit_s=90.0 if block else 150.0)


_TRAJ: Dict[int, np.ndarray] = {}


def trajectory(seed: int) -> np.ndarray:
    """The robot's base_link trace following in the empty room (fixed head), for placing the boxes."""
    if seed not in _TRAJ:
        _TRAJ[seed] = np.asarray(run_follow("fixed", seed, boxes=None)["_trace"])
    return _TRAJ[seed]


class Cam:
    def __init__(self, z: float = ng.CAM_Z, off: float = 0.0):
        self.z, self.off = z, off

    def sees(self, world: World, pose: Pose, yaw: float, pitch: float, p: Tuple[float, float]) -> Tuple[bool, bool]:
        """(detectable, face in view)"""
        if any(_seg_hits(pose[:2], p, s) for s in world.occluders):
            return False, False
        body = all(ng.in_view(pose, yaw, pitch + self.off, (p[0], p[1], z), self.z) for z in BODY)
        return body, ng.in_view(pose, yaw, pitch + self.off, (p[0], p[1], FACE), self.z)


class FloorEmu:
    """The floor watch on the low boxes: what the camera sees now in the region + the memory where it doesn't."""

    def __init__(self, world: World, cam: Cam):
        self.w, self.cam = world, cam
        self.mem_pts = np.zeros((0, 2))
        self.mem_t = np.zeros(0)
        self.known = np.zeros(len(world.low_pts), bool)  # (index into low_pts: what the watch has now)

    def tick(self, t: float, pose: Pose, yaw: float, pitch: float) -> np.ndarray:
        """-> base-frame points the watch has now (now + memory)."""
        lp = self.w.low_pts
        if not len(lp):
            return np.zeros((0, 2))
        b = _to_base(lp, pose)
        region = (b[:, 0] > 0.0) & (b[:, 0] < FLOOR_REACH) & (np.abs(b[:, 1]) < FLOOR_SIDE)
        view = region & ng.view_floor_mask(b, yaw, pitch + self.cam.off, self.cam.z)
        # memory: forget where the camera sees now (the "seen" rule), age out, add what is seen
        if len(self.mem_pts):
            mb = _to_base(self.mem_pts, pose)
            mreg = (mb[:, 0] > 0.0) & (mb[:, 0] < FLOOR_REACH) & (np.abs(mb[:, 1]) < FLOOR_SIDE)
            seen_now = mreg & ng.view_floor_mask(mb, yaw, pitch + self.cam.off, self.cam.z)
            keep = ~seen_now & (t - self.mem_t <= FLOOR_MEMORY_S)
            self.mem_pts, self.mem_t = self.mem_pts[keep], self.mem_t[keep]
        if view.any():
            self.mem_pts = np.vstack([self.mem_pts, lp[view]])
            self.mem_t = np.r_[self.mem_t, np.full(int(view.sum()), t)]
        self.known = view.copy()
        if len(self.mem_pts):
            # (memory points are copies of low_pts: mark those indices known)
            key = {(round(x, 4), round(y, 4)) for x, y in self.mem_pts.tolist()}
            self.known |= np.array([(round(x, 4), round(y, 4)) in key for x, y in lp.tolist()])
        return b[self.known]


def _lidar_torso(world: World, pose: Pose, p) -> bool:
    d = math.dist(pose[:2], p)
    return LIDAR_TORSO_RANGE[0] <= d <= LIDAR_TORSO_RANGE[1] and not any(_seg_hits(pose[:2], p, s) for s in world.occluders)


class HeadLog:
    def __init__(self):
        self.yaw: List[float] = []
        self.pitch: List[float] = []

    def add(self, y: float, p: float) -> None:
        self.yaw.append(y)
        self.pitch.append(p)

    def stats(self) -> Dict:
        out = {}
        for k, q in (("yaw", self.yaw), ("pitch", self.pitch)):
            a = np.asarray(q)
            if len(a) < 4:
                continue
            v = np.diff(a) / DT
            acc = np.diff(v) / DT
            j = np.diff(acc) / DT
            out[k] = {"peak_vel": round(float(np.abs(v).max()), 3), "peak_acc": round(float(np.abs(acc).max()), 2),
                      "jerk_p99": round(float(np.quantile(np.abs(j), 0.99)), 1),
                      "travel_rad": round(float(np.abs(np.diff(a)).sum()), 2)}
        return out


def _miss(world: World, pose: Pose, v: float, known_mask: np.ndarray) -> int:
    """Low box points inside the stopping zone the watch doesn't have."""
    lp = world.low_pts
    if not len(lp) or v <= 0.0:
        return 0
    b = _to_base(lp, pose)
    near = np.abs(b[:, 0]) < 2.0
    if not near.any():
        return 0
    d = travel_to_contact(b[near], (1.0, 0.0))
    zone = d <= stopping_distance(v)
    return int((zone & ~known_mask[near]).sum())


# --- follow round the room ----------------------------------------------------------------------------------------------
def run_follow(mode: str, seed: int, boxes: Optional[str] = "side") -> Dict:
    rng = np.random.default_rng(seed)
    sc = room7(np.random.default_rng(seed + 500), trajectory(seed) if boxes else None, block=boxes == "block")
    speed = float(rng.uniform(0.8, 1.1))
    world = World(sc, np.random.default_rng(seed + 1000))
    lim = Limits.ceiling()
    base = KinematicBase(pose=sc.start, lim=lim)
    person = Person(sc.route, speed, sc.pauses)
    ctl = FollowController(lim)
    ctl.start(0.0, person.xy)
    fwd = ObstacleWatch(None, 0.0, tether=False)
    cam = Cam()
    floor = FloorEmu(world, cam)
    slew = HeadSlew(vel=FOLLOW_HEAD_VEL)
    sched = _sched(mode)
    hl = HeadLog()
    yaw, pitch = 0.0, DRIVE_HEAD_PITCH
    states: Dict[str, int] = {}
    hold_gaps: List[float] = []
    starts: List[float] = []  # s from the person starting to walk (after standing >= 1 s) to the base rolling
    p_prev, p_still_since, p_start_t = person.xy, 0.0, None
    # (the first tick one DT after the enrolment, as on the robot: follow.PersonTrack.update at the enrolment's own t
    # divides by its 1 ms floor and the track runs away -- replan_twin starts at t = 0 and has it)
    t, k = DT, 0
    det = face = ticks = misses = miss_ticks = contacts = 0
    in_contact, last_head, success_t, end = False, 0.0, None, None
    v_sum, moving_ticks, lid = 0.0, 0, np.zeros((0, 2))
    v_want = 0.0
    trace: List[Pose] = []
    while t < sc.limit_s:
        person.step(t, DT, base.pose[:2])
        if k % LIDAR_EVERY == 0:
            lid, _ = world.lidar(base.pose, [person.xy])
        fl = floor.tick(t, base.pose, yaw, pitch)
        if sched is not None:
            sched.floor.mark_view(t, base.pose, yaw, pitch + cam.off, cam.z)
        pts = np.vstack([lid, fl]) if len(fl) else lid
        d_ok, f_ok = cam.sees(world, base.pose, yaw, pitch, person.xy)
        ticks += 1
        det += d_ok
        face += f_ok
        seen = None
        if d_ok:
            last_head = t
            seen = (person.xy[0] + rng.normal(0, DETECT_SIGMA), person.xy[1] + rng.normal(0, DETECT_SIGMA))
        elif mode.startswith("gaze") and t - last_head <= 2.0 and _lidar_torso(world, base.pose, person.xy):
            seen = (person.xy[0] + rng.normal(0, 0.02), person.xy[1] + rng.normal(0, 0.02))
        cmd = ctl.step(t, DT, base.pose, seen)
        vx, w = cmd.v, cmd.w
        v_want = vx
        hit = fwd.update([], (1.0, 0.0), max(vx, 0.0), math.inf, pts) if vx > 0 else None
        if hit is not None:
            if hit.stop:
                vx = 0.0
            elif hit.distance is not None:
                vx = min(vx, lim.v_for_room(hit.distance - STOP_MARGIN))
        vx = max(-lim.vx, min(vx, lim.vx))
        if sched is not None and vx > 0:
            vx = min(vx, sched.speed_cap(t, base.pose, lim.vx, v_now=base.v))
        ctl.v = vx
        states[cmd.state] = states.get(cmd.state, 0) + 1
        walking = math.dist(person.xy, p_prev) > 1e-4
        if walking:
            if t - p_still_since >= 1.0 and p_start_t is None:
                p_start_t = t
            p_still_since = t
        elif cmd.state == "holding" and t - p_still_since > 2.0:
            hold_gaps.append(math.dist(base.pose[:2], person.xy))
        p_prev = person.xy
        if p_start_t is not None and base.v > 0.05:
            starts.append(t - p_start_t)
            p_start_t = None
        if mode == "fixed":
            yaw, pitch = 0.0, DRIVE_HEAD_PITCH
        elif mode == "yaw":
            yaw = slew.step(cmd.head_yaw, DT)
        else:
            tr = ctl.track
            pxy = tr.predict(t) if tr is not None else None
            pv = (tr.vx, tr.vy) if tr is not None else None
            out = sched.step(t, DT, ng.GazeIn(base.pose, base.v, v_want=v_want, w=base.w, person=pxy, person_v=pv, vmax=lim.vx,
                                              low=fl))
            yaw, pitch = out.yaw, out.pitch
        hl.add(yaw, pitch)
        mk = _miss(world, base.pose, max(base.v, vx), floor.known)
        misses += mk
        miss_ticks += mk > 0
        base.step(DT, vx, w)
        trace.append(base.pose)
        if base.v > 0.02:
            v_sum += base.v
            moving_ticks += 1
        clr = world.clearance(base.pose)
        if clr <= 0 and not in_contact:
            contacts += 1
        in_contact = clr <= 0
        gap = math.dist(base.pose[:2], person.xy)
        if person.done_t is not None and success_t is None and gap <= PED_RESUME + 0.3:
            success_t = t
        if cmd.state == LOST and abs(base.v) < 1e-6:
            end = "lost"
            break
        if success_t is not None and t - success_t > 1.0:
            break
        t += DT
        k += 1
    if boxes is None:
        return {"_trace": trace}
    out = {"scene": sc.name, "mode": mode, "seed": seed, "success": success_t is not None and contacts == 0,
           "end": end or ("arrived" if success_t is not None else "timeout"), "sim_s": round(t, 1),
           "detectable_pct": round(100.0 * det / max(ticks, 1), 1), "face_pct": round(100.0 * face / max(ticks, 1), 1),
           "floor_miss_ticks": miss_ticks, "contacts": contacts, "lows": len(world.low),
           "mean_speed": round(v_sum / max(moving_ticks, 1), 3), "travelled": round(base.travelled, 1),
           "head": hl.stats(), "states": {k: round(v / max(ticks, 1), 3) for k, v in states.items()},
           "hold_gap": round(float(np.median(hold_gaps)), 2) if hold_gaps else None,
           "start_s": [round(x, 2) for x in starts]}
    if sched is not None:
        st = sched.stats
        out["gaze"] = {"floor_looks": st.floor_looks, "turn_looks": st.turn_looks, "forced": st.forced,
                       "stale_ticks": st.stale_ticks, "by_mode": st.by_mode,
                       "floor_share": round(st.floor_ticks / max(st.ticks, 1), 3)}
    return out


def _sched(mode: str):
    if not mode.startswith("gaze"):
        return None
    return ng.GazeScheduler(yaw=0.0, pitch=DRIVE_HEAD_PITCH, policy=ng.PERIODIC if mode == "gaze_periodic" else ng.INTENT)


# --- go_to round a corner, a low box after it -------------------------------------------------------------------------
def run_turn(mode: str, seed: int) -> Dict:
    from roplay.runtime.navigation.path_follow import PathFollower

    rng = np.random.default_rng(seed)
    walls = room7(np.random.default_rng(seed + 500)).solids[:8]  # the room and its furniture
    lx = float(rng.uniform(0.9, 1.6))  # the box this far along the second leg
    turn_left = rng.random() < 0.5
    sgn = 1.0 if turn_left else -1.0
    corner = (1.0, 0.0)
    path = [(-2.5, 0.0), corner, (1.0, sgn * 3.0)]
    by = sgn * (lx + 0.4)
    bx = 1.0 + float(rng.uniform(-0.15, 0.15))
    hw = float(rng.uniform(0.10, 0.20))
    low = box("low", bx - hw, bx + hw, by - hw, by + hw, float(rng.uniform(0.10, 0.21)))
    # (the furniture's table sits on the second leg's side: take it out of this scene)
    solids = [s for s in walls if s.name not in ("table", "armchair")] + [low]
    sc = Scene("turn_box", solids, [(3.0, 3.0)], (-2.5, 0.0, 0.0), limit_s=60.0)
    world = World(sc, np.random.default_rng(seed + 1000))
    lim = Limits.ceiling()
    base = KinematicBase(pose=sc.start, lim=lim)
    fol = PathFollower(path, lim)
    fwd = ObstacleWatch(None, 0.0, tether=False)
    cam = Cam()
    floor = FloorEmu(world, cam)
    sched = _sched(mode)
    hl = HeadLog()
    yaw, pitch = 0.0, DRIVE_HEAD_PITCH
    t, k, lid = 0.0, 0, np.zeros((0, 2))
    misses = contacts = 0
    in_contact, held, status = False, None, "timeout"
    first_seen_t, turn_t, look_t = None, None, None
    room = math.inf
    while t < sc.limit_s:
        if k % LIDAR_EVERY == 0:
            lid, _ = world.lidar(base.pose, [])
        fl = floor.tick(t, base.pose, yaw, pitch)
        if sched is not None:
            sched.floor.mark_view(t, base.pose, yaw, pitch, cam.z)
        if first_seen_t is None and floor.known.any():
            first_seen_t = t
        pts = np.vstack([lid, fl]) if len(fl) else lid
        cmd = fol.step(base.pose, room)
        if cmd.done:
            status = "done"
            break
        vx, w = cmd.vx, cmd.wz
        v_want = vx
        hit = fwd.update([], (1.0, 0.0), max(vx, base.v), math.inf, pts) if vx > 0 else None
        room = hit.distance if hit is not None and hit.distance is not None else math.inf
        if hit is not None and hit.stop:
            vx = 0.0
            held = held if held is not None else t
            if t - held >= 3.0:
                status = "blocked"
                break
        elif vx > 0:
            held = None
        vx = min(vx, lim.vx, base.v + lim.accel * DT)
        if sched is not None and vx > 0:
            vx = min(vx, sched.speed_cap(t, base.pose, lim.vx, v_now=base.v))
        if mode.startswith("gaze"):
            ahead = ng.path_bearing(path, base.pose, max(1.0, base.v * ng.TURN_LEAD_S + 0.6))
            out = sched.step(t, DT, ng.GazeIn(base.pose, base.v, v_want=v_want, w=base.w, ahead=ahead, vmax=lim.vx, low=fl))
            yaw, pitch = out.yaw, out.pitch
            if look_t is None and yaw * sgn > 0.3:
                look_t = t
        hl.add(yaw, pitch)
        if turn_t is None and wrap(base.pose[2]) * sgn > 0.3:
            turn_t = t
        mk = _miss(world, base.pose, max(base.v, vx), floor.known)
        misses += mk > 0
        base.step(DT, vx, w)
        clr = world.clearance(base.pose)
        if clr <= 0 and not in_contact:
            contacts += 1
        in_contact = clr <= 0
        t += DT
        k += 1
    ok = contacts == 0 and status == "blocked"
    out = {"scene": "turn_box", "mode": mode, "seed": seed, "status": status, "pass": ok, "contacts": contacts,
           "floor_miss_ticks": misses, "sim_s": round(t, 1), "head": hl.stats(),
           "look_lead_s": None if look_t is None or turn_t is None else round(turn_t - look_t, 2)}
    return out


# --- enrol from a standing start --------------------------------------------------------------------------------------
def run_enrol(mode: str, seed: int) -> Dict:
    rng = np.random.default_rng(seed)
    d = float(rng.uniform(1.5, 3.0))
    b = float(rng.uniform(-0.35, 0.35))
    rows = {}
    for stance, cam in (("upright", Cam()), ("crouched", Cam(*CROUCH))):
        world = World(Scene("enrol", [], [(0, 0)], (0.0, 0.0, 0.0)), np.random.default_rng(seed))
        p = (d * math.cos(b), d * math.sin(b))
        yaw, pitch = 0.0, DRIVE_HEAD_PITCH
        if mode.startswith("gaze"):  # the look up before enrol (nav_gaze.GazeHead.look_for_person)
            hm = ng.HeadMotion(0.0, DRIVE_HEAD_PITCH)
            target = (0.0, ng.person_pitch(2.0, cam.z))
            for _ in range(80):
                yaw, pitch = hm.step(*target, DT)
        rows[stance] = cam.sees(world, (0.0, 0.0, 0.0), yaw, pitch, p)[0]
    return {"scene": "enrol", "mode": mode, "seed": seed, "dist": round(d, 2), "bearing": round(b, 2), **rows}


# --- the table ----------------------------------------------------------------------------------------------------------
def _job(j):
    kind, mode, seed = j
    if kind == "block":
        return run_follow(mode, seed, boxes="block")
    return {"follow": run_follow, "turn": run_turn, "enrol": run_enrol}[kind](mode, seed)


def summarise(rows: List[Dict]) -> Dict:
    out: Dict[str, Dict] = {}
    for m in MODES:
        f = [r for r in rows if r["scene"] == "room7" and r["mode"] == m]
        tb = [r for r in rows if r["scene"] == "turn_box" and r["mode"] == m]
        bl = [r for r in rows if r["scene"] == "room7_block" and r["mode"] == m]
        en = [r for r in rows if r["scene"] == "enrol" and r["mode"] == m]
        if not (f or tb or en):
            continue

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return round(float(np.mean(xs)), 3) if xs else None

        def head_max(rs, ax, key):
            xs = [r["head"].get(ax, {}).get(key) for r in rs]
            xs = [x for x in xs if x is not None]
            return round(max(xs), 3) if xs else None
        out[m] = {
            "follow_runs": len(f), "follow_success": sum(r["success"] for r in f),
            "detectable_pct": mean([r["detectable_pct"] for r in f]), "face_pct": mean([r["face_pct"] for r in f]),
            "follow_mean_speed": mean([r["mean_speed"] for r in f]),
            "floor_miss_ticks": sum(r["floor_miss_ticks"] for r in f + tb + bl),
            "contacts": sum(r["contacts"] for r in f + tb + bl),
            "follow_box_stopped": f"{sum(r['contacts'] == 0 and r['floor_miss_ticks'] == 0 for r in bl)}/{len(bl)}",
            "turn_box_pass": f"{sum(r['pass'] for r in tb)}/{len(tb)}",
            "look_lead_s": mean([r["look_lead_s"] for r in tb]),
            "enrol_upright": f"{sum(r['upright'] for r in en)}/{len(en)}",
            "enrol_crouched": f"{sum(r['crouched'] for r in en)}/{len(en)}",
            "head_peak_vel": max([x for x in (head_max(f + tb, "yaw", "peak_vel"), head_max(f + tb, "pitch", "peak_vel"))
                                  if x is not None] or [0.0]),
            "head_peak_acc": max([x for x in (head_max(f + tb, "yaw", "peak_acc"), head_max(f + tb, "pitch", "peak_acc"))
                                  if x is not None] or [0.0]),
            "head_jerk_p99": max([x for x in (head_max(f + tb, "yaw", "jerk_p99"), head_max(f + tb, "pitch", "jerk_p99"))
                                  if x is not None] or [0.0]),
        }
        def share(rs, k):
            return mean([r["states"].get(k, 0.0) * 100.0 for r in rs])
        out[m]["following_pct"] = share(f, "following")
        out[m]["holding_pct"] = share(f, "holding")
        out[m]["searching_pct"] = share(f, "searching")
        out[m]["hold_gap_m"] = mean([r["hold_gap"] for r in f])
        st_ = sorted(x for r in f for x in r["start_s"])
        out[m]["start_s_median"] = round(st_[len(st_) // 2], 2) if st_ else None
        out[m]["start_s_p90"] = round(st_[int(0.9 * (len(st_) - 1))], 2) if st_ else None
        g = [r.get("gaze") for r in f if r.get("gaze")]
        if g:
            out[m]["floor_looks_per_run"] = mean([x["floor_looks"] for x in g])
            out[m]["stale_s_per_run"] = mean([x["stale_ticks"] * DT for x in g])
            out[m]["head_down_pct"] = mean([x["floor_share"] * 100.0 for x in g])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--enrol", type=int, default=40)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    modes = a.modes.split(",")
    jobs = [(kind, m, s) for kind in ("follow", "block", "turn") for m in modes for s in range(a.seeds)]
    jobs += [("enrol", m, s) for m in modes for s in range(a.enrol)]
    t0 = time.perf_counter()
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=min(3, a.workers)) as ex:
            rows = list(ex.map(_job, jobs))
    else:
        rows = [_job(j) for j in jobs]
    summ = summarise(rows)
    print(json.dumps(summ, indent=1))
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows, "wall_s": round(time.perf_counter() - t0, 1)},
                                          indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
