"""Follow-me shadow replay (nav-overnight 12-18): a recorded robot follow run (nav_robot.py follow -> summary.json
`ticks`, plus the watch recording made alongside it: head depth + both LiDARs) run through **today's whole follow loop**
-- `RealNavDriver._follow_smart` itself, not a copy: the person detection and tracker, FollowController, the LiDAR watch
with the floor watch on the recorded head depth, the hold gap / taper / stall, the turn guard with its SelfMask, the
go-around / backing rules and, with ROPLAY_NAV_GAZE=1 (as on the robot), the gaze head's start gate and floor-freshness
speed cap.

    rows = shadow(nav_dir, rec_dir)          # the replayed ticks (the robot's tick format + `cable`, `reach_ok`)

**Open loop in the pose, closed in the code.** The base's pose is the logged one (the robot moved as it did); the loop
runs on a virtual clock (one TWIST_DT per tick, in the main thread: deterministic), each tick seeing the recording's
newest head frame / LiDAR sweeps at that moment (follow_replay.align's clock offset). What the loop commands goes
nowhere: the replayed `cmd` is what today's code would have sent at those poses, its holds are what today's code would
have held for, from what the sensors really saw. Not judged here: anything that needs the base to respond (the gap the
robot keeps, a give-way's settle, contacts) -- the twins (smooth_twin, room1_twin, replan_twin) judge those.

**The gaze head** is simulated (its own scheduler output drives a model head; the floor cells it marks come from the
camera model at the recorded crouch -- the robot's real head followed the policy of that day, so its recorded views
can't stand in for today's policy's): the start gate and the stale-floor creep are today's.

Per tick extras: `cable` (a turn hold whose swept hits all lie on the robot's skin -- within SKIN_M of the footprint
-- or at its back within CABLE_SKIN: the trailing tether / the strap at its left -- the user 12-18: don't chase it, count it apart), `reach_ok` (the straight line to the person is
clear in the recorded LiDAR: the "reachable" of the scorecard's open-space share), `lidar_ahead` (the LiDAR-only strip
distance, to tell a floor-watch hold from a LiDAR one).
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.follow_replay import Recording, align, load_ticks

CABLE_SKIN = 0.30  # m behind the footprint's back edge where a turn hold's hits count as the trailing cable
SKIN_M = 0.08  # m outside the footprint's outline: a return there in every sweep rides with the robot (the cable / strap)
CABLE_SIDE = 0.45  # m |y| at most for a cable hit (it trails off the back, near the middle / the tether box)
REACH_CLEAR = 0.6  # m short of the person's front where the line to them must be clear to count as reachable
PERSON_BODY = 0.45  # m round the person's track where LiDAR points are their own body (not in the way)


class VClock:
    """The replay's time: advanced only by the replay's own thread (`wait`); other threads (the TwistLink watchdog)
    get a short real wait."""

    def __init__(self, t: float = 0.0, steps: Optional[Sequence[float]] = None):
        self.t = t
        self.main = threading.get_ident()
        self.on_wait: List[Callable[[], None]] = []
        self.steps = np.asarray(steps if steps is not None else [], float)  # the robot's own tick times: each wait
        #   goes on to the next one (the robot's loop ran at ~12 Hz on 12-18, not TWIST_DT's 20)

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s

    def wait(self, ev: threading.Event, s: float) -> bool:
        if threading.get_ident() != self.main:
            return ev.wait(0.005)
        for f in list(self.on_wait):
            f()
        k = int(np.searchsorted(self.steps, self.t + 1e-6, side="right"))
        nxt = float(self.steps[k]) if k < len(self.steps) else math.inf
        self.t = nxt if nxt - self.t <= 0.5 else self.t + s
        return ev.is_set()


class _Stub:
    """The vendor: every call accepted, nothing moves."""

    def __getattr__(self, name):
        return lambda *a, **k: None


class _Base:
    def __init__(self, pose: Callable[[], Tuple[float, float, float]]):
        self.pose = pose


def _series(ticks):
    T = np.array([tk["t"] for tk in ticks], float)
    W = np.array([tk["wall"] for tk in ticks], float)
    P = np.array([tk.get("pose") or tk.get("odom") for tk in ticks], float)
    T, i = np.unique(T, return_index=True)
    W, P = W[i], P[i]
    P[:, 2] = np.unwrap(P[:, 2])
    return T, W, P


def _inv_mount(profile, name):
    from roplay.perception.lidar import mount_transform

    T = mount_transform(profile, name)
    return T[:3, :3], T[:3, 3]


def shadow(nav_dir: str, rec_dir: str, offset: Optional[float] = None, gaze: Optional[bool] = None,
           log: Callable[[str], None] = lambda s: None, ticks: Optional[List[Dict[str, Any]]] = None,
           rec: Optional[Recording] = None) -> Dict[str, Any]:
    """Replay one run through today's `_follow_smart` (module doc). -> {"ticks": the replayed rows, "offset",
    "events", "status", "why", "gaze": the gaze summary or None}. `gaze` None: $ROPLAY_NAV_GAZE (the robot's setting)."""
    from roplay.embodiment.profile import load_profile
    from roplay.perception.eyes.scene import HeadFrames
    from roplay.robot.interface import LidarScan
    from roplay.runtime.navigation import floor_watch as fw
    from roplay.runtime.navigation import nav_gaze, turn_guard
    from roplay.runtime.navigation.fake_vendor import FakeGate
    from roplay.runtime.navigation.real_nav import (TWIST_DT, RealNavDriver, TrackerSource, base_link_z,
                                                    detect_people)
    from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS, travel_to_contact

    ticks = ticks if ticks is not None else load_ticks(nav_dir)
    if not ticks:
        return {"ticks": [], "offset": None, "events": [], "status": "no ticks", "why": "", "gaze": None}
    rec = rec or Recording(rec_dir)
    off = align(ticks, rec) if offset is None else offset
    T, W, P = _series(ticks)
    t_end = float(T[-1])
    profile = load_profile("agibot_g2_omnipicker")
    base_z = base_link_z(profile)
    mounts = {s: _inv_mount(profile, s) for s in ("lidar_front", "lidar_rear") if s in rec.idx}
    clock = VClock(0.0, T)

    def rt() -> float:  # recording time now
        return float(np.interp(clock.t, T, W)) - off

    def pose_now() -> Tuple[float, float, float]:
        t = min(max(clock.t, T[0]), T[-1])
        return (float(np.interp(t, T, P[:, 0])), float(np.interp(t, T, P[:, 1])),
                math.atan2(math.sin(np.interp(t, T, P[:, 2])), math.cos(np.interp(t, T, P[:, 2]))))

    scan_cache: Dict[Tuple[str, int], Any] = {}

    def lidar_base(r: float) -> List[np.ndarray]:
        out = []
        for s in mounts:
            i = rec.latest(s, r)
            if i >= 0:
                out.append(rec.load(s, i)[0])
        return out

    def scans() -> List[Any]:
        r = rt()
        out = []
        for s, (R, tr) in mounts.items():
            i = rec.latest(s, r)
            if i < 0:
                continue
            k = (s, i)
            if k not in scan_cache:
                if len(scan_cache) > 8:
                    scan_cache.pop(next(iter(scan_cache)))
                pb = rec.load(s, i)[0]
                scan_cache[k] = LidarScan(s, float(rec.idx[s]["stamp"][i]), ((pb - tr) @ R).astype(np.float32))
            out.append(scan_cache[k])
        return out

    head_last = {"i": -1}

    def head_frame(new_only: bool):
        r = rt()
        i = rec.latest("head_depth", r)
        if i < 0 or (new_only and i == head_last["i"]):
            return None
        depth, joints = rec.load("head_depth", i)
        if new_only:
            head_last["i"] = i
        return HeadFrames(None, [depth], joints)

    def detect(pose):
        return detect_people(head_frame(True), lidar_base(rt()), pose, base_z)

    person = TrackerSource(detect, head=None, sleep=lambda s: clock.advance(s), clock=clock)
    gate = FakeGate()
    d = RealNavDriver(_Stub(), gate, base=_Base(pose_now), scans=scans, profile=profile, base_z=base_z, person=person,
                      clock=clock, wait=clock.wait, log=lambda s: None, start=False)
    # the base did what we sent (the stall watch's speed): the logged speed would read every start our code makes where
    # the old code held as "the vendor holds us" -- a vendor hold can't be judged open loop (the twins do)
    d.poses.speed = lambda: abs(d.v_now)
    d._end_remote = lambda: None
    d.mode = "smart"
    if fw.floor_on():
        d.guard.floor = fw.FloorWatch(fw.robot_source(lambda: head_frame(False), clock, worker=False), odom=pose_now,
                                      clock=clock)
    gh = None
    if nav_gaze.enabled() if gaze is None else gaze:
        joints0 = rec.load("head_depth", 0)[1] if len(rec.idx["head_depth"]["arrival"]) else {}
        cam = nav_gaze.cam_from_joints(joints0) or nav_gaze.UPRIGHT
        head = {"q": [float(joints0.get(j, 0.0)) for j in nav_gaze.HEAD_JOINTS] or [0.0, 0.0, 0.35]}

        class _Gaze(nav_gaze.GazeHead):
            def _feed_floor(self, now, pose):  # the simulated head's view (module doc)
                if self.sched is not None:
                    self.fresh.mark_view(now, pose, self.sched.head.yaw.p,
                                         self.sched.head.pitch.p + cam.pitch0 - nav_gaze.CAM_PITCH0, cam.z)

        def send(yaw, roll, pitch, dt):
            head["q"] = [yaw, roll, pitch]
            return 0

        gh = _Gaze(d, send, lambda: head["q"], gate, None, say_log=lambda s: None, clock=clock)
        gh.cam = cam
        d.speed_cap = gh.speed_cap
        if d.guard.floor is not None:
            d.guard.floor.replace_seen = True
        d.gaze = gh
        from roplay.runtime.navigation import seen_sweep

        # nav-lowbox (ROPLAY_NAV_SEEN_SWEEP=1, as nav_gaze.attach on the robot): its evidence comes from the recorded
        # frames (the head looked where it looked that day: a glance asked for here can't add a frame -- open loop)
        seen_sweep.attach(d, gh)
        nav_gaze.wire_person(d)
        person.before_enrol = None  # (the robot looked up before enrolling: the recording shows what it saw then)
        clock.on_wait.append(lambda: gh.tick())

    # per-tick extras: the turn guard's verdict and hits (cable?), the line to the person, the LiDAR-only distance
    extra: Dict[str, Any] = {}
    turn_ok = d._turn_ok

    def _turn_ok(tick, vx, w, pose=None):
        ok = turn_ok(tick, vx, w, pose)
        extra["cable"] = None
        if not ok and d._turn_pts is not None:
            hits = turn_guard.sweep_hit_points(d._turn_pts, vx, w)
            if len(hits):
                f, b, sd = FOOTPRINT
                behind = (hits[:, 0] < -b + 0.05) & (hits[:, 0] > -b - CABLE_SKIN) & (np.abs(hits[:, 1]) < CABLE_SIDE)
                # on the skin: within SKIN_M outside the footprint's outline (12-18 R1 / clear_r1b: a return at base
                # (0.0, 0.34-0.36) riding with the robot -- the hanging cable / strap at its left)
                dx = np.maximum(np.maximum(hits[:, 0] - f, -b - hits[:, 0]), 0.0)
                dy = np.maximum(np.abs(hits[:, 1]) - sd, 0.0)
                skin = np.hypot(dx, dy) <= SKIN_M
                extra["cable"] = bool(np.all(behind | skin))
        return ok
    d._turn_ok = _turn_ok

    tick_fn = d._tick

    def _tick(t, p, cmd, **kw):
        row_extra = {}
        if p is not None and d._person_xy is not None:
            per = d._person_xy
            c, s_ = math.cos(p[2]), math.sin(p[2])
            dx, dy = per[0] - p[0], per[1] - p[1]
            bx, by = c * dx + s_ * dy, -s_ * dx + c * dy
            gap = math.hypot(bx, by)
            pts = d.guard.watch.obstacles(scans() or [])
            if len(pts):
                pts = pts[np.hypot(pts[:, 0] - bx, pts[:, 1] - by) > PERSON_BODY]
            dist = math.inf
            if len(pts) and gap > 1e-6:
                tt = travel_to_contact(pts, (bx / gap, by / gap))
                tt = tt[np.isfinite(tt)]
                if len(tt) >= MIN_POINTS:
                    dist = float(np.partition(tt, MIN_POINTS - 1)[MIN_POINTS - 1])
            row_extra["reach_ok"] = bool(dist >= gap - FOOTPRINT[0] - REACH_CLEAR)
            if len(pts):
                tf = travel_to_contact(pts, (1.0, 0.0))
                tf = tf[np.isfinite(tf)]
                row_extra["lidar_ahead"] = round(float(np.partition(tf, MIN_POINTS - 1)[MIN_POINTS - 1]), 3) \
                    if len(tf) >= MIN_POINTS else None
        if extra.get("cable") is not None and kw.get("held") == "turn":
            row_extra["cable"] = extra["cable"]
        extra["cable"] = None
        tick_fn(t, p, cmd, **kw, **row_extra)
    d._tick = _tick

    cancel = threading.Event()
    clock.on_wait.insert(0, lambda: cancel.set() if clock.t >= t_end else None)
    res = d._follow_smart(cancel)
    rows = list(d.ticks)
    for r in rows:
        r["wall"] = round(float(np.interp(r["t"], T, W)), 3)  # (the recording's wall time, not the replay's)
    log(f"shadow {os.path.basename(nav_dir)}: {len(rows)} ticks, {res.status} ({res.why})")
    gz = None
    if gh is not None:
        gz = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in gh.summary().items()}
    return {"ticks": rows, "offset": off, "events": list(res.events), "status": res.status, "why": res.why, "gaze": gz}


__all__ = ["VClock", "shadow"]
