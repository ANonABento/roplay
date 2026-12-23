"""People for the nav sim bench that look like people to the sensors (sim2-realism, 12-22): an articulated body -- a
torso, a head, two legs that swing on a gait cycle, two arms -- in a few body sizes, some with a coat or a bag, seen by
the LiDAR ray casts and the head depth render alike; and follow's person source run on the robot's own eyes.

    people = People(house, seed)          # replaces the scenario's person boxes (simbench_rooms.person_solids) in the
    sim = BenchSim(house, ..., extra_xml=people.xml); people.bind(sim)            # house's truth with body parts
    people.pose(sim, "walker", x, y)       # heading from the motion (or given), gait phase from the distance walked
    feed = RobotEyesFeed(rig)              # follow's detect on rendered head depth + the LiDAR sweeps (Knobs.person_eyes)

**The body** is the twin person's (roplay.rally.human.body_segments: capsules between the joints; the gait of
roplay.social.twin_walker: Drillis & Contini segment fractions, Winter's stride and swings -- PUBLISHED). Sizes (GUESS
spread round PUBLISHED adult statures ~1.55-1.90 m): BODIES. A coat (a wide capsule from the shoulders to the knees)
and a bag (a box-like capsule at one hip) are drawn per person (COAT_P, BAG_P). In the MuJoCo model each segment is a
static capsule (or sphere) geom moved each step; in the truth (the monitor's clearance and contacts) each is a box
round its capsule (`Solid`, render False), so the truth is a little fatter than what the sensors see (<= 1 radius at
a slanted limb's ends).

**The gait**: phase += 2 pi x distance / stride (stride STRIDE_M x height / 1.75); the swing fades in over GAIT_RAMP_S
when walking starts and out when the person stands (legs together). The heading follows the motion, turning at most
TURN_RATE; a person standing keeps their heading unless told (`pose(..., heading=)`).

**RobotEyesFeed** (Knobs.person_eyes = "robot"): the bench's default follow source is the truth plus the robot's
measured miss rates (simbench_world.PersonFeed). This one runs the robot's detect (real_nav_person.detect_people:
table_eyes.people_seen's depth-clump height rule on a head depth frame rendered where the bench head looks, with the
measured depth noise, + person_tracker.lidar_people on both LiDAR sweeps) -- so a coat, a bag, a child, legs mid-stride
or a person half out of view do to follow what they do on the robot. The camera is placed by the robot's own FK
(perception.camera.depth_reading at the crouch + carry joints and the bench head's yaw / pitch), so the lift is exact
up to the principal point (MuJoCo's camera is centred; the profile's cx / cy are a few px off: < 1 deg).
"""

from __future__ import annotations

import math
import threading
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.house_twin import House, Solid

STRIDE_M = 1.4  # m per stride at 1.75 m (twin_walker.STRIDE_M, Winter)
GAIT_RAMP_S = 0.4  # s for the swing to fade in / out (GUESS)
TURN_RATE = 3.0  # rad/s a walking person turns at most (GUESS: a brisk turn on the spot ~0.5 s for 90 deg)
WALK_V = 0.15  # m/s: moving faster than this is walking (the swing on)
COAT_P, BAG_P = 0.3, 0.25  # chance a person wears a coat / carries a bag (GUESS)
COAT_R = 0.17  # m, the coat's capsule radius (a winter coat ~0.45-0.5 m across the hips: GUESS)
BAG = (0.16, 0.06, 0.20)  # m, a shoulder bag at the hip: half length along the walk, half width, half height (GUESS)
PERSON_RGBA = (0.25, 0.30, 0.55, 1.0)


@dataclass(frozen=True)
class Body:
    """One person's build: stature, a girth scale for the torso and limbs, coat, bag (left or right hip)."""
    height: float
    girth: float = 1.0
    coat: bool = False
    bag: str = ""  # "l" / "r" / ""


BODIES: Tuple[Tuple[float, float], ...] = ((1.55, 0.9), (1.68, 1.0), (1.78, 1.05), (1.90, 1.15))  # (height, girth)


def body_for(name: str, seed: int) -> Body:
    """The build of a person (deterministic by scene seed and name)."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    h, g = BODIES[int(rng.integers(len(BODIES)))]
    coat = bool(rng.random() < COAT_P)
    bag = str(rng.choice(["l", "r"])) if rng.random() < BAG_P else ""
    return Body(h, g, coat, bag)


def segments(body: Body, x: float, y: float, heading: float, phase: float, amount: float
             ) -> List[Tuple[str, str, np.ndarray, np.ndarray, float]]:
    """The body's capsules at a floor spot, heading, gait phase and swing amount: [(name, kind, a, b, radius)] (kind
    "capsule" a -> b, or "sphere" at a), world frame, z over the floor."""
    from roplay.rally.human import body_segments
    from roplay.social import twin_walker as tw

    P = tw._gait(tw._stand_local(body.height), phase, amount, body.height) if amount > 1e-3 else \
        tw._stand_local(body.height)
    P = tw._to_world(P, (x, y), heading)
    k = body.height / tw.HEIGHT
    out = []
    for name, kind, a, b, r, _c in body_segments(P, racket=False):
        rr = r * k * (body.girth if name.startswith(("torso", "shoulders")) else 1.0)
        out.append((name, kind, a, b, rr))
    c, s = math.cos(heading), math.sin(heading)
    if body.coat:
        sh = 0.5 * (P[_j("l_sho")] + P[_j("r_sho")])
        kn = 0.5 * (P[_j("l_knee")] + P[_j("r_knee")])
        out.append(("coat", "capsule", sh - [0.0, 0.0, COAT_R], kn + [0.0, 0.0, 0.05], COAT_R * body.girth))
    if body.bag:
        side = 1.0 if body.bag == "l" else -1.0
        hip = P[_j(f"{body.bag}_hip")]
        cx, cy = hip[0] - s * side * 0.12, hip[1] + c * side * 0.12
        a = np.array([cx - c * (BAG[0] - BAG[1]), cy - s * (BAG[0] - BAG[1]), hip[2]])
        b = np.array([cx + c * (BAG[0] - BAG[1]), cy + s * (BAG[0] - BAG[1]), hip[2]])
        out.append(("bag", "capsule", a, b, BAG[1] + 0.04))
    return out


def _j(name: str) -> int:
    from roplay.rally.human import J

    return J[name]


def _quat_z_to(v: np.ndarray) -> np.ndarray:
    """wxyz turning +z onto v."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    v = v / n
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(z, v)
    s = np.linalg.norm(ax)
    if s < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]) if v[2] > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    ang = math.atan2(s, float(z @ v))
    ax /= s
    return np.r_[math.cos(ang / 2), ax * math.sin(ang / 2)]


def _box_round(name: str, group: str, a: np.ndarray, b: np.ndarray, r: float, kind: str) -> Solid:
    """The truth box round one capsule (or sphere): turned to the capsule's floor direction."""
    if kind == "sphere":
        return Solid(name, float(a[0]), float(a[1]), r, r, float(a[2] - r), float(a[2] + r), 0.0, kind="person",
                     group=group, render=False)
    d = b - a
    L = math.hypot(d[0], d[1])
    yaw = math.atan2(d[1], d[0]) if L > 1e-6 else 0.0
    m = 0.5 * (a + b)
    return Solid(name, float(m[0]), float(m[1]), L / 2 + r, r, float(min(a[2], b[2]) - r), float(max(a[2], b[2]) + r),
                 yaw, kind="person", group=group, render=False)


@dataclass
class _State:
    body: Body
    xy: Tuple[float, float]
    heading: float
    phase: float = 0.0
    amount: float = 0.0
    t: Optional[float] = None
    names: Tuple[str, ...] = ()
    kinds: Tuple[str, ...] = ()


class People:
    """The articulated people of one scene (module doc). Built from the house's person groups (Solid kind "person"),
    it replaces their boxes in `house.solids` with body-part Solids (render False) and offers the capsule geoms as
    MJCF (`xml`) for the sim's model."""

    def __init__(self, house: House, seed: int = 0, bodies: Optional[Dict[str, Body]] = None):
        self.house, self.seed = house, seed
        self.lock = threading.Lock()
        groups: Dict[str, List[Solid]] = {}
        for s in house.solids:
            if s.kind == "person":
                groups.setdefault(s.group, []).append(s)
        self.state: Dict[str, _State] = {}
        self.parts: Dict[str, List[Solid]] = {}
        rng = np.random.default_rng([seed, 77])
        xml: List[str] = []
        for g, ss in groups.items():
            if any(not getattr(s, "render", True) for s in ss):  # (already articulated: this house was seen before)
                self.parts[g] = ss
                body = (bodies or {}).get(g) or body_for(g, seed)
                cx, cy = float(np.mean([s.x for s in ss])), float(np.mean([s.y for s in ss]))
                self.state[g] = _State(body, (cx, cy), 0.0)
            else:
                cx, cy = float(np.mean([s.x for s in ss])), float(np.mean([s.y for s in ss]))
                body = (bodies or {}).get(g) or body_for(g, seed)
                self.state[g] = _State(body, (cx, cy), float(rng.uniform(-math.pi, math.pi)))
                house.solids[:] = [s for s in house.solids if not (s.kind == "person" and s.group == g)]
                st = self.state[g]
                segs = segments(body, cx, cy, st.heading, 0.0, 0.0)
                self.parts[g] = [_box_round(f"{g}:{n}", g, a, b, r, k) for n, k, a, b, r in segs]
                house.solids.extend(self.parts[g])
            st = self.state[g]
            segs = segments(st.body, st.xy[0], st.xy[1], st.heading, 0.0, 0.0)
            st.names, st.kinds = tuple(s[0] for s in segs), tuple(s[1] for s in segs)
            for n, k, a, b, r in segs:
                half = max(0.5 * float(np.linalg.norm(b - a)), 1e-3)
                size = f"{r}" if k == "sphere" else f"{r} {half}"
                q = _quat_z_to(b - a)
                m = 0.5 * (a + b)
                xml.append(f'<geom name="pp:{g}:{n}" type="{k}" size="{size}" pos="{m[0]} {m[1]} {m[2]}" '
                           f'quat="{q[0]} {q[1]} {q[2]} {q[3]}" rgba="{" ".join(map(str, PERSON_RGBA))}"/>')
        self.xml = "\n    ".join(xml)
        self.gid: Dict[str, List[int]] = {}

    def bind(self, sim) -> None:
        """The sim's geom ids of every part (after the model was built with `xml`)."""
        for g, st in self.state.items():
            self.gid[g] = [sim.mj.mj_name2id(sim.m, sim.mj.mjtObj.mjOBJ_GEOM, f"pp:{g}:{n}") for n in st.names]

    def body(self, group: str) -> Body:
        return self.state[group].body

    def pose(self, sim, group: str, x: float, y: float, heading: Optional[float] = None, t: Optional[float] = None
             ) -> None:
        """Put a person's body centre at (x, y): heading from the motion unless given (turning at most TURN_RATE),
        the gait phase from the distance moved; the sim's geoms and the house's truth parts both. `t`: sim time (for
        the swing's ramp and the turn rate); None: one step of GAIT_RAMP_S."""
        st = self.state[group]
        dx, dy = x - st.xy[0], y - st.xy[1]
        dist = math.hypot(dx, dy)
        dt = GAIT_RAMP_S if (t is None or st.t is None) else max(1e-3, t - st.t)
        st.t = t
        if dist > 2.0:  # (a jump: parked, or placed for a task -- no walk in between)
            st.amount, st.phase = 0.0, 0.0
            if heading is not None:
                st.heading = heading
        else:
            want = heading if heading is not None else (math.atan2(dy, dx) if dist / dt > WALK_V * 0.5 else st.heading)
            turn = math.atan2(math.sin(want - st.heading), math.cos(want - st.heading))
            lim = TURN_RATE * dt if heading is None else math.inf
            st.heading += max(-lim, min(lim, turn))
            walking = dist / dt > WALK_V
            st.amount = min(1.0, st.amount + dt / GAIT_RAMP_S) if walking else max(0.0, st.amount - dt / GAIT_RAMP_S)
            st.phase += 2 * math.pi * dist / (STRIDE_M * st.body.height / 1.75)
        st.xy = (x, y)
        segs = segments(st.body, x, y, st.heading, st.phase, st.amount)
        with sim.lock:
            for gi, sol, (n, k, a, b, r) in zip(self.gid[group], self.parts[group], segs):
                m = 0.5 * (a + b)
                sim.m.geom_pos[gi] = m
                if k != "sphere":
                    sim.m.geom_quat[gi] = _quat_z_to(b - a)
                nb = _box_round(sol.name, group, a, b, r, k)
                sol.x, sol.y, sol.hx, sol.hy, sol.z0, sol.z1, sol.yaw = nb.x, nb.y, nb.hx, nb.hy, nb.z0, nb.z1, nb.yaw
            sim.mj.mj_forward(sim.m, sim.d)

    def extra_reach(self, group: str) -> float:
        """How far this body's floor outline reaches beyond the box person's (simbench_rooms.PERSON_R round the
        centre) at its widest (walking, the arms out, a coat or a bag), m >= 0."""
        from roplay.runtime.navigation.simbench_rooms import PERSON_R

        st = self.state[group]
        reach = 0.0
        for ph in np.linspace(0.0, 2 * math.pi, 8, endpoint=False):
            for n, k, a, b, r in segments(st.body, 0.0, 0.0, 0.0, ph, 1.0):
                if n in ("head", "neck"):
                    continue
                reach = max(reach, abs(a[1]) + r, abs(b[1]) + r)
        return max(0.0, reach - PERSON_R)

    def centre(self, group: str) -> Tuple[float, float]:
        return self.state[group].xy


# --- follow's person on the robot's own eyes --------------------------------------------------------------------------
HEAD_YAW_J, HEAD_PITCH_J = "idx11_head_joint1", "idx13_head_joint3"
EYES_PERIOD = 0.1  # s between head frames (the head feed's 10 Hz)


class RobotEyesFeed:
    """follow's person source on the bench's rendered sensors through the robot's detect (module doc). Drop-in for
    simbench_world.PersonFeed.detect (TrackerSource(feed.detect)). `stats`: frames, people seen, the walker missed
    (seen nothing within MISS_R of them while in the camera's view), false people (a detection off every person)."""

    MISS_R = 0.6  # m

    def __init__(self, rig, seed: int = 0):
        self.rig = rig
        self.walker = None
        self.last: Tuple[List, List] = ([], [])
        self.stats = {"frames": 0, "people": 0, "walker_seen": 0, "walker_in_view": 0, "false": 0}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.th: Optional[threading.Thread] = None

    def _joints(self, yaw: float, pitch: float) -> Dict[str, float]:
        from roplay.runtime.navigation.floor_card import CARRY_ARMS, CROUCH

        return {**CROUCH, **CARRY_ARMS, HEAD_YAW_J: float(yaw), "idx12_head_joint2": 0.0, HEAD_PITCH_J: float(pitch)}

    def frames(self, pose_world, yaw: float, pitch: float, rgb: bool = False):
        """A HeadFrames rendered from the bench sim where the robot's FK puts the head depth camera (rgb: with the
        colour image, for the eyes' scene layer)."""
        from roplay.perception.camera import depth_reading
        from roplay.perception.eyes.scene import HeadFrames, _Robot

        R = _Robot.get()
        j = self._joints(yaw, pitch)
        rd = depth_reading(R.P, R.geo, "head_depth", j)
        got = self.rig.sim.render_depth_at(pose_world, np.asarray(rd.T), float(R.base_z), rd.intrinsics, rgb)
        depth, img = got if rgb else (got, None)
        mm = np.clip(np.round(depth / max(rd.scale, 1e-9)), 0, 65535).astype(np.uint16)
        return HeadFrames(img, [mm], j, "bench", twin=True)

    def detect(self, pose):
        """The latest head frame's people and the LiDAR's torso clumps, in the odometry frame (follow's). The frames
        are made on the feed's own thread every EYES_PERIOD of sim time (the robot's head feed runs beside the drive
        too): the drive's tick never waits for a render."""
        if self.th is None:
            self.th = threading.Thread(target=self._run, daemon=True, name="bench-eyes")
            self.th.start()
        with self.lock:
            return self.last

    def close(self) -> None:
        self.stop.set()
        if self.th is not None:
            self.th.join(2.0)

    def _run(self) -> None:
        ev = threading.Event()
        nxt = self.rig.w.clock()
        while not self.stop.is_set():
            nxt += EYES_PERIOD
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 -- a bench thread: count it, keep the feed going
                self.stats["errors"] = self.stats.get("errors", 0) + 1
                self.stats["last_error"] = f"{type(e).__name__}: {e}"[:200]
            now = self.rig.w.clock()
            nxt = max(nxt, now)  # (behind: no catch-up burst)
            self.rig.w.wait(ev, nxt - now)

    def _tick(self) -> None:
        from roplay.perception.lidar import scan_to_base
        from roplay.robot.interface import LidarScan
        from roplay.runtime.navigation.fake_vendor import BASE_Z, ODOM_ORIGIN
        from roplay.runtime.navigation.real_nav_person import detect_people
        from roplay.runtime.navigation.twin_hw import compose, inverse

        rig = self.rig
        w = rig.w
        now = w.clock()
        with w.lock:
            true = w.true
        yaw, pitch = (0.0, 0.0) if rig.head is None else rig.head.at(now)
        f = self.frames(true, yaw, pitch)
        prof = rig.sim.profile()
        lid = []
        for name in prof.lidars:
            pts = rig.sim.lidar(true, name, BASE_Z)
            lid.append(scan_to_base(LidarScan(name, now, pts), prof) if len(pts) else np.zeros((0, 3)))
        pose = tuple(compose(inverse(ODOM_ORIGIN), tuple(true)))  # (odometry: PersonFeed's frame)
        people, clumps = detect_people(f, lid, pose, BASE_Z)
        self._score(people, pose, true)
        with self.lock:
            self.last = (people, clumps)

    def _score(self, people: Sequence, pose, true) -> None:
        from roplay.runtime.navigation.fake_vendor import ODOM_ORIGIN
        from roplay.runtime.navigation.twin_hw import compose

        st = self.stats
        st["frames"] += 1
        st["people"] += len(people)
        # the people in the world (truth), in the detect's frame (odometry: PersonFeed's convention)
        ppl = getattr(self.rig, "people", None)
        truth = [] if ppl is None else [ppl.centre(g) for g in ppl.state]
        tw = [compose(ODOM_ORIGIN, (p[0], p[1], 0.0))[:2] for p in people]  # odom -> world
        for q in tw:
            if not truth or min(math.dist(q, t) for t in truth) > self.MISS_R:
                st["false"] += 1
                fx = st.setdefault("false_xy", [])
                if len(fx) < 20:
                    fx.append((round(q[0], 2), round(q[1], 2)))
        wk = self.walker
        if wk is None:
            return
        b = math.atan2(wk.xy[1] - true[1], wk.xy[0] - true[0]) - true[2]
        b = math.atan2(math.sin(b), math.cos(b))
        if abs(b) < 0.9 and math.dist(wk.xy, true[:2]) < 5.0:
            st["walker_in_view"] += 1
            if any(math.dist(q, wk.xy) < self.MISS_R for q in tw):
                st["walker_seen"] += 1


class EmuFeed:
    """follow's person source with the person DETECTOR on (ROPLAY_FOLLOW_DETECTOR=1 / Knobs.person_eyes "emu"):
    sim2-person's emulation (person_det_emul.emulate: measured recall by range, bursts of misses, re-id embeddings,
    false people on person-like clutter) over EVERY person in the scene -- the walker and the standing people, so the
    re-id gate has someone to tell apart -- plus the walker's LiDAR torso clump as PersonFeed gives it. In the
    odometry frame (follow's). The third value (embeddings) switches TrackerSource's re-id gate on."""

    HEAD_HALF_FOV = 1.2217 + 0.6  # rad off the base heading the head can see (PersonFeed's)
    CUT_TOP_R = 2.5  # m: nearer than this the drive pitch's view cuts a standing person's top off (GUESS: people_seen doc)
    CLUTTER_MIN_H, CLUTTER_MAX_W = 1.0, 0.5  # m: a solid this tall and this narrow is person-like clutter (a post, a rack)

    def __init__(self, rig, seed: int = 0):
        from roplay.runtime.navigation.person_det_emul import EmuState

        self.rig = rig
        self.walker = None
        self.rng = np.random.default_rng(2000 + seed)
        self.state = EmuState()
        self.stats = {"frames": 0, "dets": 0, "walker_dets": 0, "other_dets": 0, "false_dets": 0}
        self.clutter = [(s.x, s.y) for s in rig.sc.house.solids
                        if s.kind not in ("person", "wall") and s.z1 >= self.CLUTTER_MIN_H
                        and 2 * max(s.hx, s.hy) <= self.CLUTTER_MAX_W]

    def _people(self) -> List[Tuple[int, Tuple[float, float]]]:
        ppl = getattr(self.rig, "people", None)
        out = []
        if ppl is not None:
            for k, g in enumerate(sorted(ppl.state)):
                if self.walker is not None and g == self.walker.spec.name:
                    out.append((0, self.walker.xy))
                elif g != "walker":
                    out.append((k + 1, ppl.centre(g)))
        else:
            out = [(k + 1, (p.x, p.y)) for k, p in enumerate(self.rig.sc.people)]
            if self.walker is not None:
                out.append((0, self.walker.xy))
        return out

    def detect(self, pose):
        from roplay.runtime.navigation.fake_vendor import ODOM_ORIGIN
        from roplay.runtime.navigation.person_det_emul import SimPerson, emulate
        from roplay.runtime.navigation.places import wrap
        from roplay.runtime.navigation.twin_hw import compose, inverse

        if self.walker is None:
            return [], [], []
        x0, y0, th0 = self.rig.w.true
        sims = []
        for pid, xy in self._people():
            r = math.dist(xy, (x0, y0))
            b = wrap(math.atan2(xy[1] - y0, xy[0] - x0) - th0)
            sims.append(SimPerson(pid, xy, r, 1.0 if abs(b) < self.HEAD_HALF_FOV else 0.0, r < self.CUT_TOP_R))
        clutter = [c for c in self.clutter if abs(wrap(math.atan2(c[1] - y0, c[0] - x0) - th0)) < self.HEAD_HALF_FOV
                   and math.dist(c, (x0, y0)) < 7.0]
        dets = emulate(sims, self.rng, clutter, state=self.state)
        st = self.stats
        st["frames"] += 1
        st["dets"] += len(dets)
        st["walker_dets"] += sum(d.pid == 0 for d in dets)
        st["other_dets"] += sum(d.pid > 0 for d in dets)
        st["false_dets"] += sum(d.pid < 0 for d in dets)
        inv = inverse(ODOM_ORIGIN)
        people = [tuple(compose(inv, (d.xy[0], d.xy[1], 0.0))[:2]) for d in dets]
        wx = self.walker.xy
        q = compose(inv, (wx[0], wx[1], 0.0))
        n = self.rng.normal(0.0, 0.03, 2)
        clumps = [(q[0] + n[0], q[1] + n[1], 40)] if math.dist(wx, (x0, y0)) < 5.0 else []
        return people, clumps, [d.emb for d in dets]


__all__ = ["BODIES", "Body", "EmuFeed", "People", "RobotEyesFeed", "body_for", "segments"]
