"""Follow-me's person at the robot's real drive posture (12-16 robot 1: `nav_robot.py track` -> "enrolled the person in
front: False"). Crouched, head at floor_watch.DRIVE_HEAD_PITCH, the head camera's view ends below a standing person's
head 1-4 m out; table_eyes.people_seen rejected the cut-off body (top < PERSON_MIN_TOP). The fix judges a body the view
cuts off by the LiDAR's top over it (table_eyes.people_seen doc). Twin: the robot's crouch (snapshot 11-30), the head at
DRIVE_HEAD_PITCH and at DRIVE_HEAD_PITCH + ROBOT1_EXTRA (the twin view whose top matches what robot 1 measured: nothing
over ~0.92 m at 2 m)."""

from __future__ import annotations

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.runtime.navigation import table_eyes as te  # noqa: E402
from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH  # noqa: E402

ROBOT1_EXTRA = 0.12  # rad more pitch: the twin's top of view at 2 m is then 0.95 m (robot 1, 12-16: 0.92)
SPOT_DT = 10.0  # s of scene time per spot (a TwinPerson clip each; queried mid-way, past the clips' cross-fade)
KEEP_M = 0.3  # m: enrolled on the person (their hip middle) this close


class Rig:
    """A crouched twin robot, head at `pitch`, a person standing at each of `spots` in turn (or walking `walk`)."""

    def __init__(self, pitch: float, spots=(), walk=None, obstacles=()):
        from roplay.perception.eyes.twin import look_pose
        from roplay.runtime.navigation.n6_twin import _scene
        from roplay.sim.robot import SimRobot
        from roplay.sim.scene import Box
        from roplay.social import twin_walker
        from roplay.social.twin_person import Choreography, TwinPerson

        self.walker = twin_walker
        ch = Choreography(absent_before=False)
        if walk is not None:
            ch.add("walk", 0.0, twin_walker.walk_frames(walk, 0.8, pauses=[(0, 1.0)]), twin_walker.FPS)
        for k, p in enumerate(spots):
            ch.add(f"stand{k}", k * SPOT_DT, twin_walker.standing_frames(p, math.atan2(-p[1], -p[0]), 2.0),
                   twin_walker.FPS)
        self.choreo = ch
        people = [TwinPerson(ch)] if ch.segments else []
        scene = _scene(0).model_copy(update={"obstacles": [Box(name=n, pos=pos, size=size) for n, pos, size in obstacles]})
        self.r = SimRobot(scene=scene, start_joints=look_pose(head_pitch=pitch), sensor_noise=True,
                          scene_extras=[p.add_to for p in people])
        self.people = people

    def at(self, t: float):
        """Scene time t: the person posed, fresh sensor frames; the person's truth (hip middle) or None."""
        r = self.r
        for p in self.people:
            p.pose(r.m, r.d, t)
        mujoco.mj_forward(r.m, r.d)
        r._frames.clear()
        r._scans.clear()
        return self.walker.hip_xy(self.choreo.at(t)) if self.people else None

    def frames(self):
        from roplay.perception.eyes.sweep import twin_grab

        return twin_grab(self.r, "person_view")

    def scans(self):
        return [self.r.lidar_scan(n) for n in self.r.profile.lidars]

    def detect(self):
        """The robot's own detect (real_nav.head_lidar_detect) on the twin's head frames and LiDAR sweeps."""
        from roplay.runtime.navigation.real_nav import head_lidar_detect

        return head_lidar_detect(self.frames, self.scans, self.r.profile, self.r.base_z)

    def old_people(self):
        """What follow saw before the fix: the head points alone (people_seen without uv / LiDAR, unchanged)."""
        f = self.frames()
        return te.people_seen(te.head_points(f)[0], (), self.r.base_pose(), te.camera_floor_xy(f))


SPOTS = [(1.0, 0.2), (1.5, -0.3), (2.0, 0.0), (3.0, 0.4), (4.0, -0.3)]
_rigs = {}


def _rig(pitch: float) -> Rig:
    if pitch not in _rigs:
        _rigs[pitch] = Rig(pitch, SPOTS)
    return _rigs[pitch]


def _t(spot) -> float:
    return SPOTS.index(spot) * SPOT_DT + SPOT_DT / 2


# --- the robot's failure, reproduced --------------------------------------------------------------------------------
def test_the_drive_posture_hides_a_standing_person_from_the_old_detector():
    """Crouched, head at the drive pitch: the view's top at the person is under PERSON_MIN_TOP, so nobody is found.
    At robot 1's measured view (nothing over ~0.92 m at 2 m) that is the user at 2 m -- the 12-16 failure; at the
    twin's own DRIVE_HEAD_PITCH view it is a person 3 m and 4 m out."""
    from roplay.runtime.navigation.real_nav import TrackerSource

    rig = _rig(DRIVE_HEAD_PITCH + ROBOT1_EXTRA)
    truth = rig.at(_t((2.0, 0.0)))
    pts = te.head_points(rig.frames())[0]
    near = pts[np.hypot(pts[:, 0] - truth[0], pts[:, 1] - truth[1]) < 0.4]
    assert 0.85 < near[:, 2].max() < te.PERSON_MIN_TOP  # cut off by the view's top, as on the robot
    assert rig.old_people() == []
    old = TrackerSource(lambda pose: (rig.old_people(), []))
    assert not old.start(0.0, rig.r.base_pose())  # "enrolled the person in front: False"
    rig = _rig(DRIVE_HEAD_PITCH)
    for spot in ((3.0, 0.4), (4.0, -0.3)):
        rig.at(_t(spot))
        assert rig.old_people() == [], spot


# --- the fix ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pitch,spot", [(DRIVE_HEAD_PITCH, s) for s in SPOTS]
                         + [(DRIVE_HEAD_PITCH + ROBOT1_EXTRA, s) for s in SPOTS[:4]])
def test_follow_enrols_the_person_in_front_at_the_drive_posture(pitch, spot):
    from roplay.runtime.navigation.real_nav import TrackerSource

    rig = _rig(pitch)
    truth = rig.at(_t(spot))
    src = TrackerSource(rig.detect())
    assert src.start(0.0, rig.r.base_pose()), spot
    assert math.dist(src.where(), truth) < KEEP_M, (src.where(), truth)


def test_follow_keeps_a_person_walking_out_to_4_m_and_back():
    """The user walks 1 -> 4 m out and back across the view at 0.8 m/s; the robot's TrackerSource (head + LiDAR)
    at 10 Hz keeps them every frame, seen on >= 90 % of frames."""
    from roplay.runtime.navigation.real_nav import TrackerSource

    rig = Rig(DRIVE_HEAD_PITCH, walk=[(1.0, 0.0), (2.5, 0.6), (4.0, 0.2), (3.0, -0.6), (1.2, 0.0)])
    truth = rig.at(0.0)
    src = TrackerSource(rig.detect())
    assert src.start(0.0, rig.r.base_pose())
    seen, worst, t = 0, 0.0, 0.1
    n = 0
    while rig.choreo.doing(t):
        truth = rig.at(t)
        seen += src.update(t, rig.r.base_pose()) is not None
        worst = max(worst, math.dist(src.where(), truth))
        n += 1
        t += 0.1
    assert n > 80 and seen / n >= 0.9 and worst < 0.5, (seen, n, worst)


# --- no new people from furniture -------------------------------------------------------------------------------------
FURNITURE = [  # (name, centre, full size): in view 1-4 m out
    ("chair_seat", (1.6, 0.5, 0.225), (0.45, 0.45, 0.45)), ("chair_back", (1.85, 0.5, 0.7), (0.05, 0.45, 0.5)),
    ("cabinet", (2.4, -0.6, 0.5), (0.5, 0.9, 1.0)),  # a sideboard, 1.0 m: under PERSON_MIN_TOP
    ("table", (3.3, 0.9, 0.375), (0.8, 1.4, 0.75)),
    ("stool", (1.2, -0.4, 0.33), (0.35, 0.35, 0.66)),
    ("wardrobe", (3.8, -0.3, 1.15), (0.6, 1.0, 2.3)),  # taller than any person (BODY_HIGH)
]


@pytest.mark.parametrize("pitch", [DRIVE_HEAD_PITCH, DRIVE_HEAD_PITCH + ROBOT1_EXTRA, -0.1])
def test_furniture_is_nobody(pitch):
    rig = Rig(pitch, obstacles=FURNITURE)
    rig.at(0.0)
    people, _ = rig.detect()(rig.r.base_pose())
    assert people == [] and rig.old_people() == []


# --- the rule itself, on made-up points -------------------------------------------------------------------------------
def _cut_body(x: float = 2.0, top: float = 0.9, n: int = 400, seed: int = 0):
    """A body's visible part 0.3 m .. `top` at x (base frame), its highest rows at the image's top edge."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(te.BODY_LOW + 0.01, top, n)
    pts = np.c_[rng.normal(x, 0.03, n), rng.uniform(-0.2, 0.2, n), z]
    v = np.round((top - z) / (top - te.BODY_LOW) * 120).astype(int)  # row 0 at the top
    return pts, np.c_[np.zeros(n, int), v]


def _lidar_column(x: float, top: float, n: int = 60, seed: int = 1):
    rng = np.random.default_rng(seed)
    return np.c_[rng.normal(x, 0.03, n), rng.uniform(-0.2, 0.2, n), np.linspace(0.35, top, n)]


def test_a_cut_off_body_is_a_person_only_if_the_lidar_sees_a_persons_height():
    pts, uv = _cut_body()
    assert te.people_seen(pts, (), uv=uv) == []  # no LiDAR: judged on the camera, as before
    assert te.people_seen(pts) == []
    assert te.people_seen(pts, (), uv=uv, lidar=_lidar_column(2.0, 1.7)) != []  # a person
    assert te.people_seen(pts, (), uv=uv, lidar=_lidar_column(2.0, 0.95)) == []  # a chair back / a sideboard
    assert te.people_seen(pts, (), uv=uv, lidar=_lidar_column(2.0, 2.4)) == []  # a shelf / door frame: too tall
    assert te.people_seen(pts, (), uv=uv, lidar=_lidar_column(3.0, 1.7)) == []  # the tall thing is elsewhere
    low = uv + [0, te.CUT_EDGE_PX]  # its top is inside the view: that IS its top, the LiDAR isn't asked
    assert te.people_seen(pts, (), uv=low, lidar=_lidar_column(2.0, 1.7)) == []
    hung = pts + [0, 0, 0.3]  # it doesn't reach down to the floor band (a lamp or a shelf hanging into view)
    assert te.people_seen(hung, (), uv=uv, lidar=_lidar_column(2.0, 1.7)) == []


def test_a_person_seen_again_right_at_the_coast_limit_gets_no_made_up_speed():
    """Hidden exactly COAST_S (a crosser in front: the drive pitch's low view hides the user behind them), then seen
    10 cm off: the speed comes from the 0.5 s they were unseen, not from the ~1 ms left after the coast's hold."""
    from roplay.runtime.navigation.follow import COAST_S
    from roplay.runtime.navigation.person_tracker import PersonTracker

    tr = PersonTracker(use_lidar=False)
    assert tr.start(0.0, [(2.0, 0.0)], (2.0, 0.0))
    t = 0.0
    for k in range(1, 6):  # walking +y at 0.4 m/s
        t = 0.1 * k
        tr.update(t, (0, 0, 0), [(2.0, 0.04 * k)])
    t_back = t + COAST_S + 1e-9  # (float time: just past the coast limit)
    o = tr.update(t_back, (0, 0, 0), [(2.0, 0.3)])
    assert o.seen and math.hypot(tr.track.vx, tr.track.vy) < 2.0, (tr.track.vx, tr.track.vy)
    o = tr.update(t_back + 0.1, (0, 0, 0), [(2.0, 0.32)])
    assert o.seen and math.dist(o.xy, (2.0, 0.32)) < 0.2


# --- the Thor's read-only check, on the twin --------------------------------------------------------------------------
def test_the_robot_person_view_stage_runs_on_twin_sensors(monkeypatch):
    """scripts/nav_robot.py person-view (the read-only check to run on the Thor before any motion) on a stub rig over
    the twin at robot 1's view: the person at 2 m found (head + LiDAR), then nobody once they stepped away."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from roplay.runtime.navigation import real_nav

    spec = importlib.util.spec_from_file_location("nav_robot_stage", Path(__file__).resolve().parents[1] / "scripts"
                                                  / "nav_robot.py")
    nr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nr)
    rig = Rig(DRIVE_HEAD_PITCH + ROBOT1_EXTRA, spots=[(2.0, 0.0), (5.5, 5.5)])  # at 2 m, then away out of view
    clock = {"t": SPOT_DT / 2}

    def ask(msg):
        clock["t"] = SPOT_DT * 1.5 if "step out" in msg else SPOT_DT / 2
        rig.at(clock["t"])
        return ""

    def sleep(s):
        clock["t"] += s

    monkeypatch.setattr(real_nav, "gdk_scans", lambda v: rig.scans)
    monkeypatch.setattr(real_nav, "base_link_z", lambda prof: rig.r.base_z)
    stub = SimpleNamespace(fake=False, head_frames=lambda: rig.frames, v=None, profile=lambda: rig.r.profile,
                           typed=SimpleNamespace(ask=ask), clock=lambda: clock["t"], sleep=sleep,
                           args=SimpleNamespace(secs=2.0))
    rig.at(clock["t"])
    L, out = nr.Lines(), {}
    nr.st_person_view(stub, L, out)
    assert L.ok(), L.rows
    assert out["person_view"]["view_top"]["top_z_at"][2.0] < te.PERSON_MIN_TOP, out["person_view"]["view_top"]
    assert not any(r["old"] for r in out["person_view"]["with_person"])  # the head alone: the 12-16 failure
