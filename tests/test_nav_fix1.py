"""nav-fix1 (12-22): the ping pong table fit, take-your-spot, follow along the person's trail, the vendor's turns checked.
The bench numbers are in docs/research/nav_sim2_nav-fix1.md; these pin the pieces."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.runtime.navigation import table_fit as tf

CAM = (0.0, 0.0, 1.40)  # a head camera over base_link (floor frame)


def _view(table, cam=CAM, view_yaw=0.0, fov=math.radians(70), rng_max=4.5, res=0.015, rng=None):
    """Synthetic floor-frame points one look sees: the table top (centre, axis, ITTF size) where in the view, its net,
    and the floor everywhere else in view; rays that pass over the top's edge land on the floor beyond."""
    rng = rng or np.random.default_rng(0)
    cx, cy, ax = table
    c, s = math.cos(ax), math.sin(ax)
    xs, ys = np.meshgrid(np.arange(0.3, rng_max, res), np.arange(-rng_max, rng_max, res), indexing="ij")
    xy = np.c_[xs.ravel(), ys.ravel()]
    bearing = np.arctan2(xy[:, 1], xy[:, 0]) - view_yaw
    xy = xy[(np.abs(np.remainder(bearing + math.pi, 2 * math.pi) - math.pi) < fov / 2) & (np.hypot(*xy.T) < rng_max)]
    dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
    a, b = c * dx + s * dy, -s * dx + c * dy
    on_top = (np.abs(a) <= tf.PP_L / 2) & (np.abs(b) <= tf.PP_W / 2)
    # floor points whose ray from the camera crosses the top's height inside the top are hidden (the top is opaque)
    f = (CAM[2] - tf.PP_TOP) / CAM[2]
    hx, hy = cam[0] + f * (xy[:, 0] - cam[0]), cam[1] + f * (xy[:, 1] - cam[1])
    ha, hb = c * (hx - cx) + s * (hy - cy), -s * (hx - cx) + c * (hy - cy)
    hidden = (np.abs(ha) <= tf.PP_L / 2) & (np.abs(hb) <= tf.PP_W / 2)
    floor = xy[~on_top & ~hidden]
    top = xy[on_top]
    net = top[np.abs(a[on_top]) < 0.01]
    pts = np.vstack([np.c_[floor, np.zeros(len(floor))],
                     np.c_[top, tf.PP_TOP + rng.normal(0, 0.005, len(top))],
                     np.c_[net, np.full(len(net), tf.PP_TOP + 0.10)]])
    return pts


def _fit(table, views, pose=(0.0, 0.0, 0.0)):
    ev = tf.TopEvidence()
    for vy in views:
        ev.add(_view(table, view_yaw=vy), CAM, pose)
    return tf.fit_table(ev)


def test_fit_finds_the_table_from_beside_it_looking_along():
    """sim2-realism's misread view: beside the table, looking along it (where a follow leaves the robot)."""
    table = (2.4, 1.3, 0.05)
    fit = _fit(table, (0.0, 0.6, -0.6))
    assert fit is not None and fit.sure()
    assert math.dist((fit.x, fit.y), table[:2]) < 0.06
    assert abs(math.remainder(2 * (fit.axis - table[2]), 2 * math.pi)) / 2 < math.radians(2)


def test_fit_is_unsure_when_only_a_corner_is_seen():
    """A corner of the top alone fits either heading: never a confident guess (the caller looks again)."""
    table = (2.8, 1.9, 0.0)  # one look straight ahead: the view's edge cuts the top's near corner region
    fit = _fit(table, (0.0,))
    assert fit is not None and not fit.sure()
    fit = _fit(table, (0.0, 0.6, -0.6))  # (the look round settles it)
    assert fit is not None and fit.sure() and math.dist((fit.x, fit.y), table[:2]) < 0.06


def test_end_on_view_is_not_turned_90_deg():
    table = (3.0, 0.0, 0.0)  # the end faces the robot 1.6 m away
    fit = _fit(table, (0.0, 0.6, -0.6))
    assert fit is not None and fit.sure()
    assert abs(math.remainder(2 * fit.axis, 2 * math.pi)) / 2 < math.radians(2)


def test_setup_stand_matches_the_bench_and_takes_the_far_end():
    from roplay.runtime.navigation import pp_spot
    from roplay.runtime.navigation import simbench_tasks_pp as pp

    fit = tf.TableFit(1.0, 2.0, 0.3, 0.0, 500, 1.0, 0.0, 0.0)
    for person in ((4.0, 3.0), (-2.0, 1.0)):
        got = pp_spot.setup_stand(fit, person)
        want = pp.setup_stand(1.0, 2.0, 0.3, person)
        assert got == pytest.approx(want)
        # the robot's end is the other one: farther from the person than the table's centre is
        assert math.dist(got[:2], person) > math.dist((1.0, 2.0), person)


def test_plan_round_keeps_off_the_top_and_the_person():
    from roplay.runtime.navigation import pp_spot_plan as pl

    fit = tf.TableFit(0.0, 0.0, 0.0, 0.0, 500, 1.0, 0.0, 0.0)
    ev = tf.TopEvidence()
    start = (-2.6, 0.0, 0.0)  # off the person's end ... (the person beside the robot)
    person = (-2.2, -0.9)
    goal = (tf.PP_L / 2 + 1.1, 0.3)
    path = pl.plan_round(fit, ev, start, goal, person)
    assert path is not None and math.dist(path[-1], goal) < 0.1
    pts = [start[:2]] + path
    for a, b in zip(pts[:-1], pts[1:]):
        for f in np.linspace(0, 1, 30):
            x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            da, db = abs(x) - tf.PP_L / 2, abs(y) - tf.PP_W / 2
            top = math.hypot(max(da, 0), max(db, 0)) if (da > 0 or db > 0) else max(da, db)
            assert top >= pl.R_TOP - 0.06
            if math.dist((x, y), start[:2]) > pl.START_FREE:
                assert math.dist((x, y), person) >= pl.R_PERSON - 0.06


def test_keepout_stops_before_the_top():
    from roplay.runtime.navigation import pp_spot

    fit = tf.TableFit(0.0, 0.0, 0.0, 0.0, 500, 1.0, 0.0, 0.0)
    chk = pp_spot.keepout(fit)
    assert chk((tf.PP_L / 2 + 0.40 + 0.20, 0.0, math.pi)) is None  # bumper 0.20 m off the end line
    assert chk((tf.PP_L / 2 + 0.40 + 0.02, 0.0, math.pi)) is not None  # 2 cm: the LiDAR band can't see the top


# --- follow along the person's trail ----------------------------------------------------------------------------------
def _trail(points, step=0.05):
    from roplay.runtime.navigation.follow_trail import PersonTrail

    tr = PersonTrail()
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(math.dist(a, b) / step))
        for k in range(n):
            tr.add((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    tr.add(points[-1])
    return tr


def test_trail_straight_is_straight_at_the_person():
    tr = _trail([(1.0, 0.0), (4.0, 0.0)])
    assert tr.aim((0.0, 0.0, 0.0), (4.0, 0.0)) is None  # (the follow exactly as before)


def test_trail_round_a_corner_aims_along_it():
    """The person went through a door at (2, 0) and turned left: the carrot is on their way to the door, not across
    the wall toward them."""
    tr = _trail([(1.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
    aim = tr.aim((0.5, 0.0, 0.0), (2.0, 2.0))
    assert aim is not None and abs(aim[1]) < 0.05 and aim[0] > 0.5


def test_controller_aim_steers_but_the_gap_is_the_persons():
    from roplay.runtime.navigation.follow import FollowController

    a, b = FollowController(), FollowController()
    for c in (a, b):
        c.start(0.0, (3.0, 2.0))
    ca = a.step(0.1, 0.05, (0.0, 0.0, 0.0), (3.0, 2.0))
    cb = b.step(0.1, 0.05, (0.0, 0.0, 0.0), (3.0, 2.0), aim=(1.0, 0.0))
    assert ca.w > 0.1 and abs(cb.w) < 1e-6  # (straight on to the aim)
    assert ca.gap == pytest.approx(cb.gap) and ca.head_yaw == pytest.approx(cb.head_yaw)
    c = FollowController()
    c.start(0.0, (3.0, 2.0))
    assert c.step(0.1, 0.05, (0.0, 0.0, 0.0), (3.0, 2.0), aim=None) == ca  # (no aim: unchanged)


def test_flags_are_off_by_default(monkeypatch):
    from roplay.runtime.navigation import follow_trail, navi_turn

    for env in (follow_trail.FLAG_ENV, navi_turn.FLAG_ENV):
        monkeypatch.delenv(env, raising=False)
    assert not follow_trail.trail_on() and not navi_turn.navi_turn_on()
    monkeypatch.setenv(follow_trail.FLAG_ENV, "1")
    monkeypatch.setenv(navi_turn.FLAG_ENV, "1")
    assert follow_trail.trail_on() and navi_turn.navi_turn_on()


# --- the vendor's turns -----------------------------------------------------------------------------------------------
class _Poses:
    def __init__(self):
        self.p = (0.0, 0.0, 0.0)

    def pose(self):
        return self.p


class _Floor:
    def __init__(self, pts):
        self.pts = pts

    def obstacles(self, direction, speed):
        return self.pts


class _Driver:
    def __init__(self, pts):
        self.poses, self.pts, self.seen_sweep = _Poses(), np.asarray(pts, float).reshape(-1, 2), None
        self.guard = type("G", (), {"floor": _Floor(self.pts)})()

    def _follow_pose(self):
        return self.poses.p

    def _turn_points(self, pose=None):
        return self.pts


def test_navi_turn_watch_stops_a_vendor_turn_into_a_box_beside():
    from roplay.runtime.navigation.navi_turn import TURN_WHY, NaviTurnWatch

    box = [(0.30 + 0.02 * i, -0.45 - 0.02 * j) for i in range(4) for j in range(4)]  # by the front-right corner
    for pts, hit in ((box, True), ([], False)):
        d = _Driver(pts)
        w = NaviTurnWatch(d, (5.0, 0.0, 0.0))
        assert w.tick(0.0) is None  # (the first pose: no rate yet)
        d.poses.p = (0.0, 0.0, -0.2)  # turning right at 1 rad/s on the spot
        why = w.tick(0.2)
        assert (why is not None and why.startswith(TURN_WHY)) is hit


# --- the watch over 0.4 s of sweeps -----------------------------------------------------------------------------------
def test_sweep_accum_keeps_recent_sweeps_in_the_base_frame_now(monkeypatch):
    from types import SimpleNamespace

    from roplay.runtime.navigation import watch_accum as wa

    monkeypatch.delenv(wa.FLAG_ENV, raising=False)
    assert not wa.accum_on()
    pose = {"p": (0.0, 0.0, 0.0)}
    acc = wa.SweepAccum(lambda: pose["p"])

    class W:  # the watch's obstacles(): each sweep's points are its own (N, 2)
        @staticmethod
        def obstacles(scans):
            return np.vstack([s.points for s in scans])
    leg = (1.0, 0.0)  # a thin leg 1 m ahead, one return a sweep
    got = acc.merge([SimpleNamespace(name="f", stamp=0.0, points=np.array([leg]))], W)
    assert len(got) == 1
    pose["p"] = (0.1, 0.0, 0.0)  # the base drove 0.1 m: the leg is 0.9 m ahead now
    got = acc.merge([SimpleNamespace(name="f", stamp=0.1, points=np.array([(0.9, 0.0)]))], W)
    assert len(got) == 2 and np.allclose(got, [(0.9, 0.0), (0.9, 0.0)])
    got = acc.merge([SimpleNamespace(name="f", stamp=0.1, points=np.array([(0.9, 0.0)]))], W)
    assert len(got) == 2  # (the same sweep read again: once)
    acc.merge([SimpleNamespace(name="f", stamp=0.6, points=np.zeros((0, 2)))], W)
    assert len(acc.hist) == 1  # (older than ACC_S: dropped)


def test_our_drives_round_the_table_run_without_the_squeeze():
    """Root cause of the pp-spot rehearsal failure (pproom 3, 12-22): with the squeeze on, its plain mode drove
    straight on its own passage heading toward the top instead of along our path. Every drive of pp_spot's own runs
    with tight_now False, and a caller's tight_now comes back after."""
    import threading

    from roplay.runtime.navigation import pp_spot

    seen = []

    class D:
        tight_now = True

        def drive_path(self, path, cancel, goal_yaw=None, abort=None):
            seen.append(self.tight_now)
            return type("R", (), {"status": "done", "why": ""})()
    d = D()
    fit = tf.TableFit(0.0, 0.0, 0.0, 0.0, 500, 1.0, 0.0, 0.0)
    pp_spot._drive_ours(d, [(3.0, 2.0)], threading.Event(), fit)
    assert seen == [False] and d.tight_now is True
