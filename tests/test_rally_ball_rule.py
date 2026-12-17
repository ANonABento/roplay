"""12-17: a tossed ball is not a person (head_depth.ball_explains): a clump wholly inside the tracked ball's zone is
dropped; a clump bigger than the ball (a hand holding it), an untracked ball, or no tracker changes nothing. The clump
sphere rides the watch child's record; record_watch writes what watch_replay reads."""

import math

import numpy as np

from roplay.rally import head_depth as hd
from roplay.rally.geometry import TableFrame
from roplay.rally.head_depth import PersonWatch, ball_explains
from roplay.rally.schemas import BallObservation, PersonPoint

SH = np.array([-1.4, 0.0, 0.5])


def _watch():
    w = PersonWatch(SH, TableFrame(np.eye(3), np.zeros(3)), keep_s=1.0, sources=("head_depth",))
    return w


def _track(t0=0.0, p0=(-0.6, 0.0, 0.4), v=(-2.5, 0.0, 0.0), hz=60.0, n=30, sigma=0.01):
    p0, v = np.array(p0), np.array(v)
    return [(t0 + i / hz, BallObservation(t0 + i / hz, p0 + v * (i / hz), np.eye(3) * sigma ** 2, 1.0, "stereo"))
            for i in range(n)]


def _clump(t, centre, radius):
    c = np.asarray(centre, float)
    return PersonPoint(t, c + [radius, 0, 0], "body", c, radius)


def _balls(seen):
    w = _watch()
    w.ball_source = lambda: seen
    return w._balls(seen[-1][0])


def test_a_ball_sized_clump_on_the_track_is_the_ball():
    seen = _track()
    t = 0.21
    pos = np.array([-0.6, 0.0, 0.4]) + np.array([-2.5, 0, 0]) * t
    assert ball_explains(_clump(t, pos, 0.05), "head_depth", _balls(seen))  # the 12-17 balls: radius 4-7 cm


def test_a_clump_bigger_than_the_ball_or_off_the_track_stays():
    seen = _track()
    t = 0.21
    pos = np.array([-0.6, 0.0, 0.4]) + np.array([-2.5, 0, 0]) * t
    b = _balls(seen)
    assert not ball_explains(_clump(t, pos, 0.2), "head_depth", b)  # a hand holding it
    assert not ball_explains(_clump(t, pos + [0, 0.3, 0], 0.05), "head_depth", b)  # beside the track
    assert not ball_explains(_clump(t + 1.0, pos, 0.05), "head_depth", b)  # no observation near its stamp
    assert not ball_explains(PersonPoint(t, pos, "body"), "head_depth", b)  # no sphere: unknown


def test_no_tracker_or_no_ball_changes_nothing():
    w = _watch()
    t = 0.2
    q = _clump(t, SH + [0.4, 0, 0], 0.05)
    w.latest["head_depth"] = (t, [q])
    before = w.points(t)
    w.ball_source = lambda: [(t, None)] * 5  # the tracker sees no ball
    assert [p.pos_table_m.tolist() for p in w.points(t)] == [p.pos_table_m.tolist() for p in before]
    assert len(before) == 1


def test_points_drop_the_ball_and_keep_the_person():
    seen = _track(t0=0.0)
    w = _watch()
    w.ball_source = lambda: seen
    t = 0.21
    pos = np.array([-0.6, 0.0, 0.4]) + np.array([-2.5, 0, 0]) * t
    w.latest["head_depth"] = (t, [_clump(t, pos, 0.05), _clump(t, SH + [0.6, 0.4, 0], 0.15)])
    pts = w.points(t)
    assert len(pts) == 1 and np.linalg.norm(pts[0].pos_table_m - (SH + [0.75, 0.4, 0])) < 1e-9


def test_the_clump_sphere_holds_the_clump():
    w = _watch()
    rng = np.random.default_rng(0)
    p = SH + [0.5, 0, 0] + rng.normal(0, 0.05, (300, 3))
    (q,) = w.clumps(p, 1.0)
    assert np.all(np.linalg.norm(p - q.centre_table_m, axis=1) <= q.radius_m + 1e-12)


def test_the_watch_record_carries_the_sphere():
    from roplay.rally import sense_procs as sp

    pos = np.zeros(3 * sp.MAX_POINTS, np.float32)
    sph = np.full(4 * sp.MAX_POINTS, np.inf, np.float32)
    pos[:3], sph[:4] = (1, 2, 3), (1.5, 2.5, 3.5, 0.05)
    b = sp.WATCH_REC.pack(sp.K_WATCH, 1, 0.0, 0.0, 1.0, 0, 1, *pos, *sph)
    assert len(b) <= sp.REC_SIZE
    v = sp.WATCH_REC.unpack(b)
    o = 7 + 3 * sp.MAX_POINTS
    assert v[7:10] == (1.0, 2.0, 3.0) and np.allclose(v[o:o + 4], (1.5, 2.5, 3.5, 0.05)) and math.isinf(v[o + 4])


def test_record_watch_writes_what_the_replay_reads(tmp_path):
    from roplay.rally.watch_replay import load_recording, record_watch

    class S:
        k = 0

        def joints(self):
            return {"j": 0.1}

        def head_depth(self):
            return (self.k * 0.033, np.full((4, 6), 1000, np.uint16))

        def lidar(self, name):
            return (self.k * 0.1, np.ones((5, 3)))

    s = S()
    ticks = iter(range(10))

    def until():
        s.k = next(ticks, 99)
        return s.k == 99

    n = record_watch(s, tmp_path / "x_watchrec_t", {"label": "t", "joints": {"j": 0.1}, "table_R": None,
                                                     "table_t": None, "corners": None}, lambda: s.k * 0.01, until, 0.0)
    meta, frames = load_recording(str(tmp_path / "x_watchrec_t"))
    assert n["head_depth"] == 10 and len([f for f in frames if f.source == "lidar_rear"]) == 10
    assert meta["label"] == "t" and frames[0].joints == {"j": 0.1}
