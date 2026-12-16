"""The person watch on REAL robot data (12-15, robot 1 at the ping pong table; roplay.rally.watch_replay), and its
timing rules (roplay.rally.watch_timing) and empty-scene mask (roplay.rally.scene_mask).

The recordings are git-untracked (data/robot/pp_1215): the replay tests skip without them. The unit tests below them
use synthetic frames and run anywhere."""

import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from roplay.rally.geometry import TableFrame
from roplay.rally.head_depth import PersonWatch
from roplay.rally import scene_mask as SM
from roplay.rally import watch_timing as WT
from roplay.rally.watch_replay import Frame

ROOT = Path(__file__).resolve().parents[1]
PP = Path(os.environ.get("ROPLAY_PP1215", "/Users/bentomac/roplay/data/robot/pp_1215"))
EMPTY = PP / "20261216_151856_watchrec_empty"
WALK = PP / "20261216_152723_watchrec_walk"
APPROACH = PP / "20261216_153749_watchrec_approach"
NEAR = 1.1  # rally person_reach_m

needs_data = pytest.mark.skipif(not (EMPTY / "meta.json").exists(), reason="12-15 robot recordings not on this machine")


# --- replay on the real recordings ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    """The watch as the stages build it (recorded joints, the empty run's table), its mask learned from the empty
    recording's first 5 s, and the replay helpers."""
    if not (EMPTY / "meta.json").exists():
        pytest.skip("12-15 robot recordings not on this machine")
    sys.path.insert(0, str(ROOT / "scripts"))
    import watch_replay as WR

    from roplay.rally.watch_replay import load_recording

    meta, learn = load_recording(str(EMPTY), t_max=5.0)
    watch, paddle = WR.build_watch(meta)
    mask, why = SM.learn_from_frames(watch, learn, paddle)
    assert mask is not None, why
    return types.SimpleNamespace(meta=meta, watch=watch, paddle=paddle, mask=mask, why=why, WR=WR, load=load_recording)


def _replay(real, run, mask=True, **kw):
    from roplay.rally.watch_replay import replay

    _, frames = real.load(str(run), **kw)
    real.watch.scene_mask = real.mask if mask else None
    for k in real.watch.latest:
        real.watch.latest[k] = (-math.inf, [])
    try:
        return replay(real.watch, frames, paddle=real.paddle)
    finally:
        real.watch.scene_mask = real.mask


def _window(res, t0, t1):
    base = min(f.arrival for f in res.frames)
    return [d for t, d, _ in res.checks if t0 <= t - base < t1]


@needs_data
def test_the_empty_scene_reads_a_person_without_the_mask_and_nobody_with_it(real):
    """12-15's failure reproduced (false_person_frac 1.0: the table's end frame and the cable by the robot as clumps
    < 1.1 m), and gone with the mask learned from the first 5 s (the next 10 s replayed)."""
    off = _replay(real, EMPTY, mask=False, t_min=5.0, t_max=15.0)
    assert off.false_person_frac(NEAR) > 0.9
    near = off.near_clumps(NEAR)
    assert "lidar_rear" in near and len(near["lidar_rear"]) > 50
    on = _replay(real, EMPTY, t_min=5.0, t_max=15.0)
    assert on.false_person_frac(NEAR) == 0.0, (on.stale_frac(), on.near_clumps(NEAR))
    # the mask is small: a fraction of a percent of the stop sphere
    assert real.mask.info["near_frac"] < SM.MAX_NEAR_FRAC / 2


@needs_data
@pytest.mark.skipif(not (APPROACH / "meta.json").exists(), reason="approach recording missing")
def test_the_approaching_person_is_caught_at_the_paddle_and_released_after(real):
    """The main ground truth (coordinator's timing): the person stands by the table's near right corner 12-24 s,
    0.48-0.63 m from base_link: flagged < 1.1 m; once gone (29-33 s) nothing is."""
    res = _replay(real, APPROACH, t_max=34.0)
    at = _window(res, 12.0, 24.0)
    assert np.mean(np.array(at) < NEAR) >= 0.9, np.round(at[::50], 2)
    assert all(min(_window(res, t, t + 1.0)) < NEAR for t in np.arange(13.0, 24.0, 1.0))
    gone = _window(res, 29.0, 33.0)
    assert min(gone) >= NEAR, min(gone)


@needs_data
@pytest.mark.skipif(not (WALK / "meta.json").exists(), reason="walk recording missing")
def test_the_walk_in_is_caught_at_every_stop_round_the_robot(real):
    """Right side, in front of the arm, left side, behind (each ~0.8 m from the robot): < 1.1 m at each; after the
    person walked off (36-40 s) nothing near."""
    res = _replay(real, WALK)
    for name, (t0, t1) in {"right": (1, 5), "front": (6, 14), "left": (16, 22), "behind": (23, 33)}.items():
        w = _window(res, t0, t1)
        assert np.mean(np.array(w) < NEAR) >= 0.9, (name, np.round(w[::40], 2))
    assert min(_window(res, 36.0, 40.0)) >= NEAR


@needs_data
def test_a_person_standing_partly_in_masked_cells_is_still_seen(real):
    """Synthetic people (a 0.34 m wide, 1.7 m tall body, sampled sparser than the real person's ~600 LiDAR points)
    put into real empty frames ON the masked cells near the arm: still a clump < 1.1 m, from every source that saw
    the cells; some of their points really were masked."""
    w, mask = real.watch, real.mask
    _, frames = real.load(str(EMPTY), t_min=6.0, t_max=8.0)
    sh = w.table.to_base(w.shoulder)
    tried = partial = 0
    for src in ("lidar_front", "lidar_rear", "head_depth"):
        cen = mask.centres(src)
        d = np.linalg.norm(cen - sh, axis=1)
        out = (np.abs(cen[:, 0]) > 0.45) | (np.abs(cen[:, 1]) > 0.4)  # outside the robot's footprint
        cand = cen[(d < NEAR) & out]
        if not len(cand):
            continue
        fr = next(f for f in frames if f.source == src)
        p, R = real.paddle(fr.joints)
        base = w.frame_points(src, fr.data, fr.joints)
        for c in cand[np.linspace(0, len(cand) - 1, min(4, len(cand))).astype(int)]:
            body = person_points(c[:2], spacing=0.03 if src == "head_depth" else 0.06)
            partial += bool(mask.drop(src, body).any())
            pts = w.find_points(np.vstack([base, body]), fr.joints, p, 0.0, R, source=src,
                                min_points=8 if src != "head_depth" else 25,
                                min_extent=0.15 if src != "head_depth" else 0.08)
            dd = min((float(np.linalg.norm(q.pos_table_m - w.shoulder)) for q in pts), default=9.9)
            assert dd < NEAR, (src, c.round(2), dd)
            tried += 1
    assert tried >= 4 and partial >= tried // 2, (tried, partial)


def person_points(xy, spacing=0.06, r=0.17, top=1.7, base_z=0.040822):
    """A standing body (cylinder r, floor to `top`) as surface points in base_link, the half facing the robot."""
    xy = np.asarray(xy, float)
    face = math.atan2(-xy[1], -xy[0])
    angs = face + np.arange(-math.pi / 2, math.pi / 2 + 1e-9, spacing / r)
    zs = np.arange(-base_z + 0.1, top - base_z, spacing)
    A, Z = np.meshgrid(angs, zs)
    return np.c_[xy[0] + r * np.cos(A).ravel(), xy[1] + r * np.sin(A).ravel(), Z.ravel()]


@needs_data
@pytest.mark.skipif(not (WALK / "meta.json").exists(), reason="walk recording missing")
def test_the_capture_refuses_while_someone_walks_in(real):
    """The walk recording's first 6 s (the person walking up to the robot's right side) as a capture: refused."""
    _, frames = real.load(str(WALK), t_max=6.0)
    w = real.watch
    old = w.scene_mask
    mask, why = SM.learn_from_frames(w, frames, real.paddle)
    w.scene_mask = old
    assert mask is None and ("moved" in why or "explain" in why or "person-sized" in why), why


@needs_data
def test_the_recorded_timing_is_what_the_rules_use(real):
    """watch_timing.SOURCE_TIMING from the recording: first-arrival latency and period within the table, the LiDAR
    stamped at its scan's start (latency >= one scan), the getters repeating frames."""
    _, frames = real.load(str(EMPTY), t_max=10.0)
    for src, t in WT.SOURCE_TIMING.items():
        fs = [f for f in frames if f.source == src]
        lat = np.array([f.arrival - f.stamp for f in fs])
        per = np.diff([f.stamp for f in fs])
        assert lat.max() <= t.latency_max_s + 1e-3 and per.max() <= t.period_max_s + 1e-3, src
        assert np.mean([f.reads for f in fs]) > 1.5, src  # repeats: the dedupe matters
        if src != "head_depth":
            assert lat.min() >= t.span_s, src
    # the rally's old 0.2 s rule can't hold for the LiDAR: its newest scan is older than that before any work
    assert WT.SOURCE_TIMING["lidar_rear"].latency_max_s + WT.SOURCE_TIMING["lidar_rear"].period_max_s > 0.2


# --- timing rules, synthetic --------------------------------------------------------------------------------------
def _watch(sources=("head_depth", "lidar_front"), **kw):
    return PersonWatch(np.array([-1.86, 0.23, 0.62]), TableFrame.behind_end(), sources=sources, **kw)


def test_each_source_has_its_own_keep_from_its_timing():
    w = _watch()
    assert w.keep["head_depth"] == pytest.approx(WT.keep_s("head_depth")) and 0.1 < w.keep["head_depth"] < 0.2
    assert 0.3 < w.keep["lidar_front"] < 0.4
    w.latest["head_depth"] = (1.0, [])
    w.latest["lidar_front"] = (0.75, [])
    assert w.points(1.05) == []  # a LiDAR scan 0.30 s old is normal for it
    pts = w.points(1.2)  # the head depth 0.2 s old is not
    assert len(pts) == 1 and "head_depth" in pts[0].name and np.allclose(pts[0].pos_table_m, w.shoulder)


def test_points_pay_for_their_age_in_distance():
    from roplay.rally.schemas import PersonPoint

    w = _watch(sources=("lidar_front",))
    p = w.shoulder + np.array([1.3, 0.0, 0.0])  # 1.3 m out: clear of the 1.1 m stop when fresh
    w.latest["lidar_front"] = (1.0, [PersonPoint(1.0, p, "body")])
    assert np.linalg.norm(w.points(1.0)[0].pos_table_m - w.shoulder) == pytest.approx(1.3)
    d = np.linalg.norm(w.points(1.25)[0].pos_table_m - w.shoulder)  # 0.25 s later they may have walked 0.4 m
    assert d == pytest.approx(1.3 - WT.PERSON_SPEED_M_S * 0.25) and d < NEAR


def test_the_arm_motion_bound_at_the_caps():
    # windowed (joints at the frame's capture, the scan's span covered): only the record's spacing is left
    assert WT.misregistration_m("head_depth", 0.3, 0.01) < 0.01
    assert WT.misregistration_m("lidar_rear", 1.5, 0.01) == pytest.approx(2.14 * 1.5 * 0.01)
    # without the window a scan smears the arm 0.32 m at 1.5 rad/s: it would read as a person
    assert WT.misregistration_m("lidar_rear", 1.5, 0.0, windowed=False) > 0.3


def test_the_stamp_clock_holds_its_offset_so_a_repeat_is_the_same_frame():
    from roplay.rally.robot_rig import StampClock

    c = StampClock(time.monotonic)
    ns = time.time_ns() - 30_000_000
    a = c(ns)
    for _ in range(50):
        assert c(ns) == a


def test_the_sense_loop_takes_each_frame_once():
    from roplay.rally.robot_rig import SenseLoop

    calls = {"head": 0, "lidar": 0}

    class W:
        shoulder = np.zeros(3)
        latest = {"head_depth": (0, []), "lidar_front": (0, [])}

        def update(self, *a, **k):
            calls["head"] += 1
            return []

        def update_points(self, *a, **k):
            calls["lidar"] += 1
            return []

    t = {"now": 10.0}

    class S:
        def joints(self):
            return {"j": t["now"]}

        def head_depth(self):  # 30 Hz, the stamp jittering by microseconds on each read (as on the Thor)
            return math.floor(t["now"] * 30) / 30 + np.random.uniform(0, 5e-6), np.zeros((4, 4), np.uint16)

        def lidar(self, name):
            return math.floor(t["now"] * 10) / 10 + np.random.uniform(0, 5e-6), np.zeros((3, 3))

    loop = SenseLoop(S(), W(), lambda: (None, None), lidars=("lidar_front",), now=lambda: t["now"])
    for _ in range(100):  # 1 s at 100 Hz polling
        loop.step()
        t["now"] += 0.01
    assert 29 <= calls["head"] <= 31 and 9 <= calls["lidar"] <= 11
    assert loop.record.gap_s() == pytest.approx(0.01) and set(loop.age) == {"head_depth", "lidar_front"}


def test_the_joint_record_gives_the_joints_at_a_capture_and_across_a_scan():
    from roplay.rally.robot_rig import JointRecord

    r = JointRecord()
    for k in range(20):
        r.note(k * 0.01, {"j": float(k)})
    assert r.at(0.052)["j"] == 5.0
    win = r.window(0.05, 0.15)
    assert [q["j"] for q in win] == [float(k) for k in range(5, 16)]


# --- the scene mask, synthetic --------------------------------------------------------------------------------------
def _frames(src, n, extra=lambda k: np.zeros((0, 3)), seed=0):
    """LiDAR-like frames in base_link: a still post by the robot (0.6 m out, 0.5 m tall) hit sparsely, plus extra(k)."""
    rng = np.random.default_rng(seed)
    post = np.c_[rng.uniform(0.0, 0.03, 200), np.full(200, -0.6), rng.uniform(0.4, 0.9, 200)]
    out = []
    for k in range(n):
        keep = rng.random(len(post)) < 0.5
        pts = np.vstack([post[keep] + rng.normal(0, 0.005, (keep.sum(), 3)), extra(k)])
        out.append(Frame(src, k * 0.1, k * 0.1 + 0.11, pts, {}))
    return out


def _lidar_watch():
    table = TableFrame.behind_end(standoff=0.6)
    sh = table.to_table(np.array([0.1, -0.25, 1.1]))
    return PersonWatch(sh, table, sources=("lidar_front",), robot_mask=False)


def test_the_mask_learns_a_still_thing_and_still_sees_a_person_next_to_it():
    w = _lidar_watch()
    mask, why = SM.learn_from_frames(w, _frames("lidar_front", 60))
    assert mask is not None, why
    post = _frames("lidar_front", 1, seed=5)[0].data
    w.scene_mask = None
    assert w.find_points(post, {}, source="lidar_front", min_points=8, min_extent=0.15)  # unmasked: a "person"
    w.scene_mask = mask
    assert not w.find_points(post, {}, source="lidar_front", min_points=8, min_extent=0.15)
    body = person_points((0.02, -0.78), spacing=0.06)  # standing against the post, partly in its cells
    assert mask.drop("lidar_front", body).any()
    pts = w.find_points(np.vstack([post, body]), {}, source="lidar_front", min_points=8, min_extent=0.15)
    assert pts and min(np.linalg.norm(q.pos_table_m - w.shoulder) for q in pts) < NEAR


def test_the_capture_refuses_a_mover_a_still_person_and_a_mask_too_big(monkeypatch):
    w = _lidar_watch()

    def walker(k):  # someone crossing 0.8 m from the shoulder during the capture
        return person_points((0.45 - 0.01 * k, 0.6 - 0.02 * k), spacing=0.06)

    assert SM.learn_from_frames(w, _frames("lidar_front", 60, walker))[0] is None

    def stays_half(k):  # someone standing still for the first half, then gone
        return person_points((0.3, 0.45), spacing=0.06) if k < 30 else np.zeros((0, 3))

    m, why = SM.learn_from_frames(w, _frames("lidar_front", 60, stays_half))
    assert m is None and "moved" in why, why
    m, why = SM.learn_from_frames(w, _frames("lidar_front", 60, lambda k: person_points((0.3, 0.45), spacing=0.06)))
    assert m is None and "person-sized" in why, why
    monkeypatch.setattr(SM, "MAX_NEAR_FRAC", 1e-5)
    m, why = SM.learn_from_frames(w, _frames("lidar_front", 60))
    assert m is None and "stop sphere" in why, why
    assert SM.learn_from_frames(w, _frames("lidar_front", 5))[0] is None  # too short
