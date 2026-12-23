"""12-16 (pp6) sensing fixes from the 12-15 robot recordings: the ball colour, still scenery, lazy right view,
tracks that stand still, where a track may start, the fused table fit and its repeat line, the view-constrained spot.
Colour samples are the real head stereo's pixels (data/robot/pp_1215/*_sensors; numbers only, no footage here)."""

import numpy as np
import pytest

from roplay.rally import stereo
from roplay.rally.stereo import Blob, StaticMap, StereoTracker, orange_mask, orange_mask_1215

# RGB measured on 12-15 (20261216_150301_sensors, left view at 1/2): ball centres in flight, and the distractors
REAL_BALL = [(127, 94, 54), (117, 84, 49), (116, 79, 36), (134, 87, 30), (148, 111, 68), (132, 102, 66),
             (128, 87, 37), (127, 84, 31), (111, 75, 37)]
REAL_NOT_BALL = {"red paddle": (143, 59, 57), "red paddle centre": (142, 62, 61), "orange wall": (112, 67, 40), "skin arm": (79, 65, 57),
                 "hand": (95, 87, 77), "floor": (72, 69, 59), "dark chair": (67, 33, 22)}


def _px(rgb):
    return np.array([[rgb]], np.uint8)


def test_the_ball_colour_takes_the_real_ball_and_not_the_paddle_wall_or_skin():
    assert all(orange_mask(_px(c))[0, 0] for c in REAL_BALL)
    for name, c in REAL_NOT_BALL.items():
        assert not orange_mask(_px(c))[0, 0], name
    # the 12-15 rule: the paddle passed (the tracker sat on it), and it missed 4 of these 9 ball pixels
    assert orange_mask_1215(_px(REAL_NOT_BALL["red paddle"]))[0, 0]
    assert sum(bool(orange_mask_1215(_px(c))[0, 0]) for c in REAL_BALL) == 5
    # the twin's rendered ball (rgba 1 .55 .1, lit) and the test's synthetic orange
    assert orange_mask(_px((230, 130, 30)))[0, 0] and orange_mask(_px((200, 112, 22)))[0, 0]


def test_still_scenery_is_learned_and_a_moving_ball_is_not():
    sm = StaticMap()
    mask = np.zeros((96, 120), bool)
    mask[40:43, 50:70] = True  # a thin edge, flickering
    for k in range(12):
        m = mask.copy()
        m[41, 50 + k % 5] = False
        sm.update(m)
    assert sm.still(Blob(u=2 * 60, v=2 * 41, r_px=3, elong=4), 2)
    assert not sm.still(Blob(u=2 * 20, v=2 * 20, r_px=3, elong=1), 2)
    sm2 = StaticMap()
    for k in range(20):  # a ball crossing: a new spot every frame
        m = np.zeros((96, 120), bool)
        m[30:33, 5 * k:5 * k + 3] = True
        sm2.update(m)
    assert not any(sm2.still(Blob(u=2 * (5 * k + 1), v=62, r_px=2, elong=1), 2) for k in range(18))


def _ball_img(u, v, r=6, shape=(768, 960)):
    img = np.full(shape + (3,), 40, np.uint8)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    img[(xx - u) ** 2 + (yy - v) ** 2 <= r * r] = (200, 112, 22)
    return img


@pytest.fixture
def rig_T():
    from roplay.rally.stereo_sim import sim_rig

    rig = sim_rig()
    # head 1.4 m behind the robot's end line, 0.6 m over the top, looking along +x and a little down
    from roplay.rally.stereo import pose

    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return rig, pose(R, [-2.0, 0.0, 0.6])


def _views(rig, T_head_table, p_table, scale=2):
    """Rendered ball images (1/scale) of a table-frame point, both views."""
    out = []
    for cam in (rig.left, rig.right):
        Tc = T_head_table @ cam.T_head
        pc = Tc[:3, :3].T @ (np.asarray(p_table) - Tc[:3, 3])
        uv = cam.project(pc)[0]
        out.append(_ball_img(int(round((uv[0] + 0.5) / scale - 0.5)), int(round((uv[1] + 0.5) / scale - 0.5))))
    return out


def test_no_candidate_in_the_left_view_means_the_right_one_is_never_decoded(rig_T, monkeypatch):
    rig, T = rig_T
    calls = []
    real = stereo.decode
    monkeypatch.setattr(stereo, "decode", lambda img, s: calls.append(1) or real(img, s))
    tr = StereoTracker(rig, T)
    empty = np.full((1536, 1920, 3), 40, np.uint8)
    for k in range(5):
        assert tr.locate(k / 30, empty, empty) is None
    assert len(calls) == 5  # left only (arrays: nothing to decode in parallel)
    legacy = StereoTracker(rig, T, **stereo.LEGACY_1215)
    calls.clear()
    legacy.locate(0.0, empty, empty)
    assert len(calls) == 2


def test_a_ball_in_flight_is_tracked_and_a_ball_lying_still_is_dropped(rig_T):
    rig, T = rig_T
    tr = StereoTracker(rig, T, scale=1)
    up = lambda a: np.kron(a, np.ones((2, 2, 1), np.uint8))  # full-resolution frames
    seen = 0
    for k in range(10):  # a serve: 4 m/s toward the robot over the table
        t = k / 30
        L, R = _views(rig, T, [0.8 - 4 * t, 0.1, 0.25 + 0.5 * t - 4.9 * t * t])
        seen += tr.locate(t, up(L), up(R)) is not None
    assert seen >= 9
    L, R = _views(rig, T, [0.3, -0.2, 0.02])  # a ball lying on the table
    hits = [tr.locate(1.0 + k / 30, up(L), up(R)) is not None for k in range(40)]
    assert sum(hits[:stereo.STILL_DROP]) >= stereo.STILL_DROP - 1
    assert not any(hits[-20:])  # dropped, then skipped as scenery


def test_a_new_track_starts_only_over_the_table_or_the_servers_end():
    ok = StereoTracker.acquirable
    assert ok(np.array([1.0, 0.2, 0.3])) and ok(np.array([2.2, 0.0, 0.8])) and ok(np.array([-1.2, -0.5, 0.1]))
    assert not ok(np.array([0.5, -1.8, 0.0]))  # a counter beside the table (the 12-15 false tracks)
    assert not ok(np.array([0.5, 0.0, -0.3]))  # under the top


def _fit(R_yaw, centre, sides=(True, False)):
    from roplay.rally.geometry import TableFrame
    from roplay.rally.head_depth import TABLE_L, TABLE_W, TableFit

    c, s = np.cos(R_yaw), np.sin(R_yaw)
    Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])  # table axes in base
    R = Rb.T
    t = -R @ np.asarray(centre, float)
    tb = TableFrame(R, t)
    hx, hy = TABLE_L / 2, TABLE_W / 2
    corners = np.array([tb.to_base(p) for p in ([-hx, -hy, 0], [-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0])])
    return TableFit(tb, corners, sides, 100, 0.004)


def test_fused_table_fit_beats_its_looks_and_stays_rigid():
    from roplay.rally.head_depth import fuse_fits
    from roplay.rally.table_cal import check_drift
    from roplay.rally.config import load_rally

    rng = np.random.default_rng(0)
    truth = _fit(0.03, [2.1, -0.3, 0.72])
    looks = [_fit(0.03 + rng.normal(0, np.radians(0.6)), np.array([2.1, -0.3, 0.72]) + rng.normal(0, 0.012, 3))
             for _ in range(9)] + [None, None]
    f = fuse_fits(looks)
    cfg = load_rally()
    r = check_drift(truth.corners, f.corners, cfg)
    worst = max(check_drift(truth.corners, x.corners, cfg).shift_m for x in looks if x is not None)
    assert r.shift_m < 0.6 * worst and r.yaw_deg < 0.5
    assert np.allclose(f.table.R @ f.table.R.T, np.eye(3), atol=1e-9)
    assert np.linalg.norm(f.corners[1] - f.corners[0]) == pytest.approx(1.525, abs=1e-6)
    assert fuse_fits([None]) is None


def test_table_repeat_line_compares_fused_halves():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("prr", Path(__file__).resolve().parents[1] / "scripts/play_rally_robot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from roplay.rally.head_depth import fuse_fits

    rng = np.random.default_rng(1)
    looks = [_fit(rng.normal(0, np.radians(0.5)), np.array([2.1, -0.3, 0.72]) + rng.normal(0, 0.01, 3)) for _ in range(9)]
    looks[3] = None
    lines = m.table_lines(fuse_fits(looks), looks)
    assert lines["table_repeat"]["ok"], lines
    looks2 = looks[:2] + [None] * 7
    assert not m.table_lines(fuse_fits(looks2), looks2)["table_repeat"]["ok"]  # too few looks fit


def test_spot_search_keeps_the_target_when_it_sees_everything_and_moves_or_reports_when_not():
    from roplay.rally import table_setup as ts
    from roplay.rally.stereo import PinholeCam, StereoRig, pose

    def head_T_base(q):  # a head 1.3 m up, 0.1 m ahead of base, turned / pitched by q (a simple pan-tilt)
        y, p = q[ts.HEAD_YAW], q[ts.HEAD_PITCH]
        cy, sy, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        return pose(Rz @ Ry, [0.1, 0.0, 1.3])

    # camera looking along head +x (OpenCV: z forward = head x, x right = -head y, y down = -head z)
    Rc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    wide = lambda f: StereoRig(PinholeCam(f, f, 959.5, 767.5, (1920, 1536), pose(Rc, [0, 0.03, 0])),
                               PinholeCam(f, f, 959.5, 767.5, (1920, 1536), pose(Rc, [0, -0.03, 0])))
    lo = {ts.HEAD_YAW: -1.2, ts.HEAD_PITCH: -0.46}
    hi = {ts.HEAD_YAW: 1.2, ts.HEAD_PITCH: 0.46}
    tgt = {"standoff": 0.764, "y": 0.30, "yaw": 0.0}
    ch = ts.pick_spot(head_T_base, wide(800.0), tgt, -0.72, lo, hi, -1.42, (0.0, -0.3, 0.3))
    assert ch.sees_all_play and ch.cost_m == 0.0
    narrow = ts.pick_spot(head_T_base, wide(2600.0), tgt, -0.72, lo, hi, -1.42, (0.0, -0.3, 0.3))
    assert narrow.cost_m > 0.0 or not narrow.sees_all_play  # moved, or the best trade-off reported
    assert narrow.note
    calls = []
    reach = lambda table, posture: calls.append(1) or {"ok": len(calls) >= 2}
    ch2 = ts.pick_spot(head_T_base, wide(800.0), tgt, -0.72, lo, hi, -1.42, (0.0, -0.3, 0.3), reach=reach)
    assert ch2.cost_m > 0.0 and len(calls) == 2 and ch2.sees_all_play  # the target didn't reach: the next spot did
