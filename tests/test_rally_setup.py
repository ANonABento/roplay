"""12-13, the setup step: auto setup at a table (roplay.rally.table_setup) and the head's view / tracker
(roplay.rally.head_view), the moving-head pieces of the robot's eye (StereoTracker head_at, HeadPoseRecord)."""

import math

import numpy as np
import pytest

from roplay.rally import table_setup as ts
from roplay.rally.geometry import TableFrame


def test_robot_pose_round_trips_the_placement():
    t = TableFrame.behind_end(standoff=0.9, y=0.12, base_z=-0.7, yaw=math.radians(8))
    p = ts.robot_pose(t)
    assert p["x"] == pytest.approx(-1.37 - 0.9) and p["y"] == pytest.approx(0.12)
    assert math.degrees(p["yaw"]) == pytest.approx(8.0)


def test_advice_says_where_to_roll_in_the_robots_own_frame():
    tgt = {"standoff": 0.764, "y": 0.30, "yaw": 0.0}
    # square to the table, 30 cm right of the spot and 20 cm too far back: roll left and forward
    ok, say, mv = ts.advice({"x": -1.37 - 0.964, "y": 0.0, "yaw": 0.0}, tgt)
    assert not ok and "30 centimetres left" in say and "20 centimetres forward" in say
    assert mv["left"] == pytest.approx(0.30) and mv["fwd"] == pytest.approx(0.20)
    # turned 10 deg left on the spot: turn right
    ok, say, _ = ts.advice({"x": -1.37 - 0.764, "y": 0.30, "yaw": math.radians(10)}, tgt)
    assert not ok and "turn 10 degrees right" in say
    # within the tolerance: no move
    ok, say, _ = ts.advice({"x": -1.37 - 0.78, "y": 0.32, "yaw": math.radians(1)}, tgt)
    assert ok
    # the torso's shoulder shift moves the target: a crouch that puts the shoulder 6 cm forward wants the base back
    ok, _, mv = ts.advice({"x": -1.37 - 0.764, "y": 0.30, "yaw": 0.0}, tgt, shoulder_dx=0.06)
    assert not ok and mv["fwd"] == pytest.approx(-0.06)


def test_session_file_round_trip(tmp_path):
    t = TableFrame.behind_end(standoff=0.8, y=0.3, base_z=-0.72, yaw=0.05)
    res = ts.SetupResult(True, t, np.zeros((4, 3)), 0.77, 0.151, "fit", ts.robot_pose(t), True, "ok", {}, {"a": 0.1})
    f = tmp_path / "s.json"
    ts.write_session(f, res, extra={"truth": {"x": 1.0}})
    t2 = ts.session_table(f)
    assert np.allclose(t2.R, t.R, atol=1e-6) and np.allclose(t2.t, t.t, atol=1e-5)
    assert ts.load_session(f)["truth"] == {"x": 1.0}
    assert ts.session_table(tmp_path / "none.json") is None  # no file: the caller's fallback


def test_net_height_from_points_over_the_middle_line():
    t = TableFrame.behind_end(standoff=0.8, y=0.3, base_z=-0.72)
    rng = np.random.default_rng(0)
    net = np.c_[rng.uniform(-0.004, 0.004, 400), rng.uniform(-0.7, 0.7, 400), rng.uniform(0.0, 0.1525, 400)]
    top = np.c_[rng.uniform(-1.3, 1.3, 2000), rng.uniform(-0.7, 0.7, 2000), rng.normal(0, 0.002, 2000)]
    pts = np.array([t.to_base(p) for p in np.r_[net, top]])
    assert ts.net_height(pts, t) == pytest.approx(0.1525, abs=0.01)
    assert ts.net_height(pts[400:], t) is None  # no net seen


def test_stance_for_table_keeps_the_shoulder_height_over_the_top():
    from roplay.embodiment.profile import load_profile

    prof = load_profile("agibot_g2_omnipicker")
    q0, dz0, _ = ts.stance_for_table(prof, 0.76)
    assert dz0 == pytest.approx(0.0, abs=0.006)
    lean0 = q0[ts.TORSO_KNEE] + q0[ts.TORSO_HIP]
    for h in (0.73, 0.79):
        q, dz, _ = ts.stance_for_table(prof, h)
        if h < 0.76:
            assert dz == pytest.approx(h - 0.76, abs=0.006)
        else:  # rising: the knee-like joint straightens toward its limit, the shoulder gains ~2.3 of the 3 cm (12-13)
            assert 0.02 <= dz <= h - 0.76 + 0.006
        assert q[ts.TORSO_KNEE] + q[ts.TORSO_HIP] == pytest.approx(lean0)  # the trunk's lean (and the level head) kept
        for j in (ts.TORSO_KNEE, ts.TORSO_HIP):
            lo, hi = prof.safe_range(j)
            assert lo < q[j] < hi


@pytest.fixture(scope="module")
def twin():
    from roplay.embodiment.profile import load_profile
    from roplay.rally.natural import stance_posture
    from roplay.rally.twin import RallyTwin

    return RallyTwin(seed=0, stand_name="rally_stand", contact="published", standoff=0.764,
                     posture={**stance_posture(load_profile("agibot_g2_omnipicker")), "idx11_head_joint1": -0.20})


def test_twin_setup_finds_a_moved_raised_table_and_says_where_to_go(twin):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from types import SimpleNamespace

    import rally_setup_eval as rse

    r = rse.trial(7, twin, SimpleNamespace(reach=False, session_dir=None))
    assert r["final"]["placement_ok"]
    e = r["final"]["err"]
    assert e["pos_err_m"] < 0.02 and abs(e["yaw_err_deg"]) < 1.0 and abs(e["height_err_m"]) < 0.01
    assert abs(r["final"]["height_match_err_m"]) < 0.01
    assert all(x["timing"]["total_s"] < 15.0 for x in r["rounds"])
    assert "roll me" in r["rounds"][0]["say"]  # it started 40 cm-ish off: it asked to be moved


def test_fov_and_head_aim(twin):
    from roplay.rally import head_view as hv

    fk = hv.HeadFK(twin.robot, twin.table)
    q = dict(zip(hv.HEAD_JOINTS, twin.robot.joint_positions(list(hv.HEAD_JOINTS))))
    T = fk.head_T(q)
    o = T[:3, 3]
    ahead = o + 2.0 * (T @ fk.rig.left.T_head)[:3, 2]  # 2 m along the left camera's optical axis
    assert fk.in_both(ahead, T)
    assert not fk.in_both(o - 1.0 * (T @ fk.rig.left.T_head)[:3, 2], T)  # behind the head
    lo, hi = hv.head_range(twin.robot.profile)
    aim = hv.HeadAim(fk, q, vmax=1.0, amax=10.0, lo=lo, hi=hi)
    target = np.array([0.5, -0.5, 0.2])
    qa = aim.joints_for(target, aim.cmd)
    Ta = fk.head_T({**q, **qa})
    assert fk.in_both(target, Ta)
    pc = np.linalg.inv(Ta @ fk.rig.left.T_head) @ np.append(target, 1)
    assert abs(pc[0] / pc[2]) < 0.01 and abs(pc[1] / pc[2]) < 0.01  # on the optical axis
    # the limiter: never over vmax, never a speed change over amax per period, lands on the target
    aim.target = qa
    v_prev, dt = 0.0, 0.01
    for _ in range(300):
        before = dict(aim.cmd)
        aim.step(dt)
        v = (aim.cmd[hv.HEAD_YAW] - before[hv.HEAD_YAW]) / dt
        assert abs(v) <= 1.0 + 1e-6 and abs(v - v_prev) <= 10.0 * dt + 1e-6
        v_prev = v
    assert aim.cmd[hv.HEAD_YAW] == pytest.approx(qa[hv.HEAD_YAW], abs=1e-3)


def test_head_pose_record_interpolates_at_the_camera_stamp(twin):
    from roplay.rally.robot_rig import HeadPoseRecord, head_pose_table

    clock = {"t": 0.0, "yaw": 0.0}
    base = {j: 0.0 for j in twin.robot.profile.joints}
    rec = HeadPoseRecord(lambda: {**base, "idx11_head_joint1": clock["yaw"]}, lambda: clock["t"], twin.table)
    for k in range(5):
        clock["t"], clock["yaw"] = k * 0.01, k * 0.01  # 1 rad/s
        rec.note()
    assert rec.joints_at(0.025)["idx11_head_joint1"] == pytest.approx(0.025)
    assert np.allclose(rec(0.025), head_pose_table({**base, "idx11_head_joint1": 0.025}, twin.table))
    assert rec.joints_at(9.0)["idx11_head_joint1"] == pytest.approx(0.04)  # past the record: the last held


def test_stereo_tracker_prediction_survives_a_head_turn():
    """The short track is kept in the table frame: after the head turns, the next frame's predicted ball (in that
    frame's camera) is still where the ball will be."""
    from roplay.rally.stereo import StereoTracker
    from roplay.rally.stereo_sim import sim_rig

    rig = sim_rig()
    T0 = np.eye(4)
    T0[:3, 3] = [-2.0, 0.3, 0.5]
    tr = StereoTracker(rig, T0)
    p, v = np.array([0.0, 0.0, 0.3]), np.array([-3.0, 0.1, 0.5])
    tr.last = (0.0, p, v)
    c, s = math.cos(0.3), math.sin(0.3)
    T1 = T0.copy()
    T1[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    tr.set_head(T1)
    pred_cam = tr._predict(0.03)
    pred_table = tr.T_cam_table[:3, :3] @ pred_cam + tr.T_cam_table[:3, 3]
    want = p + v * 0.03 + 0.5 * np.array([0, 0, -9.81]) * 0.03 ** 2
    assert np.allclose(pred_table, want, atol=1e-9)


def test_play_rally_robot_setup_stage_on_the_twin(tmp_path, monkeypatch):
    """`play_rally_robot.py setup --twin`: on the spot it passes every line and writes the session file; wheeled off
    the spot it says where to roll it."""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "DATA", tmp_path)
    assert prr.main(["setup", "--twin", "--twin-standoff", "0.764", "--twin-y", "0.30", "--twin-yaw-deg", "0"]) == 0
    run = sorted(tmp_path.glob("ping_pong/*_setup"))[-1]
    assert (run / "session_cal.json").exists() and json.loads((run / "summary.json").read_text())["pass"]
    assert prr.session_path("latest") == run / "session_cal.json"
    assert prr.main(["setup", "--twin", "--twin-standoff", "0.95", "--twin-y", "0.05", "--twin-yaw-deg", "-8"]) == 1
    s = json.loads((sorted(tmp_path.glob("ping_pong/*_setup"))[-1] / "summary.json").read_text())
    assert "roll me" in s["say"] and "left" in s["say"]


def test_flight_corridor_is_served_balls_over_the_net_to_the_contact_plane():
    """12-17 (pp8): the corridor the head pick weighs: from the person's end over the net, a bounce on our half, on to
    the contact plane, one point per camera frame."""
    from roplay.rally.ballistics import NET_H, TABLE_X

    C = ts.flight_corridor(-1.42, (0.0, -0.3, 0.3))
    assert len(C) > 300
    assert C[:, 0].min() >= -1.42 and C[:, 0].max() <= TABLE_X + 0.5 + 1e-9
    at_net = C[np.abs(C[:, 0]) < 0.08]
    assert len(at_net) and at_net[:, 2].min() > NET_H  # over the net
    low = C[C[:, 2] < 0.04]
    assert len(low) and (low[:, 0] < 0).all()  # the bounces are on our half
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    assert np.median(step) < 0.4  # ~30 frames a second of a ball at a few m/s (between flights: jumps)


def test_head_pick_keeps_more_of_the_flight_corridor_in_view():
    """With the play points all seen either way, the corridor decides: the old tie-break (far corners, edge margin)
    left ~15 % of the corridor's frames out of a narrow image (pitched down to the near end); the corridor key ~2 %."""
    from roplay.rally.stereo import PinholeCam, StereoRig, pose

    def head_T_base(q):  # a simple pan-tilt head 1.3 m up (as the spot search test)
        y, p = q[ts.HEAD_YAW], q[ts.HEAD_PITCH]
        cy, sy, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        return pose(Rz @ Ry, [0.1, 0.0, 1.3])

    Rc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    rig = StereoRig(PinholeCam(1300, 1300, 959.5, 767.5, (1920, 1080), pose(Rc, [0, 0.03, 0])),
                    PinholeCam(1300, 1300, 959.5, 767.5, (1920, 1080), pose(Rc, [0, -0.03, 0])))
    lo = {ts.HEAD_YAW: -1.2, ts.HEAD_PITCH: -0.46}
    hi = {ts.HEAD_YAW: 1.2, ts.HEAD_PITCH: 0.46}
    table = TableFrame.behind_end(standoff=0.764, y=0.30, base_z=-0.72)
    Tt = np.eye(4)
    Tt[:3, :3], Tt[:3, 3] = table.R, table.t
    C = ts.flight_corridor(-1.42, (0.0, -0.3, 0.3))
    kp = ts.key_points(-1.42, (0.0, -0.3, 0.3))
    got = {}
    for name, c in (("old", None), ("corridor", C)):
        q, v = ts.pick_head(lambda q: Tt @ head_T_base(q), rig, kp, lo, hi, corridor=c)
        play = [m for k, m in v.items() if k.startswith(ts.PLAY_POINTS)]
        got[name] = (min(play), float(np.mean(ts.view_margins((Tt @ head_T_base(q))[None], rig, C)[0] >= 0)))
    assert got["old"][0] >= 0 and got["corridor"][0] >= 0  # every play point seen either way
    assert got["corridor"][1] >= 0.97 and got["corridor"][1] > got["old"][1] + 0.05


def test_camera_axis_reads_down_and_left():
    from roplay.rally.stereo import PinholeCam, StereoRig, pose

    Rc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # the camera looks along head +x
    rig = StereoRig(PinholeCam(1000, 1000, 960, 768, (1920, 1536), pose(Rc, [0, 0, 0])),
                    PinholeCam(1000, 1000, 960, 768, (1920, 1536), pose(Rc, [0, -0.06, 0])))
    p, y = 0.3, 0.2  # pitched down 0.3 rad, turned left 0.2 rad
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    down, left = ts.camera_axis(pose(Rz @ Ry, [0, 0, 1.0]), rig)
    assert down == pytest.approx(math.degrees(p), abs=0.1) and left == pytest.approx(math.degrees(y), abs=0.1)
