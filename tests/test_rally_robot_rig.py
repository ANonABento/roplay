"""Robot-day pieces for ping pong (roplay.rally.robot_rig, scripts/play_rally_robot.py): the sensor
stamp clock, the GDK readers' decoding (fake GDK), the stage scripts' measures on synthetic flights,
and the `check` stage end to end on the twin."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.rally.robot_rig import LIDAR_STEP, GdkSensors, StampClock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import play_rally_robot as P  # noqa: E402


def test_the_stamp_clock_maps_wall_and_other_stamps_to_the_robot_clock():
    c = StampClock(lambda: 100.0)
    s = c(int((time.time() - 0.03) * 1e9))
    assert c.domain == "wall" and abs(s - 99.97) < 0.01
    c2 = StampClock(lambda: 100.0)
    assert abs(c2(int(5.0e9)) - 100.0) < 1e-9 and c2.domain == "other"  # transport floor taken as 0


def _fake_gdk(depth: np.ndarray, xyz: np.ndarray):
    CT = SimpleNamespace(kHeadDepth="D", kHeadColor="C")
    LT = SimpleNamespace(kLidarFront="F", kLidarBack="B")
    raw = np.zeros((len(xyz), LIDAR_STEP), np.uint8)
    raw[:, :12] = np.ascontiguousarray(xyz.astype("<f4")).view(np.uint8).reshape(len(xyz), 12)

    class Cam:
        def __init__(self, types):
            pass

        def get_latest_image(self, t, timeout):
            return SimpleNamespace(timestamp_ns=time.time_ns(), data=depth.astype("<u2").view(np.uint8).ravel(),
                                   width=depth.shape[1], height=depth.shape[0])

    class Lidar:
        def get_latest_pointcloud(self, t, timeout):
            return SimpleNamespace(timestamp_ns=time.time_ns(), data=raw.ravel(), point_step=LIDAR_STEP)

    robot = SimpleNamespace(get_joint_states=lambda: {"states": [{"name": "idx13_head_joint3", "position": 0.45}]})
    return SimpleNamespace(CameraType=CT, LidarType=LT, Camera=Cam, Lidar=Lidar), robot


def test_the_gdk_readers_decode_depth_and_lidar():
    depth = (np.arange(400 * 640, dtype=np.uint32) % 4000).astype(np.uint16).reshape(400, 640)
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.5], [0.0, 0.0, 0.0]])  # the last: no return
    g, robot = _fake_gdk(depth, xyz)
    s = GdkSensors(g, robot, now=lambda: 10.0)
    t, d = s.head_depth()
    assert np.array_equal(d, depth) and abs(t - 10.0) < 0.05
    assert s.joints() == {"idx13_head_joint3": 0.45}
    _, pts = s.lidar("lidar_front")
    from roplay.perception.lidar import mount_transform
    from roplay.rally.head_depth import _robot

    T = mount_transform(_robot().P, "lidar_front")
    assert len(pts) == 2 and np.allclose(pts[0], T[:3, :3] @ [1, 0, 0] + T[:3, 3], atol=1e-5)


def _flight(seed=0, sigma=0.005):
    rng = np.random.default_rng(seed)
    seen = []
    t0 = 0.0
    for f in range(4):  # four throws, 0.6 s each, 30 Hz, a frame missed now and then
        p0, v0 = np.array([1.2, 0.1 * f, 0.4]), np.array([-4.0, 0.2, 1.0])
        for k in range(18):
            t = k / 30
            p = p0 + v0 * t + np.array([0, 0, -4.9 * t * t])
            ob = None if rng.random() < 0.08 else SimpleNamespace(pos_table_m=p + rng.normal(0, sigma, 3))
            seen.append((t0 + t, ob))
        t0 += 2.0
    return seen


def test_the_stage_measures_on_synthetic_flights():
    seen = _flight()
    fc = P.flight_coverage(seen)
    assert fc["flights"] == 4 and 0.85 < fc["frac"] < 0.99
    res = P.flight_residuals(seen, np.array([-1.9, 0.3, 0.9]))
    est = [v["median_mm"] for v in res.values()]
    assert all(4.0 < e < 12.0 for e in est), res  # 3D noise of 5 mm per axis: ~8 mm


def test_the_check_stage_passes_on_the_twin(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DATA", tmp_path)
    try:
        rc = P.main(["check", "--twin"])
    except Exception as e:  # no offscreen GL here
        pytest.skip(f"no renderer: {e}")
    assert rc == 0
    assert list(tmp_path.glob("ping_pong/*_check/stereo_calib.json"))


def _fake_thor(monkeypatch):
    """Stub g2common (its gdk()) and motion_gate, with a fake GDK serving twin-rendered frames in the
    GDK's own formats, so the scripts' robot branch (not --twin) runs on the Mac. Frames are rendered
    once here (GL contexts are per thread; the scripts read the GDK from their own threads) and served
    with fresh stamps at the robot's rates."""
    import contextlib
    import json
    import types

    from roplay.perception.lidar import mount_transform
    from roplay.rally.head_depth import _robot
    from roplay.rally.stereo_sim import SIM_K, HeadDepthRenderer, StereoRenderer, jpeg, sim_rig
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, stand_name="rally_stand")
    names = list(tw.robot.profile.joints)
    joints = dict(zip(names, tw.robot.joint_positions(names)))
    try:
        stereo = StereoRenderer(tw.scene, sim_rig(), tw.head_pose_table())
        depth = HeadDepthRenderer(tw.table, joints)
    except Exception as e:  # no offscreen GL
        pytest.skip(f"no renderer: {e}")
    ext = json.loads(P.EXTRINSICS_FILE.read_text())
    L, R = stereo.render((2.0, 0.2))
    dd = depth.render()
    pre = {"sl": (jpeg(L), 1920, 1536), "sr": (jpeg(R), 1920, 1536),
           "depth": (dd.astype("<u2").view(np.uint8).ravel(), dd.shape[1], dd.shape[0]), "color": (b"\xff\xd8", 640, 400)}
    scans = {}
    for name in ("lidar_front", "lidar_rear"):
        pb = depth.lidar(tw.table, name)
        T = np.linalg.inv(mount_transform(_robot().P, name))
        ps = np.ascontiguousarray((pb @ T[:3, :3].T + T[:3, 3]).astype("<f4"))
        raw = np.zeros((len(ps), LIDAR_STEP), np.uint8)
        raw[:, :12] = ps.view(np.uint8).reshape(len(ps), 12)
        scans[name] = raw.ravel()

    # 12-16: a few distinct depth frames (a real camera's frames differ: the table calibration fits looks one by one)
    rng = np.random.default_rng(0)
    depths = [(np.clip(dd.astype(int) + rng.integers(-2, 3, dd.shape) * (dd > 0), 0, 65535).astype("<u2").view(np.uint8)
               .ravel(), dd.shape[1], dd.shape[0]) for _ in range(4)]

    def image(kind):
        ns = int(int(time.time() * 30) / 30 * 1e9)  # a new frame every 1/30 s
        data, w, h = depths[(ns // 33_333_333) % 4] if kind == "depth" else pre[kind]
        return types.SimpleNamespace(timestamp_ns=ns, data=data, width=w, height=h)

    class Camera:
        def __init__(self, types_=None):
            pass

        def get_latest_image(self, t, timeout):
            return image(t)

        def get_nearest_image(self, t, ns, timeout_ms):
            return image(t)

        def get_camera_intrinsic(self, t):
            return types.SimpleNamespace(intrinsic=SIM_K["intrinsic"], distortion=list(SIM_K["distortion"]) + [0, 0, 0])

    class Lidar:
        def get_latest_pointcloud(self, t, timeout):
            return types.SimpleNamespace(timestamp_ns=int(time.time() * 10) * 10 ** 8, data=scans[t], point_step=LIDAR_STEP)

    class TF:
        def get_tf_from_sensor(self, k):
            e = ext[k]
            return types.SimpleNamespace(translation=types.SimpleNamespace(**dict(zip("xyz", e["t"]))),
                                         rotation=types.SimpleNamespace(**dict(zip("xyzw", e["q_xyzw"]))))

    class Robot:
        def get_joint_states(self):
            return {"states": [{"name": n, "position": v} for n, v in joints.items()]}

    g = types.SimpleNamespace(CameraType=types.SimpleNamespace(kHeadDepth="depth", kHeadColor="color", kHeadStereoLeft="sl",
                                                               kHeadStereoRight="sr"),
                              LidarType=types.SimpleNamespace(kLidarFront="lidar_front", kLidarBack="lidar_rear"),
                              SensorExtrinsicType=types.SimpleNamespace(**{k: k for k in ext if k.startswith("k")}),
                              Camera=Camera, Lidar=Lidar, TF=TF, Robot=Robot)
    g2c = types.ModuleType("g2common")
    g2c.gdk = contextlib.contextmanager(lambda: (yield g))
    mg = types.ModuleType("motion_gate")
    mg.state = lambda: None
    monkeypatch.setitem(sys.modules, "g2common", g2c)
    monkeypatch.setitem(sys.modules, "motion_gate", mg)
    # the fake GDK lives in this process only: the threads path (sense_procs' own tests cover the process path)

    monkeypatch.setattr(P, "SENSE_PROCS", False)
    # 12-17 (pp8): the fake robot's stereo is the TF's (its rendered pair has the 6.04 cm baseline): its stored baseline
    import tempfile

    from roplay.rally import stereo_refine

    bf = Path(tempfile.mkdtemp(prefix="pp8_baseline_")) / "stereo_baseline.yaml"
    bf.write_text("verify_tol_m: 0.005\nrobots:\n  fake:\n    baseline_m: 0.0604\n")
    monkeypatch.setattr(stereo_refine, "BASELINE_FILE", bf)
    monkeypatch.setenv("ROPLAY_ROBOT", "fake")
    return tw


def test_check_fails_loudly_when_the_stored_baseline_disagrees(tmp_path, monkeypatch):
    """12-17 (pp8): the stored baseline goes into stereo_calib.json; check verifies it against the head depth camera
    and fails (never falls back to the TF) when they disagree, or when this robot has none stored."""
    import json

    from roplay.rally import stereo_refine

    _fake_thor(monkeypatch)
    monkeypatch.setattr(P, "DATA", tmp_path)
    bf = tmp_path / "baseline.yaml"
    bf.write_text("verify_tol_m: 0.005\nrobots:\n  fake:\n    baseline_m: 0.1027\n")  # the fake's pair is 6.04 cm
    monkeypatch.setattr(stereo_refine, "BASELINE_FILE", bf)
    assert P.main(["check"]) == 1
    run = sorted(tmp_path.glob("ping_pong/*_check"))[-1]
    s = json.loads((run / "summary.json").read_text())["lines"]["stereo_scale"]
    assert not s["ok"] and "DISAGREES" in s["value"]["why"]
    assert json.loads((run / "stereo_calib.json").read_text())["metric_baseline_m"] == 0.1027  # applied, flagged
    monkeypatch.setenv("ROPLAY_ROBOT", "unknown")
    assert P.main(["check"]) == 1
    s = json.loads((sorted(tmp_path.glob("ping_pong/*_check"))[-1] / "summary.json").read_text())["lines"]["stereo_scale"]
    assert "NO STORED BASELINE" in s["value"]["why"]


def test_check_applies_and_verifies_a_stored_yaw(tmp_path, monkeypatch):
    """12-18 (pp9-bounce): a robot stored as baseline + right yaw: check writes both into stereo_calib.json and
    verifies the disparity offset they leave against the head depth camera; the fake's pair has no yaw, so a stored
    0 passes and a stored 15 mrad fails loudly (never a silent fallback)."""
    import json

    from roplay.rally import stereo_refine

    _fake_thor(monkeypatch)
    monkeypatch.setattr(P, "DATA", tmp_path)
    bf = tmp_path / "baseline.yaml"
    for yaw, ok in ((0.0, True), (15.0, False)):
        bf.write_text(f"verify_tol_yaw_mrad: 8.0\nrobots:\n  fake:\n    baseline_m: 0.0604\n    right_yaw_mrad: {yaw}\n")
        monkeypatch.setattr(stereo_refine, "BASELINE_FILE", bf)
        P.main(["check"])
        run = sorted(tmp_path.glob("ping_pong/*_check"))[-1]
        s = json.loads((run / "summary.json").read_text())["lines"]["stereo_scale"]
        res = s["value"]["measured"]["yaw_residual_mrad"]
        assert s["ok"] is ok and (abs(res) < 3.0 if ok else res < -8.0), s
        c = json.loads((run / "stereo_calib.json").read_text())
        assert abs(c["right_yaw_rad"] - yaw * 1e-3) < 1e-9 and c["metric_baseline_m"] == 0.0604
        if not ok:
            assert "DISAGREES" in s["value"]["why"]


def test_the_robot_branch_runs_on_a_fake_thor(tmp_path, monkeypatch):
    """check + sensors through the GDK code path (not --twin): calibration read from the GDK and saved,
    the table found, stereo pairs flowing and recorded, nobody reported near the arm, no thread errors."""
    import json

    _fake_thor(monkeypatch)
    monkeypatch.setattr(P, "DATA", tmp_path)
    assert P.main(["check"]) == 0
    P.main(["sensors", "--yes", "--secs-clear", "3", "--secs-walk", "1"])
    s = json.loads(next(tmp_path.glob("ping_pong/*_sensors/summary.json")).read_text())
    L = s["lines"]
    assert L["table_found"]["ok"] and L["table_repeat"]["ok"] and L["table_drift"]["ok"], L
    assert L["unpaired_frac"]["ok"] and L["false_person_frac"]["ok"] and "stereo_errors" not in L, L
    assert s["stamp_clock"] == "wall" and not s["sense_errors"], s
    assert len(list(tmp_path.glob("ping_pong/*_sensors/stereo/*_l.jpg"))) >= 30


def test_the_motion_stages_robot_branch_runs_on_a_fake_thor(tmp_path, monkeypatch):
    """glide + zone through the robot branch (not --twin), RealG2 stood in for by the twin's simulated arm:
    the stages run to their summaries without crashing (with nobody typing or walking in, the stop lines
    and the zone calls fail -- that's expected here)."""
    import json
    import types

    tw = _fake_thor(monkeypatch)
    monkeypatch.setattr(P, "DATA", tmp_path)
    arm = tw.robot
    arm.stops, arm._servo = [], None
    arm.receipt = lambda: {"ok": arm.health() == [], "violations": [], "top_speed_rad_s": 0.3, "speed_cap_rad_s": 0.315,
                           "ticks_near_watchdog": 0, "health_after": arm.health()}
    rg = types.ModuleType("real_g2")
    rg.RealG2 = lambda gdk_robot, scene: arm
    monkeypatch.setitem(sys.modules, "real_g2", rg)

    class Keys:  # every prompt: Enter; every question: "x" (no fair shot)
        rally, stop_t = None, None

        def input(self, prompt):
            return "x" if "touch" in prompt else ""

    monkeypatch.setattr(P, "_STDIN", Keys())
    monkeypatch.setattr(P, "WATCH_KEEP_S", 1e9)  # the stand-in arm's clock isn't wall time: the watch would read stale
    assert P.main(["check"]) == 0
    P.main(["glide"])
    s = json.loads(next(tmp_path.glob("ping_pong/*_glide/summary.json")).read_text())
    L = s["lines"]
    assert {"stop: stop word", "stop: person", "stop: gate refusal", "stop: console pause", "min_table_clear_m",
            "robot_receipt"} <= set(L), L
    assert L["stop: gate refusal"]["ok"] and L["robot_receipt"]["ok"] and not any(e[0] == "ended" for e in s["log"]), s["log"]
    assert L["min_table_clear_m"]["ok"] and sum(e[1] == "done" for e in s["log"]) >= 5, s["log"]  # it really glided
    P.main(["zone", "--points", "2"])
    z = json.loads(next(tmp_path.glob("ping_pong/*_zone/summary.json")).read_text())
    assert len(z["points"]) == 2 and not any("ended" in r for r in z["points"]), z["points"]
    # K8: the stage-2 clearance is measured during the holds -- sampled, finite near the table, >= 10 cm
    zl = z["lines"]
    assert "ticks sampled" in zl["min_table_clear_m"]["value"] and not zl["min_table_clear_m"]["value"].startswith("inf")
    assert zl["min_table_clear_m"]["ok"] and zl["min_table_distance_m"]["ok"], zl
    assert 0.10 <= float(zl["min_table_distance_m"]["value"]) < 1.0


def test_clearance_lines_need_samples_and_read_never_over_the_table_right():
    inf = float("inf")
    L = P.clearance_lines({"n": 0, "table": inf, "near": inf, "net": inf})
    assert not L["min_table_clear_m"]["ok"] and not L["min_table_distance_m"]["ok"]  # nothing sampled: no pass
    L = P.clearance_lines({"n": 500, "table": inf, "near": 0.14, "net": 0.4})  # the zones: behind the end line
    assert L["min_table_clear_m"]["ok"] and "never over the table" in L["min_table_clear_m"]["value"]
    assert L["min_table_distance_m"]["ok"]
    L = P.clearance_lines({"n": 500, "table": 0.08, "near": 0.08, "net": 0.4})
    assert not L["min_table_clear_m"]["ok"] and not L["min_table_distance_m"]["ok"]


def test_the_twin_samples_the_paddle_near_the_table_during_rung0_holds():
    """K8: rung 0's paddle never goes over the table (the zones are behind the end line) -- the summary's
    over-table clearance is +inf by definition; the distance to the table's body is measured every tick."""
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=3)
    tw.rally.play_point("middle")
    assert tw.clear_samples > 100 and 0.10 <= tw.min_table_distance < 0.5
