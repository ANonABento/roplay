"""Stage R1 measurement kit (roplay.rally.r1_kit, ball_calib's rubber fit, scripts/rally_r1_kit.py): every fit
recovers known numbers from twin / synthetic data. Nothing here touches a robot."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.rally import ball_physics as bp
from roplay.rally.schemas import BallObservation

ROOT = Path(__file__).resolve().parents[1]


def test_table_fit_recovers_the_published_table():
    from roplay.rally.ball_calib import calibrate_table, twin_tracks

    _, rep = calibrate_table(twin_tracks("published", 16, seed=3))
    t = bp.BallParams()
    assert rep["events"] >= 12
    e245 = rep["table_e0"] - rep["table_e_slope"] * 2.45
    assert abs(e245 - (t.table_e0 - t.table_e_slope * 2.45)) < 0.04
    assert abs(rep["table_mu"] - t.table_mu) < 0.08
    assert rep["e_resid_std"] < 0.05 and rep["flight_fit_rms_mm_median"] < 12


def _blade():
    c = np.array([-1.45, 0.3, 0.25])
    n = np.array([np.cos(np.radians(10)), 0.0, np.sin(np.radians(10))])
    x = np.array([0.0, 1.0, 0.0])
    return c, np.column_stack([x, np.cross(n, x), n])


def test_rubber_fit_recovers_the_published_rubber():
    """Tosses at a still blade in the published scene, seen at 30 Hz with range noise -> e and grip."""
    from roplay.rally.ball_calib import fit_rubber, surface_events
    from roplay.rally.r1_kit import rubber_tosses, scene_tracks
    from roplay.sim.ping_pong_scene import PingPongScene

    sc = PingPongScene(contact="published")
    c, R = _blade()
    sc.set_paddle(c, R)
    sc.hold_paddle()
    rng = np.random.default_rng(0)
    head = np.array([-1.95, 0.30, 0.75])
    tracks = scene_tracks(sc, rubber_tosses(rng, c, R[:, 2], R, 20), 30.0,
                          lambda p: 0.002 + 0.001 * float(np.linalg.norm(p - head)) ** 2, rng, t_max=0.9)
    ev = surface_events(tracks, c, R, bp.BallParams())
    rep = fit_rubber(ev, bp.BallParams())
    t = bp.BallParams()
    assert rep["events"] >= 15
    for v in (2.0, 3.0, 4.0):  # restitution over the speeds tossed
        assert abs((rep["paddle_e0"] - rep["paddle_e_slope"] * v) - (t.paddle_e0 - t.paddle_e_slope * v)) < 0.04
    assert abs(rep["paddle_et0"] - t.paddle_et0) < 0.12
    assert abs(rep["face_offset_mm_median"]) < 5  # the fitted paths meet on the (right) face


def test_rubber_face_check_sees_a_wrong_paddle_model():
    """The face check: the modelled face 2 cm off the real one shows as a ~2 cm offset (stage 1a's mount)."""
    from roplay.rally.ball_calib import fit_rubber, surface_events
    from roplay.rally.r1_kit import rubber_tosses, scene_tracks
    from roplay.sim.ping_pong_scene import PingPongScene

    sc = PingPongScene(contact="published")
    c, R = _blade()
    sc.set_paddle(c, R)
    sc.hold_paddle()
    rng = np.random.default_rng(1)
    tracks = scene_tracks(sc, rubber_tosses(rng, c, R[:, 2], R, 12), 30.0, lambda p: 0.002, rng, t_max=0.9)
    rep = fit_rubber(surface_events(tracks, c - 0.02 * R[:, 2], R, bp.BallParams()), bp.BallParams(), boot=0)
    assert rep["face_offset_mm_median"] > 12


def test_fit_lag_finds_a_known_delay():
    from roplay.rally.r1_kit import fit_lag

    t = np.arange(0, 6, 0.01)
    rng = np.random.default_rng(0)
    cmd = np.column_stack([0.3 * np.sin(1.3 * t + k) * np.sin(0.7 * t) ** 2 for k in range(3)])  # smooth, as commands are
    tau = 0.042
    meas = np.column_stack([np.interp(t - tau, t, cmd[:, k]) + 0.01 * k for k in range(3)])  # + a static sag
    meas += rng.normal(0, 2e-4, meas.shape)
    r = fit_lag(t, cmd, meas, ["a", "b", "c"])
    assert abs(r["lag_ms"] - 42) < 3
    assert all(abs(j["gain"] - 1) < 0.1 for j in r["joints"].values())


def test_fit_time_offset_finds_the_camera_stamp_error():
    from roplay.rally.r1_kit import fit_time_offset

    t = np.arange(0, 4, 0.01)
    p = np.column_stack([0.05 * np.sin(3 * t), 0.04 * np.sin(2.1 * t + 1), 0.3 + 0.03 * np.cos(2.7 * t)])
    a = 0.3 * np.sin(1.9 * t)
    R = np.array([[[np.cos(x), -np.sin(x), 0], [np.sin(x), np.cos(x), 0], [0, 0, 1]] for x in a])
    o = np.array([0.03, 0.02, -0.026])
    late = 0.025
    tc = np.arange(0.3, 3.7, 1 / 30)  # camera stamps = true capture + 25 ms
    cap = tc - late
    P = np.column_stack([np.interp(cap, t, p[:, k]) for k in range(3)])
    Rc = np.column_stack([np.interp(cap, t, R.reshape(-1, 9)[:, k]) for k in range(9)]).reshape(-1, 3, 3)
    cam = P + Rc @ o + np.random.default_rng(0).normal(0, 0.002, P.shape)
    r = fit_time_offset(tc, cam, t, p, R)
    assert abs(r["stamp_late_ms"] - 25) < 3
    assert np.allclose(r["ball_on_blade_mm"], 1e3 * o, atol=4)


def test_push_metrics_timing_and_speed():
    from roplay.rally.r1_kit import push_metrics

    t = np.arange(0, 1, 0.01)
    n = np.array([1.0, 0, 0])
    x = np.clip((t - 0.5) * 0.3, -0.03, 0.02)  # blade along n at 0.3 m/s, through 0 at t = 0.5
    blade = np.column_stack([x, np.full_like(t, 0.004), np.zeros_like(t)])
    r = push_metrics(t, blade, np.array([0.0, 0, 0]), n, t_contact=0.48, push_planned=0.3)
    assert r["crossed"] and abs(r["timing_err_ms"] - 20) < 2
    assert abs(r["speed_at_contact"] - 0.3) < 0.02 and abs(r["miss_across_mm"] - 4) < 0.5


def test_static_noise_by_range():
    from roplay.rally.r1_kit import noise_by_bin, static_noise

    rng = np.random.default_rng(0)
    head = np.zeros(3)
    seen, holds, t = [], [], 0.0
    for r, s in ((1.0, 0.002), (2.0, 0.006), (3.0, 0.015)):
        holds.append((t, t + 3.0, f"{r} m"))
        for k in range(90):
            p = np.array([r, 0, 0]) + rng.normal(0, s, 3)
            o = None if k % 10 == 0 else BallObservation(stamp_s=t, pos_table_m=p, cov_m2=np.eye(3), confidence=1, source="x")
            seen.append((t, o))
            t += 1 / 30
        t += 0.5
    hs = static_noise(seen, holds, head)
    for h, s in zip(hs, (0.002, 0.006, 0.015)):
        assert abs(h["sigma3d_mm"] / (1e3 * s * np.sqrt(3)) - 1) < 0.25
        assert 0.85 <= h["found_frac"] <= 0.95
    assert set(noise_by_bin(hs)) == {"<1.5 m", "1.5-2.5 m", ">2.5 m"}


def test_delayed_robot_shifts_commands_and_flushes():
    from roplay.rally.r1_kit import DelayedRobot

    class Stub:
        profile = SimpleNamespace(control=SimpleNamespace(joint_servo_rate_hz=100))

        def __init__(self):
            self.sent, self.target = [], {"a": 0.0}

        def servo(self, names, pos):
            self.sent.append(pos[0])
            self.target.update(zip(names, pos))

        def commanded_positions(self, names):
            return [self.target[n] for n in names]

        def end_servo(self):
            self.sent.append("end")

    s = Stub()
    d = DelayedRobot(s, 0.03)
    for k in range(1, 6):
        d.servo(["a"], [0.01 * k])
    assert s.sent == [0.0, 0.0, 0.0, 0.01, 0.02]
    assert d.commanded_positions(["a"]) == [0.05]  # what the rally last told it
    d.end_servo()
    assert s.sent[-4:] == [0.03, 0.04, 0.05, "end"]


@pytest.mark.slow
def test_table_step_dry_run_on_the_twin(tmp_path, monkeypatch):
    """scripts/rally_r1_kit.py table --twin: rendered stereo, the published table recovered, every line passes."""
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    monkeypatch.setenv("MUJOCO_GL", os.environ.get("MUJOCO_GL", "egl"))  # (restored after: it leaked into later tests' subprocesses -- review nav4)
    sys.path.insert(0, str(ROOT / "scripts"))
    import play_rally_robot
    import rally_r1_kit

    monkeypatch.setattr(play_rally_robot, "DATA", tmp_path)
    assert rally_r1_kit.main(["table", "--twin", "--tosses", "18"]) == 0
    assert (tmp_path / "ping_pong" / "ball_params_r1.json").exists()
