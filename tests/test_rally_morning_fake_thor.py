"""12-17 (pp9): the morning's stages through the ROBOT branch (not --twin) on a fake Thor, in the morning's order:
check -> setup -> stance --session latest -> shadow (operator-only, the morning's planner flags). (take: its wrist camera and hand are robot-only.)
The twin can't reach the robot-only code (capture_view's head move through the gate, RealG2's torso mode, the vendor
contact read and trip watch, the play stages' session-only table, the loop_rt / planner-thread path); this runs it with
the twin's simulated arm standing in for RealG2, and the senses rendered live from that twin (the GDK readers
themselves: test_rally_robot_rig's fake-Thor tests)."""

import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import play_rally_robot as P  # noqa: E402

HEAD = ["idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3"]


def _stamp(hz: float) -> float:
    """A new frame every 1/hz s of wall time (the capture and the watch count frames by their stamps)."""
    import time

    return int(time.monotonic() * hz) / hz


class _LiveSenses:
    """GdkSensors' interface rendered from the twin (TwinSensors) at its joints now; a reader off the main thread (the
    watch thread) gets the newest main-thread frame (GL contexts are per thread)."""

    def __init__(self, tw):
        from roplay.rally.robot_rig import TwinSensors

        self.t = TwinSensors(tw)
        self.tw = tw
        self.last = {"head_depth": self.t.head_depth()}
        for k in ("lidar_front", "lidar_rear"):
            self.last[k] = self.t.lidar(k)

    def joints(self):
        return self.t.joints()

    def head_depth(self):
        if threading.current_thread() is threading.main_thread():
            self.last["head_depth"] = self.t.head_depth()
        return _stamp(30.0), self.last["head_depth"][1]

    def lidar(self, name):
        return _stamp(10.0), self.last[name][1]


def _morning_thor(monkeypatch, tmp_path):
    import contextlib

    from roplay.rally.twin import RallyTwin

    # vel_override: the simulated arm can run the operator-only caps (RealG2 reads ROPLAY_OPERATOR_ONLY itself)
    tw = RallyTwin(seed=2, stand_name="setup_stand", posture=dict(P.REAL_BODY_1217), vel_override=1.5)
    arm = tw.robot
    names = list(arm.profile.joints)
    vel = arm.profile.control.max_joint_vel_rad_s
    arm.stops, arm._servo = [], None
    arm.pick_trip = {"watch": True}
    arm.operator_only = True  # RealG2 with ROPLAY_OPERATOR_ONLY=1 (set below)
    arm.receipt = lambda: {"ok": arm.health() == [], "violations": [], "top_speed_rad_s": 0.3, "speed_cap_rad_s": 0.315,
                           "ticks_near_watchdog": 0, "health_after": arm.health()}
    made = []

    def real_g2(gdk_robot, scene, **kw):
        made.append(kw)
        return arm

    class Robot:
        def get_joint_states(self):
            return {"states": [{"name": n, "position": float(v)} for n, v in zip(names, arm.joint_positions(names))]}

        def move_head_joint(self, q, vels):
            arm.move_joints(HEAD, [float(x) for x in q], vel)

        def get_collision_detection_config(self):
            return types.SimpleNamespace(is_enabled=True, sensitivity=3, checkout_timeout_ms=100)

    ext = json.loads(P.EXTRINSICS_FILE.read_text())
    from roplay.rally.stereo_sim import SIM_K

    class Camera:
        def __init__(self, types_=None):
            pass

        def get_latest_image(self, t, timeout):
            return types.SimpleNamespace(timestamp_ns=0, data=b"", width=1920, height=1536)

        def get_camera_intrinsic(self, t):
            return types.SimpleNamespace(intrinsic=SIM_K["intrinsic"], distortion=list(SIM_K["distortion"]) + [0, 0, 0])

    class TF:
        def get_tf_from_sensor(self, k):
            e = ext[k]
            return types.SimpleNamespace(translation=types.SimpleNamespace(**dict(zip("xyz", e["t"]))),
                                         rotation=types.SimpleNamespace(**dict(zip("xyzw", e["q_xyzw"]))))

    g = types.SimpleNamespace(CameraType=types.SimpleNamespace(kHeadDepth="depth", kHeadColor="color", kHeadStereoLeft="sl",
                                                               kHeadStereoRight="sr"),
                              SensorExtrinsicType=types.SimpleNamespace(**{k: k for k in ext if k.startswith("k")}),
                              Camera=Camera, TF=TF, Robot=Robot)
    g2c = types.ModuleType("g2common")
    g2c.gdk = contextlib.contextmanager(lambda: (yield g))
    g2c.HEAD = HEAD
    g2c.positions = lambda robot, ns: [float(v) for v in arm.joint_positions(list(ns))]
    g2c.health = lambda robot: []
    g2c.safe_limits = lambda robot: {}
    mg = types.ModuleType("motion_gate")
    mg.state = lambda: None
    mg.check = lambda: None
    mg.require_deadman = lambda: None
    rg = types.ModuleType("real_g2")
    rg.RealG2 = real_g2
    for name, mod in (("g2common", g2c), ("motion_gate", mg), ("real_g2", rg)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "capture_view", raising=False)  # imports the stub g2common
    import roplay.rally.robot_rig as RR

    live = _LiveSenses(tw)
    monkeypatch.setattr(RR, "GdkSensors", lambda *a, **k: live)
    monkeypatch.setattr(P, "SENSE_PROCS", False)
    monkeypatch.setattr(P, "DATA", tmp_path)
    monkeypatch.setattr(P, "WATCH_KEEP_S", 1e9)  # the stand-in arm's clock isn't wall time
    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")
    monkeypatch.setenv("ROPLAY_LOOP_RT", "off")  # (the Mac: no core pinning)

    class Keys:  # every prompt: Enter; the stop word mid-swing is not typed here (its line is not judged below)
        rally, stop_t = None, None

        def input(self, prompt):
            return ""

    monkeypatch.setattr(P, "_STDIN", Keys())
    return tw, made


def _summary(tmp_path, stage):
    return json.loads(sorted(tmp_path.glob(f"ping_pong/*_{stage}/summary.json"))[-1].read_text())


def test_the_morning_runs_through_the_robot_branch(tmp_path, monkeypatch):
    tw, made = _morning_thor(monkeypatch, tmp_path)
    assert P.main(["check"]) in (0, 1)  # (the lens / baseline lines: the stub camera; the calibration file is what's used)
    assert list(tmp_path.glob("ping_pong/*_check/stereo_calib.json"))
    P.main(["setup", "--yes"])
    s = _summary(tmp_path, "setup")
    L = s["lines"]
    assert L["table_found"]["ok"] and L["placement"]["ok"] and L["table_height"]["ok"], L
    assert list(tmp_path.glob("ping_pong/*_setup/session_cal.json"))
    P.main(["stance", "--session", "latest", "--yes"])
    st = _summary(tmp_path, "stance")["lines"]
    assert st["session_held"]["ok"] and st["paddle_vs_table"]["ok"], st
    assert st["stance_reached"]["ok"] and st["robot_receipt"]["ok"], st
    assert made and made[-1].get("torso") is True  # RealG2 in its torso mode for the stance only
    assert P.in_stance(dict(zip(list(tw.robot.profile.joints), tw.robot.joint_positions(list(tw.robot.profile.joints)))),
                       sorted(tmp_path.glob("ping_pong/*_setup/session_cal.json"))[-1])
    P.main(["shadow", "--cap", "1.0", "--plan-budget", "0.09", "--acc", "22", "--plan-procs", "0", "--points", "2",
            "--session", "latest", "--yes"])
    sh = _summary(tmp_path, "shadow")
    SL = sh["lines"]
    for k in ("speed", "table", "scene_mask", "contact_detection", "trip_watch", "planner_compiled", "no_faults"):
        assert SL[k]["ok"], (k, SL)
    # nobody types the stop word here: the stage offers its STOP_RETRIES extra feeds for it (12-17 pp9), then ends
    assert len(sh["points"]) == 2 + P.STOP_RETRIES and not SL["stop: word mid-swing"]["ok"], sh["points"]
    assert SL["min_table_distance_m"]["ok"], SL
