"""Teleop capture in the twin (slow: twin worlds, the IK and rendered cameras; about a minute, one process).

The controller on the close_box world: the arm follows a clutched hand under the caps, freezes on release, holds
on a stale stream until the clutch is released, and the guard's grant covers only the driven arm. Then the whole
chain: a scripted hand closes the lid -> the recorder -> the intake's checks -> an episode dataset, and the logged
pose stream replayed gives the same episode again.
"""

import json
import math

import numpy as np
import pytest

from roplay.teleop import pose as P

pytestmark = pytest.mark.slow

LAYOUT = 2  # a layout the scripted hand closes (docs/research/skill_factory_runner.md, "Teleop capture")
HAND0 = np.array([0.3, -0.2, 1.0])
LAG_PERIODS = 4.0  # camera periods (133 ms): over the largest false reading seen with exact stamps (110 ms)


@pytest.fixture(scope="module")
def twin():
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")


def _hand(t, pos, clutch, trigger=0.0, head_yaw=0.0):
    return P.PoseSample(t, {"right": P.ControllerState(P.Pose.of(pos), clutch, trigger)},
                        P.Pose.of((0, 0, 1.6), P.quat_yaw(head_yaw)))


def _tcp(robot):
    return robot.d.site("right_tool_tcp").xpos.copy()


def test_arm_follows_the_clutched_hand_under_the_caps_and_freezes(twin):
    from roplay.robot.speed_cap import current_cap, current_link_limit, robot_link_step
    from roplay.skills.registry import MonitorRefused
    from roplay.teleop.controller import ArmOptions, TeleopController
    from roplay.teleop.rig import TwinRig

    rig = TwinRig("close_box", layout=LAYOUT)
    r = rig.robot
    dt = 1.0 / r.profile.control.joint_servo_rate_hz
    ctl = TeleopController(r, [ArmOptions(gripper_mode="toggle")], touch=rig.touch, stale_s=0.15)
    arm = ctl.arms["right"]
    link = robot_link_step(r, arm.joints)
    left = list(r.profile.arms["left"].joints)
    left0 = r.commanded_positions(left)
    start = _tcp(r)
    yaw = 0.6  # the operator stands turned in the device frame: forward for them is (cos, sin) there
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    top = {"v": 0.0, "link": 0.0}

    def run(n, hand, clutch, t0, fresh=True, trigger=0.0):
        reps = []
        for k in range(n):
            now = t0 + k * dt
            q0 = np.array(r.commanded_positions(arm.joints))
            rep = ctl.tick(_hand(now if fresh else t0, hand(k * dt), clutch, trigger, yaw), now)
            if not rep.sent:
                r.wait(dt)
            q1 = np.array(r.commanded_positions(arm.joints))
            top["v"] = max(top["v"], float(np.abs(q1 - q0).max()) / dt)
            top["link"] = max(top["link"], link(q0, q1) / dt)
            reps.append(rep)
        return reps

    # not clutched: a moving hand moves nothing, and no command is sent
    reps = run(20, lambda t: HAND0 + fwd * t, False, 0.0)
    assert not any(x.sent for x in reps) and np.allclose(_tcp(r), start, atol=1e-4)
    # clutched: 8 cm forward (the operator's forward) at a hand's pace, far faster than the arm may go
    reps = run(250, lambda t: HAND0 + fwd * min(0.08, 0.4 * t), True, 1.0)
    assert all(x.sent and x.engaged["right"] for x in reps)
    moved = _tcp(r) - start
    assert moved[0] == pytest.approx(0.08, abs=0.006) and abs(moved[1]) < 0.006 and abs(moved[2]) < 0.006
    assert 0.05 < top["v"] <= current_cap(r) + 1e-9
    assert top["link"] <= current_link_limit(r) + 1e-9
    assert not r.health() and r.commanded_positions(left) == left0
    # the hand goes on, the clutch is let go mid-motion: the arm brakes and the stream ends
    run(40, lambda t: HAND0 + fwd * (0.08 + 0.4 * t), True, 4.0)
    reps = run(30, lambda t: HAND0 + fwd * 0.3, False, 4.4)
    stop_ticks = sum(x.sent for x in reps)
    assert 0 < stop_ticks <= math.ceil(current_cap(r) / arm.decel / dt) + 1 and not ctl.streaming
    held = np.array(r.commanded_positions(arm.joints))
    # clutched again somewhere else: re-anchored, so the arm does not jump to where the hand went meanwhile
    run(30, lambda t: HAND0 + fwd * 0.3, True, 5.0)
    assert np.allclose(r.commanded_positions(arm.joints), held, atol=1e-4)
    # the stream goes stale mid-motion (the same old sample again and again): the arm brakes and is held ...
    run(30, lambda t: HAND0 + fwd * (0.3 - 0.4 * t), True, 6.0)
    reps = run(60, lambda t: HAND0 + fwd * 0.1, True, 6.3, fresh=False)
    assert reps[-1].stale and not reps[-1].sent and ctl.latched and "stale" in ctl.latched
    held = np.array(r.commanded_positions(arm.joints))
    # ... also when it comes back with the clutch still down, until the clutch was released once
    reps = run(20, lambda t: HAND0 + fwd * 0.1, True, 8.0)
    assert not any(x.sent for x in reps) and np.allclose(r.commanded_positions(arm.joints), held)
    run(2, lambda t: HAND0, False, 8.2)
    reps = run(50, lambda t: HAND0 - fwd * min(0.03, 0.4 * t), True, 8.3)
    assert ctl.latched is None and reps[-1].engaged["right"] and reps[5].sent
    # the trigger toggles the driven arm's gripper; the guard's grant covers that arm and gripper only
    spec = r.profile.end_effectors["right_tool"]
    before = ctl.gripper_command["right_tool"]
    run(3, lambda t: HAND0, False, 9.0, trigger=1.0)
    run(3, lambda t: HAND0, False, 9.1, trigger=0.0)
    after = ctl.gripper_command["right_tool"]
    assert {before, after} == {spec.open_command, spec.closed_command} and r.ee_cmd["right_tool"] == after
    with pytest.raises(MonitorRefused, match="not in the manifest"):
        ctl._guarded().servo(left, left0)
    with pytest.raises(MonitorRefused, match="left_tool"):
        ctl._guarded().command_end_effector("left_tool", [spec.open_command])
    assert top["v"] <= current_cap(r) + 1e-9 and top["link"] <= current_link_limit(r) + 1e-9 and not r.health()
    # a session in a faster speed mode (the operator-only flag: 1.5 rad/s, link points 1.0 m/s) does not make
    # teleop faster: the operator is a person within reach, so the NEAR caps stay
    near, near_link = r.profile.control.max_joint_vel_rad_s, r.profile.speed_caps.near_link_speed_m_s
    r.operator_only = True
    assert current_cap(r) > near and current_link_limit(r) > near_link
    top.update(v=0.0, link=0.0)
    run(2, lambda t: HAND0, False, 10.0)
    run(150, lambda t: HAND0 + fwd * min(0.08, 0.4 * t), True, 10.1)
    assert 0.05 < top["v"] <= near + 1e-9 and top["link"] <= near_link + 1e-9 and not ctl.refusals
    rig.close()


def _session(make_source, out, log=None):
    from roplay.teleop.controller import ArmOptions
    from roplay.teleop.rig import TwinRig
    from roplay.teleop.session import TeleopSession

    rig = TwinRig("close_box", layout=LAYOUT)
    ses = TeleopSession(rig, make_source(rig), out=out, layout=LAYOUT, arms=(ArmOptions(gripper_mode="hold"),),
                        pose_log=log, log=lambda _m: None)
    ses.run(until=lambda s: s.source_done, max_s=120.0)
    stats = ses.stats()
    ses.close()
    return ses, stats


def test_scripted_hand_to_recording_to_intake_and_replay(twin, tmp_path):
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE
    from roplay.factory.teleop import intake as I
    from roplay.factory.teleop import validate as V
    from roplay.factory.teleop.recording import Recording, find_recordings
    from roplay.teleop.close_box import close_box_hand
    from roplay.teleop.session import IDLE

    ses, stats = _session(
        lambda rig: P.ScriptedSource(close_box_hand(rig, 1, np.random.default_rng(0), facing_rad=0.6)),
        tmp_path / "live", P.PoseLog(tmp_path / "poses.jsonl", "scripted hand"))
    assert ses.state == IDLE and len(ses.episodes) == 1 and stats["refused"] == 0
    ep = ses.episodes[0]
    assert ep["operator_ok"] and ep["check"]["ok"], ep  # the lid is shut, by the task's own check
    assert stats["top_joint_speed_rad_s"] <= stats["joint_cap_rad_s"]
    assert stats["top_link_speed_m_s"] <= stats["link_limit_m_s"]
    assert stats["pose_to_command_ms"]["p50"] < 5.0  # the chain's own cost per tick (10 ms period)

    # the raw recording: every stream on its own clock, at its own rate
    (folder,) = find_recordings(tmp_path / "live")
    rec = Recording.open(folder)
    assert rec.meta.clock == "twin" and rec.meta.operator_ok is True and rec.meta.layout == LAYOUT
    assert rec.meta.device.startswith("scripted hand") and rec.meta.model_extra["learned_task"] == "close_box"
    assert set(rec.meta.cameras) == {"head_color", "left_wrist_color", "right_wrist_color"}
    assert np.allclose(np.diff(rec.t), 0.01, atol=1e-6) and set(rec.gripper_names) == {"left_tool", "right_tool"}
    assert all(abs(np.diff(t).mean() - 1 / 30) < 1e-3 for t in rec.camera_t.values())

    # the recorder stamps a camera frame with the joint sample it was taken at: exact, by construction
    assert all(np.isin(t, rec.t).all() for t in rec.camera_t.values())

    # the intake's checks. With its default limits everything but the camera-lag estimate must pass. That estimate
    # (image motion against joint motion) reads -40 to -110 ms on a successful push although the stamps are exact:
    # the lid swings shut ahead of the hand, and the image shows it (an episode where only the arm moves reads
    # +20 ms; docs/research/skill_factory_runner.md, "Teleop capture"). So: no problem but that one ...
    profile = load_profile(PROFILE)
    cams = list(I.camera_keys())
    rep0, _ = I.examine(rec, profile, V.default_limits(profile, 30.0, cameras=cams), build=False)
    assert all(p["check"].endswith(" sync") for p in rep0.problems), rep0.problems
    # ... and with that one limit widened (a job's stage_options.teacher.limits), on to the episode dataset
    limits = V.default_limits(profile, 30.0, cameras=cams, max_camera_lag_periods=LAG_PERIODS)
    rep = I.ingest([folder], tmp_path / "ds", profile, limits)
    row = rep["recordings"][0]
    assert row["ok"], row["problems"]
    assert rep["accepted"] == 1 and rep["ok"] == 1 and rep["layouts"] == [LAYOUT]
    m = row["measures"]
    assert m["top_commanded_speed_rad_s"] <= limits.max_joint_vel_rad_s and m["joints_dropped"] == 0
    assert 0 <= m["command_lag_s"] <= 0.1 and m["longest_pause_s"] < limits.max_idle_s
    line = json.loads((tmp_path / "ds" / "meta" / "episodes.jsonl").read_text().splitlines()[0])
    assert line["ok"] and line["seed"] == LAYOUT and line["source"] == "teleop"

    # the logged stream replayed on a fresh twin: the same episode (the chain is deterministic)
    ses2, _ = _session(lambda rig: P.ReplaySource(tmp_path / "poses.jsonl"), tmp_path / "replay")
    assert len(ses2.episodes) == 1 and ses2.episodes[0]["check"]["ok"]
    rec2 = Recording.open(find_recordings(tmp_path / "replay")[0])
    assert rec2.command.shape == rec.command.shape and np.allclose(rec2.command, rec.command, atol=1e-6)
