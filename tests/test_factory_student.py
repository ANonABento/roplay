"""Running a student (fast, fakes only): 30 Hz chunks on the 100 Hz servo, asynchronous chunks under inference
latency, the frames' settings against the training dataset, and the RLDX-1.1 client with an in-process fake server.

The twin end-to-end run (the gate on a 30 Hz / 192x320 replay under 90 ms latency) is tests/test_factory_student_twin.py.
"""

import json
import math
import re
import sys
import time

import numpy as np
import pytest

from roplay.embodiment import load_profile
from roplay.factory.gate import student_manifest
from roplay.factory.student import ObsMismatch, StudentPolicy, dataset_obs_meta, episode_student, obs_config
from roplay.robot import FakeRobot
from roplay.skills.manifest import ActionChunk, ManifestError, parse_manifest
from roplay.skills.registry import SkillRegistry

P = load_profile("agibot_g2_omnipicker")
ARM = P.arms["right"].joints
DT = 1.0 / P.control.joint_servo_rate_hz
CAP = P.control.max_joint_vel_rad_s
AMP, FREQ = 0.04, 0.5  # the reference motion: AMP sin(2 pi FREQ t) on the right arm's first joint (max 0.126 rad/s)


def ref(t):
    return AMP * math.sin(2 * math.pi * FREQ * t)


class TimePolicy:
    """A policy whose chunk is the reference motion at absolute policy times: q[k] = q0 + ref((n + k + 1) / rate)
    for the observation at step n = round(obs.t x rate). A correct runner (drops past steps by timestamp) tracks
    ref(t) at every tick whatever the latency. `sleep_s`: real wall time per call; `close_at`: the step at which
    the right gripper closes (in every chunk but the first)."""

    def __init__(self, rate, horizon=16, until_s=2.0, sleep_s=0.0, close_at=None):
        self.rate, self.h, self.until, self.sleep_s, self.close_at = rate, horizon, until_s, sleep_s, close_at
        self.seen = []

    def reset(self, ctx):
        self.joints = list(ctx.robot.joints)
        self.q0 = np.asarray(ctx.robot.commanded_positions(self.joints), float)

    def act(self, obs):
        if self.sleep_s:
            time.sleep(self.sleep_s)
        n = int(round(obs.t * self.rate))
        self.seen.append((obs.t, n))
        steps = n + 1 + np.arange(self.h)
        q = np.tile(self.q0, (self.h, 1))
        q[:, 0] += [ref(s / self.rate) for s in steps]
        ee = {}
        if self.close_at is not None and n > 0:
            cmd = [P.end_effectors["right_tool"].closed_command]
            ee["right_tool"] = [cmd if s == self.close_at else None for s in steps]
        done = (n + self.h) / self.rate >= self.until
        return ActionChunk(self.joints, q, ee=ee, done=done, say="time policy done")


def policy_manifest(name="time_policy", **pol):
    return parse_manifest({
        "name": name, "summary": "Follow a reference motion (a test skill).", "kind": "policy",
        "entry": "tests_no_such_module:TimePolicy", "args": [],
        "safety": {"mode": "monitor"},
        "commands": {"joints": ["arm:right"], "end_effectors": ["right_tool"], "timeout_s": 20},
        "policy": {"rate_hz": 30, "chunk": 16, "exec_horizon": 8, **pol},
        "verified_embodiments": {P.embodiment_id: {}}, "provenance": {"job": "handwritten"}})


def run(policy, robot=None, real=False, **pol):
    m = policy_manifest(**pol)
    reg = SkillRegistry()
    reg.register(m, impl=policy)
    robot = robot or FakeRobot(P, start={ARM[3]: -0.5})
    q0 = robot.joint_positions(ARM)[0]
    r = reg.run(m.name, robot, real=real)
    return r, robot, q0


def servo_track(robot):
    ss = robot.entries("servo")
    return np.asarray([e.t for e in ss]), np.asarray([e.data["q"][ARM[0]] for e in ss])


def track_err(q, q0, pol):
    """|stream - reference| on the ticks up to the last chunk's last step (after it the stream holds that step)."""
    end = (pol.seen[-1][1] + pol.h) / pol.rate
    n = [i for i in range(len(q)) if (i + 1) * DT <= end + 1e-9]
    return np.abs(q[n] - q0 - [ref((i + 1) * DT) for i in n])


# --- manifest -----------------------------------------------------------------------------------------------------
def test_manifest_takes_the_async_settings_and_their_names():
    m = policy_manifest(max_delay_steps=4, latency_s=0.09)
    p = m.policy
    assert (p.horizon, p.execute, p.max_delay_steps, p.latency_s, p.is_async) == (16, 8, 4, 0.09, True)
    assert p.lead_steps() == 3  # ceil(0.09 s x 30 Hz) = 3 <= 4
    assert policy_manifest(max_delay_steps=2, latency_s=0.09).policy.lead_steps() == 2
    assert policy_manifest().policy.lead_steps() == 0 and not policy_manifest().policy.is_async
    for bad, says in [({"max_delay_steps": 9}, "max_delay_steps (9) is more than execute (8)"),
                      ({"horizon": 12}, "chunk (16) and horizon (12) are the same setting and differ"),
                      ({"obs": {"fps": 10}}, "obs.fps (10) is not rate_hz (30)"),
                      ({"latency_mode": "soon"}, "latency_mode")]:
        with pytest.raises(ManifestError, match=re.escape(says) if "(" in says else says):
            policy_manifest(**bad)


# --- 30 Hz, synchronous --------------------------------------------------------------------------------------------
def test_30hz_chunks_are_placed_on_the_100hz_ticks_by_time():
    pol = TimePolicy(30, until_s=1.0)
    r, robot, q0 = run(pol)
    assert r.ok, r.say
    t, q = servo_track(robot)
    assert np.allclose(np.diff(t), DT)  # every tick sent, no gap
    # the last chunk ends at its last step's time: the tick that reaches it
    end = (pol.seen[-1][1] + 16) / 30
    assert len(t) == math.ceil(end / DT - 1e-6)
    err = track_err(q, q0, pol)
    assert err.max() < 1e-4  # straight lines between 30 Hz knots of a 0.5 Hz sine
    # observations every 8 steps (0.267 s), each at the tick nearest its step's time
    assert [n for _, n in pol.seen] == list(range(0, 8 * len(pol.seen), 8))
    assert all(abs(tt - n / 30) <= DT / 2 + 1e-9 for tt, n in pol.seen)
    pt = r.data["policy_timing"]
    assert pt["late"] == 0 and pt["hold_ticks"] == 0 and pt["first_wait_s"] == 0 and pt["lead_steps"] == 0


# --- asynchronous, declared latency (deterministic: the twin's mode) -----------------------------------------------
@pytest.mark.parametrize("lat", [0.03, 0.09])
def test_declared_latency_streams_without_gaps_and_drops_past_steps(lat):
    pol = TimePolicy(30, until_s=2.0)
    r, robot, q0 = run(pol, max_delay_steps=4, latency_s=lat)
    assert r.ok, r.say
    t, q = servo_track(robot)
    wait = math.ceil(lat / DT - 1e-6) * DT
    assert np.allclose(np.diff(t), DT) and not robot.health()  # no gap: one target every 10 ms
    pt = r.data["policy_timing"]
    lead = math.ceil(lat * 30 - 1e-9)
    assert pt["lead_steps"] == lead and pt["late"] == 0 and pt["hold_ticks"] == 0
    assert pt["first_wait_s"] == pytest.approx(wait)
    # asked for `lead` steps before each 8-step boundary: steps 0, 8 - lead, 16 - lead, ...
    assert [n for _, n in pol.seen] == [0] + list(range(8 - lead, 8 * len(pol.seen) - lead, 8))[: len(pol.seen) - 1]
    # policy time starts where the first chunk starts; the stream follows ref(t) to the interpolation error
    err = track_err(q, q0, pol)
    steps = np.abs(np.diff(np.r_[q0, q]))
    print(f"latency {lat * 1e3:.0f} ms: {len(t)} ticks, tracking error max {err.max():.2e} rad, "
          f"largest step {steps.max():.5f} rad/tick, timing {pt}")
    assert err.max() < 1e-4
    assert steps.max() <= 2 * math.pi * FREQ * AMP * DT * 1.01  # continuous: never more than the motion's own speed


def test_blend_steps_cross_fade_at_a_switch_and_stay_continuous():
    pol = TimePolicy(30, until_s=1.5)
    r, robot, q0 = run(pol, max_delay_steps=4, latency_s=0.09, blend_steps=2)
    assert r.ok, r.say
    t, q = servo_track(robot)
    assert np.allclose(np.diff(t), DT)
    assert np.abs(np.diff(np.r_[q0, q])).max() <= 2 * math.pi * FREQ * AMP * DT * 1.01
    assert track_err(q, q0, pol).max() < 1e-4  # old and new chunks agree here: the fade changes nothing


def test_a_late_reply_plays_on_past_the_boundary_then_switches_on_arrival():
    pol = TimePolicy(30, until_s=2.0)
    r, robot, q0 = run(pol, max_delay_steps=4, latency_s=0.2)  # 6 steps: more than the 4 planned for, < 8
    assert r.ok, r.say
    t, q = servo_track(robot)
    pt = r.data["policy_timing"]
    assert np.allclose(np.diff(t), DT) and pt["late"] >= 1 and pt["hold_ticks"] == 0  # 16-step chunks cover it
    assert pt["max_late_s"] == pytest.approx(0.2 - 4 / 30, abs=DT)
    assert track_err(q, q0, pol).max() < 1e-4  # still on time: past steps dropped


def test_a_reply_later_than_the_whole_chunk_holds_and_goes_on_from_there():
    pol = TimePolicy(30, until_s=2.0)
    r, robot, q0 = run(pol, max_delay_steps=4, latency_s=0.6, hold_timeout_s=1.0)  # 18 steps > the chunk's 16
    assert r.ok, r.say
    t, q = servo_track(robot)
    pt = r.data["policy_timing"]
    steps = np.abs(np.diff(np.r_[q0, q]))
    print(f"latency 600 ms: held {pt['hold_ticks']} ticks (longest {pt['max_hold_s']} s), largest step "
          f"{steps.max():.5f} rad/tick")
    assert np.allclose(np.diff(t), DT) and 0 < pt["max_hold_s"] <= 1.0
    # policy time stood still during each hold: no catch-up jump when the chunk came
    assert steps.max() <= 2 * math.pi * FREQ * AMP * DT * 1.01


def test_a_reply_later_than_the_chunk_holds_then_fails_with_a_clear_receipt():
    pol = TimePolicy(30, until_s=5.0)
    r, robot, _ = run(pol, max_delay_steps=4, latency_s=0.8, hold_timeout_s=0.2)
    assert (r.status, r.stage) == ("failed", "latency"), r.say
    assert "next chunk was late" in r.say and "limit 0.2 s" in r.say
    t, q = servo_track(robot)
    assert np.allclose(np.diff(t), DT)  # held by sending the last target every tick, not by stopping the stream
    assert len(set(np.round(q[-20:], 12))) == 1  # the hold: the same target
    assert r.data["policy_timing"]["max_hold_s"] > 0.2 and robot.entries("end_servo")


def test_a_gripper_command_in_a_dropped_step_is_still_sent():
    # the chunk asked at step 4 (lead 4) arrives 0.15 s later, at policy 0.28 s (step 8.4): its step 8 (0.267 s), the
    # close, is already past and dropped, and is sent at the switch instead of being lost
    pol = TimePolicy(30, until_s=1.0, close_at=8)
    r, robot, _ = run(pol, max_delay_steps=4, latency_s=0.15)
    assert r.ok, r.say
    assert [n for _, n in pol.seen][:2] == [0, 4]
    ee = robot.entries("end_effector")
    assert len(ee) == 1 and ee[0].data == {"name": "right_tool", "command": [0.0]}
    # sent at the switch (policy tick 28), right after the servo of policy tick 27 (fake time = 0.15 s wait + 0.27)
    assert ee[0].t == pytest.approx(0.15 + 0.27, abs=1e-9)


def test_a_too_fast_policy_is_still_refused_not_slowed():
    class Fast(TimePolicy):
        def act(self, obs):
            c = super().act(obs)
            c.q[:, 0] *= 10  # 1.26 rad/s
            return c

    r, robot, _ = run(Fast(30), max_delay_steps=4, latency_s=0.09)
    assert (r.status, r.stage) == ("failed", "monitor") and "more than 0.3 rad/s" in r.say


# --- asynchronous, real latency (the robot's mode: act on a worker thread) ----------------------------------------
class PacedFake(FakeRobot):
    """A fake whose servo and wait take their period in wall time, as the robot's do. Records wall gaps."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.next_w, self.walls = None, []

    def _pace(self):
        now = time.perf_counter()
        self.next_w = now + DT if self.next_w is None else max(self.next_w + DT, now)
        time.sleep(max(0.0, self.next_w - time.perf_counter()))

    def servo(self, names, positions):
        super().servo(names, positions)
        self.walls.append(time.perf_counter())
        self._pace()

    def wait(self, dt):
        super().wait(dt)
        self._pace()


@pytest.mark.parametrize("sleep_s", [0.03, 0.09])
def test_real_latency_runs_act_aside_and_the_stream_keeps_its_rate(sleep_s):
    pol = TimePolicy(30, until_s=1.2, sleep_s=sleep_s)
    robot = PacedFake(P, start={ARM[3]: -0.5})
    r, robot, q0 = run(pol, robot=robot, real=False, max_delay_steps=4, latency_s=sleep_s, latency_mode="real")
    assert r.ok, r.say
    gaps = np.diff(robot.walls) * 1e3
    pt = r.data["policy_timing"]
    t, q = servo_track(robot)
    steps = np.abs(np.diff(np.r_[q0, q]))
    print(f"real mode, act sleeps {sleep_s * 1e3:.0f} ms: {len(gaps) + 1} ticks, wall gap between servo calls "
          f"median {np.median(gaps):.1f} ms, max {gaps.max():.1f} ms; act wall {pt['act_wall_s']}; "
          f"latency seen {pt['latency_s_seen']}; late {pt['late']}, held {pt['hold_ticks']} ticks; "
          f"largest step {steps.max():.5f} rad/tick")
    assert gaps.max() < 0.6 * sleep_s * 1e3 + 15  # never waited for act (a synchronous call would leave a sleep_s gap)
    assert steps.max() <= 2 * math.pi * FREQ * AMP * DT * 1.05
    assert pt["calls"] >= 4 and pt["hold_ticks"] == 0


def test_measured_latency_applies_the_calls_wall_time_as_sim_time():
    pol = TimePolicy(30, until_s=0.8, sleep_s=0.03)
    r, robot, q0 = run(pol, max_delay_steps=4, latency_s=0.03, latency_mode="measured")
    assert r.ok, r.say
    pt = r.data["policy_timing"]
    t, _ = servo_track(robot)
    assert np.allclose(np.diff(t), DT) and pt["mode"] == "measured"
    assert pt["latency_s_seen"]["min"] >= 0.03 and pt["first_wait_s"] >= 0.03  # (the sleep, rounded up to ticks)


def test_the_real_robot_always_runs_policy_calls_aside(monkeypatch):
    seen = {}
    import roplay.skills.registry as regmod

    orig = regmod.run_policy

    def spy(policy, ctx, *, latency_mode=None):
        seen["mode"] = latency_mode
        return orig(policy, ctx, latency_mode=latency_mode)

    monkeypatch.setattr(regmod, "run_policy", spy)
    m = policy_manifest(max_delay_steps=4, latency_s=0.03)
    m.verified_embodiments[P.embodiment_id].real_ok = True
    reg = SkillRegistry()
    reg.register(m, impl=TimePolicy(30, until_s=0.4))
    r = reg.run(m.name, PacedFake(P, start={ARM[3]: -0.5}), real=True)
    assert r.ok and seen["mode"] == "real" and r.data["policy_timing"]["mode"] == "real"


# --- the frames' settings --------------------------------------------------------------------------------------------
def _roplay_ds(root, fps, shape=None, config=None):
    (root / "meta").mkdir(parents=True)
    feats = {"observation.state": {"shape": [21]}}
    if shape:
        for k in ("head", "wrist_left", "wrist_right"):
            feats[f"observation.images.{k}"] = {"dtype": "video", "shape": [*shape, 3]}
    (root / "meta" / "info.json").write_text(json.dumps({"format": "roplay_episodes/1", "fps": fps, "features": feats,
                                                         "config": config or {"teacher": "x"}}))
    return root


def _student(name="stu", **pol):
    rate, dataset = pol.pop("rate_hz", 30), pol.pop("dataset", None)
    return student_manifest(name, "roplay.factory.gate_policies:ReplayPolicy", cameras=["head_color"],
                            rate_hz=rate, horizon=16, execute=8, policy=pol, dataset=dataset)


def test_obs_config_reads_the_dataset_and_refuses_a_mismatch(tmp_path):
    ds30 = _roplay_ds(tmp_path / "a", 30, config={"teacher": "x", "image_size": [192, 320], "image_fit": "squash"})
    cfg = obs_config(_student(), [ds30])  # nothing declared in the manifest: the dataset's settings
    assert cfg.fps == 30 and set(cfg.sizes.values()) == {(192, 320)} and cfg.fit == "squash"
    assert any("dataset" in s for s in cfg.sources)
    with pytest.raises(ObsMismatch, match=r"runs at 10 Hz .* recorded at 30 Hz"):
        obs_config(_student(rate_hz=10), [ds30])
    with pytest.raises(ObsMismatch, match=r"observation.images.head is 200x320 in the manifest .* 192x320"):
        obs_config(_student(obs={"image_size": [200, 320]}), [ds30])
    with pytest.raises(ObsMismatch, match="image_fit 'crop' in the manifest but 'squash'"):
        obs_config(_student(obs={"image_fit": "crop"}), [ds30])
    # provenance.dataset is the training dataset and wins over the caller's (e.g. the job's teacher dataset)
    ds10 = _roplay_ds(tmp_path / "b", 10, shape=[200, 320], config={"teacher": "x"})
    assert obs_config(_student(dataset=str(ds30)), [ds10]).fps == 30
    with pytest.raises(ObsMismatch):
        obs_config(_student(), [ds10])
    # a 10 Hz dataset and a 10 Hz manifest with nothing declared: the dataset's sizes
    cfg = obs_config(_student(rate_hz=10), [ds10])
    assert set(cfg.sizes.values()) == {(200, 320)}
    # no images in the dataset meta and nothing in its config: the recorder's defaults (the old gate's frames)
    cfg = obs_config(_student(rate_hz=10), [_roplay_ds(tmp_path / "c", 10)])
    assert cfg.sizes["observation.images.head"] == (200, 320) and cfg.sizes["observation.images.wrist_left"] == (264, 320)
    # a LeRobot v2.1 dataset (lerobot21.py): fps + video shapes, the fit from roplay_source.json
    lr = tmp_path / "lr"
    (lr / "meta").mkdir(parents=True)
    (lr / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 30, "features": {
        f"observation.images.{k}": {"dtype": "video", "shape": [192, 320, 3]} for k in ("head", "wrist_left", "wrist_right")}}))
    (lr / "meta" / "roplay_source.json").write_text(json.dumps({"image_fit": "crop"}))
    assert dataset_obs_meta(lr) == {"fps": 30.0, "sizes": {f"observation.images.{k}": (192, 320) for k in
                                                          ("head", "wrist_left", "wrist_right")},
                                    "fit": "crop", "shadows": None, "where": str(lr / "meta" / "info.json")}
    with pytest.raises(ObsMismatch, match="image_fit 'squash' in the manifest but 'crop'"):
        obs_config(_student(dataset=str(lr), obs={"image_fit": "squash"}))


def test_student_policy_builds_dataset_frames_from_any_robots_observation():
    """The robot path: the registry's Observation (full-size camera frames) -> the dataset's frame (192x320 squash,
    21-d state), at 30 Hz with declared latency, on the fake robot."""
    seen = []

    class Student:
        obs_format = "roplay_episodes/1"

        def reset(self, info):
            self.task = info["task"]

        def act(self, f):
            seen.append(f)
            a = np.repeat(np.asarray(f["observation.commanded"], np.float32)[None], 16, 0)
            return {"action": a, "done": f["frame_index"] >= 16, "say": "ok"}

    m = student_manifest("frames", "x:y", cameras=["head_color", "left_wrist_color", "right_wrist_color"], rate_hz=30,
                         horizon=16, execute=8, policy={"max_delay_steps": 4, "latency_s": 0.05,
                                                        "obs": {"image_size": [192, 320]}})
    pol = StudentPolicy(Student())
    assert episode_student(pol) is pol.student
    reg = SkillRegistry()
    reg.register(m, impl=pol)
    from roplay.storage.schemas import PerceivedObject

    can = PerceivedObject(object_id="can_0", label="can", station="table", pose=(0.5, 0, 0.8, 0),
                          extents=(0.06, 0.06, 0.12), shape="cylinder")
    robot = FakeRobot(P, start={ARM[3]: -0.5})
    r = reg.run("frames", robot, {"item": can}, {"item": "can_0"})
    assert r.ok, r.say
    f = seen[0]
    assert f["task"] == "Pick up the can and put it into the bin." and f["frame_index"] == 0
    for k in ("head", "wrist_left", "wrist_right"):
        assert f[f"observation.images.{k}"].shape == (192, 320, 3) and f[f"observation.images.{k}"].dtype == np.uint8
    assert f["observation.state"].shape == (21,) and f["observation.state"][15] == pytest.approx(1.0)  # closed
    assert [g["frame_index"] for g in seen] == [0, 6, 14, 22]  # lead ceil(0.05 x 30) = 2: asked at 8-2, 16-2, ...
    assert pol.frame_spec["observation.images.head"] == [192, 320, 3]


# --- the RLDX client ---------------------------------------------------------------------------------------------------
def _fake_server(log, horizon=16, prefix=""):
    """A fake RLDX server: holds the state it was sent, as RLDX's actions (absolute targets, (1, H, dim))."""

    def fn(obs):
        log.append(obs)
        return ({f"{prefix}{g}": np.repeat(v[:, :1], horizon, 1) for g, v in obs["state"].items()},
                {"server": "fake"})

    return fn


def test_rldx_observation_and_reply_in_our_joint_order():
    from roplay.factory.rldx.policy import (LANGUAGE_KEY, InProcessTransport, RldxError, RldxStudent,
                                            rows_from_actions)

    m = parse_manifest(__import__("yaml").safe_load(open("configs/skill_manifests/pick_rldx.yaml")))
    log = []
    st = RldxStudent(m, transport=InProcessTransport(_fake_server(log, prefix="action."), sizes=obs_config(m).sizes))
    st.reset({"task": "Pick up the can and put it into the bin."})
    state = np.arange(21, dtype=np.float32) / 100
    frame = {"frame_index": 3, "observation.state": state,
             **{f"observation.images.{k}": np.zeros((192, 320, 3), np.uint8) for k in ("head", "wrist_left", "wrist_right")}}
    out = st.act(frame)
    obs = log[0]
    assert obs["video"]["head"].shape == (1, 1, 192, 320, 3) and obs["video"]["head"].dtype == np.uint8
    assert {g: v.shape for g, v in obs["state"].items()} == {"left_arm": (1, 1, 7), "right_arm": (1, 1, 7),
                                                             "grippers": (1, 1, 2), "waist": (1, 1, 5)}
    assert obs["state"]["right_arm"][0, 0, 0] == pytest.approx(0.07) and obs["state"]["waist"][0, 0, 0] == pytest.approx(0.16)
    assert obs["language"] == {LANGUAGE_KEY: [["Pick up the can and put it into the bin."]]}
    assert LANGUAGE_KEY == "annotation.human.task_description"
    assert out["action"].shape == (16, 21) and np.allclose(out["action"], state[None]) and not out["done"]
    assert st.last_info == {"server": "fake"}
    with pytest.raises(ValueError, match="192x320|dataset's"):  # a frame of another size: refused, not resized
        st.act({**frame, "observation.images.head": np.zeros((200, 320, 3), np.uint8)})
    with pytest.raises(RldxError, match="no action group"):
        rows_from_actions({"left_arm": np.zeros((1, 16, 7))})
    with pytest.raises(RldxError, match=r"left_arm: shape \(1, 16, 3\), want \(1, horizon, 7\)"):
        rows_from_actions({g: np.zeros((1, 16, 3)) for g in ("left_arm", "right_arm", "grippers", "waist")})
    assert st.act({**frame, "frame_index": 40 * 30})["done"]  # params.episode_s 40: RLDX has no done of its own


def test_rldx_policy_runs_through_the_registry_at_30hz_with_a_fake_server():
    from roplay.factory.rldx.policy import InProcessTransport, RldxPolicy

    m = parse_manifest(__import__("yaml").safe_load(open("configs/skill_manifests/pick_rldx.yaml")))
    m = m.model_copy(update={"params": {**m.params, "episode_s": 1.0}})
    log = []
    pol = RldxPolicy(m, transport=InProcessTransport(_fake_server(log), sizes=obs_config(m).sizes))
    reg = SkillRegistry()
    reg.register(m, impl=pol)
    from roplay.storage.schemas import PerceivedObject

    can = PerceivedObject(object_id="can_0", label="can", station="table", pose=(0.5, 0, 0.8, 0),
                          extents=(0.06, 0.06, 0.12), shape="cylinder")
    robot = FakeRobot(P, start={ARM[3]: -0.5})
    q = robot.joint_positions(list(robot.q))
    r = reg.run("pick_rldx", robot, {"item": can}, {"item": "can_0"})
    assert r.ok, r.say
    pt = r.data["policy_timing"]
    assert pt["lead_steps"] == 2 and pt["first_wait_s"] == pytest.approx(0.06) and pt["late"] == 0
    assert len(log) == pt["calls"] >= 4
    assert robot.joint_positions(list(robot.q)) == pytest.approx(q)  # it held its state: nothing moved
    t = [e.t for e in robot.entries("servo")]
    assert np.allclose(np.diff(t), DT)


def test_the_zmq_client_says_what_is_missing_and_the_envelope_codec_round_trips():
    from roplay.factory.rldx.policy import RldxEnvelope, ZmqTransport

    if "zmq" not in sys.modules and not _have("zmq") or not _have("msgpack"):
        with pytest.raises(ImportError, match="pyzmq and msgpack"):
            ZmqTransport("tcp://127.0.0.1:5555")
    a = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    enc = RldxEnvelope.encode_np(a)
    assert enc["__ndarray_class__"] and isinstance(enc["as_npy"], bytes)
    b = RldxEnvelope.decode_np(enc)
    assert b.dtype == a.dtype and np.array_equal(a, b)
    assert RldxEnvelope.decode_np({"x": 1}) == {"x": 1}


def _have(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def test_the_example_manifest_loads_without_importing_the_client():
    sys.modules.pop("roplay.factory.rldx.policy", None)
    reg = SkillRegistry.load("configs/skill_manifests")
    assert "pick_rldx" in reg and not reg.loaded("pick_rldx")
    assert "roplay.factory.rldx.policy" not in sys.modules
    m = reg.manifest("pick_rldx")
    assert (m.safety.mode, m.policy.rate_hz, m.policy.horizon, m.policy.execute, m.policy.max_delay_steps) == \
        ("monitor", 30, 16, 8, 4)
    assert m.params["server"].startswith("tcp://") and m.policy.obs.image_size == [192, 320]
    from roplay.storage.schemas import PerceivedObject

    can = PerceivedObject(object_id="can_0", label="can", station="table", pose=(0.5, 0, 0.8, 0),
                          extents=(0.06, 0.06, 0.12), shape="cylinder")
    r = reg.run("pick_rldx", FakeRobot(P), {"item": can}, {"item": "can_0"}, real=True)
    assert r.status == "refused" and "not cleared for the real robot" in r.say
    assert "roplay.factory.rldx.policy" not in sys.modules  # refused before anything was imported
