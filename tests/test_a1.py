"""A1: the step-close grip, the tabletop scene + rehearsal, and RealG2's safety rules (fake GDK)."""

import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from roplay.embodiment import make_end_effector
from roplay.embodiment.profile import load_profile
from roplay.robot.fake import FakeRobot
from roplay.robot.safety import SafetyViolation

from tests._sim_clock import patch_sleep

G2 = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2")
SNAP = Path(__file__).resolve().parents[1] / "data" / "robot" / "snap_1130" / "pose_tf.json"
PROFILE = load_profile("agibot_g2_omnipicker")


# --- step-close grip ---------------------------------------------------------------------------
def _gripper(item_m):
    r = FakeRobot(PROFILE)
    g = make_end_effector(r, "right_tool")
    g.open_to(0.11)
    r.place_object_between_fingers("right_tool", item_m)
    return r, g


def test_step_close_stops_at_the_first_stall_when_the_item_is_narrower_than_seen():
    r, g = _gripper(0.062)  # seen as 70 mm, really 62 mm (depth error at the far end)
    g.grasp(0.070)
    assert g.is_holding()
    cmds = [c for c, _ in g.steps]
    assert cmds[0] == pytest.approx(0.068) and all(a - b == pytest.approx(0.002) for a, b in zip(cmds, cmds[1:]))
    assert g.steps[-1][1] == pytest.approx(0.062, abs=1e-4)  # fingers stopped on the item
    assert 0.0015 < 0.062 - cmds[-1] <= 0.0035  # squeezed ~2 mm, not the 10 mm a fixed squeeze gave


def test_step_close_first_step_when_the_item_is_wider_than_seen():
    r, g = _gripper(0.068)
    g.grasp(0.066)
    assert g.is_holding() and len(g.steps) == 1


def test_step_close_gives_up_after_the_max_squeeze_with_nothing_there():
    r, g = _gripper(None)
    g.grasp(0.066)
    assert not g.is_holding()
    assert g.steps[-1][0] == pytest.approx(0.066 - g.MAX_SQUEEZE_M)  # never closed further than that


# --- tabletop scene + rehearsal ------------------------------------------------------------------
def _snap_joints():
    j = json.loads(SNAP.read_text())["joints"]
    return {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def test_random_tabletops_build():
    from roplay.sim.scene import build_scene
    from roplay.sim.tabletop import random_tabletop, to_scene

    for seed in range(3):
        meas = random_tabletop(seed)
        assert 3 <= len(meas.items) <= 6
        m, _ = build_scene(to_scene(meas, seed))
        assert m.body("table_work").id > 0 and m.body("bin").id > 0


def test_rehearsal_passes_for_a_can_in_reach_and_fails_without_touching_for_one_out_of_reach():
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas

    def scene(x, y):
        # (the bin 7 cm further out than it was: from y -0.55 the retreat passed its rim 16 mm off, under
        # the gate's REHEARSE_GAP)
        return TabletopMeas(table=TableMeas(near_x=0.46, height=0.76),
                            bin=BinMeas(x=0.70, y=-0.62, size=(0.25, 0.20, 0.15), z=0.76),
                            items=[ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122],
                                            x=x, y=y, mass=0.03)])

    ok = rehearse(scene(0.64, -0.10), "can_0", _snap_joints(), arms=["right"])
    assert ok["ok"], ok["why"]
    assert ok["pick"]["data"]["skill"] == "shape"  # no skill file for "can": grips from its shape
    assert ok["home_ok"] and not ok["hits"]
    far = rehearse(scene(0.95, 0.30), "can_0", _snap_joints(), arms=["right"])
    assert not far["ok"] and far["pick"]["status"] == "failed"


def test_fixed_torso_and_base_still_offers_more_than_one_grip():
    from roplay.motion.stance import StanceChooser, pick_options

    ch = StanceChooser(PROFILE)
    opts = pick_options([0.62, -0.12, 0.80], height=0.12)
    for o in opts:
        o.arm = "right"
    torso = {k: v for k, v in _snap_joints().items() if "_body_" in k}
    cands = ch.choose(opts, torso_now=torso, arms=["right"], top=6, allow_base=False, allow_torso=False)
    assert len({c.option for c in cands}) > 1
    for c in cands:
        assert c.shift == (0.0, 0.0, 0.0)
        assert all(c.torso[j] == pytest.approx(torso[j], abs=1e-6) for j in torso)


# --- RealG2 on a fake GDK ---------------------------------------------------------------------------
class _GDKRobot:
    def __init__(self, q):
        self.q, self.sent, self.ee_cmds = dict(q), [], []
        self.ee = {"left": -0.5, "right": -0.5}

    def get_joint_states(self):
        return {"states": [{"name": n, "position": v, "error_code": 0} for n, v in self.q.items()]}

    def get_joint_limits(self):
        return {n: {"min": -3.0, "max": 3.0} for n in self.q}

    def joint_servo_control(self, req):
        self.q.update(zip(req.joint_names, req.joint_positions))
        self.sent.append(dict(zip(req.joint_names, req.joint_positions)))
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {}

    def move_end_effector_joint(self, pos, vel, group):
        self.ee_cmds.append((group, pos[0]))
        self.ee[group.split("_")[0]] = pos[0]

    def get_end_state(self):
        return {f"{s}_end_state": {"end_states": [{"position": p, "effort": 0.0, "err_code": 0}]}
                for s, p in self.ee.items()}


@pytest.fixture
def real(tmp_path, monkeypatch):
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test: no console heartbeat
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import motion_gate
    from real_g2 import RealG2

    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    q = {n: 0.0 for n in PROFILE.joints}
    q.update(_snap_joints())
    gdk_robot = _GDKRobot(q)
    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.64, y=-0.1)])
    robot = RealG2(gdk_robot, to_scene(meas), log=lambda s: None)
    yield robot, gdk_robot, motion_gate
    robot.end_servo()  # a test that leaves its stream open ends it here, as a tool's end does (GC back on)
    motion_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)


def test_real_torso_joints_are_never_streamed_and_must_not_move(real):
    robot, gdk, _ = real
    arm = PROFILE.arms["right"].joints
    torso = robot.torso_joints
    q_arm = robot.commanded_positions(arm)
    q_torso = robot.joint_positions(torso)
    robot.servo(torso + arm, q_torso + [q_arm[0] + 0.001] + q_arm[1:])
    assert gdk.sent and not set(torso) & set(gdk.sent[-1])  # torso held, not sent
    with pytest.raises(SafetyViolation, match="torso"):
        robot.servo(torso + arm, [q_torso[0] + 0.01] + q_torso[1:] + q_arm)


def test_real_pause_holds_the_trajectory_until_resume(real):
    robot, gdk, gate = real
    j = PROFILE.arms["right"].joints[0]
    q0 = robot.commanded_positions([j])[0]
    robot.servo([j], [q0])
    gate.pause("test")
    threading.Timer(0.15, gate.rearm).start()
    t0 = time.monotonic()
    robot.servo([j], [q0 + 0.002])  # blocks while paused, then takes this step
    assert time.monotonic() - t0 > 0.1
    sent = [s[j] for s in gdk.sent[1:]]
    held = [v for v in sent if v == pytest.approx(q0, abs=1e-9)]
    assert len(held) > 5  # nothing moved while paused
    assert all(q0 - 1e-9 <= v <= q0 + 0.002 + 1e-9 for v in sent)  # then back on the planned path, never past it
    assert gdk.sent[-1][j] == pytest.approx(q0 + 0.002)  # carried on after RESUME (eased in, rejoined the plan)


def test_real_stream_lets_the_gc_guard_go_when_a_tick_raises(real, monkeypatch):
    # an exception out of a tick other than a stop (the GDK, Ctrl-C) must not leave the GC off for the rest
    # of the process when nobody calls end_servo() / rt_idle() after it (12-06 full run)
    import gc

    robot, gdk, _ = real
    j = PROFILE.arms["right"].joints[0]
    q0 = robot.commanded_positions([j])[0]
    robot.servo([j], [q0])
    assert robot.rt.depth == 1 and not gc.isenabled()  # the guard is on while it streams

    def boom(req):
        raise RuntimeError("GDK went away")

    monkeypatch.setattr(gdk, "joint_servo_control", boom)
    with pytest.raises(RuntimeError):
        robot.servo([j], [q0 + 0.001])
    assert robot.rt.depth == 0 and gc.isenabled() and gc.get_freeze_count() == 0


def test_real_gripper_range_and_gate(real):
    robot, gdk, gate = real
    robot.command_end_effector("right_tool", [-0.4])
    assert gdk.ee_cmds[-1] == ("right_tool", -0.4)
    assert robot.end_effector_state("right_tool").position == [-0.4]
    with pytest.raises(SafetyViolation):
        robot.command_end_effector("right_tool", [0.2])
    gate.stop("test")
    with pytest.raises(gate.MotionStopped):
        robot.command_end_effector("right_tool", [-0.3])


def test_real_mirror_follows_commands_and_releases(real):
    robot, _, _ = real
    j = PROFILE.arms["right"].joints[0]
    q0 = robot.commanded_positions([j])[0]
    robot.servo([j], [q0 + 0.002])
    robot.sync()  # the mirror holds what the robot reads (refreshed at most every SYNC_S)
    assert robot.d.qpos[robot._qadr[j]] == pytest.approx(robot.joint_positions([j])[0])
    robot.believe_item_at("can_0", (0.66, -0.55, 0.77))
    assert robot.d.body("can_0").xpos[:2] == pytest.approx([0.66, -0.55])
    assert robot.base_pose() == (0.0, 0.0, 0.0)
    with pytest.raises(SafetyViolation):
        robot.shift_base(0.1, 0.0, 0.0)


def test_real_mirror_fingers_follow_gripper_commands(real):
    # left closed, the mirror's fingers made the IK stop 8.6 mm short of a can on the robot (2026-12-01)
    robot, _, _ = real
    j = PROFILE.end_effectors["right_tool"].joint
    robot.command_end_effector("right_tool", [-0.6])
    assert robot.d.qpos[robot._qadr[j]] == pytest.approx(-0.6, abs=1e-3)


# --- equivalence: RealG2 driving the twin as its hardware -------------------------------------
class _SimGDK:
    """The vendor GDK's calls answered by a SimRobot: RealG2's whole code path (mirror, safety,
    gate, Servo, step-close) runs against physics, and the twin's truth says where the can ended."""

    def __init__(self, sim):
        self.sim = sim

    def sleep(self, dt):  # the robot holds its targets while nothing streams (the vendor watchdog)
        if dt > 0:
            if self.sim._last_servo_t is not None:
                self.sim.end_servo()
            self.sim.advance(dt)

    def get_joint_states(self):  # position, velocity, effort (the real robot's fields)
        from roplay.runtime.navigation.twin_hw import joint_states

        return joint_states(self.sim)

    def get_joint_limits(self):
        from g2math import LIMIT_MARGIN
        return {n: {"min": self.sim.profile.safe_range(n)[0] - LIMIT_MARGIN,
                    "max": self.sim.profile.safe_range(n)[1] + LIMIT_MARGIN} for n in self.sim.profile.joints}

    def joint_servo_control(self, req):
        gap = self.sim.profile.control.watchdog_gap_s
        if self.sim._last_servo_t is not None and self.sim.now() - self.sim._last_servo_t > gap:
            self.sim.end_servo()
        self.sim.servo(list(req.joint_names), list(req.joint_positions))
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {}

    def move_end_effector_joint(self, pos, vel, group):
        self.sim.command_end_effector(group, list(pos))

    def get_end_state(self):
        return {f"{n.split('_')[0]}_end_state": {"end_states": [
            {"position": self.sim.end_effector_state(n).position[0], "effort": 0.0, "err_code": 0}]}
            for n in self.sim.profile.end_effectors}


@pytest.mark.parametrize("scene_dir,item,arm_side", [("live4", "can_0", "right"), ("cube_1205", "obj_4", "right"),
                                                    ("cube_left_1305/scene_mirror_1446.yaml", "obj_4", "left")])
def test_realg2_on_the_twin_plans_and_lands_like_the_rehearsal(tmp_path, monkeypatch, scene_dir, item, arm_side):
    """cube_1205: robot day 12-05, the mirror's cube stayed on the table while the real hand held it up
    high (grasp point 24 mm up the cube); the carry check read the mirror and opened the real gripper.
    Left arm: the 14:46 look (the 13:05 one has no clean left grip once its cube stays where it was seen by
    the bin: every low-elbow reach passes within 1 cm of the head camera's view edge -- a head-turn look's job).
    This tests the real backend's plumbing (mirror, replays, carry check), not whether the grip holds: the
    twin runs with the firm pre-12-05 contact and no contact draws (the default contact refuses these side
    grips on purpose: tests/test_grip_draws.py, roplay.sim.calib.grip_grid)."""
    from roplay.sim import g2_model

    monkeypatch.setattr(g2_model, "_grip", g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0,
                                                                item_pairs=False))
    # the twin standing in for the hardware reads as the twin: no real reading offset (+4.7 mm), else every stall
    # reads ~5 mm narrower than expected and grab calls it a miss (STALL_MISS_*, 12-12)
    import roplay.motion.fingers as _fingers

    monkeypatch.setattr(_fingers, "reading_offset", lambda profile, real=False: 0.0)
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test: no console heartbeat
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.sim.rehearse import rehearse, run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    sd = Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / scene_dir
    sd, scene_file = (sd.parent, sd.name) if sd.suffix == ".yaml" else (sd, "scene.yaml")
    meas = load(sd / scene_file)
    joints = json.loads((sd / "start_joints.json").read_text()) if (sd / "start_joints.json").exists() else _snap_joints()
    reh = rehearse(meas, item, joints, arms=[arm_side], record=True, draws=())
    assert reh["ok"], reh["why"]
    tr = reh["traj"]  # the rehearsal's twin trajectory, for the console's plan view (logging only)
    assert len(tr["t"]) > 100 and len(tr["q"]) == len(tr["t"]) and all(len(r) == len(tr["names"]) for r in tr["q"])
    moved, still = ("idx61_arm_r_joint1", "idx21_arm_l_joint1")[:: 1 if arm_side == "right" else -1]
    assert moved in tr["names"] and still in tr["const"]  # the chosen arm moved, the other didn't
    assert [s for _, s in tr["stages"]][1].startswith("pick:") and len(tr["item"]["pose"]) == len(tr["t"])

    hw = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)  # Servo's pacing: physics keeps the time
    patch_sleep(monkeypatch, real_g2, gdk.sleep)  # waits let the physics run
    robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=[arm_side])
    arm = [j for a in PROFILE.arms.values() for j in a.joints]
    from roplay.sim.trajrec import MeasuredRecorder

    rows = lambda: gdk.get_joint_states()["states"]  # noqa: E731
    rec = MeasuredRecorder(robot, lambda: ([r["name"] for r in rows()], [r["position"] for r in rows()]), sk)
    sk.only_grip = reh["pick"]["data"]["grip"]  # as pick_place --real does
    sk.only_drop = reh["drop"]["data"]["spot"]
    from roplay.sim.rehearse import rehearsed_segment

    # cut short as the 25 Hz recording can be (its last sample with the arm still gliding in): the hand-off
    # to the next move must not jump (robot day 12-05: 17 mrad in one tick, stopped by the 0.3 rad/s rule)
    sk.replay_reach = rehearsed_segment(reh["traj"], "pick:reach")[:-2]
    sk.replay_carry = rehearsed_segment(reh["traj"], "discard:carry")[:-2]
    sk.replay_retreat = rehearsed_segment(reh["traj"], "discard:retreat", to_end=True)
    assert sk.replay_retreat and len(sk.replay_retreat) >= 2
    robot.set_tube(reh["traj"])  # as pick_place --real: every command stays near the rehearsed path
    out = run_pick_place(robot, sk, item, dict(zip(arm, robot.joint_positions(arm))))
    rec.detach()
    meas_tr = rec.to_dict()
    assert meas_tr["measured"] and len(meas_tr["t"]) >= 2 and moved in meas_tr["names"]
    assert out["ok"], out["why"]
    assert out["pick"]["data"]["grip"] == reh["pick"]["data"]["grip"]
    assert out["drop"]["data"]["spot"] == reh["drop"]["data"]["spot"]
    pose = [g for g in out["grasp_log"] if g["kind"] == "grasp_pose"][0]
    assert pose["err_m"] < 0.003  # the hand really got to the grasp point (measured in the physics)
    b, p = meas.bin, hw.d.body(item).xpos  # the twin's truth: the item is in the bin
    assert abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2]
    assert not hw.faults
    how = [e.data.get("how") for e in robot.entries("retreat_how")]
    assert "replay" in how, how  # the real retreat is the rehearsal's own
    for kind in ("reach_replay", "carry_how"):  # and so are its reach and its carry
        assert [e.data.get("how") for e in robot.entries(kind)] == ["replay"], (kind, robot.entries(kind))
    # replayed from the rehearsal's own commands, tick for tick (same path, same timing)
    assert all(e.data.get("timed") for k in ("reach_replay", "carry_how", "retreat_how") for e in robot.entries(k)
               if e.data.get("how") == "replay")
    rc = robot.receipt()  # the per-tick rule held on every requested and sent step, the tube on every command
    assert rc["ok"] and not rc["violations"], rc
    assert rc["requested_top_speed_rad_s"] <= 0.3 * 1.01 and rc["top_speed_rad_s"] <= 0.3 + 1e-6, rc
    assert rc["tube_max_mrad"] < 100, rc
    motion_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)


@pytest.mark.parametrize("scene_dir,item", [("live4", "can_0"), ("cube_1205", "obj_4")])
def test_realg2_backs_off_along_the_rehearsed_line(tmp_path, monkeypatch, scene_dir, item):
    """The real run's back-off (here: the stall check refuses, as when the fingers stall on an edge) goes back out
    along the rehearsal's own line in, reversed -- the same joints, so it stays in the 100 mrad tube. Planned again
    from the grasp it could take another arm shape for the same hand line: twin 12-08, forced back-offs 6-53 mrad
    off the rehearsed path (realistic bench cube_right 6, 12-07: 102 mrad, a safety stop)."""
    from roplay.sim import g2_model

    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")  # (the back-off, not the grip: the old families' grip)

    monkeypatch.setattr(g2_model, "_grip", g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0,
                                                                item_pairs=False))
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    import roplay.motion.grab as grab_mod
    from roplay.runtime.g2.rehearsed import _starts_at_rest_of
    from roplay.sim.rehearse import rehearse, rehearsed_segment, run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    sd = Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / scene_dir
    meas = load(sd / "scene.yaml")
    joints = json.loads((sd / "start_joints.json").read_text()) if (sd / "start_joints.json").exists() else _snap_joints()
    reh = rehearse(meas, item, joints, arms=["right"], record=True, draws=())
    assert reh["ok"], reh["why"]
    hw = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=["right"])
    sk.only_grip = reh["pick"]["data"]["grip"]
    tr = reh["traj"]
    sk.replay_reach = rehearsed_segment(tr, "pick:reach")  # as RehearsedSkills.pick sets them for a real run
    sk.replay_lines = {lb: seg for lb in ("pre", "grasp")
                       if (seg := rehearsed_segment(tr, f"pick:{lb}")) and not _starts_at_rest_of(seg, "pick:reach")}
    robot.set_tube(tr)
    real = grab_mod.grab

    def refused_stall(r, *a, **k):  # the real run only: a stall no pads give (the rehearsal passed it)
        return real(r, *a, **{**k, "stall_m": 0.0, "stall_sigma_m": 0.0002})

    monkeypatch.setattr(grab_mod, "grab", refused_stall)
    sk.at = "table"
    _, objs = sk.look("table")
    pick = sk.pick(next(o for o in objs if o.object_id == item))  # (the pick only: RehearsedSkills drops the tube
    assert not pick.ok  # after a failed pick; the way home isn't the rehearsed path) -- aborted on the stall
    backs = [e.data for e in robot.entries("back_off_replay")]
    assert backs and backs[0]["how"] in ("replay", "replay_from"), backs  # the rehearsed line, reversed
    rc = robot.receipt()
    assert not rc["violations"] and not hw.faults, rc
    assert rc["tube_max_mrad"] < 15, rc  # (planned again: 6-53 mrad on the 12-08 benches)
    motion_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)


def test_in_hand_camera_check():
    """The head camera says 'held' only when something that isn't the robot hangs under the hand."""
    import json

    import numpy as np

    from roplay.embodiment import load_profile
    from roplay.perception.in_hand import InHand

    P = load_profile("agibot_g2_omnipicker")
    ih = InHand(P)
    J = json.loads((Path(__file__).parent.parent / "data/robot/a1/live14/live14_alljoints.json").read_text())
    widths = {"right_tool": 0.04, "left_tool": 0.11}
    ih._set(J, widths)
    real = ih.cams.render("head_depth").astype(np.uint16)  # the robot alone, as the camera would see it
    empty = ih.check(real, J, "right", [0.05, 0.05, 0.08], widths=widths)
    assert not empty["held"], empty
    # paint a 4 x 4 x 6 cm block hanging just under the right TCP into the depth frame
    t = ih.tcp_base("right")
    g = np.mgrid[-0.02:0.02:0.002, -0.02:0.02:0.002, -0.07:-0.01:0.002].reshape(3, -1).T + t
    from roplay.perception.camera import depth_reading

    uv, z = depth_reading(P, ih.geo, "head_depth", J).project(g)  # registered to colour: its pose, intrinsics, lens
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (z > 0) & (u >= 0) & (u < real.shape[1]) & (v >= 0) & (v < real.shape[0])
    held = real.copy()
    for uu, vv, z in zip(u[ok], v[ok], z[ok] * 1000):
        if held[vv, uu] == 0 or z < held[vv, uu]:
            held[vv, uu] = int(z)
    got = ih.check(held, J, "right", [0.05, 0.05, 0.08], widths=widths)
    assert got["held"], got


def test_recover_retreats_up_then_home(monkeypatch, tmp_path):
    """After a software error mid-reach, recover() (RealG2's real code path, physics behind the GDK)
    lifts the hand straight up and brings the arm back to the start pose without touching anything."""
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test: no console heartbeat
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.motion.cartesian import move_tcp
    from roplay.sim.rehearse import recover
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    meas = load(Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / "live4" / "scene.yaml")
    hw = SimRobot(scene=to_scene(meas), start_joints=_snap_joints(), sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=["right"])
    ik = sk.gp.iks["right"]
    home = dict(zip(robot.arm_joints, robot.joint_positions(robot.arm_joints)))
    # out toward the can, as if a reach had stopped part way
    ik.sync(robot.d.qpos)
    p, q = ik.fk(frame="world")
    it = meas.item("can_0")
    move_tcp(robot, ik, [it.x - 0.10, it.y, p[2] - 0.08], q, frame="world", speed=0.1, sync_qpos=robot.d.qpos)
    moved = max(abs(a - home[j]) for j, a in zip(ik.joints, robot.joint_positions(ik.joints)))
    assert moved > 0.1
    out = {}
    recover(robot, sk, home, out)
    assert out["recover"].get("home_ok"), out
    back = max(abs(a - home[j]) for j, a in zip(ik.joints, robot.joint_positions(ik.joints)))
    assert back < 0.02, back
    # the safety receipt: every command checked, none refused, never over the speed cap
    r = robot.receipt()
    assert r["commands_checked"] > 100 and r["violations"] == [] and r["ticks"] > 100, r
    assert r["top_speed_rad_s"] <= r["speed_cap_rad_s"] and r["health_after"] == [], r
    # a command outside the joint limits is refused, and the receipt says so
    j = robot.arm_joints[0]
    with pytest.raises(real_g2.SafetyViolation):
        robot.servo([j], [99.0])
    r = robot.receipt()
    assert not r["ok"] and len(r["violations"]) == 1 and j in r["violations"][0], r
    motion_gate.release_motion()


def test_recover_brings_a_leaning_torso_back_to_the_start_crouch():
    """--recover --torso: after a run stopped mid-lean, the rehearsal (a twin of the robot as it is)
    brings the arm up, then the torso and arms back to the start crouch, touching nothing."""
    from roplay.motion import ArmIK
    from roplay.motion.grab import lean_holding_hands
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.grasp_bench import demo_table
    from roplay.sim.rehearse import rehearse_recover
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    start = _snapshot_joints(SNAPSHOT)
    meas = demo_table(1, start)
    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
    body = r.profile.groups["body"]
    names = [j for a in r.profile.arms.values() for j in a.joints] + list(body)
    home = dict(zip(names, r.joint_positions(names), strict=True))
    iks = {a: ArmIK(r.profile, r.m, a) for a in r.profile.arms}
    lean = {j: home[j] for j in body}
    lean[body[1]] -= 0.15  # straighten the hips a little: the torso has moved away from the start crouch
    lean_holding_hands(r, iks, lean, sync_qpos=r.d.qpos)
    r.advance(0.5)
    now = dict(zip(list(r.profile.joints), r.joint_positions(list(r.profile.joints)), strict=True))
    assert abs(now[body[1]] - home[body[1]]) > 0.1
    out = rehearse_recover(meas, now, home)
    assert out["ok"], out


def test_carry_pose_check_from_the_rest_crouch():
    """The robot-day carry check (rest crouch -> the drive's carry pose -> rest, base still) passes in
    open floor and refuses at the demo table (the carry pose's hands would go into it)."""
    from roplay.runtime.g2.carry_pose_test import DEMO_TABLE, _open_floor, plan
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.tabletop import load

    j = _snapshot_joints(SNAPSHOT)
    ok = plan(j, _open_floor(load(DEMO_TABLE)))
    assert ok["ok"] and ok["min_gap_m"] >= 0.03 and ok["carry_reach_m"] <= ok["footprint_limit_m"], ok
    assert not plan(j, load(DEMO_TABLE))["ok"]


def test_measured_recorder_samples_after_commands_and_never_changes_them():
    from roplay.sim.trajrec import MeasuredRecorder

    class R:
        def __init__(self):
            self.sent, self.q, self.activity = [], 0.0, "pick:reach:x"

        def servo(self, names, pos):
            self.sent.append(list(pos))
            self.q = pos[0]

        def wait(self, dt):
            time.sleep(dt)

    r = R()
    rec = MeasuredRecorder(r, lambda: (["a", "b"], [r.q, 1.0]), r, hz=200)
    for k in range(20):
        r.servo(["a"], [0.01 * k])
        time.sleep(0.006)
    r.wait(0.03)
    rec.detach()
    assert r.sent == [[0.01 * k] for k in range(20)]  # the commands went out unchanged
    assert R.servo is type(r).servo and "servo" not in vars(r)  # detach put the real methods back
    d = rec.to_dict()
    assert d["names"] == ["a"] and d["const"] == {"b": 1.0} and len(d["t"]) >= 10
    assert d["stages"] == [[0.0, "pick:reach:x"]]
