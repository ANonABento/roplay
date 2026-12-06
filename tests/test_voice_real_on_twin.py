"""The voice path's real-arm code (RehearsedSkills on RealG2) on twin hardware, from a real voice run's own
look and start pose. Robot day 12-05: the rehearsal passed, then 52 s into the real pick the 0.3 rad/s rule
stopped the arm (the wrist asked 17 mrad in one 10 ms tick)."""

import json
import sys
import types
from pathlib import Path

import pytest

from tests._sim_clock import patch_sleep

DIR = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "voice_1533"


@pytest.mark.skipif(not (DIR / "scene.yaml").exists(), reason="no robot-day scene")
def test_voice_pick_and_drop_on_twin_hardware_never_asks_faster_than_the_rule(monkeypatch, tmp_path):
    """The speed rule on the real-arm path, not whether the grip holds: like test_a1's plumbing tests the
    twin runs with the firm pre-12-05 contact the 12-05 run itself rehearsed with. Under the fitted default
    contact the rehearsal's top grip on this cube (topb, 26 mm backed out) slips at the lift -- though the
    robot's topa on the same cube (24 mm backed out, 12-05 08:56) held -- and the plan finds no other grip,
    so nothing would reach the rule."""
    from roplay.sim import g2_model
    from tests.test_a1 import G2, _SimGDK

    monkeypatch.setattr(g2_model, "_grip", g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0,
                                                                item_pairs=False))

    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, pose_stds, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    meas = load(DIR / "scene.yaml")
    home = json.loads((DIR / "start_joints.json").read_text())
    hw = SimRobot(scene=to_scene(meas), start_joints=home, sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    try:
        robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
        sk = RehearsedSkills(robot, stationary=True, allow_torso=False, arms=["right"])
        sk.pose_std = pose_stds(meas)
        sk.look_meas = meas  # as the voice session does: the look is the table it rehearses on
        sk.rest = {j: home[j] for j in robot.arm_joints}
        sk.at = "table"
        item = next(o for o in sk.perceive("table") if o.object_id == "obj_3")
        r = sk.pick(item)
        assert r.status == "done", r.say
        d = sk.discard(item)
        assert d.status == "done", d.say
        assert robot.req_top_speed <= 0.3 * 1.02, robot.req_top_speed
    finally:
        motion_gate.release_motion()
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)
