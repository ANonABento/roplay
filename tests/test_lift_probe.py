"""The lift probe (roplay/motion/grab.py lift_probe; grip plan step 3): after the close, lift 1.5 cm, hold
0.3 s, watch the finger width reading; a fall puts the item back and the retry takes the next grip family.
Robot day 12-05 16:43: the slipped side25 read 81.4 -> 67.9 mm (closing on air) after the cube left."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tests._sim_clock import patch_sleep

CUBE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / "cube_1205"
ITEM = "obj_4"


def _slippery(m, item: str, side: str = "r", mu: float = 0.3, torque_x: float = 0.3):
    """A forced slip in the twin: the pads and the item at low friction, the squeeze cut. Returns undo()."""
    ib = m.body(item).id
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ib
             or (f"gripper_{side}" in (m.geom(g).name or "") and m.geom_contype[g])]
    acts = [a for a in range(m.nu) if f"gripper_{side}" in (m.joint(m.actuator_trnid[a, 0]).name or "")]
    saved = (m.geom_friction[geoms].copy(), m.geom_priority[geoms].copy(), m.actuator_forcerange[acts].copy())
    for g in geoms:
        m.geom_friction[g, 0] = mu
        m.geom_friction[g, 1] = min(m.geom_friction[g, 1], mu * 0.02)
        m.geom_priority[g] = 0 if m.geom_bodyid[g] == ib else 1  # the pads' own (low) value
    m.actuator_forcerange[acts] *= torque_x
    assert geoms and acts

    def undo():
        m.geom_friction[geoms], m.geom_priority[geoms], m.actuator_forcerange[acts] = saved

    return undo


def _twin(meas, joints):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    names = [j for a in r.profile.arms.values() for j in a.joints] + list(r.profile.groups.get("body", []))
    sk.rest = dict(zip(names, r.joint_positions(names), strict=True))
    return r, sk, dict(sk.rest)


def test_switch_defaults_off_and_env_overrides(monkeypatch):
    from roplay.motion.grab import lift_probe_on

    monkeypatch.delenv("ROPLAY_LIFT_PROBE", raising=False)
    assert lift_probe_on() is False  # configs/motion_timing.yaml: off until the robot day
    for v, want in (("on", True), ("1", True), ("off", False), ("0", False)):
        monkeypatch.setenv("ROPLAY_LIFT_PROBE", v)
        assert lift_probe_on() is want


def test_rehearsed_segment_is_the_last_attempts():
    """A rehearsal whose first grip slipped at the probe ran the pick twice (reach, ..., put back, home;
    reach again with the next family): the real run is told the last grip (only_grip), so its replayed
    reach is the last run of the stage, not the reach to the grip that slipped (12-06: replaying that one
    took the real arm 102 mrad out of the rehearsed tube on the carry)."""
    from roplay.sim.rehearse import rehearsed_segment

    t, q, marks = [], [], []

    def move(name, a, b, n=20):  # a motion from rest to rest: servo ticks, then a pause
        t0 = (t[-1] + 0.5) if t else 0.0
        marks.append((len(t), name))
        for k in range(n):
            t.append(t0 + 0.002 * k)
            q.append([a + (b - a) * k / (n - 1)])

    move("pick:reach:obj", 0.0, 1.0)
    move("pick:back_off:obj", 1.0, 1.1)
    move("", 1.1, 0.0)
    move("pick:reach:obj", 0.0, 2.0)
    move("discard:carry:obj", 2.0, 3.0)
    traj = {"cmd": {"names": ["j"], "t": t, "q": q, "marks": marks, "const": {}}}
    seg = rehearsed_segment(traj, "pick:reach")
    assert seg[0]["j"] == 0.0 and seg[-1]["j"] == 2.0 and seg[0]["_stage"] == "pick:reach:obj"
    assert rehearsed_segment(traj, "discard:carry")[-1]["j"] == 3.0
    old = {"names": ["j"], "t": [0.0, 1.0, 2.0, 3.0, 4.0], "q": [[0.0], [1.0], [0.0], [2.0], [3.0]],
           "stages": [[0.0, "pick:reach:obj"], [1.0, ""], [2.0, "pick:reach:obj"], [3.0, "discard:carry:obj"]]}
    assert [w["j"] for w in rehearsed_segment(old, "pick:reach")] == [0.0, 2.0]  # (the first run: [0.0, 1.0])


@pytest.mark.parametrize("merge_lift", [True, False])
def test_held_grip_passes_the_probe(monkeypatch, merge_lift):
    """Both flows (pick_place's lift merged into the transport; the voice path's own lift): the probe runs
    where the item first leaves the table, the reading holds, the run goes on as before, under the gate.
    Under the fitted contact (pads mu 0.425, 3.75 N m) the snapshot pose's first family, side25@f2~, slips
    at the probe as side25 did on the robot 12-05 16:43: put back, the hand home, the retry's family holds.
    The grip that held is the one checked here (the slip and the way out of it are under the gate too)."""
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import load
    from tests.test_a1 import _snap_joints

    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "on")
    out = rehearse(load(CUBE / "scene.yaml"), ITEM, _snap_joints(), arms=["right"], merge_lift=merge_lift, prior=False)
    assert out["ok"], out["why"]
    p = out["pick"]["data"]["probe"]
    assert p["ok"] and "skipped" not in p, p
    assert abs(p["fall_m"]) < 0.0005 and not p["at_cmd"], p
    assert 0.010 <= p["up_m"] <= 0.020 and len(p["trace"]) >= 7 and p["lift_accel_m_s2"] > 0
    assert out["grips"][-1]["result"] == "held" and out["grips"][-1]["probe"]["trace"] == p["trace"]  # in grip_log
    for g in out["grips"][:-1]:  # any family before it slipped at the probe (not refused for something else)
        assert g["result"] == "slipped" and g["probe"]["ok"] is False, g
    if len(out["grips"]) > 1:
        assert out["pick"]["data"]["probe_retry"]["slipped"] == out["grips"][0]["grip"]


def test_forced_slip_is_caught_put_back_and_the_retry_takes_another_family(monkeypatch):
    """Low friction and a weak squeeze for the first grip: the reading falls to the close command at the
    probe; the cube goes back down, the fingers open, the hand backs off (all under the clearance gate);
    the first family is a slip in the grip log and the retry, with the twin's grip back to normal, holds
    with another family."""
    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")  # (the slip and the retry's other family: the old families')
    from roplay.motion import grab as grab_mod
    from roplay.motion.grip_log import grip_key
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.tabletop import load
    from tests.test_a1 import _snap_joints

    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "on")
    meas = load(CUBE / "scene.yaml")
    r, sk, home = _twin(meas, _snap_joints())
    undo = _slippery(r.m, ITEM)
    real_probe, calls = grab_mod.lift_probe, []

    def probe(*a, **kw):
        info, last = real_probe(*a, **kw)
        calls.append(dict(info, table_z=float(r.d.body(ITEM).xpos[2])))
        if not info["ok"]:
            undo()  # the next family gets the twin's normal grip
        return info, last

    monkeypatch.setattr(grab_mod, "lift_probe", probe)
    z0 = float(r.d.body(ITEM).xpos[2])
    gate = ClearanceGate(r, item=ITEM, stage=lambda: sk.activity or "",
                         held=lambda: sk.held.item if sk.held is not None and not (sk.activity or "").startswith("pick:")
                         else None).attach()
    out = run_pick_place(r, sk, ITEM, home)
    gate.detach()
    assert len(calls) == 2 and not calls[0]["ok"] and calls[1]["ok"], calls
    slip = calls[0]
    assert slip["at_cmd"] or slip["fall_m"] > 0.0005, slip
    assert abs(slip["table_z"] - z0) < 0.005  # (after the put-back: the cube back on the table)
    recs = sk.grip_log.records
    assert [x["result"] for x in recs] == ["slipped", "held"], recs
    assert recs[0]["probe"]["ok"] is False and grip_key(recs[0]["grip"]) != grip_key(recs[1]["grip"])
    assert [e.data for e in r.log if e.kind == "lift_probe_put_back"]
    assert out["ok"], out["why"]
    assert out["pick"]["data"]["probe_retry"]["slipped"] == recs[0]["grip"]
    assert gate.ok, gate.why()  # the put-back and the way out, clear like everything else


def test_realg2_on_twin_slip_puts_back_inside_the_rehearsed_tube(tmp_path, monkeypatch):
    """The real flow (pick_place --real): the rehearsal holds and passes (with the probe); on the 'robot'
    (RealG2 on a twin with a forced slip) the probe sees the fall and the put-back runs: every command
    within the rehearsed tube and under the per-tick cap; the pick reports a slip at the lift, the cube
    back on the table, the gripper open."""
    from tests.test_a1 import G2, PROFILE, _SimGDK, _snap_joints

    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")  # (the put-back, not the grip: built on the old families' grip)

    # the twin standing in for the hardware reads as the twin: no real reading offset (+4.7 mm), else every stall
    # reads ~5 mm narrower than expected and grab calls it a miss (STALL_MISS_*, 12-12)
    import roplay.motion.fingers as _fingers

    monkeypatch.setattr(_fingers, "reading_offset", lambda profile, real=False: 0.0)
    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "on")
    # the depth squeeze (12-12): the effort squeeze (12-14, default) holds even the forced-slippery cube, and this test
    # is about the put-back after a slip, not the squeeze
    monkeypatch.setenv("ROPLAY_GRIP_EFFORT", "0")
    # the probe's put-back mechanics, on the grip the worst-case physics picks (the default before 12-10): the
    # best guess picks a firmer family that the forced slip below doesn't move
    monkeypatch.setenv("ROPLAY_FAIL_SAFE_PHYSICS", "1")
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

    from roplay.sim.rehearse import rehearse, rehearsed_segment, run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    meas = load(CUBE / "scene.yaml")
    joints = _snap_joints()
    reh = rehearse(meas, ITEM, joints, arms=["right"], record=True, prior=False)
    assert reh["ok"], reh["why"]
    assert reh["pick"]["data"]["probe"]["ok"]
    # (under the fitted contact the rehearsal's first family slips and the retry's holds: the real run is
    # told the one that held, and replays the reach the rehearsal took to it -- the last pick:reach)
    assert reh["grips"][-1]["result"] == "held" and reh["grips"][-1]["grip"] == reh["pick"]["data"]["grip"]
    try:
        hw = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
        _slippery(hw.m, ITEM)
        gdk = _SimGDK(hw)
        patch_sleep(monkeypatch, g2common, lambda s: None)
        patch_sleep(monkeypatch, real_g2, gdk.sleep)
        robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
        sk = SimSkills(robot, stationary=True, allow_torso=False, arms=["right"])
        sk.only_grip = reh["pick"]["data"]["grip"]
        sk.only_drop = reh["drop"]["data"]["spot"]
        sk.replay_reach = rehearsed_segment(reh["traj"], "pick:reach")
        sk.replay_carry = rehearsed_segment(reh["traj"], "discard:carry")
        sk.replay_retreat = rehearsed_segment(reh["traj"], "discard:retreat", to_end=True)
        robot.set_tube(reh["traj"])
        arm = [j for a in PROFILE.arms.values() for j in a.joints]
        z0 = float(hw.d.body(ITEM).xpos[2])
        out = run_pick_place(robot, sk, ITEM, dict(zip(arm, robot.joint_positions(arm))))
        assert not out["ok"] and out["pick"]["stage"] == "lift", out["why"]
        d = out["pick"]["data"]
        assert d["slipped_at"] == "probe" and not d["probe"]["ok"], d.get("probe")
        assert "skipped" not in d["probe"]  # the put-back planned inside the tube before anything lifted
        assert [e for e in robot.entries("lift_probe_put_back")]
        assert [e.data["how"] for e in robot.entries("reach_replay")] == ["replay"]  # its reach, not re-planned
        assert abs(float(hw.d.body(ITEM).xpos[2]) - z0) < 0.005  # back on the table
        from roplay.embodiment import make_end_effector

        assert make_end_effector(hw, "right_tool").width() > d["probe"]["width_before_m"] + 0.005  # opened
        rc = robot.receipt()
        assert rc["ok"] and not rc["violations"], rc
        assert rc["requested_top_speed_rad_s"] <= 0.3 * 1.01 and rc["top_speed_rad_s"] <= 0.3 + 1e-6, rc
        assert rc["tube_max_mrad"] < 100, rc
        assert not hw.faults
        print(json.dumps({"probe": d["probe"], "tube_max_mrad": rc["tube_max_mrad"],
                          "top_speed": rc["top_speed_rad_s"]}))
    finally:
        motion_gate.release_motion()
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)


def test_slip_at_a_merged_lift_is_a_miss_at_the_lift_not_a_carry_over_the_table(monkeypatch):
    """The lift merged into the carry (pick_place's flow), no lift probe: a grip that lets go as the hand rises used
    to carry on to the bin with an empty hand -- the gate read "held item touching the table at discard:carry" and
    the drop "let go but it missed the bin" (stage sweep 12-08: 11 of 42 rehearsals on the 12-04/05 looks). The twin
    can see the item: at the top of the lift it stayed down, so the motion stops there and the receipt is the
    pick's own "slipped out at lift" (the grip logged as slipped, nothing counted as held, nothing 'dropped')."""
    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")  # (the old families: the forced slip is built on their grip)
    monkeypatch.delenv("ROPLAY_LIFT_PROBE", raising=False)
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.tabletop import load
    from tests.test_a1 import _snap_joints

    r, sk, home = _twin(load(CUBE / "scene.yaml"), _snap_joints())
    _slippery(r.m, ITEM)
    z0 = float(r.d.body(ITEM).xpos[2])
    gate = ClearanceGate(r, item=ITEM, stage=lambda: sk.activity or "",
                         held=lambda: sk.held.item if sk.held is not None and not (sk.activity or "").startswith("pick:")
                         else None).attach()
    out = run_pick_place(r, sk, ITEM, home, merge_lift=True)
    gate.detach()
    assert out["pick"]["status"] == "done"  # the fingers closed on it: the pick left the lift to the drop
    d = out["drop"]
    assert d["status"] == "failed" and d["stage"] == "lift" and "at lift: it slipped out" in d["say"], d
    assert d["data"]["slipped_at"] == "lift" and d["data"]["holding"] is None
    assert not out["ok"] and "slipped out" in out["why"] and "missed the bin" not in out["why"]
    assert sk.held is None and abs(float(r.d.body(ITEM).xpos[2]) - z0) < 0.01  # still on the table, nobody's
    assert [x["result"] for x in sk.grip_log.records] == ["slipped"], sk.grip_log.records
    assert not [v for v in gate.report()["violations"] if v.get("kind") == "held"], gate.why()
    stages = [e.data["what"].split(":")[1] for e in r.log if e.kind == "activity" and e.data.get("what")]
    assert stages[-1] == "lift" and "lower" not in stages and "release" not in stages, stages  # stopped at the lift's top
