"""The contact watch's 12-15 thresholds (logging only), on a two-joint model: a torso joint that reports no effort
(the real G2's torso: ~171 N*m of model gravity torque on idx02_body_joint2 against an effort of ~0) no longer reads
as contact; an arm joint pushed past 6 N*m does; a normal arm residual (the real moves' worst, 4 N*m) does not."""

import mujoco
import numpy as np

from roplay.runtime.g2 import contact_watch as cw

XML = """<mujoco><option gravity="0 0 -9.81"/><worldbody>
<body name="torso"><joint name="idx02_body_joint2" type="hinge" axis="0 1 0"/>
  <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05" mass="30"/>
  <body name="arm" pos="0.3 0 0"><joint name="idx61_arm_r_joint1" type="hinge" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="2"/></body></body>
</worldbody></mujoco>"""
NAMES = ["idx02_body_joint2", "idx61_arm_r_joint1"]


def _gravity(m, q):
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_comVel(m, d)
    out = np.zeros(m.nv)
    mujoco.mj_rne(m, d, 0, out)
    return out


def _run(limits, arm_extra_nm, ticks=20):
    m = mujoco.MjModel.from_xml_string(XML)
    q = np.zeros(2)
    g = _gravity(m, q)
    st = {"idx02_body_joint2": {"position": 0.0, "effort": 0.0, "velocity": 0.0},  # the torso: no effort reported
          "idx61_arm_r_joint1": {"position": 0.0, "effort": float(g[1] + arm_extra_nm), "velocity": 0.0}}
    lines = []
    w = cw.ContactWatch(lambda: st, tau_s=0.075, rate=100.0, log=lines.append, limits=limits)
    w.start(NAMES, model=m, qpos0=q, what="left+right")
    for _ in range(ticks):
        w.tick([0.0, 0.0], held=False, slack_s=0.005)
    return w.end(), lines, abs(g[0])


def test_torso_without_effort_is_not_contact_and_the_old_limits_said_it_was():
    new = cw.thresholds(None, env={})
    c, lines, torso_g = _run(new, arm_extra_nm=0.0)
    assert torso_g > 50  # the model's torso gravity torque the real effort never shows
    assert c["would_stop_ticks"] == 0 and not lines and c["torque_joint"] == "idx61_arm_r_joint1"
    old = dict(new, track_rad=0.03, torque_nm=8.0, torque_skip=[])  # the twin numbers before 12-15
    c_old, lines_old, _ = _run(old, arm_extra_nm=0.0)
    assert c_old["would_stop_ticks"] > 0 and c_old["torque_joint"] == "idx02_body_joint2"


def test_arm_contact_over_6_nm_would_stop_and_a_normal_residual_does_not():
    lim = cw.thresholds(None, env={})
    normal, lines, _ = _run(lim, arm_extra_nm=4.0)  # the worst normal arm move 12-12..12-15 (carrying 0.105 kg)
    assert normal["would_stop_ticks"] == 0 and not lines
    push, lines, _ = _run(lim, arm_extra_nm=7.6)  # the weakest vendor contact trip (12-14, place:lower)
    assert push["would_stop_ticks"] > 0 and push["torque_max_nm"] > 6.0
    assert any("would have stopped (torque, logging only)" in x for x in lines)


def test_torque_skip_env_override():
    t = cw.thresholds(None, env={"ROPLAY_CONTACT_TORQUE_SKIP": "body_joint, head_joint"})
    assert t["torque_skip"] == ["body_joint", "head_joint"] and "ROPLAY_CONTACT_TORQUE_SKIP" in t["source"]
    assert cw.torque_joints(["idx02_body_joint2", "idx13_head_joint3", "idx61_arm_r_joint1"], t["torque_skip"]) == [2]
