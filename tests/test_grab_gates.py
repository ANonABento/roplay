"""The grab's gates on what really happened (review 2026-12-03): the hand's *measured* pose before the
fingers close (the commanded one always reads 0 error), and the stall width against the finger
model's pad contact after they close (an edge stalls wide). A twin pick of a cube from the A1 crouch."""

import json
from pathlib import Path

import numpy as np
import pytest

SNAP = Path(__file__).resolve().parents[1] / "data" / "robot" / "snap_1130" / "pose_tf.json"


def _skills():
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    j = json.loads(SNAP.read_text())["joints"]
    joints = {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}
    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.06, 0.06, 0.07], x=0.62,
                                        y=-0.12, yaw=0.3, mass=0.08)])
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    sk.at = "table"
    obj = next(o for o in sk.look("table")[1] if o.object_id == "cube_0")
    return r, sk, obj


def test_a_hand_that_lands_short_never_closes_and_backs_off(monkeypatch):
    import roplay.motion.grab as G

    r, sk, obj = _skills()
    real = G.measured_tcp

    def short(robot, ik, restore):  # the joints read as if the fingers sat on the item, 8 mm short
        import mink

        p = real(robot, ik, restore)
        a = mink.SO3(np.asarray(ik.fk(dict(restore), frame="world")[1])).as_matrix()[:, 2]
        return p - 0.008 * a

    monkeypatch.setattr(G, "measured_tcp", short)
    p0 = np.array(r.d.body("cube_0").xpos)
    rc = sk.pick(obj)
    assert rc.status == "failed" and rc.stage == "grasp", rc.say
    assert "short" in rc.say
    poses = [e.data for e in r.log if e.kind == "grasp_pose"]
    assert poses and not any(p["ok"] for p in poses)
    assert [p["attempt"] for p in poses[:2]] == [0, 1]  # came in once more before giving up
    assert not [e for e in r.log if e.kind == "grasp_steps"]  # the fingers never closed
    assert np.linalg.norm(np.array(r.d.body("cube_0").xpos) - p0) < 0.005
    assert sk.held is None


def test_a_transient_landing_retries_and_picks(monkeypatch):
    import roplay.motion.grab as G

    r, sk, obj = _skills()
    real = G.measured_tcp
    calls = []

    def once(robot, ik, restore):
        import mink

        p = real(robot, ik, restore)
        calls.append(1)
        if len(calls) > 1:
            return p
        a = mink.SO3(np.asarray(ik.fk(dict(restore), frame="world")[1])).as_matrix()[:, 2]
        return p - 0.008 * a

    monkeypatch.setattr(G, "measured_tcp", once)
    rc = sk.pick(obj)
    assert rc.status == "done", rc.say
    poses = [e.data for e in r.log if e.kind == "grasp_pose"]
    assert [p["ok"] for p in poses] == [False, True]


def test_a_stall_wider_than_the_pads_would_is_not_a_hold(monkeypatch):
    import roplay.motion.stance as ST

    r, sk, obj = _skills()
    fit = ST.GrabPlanner.fit_fingers

    def pads_say_narrower(self, *a, **k):  # as if the fingers had stopped on an edge, 10 mm wide of the pads
        kept, why = fit(self, *a, **k)
        for o in kept:
            if o.stall_m is not None:
                o.stall_m -= 0.010
        return kept, why

    monkeypatch.setattr(ST.GrabPlanner, "fit_fingers", pads_say_narrower)
    rc = sk.pick(obj)
    assert rc.status == "failed" and rc.stage == "grasp", rc.say
    assert "wider than the pads" in rc.say
    checks = [e.data for e in r.log if e.kind == "stall_check"]
    assert checks and not checks[0]["ok"]
    assert sk.held is None
    assert r.d.body("cube_0").xpos[2] < 0.76 + 0.07  # never lifted


def test_a_stall_much_narrower_than_the_pads_would_is_a_miss(monkeypatch):
    """Robot day 12-05 16:41 (a cube stalled 12 mm narrower than expected) and 12-12 11:36 (a full can 10.7 mm
    narrower): both slipped out at the lift. Since 12-12 a miss: let go, back off, report it, nothing lifted (it was a
    warning before)."""
    import roplay.motion.stance as ST

    r, sk, obj = _skills()
    fit = ST.GrabPlanner.fit_fingers

    def pads_say_wider(self, *a, **k):  # as if the fingers had closed 15 mm past where the pads would stop
        kept, why = fit(self, *a, **k)
        for o in kept:
            if o.stall_m is not None:
                o.stall_m += 0.015
        return kept, why

    monkeypatch.setattr(ST.GrabPlanner, "fit_fingers", pads_say_wider)
    sk.only_grip = None
    rc = sk.pick(obj, _again=False)
    assert rc.status == "failed" and rc.stage == "grasp", rc.say
    assert "Missed cube_0" in rc.say and "narrower" in rc.say
    miss = [e.data for e in r.log if e.kind == "stall_miss"]
    assert miss and miss[0]["narrow_by_m"] > miss[0]["allowed_m"]
    assert sk.grip_log.records[-1]["result"] == "missed" and sk.grip_log.records[-1]["stall_warning"]
    assert sk.held is None
    assert r.d.body("cube_0").xpos[2] < 0.76 + 0.07  # never lifted


def test_held_pose_comes_from_the_measured_hand():
    r, sk, obj = _skills()
    rc = sk.pick(obj)
    assert rc.status == "done", rc.say
    assert rc.data["open_m"] is not None and rc.data["stall_expected_m"] is not None
    import mink

    tcp, quat = sk._tcp_now("right", measured=True)
    R = mink.SO3(np.asarray(quat)).as_matrix()
    truth = R.T @ (np.array(r.d.body("cube_0").xpos) - np.array([0.0, 0.0, 0.035]) - tcp)
    assert np.linalg.norm(sk.held.bottom_in_tcp - truth) < 0.006  # the twin's truth, to a few mm
