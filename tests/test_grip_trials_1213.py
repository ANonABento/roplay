"""Grip trials (12-13): ROPLAY_PICK_THEN=put_back -- the pick lifts, holds, and sets the item back down where it was
picked from, in the rehearsal and on the real backend (RealG2 on the twin, as tests/test_a1.py), replaying the
rehearsal's own put-back carry and retreat. scripts/grip_trials.py's row labels."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tests._sim_clock import patch_sleep
from tests.test_a1 import G2, PROFILE, _SimGDK, _snap_joints


def test_pick_then_switch(monkeypatch):
    from roplay.sim.rehearse import pick_then

    monkeypatch.delenv("ROPLAY_PICK_THEN", raising=False)
    assert pick_then() == "bin"
    for v in ("put_back", "put-back", "PUT_BACK", "table"):
        monkeypatch.setenv("ROPLAY_PICK_THEN", v)
        assert pick_then() == "put_back"
    monkeypatch.setenv("ROPLAY_PICK_THEN", "bin")
    assert pick_then() == "bin"


@pytest.mark.parametrize("scene_dir,item", [("live4", "can_0"), ("cube_1205", "obj_4")])
def test_put_back_on_the_real_backend_replays_the_rehearsal(tmp_path, monkeypatch, scene_dir, item):
    from roplay.sim import g2_model

    monkeypatch.setenv("ROPLAY_PICK_THEN", "put_back")
    monkeypatch.setattr(g2_model, "_grip", g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0,
                                                                item_pairs=False))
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
    assert reh["then"] == "put_back" and reh["drop"]["tool"] == "place", reh["drop"].keys()
    top = reh["held_at_top"]
    assert top and top["reading_after_m"] >= 0.5 * top["width_m"]  # held at the top of the lift in the twin

    hw = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=["right"])
    arm = [j for a in PROFILE.arms.values() for j in a.joints]
    sk.only_grip = reh["pick"]["data"]["grip"]
    sk.only_drop = reh["drop"]["data"]["spot"]
    sk.replay_reach = rehearsed_segment(reh["traj"], "pick:reach")
    sk.replay_carry = rehearsed_segment(reh["traj"], "place:carry")  # as pick_place --real in put-back mode
    sk.replay_retreat = rehearsed_segment(reh["traj"], "place:retreat", to_end=True)
    assert sk.replay_carry and sk.replay_retreat
    robot.set_tube(reh["traj"])
    p0 = np.array(hw.d.body(item).xpos)
    out = run_pick_place(robot, sk, item, dict(zip(arm, robot.joint_positions(arm))))
    assert out["ok"], out["why"]
    assert out["then"] == "put_back" and out["drop"]["status"] == "done"
    assert out["held_at_top"]["reading_after_m"] >= 0.5 * out["held_at_top"]["width_m"]
    p1 = np.array(hw.d.body(item).xpos)  # the twin's truth: back on the table, near where it was
    assert np.hypot(*(p1 - p0)[:2]) < 0.03 and abs(p1[2] - p0[2]) < 0.01, (p0, p1)
    for kind in ("carry_how", "retreat_how"):  # the put-back is the rehearsal's own
        assert "replay" in [e.data.get("how") for e in robot.entries(kind)], (kind, robot.entries(kind))
    rc = robot.receipt()
    assert rc["ok"] and not rc["violations"], rc
    assert rc["tube_max_mrad"] < 100, rc
    motion_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)


def test_trials_row_labels():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import grip_trials

    log = {"item": "obj_2", "scene": {"items": [{"name": "obj_2", "kind": "thing", "shape": "cylinder",
                                                 "dims": [0.033, 0.12]}]},
           "rehearsal": {"ok": True, "pick": {"data": {"grip": "r:side25"}}},
           "real": {"ok": True, "why": "done", "home_ok": True, "grip": "r:side25",
                    "pick": {"status": "done", "data": {"stall_expected_m": 0.075, "tcp_err_m": {"stall_off": -0.009}}},
                    "held_at_top": {"width_m": 0.066, "reading_m": 0.066, "reading_after_m": 0.0655, "wait_s": 1.0},
                    "drop": {"status": "done"}, "safety": {"violations": [], "stops": []}}}
    row = grip_trials._row(log)
    assert row["held"] is True and row["set_down"] is True and row["stall_off_m"] == -0.009
    assert grip_trials._stop_reason(row, 0) is None
    log["real"]["held_at_top"]["reading_after_m"] = 0.01  # closed on air at the top: dropped
    log["real"]["home_ok"] = False
    row = grip_trials._row(log)
    assert row["held"] is False and grip_trials._stop_reason(row, 1) == "the arm didn't get home"


def test_probe_switches(monkeypatch):
    from roplay.motion.grab import hold_check_log_only, stall_miss_log_only

    for v, want in (("log", True), ("LOG", True), ("", False), ("off", False)):
        monkeypatch.setenv("ROPLAY_HOLD_CHECK", v)
        monkeypatch.setenv("ROPLAY_STALL_MISS", v)
        assert hold_check_log_only() is want and stall_miss_log_only() is want


def test_loop_blocks_and_verify_looks(tmp_path, monkeypatch):
    """--per-item 2 over two phrases: each look also checks the try before it on the same item; a block's last try
    gets its own check look before the next item; rows and verify records land in trials.jsonl."""
    import types as _t

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import grip_trials

    monkeypatch.setattr(grip_trials, "DATA", tmp_path)
    monkeypatch.setattr(grip_trials, "STOP_FILE", tmp_path / "STOP")
    (tmp_path / "a1").mkdir()
    looks = []
    pos = {"the cube": (0.60, -0.10), "the ball": (0.65, 0.20)}

    class Eyes:
        def look(self, phrase):
            looks.append(phrase)
            n = len(looks)
            sc = tmp_path / f"scene{n}.yaml"
            x, y = pos[phrase]
            sc.write_text(f"items:\n- name: obj_1\n  x: {x}\n  y: {y}\n")
            if phrase == "the ball" and n > 6:  # the ball rolled off after its 2nd try
                return _t.SimpleNamespace(ok=False, kind="none", why="nothing matches", say=None, secs=1.0,
                                          scene=None, chosen=None)
            return _t.SimpleNamespace(ok=True, kind="chosen", why="", say=None, secs=1.0, scene=str(sc), chosen="obj_1")

    gate = _t.SimpleNamespace(state=lambda: None, deadman=lambda: None)
    monkeypatch.setitem(sys.modules, "motion_gate", gate)
    import roplay.runtime.g2.eyes_look as el

    monkeypatch.setattr(el, "EyesProcess", Eyes)
    n_run = [0]

    def run(cmd, **kw):
        n_run[0] += 1
        log = {"item": "obj_1", "scene": {"items": [{"name": "obj_1"}]}, "rehearsal": {"ok": True},
               "real": {"ok": True, "why": "done", "home_ok": True, "pick": {"status": "done", "data": {}},
                        "drop": {"status": "done"}, "safety": {"violations": [], "stops": []}}}
        (tmp_path / "a1" / f"{n_run[0]:03d}_obj_1.json").write_text(json.dumps(log))
        return _t.SimpleNamespace(returncode=0)

    monkeypatch.setattr(grip_trials.subprocess, "run", run)
    grip_trials.main(["--phrases", "the cube,the ball", "--n", "4", "--per-item", "2"])
    rows = [json.loads(line) for f in (tmp_path / "grip_trials").glob("*/trials.jsonl") for line in open(f)]
    tries = [r for r in rows if "verify_of" not in r]
    checks = [r for r in rows if "verify_of" in r]
    assert [r["phrase"] for r in tries] == ["the cube", "the cube", "the ball", "the ball"]
    assert looks == ["the cube", "the cube", "the cube", "the ball", "the ball", "the ball"]
    assert [c["verify_of"] for c in checks] == [0, 1, 2, 3]
    assert all(c["back"] for c in checks)
