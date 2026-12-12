"""A4: the brain at the table on the twin (scripted decider, no LLM)."""

from pathlib import Path

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.table_job import table_menu, table_session
from roplay.sim.tabletop import load

from tests._sim_clock import patch_sleep

WITH_FAR = True
SCENE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml"


def _where(s, meas, name):
    p = s.robot.d.body(name).xpos
    b = meas.bin
    return "bin" if abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2] \
        else "table"


def _twin_reads_as_twin(monkeypatch):
    """RealG2 over a twin standing in for the hardware: the fingers read as the twin's, with no real reading offset
    (+4.7 mm). Else every stall reads ~5 mm narrower than planned and grab calls it a miss (the narrow-stall miss,
    12-12; as tests/test_a1.py)."""
    import roplay.motion.fingers as fingers

    monkeypatch.setattr(fingers, "reading_offset", lambda profile, real=False: 0.0)


def test_menu_comes_from_the_table():
    assert table_menu(load(SCENE)) == {"sock roll": "sock roll", "can": "can"}


def test_change_of_mind_mid_lift_puts_it_back_and_bins_the_new_one():
    """'Wait, not the sock, the can!' at the lift: the arm holds, the hint says hear them out (not
    'discard the sock'), the sock goes back where it was picked from, the can goes in the bin."""
    meas = load(SCENE)
    hints = []

    def decide(msgs):
        hints.append(" ".join(str(m.get("content") or "") for m in msgs))
        n = len([m for m in msgs if m["role"] == "assistant"])
        return [Decision("Sure.", "order", {"items": "sock roll"}), Decision("", "fetch", {"item": "sock roll"}),
                Decision("Oh, the can.", "order", {"items": "can"}),
                Decision("", "place", {"item": "sock roll", "where": "table"}),
                Decision("", "fetch", {"item": "can"}), Decision("Done.")][min(n, 5)]

    s = table_session(meas, "rookie", [(0.0, "Put the sock in the bin."), ("pick:lift", "Wait, not the sock, the can!")],
                      decider=ScriptedDecider(decide))
    turns = s.run()
    rc = [st.receipt for t in turns for st in t.steps if st.receipt is not None]
    assert [r.status for r in rc] == ["done", "stopped", "done", "done", "done"], [(r.tool, r.status, r.say) for r in rc]
    assert any("cut in while you hold sock_roll_0" in h for h in hints)
    assert s.hold_latencies() and max(s.hold_latencies()) < 0.4
    assert _where(s, meas, "can_0") == "bin" and _where(s, meas, "sock_roll_0") == "table"


def test_on_the_robot_code_every_pick_is_rehearsed_first(monkeypatch, tmp_path):
    """RealG2 (twin behind a fake GDK): a reachable item is rehearsed, then binned for real; an item
    the twin can't pick is refused before the real arm moves."""
    import sys
    import types

    from tests.test_a1 import G2, _SimGDK

    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import ItemMeas, TabletopMeas, to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test on a fake GDK: no console heartbeat
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))  # the robot's grip log goes here
    _twin_reads_as_twin(monkeypatch)
    m0 = load(SCENE)
    far = ItemMeas(name="cube_0", kind="cube", shape="box", dims=[0.057] * 3, x=0.66, y=0.35, mass=0.05)  # left: out of reach
    meas = TabletopMeas(table=m0.table, bin=m0.bin, items=[m0.item("can_0")] + ([far] if WITH_FAR else []))
    hw = SimRobot(scene=to_scene(meas), start_joints=_snapshot_joints(SNAPSHOT), sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
    script = [Decision("Sure.", "order", {"items": "cube, can"}), Decision("", "fetch", {"item": "cube"}),
              Decision("", "fetch", {"item": "can"}), Decision("Can's in, the cube I can't reach.")]
    s = table_session(meas, "rookie", [(0.0, "The cube and the can in the bin, please.")],
                      decider=ScriptedDecider(script), robot=robot)
    arm0 = robot.joint_positions(robot.arm_joints)
    turns = s.run()
    rc = {r.args.get("item"): r for t in turns for st in t.steps if (r := st.receipt) is not None and r.tool == "fetch"}
    assert rc["cube"].status == "failed" and "rehearsal" in rc["cube"].say, rc["cube"].say
    assert rc["can"].status == "done", rc["can"].say
    oks = [x["ok"] for x in s.skills.rehearsals]  # the cube (the rookie looks again and retries), then the can
    assert oks[-1] and not any(oks[:-1]) and len(oks) >= 2, oks
    p, b = hw.d.body("can_0").xpos, meas.bin  # the physics' truth
    assert abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2]
    assert robot.receipt()["violations"] == [] and arm0  # nothing refused by the safety checks
    # every real try is in the grip log, and the real arm ran exactly the grip its rehearsal passed with
    import json

    log = [json.loads(ln) for ln in (tmp_path / "a3" / "grips.jsonl").read_text().splitlines()]
    assert [(x["item"], x["result"], x["source"]) for x in log] == [("can_0", "held", "robot")], log
    assert log[0]["grip"] == s.skills.rehearsals[-1]["grip"]
    # the brain may call go_to where it already stands: done, no drive (RealG2 would stop the run)
    assert s.skills.go_to("table").status == "done" and s.skills.go_to("trash").status == "refused"
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)


def test_bench_grader_passes_right_and_fails_wrong():
    """The A4 grader: the scripted right answers pass; binning what was called off, moving during
    chat and claiming a miss is in the bin all fail (and for the right reason)."""
    from roplay.orchestrator import table_bench as T

    cmds = {c.key: c for c in T.commands()}
    for k in ("one", "missing"):
        g = T.run_command(cmds[k], "rookie", ScriptedDecider(list(cmds[k].gold)))
        assert g["pass"], g
    bad_change = [Decision("Sure.", "order", {"items": "sock roll"}), Decision("", "fetch", {"item": "sock roll"}),
                  Decision("", "discard", {"item": "sock roll"}), Decision("Done.")]
    g = T.run_command(cmds["change"], "rookie", ScriptedDecider(bad_change))
    assert not g["checks"]["right_items"] and g["where"]["sock_roll_0"] == "bin", g
    bad_chat = [Decision("Great! Let me tidy.", "order", {"items": "can"}), Decision("", "fetch", {"item": "can"}),
                Decision("")]
    g = T.run_command(cmds["chat"], "rookie", ScriptedDecider(bad_chat))
    assert not g["checks"]["still"] and not g["checks"]["right_items"], g
    assert not T.CLAIM.search("I can put it in the bin if you like.")
    assert T.CLAIM.search("The can's in the bin!") and T._names("The can's in the bin!", T.CAN)
    assert not T._names("I can't throw it.", T.CAN) and not T._names("Sure, I can do that.", T.CAN)


def _real_on_twin(monkeypatch, tmp_path, meas):
    """RealG2 over a fake GDK whose 'hardware' is a twin: -> (robot, hw twin, cleanup)."""
    import sys
    import types

    from tests.test_a1 import G2, _SimGDK

    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test on a fake GDK: no console heartbeat
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    _twin_reads_as_twin(monkeypatch)
    hw = SimRobot(scene=to_scene(meas), start_joints=_snapshot_joints(SNAPSHOT), sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)

    def cleanup():
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)

    return real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None), hw, cleanup


def test_after_a_real_miss_the_item_is_looked_for_again(monkeypatch, tmp_path):
    """A miss may push the item: the twin's spot is stale. No eyes: the retry is refused, nothing
    moves. Eyes: it's found where it is now, rehearsed there and binned."""
    import mujoco

    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.sim.tabletop import TabletopMeas

    m0 = load(SCENE)
    meas = TabletopMeas(table=m0.table, bin=m0.bin, items=[m0.item("can_0")])
    robot, hw, cleanup = _real_on_twin(monkeypatch, tmp_path, meas)
    try:
        moved = meas.item("can_0").model_copy(update={"y": meas.item("can_0").y + 0.03})
        adr = int(hw.m.jnt_qposadr[hw.m.body("can_0").jntadr[0]])  # the miss pushed it 3 cm sideways
        hw.d.qpos[adr + 1] += 0.03
        mujoco.mj_forward(hw.m, hw.d)
        sk = RehearsedSkills(robot, stationary=True, allow_torso=False, arms=["right"])
        sk.at = "table"
        sk.lost.add("can_0")
        can = next(o for o in sk.perceive("table") if o.object_id == "can_0")
        n0 = robot.checked
        r = sk.pick(can)
        assert r.status == "failed" and r.stage == "look" and "can't look again" in r.say, r.say
        assert robot.checked == n0 and not sk.rehearsals  # refused before rehearsing: nothing moved

        sk.look_again = lambda: meas.model_copy(update={"items": [moved]})
        r = sk.pick(can)
        assert r.status == "done", r.say
        assert abs(robot.d.body("can_0").xpos[1] - moved.y) < 0.01 and "can_0" not in sk.lost
        assert [e.data["moved_m"] for e in robot.log if e.kind == "found_again"] == [0.03]
    finally:
        cleanup()
