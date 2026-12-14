"""The guided Clear fault (plan console_redesign_1213 M4) and contact detection on / off from the console.

fault_clear.run_clear against a stub robot (as tests/test_vendor_safety.py does): clear_hal_error -> read back ->
clear_motion_control_error -> read back, and never unless the gate is at STOP, no process holds the motion lock and
no e-stop is pressed. The real entry (main) over the stubbed vendor GDK. The console's own interlocks (the first wall)
and the run on the fake robot through the server, its steps on every page. Nothing here reaches a robot."""

import asyncio
import json
import os
import sys
import types

import pytest

from roplay.runtime.g2 import fault_clear as FC
from roplay.runtime.g2 import vendor_faults as VF

J = 0xFF57
COLLISION = 0x0103040000000002


class StubRobot:
    """The vendor calls fault_clear makes. `hal_sticks`: the joint fault survives clear_hal_error (its cause is still
    there); the motion control's error clears only after the HAL fault is gone (the 12-12 order)."""

    def __init__(self, joint=J, mc=COLLISION, estop=False, hal_sticks=False):
        self.joint, self.mc, self.estop, self.hal_sticks = joint, mc, estop, hal_sticks
        self.calls = []

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=self.mc, error_msg="exceeded the external collision threshold" if self.mc else "")

    def get_whole_body_status(self):
        return {"left_arm_estop": self.estop, "right_arm_estop": False, "chassis_error": 0}

    def get_joint_states(self):
        return {"states": [{"name": "idx21_arm_l_joint1", "error_code": self.joint}, {"name": "idx22_arm_l_joint2", "error_code": 0}]}

    def get_end_state(self):
        return {"left_end_state": {"end_states": [{"err_code": 0}]}, "right_end_state": {"end_states": []}}

    def clear_hal_error(self):
        self.calls.append("clear_hal_error")
        if not self.hal_sticks:
            self.joint = 0
        return 0

    def clear_motion_control_error(self):
        self.calls.append("clear_motion_control_error")
        if not self.joint:
            self.mc = 0
        return 0


@pytest.fixture
def gate(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    motion_gate.release_motion()
    motion_gate.stop("test")
    yield motion_gate
    motion_gate.release_motion()


def _run(robot, gate):
    lines, sleeps = [], []
    res = FC.run_clear(robot, gate, say=lines.append, sleep=sleeps.append)
    steps = [json.loads(x[5:]) for x in lines if x.startswith("STEP ")]
    return res, steps, sleeps


def test_the_two_clears_in_order_each_read_back_and_the_lock_let_go(gate):
    r = StubRobot()
    res, steps, sleeps = _run(r, gate)
    assert r.calls == ["clear_hal_error", "clear_motion_control_error"]
    assert sleeps == [FC.HAL_SETTLE_S, FC.MC_SETTLE_S]
    assert res["ok"] and res["left"] == [] and [f["id"] for f in res["before"]] == ["mc", "joint:idx21_arm_l_joint1"]
    final = {s["id"]: s["state"] for s in steps}  # (the last line per step)
    assert final == {"check": "ok", "hal": "ok", "hal_read": "ok", "mc": "ok", "mc_read": "ok"}
    assert [s["id"] for s in steps if s["state"] != "running"] == ["check", "hal", "hal_read", "mc", "mc_read"]
    hal_read = next(s for s in steps if s["id"] == "hal_read")
    assert [f["id"] for f in hal_read["read"]] == ["mc"]  # the read-back after the HAL clear: only the MC error left
    assert gate.owner() is None and gate.state()[0] == "stop"  # nothing opened, the lock given back


def test_refused_unless_the_gate_is_at_stop(gate):
    gate.start("x")
    r = StubRobot()
    res, steps, _ = _run(r, gate)
    assert res["refused"] and "not at STOP" in res["why"] and r.calls == []
    gate.rearm()
    assert _run(r, gate)[0]["refused"] and r.calls == []


def test_refused_while_another_process_holds_the_motion_lock(gate):
    gate.own_motion("RealG2 loop")
    try:
        r = StubRobot()
        res, _, _ = _run(r, gate)
        assert res["refused"] and "holds the motion lock" in res["why"] and r.calls == []
    finally:
        gate.release_motion()


def test_refused_while_an_e_stop_is_pressed_the_cause_must_be_gone(gate):
    r = StubRobot(estop=True)
    res, _, _ = _run(r, gate)
    assert res["refused"] and "left arm e-stop pressed" in res["why"] and r.calls == []
    assert gate.owner() is None


def test_a_fault_whose_cause_stays_is_not_cleared_and_says_what_is_left(gate):
    r = StubRobot(hal_sticks=True)
    res, steps, _ = _run(r, gate)
    assert not res["ok"] and not res.get("refused") and "idx21_arm_l_joint1 error" in res["why"]
    assert {s["id"]: s["state"] for s in steps}["hal_read"] == "fail"
    assert r.calls == ["clear_hal_error", "clear_motion_control_error"]


def test_no_motion_control_error_skips_its_clear(gate):
    r = StubRobot(mc=0)
    res, steps, _ = _run(r, gate)
    assert res["ok"] and r.calls == ["clear_hal_error"] and {s["id"]: s["state"] for s in steps}["mc"] == "skip"


def test_nothing_to_clear(gate):
    r = StubRobot(joint=0, mc=0)
    res, _, _ = _run(r, gate)
    assert res["ok"] and res["why"] == "nothing to clear" and r.calls == []


def test_the_gate_leaving_stop_mid_clear_stops_before_the_second_clear(gate):
    r = StubRobot()

    def sleep(s):
        if s == FC.HAL_SETTLE_S:
            gate.start("someone pressed RESET meanwhile")
    res = FC.run_clear(r, gate, say=lambda s: None, sleep=sleep)
    assert not res["ok"] and "left STOP" in res["why"] and r.calls == ["clear_hal_error"]


def test_the_fake_robot_clears_what_the_fake_feed_injected(gate, tmp_path):
    v = VF.FakeVendor(str(tmp_path / "v.json"))
    v.save({"faults": VF.parse_schedule("joint:idx21_arm_l_joint1=0xFF57@0,mc=0x0103040000000002@0,estop:left_arm@0+1", 0)})
    r = FC.FakeRobot(v)
    assert sorted(f["id"] for f in v.active()) == ["joint:idx21_arm_l_joint1", "mc"]  # latched; the e-stop long released
    assert FC.run_clear(r, gate, say=lambda s: None, sleep=lambda s: None)["ok"]  # (t=0 epoch: the e-stop is long released)
    assert v.active() == []


def test_the_real_entry_over_the_stubbed_gdk(monkeypatch, capsys, tmp_path):
    """main() as the console runs it on the Thor: the vendor GDK (stubbed), the flat motion_gate, its RESULT line."""
    from tests.test_real_g2 import _fake_gdk, FakeArm, _joints, G2

    stub = StubRobot()
    gdk = _fake_gdk(FakeArm(_joints()))
    gdk.Robot = lambda: stub
    monkeypatch.setitem(sys.modules, "agibot_gdk", gdk)
    monkeypatch.syspath_prepend(G2)
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)
    import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setattr(FC, "HAL_SETTLE_S", 0.0)
    monkeypatch.setattr(FC, "MC_SETTLE_S", 0.0)
    try:
        motion_gate.start("x")
        assert FC.main([]) == 1 and stub.calls == []
        assert '"refused": true' in capsys.readouterr().out
        motion_gate.stop("x")
        assert FC.main([]) == 0 and stub.calls == ["clear_hal_error", "clear_motion_control_error"]
        out = capsys.readouterr().out.strip().splitlines()
        assert json.loads(out[-1][len("RESULT "):])["ok"]
    finally:
        motion_gate.release_motion()
        for m in ("g2common", "motion_gate", "g2math"):
            sys.modules.pop(m, None)


# --- the console: its interlocks, and the clear on the fake robot with its steps on every page
aiohttp = pytest.importorskip("aiohttp")
from test_console_server import _WS, console  # noqa: E402,F401

JF = {"id": "joint:idx21_arm_l_joint1", "kind": "joint", "code": J, "text": "idx21_arm_l_joint1 error 65367"}
EF = {"id": "estop:left_arm", "kind": "estop", "code": 1, "text": "left arm e-stop"}


def _refusals(ws):
    return [m for m in ws.sent if m.get("kind") == "refusal"]


@pytest.fixture
def fake(console, tmp_path, monkeypatch):
    """The console with the fake robot's clear / contact commands, on its own gate dir and fake vendor file."""
    c, ws, gate, run = console
    monkeypatch.setenv("ROPLAY_GATE_DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_FAKE_VENDOR", str(tmp_path / "fake_vendor.json"))
    from roplay.runtime.g2.console import faultdesk

    c.faults.clear_cmd, c.faults.contact_cmd = faultdesk.FAKE_CLEAR_CMD, faultdesk.FAKE_CONTACT_CMD
    return c, ws, gate, run, VF.FakeVendor(str(tmp_path / "fake_vendor.json"))


def test_the_console_refuses_the_clear_with_the_fix(fake):
    c, ws, gate, run, v = fake
    c.boot_gate()
    c.faults.watch.update([])
    run({"cmd": "fault_clear"})
    r = _refusals(ws)[-1]
    assert "not at STOP" in r["why"] and r["fix"]["key"] == "Esc"
    gate.stop("x")
    run({"cmd": "fault_clear"})
    assert "no fault to clear" in _refusals(ws)[-1]["why"]
    c.faults.watch.update([JF, EF])
    run({"cmd": "fault_clear"})
    assert "e-stop pressed" in _refusals(ws)[-1]["why"] and "Release" in _refusals(ws)[-1]["fix"]["label"]
    c.faults.watch.update([JF])
    gate.own_motion("RealG2 loop")
    try:
        run({"cmd": "fault_clear"})
        assert "holds the motion lock" in _refusals(ws)[-1]["why"]
    finally:
        gate.release_motion()
    c.faults.watch.data_at -= 60
    c.faults.watch.check_data()
    run({"cmd": "fault_clear"})
    assert "no fresh robot report" in _refusals(ws)[-1]["why"]
    assert c.faults.clearing is None  # nothing ran


def test_only_the_page_with_control_clears(fake):
    c, ws, gate, run, v = fake
    other = _WS()
    c.clients.add(other)
    c.lease.take(c.page_of(ws))
    asyncio.run(c.command(other, {"cmd": "fault_clear"}))
    assert "has control" in _refusals(other)[-1]["why"]


def test_the_clear_runs_on_the_fake_robot_steps_to_every_page(fake):
    c, ws, gate, run, v = fake
    other = _WS()
    c.clients.add(other)
    v.save({"faults": VF.parse_schedule("joint:idx21_arm_l_joint1=0xFF57@0,mc=0x0103040000000002@0", 0)})
    c.faults.watch.update(VF.FakeVendor(v.path).active())
    gate.stop("the vendor stopped the arms")
    run({"cmd": "fault_clear"})
    cl = c.faults.clearing
    assert cl is not None, [r["why"] for r in _refusals(ws)]
    assert cl["state"] == "done" and cl["result"]["ok"], cl
    assert [s["id"] for s in cl["steps"]] == ["check", "hal", "hal_read", "mc", "mc_read"]
    assert v.active() == [] and c.homing is None and gate.state()[0] == "stop"  # nothing opened: RESET is next
    for page in (ws, other):
        ev = [m for m in page.sent if m.get("kind") == "fault" and m["what"] == "clear_run"]
        assert len(ev) == 1 and ev[0]["ok"] and ev[0]["by_page"] == c.page_of(ws)
        running = [m for m in page.sent if m.get("t") == "faults" and (m.get("clear") or {}).get("state") == "running"]
        assert len(running) >= 3  # the steps arrived as they happened
        assert any(m.get("t") == "session" and m.get("homing") == "clearing a fault" for m in page.sent)


def test_contact_on_off_is_interlocked_logged_and_read_back(fake):
    c, ws, gate, run, v = fake
    gate.rearm()  # a task may move: no
    run({"cmd": "contact_set", "on": True})
    assert "STOP it first" in _refusals(ws)[-1]["why"]
    gate.pause("x")
    run({"cmd": "contact_set", "on": True})
    assert "PAUSED" in _refusals(ws)[-1]["why"]
    gate.start("x")
    n = len(_refusals(ws))
    run({"cmd": "contact_set", "on": True})
    assert len(_refusals(ws)) == n, _refusals(ws)[-1]
    assert v.contact()["enabled"] and c.feed.power["contact"]["enabled"] and c.feed.power["contact"]["sensitivity"] == 2
    ev = [m for m in ws.sent if m.get("kind") == "state" and m.get("what") == "contact"][-1]
    assert ev["now"]["enabled"] and "read back" in ev["why"] and ev["by_page"] == c.page_of(ws)
    run({"cmd": "contact_set", "on": False})
    assert not v.contact()["enabled"] and not c.feed.power["contact"]["enabled"]
    run({"cmd": "contact_set", "on": "yes"})
    assert "true or false" in _refusals(ws)[-1]["why"]
    assert os.path.exists(v.path)


def test_a_contact_change_that_does_not_read_back_is_a_refusal(fake):
    c, ws, gate, run, v = fake
    gate.start("x")
    c.faults.contact_cmd = "echo '{\"rc\": 0, \"read_back\": {\"enabled\": false}}'; true"
    run({"cmd": "contact_set", "on": True})
    assert "not confirmed on" in _refusals(ws)[-1]["why"]
    assert "NOT confirmed" in [m for m in ws.sent if m.get("kind") == "state" and m.get("what") == "contact"][-1]["why"]
