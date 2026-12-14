"""Picks notice a vendor collision-detection trip; the vendor payload follows the hand (user 12-13,
roplay/runtime/g2/pick_guard.py).

Three layers, against fakes only (nothing reaches a robot):
- PickGuard alone: the phase names, a trip at each phase (latched until the explicit clear), the payload's
  set / reset sequences (the drop, a miss, a put-back, an abort, a trip, RESET), the one setting.
- RealG2 on the stubbed GDK (tests/test_real_g2.py): a trip mid-stream latches the gate to STOP, lets go of the arm,
  and every later servo tick or gripper command is refused with the same trip; outside a pick span, or with the
  setting off, nothing changes.
- The whole real pick-and-drop path (SimSkills.pick / discard via run_pick_place on RealG2, the twin standing in for
  the hardware, tests/test_a1.py's _SimGDK) with a vendor that trips at each phase: reach, grasp, lift, carry, drop,
  return. Not one more arm or gripper command after the trip; the phase is said; the payload ends at 0.
And the voice layer: a trip is said as "I bumped something and stopped" and nothing moves on its own."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from roplay.runtime.g2 import pick_guard as PG
from roplay.runtime.g2 import vendor_safety as VS
from roplay.robot.safety import SafetyViolation

COLLISION = 0x0103040000000002


# --- fakes ------------------------------------------------------------------------------------------------------------
class Status:
    """The vendor's motion control (get_motion_control_status): servo mode, joint impedance, no error; `trip()` is
    the vendor's documented reaction to a contact (error set, position control, STOP)."""

    def __init__(self):
        self.s = dict(mode=1, control_mode=3, error_code=0, error_msg="", arm_disturbance_force=[0.0] * 14)
        self.reads = 0

    def get_motion_control_status(self):
        self.reads += 1
        return types.SimpleNamespace(**self.s)

    def trip(self):
        self.s.update(mode=0, control_mode=1, error_code=COLLISION, error_msg="MC_SAFETY_COMMON_EXTERNAL_COLLISION",
                      arm_disturbance_force=[6.0] * 14)

    def clear(self):
        self.s.update(mode=1, control_mode=3, error_code=0, error_msg="", arm_disturbance_force=[0.0] * 14)


class Gate:
    def __init__(self):
        self.st = None

    def state(self):
        return self.st

    def stop(self, why):
        self.st = ("stop", why)


class Port:
    """The vendor payload as a fake: every set, in order."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, side, kg, com=None, inertia=None):
        self.calls.append((side, round(kg, 4)))
        self.geo = (com, inertia)
        if self.fail:
            raise RuntimeError("rc 1")


def _guard(port=None, mass=0.37, watch=True):
    st, gate, rec, said = Status(), Gate(), [], []
    g = PG.PickGuard(st, gate, log=said.append, record=lambda kind, **d: rec.append((kind, d)),
                     scene_mass=lambda item: {"can_0": mass}.get(item), watch=watch, port=port,
                     open_dir={"right_tool": -1.0, "left_tool": -1.0})
    return g, st, gate, rec, said


# the activities a real pick and drop go through, in order (SimSkills._doing / grab's stages), and the phase of each
FLOW = [("pick:reach:can_0", "reach"), ("pick:pre:can_0", "reach"), ("pick:grasp:can_0", "grasp"),
        ("pick:close:can_0", "grasp"), ("pick:lift:can_0", "lift"), ("discard:carry:can_0", "carry"),
        ("discard:lower:can_0", "drop"), ("discard:release:can_0", "drop"), ("discard:retreat:can_0", "return"),
        ("", "return")]


# --- PickGuard alone -------------------------------------------------------------------------------------------------
def test_every_pick_stage_has_its_phase():
    for act, phase in FLOW:
        assert PG.phase_of(act)[0] == phase, act
    assert PG.phase_of("pick:probe:x")[0] == "lift" and PG.phase_of("pick:put_back:x")[0] == "lift"
    assert PG.phase_of("pick:back_off:x")[0] == "return" and PG.phase_of("discard:rise:x")[0] == "return"
    assert PG.phase_of("go_to:table")[0] == "drive" and PG.phase_of("hand_over:slide")[0] == "hand_over"


@pytest.mark.parametrize("phase", ["reach", "grasp", "lift", "carry", "drop", "return"])
def test_a_trip_at_each_phase_stops_says_where_and_stays_latched(phase):
    g, st, gate, rec, said = _guard(port=Port())
    with pytest.raises(VS.ContactTrip) as ei:
        with g.span("pick"):
            for act, ph in FLOW:
                g.on_activity(act)
                if act.endswith(":close:can_0"):
                    g.on_gripper("right_tool", -0.2)  # (the close: from open toward closed)
                    g.on_gripper("right_tool", -0.05)
                if ph == phase:
                    st.trip()  # the vendor stops the arm mid-phase
                for _ in range(3):
                    g.tick()
    gate.stop("contact")  # (RealG2 latches the gate on the trip: _trip_tick)
    e = ei.value
    assert isinstance(e, SafetyViolation)  # nothing in the skills catches it: "stop", like any safety stop
    assert e.trip["phase"] == phase and e.trip["kind"] == "contact"
    assert str(e).startswith(f"tripped at {phase}")
    assert any(k == "contact_trip" and d["phase"] == phase for k, d in rec)
    assert any(f"TRIPPED at {phase}" in s for s in said)
    # latched: every later command refused with the same trip, also once the vendor's error is cleared ...
    for _ in range(2):
        with pytest.raises(VS.ContactTrip):
            g.before_command()
    st.clear()
    with pytest.raises(VS.ContactTrip):
        g.before_command()  # (the gate is still not open)
    with pytest.raises(VS.ContactTrip):
        with g.span("pick"):
            pass
    # ... until the explicit path: the vendor's error cleared AND the gate open again (RESET + START)
    gate.st = None
    g.before_command()
    assert g.trip is None and any(k == "trip_cleared" for k, _ in rec)
    assert g.payload_kg == {"left": 0.0, "right": 0.0}


def test_no_trip_no_noise_and_a_watch_only_inside_a_span():
    g, st, gate, rec, _ = _guard()
    g.tick()  # outside a span: nothing is watched (gestures watch their own plays)
    assert st.reads == 0
    with g.span("pick"):
        with g.span("discard"):  # (nested: one watch, the outer one)
            for act, _ in FLOW:
                g.on_activity(act)
                g.tick()
    assert g.trip is None and g.watch is None and st.reads == len(FLOW) + 1
    assert [k for k, _ in rec] == ["trip_watch"]


def test_a_span_refuses_to_start_while_the_vendor_is_in_error():
    g, st, _, rec, _ = _guard()
    st.trip()
    with pytest.raises(SafetyViolation, match="refused before moving"):
        with g.span("pick"):
            raise AssertionError("must not run")
    assert rec[0][0] == "pick_refused"


def test_the_watch_off_sees_nothing():
    g, st, _, _, _ = _guard(watch=False)
    with g.span("pick"):
        st.trip()
        g.tick()
    assert g.trip is None and st.reads == 0


def _hold_and_drop(g, opens=True):
    g.on_activity("pick:reach:can_0")
    g.on_gripper("right_tool", -0.785)  # (the pre-shape: open)
    g.on_activity("pick:close:can_0")
    g.on_gripper("right_tool", -0.30)
    g.on_gripper("right_tool", -0.10)  # (the step-close: closing)
    g.on_activity("pick:lift:can_0")
    g.on_activity("discard:carry:can_0")
    g.on_activity("pick:lift:can_0")  # (the merged lift says "lift" again: not set twice)
    g.on_activity("discard:release:can_0")
    if opens:
        g.on_gripper("right_tool", -0.785)


def test_payload_is_the_estimated_mass_from_the_lift_to_the_drop():
    port = Port()
    g, *_ = _guard(port=port, mass=0.37)
    with g.span("pick"):
        _hold_and_drop(g)
    assert port.calls == [("right", 0.37), ("right", 0.0)]
    assert [r["why"] for r in g.payload_log] == ["holding can_0 (estimated mass)", "the gripper opens"]


def test_payload_back_to_zero_after_a_miss_and_a_put_back():
    port = Port()
    g, *_ = _guard(port=port)
    with g.span("pick"):
        g.on_activity("pick:close:can_0")
        g.on_gripper("right_tool", -0.785)
        g.on_gripper("right_tool", -0.1)
        g.on_activity("pick:probe:can_0")  # the lift probe lifts it: set
        g.on_activity("pick:put_back:can_0")  # it slipped: put back down
        g.on_activity("pick:open:can_0")
        g.on_gripper("right_tool", -0.785)  # opens: 0
        g.on_activity("pick:back_off:can_0")
    assert port.calls == [("right", 0.37), ("right", 0.0)]
    port.calls.clear()
    with g.span("pick"):  # a miss at the close: shut on nothing, opened again before any lift -- never set
        g.on_activity("pick:close:can_0")
        g.on_gripper("right_tool", -0.0)
        g.on_gripper("right_tool", -0.785)
        g.on_activity("pick:lift:can_0")  # (the open hand still goes up)
    assert port.calls == []


@pytest.mark.parametrize("exc", [VS.ContactTrip({"why": "x", "kind": "contact"}), SafetyViolation("tube"),
                                 KeyboardInterrupt(), RuntimeError("bug")])
def test_payload_back_to_zero_on_any_abort(exc):
    port = Port()
    g, *_ = _guard(port=port)
    with pytest.raises(type(exc)):
        with g.span("discard"):
            _hold_and_drop(g, opens=False)
            raise exc
    assert port.calls == [("right", 0.37), ("right", 0.0)] and g.payload_kg["right"] == 0.0


def test_realg2_a_console_stop_mid_hold_sets_the_payload_back_to_zero(trig):
    """A STOP is turned into a failed receipt inside the skills (no exception reaches the span): RealG2's own stop
    handling resets the payload."""
    _, gate, make = trig
    arm, robot = make()
    port = Port()
    robot.guard.port = port
    item = robot.scene.items[0].name
    with pytest.raises(Exception, match="STOP"):
        with robot.pick_span("pick"):
            robot.on_activity(f"pick:close:{item}")
            robot.command_end_effector("right_tool", [-0.785])
            robot.command_end_effector("right_tool", [-0.2])
            robot.on_activity(f"pick:lift:{item}")
            gate.stop("console STOP")
            _stream(robot)
    assert port.calls[0][1] > 0 and port.calls[-1] == ("right", 0.0)
    assert robot.guard.payload_log[1]["why"].startswith("stopped: ")


def test_payload_on_a_trip_mid_carry_goes_to_zero_before_the_exception():
    port = Port()
    g, st, *_ = _guard(port=port)
    with pytest.raises(VS.ContactTrip):
        with g.span("pick"):
            _hold_and_drop(g, opens=False)
            g.on_activity("discard:carry:can_0")
            st.trip()
            g.tick()
    assert port.calls == [("right", 0.37), ("right", 0.0)]
    assert g.payload_log[-1]["why"] == "tripped at carry"


def test_payload_not_guessed_without_an_estimate_or_with_two_hands_closed():
    port = Port()
    g, *_ = _guard(port=port, mass=None)
    with g.span("pick"):
        _hold_and_drop(g)
    assert port.calls == []
    g, *_ = _guard(port=port)
    g.on_gripper("right_tool", -0.785)
    g.on_gripper("right_tool", -0.1)
    g.on_gripper("left_tool", -0.785)
    g.on_gripper("left_tool", -0.1)
    g.on_activity("pick:lift:can_0")
    assert port.calls == []


def test_a_failing_payload_call_is_logged_and_never_stops_the_pick():
    port = Port(fail=True)
    g, *_ = _guard(port=port)
    with g.span("pick"):
        _hold_and_drop(g)
    # the set failed and so did its clear (12-13: a failed set is cleared at once; both failing, the arm is believed
    # to hold it, so the drop's opening tries the clear again); never a reason to stop: no exception
    assert port.calls == [("right", 0.37), ("right", 0.0), ("right", 0.0)]
    assert [r["ok"] for r in g.payload_log] == [False, False, False]
    assert g.payload_kg["right"] == 0.37  # never believed cleared while every clear failed
    port.fail = False
    g.payload_zero("RESET")
    assert port.calls[-1] == ("right", 0.0) and g.payload_kg["right"] == 0.0


def test_the_one_setting():
    assert PG.setting({}) == {"watch": True, "payload": True, "raw": ""}  # the default since 12-14 (user)
    assert PG.setting({PG.ENV: "watch"}) == {"watch": True, "payload": False, "raw": "watch"}
    assert PG.setting({PG.ENV: "payload"})["payload"] and PG.setting({PG.ENV: "payload"})["watch"]
    assert PG.setting({PG.ENV: "off"}) == {"watch": False, "payload": False, "raw": "off"}
    assert "bad" in PG.setting({PG.ENV: "maybe"}) and PG.setting({PG.ENV: "maybe"})["watch"]


def test_the_gdk_payload_call_needs_its_structs():
    """Bound 12-13 (pick_guard.GdkPayload; tests/test_payload_bind.py has the exact fields): without get_payload or the
    GDK's PayloadInfo / InertiaInfo there's no port, with the reason, and RESET says so instead of calling it."""
    calls = []
    r = types.SimpleNamespace(set_payload=lambda *a, **k: calls.append(a))
    port, why = PG.gdk_payload_port(r)
    assert port is None and "get_payload" in why
    assert PG.gdk_payload_port(types.SimpleNamespace())[1] == "the GDK Robot has no set_payload"
    said = []
    assert PG.reset_payload(r, said.append, env={PG.ENV: "watch"}) is None  # (payload not asked: nothing, not even a line)
    assert "get_payload" in PG.reset_payload(r, said.append, env={PG.ENV: "payload"}) and not calls and said


def test_payload_doc_reads_and_never_sets(monkeypatch, capsys):
    """`vendor_safety payload-doc`: what the robot-day step prints (the call's doc, get_payload's reading)."""
    calls = []

    class R:
        def set_payload(self, *a):
            """set_payload(self, payload: agibot_gdk.PayloadInfo) -> int"""
            calls.append(a)

        def get_payload(self):
            return types.SimpleNamespace(mass=0.0)

    out = VS.payload_doc(R())
    assert "set_payload(self, payload: agibot_gdk.PayloadInfo)" in out["set_payload"]["doc"]
    assert "mass=0.0" in out["get_payload"] and not calls


# --- RealG2 on the stubbed GDK ----------------------------------------------------------------------------------------
from tests.test_real_g2 import FakeArm, _joints, _line, _robot, g2  # noqa: E402,F401


class TripArm(FakeArm):
    """FakeArm with the vendor's motion control: trips after `trip_at` servo commands; then it holds (ignores them)."""

    def __init__(self, joints, hold=True):
        super().__init__(joints)
        self.mc = Status()
        self.trip_at = None
        self.hold = hold  # after a trip the vendor holds the arm (False: the status only, the arm still follows)

    def get_motion_control_status(self):
        return self.mc.get_motion_control_status()

    def joint_servo_control(self, req):
        if self.mc.s["error_code"] and self.hold:
            return 0
        rc = super().joint_servo_control(req)
        if self.trip_at is not None and len(self.sent) >= self.trip_at:
            self.mc.trip()
        return rc


@pytest.fixture
def trig(g2, monkeypatch):  # noqa: F811
    _, real_g2, gate = g2
    made = []

    def make(env=None, hold=True, **extra):
        if env is None:
            monkeypatch.delenv(PG.ENV, raising=False)
        else:
            monkeypatch.setenv(PG.ENV, env)
        arm = TripArm(_joints(), hold=hold)
        for k, v in extra.items():
            setattr(arm, k, v)
        sys.modules["agibot_gdk"].Robot = lambda: arm
        r = _robot(real_g2, arm)
        made.append(r)
        return arm, r

    yield real_g2, gate, make
    for r in made:
        r.release()


def _stream(robot, n=60):
    names = ["idx61_arm_r_joint1"]
    q0 = robot.joint_positions(names)[0]
    for s in _line({names[0]: q0}, {names[0]: 0.05}, n):  # (min-jerk: 0.16 rad/s at its peak)
        robot.servo(names, [s[names[0]]])


def test_realg2_a_trip_mid_stream_latches_the_gate_and_refuses_every_later_command(trig):
    real_g2, gate, make = trig
    arm, robot = make()
    arm.trip_at = 20
    robot.on_activity("discard:carry:can_0")  # (what SimSkills tells it)
    with pytest.raises(VS.ContactTrip) as ei:
        with robot.pick_span("discard"):
            _stream(robot)
    assert ei.value.trip["phase"] == "carry" and "tripped at carry" in str(ei.value)
    n = len(arm.sent)
    assert n <= 21  # read every tick: stopped on the tick after the trip
    assert gate.state()[0] == "stop" and gate.owner() is None  # latched STOP, the arm let go (RESET may move it)
    assert [e.data["phase"] for e in robot.entries("contact_trip")] == ["carry"]
    with pytest.raises(VS.ContactTrip):
        _stream(robot, 5)  # a finally / a recovery / the next step: refused, nothing sent
    with pytest.raises(VS.ContactTrip):
        robot.command_end_effector("right_tool", [-0.785])  # never opens the hand after a trip
    assert len(arm.sent) == n and arm.grip_cmds == []
    rc = robot.receipt()
    assert rc["contact_trip"]["phase"] == "carry" and not rc["ok"]
    assert "ContactTrip" in robot.recover_blocker(ei.value)
    # the explicit path: the vendor's error cleared, then RESET / START (the gate open again)
    arm.mc.clear()
    arm.trip_at = None
    gate.rearm()
    _stream(robot)
    assert len(arm.sent) > n and robot.entries("trip_cleared")


def test_realg2_outside_a_pick_span_or_with_the_setting_off_nothing_changes(trig):
    _, gate, make = trig
    arm, robot = make(hold=False)
    arm.trip_at = 10
    _stream(robot)  # (no span: a gesture's own play watches itself; nothing here reads the vendor)
    assert len(arm.sent) == 60 and gate.state() is None
    arm, robot = make(env="off", hold=False)
    arm.trip_at = 10
    with robot.pick_span("pick"):
        _stream(robot)
    assert len(arm.sent) == 60 and gate.state() is None and robot.guard.trip is None


def test_realg2_payload_asked_without_get_payload_stays_off_and_says_why(trig):
    _, _, make = trig
    arm, robot = make(env="payload", set_payload=lambda *a: pytest.fail("must not be called"))
    assert robot.guard.port is None and "get_payload" in robot.pick_trip["payload_off"]


def test_realg2_payload_off_with_watch_even_with_the_gdk_call_there(trig, monkeypatch):
    """ROPLAY_PICK_TRIP=watch: the watch only, nothing set (the payload is the default since 12-14)."""
    from tests.test_payload_bind import InertiaInfo, PayloadInfo, Server

    sv = Server()
    monkeypatch.setattr(sys.modules["agibot_gdk"], "PayloadInfo", PayloadInfo, raising=False)
    monkeypatch.setattr(sys.modules["agibot_gdk"], "InertiaInfo", InertiaInfo, raising=False)
    _, _, make = trig
    arm, robot = make(env="watch", set_payload=sv.set_payload, get_payload=sv.get_payload)
    assert robot.guard.port is None and not sv.sent  # (watch: the watch only)


def test_realg2_payload_bound_clears_at_start_sets_the_item_in_the_hand_and_clears_at_the_open(trig, monkeypatch):
    from tests.test_payload_bind import InertiaInfo, PayloadInfo, Server

    sv = Server()
    monkeypatch.setattr(sys.modules["agibot_gdk"], "PayloadInfo", PayloadInfo, raising=False)
    monkeypatch.setattr(sys.modules["agibot_gdk"], "InertiaInfo", InertiaInfo, raising=False)
    _, _, make = trig
    arm, robot = make(env="payload", set_payload=sv.set_payload, get_payload=sv.get_payload)
    assert isinstance(robot.guard.port, PG.GdkPayload)
    assert [m["right"][0] for m in sv.sent] == [0.0, 0.0] and [m["left"][0] for m in sv.sent] == [0.0, 0.0]
    it = robot.scene.items[0]
    # the hand closed round the item: put the mirror's item centre 1 cm off the right TCP
    import mujoco

    d, m = robot._d, robot.m
    robot.sync()
    tcp_w = np.array(d.site_xpos[m.site("right_tool_tcp").id])
    h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
    robot.believe_item_at(it.name, [tcp_w[0] + 0.01, tcp_w[1], tcp_w[2] - h / 2])
    robot.sync = lambda: None  # (the stub's joints are the ones the mirror has; keep the item where it was put)
    with robot.pick_span("pick"):
        robot.on_activity(f"pick:close:{it.name}")
        robot.command_end_effector("right_tool", [-0.785])
        robot.command_end_effector("right_tool", [-0.2])
        robot.on_activity(f"pick:lift:{it.name}")
        kg, com, inertia = sv.links["right"]
        assert kg == pytest.approx(float(it.mass)) and inertia != [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        fl = m.body("arm_r_end_link").id
        R = np.array(d.xmat[fl]).reshape(3, 3)
        want = R.T @ (tcp_w + [0.01, 0, 0] - np.array(d.xpos[fl]))
        assert np.allclose(com, want, atol=2e-4)
        assert np.linalg.norm(np.array(com) - PG.TCP_IN_END_LINK) == pytest.approx(0.01, abs=2e-4)
        assert robot.guard.payload_log[-1]["how"].startswith("the item's centre")
        assert sv.links["left"] == (0.0, [0.0] * 3, [0.0] * 9)  # the other arm: 0, not clobbered with a default
        robot.command_end_effector("right_tool", [-0.785])
    assert sv.links["right"][0] == 0.0 and robot.guard.payload_kg == {"left": 0.0, "right": 0.0}
    rc = robot.receipt()["pick_guard"]
    assert rc["payload"] and rc["payload_log"][-2]["read_back"]["right"] == pytest.approx(float(it.mass))


def test_realg2_an_item_not_in_the_hand_falls_back_to_the_tcp(trig, monkeypatch):
    from tests.test_payload_bind import InertiaInfo, PayloadInfo, Server

    sv = Server()
    monkeypatch.setattr(sys.modules["agibot_gdk"], "PayloadInfo", PayloadInfo, raising=False)
    monkeypatch.setattr(sys.modules["agibot_gdk"], "InertiaInfo", InertiaInfo, raising=False)
    _, _, make = trig
    arm, robot = make(env="payload", set_payload=sv.set_payload, get_payload=sv.get_payload)
    it = robot.scene.items[0]
    geo = robot._item_in_hand("right", it.name, 0.35)  # (the stub's hand is nowhere near the item)
    assert geo["how"].startswith("the TCP") and np.allclose(geo["com"], PG.TCP_IN_END_LINK, atol=1e-3)


def test_the_tcp_constant_is_the_models_site(trig):
    _, _, make = trig
    arm, robot = make()
    robot.sync()
    d, m = robot._d, robot.m
    for side, ee in (("left", "left_tool"), ("right", "right_tool")):
        fl = m.body(robot.profile.arms[side].flange_frame).id
        R = np.array(d.xmat[fl]).reshape(3, 3)
        tcp = R.T @ (np.array(d.site_xpos[m.site(f"{ee}_tcp").id]) - np.array(d.xpos[fl]))
        assert np.allclose(tcp, PG.TCP_IN_END_LINK, atol=5e-4), (side, tcp)


def test_realg2_a_gripper_command_reads_the_watch_and_feeds_the_payload(trig):
    _, gate, make = trig
    arm, robot = make()
    port = Port()
    robot.guard.port = port
    robot.scene.items[0].mass  # (the scene knows its items' masses)
    item = robot.scene.items[0].name
    with robot.pick_span("pick"):
        robot.on_activity(f"pick:close:{item}")
        robot.command_end_effector("right_tool", [-0.785])
        robot.command_end_effector("right_tool", [-0.2])
        robot.on_activity(f"pick:lift:{item}")
        robot.command_end_effector("right_tool", [-0.785])
    assert port.calls == [("right", round(float(robot.scene.items[0].mass), 4)), ("right", 0.0)]
    arm.mc.trip()
    with pytest.raises(SafetyViolation, match="refused before moving"):
        with robot.pick_span("pick"):
            pass  # refused at its start: the vendor is in error
    assert gate.state() is None  # (a refusal before moving, not a trip: nothing to latch)


# --- the whole real pick-and-drop path, the twin as the hardware -----------------------------------------------------
def _twin_pick(tmp_path, monkeypatch, trip_phase=None, port=None):
    from roplay.sim import g2_model
    import roplay.motion.fingers as _fingers
    from tests._sim_clock import patch_sleep
    from tests.test_a1 import G2, _SimGDK

    monkeypatch.setattr(g2_model, "_grip", g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0,
                                                                item_pairs=False))
    monkeypatch.setattr(_fingers, "reading_offset", lambda profile, real=False: 0.0)
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    monkeypatch.delenv(PG.ENV, raising=False)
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
    sd = Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / "live4"
    meas = load(sd / "scene.yaml")
    from tests.test_a1 import _snap_joints

    joints = _snap_joints()  # (as test_a1's live4 case: the 11-30 snapshot)
    reh = rehearse(meas, "can_0", joints, arms=["right"], record=True, draws=())
    assert reh["ok"], reh["why"]
    hw = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    mc = Status()
    seen = {"ticks": 0}

    class TripGDK(_SimGDK):
        """The twin as the hardware, with the vendor's motion control: trips after 5 servo commands of `trip_phase`
        (the guard's own reading of the skills' activity); then holds (commands ignored, as the vendor's STOP)."""

        def get_motion_control_status(self):
            return mc.get_motion_control_status()

        def joint_servo_control(self, req):
            if mc.s["error_code"]:
                seen["after"] = seen.get("after", 0) + 1
                return 0
            rc = super().joint_servo_control(req)
            ph = PG.phase_of(robot.guard.activity)[0]
            seen.setdefault("phases", {})[ph] = seen.setdefault("phases", {}).get(ph, 0) + 1
            if trip_phase and ph == trip_phase:
                seen["ticks"] += 1
                if seen["ticks"] >= 5:
                    mc.trip()
            return rc

        def move_end_effector_joint(self, pos, vel, group):
            if mc.s["error_code"]:
                seen["grip_after"] = seen.get("grip_after", 0) + 1
            return super().move_end_effector_joint(pos, vel, group)

    gdk = TripGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
    if port is not None:
        robot.guard.port = port
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=["right"])
    sk.only_grip = reh["pick"]["data"]["grip"]
    sk.only_drop = reh["drop"]["data"]["spot"]
    sk.replay_reach = rehearsed_segment(reh["traj"], "pick:reach")[:-2]
    sk.replay_carry = rehearsed_segment(reh["traj"], "discard:carry")[:-2]
    sk.replay_retreat = rehearsed_segment(reh["traj"], "discard:retreat", to_end=True)
    robot.set_tube(reh["traj"])
    arm = [j for a in robot.profile.arms.values() for j in a.joints]
    home = dict(zip(arm, robot.joint_positions(arm)))
    try:
        out, err = run_pick_place(robot, sk, "can_0", home), None
    except Exception as e:  # noqa: BLE001
        out, err = None, e
    try:
        return robot, gate_state(motion_gate), out, err, seen, mc
    finally:
        motion_gate.release_motion()
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)


def gate_state(gate):
    return gate.state()


@pytest.mark.slow
@pytest.mark.parametrize("phase", ["reach", "grasp", "lift", "carry", "drop", "return"])
def test_the_real_pick_path_stops_at_a_trip_in_each_phase(tmp_path, monkeypatch, phase):
    port = Port()
    robot, gate, out, err, seen, mc = _twin_pick(tmp_path, monkeypatch, trip_phase=phase, port=port)
    assert isinstance(err, VS.ContactTrip), (out and out.get("why"), err)
    assert err.trip["phase"] == phase and f"tripped at {phase}" in str(err)
    assert gate[0] == "stop" and "contact" in gate[1]
    # the plan never went on: not one arm command reached the vendor after the trip, nor a gripper command
    assert seen.get("after", 0) == 0 and seen.get("grip_after", 0) == 0, seen
    assert [e.data["phase"] for e in robot.entries("contact_trip")] == [phase]
    assert robot.receipt()["contact_trip"]["phase"] == phase
    assert robot.guard.payload_kg == {"left": 0.0, "right": 0.0}  # whatever it was, 0 after the trip
    if phase in ("lift", "carry"):  # the item was in the hand: set at the lift, back to 0 on the trip
        can = next(i for i in robot.scene.items if i.name == "can_0")
        assert port.calls == [("right", round(float(can.mass), 4)), ("right", 0.0)]
    else:  # never set while the hand wasn't lifting the item (or it opened at the drop before the trip)
        assert port.calls in ([], [("right", round(float(next(i for i in robot.scene.items if i.name == "can_0").mass), 4)),
                                   ("right", 0.0)])


@pytest.mark.slow
def test_the_real_pick_path_without_a_trip_sets_the_payload_once_and_back_to_zero_at_the_drop(tmp_path, monkeypatch):
    port = Port()
    robot, gate, out, err, seen, mc = _twin_pick(tmp_path, monkeypatch, port=port)
    assert err is None and out["ok"], (err, out and out.get("why"))
    can = next(i for i in robot.scene.items if i.name == "can_0")
    assert port.calls == [("right", round(float(can.mass), 4)), ("right", 0.0)]
    assert [r["why"] for r in robot.guard.payload_log] == ["holding can_0 (estimated mass)", "the gripper opens"]
    assert gate is None and not robot.entries("contact_trip") and mc.reads > 100  # watched every tick, no trip
    # every phase streamed (and was watched): the six the trip test trips in
    assert {"reach", "grasp", "lift", "carry", "drop", "return"} <= {p for p, n in seen["phases"].items() if n >= 20}
    assert robot.receipt()["ok"]


# --- the voice layer --------------------------------------------------------------------------------------------------
def test_the_session_says_it_bumped_something_and_waits_for_a_person(monkeypatch, tmp_path):
    from tests.test_table_live import _table
    from roplay.orchestrator.decider import Decision

    t, bv = _table(monkeypatch, tmp_path, lambda msgs: Decision("ok"))
    t.real = True
    homes = []
    monkeypatch.setattr(t, "_recover_home", lambda why, kinds: homes.append(why) or (True, None))
    why = "ContactTrip: tripped at carry (discard:carry:can_0): contact: the vendor's collision detection tripped"
    r = t._arm_error("fetch", {"item": "can"}, why, {"ContactTrip", "SafetyViolation", "Exception"})
    assert r.say.startswith("I bumped something and stopped") and "out of service" in r.say
    assert t.down and "bumped" in t.down and not homes  # nothing moves on its own: RESET / the user's go
    assert t.out["held_for_operator"] and t.out["contact_trip"]["phase"] == "carry"
    t.close(bv)
