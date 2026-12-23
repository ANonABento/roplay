"""The vendor payload bound to the AgiBot GDK (12-13; roplay/runtime/g2/pick_guard.py GdkPayload, module doc 3).

Against a fake GDK with the exact fields read on the Thor 12-13 (docs/vendor/payload_gdk.py):
Robot.set_payload(PayloadInfo) -> int, Robot.get_payload() -> PayloadInfo; PayloadInfo {left_arm, right_arm:
InertiaInfo}; InertiaInfo {mass, center_of_mass[3], inertia[9]}; mass <= 0 clears; a side never set (or dropped by a
motion-control restart) reads mass 0, COM 0, inertia diag(1, 1, 1). Nothing here reaches a robot."""

import json
import types

import numpy as np
import pytest

from roplay.runtime.g2 import pick_guard as PG
from roplay.runtime.g2 import vendor_safety as VS
from roplay.robot.safety import SafetyViolation

EYE9 = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]


# --- the fake GDK ----------------------------------------------------------------------------------------------------
class InertiaInfo:
    """agibot_gdk.InertiaInfo: no-arg ctor, mass 0, COM (0, 0, 0), inertia all 0."""

    def __init__(self):
        self.mass = 0.0
        self.center_of_mass = [0.0, 0.0, 0.0]
        self.inertia = [0.0] * 9


class PayloadInfo:
    def __init__(self):
        self.left_arm = InertiaInfo()
        self.right_arm = InertiaInfo()


def gdk_module():
    return types.SimpleNamespace(PayloadInfo=PayloadInfo, InertiaInfo=InertiaInfo)


class Server:
    """The motion control's payload service: the virtual links arm_{l,r}_payload (None: never set / dropped)."""

    def __init__(self, rc=0, apply=True, raise_on_set=None):
        self.links = {"left": None, "right": None}
        self.rc, self.apply, self.raise_on_set = rc, apply, raise_on_set
        self.sent = []  # every PayloadInfo received, as {side: (mass, com, inertia)}
        self.reads = 0

    def set_payload(self, p):
        assert isinstance(p, PayloadInfo), type(p)
        msg = {}
        for side in ("left", "right"):
            ii = getattr(p, f"{side}_arm")
            assert isinstance(ii, InertiaInfo)
            assert isinstance(ii.mass, float) and len(ii.center_of_mass) == 3 and len(ii.inertia) == 9
            msg[side] = (ii.mass, list(ii.center_of_mass), list(ii.inertia))
        self.sent.append(msg)
        if self.raise_on_set:
            raise self.raise_on_set
        if self.rc == 0 and self.apply:
            for side, (m, c, i) in msg.items():
                self.links[side] = (0.0, [0.0] * 3, [0.0] * 9) if m <= 0 else (m, c, i)
        return self.rc

    def get_payload(self):
        self.reads += 1
        p = PayloadInfo()
        for side in ("left", "right"):
            ii = getattr(p, f"{side}_arm")
            link = self.links[side]
            ii.mass, ii.center_of_mass, ii.inertia = link if link is not None else (0.0, [0.0] * 3, list(EYE9))
        return p

    def restart(self):
        """A motion-control process restart: the virtual links are gone."""
        self.links = {"left": None, "right": None}


def port_of(server):
    port, why = PG.gdk_payload_port(server, gdk_module())
    assert port is not None, why
    return port


class Status:
    def __init__(self):
        self.s = dict(mode=1, control_mode=3, error_code=0, error_msg="", arm_disturbance_force=[0.0] * 14)

    def get_motion_control_status(self):
        return types.SimpleNamespace(**self.s)

    def trip(self):
        self.s.update(mode=0, control_mode=1, error_code=0x0103040000000002, error_msg="collision")


class Gate:
    def __init__(self):
        self.st = None

    def state(self):
        return self.st


CAN_COM = [0.002, -0.004, 0.141]
CAN_I = PG.inertia_of("cylinder", [0.033, 0.122], 0.35)


def guard(server, mass=0.35, geometry=None):
    st = Status()
    said, rec = [], []
    g = PG.PickGuard(st, Gate(), log=said.append, record=lambda kind, **d: rec.append((kind, d)),
                     scene_mass=lambda item: {"can_0": mass}.get(item), port=port_of(server),
                     open_dir={"right_tool": -1.0, "left_tool": -1.0},
                     geometry=geometry or (lambda side, item, kg: {"com": CAN_COM, "inertia":
                                                                   PG.inertia_of("cylinder", [0.033, 0.122], kg),
                                                                   "how": "test"}))
    return g, st, said, rec


def hold(g, ee="right_tool", item="can_0"):
    g.on_activity(f"pick:close:{item}")
    g.on_gripper(ee, -0.785)
    g.on_gripper(ee, -0.10)  # closes
    g.on_activity(f"pick:lift:{item}")


# --- GdkPayload: the exact message ------------------------------------------------------------------------------------
def test_a_set_sends_both_arms_the_exact_fields_and_reads_back():
    sv = Server()
    port = port_of(sv)
    back = port("right", 0.35, com=CAN_COM, inertia=CAN_I)
    assert sv.sent == [{"left": (0.0, [0.0] * 3, [0.0] * 9), "right": (0.35, CAN_COM, CAN_I)}]
    assert back["right"]["mass"] == 0.35 and back["right"]["center_of_mass"] == CAN_COM
    assert back["left"]["mass"] == 0.0 and back["left"]["inertia"] == [0.0] * 9  # (sent 0: the link exists, zeroed)
    assert sv.reads == 1


def test_the_other_arm_is_never_clobbered():
    sv = Server()
    port = port_of(sv)
    port("left", 0.20, com=[0, 0, 0.13], inertia=[1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4])
    port("right", 0.35, com=CAN_COM, inertia=CAN_I)
    assert sv.sent[-1]["left"][0] == 0.20 and sv.sent[-1]["left"][1] == [0, 0, 0.13]
    port("right", 0.0)
    assert sv.links["left"][0] == 0.20 and sv.links["right"] == (0.0, [0.0] * 3, [0.0] * 9)
    assert sv.sent[-1]["right"] == (0.0, [0.0] * 3, [0.0] * 9)  # the vendor's clear: mass, COM and inertia 0


def test_a_mass_without_com_or_inertia_never_gets_the_servers_default_inertia():
    sv = Server()
    port_of(sv)("right", 0.35)
    m, com, inertia = sv.sent[0]["right"]
    assert com == list(PG.TCP_IN_END_LINK)
    assert 0 < max(inertia) < 1e-3 and inertia != EYE9  # a 3 cm ball, not diag(1, 1, 1)


def test_a_nonzero_return_code_or_a_read_back_that_differs_is_a_failure_and_nothing_is_believed():
    sv = Server(rc=3)
    port = port_of(sv)
    with pytest.raises(PG.PayloadFailed, match="returned 3"):
        port("right", 0.35)
    assert port.told["right"][0] == 0.0
    sv = Server(apply=False)  # rc 0 but the server never applied it
    port = port_of(sv)
    with pytest.raises(PG.PayloadFailed, match="right reads 0.000 kg, sent 0.350"):
        port("right", 0.35)
    assert port.told["right"][0] == 0.0


def test_the_binding_needs_both_calls_and_both_structs():
    assert PG.gdk_payload_port(types.SimpleNamespace(), gdk_module())[1] == "the GDK Robot has no set_payload"
    r = types.SimpleNamespace(set_payload=lambda p: 0)
    assert "no get_payload" in PG.gdk_payload_port(r, gdk_module())[1]
    sv = Server()
    port, why = PG.gdk_payload_port(sv, types.SimpleNamespace(PayloadInfo=PayloadInfo))
    assert port is None and "InertiaInfo" in why
    assert isinstance(PG.gdk_payload_port(sv, gdk_module())[0], PG.GdkPayload)


def test_inertia_of_a_can_and_turned():
    i = PG.inertia_of("cylinder", [0.033, 0.122], 0.35)
    assert i[0] == pytest.approx(0.35 * (3 * 0.033 ** 2 + 0.122 ** 2) / 12) and i[8] == pytest.approx(0.35 * 0.033 ** 2 / 2)
    assert i[1] == i[2] == i[3] == 0.0
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)  # the can's axis along the flange's x
    t = np.array(PG.inertia_of("cylinder", [0.033, 0.122], 0.35, rot=R)).reshape(3, 3)
    assert t[0, 0] == pytest.approx(i[8]) and t[2, 2] == pytest.approx(i[0]) and np.allclose(t, t.T)
    box = PG.inertia_of("box", [0.1, 0.2, 0.3], 1.0)
    assert box[0] == pytest.approx((0.04 + 0.09) / 12) and box[4] == pytest.approx((0.01 + 0.09) / 12)
    assert PG.inertia_of(None, None, 0.35)[0] == pytest.approx(0.4 * 0.35 * 0.03 ** 2)


# --- PickGuard on the bound call ---------------------------------------------------------------------------------------
def test_a_hold_sets_the_estimated_mass_com_and_inertia_and_the_open_clears_it():
    sv = Server()
    g, _, said, rec = guard(sv)
    with g.span("pick"):
        hold(g)
        assert sv.links["right"][0] == 0.35 and sv.links["right"][1] == CAN_COM and max(sv.links["right"][2]) < 1e-3
        g.on_activity("discard:carry:can_0")
        g.on_gripper("right_tool", -0.785)  # the drop opens
    assert sv.links["right"][0] == 0.0 and g.payload_kg == {"left": 0.0, "right": 0.0}
    row = g.payload_log[0]
    assert row["kg"] == 0.35 and row["com"] == CAN_COM and row["how"] == "test"
    assert row["read_back"] == {"left": 0.0, "right": 0.35}  # get_payload, logged
    assert g.payload_log[1]["read_back"] == {"left": 0.0, "right": 0.0}
    assert any("get_payload reads" in s for s in said)


def test_left_hand_holds_and_the_right_is_left_alone():
    sv = Server()
    g, *_ = guard(sv)
    hold(g, ee="left_tool")
    assert sv.links["left"][0] == 0.35 and sv.sent[-1]["right"][0] == 0.0
    g.on_gripper("left_tool", -0.785)
    assert sv.links["left"][0] == 0.0


@pytest.mark.parametrize("how", ["trip", "stop", "abort", "reset", "clear"])
def test_every_exit_path_reads_back_zero(how, monkeypatch):
    sv = Server()
    g, st, *_ = guard(sv)
    if how == "trip":
        with pytest.raises(VS.ContactTrip):
            with g.span("pick"):
                hold(g)
                g.on_activity("discard:carry:can_0")
                st.trip()
                g.tick()
    elif how == "stop":  # RealG2._stopped_by: a console STOP, a lost dead-man, frozen joints
        hold(g)
        g.payload_zero("stopped: MotionStopped")
    elif how == "abort":
        with pytest.raises(SafetyViolation):
            with g.span("discard"):
                hold(g)
                raise SafetyViolation("tube")
    else:  # RESET (home.py go) / vendor_safety clear: a new process, both arms 0 in one message
        hold(g)
        assert PG.reset_payload(sv, lambda s: None, env={PG.ENV: "payload"}, gdk_module=gdk_module()) == \
            "payload 0 kg on both arms"
        assert sv.sent[-1] == {s: (0.0, [0.0] * 3, [0.0] * 9) for s in ("left", "right")}
    assert sv.links["right"][0] == 0.0
    assert port_of(sv).read()["right"]["mass"] == 0.0
    if how not in ("reset", "clear"):  # (RESET / clear run in another process: this guard's belief is its own)
        assert g.payload_kg["right"] == 0.0


def test_a_failed_set_is_cleared_at_once_and_retried_at_the_next_hold():
    sv = Server(apply=False)  # rc 0 but not applied: the read back says so
    g, _, said, _ = guard(sv)
    hold(g)
    assert [r["ok"] for r in g.payload_log] == [False, True]  # the set failed; the clear read back 0
    assert g.payload_kg["right"] == 0.0 and "the set of 0.350 kg failed" in g.payload_log[1]["why"]
    sv.apply = True
    g.on_gripper("right_tool", -0.785)
    hold(g)  # the next grasp sets it again
    assert sv.links["right"][0] == 0.35 and g.payload_kg["right"] == 0.35


def test_a_failed_clear_is_never_believed_cleared_and_every_later_exit_retries_it():
    sv = Server()
    g, *_ = guard(sv)
    hold(g)
    sv.rc = 1  # the service refuses from now on
    g.on_gripper("right_tool", -0.785)  # the drop: the clear fails
    assert g.payload_kg["right"] == 0.35 and sv.links["right"][0] == 0.35
    sv.rc = 0
    g.payload_zero("stopped: MotionStopped")  # the next exit path tries again
    assert g.payload_kg["right"] == 0.0 and sv.links["right"][0] == 0.0


def test_a_failed_set_whose_clear_also_fails_stays_believed_set():
    sv = Server(raise_on_set=TimeoutError("no response in 5 s"))
    g, *_ = guard(sv)
    hold(g)
    assert g.payload_kg["right"] == 0.35  # maybe set: every exit path will clear it
    assert [r["ok"] for r in g.payload_log] == [False, False]
    sv.raise_on_set = None
    g.on_gripper("right_tool", -0.785)
    assert g.payload_kg["right"] == 0.0 and sv.links["right"] == (0.0, [0.0] * 3, [0.0] * 9)


def test_a_motion_control_restart_drops_it_and_the_next_grasp_sets_it_again():
    sv = Server()
    g, *_ = guard(sv)
    hold(g)
    g.on_gripper("right_tool", -0.785)
    sv.restart()  # the links are gone: reads mass 0, inertia diag(1, 1, 1)
    r = port_of(sv).read()
    assert r["right"] == {"mass": 0.0, "center_of_mass": [0.0] * 3, "inertia": EYE9}
    hold(g)
    assert sv.links["right"][0] == 0.35 and g.payload_log[-1]["read_back"]["right"] == 0.35


def test_a_restart_mid_hold_then_the_drop_still_reads_back_zero():
    sv = Server()
    g, *_ = guard(sv)
    hold(g)
    sv.restart()
    g.on_gripper("right_tool", -0.785)  # the clear: mass 0 reads back 0 (diag(1, 1, 1) of a never-set link is fine)
    assert g.payload_log[-1]["ok"] and g.payload_kg["right"] == 0.0


def test_a_restart_while_one_hand_holds_is_repaired_by_the_other_hands_set():
    sv = Server()
    g, *_ = guard(sv)
    hold(g, ee="left_tool")
    sv.restart()
    port = g.port
    port("right", 0.1)
    assert sv.links["left"][0] == 0.35  # the message carries what the left was told: it is back


def test_reset_off_unbound_and_failed_never_raise():
    sv = Server()
    said = []
    assert PG.reset_payload(sv, said.append, env={PG.ENV: "watch"}, gdk_module=gdk_module()) is None and not sv.sent
    assert "no set_payload" in PG.reset_payload(types.SimpleNamespace(), said.append, env={PG.ENV: "payload"})
    sv.rc = 2
    assert PG.reset_payload(sv, said.append, env={PG.ENV: "payload"}, gdk_module=gdk_module()).startswith("failed")


# --- the robot-day helpers (vendor_safety payload-get / payload-check) ------------------------------------------------
def test_payload_get_reads_only(capsys):
    sv = Server()
    assert VS.payload_get(gdk_module(), sv) == 0 and not sv.sent
    out = capsys.readouterr().out
    assert json.loads(out.splitlines()[0])["get_payload"]["right"]["inertia"] == EYE9


def test_payload_check_sets_reads_back_and_clears(capsys):
    sv = Server()
    assert VS.payload_check(gdk_module(), sv, "right", 0.35) == 0
    out = capsys.readouterr().out
    assert "SET OK: the right arm reads 0.350 kg" in out and "CLEARED" in out and out.strip().endswith("PASS")
    assert sv.sent[0]["right"][0] == 0.35 and sv.sent[0]["right"][1] == list(PG.TCP_IN_END_LINK)
    assert sv.links == {s: (0.0, [0.0] * 3, [0.0] * 9) for s in ("left", "right")}
    sv = Server(apply=False)
    assert VS.payload_check(gdk_module(), sv, "right", 0.35) == 1
    assert "SET FAILED" in capsys.readouterr().out
    assert VS.payload_check(gdk_module(), Server(), "middle", 0.35) == 2
    assert VS.payload_check(gdk_module(), Server(), "right", 5.0) == 2
