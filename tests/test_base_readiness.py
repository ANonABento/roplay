"""The base's pre-move readiness check (g2base.readiness / Base.base_not_ready), on a stubbed GDK.
12-08 (docs/research/base_motion_debug_1208.md): both left traction motors faulted (0xFFFD), our
RelativeMove went into dead wheels, timed out, the nav task stuck in 6 (cancelling) and refused
everything after. Each blocking reading refuses with its reason and sends no motion; all clear
drives; the pedal fault alone doesn't block; a failed move is not retried."""

import math
import os
import sys
import types

import pytest

from roplay.runtime.navigation.twin_hw import TF, Pnc, compose, gdk_module, healthy_power

G2 = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2")
MODS = ("g2base", "motion_gate")


@pytest.fixture
def mods(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(G2)
    for m in MODS:
        sys.modules.pop(m, None)
    import g2base
    import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    yield g2base, motion_gate
    for m in MODS:
        sys.modules.pop(m, None)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0.01)


def make(g2base, gate, power=None, whole_body=None, task_state=0, during=None, pnc=None):
    pose = [(0.0, 0.0, 0.0)]

    def move(dx, dy, dyaw):
        pose[0] = compose(pose[0], (dx, dy, dyaw))
    pnc = pnc or Pnc(move, during)
    pnc.state = task_state
    robot = types.SimpleNamespace(
        get_chassis_power_state=power or healthy_power,
        get_whole_body_status=whole_body or (lambda: {"chassis_error": 0}))
    logs, clk = [], Clock()
    b = g2base.Base(gdk_module(), robot, TF(lambda: pose[0]), pnc, gate, health=lambda r: [],
                    log=logs.append, sleep=clk.sleep, clock=clk)
    return b, pnc, logs


def _raise():
    raise RuntimeError("GDK timeout")


BLOCKING = [
    *[(f"task state {s}", dict(task_state=s), "nav task is not idle") for s in (1, 2, 3, 4, 5)],
    ("task stuck cancelling", dict(task_state=6), "stuck cancelling"),
    ("chassis error", dict(whole_body=lambda: {"chassis_error": 3}), "chassis_error 3"),
    ("no chassis_error field", dict(whole_body=lambda: {}), "can't read chassis_error"),
    ("whole body unreadable", dict(whole_body=_raise), "can't read chassis_error"),
    *[(f"{k} rail off", dict(power=lambda f=f: healthy_power(**{f: 0})), f"{k}=0")
      for k, f in (("left traction", "chassis_left_traction_motor_power_state"),
                   ("right traction", "chassis_right_traction_motor_power_state"),
                   ("left steering", "chassis_left_steering_motor_power_state"),
                   ("right steering", "chassis_right_steering_motor_power_state"))],
    ("rail field missing", dict(power=lambda: types.SimpleNamespace(charge_plug_insert_state=0)), "rail off"),
    ("charger plugged in", dict(power=lambda: healthy_power(charge_plug_insert_state=1)), "charger is plugged in"),
    ("power unreadable", dict(power=_raise), "can't read the chassis power state"),
]


@pytest.mark.parametrize("name,kw,reason", BLOCKING, ids=[b[0] for b in BLOCKING])
def test_each_blocking_reading_refuses_with_its_reason_and_sends_nothing(mods, name, kw, reason):
    g2base, gate = mods
    b, pnc, logs = make(g2base, gate, **kw)
    why = b.not_ready()
    assert why and why.startswith("base not ready") and reason in why, why
    r = b.drive_to((0.3, 0.0, 0.0))
    assert not r.ok and reason in r.why, r.why
    assert pnc.sent == []  # no motion command went out
    assert any(reason in s for s in logs)


def test_all_clear_drives_and_the_pedal_fault_alone_does_not_block(mods):
    g2base, gate = mods
    assert healthy_power().emergency_stop_pedal_fault_state == 1  # as on every boot, driving included
    for st in (0, 7, 8, 9):  # idle and every terminal state take a new task
        b, pnc, logs = make(g2base, gate, task_state=st)
        assert b.not_ready() is None
        r = b.drive_to((0.3, 0.0, math.radians(20)))
        assert r.ok, r.why
        assert len(pnc.sent) == 2
        assert any("pedal_fault" in s and "not blocking" in s for s in logs)
    rd = g2base.readiness(types.SimpleNamespace(id=0, state=0, type=0, message=""), {"chassis_error": 0},
                          healthy_power())
    assert rd["ready"] and rd["why"] == [] and rd["pedal_fault"] == 1
    assert rd["rails"] == {k: 1 for k in g2base.RAILS} and rd["plug"] == 0 and rd["chassis_error"] == 0


def test_the_check_runs_before_every_leg(mods):
    """The wheels die after the translation: the turn is refused, not sent."""
    g2base, gate = mods
    power = {"rail": 1}
    b, pnc, _ = make(g2base, gate, power=lambda: healthy_power(chassis_left_traction_motor_power_state=power["rail"]))
    real = pnc.move

    def move_then_die(*leg):
        real(*leg)
        power["rail"] = 0
    pnc.move = move_then_die
    r = b.drive_to((0.3, 0.0, math.radians(30)))
    assert not r.ok and "left traction=0" in r.why
    assert len(pnc.sent) == 1


class StuckPnc(Pnc):
    """12-08: the move never ends (dead wheels), and the cancel leaves the task in 6 for good."""

    def __init__(self):
        super().__init__(lambda *a: None, during=lambda pnc, leg: True)

    def cancel_task(self, tid):
        self.cancelled.append(tid)
        self.state, self.msg = 6, "Failed to cancel task"

    def get_task_state(self):
        return types.SimpleNamespace(id=self.id, state=self.state, type=4, message=self.msg)


def test_a_timed_out_move_is_not_retried_and_the_stuck_task_blocks_the_next(mods):
    g2base, gate = mods
    b, pnc, logs = make(g2base, gate, pnc=StuckPnc())
    r = b.drive_to((0.1, 0.0, 0.0))
    assert not r.ok and "no result after" in r.why
    assert len(pnc.sent) == 1 and pnc.cancelled == [1]  # one move, one cancel, no loop
    assert "state 6 (cancelling)" in r.why and "relative move" in r.why  # the task state after it
    assert any("not retrying" in s and "state 6" in s for s in logs)
    r2 = b.drive_to((0.1, 0.0, 0.0))  # the next command is refused before it is sent
    assert not r2.ok and "stuck cancelling" in r2.why
    assert len(pnc.sent) == 1


def test_a_failed_move_is_reported_once_with_the_state_after(mods):
    g2base, gate = mods

    def refuse(pnc, leg):
        pnc.state, pnc.msg = 8, "RelativeMove failed"
        return True
    b, pnc, logs = make(g2base, gate, during=refuse)
    r = b.drive_to((0.3, 0.0, math.radians(30)))
    assert not r.ok and "refused" in r.why and "state 8 (failed)" in r.why
    assert len(pnc.sent) == 1  # the turn leg isn't tried, nor the translation again


def test_a_closed_gate_still_refuses_without_sending(mods):
    g2base, gate = mods
    b, pnc, _ = make(g2base, gate)
    gate.stop("operator")
    r = b.drive_to((0.3, 0.0, 0.0))
    assert not r.ok and r.stopped and pnc.sent == []


def test_the_task_state_repr_form_is_read_too(mods):
    g2base, _ = mods
    s = "PNCTaskState(id=5, state=6, type=4, message='Failed to cancel task')"
    rd = g2base.readiness(s, {"chassis_error": 0}, healthy_power())
    assert not rd["ready"] and rd["task"]["state"] == 6 and rd["task"]["type"] == 4


# --- the console's view: feed.py power.base ---------------------------------------------------
def test_feed_reports_the_base_row(monkeypatch):
    from roplay.runtime.g2.console import feed

    src = object.__new__(feed.GdkSource)
    pnc = types.SimpleNamespace(get_task_state=lambda: types.SimpleNamespace(id=2, state=6, type=4, message=""))
    src.g = types.SimpleNamespace(Pnc=lambda: pnc)
    src.robot = types.SimpleNamespace(get_chassis_power_state=lambda: healthy_power(charge_plug_insert_state=1),
                                      get_whole_body_status=lambda: {"chassis_error": 0})
    out = src.power()
    b = out["base"]
    assert not b["ready"] and b["task"]["state"] == 6 and b["plug"] == 1 and b["chassis_error"] == 0
    assert b["pedal_fault"] == 1 and all(v == 1 for v in b["rails"].values())
    assert any("charger" in w for w in b["why"]) and any("stuck cancelling" in w for w in b["why"])

    fake = object.__new__(feed.FakeSource)
    assert fake.power()["base"]["ready"]
    monkeypatch.setenv("ROPLAY_FAKE_BASE_TASK", "6")
    assert not fake.power()["base"]["ready"]
