"""The real arm's live status for the console (roplay/runtime/g2/arm_status.py): RealG2 publishes what it runs --
speed mode, cap per class, person watch, lookahead, tracking, the hand -- read-only, from the ticks' slack or outside
a stream, through a writer thread. Against the stubbed GDK of test_real_g2 (sleeps skipped)."""

import json
import os
import threading
import time

import numpy as np
import pytest

from roplay.runtime.g2 import arm_status
from tests.test_real_g2 import R1, R2, _robot, g2  # noqa: F401  (g2: the fixture)


class Rec:
    """A writer that keeps every snapshot (synchronously)."""

    def __init__(self):
        self.snaps = []

    def offer(self, snap):
        self.snaps.append(json.loads(json.dumps(snap, default=str)))


@pytest.fixture
def status_file(tmp_path, monkeypatch):
    p = tmp_path / "arm_live.json"
    monkeypatch.setenv(arm_status.ENV, str(p))
    return p


def _read(p, timeout=2.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            time.sleep(0.01)
    raise AssertionError(f"{p} not written")


def test_realg2_publishes_its_speed_mode_from_the_start(g2, status_file):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    s = _read(status_file)
    sp = s["speed"]
    assert s["pid"] == os.getpid() and s["tracking"]["moving"] is False
    assert sp["mode"] == "near" and sp["cap_rad_s"] == 0.3 and sp["operator_only"] is False and not sp["governor"]
    assert sp["person"] == {"watch": False, "state": None, "why": "no person watch: always people-near"}
    # every class under the NEAR cap, as the planner times them (speed_policy.class_limits)
    assert sp["classes"]["transit"]["vel_rad_s"] == 0.3 and sp["classes"]["contact"]["vel_rad_s"] == 0.2
    assert sp["link_limit_m_s"] == 0.25
    assert s["lookahead"]["on"] is False and s["hand"]["contact"]["on"] in (True, False)
    r.release()


def test_operator_only_publishes_the_class_speeds_it_may_run(g2, status_file, monkeypatch):
    """12-08 audit: the pill showed 0.3 while ROPLAY_OPERATOR_ONLY let the arm run 1.0 -- read from the console's env,
    not the arm's. The arm's own process says it now, with its link limit and lookahead (auto-on above 0.5)."""
    arm, real_g2, gate = g2
    from roplay.embodiment.profile import load_profile

    P = load_profile("agibot_g2_omnipicker")
    OP = P.model_copy(update={"speed_caps": P.speed_caps.model_copy(update={"operator_link_speed_m_s": 0.5})})
    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")
    monkeypatch.delenv("ROPLAY_LOOKAHEAD", raising=False)
    monkeypatch.setenv("ROPLAY_LEAD_FREEZE", "1")
    r = _robot(real_g2, arm, profile=OP)
    sp = _read(status_file)["speed"]
    assert sp["mode"] == "operator" and sp["cap_rad_s"] == P.speed_classes.transit.vel_rad_s and sp["operator_only"] is True
    assert {n: c["vel_rad_s"] for n, c in sp["classes"].items()} == {"transit": P.speed_classes.transit.vel_rad_s, "approach": 0.4, "contact": 0.2}
    assert sp["link_limit_m_s"] == 0.5 and "operator-only" in sp["person"]["why"]
    la = _read(status_file)["lookahead"]
    assert la["on"] is True and la["mode"] == "uniform" and la["lead_ms"]  # per joint
    r.release()


def test_a_stream_publishes_tracking_and_the_class_it_runs(g2, status_file):
    """While a timing.stream runs: the class of the samples going out (transit, then approach), speed now under the
    cap, the tube distance now and worst; the hand from the skills' side (status_extra)."""
    arm, real_g2, gate = g2
    from roplay.motion import timing

    r = _robot(real_g2, arm)
    rec = Rec()
    r.status.writer, r.status.period_s = rec, 0.0  # every tick with slack
    r.status_extra = lambda: {"holding": "can_0", "activity": "discard:carry:can_0"}
    names = [R1, R2]
    q0 = np.array(r.commanded_positions(names))
    Q = q0 + np.linspace(0, 1, 6)[:, None] * np.array([0.12, 0.04])
    r.set_tube({"names": names, "q": [list(q) for q in Q], "const": {}}, rad=0.1)
    n = timing.stream(r, names, Q, classes=["transit"] * 3 + ["approach"] * 2)
    moving = [s for s in rec.snaps if s["tracking"]["moving"]]
    assert n > 20 and len(moving) > 10
    seen = [s["tracking"]["class"] for s in moving]
    assert seen[0] == "transit" and seen[-1] == "approach" and set(seen) <= {"transit", "approach"}
    assert seen.index("approach") > len(seen) // 3  # the class change comes late in the move
    assert all(s["tracking"]["speed_now_rad_s"] <= 0.3 + 1e-6 for s in moving)
    assert all(s["tracking"]["tube_now_mrad"] is not None and s["tracking"]["tube_now_mrad"] < 100 for s in moving)
    assert moving[-1]["tracking"]["tube_rad"] == 0.1 and moving[-1]["hand"]["holding"] == "can_0"
    r.publish_status()
    assert rec.snaps[-1]["tracking"]["moving"] is False and rec.snaps[-1]["tracking"]["class"] is None
    r.release()


def test_publishing_only_in_the_slack_and_never_raises(g2, status_file):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    rec = Rec()
    pub = arm_status.Publisher(rec, period_s=0.25, clock=lambda: 10.0)
    pub._last = 0.0
    pub.tick(r, 0.002)  # 2 ms left before the next tick: nothing
    assert rec.snaps == []
    pub.tick(r, 0.008)
    assert len(rec.snaps) == 1
    pub.tick(r, 0.008)  # within the period: nothing
    assert len(rec.snaps) == 1

    class Broken:
        profile = property(lambda self: 1 / 0)

    pub._last = -1e9
    pub.tick(Broken(), 0.008)  # a snapshot that fails: an error status, no raise
    assert "error" in rec.snaps[-1]
    bad = arm_status.Publisher(arm_status.Writer("/nonexistent/dir/x.json"))
    bad.publish(r)  # the writer thread fails, counted
    assert bad.writer.wait_idle() and bad.writer.errors == 1
    r.release()


def test_a_read_only_mirror_publishes_nothing_and_the_writer_thread_ends_when_idle(g2, status_file, monkeypatch):
    arm, real_g2, gate = g2
    monkeypatch.setattr(arm_status, "IDLE_EXIT_S", 0.05)
    ro = _robot(real_g2, arm, motion=False)
    assert ro.status is None and not status_file.exists()
    r = _robot(real_g2, arm)
    assert _read(status_file)["speed"]["mode"] == "near"
    t0 = time.monotonic()
    while any(t.name == "arm-status" for t in threading.enumerate()) and time.monotonic() - t0 < 2.0:
        time.sleep(0.01)
    assert not any(t.name == "arm-status" for t in threading.enumerate())
    r.publish_status()  # a new offer starts another
    assert r.status.writer.wait_idle()
    r.release()


def test_off_and_path(monkeypatch, tmp_path):
    assert arm_status.path({"ROPLAY_ARM_STATUS": "0"}) is None
    assert arm_status.path({"ROPLAY_GATE_DIR": str(tmp_path)}) == str(tmp_path / arm_status.FILE)
    assert arm_status.make_publisher({"ROPLAY_ARM_STATUS": "0"}) is None


def test_class_starts():
    assert arm_status.class_bounds(["transit", "transit", "approach", "contact"]) == [2, 3]
    assert arm_status.class_starts(["transit", "transit", "approach"], [40], [2], "approach", off=3) == \
        [(3, "transit"), (43, "approach")]
    assert arm_status.class_starts(None, [], [], "approach") == [(0, "approach")]
    assert arm_status.class_starts("transit", [], [], "approach") == [(0, "transit")]
