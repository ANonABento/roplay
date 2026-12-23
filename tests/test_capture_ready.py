"""capture_view.wait_ready: the capture polls for the joints and the head frames instead of a fixed 1.5 s DDS sleep
(12-15 Thor: 3.0 -> 1.6 s per capture), bounded by the old sleep; g2common.gdk(discovery_s=0) skips the sleep."""

import sys
import types

import pytest
from test_motion_gate import gate, servo_mod  # noqa: F401  (fixtures: a tmp gate, a fake GDK)


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class _Robot:
    def __init__(self, ready_at, clock, status_at=0.0):
        self.ready_at, self.clock, self.status_at = ready_at, clock, status_at

    def get_joint_states(self):
        return {"states": [{"name": "j", "position": 0.0}] if self.clock() >= self.ready_at else []}

    def get_whole_body_status(self):  # (as the GDK: the default before it arrives names no hands)
        m = "omnipicker" if self.clock() >= self.status_at else ""
        return {"right_end_model": m, "left_end_model": m, "right_arm_error": 0}


class _Cam:
    def __init__(self, ready_at, clock):
        self.ready_at, self.clock = ready_at, clock

    def get_latest_image(self, t, timeout_ms):
        return object() if self.clock() >= self.ready_at.get(t, 0.0) else None


@pytest.fixture
def cv(servo_mod):  # noqa: F811
    pytest.importorskip("cv2")
    sys.modules.pop("capture_view", None)
    import capture_view

    yield capture_view
    sys.modules.pop("capture_view", None)


def test_ready_as_soon_as_the_joints_and_every_head_frame_are_in(cv):
    c = _Clock()
    waited, ok = cv.wait_ready(_Robot(0.03, c), _Cam({"color": 0.02, "depth": 0.05}, c), ("color", "depth"),
                               clock=c, sleep=c.sleep)
    assert ok and waited == pytest.approx(0.05, abs=0.011)  # not the 1.5 s sleep


def test_the_whole_body_status_health_reads_is_waited_for_too(cv):
    c = _Clock()
    waited, ok = cv.wait_ready(_Robot(0.0, c, status_at=0.2), _Cam({}, c), ("color",), clock=c, sleep=c.sleep)
    assert ok and waited == pytest.approx(0.2, abs=0.011)  # (a head sweep checks health() right after the shot)


def test_not_ready_gives_up_at_the_old_sleep_and_says_so(cv):
    c = _Clock()
    waited, ok = cv.wait_ready(_Robot(0.0, c), _Cam({"color": 0.0, "depth": 9.0}, c), ("color", "depth"),
                               clock=c, sleep=c.sleep)
    assert not ok and cv.READY_MAX_S <= waited < cv.READY_MAX_S + 0.02  # bounded as before: the caller shoots anyway


def test_gdk_sleeps_only_when_asked(servo_mod, monkeypatch):  # noqa: F811
    g2common, _ = servo_mod
    fake = sys.modules["agibot_gdk"]
    fake.GDKRes = types.SimpleNamespace(kSuccess=0)
    fake.gdk_init = lambda: 0
    fake.gdk_release = lambda: None
    monkeypatch.setattr(g2common, "g", fake)
    slept = []
    monkeypatch.setattr(g2common.time, "sleep", lambda s: slept.append(s))
    with g2common.gdk(discovery_s=0.0):
        pass
    assert slept == []
    with g2common.gdk():
        pass
    assert slept == [g2common.DISCOVERY_S]  # every other tool keeps the fixed wait
