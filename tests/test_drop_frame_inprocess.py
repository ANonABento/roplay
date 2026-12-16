"""The drop check's frames from the voice process's own head Camera (RealG2.head_depth_frame) instead of a capture_view.py
subprocess (12-15 Thor: 1.6-3.0 s each, the frame after the drop on every item's critical path); the subprocess stays
the fallback (table_live.real_frame)."""

import threading
import types

import numpy as np
import pytest

pytest.importorskip("mujoco")


class _Img:
    def __init__(self, stamp, h=4, w=5, val=700):
        self.timestamp_ns, self.height, self.width = stamp, h, w
        self.data = np.full((h, w), val, np.uint16).tobytes()


class _Cam:
    """get_latest_image: the same stamp `same` times, then a newer frame (or never one)."""

    def __init__(self, same=3, never=False):
        self.n, self.same, self.never = 0, same, never

    def get_latest_image(self, kind, wait_ms):
        self.n += 1
        return _Img(100 if (self.never or self.n <= self.same) else 200, val=800 if self.n > self.same else 700)


def _fake(cam, order):
    g = types.SimpleNamespace(CameraType=types.SimpleNamespace(kHeadDepth="depth"))
    rec = []
    return types.SimpleNamespace(
        gate=types.SimpleNamespace(wait_head=lambda gate=True: order.append("head") or 0.0),
        settle_time=lambda: order.append("settle") or 0.0,
        g2=types.SimpleNamespace(g=g, joints=lambda robot: {"j1": {"position": 0.25}, "j2": {"position": -1.0}}),
        head_camera=lambda: cam, cam_lock=threading.Lock(), robot=object(),
        _record=lambda kind, **d: rec.append((kind, d)), rec=rec)


def test_a_frame_newer_than_the_arms_stop_after_the_head_and_the_settle():
    from roplay.runtime.g2.real_g2 import RealG2

    order = []
    me = _fake(_Cam(same=3), order)
    f = RealG2.head_depth_frame(me, wait_s=1.0)
    assert order == ["head", "settle"]  # as capture_view: the head back first, then the arm still
    assert f is not None and f.depth_mm.dtype == np.uint16 and f.depth_mm.shape == (4, 5)
    assert int(f.depth_mm[0, 0]) == 800  # the newer frame, not the one that was newest at the stop
    assert f.joints == {"j1": 0.25, "j2": -1.0}


def test_no_new_frame_is_none_and_recorded():
    from roplay.runtime.g2.real_g2 import RealG2

    me = _fake(_Cam(never=True), [])
    assert RealG2.head_depth_frame(me, wait_s=0.05) is None
    assert me.rec and me.rec[-1][0] == "head_frame" and me.rec[-1][1]["ok"] is False


def test_real_frame_falls_back_to_the_subprocess_capture(monkeypatch):
    from roplay.runtime.g2 import eyes_look
    from roplay.voice.table_live import real_frame

    calls = []
    monkeypatch.setattr(eyes_look, "capture_frame", lambda label="drop": calls.append(label) or "subprocess frame")
    own = types.SimpleNamespace(head_depth_frame=lambda: None)
    assert real_frame(own)() == "subprocess frame" and calls == ["drop"]
    own = types.SimpleNamespace(head_depth_frame=lambda: "own frame")
    assert real_frame(own)() == "own frame" and calls == ["drop"]
    assert real_frame(object())() == "subprocess frame"  # a robot without its own camera
