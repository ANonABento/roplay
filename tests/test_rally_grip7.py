"""Run 7: how the gripper holds the paddle (twin options; today's grip unchanged) and the slip model."""

import math

import numpy as np
import pytest

from roplay.rally import mount as mnt
from roplay.rally.config import RallyConfig
from roplay.rally.grip_slip import GripSlip, corner_bias, grip_axes, rotvec


def _cfg(**kw):
    return RallyConfig(paddle_model="body", **kw)


def test_default_grip_is_today():
    cfg = RallyConfig()
    assert cfg.paddle_grip == "handle" and mnt.is_default(cfg) and not mnt.reposed(cfg)
    assert [p.name for p in mnt.parts(_cfg())] == ["blade", "handle"]
    # run 6's adapter is untouched by the grip option's default
    a = _cfg(paddle_mount_deg=(-45.0, -30.0), paddle_mount_offset_m=0.05)
    assert [p.name for p in mnt.parts(a)] == ["blade", "neck", "grip"] and mnt.reposed(a)


def test_in_hand_and_sleeve_parts():
    ih = _cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="in_hand")
    assert not mnt.adapter_needed(ih) and mnt.reposed(ih)
    assert [p.name for p in mnt.parts(ih)] == ["blade", "handle"]
    assert mnt.summary(ih)["mass_kg"] == mnt.summary(_cfg())["mass_kg"]  # the same paddle, held differently
    assert abs(mnt.summary(ih)["face_vs_approach_deg"] - 52.2) < 0.2
    with pytest.raises(ValueError):
        mnt.parts(_cfg(paddle_mount_deg=(-45.0, 0.0), paddle_mount_offset_m=0.05, paddle_grip="in_hand"))
    sl = _cfg(paddle_grip="sleeve")
    names = [p.name for p in mnt.parts(sl)]
    assert names == ["blade", "handle", "sleeve"]
    extra = mnt.summary(sl)["mass_kg"] - mnt.summary(_cfg())["mass_kg"]
    assert 0.010 < extra < 0.040
    st = _cfg(paddle_mount_deg=(-45.0, -30.0), paddle_mount_offset_m=0.05, paddle_grip="sleeve")
    ad = _cfg(paddle_mount_deg=(-45.0, -30.0), paddle_mount_offset_m=0.05)
    assert [p.name for p in mnt.parts(st)] == ["blade", "neck", "grip"]
    assert 0.0 < mnt.summary(st)["mass_kg"] - mnt.summary(ad)["mass_kg"] < 0.01  # TPU faces on the same block


def test_in_hand_sleeve():
    """A sleeve with a tilt / twist and no offset clamps round the paddle's own handle at the in-hand angle."""
    c = _cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="sleeve")
    assert mnt.in_hand_geometry(c) and not mnt.adapter_needed(c) and mnt.reposed(c)
    ps = {p.name: p for p in mnt.parts(c)}
    assert list(ps) == ["blade", "handle", "sleeve"]
    R_tool, _ = mnt.tool_in_blade(c)
    assert abs(abs(ps["sleeve"].R[:, 0] @ R_tool[:, 1]) - 1.0) < 1e-9  # flat pad faces: normal along the pads' axis
    assert 0.035 < ps["sleeve"].mass < 0.07
    ih = _cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="in_hand")
    assert np.allclose(mnt.tool_in_blade(c)[0], mnt.tool_in_blade(ih)[0])  # the same paddle pose as the bare in-hand grip


def test_grip_axes():
    k = lambda cfg: {a["name"]: a["kind"] for a in grip_axes(cfg)}  # noqa: E731
    assert k(_cfg()) == {"y": "friction", "z": "stop", "x": "stop"}
    assert k(_cfg(paddle_grip="sleeve")) == {"y": "stop", "z": "stop", "x": "stop"}
    assert k(_cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="in_hand")) == {"y": "friction", "h": "corner", "yxh": "stop"}
    assert k(_cfg(paddle_mount_deg=(-45.0, 0.0), paddle_grip="in_hand"))["h"] == "stop"
    h = [a for a in grip_axes(_cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="in_hand")) if a["name"] == "h"][0]["a"]
    assert np.allclose(h, [math.sin(math.radians(-45)), 0, math.cos(math.radians(-45))])


def _slip(cfg, I=0.0025):
    s = object.__new__(GripSlip)
    s.axes = grip_axes(cfg)
    for ax in s.axes:
        ax.update(I=I, th=0.0, w=0.0, seated=False, th_max=0.0, slips=[])
    return s


def _run(s, ax, tau, T, dt=0.01):
    for _ in range(int(round(T / dt))):
        n = int(math.ceil(dt / 0.0005))
        for _ in range(n):
            s._step(ax, tau, dt / n)


def test_friction_slip_per_hit_matches_formula():
    s = _slip(_cfg())
    ax = s.axes[0]  # y, friction 0.15 N*m
    L = 0.002
    ax["w"] = L / ax["I"]
    _run(s, ax, np.zeros(3), 0.1)
    want = L * L / (2 * ax["I"] * ax["cap"])
    assert ax["w"] == 0.0 and abs(ax["th"] - want) / want < 0.05
    th = ax["th"]
    _run(s, ax, np.zeros(3), 0.5)  # friction: it stays turned
    assert ax["th"] == th
    _run(s, ax, np.array([0.0, 0.1, 0.0]), 0.2)  # under the hold: no creep
    assert ax["th"] == th
    _run(s, ax, np.array([0.0, 0.3, 0.0]), 0.05)  # over it: creeps (the paddle lags the hand: opposite the torque)
    assert ax["th"] < th


def test_stop_clamps_and_recentres():
    s = _slip(_cfg(paddle_grip="sleeve"))
    ax = s.axes[0]
    ax["w"] = 0.01 / ax["I"]
    _run(s, ax, np.zeros(3), 0.02)
    assert abs(ax["th_max"] - math.radians(0.5)) < 1e-9 and 0 < ax["th"] <= math.radians(0.5)
    _run(s, ax, np.zeros(3), 0.3)
    assert abs(ax["th"]) < math.radians(0.01)


def test_corner_twist_rides_to_the_flats():
    assert corner_bias(math.radians(-30), 0.030, 0.024) > 0  # toward phi = 0
    assert corner_bias(math.radians(30), 0.030, 0.024) < 0
    s = _slip(_cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="in_hand"))
    ax = s.axes[1]
    _run(s, ax, np.zeros(3), 0.2)  # unloaded: the corners' friction holds it (0.41 > 0.15 N*m)
    assert ax["th"] == 0.0
    ax["w"] = 0.004 / ax["I"]  # a hit toward the flats: it never comes back
    _run(s, ax, np.zeros(3), 0.2)
    assert ax["th"] > 0
    for _ in range(40):
        ax["w"] += 0.004 / ax["I"]
        _run(s, ax, np.zeros(3), 0.05)
    assert ax["seated"] and abs(ax["th"] - math.radians(30)) < 1e-9


def test_rotvec():
    R = rotvec(np.array([0, 0, math.pi / 2]))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
