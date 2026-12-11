"""Run 8: the measured handle, grip B (pads on the flat faces), the V-tip contact, the TPU tube, static hold and the
offline friction replay (twin options; defaults unchanged except the measured handle)."""

import math
import sys

import numpy as np

from roplay.rally import mount as mnt
from roplay.rally.config import RallyConfig
from roplay.rally.grip_slip import (MU, MU_T_VTIP, N_SQUEEZE, V_DEG, GripSlip, grip_axes, replay, static_hold)


def _cfg(**kw):
    return RallyConfig(paddle_model="body", paddle_handle_box_m=mnt.MEASURED_HANDLE_M, **kw)


A = dict()
B = dict(paddle_mount_deg=(0.0, 90.0), paddle_grip="in_hand")


def test_measured_handle_and_grip_b_geometry():
    assert mnt.MEASURED_HANDLE_M == (0.026, 0.0975, 0.025)
    sys.path.insert(0, "scripts")
    from rally_eval import mount_arg

    assert mount_arg({"mount": [0, 90, 0], "paddle_grip": "in_hand", "handle": "measured"})["handle_box"] == mnt.MEASURED_HANDLE_M
    assert "handle_box" not in mount_arg({"mount": [0, 90, 0], "paddle_grip": "in_hand"})  # default: the profile's box
    a, b = mnt.summary(_cfg(**A)), mnt.summary(_cfg(**B))
    assert np.allclose(a["face_normal_tool"], [1, 0, 0])  # grip A: the face normal 90 deg from the pads' normal
    assert np.allclose(np.abs(b["face_normal_tool"]), [0, 1, 0])  # grip B: the face normal = the pads' normal
    assert a["mass_kg"] == b["mass_kg"] and np.allclose(a["com_tool_m"], b["com_tool_m"])  # same paddle, turned
    assert mnt.in_hand_geometry(_cfg(**B)) and mnt.reposed(_cfg(**B)) and not mnt.adapter_needed(_cfg(**B))


def test_grip_b_is_seated_on_its_flats():
    k = {x["name"]: x["kind"] for x in grip_axes(_cfg(**B))}
    assert k == {"y": "friction", "h": "stop", "yxh": "stop"}  # not "corner": twist 90 puts a flat face on the pads
    run7 = {x["name"]: x["kind"] for x in grip_axes(_cfg(paddle_mount_deg=(-45.0, -30.0), paddle_grip="in_hand"))}
    assert run7["h"] == "corner"  # run 7's twisted in-hand grip unchanged


def test_vtip_contact():
    pad = {x["name"]: x for x in grip_axes(_cfg(**A))}
    assert abs(pad["y"]["cap"] - 0.15) < 1e-9  # run 7's default unchanged
    for cfg, third, d in ((_cfg(**A), "x", 0.026), (_cfg(**B), "yxh", 0.025)):
        v = {x["name"]: x for x in grip_axes(cfg, contact="vtip")}
        assert abs(v["y"]["cap"] - 2 * MU_T_VTIP * N_SQUEEZE) < 1e-12 and v["y"]["cap"] < 0.15
        assert v[third]["kind"] == "stop" and abs(v[third]["backlash"] - math.radians(V_DEG)) < 1e-12
        assert v[third]["reseat"] is False and abs(v[third]["cap"] - MU * N_SQUEEZE * d) < 1e-9
    # the third axis is the face's flap axis in grip B and the blade's in-plane axis in grip A
    R_b, _ = mnt.tool_in_blade(_cfg(**B))
    assert abs(abs(R_b[:, 0] @ np.array([1.0, 0, 0])) - 1) < 1e-9  # tool x = the blade's across axis (flap) in B


def test_no_reseat_inside_the_v():
    s = object.__new__(GripSlip)
    s.axes = grip_axes(_cfg(**B), contact="vtip")
    for ax in s.axes:
        ax.update(I=0.0025, th=0.0, w=0.0, seated=False, th_max=0.0)
    ax = s.axes[2]
    ax["w"] = 0.05 / ax["I"]  # a hard hit on the flap axis: it goes to the V's limit and stays there
    for _ in range(400):
        s._step(ax, np.zeros(3), 0.0005)
    assert abs(abs(ax["th"]) - math.radians(V_DEG)) < 1e-9


def test_static_hold():
    hz_face_v = np.column_stack([[0, 0, 1], [1, 0, 0], [0, 1, 0]]).astype(float)  # handle level, face vertical
    a = static_hold(_cfg(**A), hz_face_v, contact="vtip")
    b = static_hold(_cfg(**B), hz_face_v, contact="vtip")
    assert a["y"]["tau_Nm"] < 1e-9  # grip A: gravity on the seated axes
    m, com = mnt.summary(_cfg(**B))["mass_kg"], mnt.summary(_cfg(**B))["com_tool_m"]
    assert abs(b["y"]["tau_Nm"] - m * 9.81 * com[2]) < 1e-3 and b["y"]["tau_Nm"] > b["y"]["cap_Nm"]  # grip B: on the friction axis
    down = np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).astype(float)  # blade hanging below the hand
    assert static_hold(_cfg(**B), down, contact="vtip")["y"]["tau_Nm"] < 1e-9


def test_tube():
    c = _cfg(paddle_mount_deg=(0.0, 90.0), paddle_grip="tube")
    ps = {p.name: p for p in mnt.parts(c)}
    assert list(ps) == ["blade", "handle", "tube"] and mnt.in_hand_geometry(c)
    assert abs(ps["tube"].size[0] - 0.030) < 1e-9 and abs(ps["tube"].size[2] - 0.029) < 1e-9
    assert 0.008 < ps["tube"].mass < 0.02
    v = {x["name"]: x for x in grip_axes(c, contact="vtip")}
    assert v["y"]["kind"] == "friction" and v["y"]["cap"] > 2 * MU_T_VTIP * N_SQUEEZE  # TPU grips better than bare wood


def _trace(cfg):
    ax = grip_axes(cfg, contact="vtip")
    t = np.arange(0, 2.0, 0.002)
    tau = np.zeros((len(t), 3))
    tau[(t > 0.5) & (t < 0.7), 1] = 0.3  # over the friction axis' hold for 0.2 s
    return {"t": t, "tau": tau.astype(np.float32), "hit_t": np.array([1.0]), "hit_L": np.array([[0.0, 0.002, 0.0]]),
            "I": np.array([0.0025] * 3), "names": np.array([a["name"] for a in ax]), "a": np.array([a["a"] for a in ax]),
            "kind": np.array([a["kind"] for a in ax]), "cap": np.array([a["cap"] for a in ax]),
            "backlash": np.array([a.get("backlash", 0.0) for a in ax]), "reseat": np.array([a.get("reseat", True) for a in ax])}


def test_replay_and_kernel_agree():
    sys.path.insert(0, "scripts/analysis")
    from grip_threshold import friction_sweep

    tr = _trace(_cfg(**B))
    ex1, ex4 = replay(tr, 1.0), replay(tr, 4.0)
    cap4 = 4 * tr["cap"][0]
    hit_only = math.degrees(0.002 ** 2 / (2 * 0.0025 * cap4))  # 4x the hold: the load holds, only the hit slips
    assert ex1["axes_max_deg"]["y"] > 30.0 and abs(ex4["axes_max_deg"]["y"] - hit_only) / hit_only < 0.15  # 0.5 ms sub-steps, 3-decimal report
    k = friction_sweep(tr, scales=np.array([1.0, 4.0]))
    assert abs(k["max_deg"][0] - ex1["axes_max_deg"]["y"]) < 0.05 and abs(k["max_deg"][1] - ex4["axes_max_deg"]["y"]) < 0.01
