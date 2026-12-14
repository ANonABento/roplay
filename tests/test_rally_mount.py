"""Run 6: the paddle mount (roplay.rally.mount) -- a rigid printed adapter tilting the blade in the gripper, modelled
honestly (its boxes in every check, its mass on the twin), opt-in; today's paddle and every default path unchanged.
Also the grip-load arithmetic and the split step's checks. Twin only; the robot's profile cap stays 0.3 rad/s."""

import itertools
import math

import numpy as np
import pytest

from roplay.rally import mount as mnt
from roplay.rally.config import RallyConfig
from roplay.rally.geometry import paddle_corners

TILTED = {"tilt": -45.0, "twist": 0.0, "offset": 0.05, "model": "body"}
BARE = {"tilt": 0.0, "twist": 0.0, "offset": 0.0, "model": "site", "grip": "handle"}  # the pre-12-13 profile paddle


def _old_corners(pos, R, cfg):
    """paddle_corners as it was before run 6 (blade + handle boxes)."""
    bx, by, bz = cfg.paddle_blade_box_m
    hx, hy, hz = cfg.paddle_handle_box_m
    out = []
    for centre, (sx, sy, sz) in (((0.0, 0.0, 0.0), (bx, by, bz)), ((0.0, -(by + hy) / 2, 0.0), (hx, hy, hz))):
        for a, b, c in itertools.product((-0.5, 0.5), repeat=3):
            out.append(pos + R @ (np.array(centre) + np.array([a * sx, b * sy, c * sz])))
    return np.array(out)


def test_default_mount_is_todays_paddle_bit_for_bit():
    cfg = RallyConfig()
    assert mnt.is_default(cfg) and not mnt.adapter_needed(cfg)
    rng = np.random.default_rng(0)
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    p = rng.normal(size=3)
    assert np.array_equal(paddle_corners(p, R, cfg), _old_corners(p, R, cfg))
    # the rigid model without a tilt: the same two boxes (+ their masses)
    body = cfg.model_copy(update={"paddle_model": "body"})
    assert np.array_equal(paddle_corners(p, R, body), _old_corners(p, R, cfg))
    assert [x.name for x in mnt.parts(body)] == ["blade", "handle"]


def test_tilted_mount_geometry_adapter_and_mass():
    cfg = RallyConfig(paddle_mount_deg=(-45.0, 0.0), paddle_mount_offset_m=0.05, paddle_model="body")
    names = [x.name for x in mnt.parts(cfg)]
    assert names == ["blade", "neck", "grip"]
    s = mnt.summary(cfg)
    assert s["face_vs_approach_deg"] == pytest.approx(45.0, abs=0.1)  # the face normal 45 deg off the approach axis
    # blade centre = TCP + offset along the approach + paddle_out along the tilted handle
    t = math.radians(-45.0)
    want = np.array([0.0, 0.0, 0.05]) + 0.12 * np.array([math.sin(t), 0.0, math.cos(t)])
    assert np.allclose(s["blade_centre_tool_m"], want, atol=1e-4)
    assert 0.20 < s["mass_kg"] < 0.30 and 0.03 < s["adapter_kg"] < 0.12
    assert len(paddle_corners(np.zeros(3), np.eye(3), cfg)) == 24  # blade + neck + grip block, all in the gate


def test_twin_mount_is_in_every_check_and_carries_the_mass():
    from roplay.rally.twin import RallyTwin

    # 12-13: the profile is grip B in the sleeve (paddle_model body), so the massless bare-handle twin is asked for
    base = RallyTwin(seed=0, stand_name="rally_stand", contact="published", mount=BARE)
    tw = RallyTwin(seed=0, stand_name="rally_stand", contact="published", mount=TILTED)
    assert base.kin.paddle_geoms == [] and base.mount_info is None  # the bare handle's site: no body, no mass
    assert tw.kin.paddle_geoms == ["paddle_blade", "paddle_neck", "paddle_grip"]
    gid = tw.robot.m.body("gripper_r_base_link").id
    gid0 = base.robot.m.body("gripper_r_base_link").id
    assert tw.robot.m.body_mass[gid] - base.robot.m.body_mass[gid0] == pytest.approx(tw.mount_info["added_kg"], abs=1e-4)
    assert "middle" in tw.rally.zones
    # the paddle's boxes in the IK's self-body check: a gap at the ready pose, finite (not COLLISION_LOOK) vs its own arm
    import roplay.rally.rally_play as rp

    q = rp.ready_pose(tw.rally)
    assert tw.rally.body_gap(q) >= 0.0
    assert np.isfinite(tw.kin.paddle_arm_gap())


def test_library_key_unchanged_for_todays_paddle_and_new_for_a_mount():
    from types import SimpleNamespace

    from roplay.rally.swing_lib import SwingLibrary

    table = SimpleNamespace(t=np.zeros(3), R=np.eye(3))
    r0 = SimpleNamespace(cfg=RallyConfig(), table=table, kin=SimpleNamespace())
    r1 = SimpleNamespace(cfg=RallyConfig(paddle_model="body"), table=table, kin=SimpleNamespace())
    r2 = SimpleNamespace(cfg=RallyConfig(paddle_mount_deg=(-45.0, 0.0), paddle_mount_offset_m=0.05, paddle_model="body"),
                         table=table, kin=SimpleNamespace())
    k = [SwingLibrary._key(r, {"j": 0.1}) for r in (r0, r1, r2)]
    assert len(set(k)) == 3
    # today's key: the blob without any run-6 entry (the run-4 / run-5 caches are reused)
    import hashlib
    import json

    from roplay.rally.swing_lib import FAMILY_RAD, FWD, PITCHES, SIDE, STEP, UP, YAWS

    cfg = r0.cfg
    blob = json.dumps({"t": [0.0, 0.0, 0.0], "R": np.eye(3).tolist(), "mount": list(cfg.paddle_mount_deg), "out": cfg.paddle_out_m,
                       "clear": [cfg.table_clearance_m, cfg.net_clearance_m], "ready": {"j": 0.1},
                       "grid": [STEP, FWD, SIDE, UP, PITCHES, YAWS, FAMILY_RAD], "v": 3}, sort_keys=True)
    assert k[0] == hashlib.sha1(blob.encode()).hexdigest()[:16]


def test_hit_torque_about_the_pads_normal_is_impulse_times_lever():
    """A ball hitting the blade centre along the face normal, today's mount: the angular impulse about the TCP is about
    the tool's y (the pads' normal: the weak, torsional-friction mode), |J| x paddle_out_m."""
    from types import SimpleNamespace

    from roplay.rally.grip_load import GripLoadLog

    cfg = RallyConfig()
    log = GripLoadLog.__new__(GripLoadLog)
    log.R_tool_b, log.tcp_b = mnt.tool_in_blade(cfg)
    log.hits = []
    log.tw = SimpleNamespace(blade=np.zeros(3), blade_R=np.eye(3))
    v0, v1 = np.array([0.0, 0.0, -5.0]), np.array([0.0, 0.0, 4.0])  # ball along -normal, bounced back
    log._hit(v0, v1, np.array([0.0, 0.0, 0.02]))
    L = np.array(log.hits[0]["ang_impulse_tool_Nms"])
    J = 0.0027 * 9.0
    assert abs(L[1]) == pytest.approx(J * 0.12, rel=1e-3) and abs(L[0]) < 1e-6 and abs(L[2]) < 1e-6


def test_route_fallback_tries_the_blade_point_then_a_via_pose_and_counts():
    """mount.install_route_fallback: the original route first; refused -> the target's own blade point; refused ->
    via the ready pose (two routes, each through the rally's own `_route`, i.e. `Rally.leg`)."""

    class FakeRally:
        def __init__(self):
            self._q_rally_ready = {"j": 0.0}
            self._q_zone = {"middle": {"j": 1.0}}
            self.calls = []
            self.kin = type("K", (), {"fk": staticmethod(lambda q: (np.array([q["j"], 0.0, 0.0]), np.eye(3)))})()
            self.table = type("T", (), {"to_table": staticmethod(lambda p: p)})()

        def route(self, q_t, zone):
            return None, "refused"

        def _q_cmd(self):
            return {"j": 5.0}

        def _route(self, q0, q_t, z, what):
            self.calls.append((q0["j"], q_t["j"], what))
            if q0["j"] == 5.0 and q_t["j"] == 0.0:  # only the leg to the ready pose, then on from it, pass
                return [dict(q_t)], None
            if q0["j"] == 0.0:
                return [dict(q_t)], None
            return None, "refused"

    r = FakeRally()
    mnt.install_route_fallback(r)
    legs, bad = r.route({"j": 1.0}, "middle")
    assert bad is None and [x["j"] for x in legs] == [0.0, 1.0]
    assert r.route_stats == {"retried at the ready blade point: refused": 1, "via a ready / zone pose: ok": 1}


def test_profile_twin_is_grip_b_in_the_sleeve_with_its_mass():
    """12-13: the profile's paddle (grip B in the TPU sleeve, run 8) is the default twin's: its boxes in the self-body
    check, its mass on the gripper, and a default ready pose whose face is READY_FACE for that mount."""
    from roplay.rally.twin import RallyTwin
    import roplay.rally.rally_play as rp

    tw = RallyTwin(seed=0, stand_name="rally_stand", contact="published")
    assert tuple(tw.cfg.paddle_mount_deg) == (0.0, 90.0) and tw.cfg.paddle_grip == "sleeve"
    assert "paddle_blade" in tw.kin.paddle_geoms and tw.mount_info["added_kg"] > 0.1
    _, n = mnt.face_table(tw.rally, rp.ready_pose(tw.rally))
    assert mnt.face_angle_deg(n, rp.READY_FACE) < 5.0


def test_bare_handle_ready_pose_follows_grip_b():
    """12-13: a ready pose picked for the bare handle holds grip B's face 90 deg off; ready_follows_mount re-solves it
    to the same blade point and face, cleared by the gate, so the swing library can start from it."""
    import json
    from pathlib import Path

    from roplay.rally.swing import FAST_MARGIN
    from roplay.rally.twin import RallyTwin

    d = json.loads((Path(__file__).resolve().parents[1] / "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json").read_text())
    q = {k: float(v) for k, v in d["q"].items()}
    tw = RallyTwin(seed=0, stand_name="rally_stand", contact="published")
    r = tw.rally
    _, n0 = mnt.face_table(r, q)
    assert mnt.face_angle_deg(n0, d["face_table"]) > mnt.READY_FACE_TOL_DEG  # the old pose, the new paddle: off
    q2, note = mnt.ready_follows_mount(r, q, d["blade_table"], d["face_table"])
    assert q2 is not None and "re-solved" in note
    p2, n2 = mnt.face_table(r, q2)
    assert mnt.face_angle_deg(n2, d["face_table"]) < 5.0 and np.linalg.norm(p2 - d["blade_table"]) < 0.02
    assert r.gate.pose(q2, FAST_MARGIN).ok
    # a pose already right for the mount is returned as it is
    q3, note3 = mnt.ready_follows_mount(r, q2, d["blade_table"], d["face_table"])
    assert q3 is q2 and note3 is None
