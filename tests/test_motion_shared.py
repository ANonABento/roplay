"""Magic-number audit 12-08, batch B3 (motion + gripper): the shared constants, the applied real gripper width
offset (MOT-23 / MOT-01), the pre-close gate's settle allowance (MOT-02), the calibration's explicit nulls and
preflight (S6), the stall drift log, mesh items in the ghost sweep (MOT-04), the skill lift (MOT-13) and the
reach maps as a ranking only (MOT-03). Quick: no rehearsal."""

import json
import math
import types

import numpy as np
import pytest

from roplay.embodiment.profile import ROBOT_CONFIG_DIR, load_profile

PROFILE = load_profile("agibot_g2_omnipicker")
CALIB = ROBOT_CONFIG_DIR / "agibot_g2_omnipicker_gripper_calib.json"


# --- shared constants (one value each) ------------------------------------------------------------------
def test_duplicated_constants_have_one_source():
    from roplay.motion import cartesian, clearance, grab, ik, shared, skill_grips, stance

    assert cartesian.PATH_TOL == grab.MEAS_GRASP_TOL == shared.GRASP_TOL_M == 0.006
    assert clearance.TOUCH_GAP == shared.GHOST_TOUCH_GAP_M == 0.004
    assert ik.TOUCH_GAP == shared.IK_TOUCH_GAP_M == pytest.approx(0.005)
    from roplay.motion.fingers import calibration

    assert calibration(PROFILE.embodiment_id)["side_min_m"] == pytest.approx(ik.TOUCH_GAP)  # (the calib's own note)
    assert stance.PICK_LIFT == shared.PICK_LIFT_M == 0.12
    assert skill_grips.lift_height.__defaults__[0] == shared.PICK_LIFT_M
    assert tuple(skill_grips.contact_move.__defaults__[0]) == (0.0, 0.0, shared.PICK_LIFT_M)
    assert stance.pick_options.__defaults__ is not None
    assert grab.grab.__defaults__ is not None
    assert round(shared.GRAB_SPEED_M_S * shared.REACH_SPEED_X, 6) == 0.12  # the dry run's speed, as before


def test_max_opening_reads_the_gripper_model():
    """The profile says 0.120 m; the command range (0.785 x 0.150 m/rad) opens 0.1178 m: the planner uses that."""
    from roplay.motion.shared import max_opening

    for ee, spec in PROFILE.end_effectors.items():
        w = max_opening(PROFILE, ee)
        assert w == pytest.approx(abs(spec.m_per_unit * (spec.open_command - spec.closed_command)))
        assert w <= spec.max_width_m
        assert w == pytest.approx(0.11775)


def test_interim_grasp_heuristics_are_kept_and_marked():
    """User decision 12-08: TOP_GRIP_DEPTH / SIDE_FROM_TOP / SHORT_ITEM stay (same values), gathered and marked interim."""
    import inspect

    from roplay.motion import stance

    assert (stance.TOP_GRIP_DEPTH, stance.SIDE_FROM_TOP, stance.SHORT_ITEM) == (0.03, (0.025, 0.03), 0.09)
    assert (stance.FIT_BACK_PREFER, stance.PART_PINCH, stance.SHAPE_GRIP_DEEPER, stance.SHALLOW_TILTS) == \
        (0.01, 0.01, 0.015, (0.0, 10.0))
    src = inspect.getsource(stance)
    assert "INTERIM hand-tuned grasp heuristics" in src and "Bench day collects" in src


# --- the real gripper width offset (MOT-23, applied 12-08) ---------------------------------------------
def test_reading_offset_applied_on_the_real_robot_only_with_provenance():
    from roplay.motion.fingers import calib_value, reading_offset

    raw = json.loads(CALIB.read_text())
    assert raw["reading_offset_real_m"] == pytest.approx(0.0047)
    assert "applied 2026-12-08" in raw["provenance"]["reading_offset_real_m"]
    assert "fitted 2026-12-05" in raw["provenance"]["reading_offset_real_m"]
    assert reading_offset(PROFILE, real=True) == pytest.approx(0.0047)
    assert reading_offset(PROFILE, real=False) == 0.0  # the twin (and so the rehearsal) never adds it
    v, prov = calib_value(PROFILE, "reading_offset_real_m")
    assert v == pytest.approx(0.0047) and "5 real grips" in prov


def test_stall_gate_on_the_real_robot_expects_the_offset():
    """MOT-01: a good real hold settles ~4.7 mm wider than the twin predicts. Before 12-08 the gate expected the
    twin's reading and allowed 3 x 2 mm: a hold 1.4 sigma (of the offset's spread) above the mean offset was refused."""
    from roplay.motion.grab import STALL_K, stall_expected, stall_gate_sigma

    stall = 0.075
    twin_want, real_want = stall_expected(PROFILE, stall, False), stall_expected(PROFILE, stall, True)
    assert twin_want == stall and real_want == pytest.approx(stall + 0.0047)
    sig_t, sig_r = stall_gate_sigma(PROFILE, False), stall_gate_sigma(PROFILE, True)
    assert sig_t == pytest.approx(0.002)
    assert sig_r == pytest.approx(math.hypot(0.002, 0.001))  # the offset's own spread, in quadrature
    # the 12-05 real grips' offsets (twin -> real): all within the real gate now; the widest one was outside the old
    for off in (0.0044, 0.0036, 0.0054, 0.0060, 0.0042):
        got = stall + off
        assert got <= real_want + STALL_K * sig_r
    assert stall + 0.0060 + 0.0005 > twin_want + STALL_K * sig_t  # (old gate: no offset, 6 mm: a 6.5 mm hold refused)
    # an edge (12-04 12:59: 92.7 mm on a 75 mm cube, ~13 mm over) is still refused on the real robot
    assert stall + 0.013 > real_want + STALL_K * sig_r
    assert stall_gate_sigma(PROFILE, True, override=0.0002) == 0.0002  # a caller's sigma is used exactly


def test_width_spread_from_the_eyes_pose_std():
    """A clean fit's width spread is its shape's measured one (12-11 mat capture); what the position spread carries
    over the shape's clean fit (occlusion, flat) blurs the width too."""
    from roplay.motion.fingers import stall_sigma, width_spread
    from roplay.perception.eyes.physics import WIDTH_STD, pose_std

    assert width_spread(None) is None and width_spread(0.0) is None
    for shape in ("box", "cylinder", "superquadric"):
        assert width_spread(pose_std(shape)[0], shape) == pytest.approx(WIDTH_STD[shape])
    occluded = pose_std("box", occluded=True)[0]
    assert width_spread(occluded, "box") == pytest.approx(WIDTH_STD["box"] + occluded - pose_std("box")[0])
    assert stall_sigma(PROFILE, width_spread(occluded, "box")) == pytest.approx(width_spread(occluded, "box"))
    assert stall_sigma(PROFILE, width_spread(pose_std("cylinder")[0], "cylinder")) == pytest.approx(0.005)  # > 2 mm


def test_unmeasured_entries_are_explicit_and_listed():
    from roplay.motion.fingers import calib_status, calib_value, centre_offset

    raw = json.loads(CALIB.read_text())
    assert raw["centre_offset_m"] == [] and raw["free_air_settle_err_m"] is None  # left unmeasured on purpose
    assert calib_value(PROFILE, "centre_offset_m") == ([], "unmeasured")
    assert calib_value(PROFILE, "free_air_settle_err_m") == (None, "unmeasured")
    assert centre_offset(PROFILE, 0.09) == 0.0
    rows = {r["key"]: r for r in calib_status(PROFILE)}
    assert rows["centre_offset_m"]["state"] == rows["free_air_settle_err_m"]["state"] == "warn"
    assert rows["pad_len_m"]["state"] == "warn"  # an estimate
    assert rows["reading_offset_real_m"]["state"] == "ok"


def test_preflight_lists_the_weak_entries_and_the_opening(tmp_path):
    from roplay.motion.preflight import report

    out = report(PROFILE, grip_log=tmp_path / "a3" / "grips.jsonl", quiet=True)
    text = "\n".join(out["warnings"])
    for k in ("centre_offset_m", "free_air_settle_err_m", "pad_len_m"):
        assert k in text
    assert "117.8 mm" in text  # the profile's 120 mm vs the command range
    assert out["grip_log"]["writable"] and out["timing_backend"] in ("toppra", "numpy")
    bad = report(PROFILE, grip_log=CALIB / "x" / "grips.jsonl", quiet=True)  # (a file as a directory)
    assert not bad["grip_log"]["writable"] and any("grip log" in w for w in bad["warnings"])


def test_grip_log_write_failure_is_reported_once(tmp_path, caplog):
    from roplay.motion.grip_log import GripLog

    g = GripLog(CALIB / "x" / "grips.jsonl", source="robot")
    with caplog.at_level("WARNING"):
        g.add(grip="r:side0", kind="cube", result="held")
        g.add(grip="r:side0", kind="cube", result="held")
    assert g.write_error and len(g.records) == 2
    assert sum("grip log not written" in r.message for r in caplog.records) == 1


# --- the stall drift self-check (S6, per pick) ----------------------------------------------------------
def test_stall_drift_logs_a_running_mean_and_warns_on_the_real_robot():
    from roplay.motion.grab import STALL_DRIFT_MIN_N, _stall_drift

    recs = []
    robot = types.SimpleNamespace()
    for off in (0.003, 0.0035, 0.004):
        _stall_drift(robot, off, True, lambda kind, **d: recs.append((kind, d)))
    assert [k for k, _ in recs] == ["stall_drift"] * 3
    assert recs[-1][1]["n"] == STALL_DRIFT_MIN_N and recs[-1][1]["mean_m"] == pytest.approx(0.0035)
    assert not recs[0][1]["warn"] and recs[-1][1]["warn"]
    twin, recs2 = types.SimpleNamespace(), []
    for off in (0.004,) * 4:
        _stall_drift(twin, off, False, lambda kind, **d: recs2.append(d))
    assert not any(d["warn"] for d in recs2)  # (the twin logs, never warns)


# --- the pre-close gate's settle allowance (MOT-02) -----------------------------------------------------
@pytest.fixture(scope="module")
def right_ik():
    from roplay.motion.ik import ArmIK
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[])
    from tests.test_a1 import _snap_joints

    r = SimRobot(scene=to_scene(meas), start_joints=_snap_joints(), sensor_noise=False)  # (the 11-30 snapshot: A1 crouch)
    ik = ArmIK(PROFILE, r.m, "right")
    ik.sync(r.d.qpos)
    return ik


def _q_at(ik, p):
    res = ik.solve(np.asarray(p, float), [0.0, 1.0, 0.0, 0.0])  # top-down
    if not res.ok:
        res = ik.solve(np.asarray(p, float), None)  # (any turn of the hand)
    assert res.ok, res.problems
    ik.set_joints(res.q)  # (the next solve starts here: a chain out along the table, as an arm reaches)
    return res.q


def test_settle_allowance_twin_zero_real_from_the_sag_model(right_ik):
    from roplay.motion.grab import SETTLE_ALLOW_MAX_M, settle_allowance, static_sag

    near, far = _q_at(right_ik, (0.73, -0.05, 0.84)), _q_at(right_ik, (0.865, 0.045, 0.84))
    twin = types.SimpleNamespace(profile=PROFILE, sees_truth=True)
    real = types.SimpleNamespace(profile=PROFILE, sees_truth=False)
    assert settle_allowance(twin, right_ik, near) == (0.0, "twin", None)
    s_near, s_far = static_sag(right_ik, near), static_sag(right_ik, far)
    assert 0.003 < s_near < s_far < 0.02  # the gripper's weight on the impedance: more the further it reaches
    a_near, src, sag = settle_allowance(real, right_ik, near)
    a_far, _, _ = settle_allowance(real, right_ik, far)
    assert sag == pytest.approx(s_near) and "unmeasured" in src
    assert a_near >= 0.0021  # never below the logged real tracking floor
    assert a_far >= a_near and a_far == pytest.approx(max(0.0021, 0.19 * s_far))
    assert a_far <= SETTLE_ALLOW_MAX_M
    # the logged real settles (0.8-2.1 mm at reach 0.73-0.87 m) all pass the gate with it; a landing 8 mm short does not
    from roplay.motion.grab import LAND_SHORT_M, MEAS_GRASP_TOL

    assert 0.0021 <= MEAS_GRASP_TOL + a_near and 0.008 > LAND_SHORT_M + a_far


def test_settle_allowance_uses_a_measured_free_air_error(right_ik, monkeypatch):
    from roplay.motion import fingers
    from roplay.motion.grab import SETTLE_ALLOW_MAX_M, settle_allowance

    real = types.SimpleNamespace(profile=PROFILE, sees_truth=False)
    q = _q_at(right_ik, (0.80, 0.0, 0.84))
    cal = dict(fingers.calibration(PROFILE.embodiment_id), free_air_settle_err_m=0.003,
               provenance={"free_air_settle_err_m": "measured 2026-12-09 (test)"})
    monkeypatch.setattr(fingers, "calibration", lambda pid="": cal)
    a, src, sag = settle_allowance(real, right_ik, q)
    assert a == 0.003 and "measured" in src and sag is None
    cal["free_air_settle_err_m"] = 0.05  # a calibration problem is capped, not waved through
    assert settle_allowance(real, right_ik, q)[0] == SETTLE_ALLOW_MAX_M


# --- the ghost sweep holds mesh items (MOT-04) ----------------------------------------------------------
def test_clearance_copies_mesh_items():
    import mujoco

    from roplay.motion.clearance import Clearance

    spec = mujoco.MjSpec()
    mesh = spec.add_mesh()
    mesh.name = "can"
    mesh.uservert = np.array([[x, y, z] for x in (-0.03, 0.03) for y in (-0.03, 0.03) for z in (-0.05, 0.05)], float).reshape(-1)
    b = spec.worldbody.add_body()
    b.name = "can_0"
    b.pos = [0.6, 0.0, 0.8]
    g = b.add_geom()
    g.type, g.meshname = mujoco.mjtGeom.mjGEOM_MESH, "can"
    fl = spec.worldbody.add_geom()
    fl.type, fl.size = mujoco.mjtGeom.mjGEOM_PLANE, [1, 1, 0.1]
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    from roplay.motion.clearance import GhostPart

    tip = GhostPart(pos=np.zeros(3), rot=np.eye(3), type=int(mujoco.mjtGeom.mjGEOM_SPHERE), size=np.array([0.01, 0, 0]),
                    pad=False, name="probe")
    cl = Clearance(m, d, [tip], (0.6, 0.0, 0.8))
    assert cl.world_names == ["can_0"] and cl.skipped == []  # (the floor plane is left out on purpose)
    assert cl.m.geom_type[0] == mujoco.mjtGeom.mjGEOM_MESH
    R = np.eye(3)
    assert cl.at(np.array([0.6, 0.0, 0.8 + 0.05 + 0.01 + 0.002]), R)[0] < 0  # 2 mm over the can's top: too close
    assert cl.at(np.array([0.6, 0.0, 0.8 + 0.05 + 0.01 + 0.05]), R)[0] >= 0


# --- the skill path's lift (MOT-13) and the reach maps as a ranking (MOT-03) -----------------------------
def test_skill_lift_is_raised_to_the_lift_clear():
    from roplay.motion.stance import Waypoint, _lift_at_least

    a = np.array([0.0, 0.0, -1.0])
    wps = [Waypoint(np.array([0.6, 0, 0.9]), a), Waypoint(np.array([0.6, 0, 0.8]), a), Waypoint(np.array([0.6, 0, 0.92]), a)]
    out = _lift_at_least(wps, 0.18)
    assert out[2].pos[2] == pytest.approx(0.98) and out[1] is wps[1]
    assert _lift_at_least(wps, 0.10)[2] is wps[2]  # already higher: as it was
    push = wps[:2] + [Waypoint(np.array([0.7, 0, 0.8]), a)]
    assert _lift_at_least(push, 0.18)[2] is push[2]  # a push: untouched


def test_zero_scored_grips_are_still_checked_after_the_rest(monkeypatch):
    from roplay.motion.stance import GrabPlanner

    gp = GrabPlanner.__new__(GrabPlanner)
    seen = []

    def one(cand, *a, **k):
        seen.append(cand.name)
        return (cand.name == "z1", cand, 0, None, 0.1, 1, [])

    gp._verify_one = one
    from roplay.sim import rehearse_par

    monkeypatch.setattr(rehearse_par, "ordered", lambda fn, items, **k: (fn(x) for x in items))
    C = types.SimpleNamespace
    cands = [C(name="a", score=0.5), C(name="z0", score=0.0), C(name="b", score=0.2), C(name="z1", score=0.0)]
    notes = []
    plan = gp._verify(cands, [C(name="opt")], None, (), 0.1, (0, 0, 0), None, None, None, notes, None)
    assert seen == ["a", "b", "z0", "z1"] and plan.ok  # the maps rate z1 0: the IK says it reaches
    assert any("outside the reach maps" in n for n in notes)
