"""The vendor gesture envelope (12-12): the evidence-gated speed ceiling, the envelope class operator-mode gestures are
timed under, per-joint accelerations in the tape timing, the robot maker's gesture files read onto our joints, and a
vendor file imported through the gesture route as a library entry (roplay.factory.gesture.vendor)."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from roplay.embodiment.profile import HARD_CEILING_RAD_S, evidence_ceiling, load_profile, speed_ceiling
from roplay.factory.gesture import speeds
from roplay.factory.gesture import timing as T
from roplay.factory.gesture import vendor
from roplay.runtime.g2 import g2math

ROOT = Path(__file__).resolve().parents[1]
P = load_profile("agibot_g2_omnipicker")
ARM_R = list(P.arms["right"].joints)
HEAD = list(P.groups["head"])
BODY = list(P.groups["body"])


def _with_stops(profile, stops, **sc):
    return profile.model_copy(update={"speed_caps": profile.speed_caps.model_copy(update={"measured_stops": stops, **sc})})


# --- the evidence-gated ceiling ----------------------------------------------------------------------------------
def test_the_hard_ceiling_is_the_fastest_passing_stop_test_recorded():
    """The code's ceiling and the Thor's equal the profile's evidence (2.0 today: the 12-08 stop tests). Recording a
    faster passing stop test raises the evidence -- and these asserts then fail until HARD_CEILING_RAD_S and
    g2math.HARD_CEILING are raised to it in the same change."""
    assert evidence_ceiling(P) == HARD_CEILING_RAD_S == g2math.HARD_CEILING == 2.0
    assert speed_ceiling(P) == 2.0


def test_the_evidence_counts_only_passing_stops_and_never_goes_above_the_vendor_or_the_firmware():
    stops = [list(s) for s in P.speed_caps.measured_stops]
    assert evidence_ceiling(_with_stops(P, stops + [[3.0, 0.7, 0.2]])) == 3.0  # a passing stop at 3.0 lifts it
    assert evidence_ceiling(_with_stops(P, stops + [[3.0, 0.7, 0.5]])) == 2.0  # a stop over stop_pass_s does not
    assert evidence_ceiling(_with_stops(P, stops + [[6.0, 1.0, 0.2]])) == P.gesture_envelope.top_vel() == 4.7
    assert evidence_ceiling(_with_stops(P, stops + [[6.0, 1.0, 0.2]], arm_firmware_vel_limit_rad_s=4.0)) == 4.0
    none = _with_stops(P, [])
    assert evidence_ceiling(none) == P.control.max_joint_vel_rad_s  # nothing shown to stop: the NEAR cap
    assert speed_ceiling(none) == P.control.max_joint_vel_rad_s
    # (the code ceiling stays the code's: evidence above it changes nothing until the code line moves)
    assert speed_ceiling(_with_stops(P, stops + [[3.0, 0.7, 0.2]])) == HARD_CEILING_RAD_S


def test_the_stop_pass_bar_is_the_stop_tests_own():
    src = (ROOT / "roplay/runtime/g2/stop_test.py").read_text()
    limit_ms = float(re.search(r"^LIMIT_MS = ([0-9.]+)", src, re.M).group(1))
    assert P.speed_caps.stop_pass_s == limit_ms / 1000.0


def test_the_thors_ramp_limits_mirror_the_profile():
    """The stop test's ramp may go to each arm joint's vendor-rated speed (the evidence that would lift the ceiling),
    under the firmware's; the Thor scripts carry the numbers as code (they run without the profile)."""
    env = P.gesture_envelope
    for arm in P.arms.values():
        assert tuple(env.limit(j).vel_rad_s for j in arm.joints) == g2math.VENDOR_ARM_VEL
        assert tuple(env.limit(j).accel_rad_s2 for j in arm.joints) == g2math.VENDOR_ARM_ACC
    assert g2math.ARM_FIRMWARE_VEL == P.speed_caps.arm_firmware_vel_limit_rad_s
    assert g2math.RAMP_CEILING == min(max(g2math.VENDOR_ARM_VEL), g2math.ARM_FIRMWARE_VEL) == 4.7
    assert g2math.ramp_joint_cap(4) == 3.6 and g2math.ramp_joint_cap(5) == 4.7
    assert g2math.swing_amp_for(4.0, 20.0) == pytest.approx(0.8)  # a 4 rad/s swing inside 20 rad/s^2: +-0.8 rad


def test_the_profile_envelope_is_the_vendors_model_files_when_they_are_here():
    got = vendor.model_limits()
    if not got:
        pytest.skip("no local copy of the vendor's motion-control model files (configs/gestures/vendor_gestures.yaml)")
    env = P.gesture_envelope
    for j, v in got.items():
        assert (env.limit(j).vel_rad_s, env.limit(j).accel_rad_s2) == (v["vel_rad_s"], v["accel_rad_s2"]), j
        if j in P.safety_rules.command_limits:
            assert list(P.safety_rules.command_limits[j]) == v["position"], j


# --- the envelope class --------------------------------------------------------------------------------------------
def test_the_envelope_class_is_per_joint_under_the_evidence_and_the_operator_modes_caps():
    from roplay.motion.ik import _vel_margin
    from roplay.robot.speed_policy import session_top

    J = ARM_R + HEAD + BODY
    c, where = speeds.caps(P, speeds.ENVELOPE, J)
    top = min(speed_ceiling(P), session_top(P))
    assert c.cap == top == speeds.envelope_top(P) == 1.5
    want_v = [min(P.gesture_envelope.limit(j).vel_rad_s, top) * _vel_margin() for j in J]
    assert np.allclose(c.vel, want_v)
    assert np.allclose(c.acc, [P.gesture_envelope.limit(j).accel_rad_s2 for j in J])
    assert c.link == pytest.approx(0.98 * P.speed_caps.operator_link_speed_m_s)  # the mode's link limit, not a slider's
    assert speeds.ENVELOPE in speeds.names(P) and "gesture_envelope" in where["joint_speed"]
    # NEAR and the planners' classes are untouched
    near, _ = speeds.caps(P, speeds.NEAR, J)
    assert near.cap == 0.3 and near.acc == 0.5 and near.link == pytest.approx(0.98 * 0.25)
    sc = P.speed_classes
    assert (sc.transit.vel_rad_s, sc.transit.accel_rad_s2, sc.approach.vel_rad_s, sc.contact.vel_rad_s) == (1.5, 2.0, 0.4, 0.2)
    twin = speeds.twin_profile(P, c, speeds.ENVELOPE)  # (the twin's own planner: the smallest acceleration of the tape)
    assert twin.speed_classes.near_accel_rad_s2 == min(c.acc) and twin.control.twin_vel_override == top


def test_a_tape_holds_each_joints_own_acceleration():
    """Two joints doing the same swing: one may accelerate 10x more than the other; the tape is timed so the slow one
    holds its own limit, and the check reads each joint against its own."""
    fps = 100.0
    t = np.arange(0, 2.0, 1 / fps)
    q = 0.3 * np.sin(2 * np.pi * t / 2.0) ** 2
    Q = np.c_[q, q]
    caps = T.Caps(vel=np.array([5.0, 5.0]), acc=np.array([2.0, 20.0]), link=None, cap=5.0, dt=0.01)
    tape = T.build_warped_tape(["a", "b"], Q, fps, caps, [T.Segment(0, len(Q) - 1, "gesture")])
    S = T.servo_samples(tape.knots, tape.tape_hz, caps.dt)
    chk = T.check_caps(S, tape.knots[0], caps)
    assert chk["acc"] <= 1.0 + 1e-9 and chk["top_acc_rad_s2"] <= 2.0 * 1.001
    one = T.build_warped_tape(["a", "b"], Q, fps, T.Caps(vel=5.0, acc=20.0, link=None, cap=5.0, dt=0.01),
                              [T.Segment(0, len(Q) - 1, "gesture")])
    assert tape.duration_s > one.duration_s  # the slow joint sets the pace
    assert T.caps_json(caps)["joint_acc_rad_s2"] == [2.0, 20.0]


def test_the_bench_reads_per_joint_accelerations():
    from roplay.factory.bench import catalog

    peaks = {"vel": [1.0, 1.0], "acc": 8.0, "acc_joint": [1.0, 8.0], "link": None}
    f, asks = catalog.min_factor(peaks, {"vel": [2.0, 2.0], "acc": [0.5, 32.0], "link": None})
    assert asks["acc"] == pytest.approx(np.sqrt(1.0 / 0.5)) and f == pytest.approx(np.sqrt(2.0))
    f1, _ = catalog.min_factor(peaks, {"vel": [2.0, 2.0], "acc": 2.0, "link": None})  # (one number: the top joint)
    assert f1 == pytest.approx(2.0)


# --- the vendor's files ----------------------------------------------------------------------------------------------
def _write(path, token, rows, robot="G2_t2_crsB", dt="0.009999999999999995"):
    path.write_text(f"{robot} {dt}\n" + "".join(f"{token} " + " ".join(f"{x:.6f}" for x in r) + "\n" for r in rows))
    return path


def _vendor_rows(n=120, nod=0.0, arm=0.0):
    """Rows of the 42-column layout (body 5, head 3, left arm 7, hand 10, right arm 7, hand 10) at the vendor's rest."""
    rest = np.zeros(42)
    rest[0:5] = [-0.5436, 0.7207, -0.2227, 0.0, 0.0]
    rest[8:15] = [1.6676, -1.4765, -1.4515, -0.6576, -0.0953, -0.34, -0.2361]
    rest[25:32] = [-1.6681, -1.4774, 1.4509, -0.6562, 0.0945, -0.34, -0.2341]
    s = np.sin(np.pi * np.arange(n) / (n - 1)) ** 2
    R = np.tile(rest, (n, 1))
    R[:, 7] += nod * s  # head pitch
    R[:, 25] += arm * s  # right arm joint 1
    return R


def test_a_vendor_file_maps_onto_our_joints_by_its_row_token(tmp_path):
    cfg = vendor.load_config()
    t = vendor.read(_write(tmp_path / "f42", 959, _vendor_rows(nod=0.2)), P, cfg)
    assert t.names == BODY + HEAD + list(P.arms["left"].joints) + ARM_R and t.dropped == ["hand_l", "hand_r"]
    assert t.dt == pytest.approx(0.01) and t.fps == pytest.approx(100.0) and t.moving(cfg["moving_rad"]) == [HEAD[2]]
    nod = vendor.read(_write(tmp_path / "f23", 899, np.c_[_vendor_rows(nod=0.2)[:, 5:8], np.zeros((120, 20))]), P, cfg)
    assert nod.names == HEAD and np.allclose(nod.Q[:, 2], t.Q[:, 7])
    idle = vendor.read(_write(tmp_path / "f3", 515, _vendor_rows(nod=0.1)[:, 5:8]), P, cfg)
    assert idle.names == HEAD and idle.dropped == []
    for bad, why in ((_write(tmp_path / "b1", 959, _vendor_rows(), robot="G1"), "not ours"),
                     (_write(tmp_path / "b2", 959, _vendor_rows(), dt="0.02"), "servo period"),
                     (_write(tmp_path / "b3", 123, _vendor_rows()), "unknown row token"),
                     (_write(tmp_path / "b4", 515, _vendor_rows()), "columns")):
        with pytest.raises(ValueError, match=why):
            vendor.read(bad, P, cfg)


def test_a_vendor_row_outside_the_guards_ranges_is_named(tmp_path):
    R = _vendor_rows()
    R[60, 28] = -0.05  # the right elbow past our -0.1 rule
    t = vendor.read(_write(tmp_path / "f", 959, R), P)
    bad = vendor.range_problems(t, P)
    assert len(bad) == 1 and "row 60" in bad[0] and "idx64_arm_r_joint4" in bad[0]


def test_the_envelope_is_the_largest_robust_peak_per_part(tmp_path):
    cfg = vendor.load_config()
    slow = vendor.read(_write(tmp_path / "slow", 959, _vendor_rows(nod=0.1, arm=0.2)), P, cfg)
    fast = vendor.read(_write(tmp_path / "fast", 959, _vendor_rows(n=60, nod=0.1, arm=0.6)), P, cfg)
    env = vendor.envelope([slow, fast], P, cfg)
    assert set(env["parts"]) == {"arm", "head"} and env["parts"]["arm"]["vel_from"] == "fast idx61_arm_r_joint1"
    # a sin^2 bump of 0.6 rad over 0.59 s peaks near pi * 0.6 / 0.59 rad/s; the robust peak sits just under the max
    assert 0.8 * np.pi * 0.6 / 0.59 < env["parts"]["arm"]["vel_rad_s"] <= env["parts"]["arm"]["vel_max_rad_s"]
    assert env["joints"]["idx61_arm_r_joint1"]["vel_rad_s"] == env["parts"]["arm"]["vel_rad_s"]


def test_skill_names_of_vendor_files():
    assert vendor.skill_name("waveOneHand") == "vendor_wave_one_hand"
    assert vendor.skill_name("bow_v1") == "vendor_bow_v1" and vendor.skill_name("nod") == "vendor_nod"


@pytest.mark.slow
def test_a_vendor_file_becomes_a_gated_library_entry_at_its_own_timing(tmp_path):
    """The route end to end on a vendor-format nod: read onto our joints (nothing retargeted), timed under the
    envelope class at its own timing (a nod is under every cap: not slowed), gated in the twin like ours, registered
    with real_ok false and its origin; a fast arm motion is re-timed down and says by how much."""
    pytest.importorskip("mujoco")
    from roplay.factory import Runner, TaskSpec, create_job
    from roplay.factory.gesture.skill import GestureParams
    from roplay.sim.g2_model import G2_SRC
    from roplay.skills.registry import SkillRegistry

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")

    def job(name, rows, token=959):
        f = _write(tmp_path / name, token, rows)
        spec = TaskSpec.model_validate({
            "task_id": name, "request": name, "items": [], "success_check": "replayed clean", "route": "gesture",
            "route_reason": "non-contact", "stage_options": {
                "evidence": {"source": {"kind": vendor.SOURCE_KIND, "path": str(f)}},
                "student": {"speed": speeds.ENVELOPE}, "register": {"registry": str(tmp_path / "skills")}}})
        j = create_job(spec, root=tmp_path / "jobs", job_id=name)
        return j, Runner(j).run()

    j, st = job("test_vendor_nod", _vendor_rows(n=300, nod=0.2))
    assert st["state"] == "done", st["reason"]
    assert j.result("teacher").outputs["adapt"] is False and j.result("teacher").outputs["parts"] == ["head"]
    m = SkillRegistry.load(tmp_path / "skills").manifest("test_vendor_nod")
    p = GestureParams.model_validate(m.params)
    assert p.params == {} and p.speed["class"] == speeds.ENVELOPE and p.time_scale == pytest.approx(1.0, abs=0.02)
    assert p.origin["licence"] == vendor.load_config()["licence"] and p.origin["robot_type"] == "G2_t2_crsB"
    assert p.licence == p.origin["licence"] and m.verified_embodiments["agibot_g2_omnipicker"].real_ok is False
    assert j.result("gate").outputs["fidelity"]["head"] > 0.95
    # a right-arm swing of 1.2 rad in 0.6 s asks ~6 rad/s: over the envelope's cap, so the student slows it
    j2, _ = job("test_vendor_swing", _vendor_rows(n=60, arm=1.2))
    sp = j2.result("student").outputs["speed"]
    assert sp["slower_than_source"] > 1.5 and sp["joint_speed_rad_s"] <= speeds.envelope_top(P)
    rep = json.loads((j2.stage_dir("student") / "tape.json").read_text())
    assert rep["speed_class"]["class"] == speeds.ENVELOPE and rep["binding"] in ("speed", "acc", "link")


@pytest.mark.slow
def test_the_twins_torso_follows_the_vendors_speeds_and_holds_as_before():
    """The torso's passive damper with the servo's velocity feedforward (roplay.sim.g2_model.DamperFeedforward): a
    0.5 rad/s ramp of idx02 (the vendor's gestures reach 0.53) is followed within a few mrad, where the damper alone
    braked it to 50 / 600 = 0.083 rad/s; holding still, no force is fed (the old damper exactly)."""
    mujoco = pytest.importorskip("mujoco")
    from roplay.factory.gesture import worlds as W
    from roplay.sim.g2_model import G2_SRC, DamperFeedforward

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    tw = W.build(W.RETARGET_WORLD, W.REFERENCE)
    m, j = tw.m, "idx02_body_joint2"
    a, adr, dof = m.actuator(j).id, m.jnt_qposadr[m.joint(j).id], m.jnt_dofadr[m.joint(j).id]
    dt, v, secs = 0.01, 0.5, 0.6
    err = {}
    for fed in (True, False):
        d = mujoco.MjData(m)
        d.qpos[:] = tw.d.qpos
        d.ctrl[:] = tw.d.ctrl
        mujoco.mj_forward(m, d)
        ff = DamperFeedforward(m, d, dt, P.joints) if fed else None
        q0 = float(d.qpos[adr])
        for k in range(int(secs / dt)):
            d.ctrl[a] = q0 + v * (k + 1) * dt
            for _ in range(int(round(dt / m.opt.timestep))):
                if ff is not None:
                    ff.update(d.time)
                mujoco.mj_step(m, d)
        err[fed] = abs(float(d.ctrl[a] - d.qpos[adr]))
        if fed:
            for _ in range(int(round(1.0 / m.opt.timestep))):  # then held: the feedforward goes to zero
                ff.update(d.time)
                mujoco.mj_step(m, d)
            assert float(d.qfrc_applied[dof]) == 0.0
    assert err[True] < 0.02 < 0.1 < err[False], err
