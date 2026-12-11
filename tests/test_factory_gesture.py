"""The gesture route (roplay/factory/gesture): the pose-track door, the body's motion, the range fit, the tape and
its time scale, the spec and the pipeline (quick); the robot's own chains and one whole job in the twin (slow)."""

import json

import numpy as np
import pytest

from roplay.factory import PIPELINES, Runner, TaskSpec, create_job
from roplay.factory.gesture import body as B
from roplay.factory.gesture import timing as T
from roplay.factory.gesture.track import PoseTrack, TrackFile, load_track, save_track, source

FPS = 30.0


def person(seconds=4.0, fps=FPS, raise_arm=True, nod_deg=0.0, start_raised=False, sideways=False):
    """A synthetic standing person (z up, facing +x, left on +y): the right arm hangs, rises to the front (or out
    to the side) and comes back; the head nods by `nod_deg`."""
    n = int(seconds * fps) + 1
    t = np.arange(n) / fps
    up = np.sin(np.pi * t / seconds) ** 2 if raise_arm else np.zeros(n)  # 0 -> 1 -> 0
    if start_raised:
        up = np.cos(0.5 * np.pi * t / seconds) ** 2  # 1 -> 0
    ang = up * np.radians(120)  # the arm swings forward-up about the shoulder
    one = np.ones(n)
    J = {"l_hip": np.c_[0 * one, 0.1 * one, 0.9 * one], "r_hip": np.c_[0 * one, -0.1 * one, 0.9 * one],
         "l_sho": np.c_[0 * one, 0.2 * one, 1.4 * one], "r_sho": np.c_[0 * one, -0.2 * one, 1.4 * one]}
    J["l_elb"] = J["l_sho"] + [0, 0, -0.28]
    J["l_wri"] = J["l_elb"] + [0, 0, -0.26]
    d = np.c_[0 * one, -np.sin(ang), -np.cos(ang)] if sideways else np.c_[np.sin(ang), 0 * one, -np.cos(ang)]
    J["r_elb"] = J["r_sho"] + 0.28 * d
    J["r_wri"] = J["r_elb"] + 0.26 * d
    J["r_index"] = J["r_wri"] + 0.08 * d + [0, 0.03, 0]
    J["r_pinky"] = J["r_wri"] + 0.08 * d + [0, -0.03, 0]
    p = np.radians(nod_deg) * np.sin(2 * np.pi * t / seconds) ** 2  # pitch down, twice
    centre = np.c_[0 * one, 0 * one, 1.6 * one]
    J["nose"] = centre + 0.09 * np.c_[np.cos(p), 0 * one, -np.sin(p)]
    J["l_ear"], J["r_ear"] = centre + [0, 0.075, 0], centre + [0, -0.075, 0]
    return PoseTrack(fps, J, "synthetic person", "made for the test", {"fingers": False})


# --- the door ---------------------------------------------------------------------------------------------------
def test_track_round_trip_and_sources(tmp_path):
    tr = person()
    p = save_track(tr, tmp_path / "t.npz")
    back = load_track(p)
    assert back.fps == tr.fps and back.licence == "made for the test" and set(back.joints) == set(tr.joints)
    assert np.allclose(back.joints["r_wri"], tr.joints["r_wri"], atol=1e-6)
    src = source({"kind": "track", "path": str(p)})
    assert isinstance(src, TrackFile) and len(src.read()) == len(tr) and src.describe()["file"][1] > 0
    with pytest.raises(ValueError, match="unknown pose source kind"):
        source({"kind": "bvh"})
    with pytest.raises(ValueError, match="needs 'amc'"):
        source({"kind": "asf_amc", "asf": "x.asf"})
    assert tr.cut(1.0, 2.0).duration_s == pytest.approx(1.0) and not tr.missing()
    assert PoseTrack(FPS, {k: v for k, v in tr.joints.items() if k != "l_hip"}).missing() == ["l_hip"]


ASF = """:version 1.10
:units
  mass 1.0
  length 0.45
  angle deg
:root
   order TX TY TZ RX RY RZ
   axis XYZ
   position 0 0 0
   orientation 0 0 0
:bonedata
  begin
     id 1
     name lclavicle
     direction 1 0 0
     length 4.5
     axis 0 0 0  XYZ
  end
  begin
     id 2
     name lhumerus
     direction 1 0 0
     length 4.5
     axis 0 0 0  XYZ
    dof rx ry rz
  end
:hierarchy
  begin
    root lclavicle
    lclavicle lhumerus
  end
"""
AMC = """:FULLY-SPECIFIED
:DEGREES
1
root 0 9 0 0 0 0
lhumerus 0 0 0
2
root 0 9 0 0 0 0
lhumerus 0 0 -90
3
root 0 9 0 0 90 0
lhumerus 0 0 0
"""


def test_asf_amc_forward_kinematics(tmp_path):
    from roplay.factory.gesture.mocap import CMU_LICENCE, INCH_M, AsfAmcSource

    (tmp_path / "s.asf").write_text(ASF)
    (tmp_path / "m.amc").write_text(AMC)
    tr = AsfAmcSource(tmp_path / "s.asf", tmp_path / "m.amc", fps=60).read()
    u = 4.5 * INCH_M / 0.45  # one bone, metres (the CMU FAQ's scale)
    sho, elb = tr.joints["l_sho"], tr.joints["l_elb"]
    # file axes (y up, facing +z, left +x) -> x forward, y left, z up: the root sits 9 units up
    assert np.allclose(sho[0], [0, u, 9 * INCH_M / 0.45]) and np.allclose(elb[0] - sho[0], [0, u, 0])
    assert np.allclose(elb[1] - sho[1], [0, 0, -u], atol=1e-9)  # the arm turned -90 deg about forward: hangs down
    assert np.allclose(sho[2], [-u, 0, 9 * INCH_M / 0.45], atol=1e-9)  # the body turned 90 deg about up
    assert tr.fps == 60 and tr.licence == CMU_LICENCE and "free for all uses" in CMU_LICENCE


def test_video_landmarks_become_a_track_with_what_was_not_seen():
    from roplay.factory.gesture.video import LANDMARKS, landmarks_to_track

    n = 5
    world = np.zeros((n, 33, 3), np.float32)
    world[:, LANDMARKS["nose"]] = [0.0, -0.6, -0.1]  # MediaPipe: x image right, y down, z away from the camera
    world[:, LANDMARKS["l_sho"]] = [0.2, -0.4, 0.0]
    vis = np.ones((n, 33), np.float32)
    vis[:, [LANDMARKS["l_hip"], LANDMARKS["r_hip"], LANDMARKS["l_ank"]]] = 0.1
    tr = landmarks_to_track({"world": world, "visibility": vis, "found": np.ones(n, bool), "fps": 30.0,
                             "size": np.array([640, 480]), "model": "m.task"}, "clip", "own recording")
    assert np.allclose(tr.joints["nose"][0], [0.1, 0.0, 0.6])  # toward the camera, up
    assert np.allclose(tr.joints["l_sho"][0], [0.0, 0.2, 0.4])  # the person's left on +y
    assert "l_ank" not in tr.joints and "l_hip" in tr.joints  # unseen ankles go; the hips stay, marked as inferred
    assert "torso_unseen" in tr.meta and tr.meta["mostly_unseen"]["l_hip"] == 0.0 and tr.licence == "own recording"


# --- the body ---------------------------------------------------------------------------------------------------
def test_body_motion_says_what_moves_and_where_rest_is():
    mo = B.body_motion(B.smooth(person(nod_deg=25.0)))
    assert set(mo.uses) == {"r_arm", "head"} and mo.ranges["l_arm_frac"] < 0.02
    assert mo.ranges["head_deg"] == pytest.approx(25.0, abs=2.0) and mo.ranges["torso_deg"] < 1.0
    r = mo.arms["r"]
    assert r.upper_m == pytest.approx(0.28, abs=0.005) and r.fore_m == pytest.approx(0.26, abs=0.005)
    assert r.weight[0] < 0.01 and r.weight[len(r.weight) // 2] == pytest.approx(1.0)  # hanging: 0, raised: 1
    assert np.allclose(r.hand_dir[0], [0, 0, -1], atol=0.05)  # the hand continues the hanging arm
    assert mo.lost["steps_m"] < 0.01 and mo.lost["fingers"].startswith("the source has no finger")
    # a clip that starts mid-gesture: rest is where the arm hangs (its end), not its first frame
    tr = B.smooth(person(start_raised=True))
    assert B.rest_frame(tr) > 0.8 * len(tr)
    assert B.body_motion(tr).arms["r"].weight[0] == pytest.approx(1.0)


def test_hold_ends_and_trim():
    mo = B.body_motion(B.smooth(person()))
    held, env = B.hold_ends(mo, 0.5)
    n = int(0.5 * mo.fps)
    assert len(held) == len(mo) + 2 * n and env[0] == 0 and env[-1] < 0.01 and np.all(env[n:-n] == 1)
    assert np.all(np.diff(env[:n + 1]) >= 0) and np.allclose(held.arms["r"].wrist[:n], mo.arms["r"].wrist[0])
    still = person(seconds=6.0)
    for k in still.joints:  # nothing moves in the first and the last 1.5 s
        v = still.joints[k]
        m = int(1.5 * FPS)
        v[:m], v[-m:] = v[m], v[-m - 1]
    a, b = B.active_span(B.smooth(still))
    assert 0.8 < a < 1.6 and 4.4 < b < 5.2
    assert B.fill_gaps(np.array([[0.0] * 3, [np.nan] * 3, [2.0] * 3]), FPS)[1, 0] == pytest.approx(1.0)


def test_fit_range_shifts_before_it_shrinks():
    from roplay.factory.gesture.retarget import RANGE_MARGIN, fit_range, scale_rotations

    e = np.array([0.0, 0.3, 0.0, 0.3, 0.0])
    q, k, c = fit_range(0.2 + e, 0.2, -0.5, 0.4)  # +0.3 from 0.2 leaves [-0.5, 0.4]; the span fits: shift only
    assert k == 1.0 and c == pytest.approx(0.4 - RANGE_MARGIN - 0.5) and q.max() == pytest.approx(0.4 - RANGE_MARGIN)
    assert np.allclose(np.diff(q), np.diff(e))  # the shape is untouched
    q, k, c = fit_range(0.2 + 4 * e, 0.2, -0.5, 0.4)  # a 1.2 span in a 0.88 range: scaled about rest, then shifted
    assert k == pytest.approx(0.88 / 1.2) and q.min() >= -0.5 and q.max() <= 0.4
    q, k, c = fit_range(0.2 + 0.1 * e, 0.2, -0.5, 0.4)
    assert (k, c) == (1.0, 0.0)
    R = np.array([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])  # 90 deg about z
    assert B.angle_deg(scale_rotations(R, 0.5))[0] == pytest.approx(45.0)
    assert B.angle_deg(scale_rotations(np.repeat(R, 2, 0), np.array([0.0, 1.0])))[0] == pytest.approx(0.0, abs=1e-6)


# --- the tape ---------------------------------------------------------------------------------------------------
CAPS = T.Caps(vel=0.285, acc=0.5, link=None, cap=0.3, dt=0.01)


def keys(peak=1.0, seconds=2.0, fps=FPS):
    t = np.arange(int(seconds * fps) + 1) / fps
    return np.c_[peak * np.sin(np.pi * t / seconds) ** 2, 0.2 - 0.5 * peak * np.sin(np.pi * t / seconds) ** 2]


def test_tape_codec_round_trip():
    k = keys()
    back = T.decode(T.encode(k))
    assert back.shape == k.shape and np.abs(back - k).max() <= 0.5 * T.KNOT_RAD + 1e-12
    assert len(json.dumps(T.encode(k))) < 8 * k.size  # text, and small
    with pytest.raises(ValueError, match="outside what the tape"):
        T.encode(np.array([[4.0]]))


def test_one_time_scale_holds_the_caps_and_keeps_the_shape():
    Q = keys()
    tape = T.build_tape(["a", "b"], Q, FPS, CAPS, what_if={"fast": 1.5})
    S = T.servo_samples(tape.knots, tape.tape_hz, CAPS.dt)
    chk = T.check_caps(S, tape.knots[0], CAPS)
    assert chk["speed"] <= 1.0 and chk["acc"] <= 1.0 and chk["top_speed_rad_s"] < CAPS.cap
    v_src = np.abs(np.diff(Q, axis=0)).max() * FPS
    assert tape.time_scale >= v_src / CAPS.vel * 0.98 and tape.binding in ("speed", "acc")
    assert tape.duration_s == pytest.approx(tape.time_scale * 2.0, rel=0.03) and tape.source_s == pytest.approx(2.0)
    assert np.allclose(tape.knots[0], Q[0], atol=1e-4) and np.allclose(S[-1], Q[-1], atol=1e-4)  # rest to rest
    # the same path: the tape at robot time t is the source at t / s (not clipped, not reshaped)
    t = np.arange(1, len(S) + 1) * CAPS.dt / tape.time_scale
    want = np.interp(t, np.arange(len(Q)) / FPS, Q[:, 0])
    assert np.abs(S[:, 0] - want).max() < 0.01 and S[:, 0].max() == pytest.approx(1.0, abs=0.005)
    # the same motion filmed twice as fast needs twice the time scale; a motion already slow needs none
    fast = T.build_tape(["a", "b"], Q, 2 * FPS, CAPS)
    assert fast.time_scale == pytest.approx(2 * tape.time_scale, rel=0.05)
    slow = T.build_tape(["a", "b"], keys(peak=0.05, seconds=6.0), FPS, CAPS)
    assert slow.time_scale == 1.0 and slow.binding == "none"
    assert 1.0 < tape.info["what_if"]["fast"] < tape.time_scale
    # smaller about neutral: every excursion, and so every speed, by the share
    half = T.servo_samples(T.scaled(tape.knots, 0.5), tape.tape_hz, CAPS.dt)
    assert np.allclose(half - tape.knots[0], 0.5 * (S - tape.knots[0]), atol=1e-9)
    assert T.check_caps(half, tape.knots[0], CAPS)["speed"] == pytest.approx(0.5 * chk["speed"], rel=1e-6)


def test_fidelity_is_one_for_a_copy_and_falls_with_a_smaller_one():
    mo = B.body_motion(B.smooth(person(nod_deg=25.0)))
    held, env = B.hold_ends(mo, 0.5)
    ref = T.reference(held, env, 0)
    s = 10.0
    t = np.arange(len(env)) / held.fps * s  # the robot's clock: ten times slower
    hang = np.array([0.0, 0.0, -1.0])
    copy = {"r_arm": ref["r_arm"].copy(), "head": ref["head"].copy()}
    m = T.motion_measures(ref, copy, t, s, ["r_arm", "head"])
    assert m["r_arm"]["fidelity"] == pytest.approx(1.0) and m["head"]["fidelity"] == pytest.approx(1.0)
    assert m["r_arm"]["rhythm_corr"] == pytest.approx(1.0)
    assert m["r_arm"]["ldlj_robot"] == pytest.approx(m["r_arm"]["ldlj_person"], abs=0.05)  # jerk: time-scale free
    half = {"r_arm": hang + 0.5 * (ref["r_arm"] - hang), "head": 0.5 * ref["head"] + 3.0}  # (+3: a shifted start)
    m = T.motion_measures(ref, half, t, s, ["r_arm", "head"])
    assert m["r_arm"]["fidelity"] == pytest.approx(0.75, abs=0.01) and m["head"]["fidelity"] == pytest.approx(0.75, abs=0.01)


# --- the spec and the pipeline ----------------------------------------------------------------------------------
def spec(**kw):
    d = {"task_id": "wave", "request": "wave", "items": [], "success_check": "replayed clean", "route": "gesture",
         "route_reason": "non-contact"}
    return TaskSpec.model_validate({**d, **kw})


def test_gesture_route_has_no_items_and_real_stages():
    assert spec().items == []
    with pytest.raises(ValueError, match="names at least one item"):
        spec(route="planner")
    g = PIPELINES["gesture"]
    assert g["evidence"].endswith("gesture.stages:PoseEvidence") and g["gate"].endswith("gesture.gate:GestureGate")
    assert g["register"] == PIPELINES["planner"]["register"]  # the planner route's register stage, reused
    assert g["student"].endswith("GestureSkillStage") and g["teacher"].endswith("RetargetTeacher")


def test_evidence_stage_refuses_what_it_cannot_use(tmp_path):
    job = create_job(spec(), root=tmp_path, job_id="none")
    st = Runner(job).run()
    assert st["state"] == "failed" and st["stopped_at"] == "evidence" and "no pose source" in st["reason"]
    tr = person()
    tr.licence = ""
    job = create_job(spec(stage_options={"evidence": {"source": {"kind": "track", "path": str(save_track(tr, tmp_path / "nl.npz"))}}}),
                     root=tmp_path, job_id="nolicence")
    assert "no licence" in Runner(job).run()["reason"]
    still = save_track(person(raise_arm=False), tmp_path / "still.npz")
    job = create_job(spec(stage_options={"evidence": {"source": {"kind": "track", "path": str(still)}}}), root=tmp_path, job_id="still")
    assert "nothing in the clip moves" in Runner(job).run()["reason"]


def test_speed_classes_come_from_the_profile_and_the_vendors_urdf():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import speeds
    from roplay.sim.g2_model import G2_SRC

    P = load_profile("agibot_g2_omnipicker")
    J = list(P.arms["right"].joints) + list(P.groups["head"])
    near, _ = speeds.caps(P, "near", J)
    assert near.cap == P.control.max_joint_vel_rad_s and near.acc == P.speed_classes.near_accel_rad_s2
    tr, where = speeds.caps(P, "transit", J)
    assert tr.cap == P.speed_classes.transit.vel_rad_s and tr.acc == P.speed_classes.transit.accel_rad_s2
    assert tr.link < P.speed_caps.operator_link_speed_m_s and "operator_link_speed_m_s" in where["link"]
    with pytest.raises(ValueError, match="unknown speed class"):
        speeds.caps(P, "ludicrous", J)
    twin = speeds.twin_profile(P, tr, "transit")
    assert twin.control.max_joint_vel_rad_s == tr.cap and twin.control.twin_vel_override  # marked: a twin's only
    assert P.control.max_joint_vel_rad_s == 0.3 and speeds.twin_profile(P, near, "near") is P  # the file's caps stand
    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    v, _ = speeds.caps(P, "vendor", J)
    rated = speeds.vendor_joint_speeds()
    assert v.acc is None and v.link is None and len(v.vel) == len(J) and v.cap == max(rated[j] for j in J)
    assert all(rated[j] > P.speed_classes.transit.vel_rad_s for j in J)


# --- round 3: phases, parameters, one clock per phase, the hand's frame ------------------------------------------
PHASE_FPS = 120.0


def waving(cycles=6, period=0.4, lead=0.6, amp=0.3, fps=PHASE_FPS):
    """Two joints: the arm rises (lead), the wrist swings `cycles` times about a raised pose, the arm comes down."""
    t_lead = np.arange(int(lead * fps)) / fps
    t_cyc = np.arange(int(cycles * period * fps)) / fps
    up = 1.0 - np.cos(np.pi * t_lead / lead)  # 0 -> 2, at rest at both ends
    arm = np.concatenate([up, np.full(len(t_cyc), 2.0), up[::-1]])
    wrist = np.concatenate([np.zeros(len(t_lead)), amp * np.sin(2 * np.pi * t_cyc / period), np.zeros(len(t_lead))])
    return np.c_[arm, wrist]


def test_phases_find_the_cycles_and_a_single_stroke_has_none():
    from roplay.factory.gesture.phases import Phases, find_phases

    Q = waving()
    ph = find_phases(Q, PHASE_FPS)
    assert ph.periodic and ph.period_s == pytest.approx(0.4, abs=0.02) and 4 <= ph.cycles <= 6, ph.why
    lead_end = int(0.6 * PHASE_FPS)
    assert lead_end - 0.5 * 0.4 * PHASE_FPS <= ph.bounds[0] <= lead_end + 0.4 * PHASE_FPS  # the cycles start after the raise
    assert np.diff(ph.bounds).mean() == pytest.approx(0.4 * PHASE_FPS, rel=0.05)
    assert Phases.from_json(ph.to_json()).bounds == ph.bounds
    one = find_phases(np.c_[np.sin(np.linspace(0, np.pi, 300)) ** 2], PHASE_FPS)  # one dip and back: a nod
    assert not one.periodic and one.cycles == 0 and ("one stroke" in one.why or "no rhythm" in one.why)


def test_parameters_are_declared_in_the_consoles_shape_and_checked():
    from roplay.factory.gesture import modular as M

    decl = {"cycles": M.spec(1, 6, 2, 1, "cycles", "how many"), "amplitude": M.spec(0.35, 1.0, 0.5, 0.05, "x", "size")}
    assert all(tuple(d) == M.PARAM_FIELDS for d in decl.values())  # {min, max, default, step, unit, doc}: the contract
    assert M.validate(decl, None) == {"cycles": 2.0, "amplitude": 0.5}
    assert M.validate(decl, {"cycles": 4, "amplitude": "0.75"}) == {"cycles": 4.0, "amplitude": 0.75}
    for bad, why in (({"speed": 2}, "unknown parameter"), ({"cycles": 7}, "outside"), ({"cycles": 2.5}, "step"),
                     ({"amplitude": 0.33}, "outside"), ({"amplitude": "big"}, "not a number")):
        with pytest.raises(M.ParamError, match=why):
            M.validate(decl, bad)


def test_fewer_smaller_cycles_each_phase_on_its_own_clock():
    from roplay.factory.gesture import modular as M
    from roplay.factory.gesture.phases import find_phases

    Q = waving()
    ph = find_phases(Q, PHASE_FPS)
    holds = (0, len(Q) - 1)
    full = M.compose(Q, PHASE_FPS, ph, holds, {"cycles": ph.cycles, "amplitude": 1.0})
    two = M.compose(Q, PHASE_FPS, ph, holds, {"cycles": 2, "amplitude": 1.0})
    period = int(round(ph.period_s * PHASE_FPS))
    assert len(full.Q) - len(two.Q) == ph.bounds[-1] - ph.bounds[2] and abs(len(full.Q) - len(two.Q) - (ph.cycles - 2) * period) <= 3
    assert [g.kind for g in two.segments] == ["lead_in", "cycles", "lead_out"] and two.segments[1].even
    assert np.all(np.diff(two.src_t) > 0)  # the person's clock only jumps forward (over the cycles left out)
    half = M.compose(Q, PHASE_FPS, ph, holds, {"cycles": 2, "amplitude": 0.5})
    mid = slice(two.segments[1].a + period, two.segments[1].b - period)
    assert np.ptp(half.Q[mid, 1]) == pytest.approx(0.5 * np.ptp(two.Q[mid, 1]), rel=0.1)  # the swing halves ...
    assert np.abs(half.Q[mid, 0] - two.Q[mid, 0]).max() < 0.02  # ... the raised arm does not
    assert np.allclose(half.Q[[0, -1]], two.Q[[0, -1]])
    caps = T.Caps(vel=1.4, acc=2.0, link=None, cap=1.5, dt=0.01)
    t_full, _ = M.tape_for(["arm", "wrist"], Q, PHASE_FPS, ph, holds, {"cycles": ph.cycles, "amplitude": 1.0}, caps)
    t_two, _ = M.tape_for(["arm", "wrist"], Q, PHASE_FPS, ph, holds, {"cycles": 2, "amplitude": 0.5}, caps)
    for tape in (t_full, t_two):
        chk = T.check_caps(T.servo_samples(tape.knots, tape.tape_hz, caps.dt), tape.knots[0], caps)
        assert chk["speed"] <= 1.0 and chk["acc"] <= 1.0
    assert t_two.duration_s < 0.6 * t_full.duration_s
    seg = {g["kind"]: g for g in t_two.info["segments"]}
    assert seg["lead_in"]["slowness"] < seg["cycles"]["slowness"]  # the raise is not slowed for the swing
    # a tempo asked for is a floor on the cycles' slowness; the clock says which moment of the person each knot shows
    slow, _ = M.tape_for(["arm", "wrist"], Q, PHASE_FPS, ph, holds, {"cycles": 2, "amplitude": 0.5, "tempo": 0.05}, caps)
    assert {g["kind"]: g for g in slow.info["segments"]}["cycles"]["slowness"] >= 20.0 - 1e-6
    assert slow.clock is not None and slow.source_time(0.0) == pytest.approx(0.0) and np.all(np.diff(slow.clock) >= 0)
    from roplay.factory.gesture.skill import CLOCK_UNIT_S

    jumpy = np.array([[0.0], [0.1], [6.0], [6.05]])  # (two knots either side of six cycles left out)
    assert np.allclose(T.decode(T.encode(jumpy, CLOCK_UNIT_S)), jumpy, atol=CLOCK_UNIT_S)


def test_a_pause_stays_a_pause_on_a_local_clock():
    T_ = int(3 * PHASE_FPS)
    t = np.arange(T_) / PHASE_FPS
    q = np.where(t < 1, 1 - np.cos(np.pi * t), np.where(t < 2, 2.0, 1 + np.cos(np.pi * (t - 2))))  # up, hold 1 s, down
    caps = T.Caps(vel=1.0, acc=2.0, link=None, cap=1.5, dt=0.01)
    tape = T.build_warped_tape(["j"], q[:, None], PHASE_FPS, caps, [T.Segment(0, T_ - 1, "gesture")])
    S = T.servo_samples(tape.knots, tape.tape_hz, caps.dt)
    assert T.check_caps(S, tape.knots[0], caps)["acc"] <= 1.0
    held = np.flatnonzero(np.abs(S[:, 0] - 2.0) < 1e-3) * caps.dt
    assert held.max() - held.min() < 1.5  # the 1 s hold is not stretched like the moves (each slowed ~2x)
    even = T.build_warped_tape(["j"], q[:, None], PHASE_FPS, caps, [T.Segment(0, T_ - 1, "gesture", even=True)])
    assert even.duration_s > tape.duration_s


def test_the_hand_is_kept_as_a_change_from_the_relaxed_hand():
    fore = np.tile([0.0, 0.0, -1.0], (3, 1))  # the forearm hangs
    bend = np.radians(30.0)
    h = np.array([[np.sin(bend), 0.0, -np.cos(bend)]] * 2 + [[np.sin(bend + 0.35), 0.0, -np.cos(bend + 0.35)]])
    palm = np.tile([0.0, 1.0, 0.0], (3, 1))
    h2, p2, taken = B.straighten_at_rest(h, palm, fore, 0, rest_weight=0.0)
    assert taken == pytest.approx(30.0, abs=0.1) and np.allclose(h2[0], [0, 0, -1], atol=1e-6)  # relaxed = straight
    assert np.degrees(np.arccos(h2[2] @ [0, 0, -1])) == pytest.approx(np.degrees(0.35), abs=0.1)  # the bend beyond stays
    assert np.allclose(p2, palm, atol=1e-6)  # (a bend about the palm's own axis leaves it)
    same = B.straighten_at_rest(h, palm, fore, 0, rest_weight=0.9)  # the arm not hanging at rest: nothing taken out
    assert same[2] is None and np.allclose(same[0], h)


def test_hand_frames_and_twin_ceilings_are_data():
    from types import SimpleNamespace

    from roplay.factory.gesture import speeds
    from roplay.factory.gesture.retarget import HAND_FRAMES, hand_frame

    hf = hand_frame(SimpleNamespace(embodiment_id="agibot_g2_omnipicker"))
    assert hf is not None and hf.palm_axis == "closing" and hf.faces == 2 and HAND_FRAMES.is_file()
    assert hand_frame(SimpleNamespace(embodiment_id="no_such_robot")) is None
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><joint name='a' damping='100' actuatorfrcrange='-10 10'/><geom size='0.1'/><body>"
        "<joint name='b'/><geom size='0.1'/></body></body></worldbody><actuator><position name='drive_a' joint='a' "
        "kp='100'/><position name='b' joint='b' kp='100'/></actuator></mujoco>")
    lim = speeds.track_limits(m, ["a", "b"])
    assert lim == {"a": pytest.approx(speeds.TRACK_SHARE * 10 / 100)}  # a damper eats the force; b has no ceiling
    # (12-12: a damper the twin feeds the commanded velocity -- a position servo of the joint's own name, as the G2
    # twin's torso and head have, roplay.sim.g2_model.DamperFeedforward -- no longer brakes its joint: no ceiling)
    fed = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><joint name='a' damping='100'/><geom size='0.1'/></body></worldbody><actuator>"
        "<position name='a' joint='a' kp='100' forcelimited='true' forcerange='-10 10'/></actuator></mujoco>")
    assert speeds.track_limits(fed, ["a"]) == {}
    caps = speeds.with_track_limits(T.Caps(vel=1.0, acc=2.0, link=None, cap=1.5, dt=0.01), ["a", "b"], lim)
    assert np.allclose(caps.vel, [lim["a"], 1.0])


# --- 12-12: the span played (the main phase only) and a part of a tape played from rest -------------------------
WAVE_JOINTS = ["idx61_arm_r_joint1", "idx62_arm_r_joint2"]  # (real joint names: the skill reads the profile's groups)


def _waving_manifest(span):
    from roplay.factory.gesture import modular as M
    from roplay.factory.gesture.phases import find_phases
    from roplay.factory.gesture.skill import gesture_manifest, motion_record

    Q = waving()
    ph = find_phases(Q, PHASE_FPS)
    holds = (0, len(Q) - 1)
    values = {"cycles": 2.0, "amplitude": 1.0, "tempo": 1.0}
    caps = T.Caps(vel=0.285, acc=0.5, link=None, cap=0.3, dt=0.01)
    tape, _ = M.tape_for(WAVE_JOINTS, Q, PHASE_FPS, ph, holds, values, caps)
    core = M.core_knots(tape, holds[0] / PHASE_FPS, holds[1] / PHASE_FPS)
    m = gesture_manifest("waving", tape, summary="Wave (test).", parts=["r_arm"], neutral=dict(zip(WAVE_JOINTS, Q[0])),
                         core=core, values=values, motion=motion_record(Q, PHASE_FPS, ph, holds), span=span)
    return m, tape, ph


def test_the_main_phase_is_the_cycles_played_without_the_persons_raise_and_lowering():
    from roplay.factory.gesture import modular as M
    from roplay.factory.gesture.phases import find_phases
    from roplay.factory.gesture.skill import SPAN_CLIP, SPAN_MAIN, GestureParams, GestureSkill

    Q = waving()
    ph = find_phases(Q, PHASE_FPS)
    holds = (0, len(Q) - 1)
    a, b = M.main_times(ph, holds, {"cycles": 2}, PHASE_FPS)
    assert (a, b) == (ph.bounds[0] / PHASE_FPS, ph.bounds[2] / PHASE_FPS)  # from the first turning point, two cycles
    assert M.main_times(ph, (ph.bounds[0] + 5, holds[1]), {"cycles": 2}, PHASE_FPS)[0] == (ph.bounds[0] + 5) / PHASE_FPS
    nod = find_phases(np.c_[np.sin(np.linspace(0, np.pi, 300)) ** 2], PHASE_FPS)
    assert M.main_times(nod, (20, 280), {}, PHASE_FPS) == (20 / PHASE_FPS, 280 / PHASE_FPS)  # one stroke: between the holds
    main, tape, _ = _waving_manifest(SPAN_MAIN)
    clip, _, _ = _waving_manifest(SPAN_CLIP)
    k_main, k_clip = GestureSkill(main).core, GestureSkill(clip).core
    assert k_clip == tuple(GestureParams.model_validate(clip.params).core)  # span clip: `core`, as before spans
    arm = tape.knots[:, 0]
    assert arm[k_clip[0]] < 0.1 and arm[k_clip[1]] < 0.1  # the clip: the person raises the arm and lowers it again
    # the main phase: the cycles only (from the first turning point, which may come a little before the raise ends)
    assert arm[k_main[0]] > 0.9 * 2.0 and arm[k_main[1]] > 0.9 * 2.0
    assert np.ptp(tape.knots[k_main[0]:k_main[1] + 1, 1]) > 0.5  # (and the wrist swings in it)
    # a manifest made before spans plays its clip
    old = {k: v for k, v in main.params.items() if k != "span"}
    assert GestureParams.model_validate(old).span == SPAN_CLIP


def test_a_part_of_a_tape_plays_from_rest_to_rest_along_the_tapes_own_path():
    from roplay.factory.gesture.skill import SPAN_MAIN, GestureSkill

    m, tape, _ = _waving_manifest(SPAN_MAIN)
    K, hz = tape.knots, tape.tape_hz
    same, t0 = T.ease_part(K, hz, 0, len(K) - 1)  # the whole tape is at rest at its ends: as it is
    assert np.array_equal(same, K) and t0 == 0.0
    a, b = GestureSkill(m).core
    part, t0 = T.ease_part(K, hz, a, b)
    assert np.allclose(part[[0, -1]], K[[a, b]], atol=1e-9)
    dt = 1.0 / (hz * T.FINE)
    S = T.servo_samples(part, hz, dt)
    whole = T.servo_samples(K, hz, dt)
    peak = np.abs(np.diff(whole, n=2, axis=0)).max() / dt ** 2
    assert np.abs(np.diff(S, n=2, axis=0)).max() / dt ** 2 <= peak * T.S_BUMP  # no sharper than the tape itself
    cut = T.servo_samples(K[a:b + 1], hz, dt)  # (cut and clamped instead: a moving joint stopped within a knot)
    assert np.abs(np.diff(cut, n=2, axis=0)).max() / dt ** 2 > 2 * peak
    # in its middle it is the tape, on the tape's clock from t0
    sp = T._spline(K, np.arange(len(K)) / hz)
    k = len(part) // 2
    assert np.allclose(part[k], sp(t0 + k / hz), atol=1e-6)
    assert np.abs(np.diff(part[:2], axis=0)).max() < np.abs(np.diff(K[a:a + 2], axis=0)).max()  # it starts slower


def test_fidelity_of_a_main_phase_is_of_its_shape_at_the_size_played():
    from roplay.factory.gesture.phases import find_phases

    fps, n = PHASE_FPS, 600
    t = np.arange(n) / fps
    turn = np.c_[np.zeros(n), np.zeros(n), 30.0 * np.sin(2 * np.pi * t / 0.5)]  # a head shaken +-30 deg (rot. vec.)
    ref = {"fps": np.array(fps), "env": np.ones(n), "rest": np.array(n - 1), "head": turn}  # (its rest after the clip)
    tau = t[60:300]  # the main phase: the rest moment is not in it
    half = {"head": 0.5 * turn[60:300]}
    ph = find_phases(turn, fps)
    from roplay.factory.gesture import modular as M

    small = M.at_amplitude(turn, ph, 0.5)
    assert np.ptp(small[120:480, 2]) == pytest.approx(0.5 * np.ptp(turn[120:480, 2]), rel=0.1)
    asked = {**ref, "head": small}
    got = T.motion_measures(asked, half, tau, 1.0, ["head"], tau=tau, person=ref)["head"]["fidelity"]
    assert got > 0.9  # the half-size shake is the shape asked for
    full = T.motion_measures(ref, half, tau, 1.0, ["head"], tau=tau)["head"]["fidelity"]
    assert full < got  # (against the person's full size it is a loss)
    still = {**ref, "head": 0.1 * turn}  # +-3 deg: a still person's sway
    assert T.motion_measures(still, {"head": 0.1 * turn[60:300]}, tau, 1.0, ["head"], tau=tau)["head"]["fidelity"] is None


# --- the twin (slow) --------------------------------------------------------------------------------------------
def _twin_or_skip():
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")


@pytest.mark.slow
def test_robot_chains_split_a_rotation_over_the_robots_own_joints():
    _twin_or_skip()
    from scipy.spatial.transform import Rotation

    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.retarget import RobotBody

    r = W.build("open")
    neutral = W.neutral_pose()
    body = RobotBody(r.profile, r.m, np.array(r.d.qpos))
    assert set(body.arms) == {"l", "r"} and body.arms["r"].upper_m == pytest.approx(body.arms["l"].upper_m, abs=1e-3)
    assert 0.5 < body.arms["r"].length_m < 0.7
    body.set(neutral)
    for joints, rot in ((body.torso_joints, lambda: body.rot(body.chest)), (body.head_joints, body.head_in_chest)):
        back = body.chain_track(rot()[None], joints, neutral)  # the neutral pose decomposes to itself
        assert all(back[j][0] == pytest.approx(neutral[j], abs=1e-6) for j in back)
    # 10 deg more lean (the torso's first axis) and a 20 deg turn of the waist (its last) land on the last pitch
    # joint and the waist joint, and the chest ends where it was asked to
    want = (Rotation.from_euler("y", 10, degrees=True).as_matrix() @ body.rot(body.chest)
            @ Rotation.from_euler("z", 20, degrees=True).as_matrix())
    q = body.chain_track(want[None], body.torso_joints, neutral)
    body.set({j: float(v[0]) for j, v in q.items()})
    assert np.allclose(body.rot(body.chest), want, atol=1e-6)
    moved = {j for j, v in q.items() if abs(float(v[0]) - neutral[j]) > 1e-6}
    assert moved == {body.torso_joints[2], body.torso_joints[4]}


def _job(tmp_path, name, clip, **teacher):
    opts = {"evidence": {"source": {"kind": "track", "path": str(clip)}}, "register": {"registry": str(tmp_path / "skills")}}
    if teacher:
        opts["teacher"] = teacher
    job = create_job(spec(task_id=name, stage_options=opts), root=tmp_path / "jobs", job_id=name)
    return job, Runner(job).run()


@pytest.mark.slow
def test_a_gesture_job_runs_to_a_registered_skill(tmp_path):
    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import ENTRY, GestureParams
    from roplay.skills.registry import SkillRegistry

    clip = save_track(person(seconds=3.0, nod_deg=20.0, sideways=True), tmp_path / "clip.npz")
    job, st = _job(tmp_path, "test_nod", clip, parts=["head"])  # (the clip's head alone: a part can be taken by itself)
    assert st["state"] == "done", st["reason"]
    assert st["stubs"] == ["intake"]
    gate = job.result("gate").outputs
    rep = json.loads((job.stage_dir("gate") / "report.json").read_text())
    assert all(c["ok"] and c["safe"] and not c["contacts"] and c["clearance_violations"] == 0 for c in rep["cases"])
    assert {c["world"] for c in rep["cases"]} == set(W.DEFAULT_WORLDS)
    gen = [c for c in rep["cases"] if c["part"] == "generation"]
    # generation: the empty scene, from every start pose, twice in a row and at the declared parameters' largest
    # corner; it alone decides registration
    assert {c["start"] for c in gen} == {"reference", "turned", "ready", "lowered", "raised", "twice", "largest"}
    assert all(c["world"] == "open" and c["scale"] == 1.0 for c in gen)
    assert all(c["scale"] == 1.0 for cs in gate["adaptation"].values() for c in cs)  # a nod fits anywhere, boxed in too
    assert gate["fidelity"]["head"] >= rep["bars"]["min_fidelity"] and set(gate["starts"]) == {c["start"] for c in gen}
    reg = SkillRegistry.load(tmp_path / "skills")
    m = reg.manifest("test_nod")
    p = GestureParams.model_validate(m.params)
    assert m.entry == ENTRY and m.kind == "scripted" and p.parts == ["head"] and len(p.joints) == 3
    ver = m.verified_embodiments["agibot_g2_omnipicker"]
    assert ver.real == [] and ver.real_ok is False and [x.n for x in ver.twin_eval] == [len(gen), len(rep["cases"]) - len(gen)]
    assert "adaptation" in ver.twin_eval[1].scope and "blocked" in ver.twin_eval[1].by_category  # where it fits: in the manifest
    assert p.time_scale > 1.0 and p.duration_s == pytest.approx(p.time_scale * p.source_s, rel=0.05)
    assert not reg.tool_specs()["test_nod"].args  # the decider calls it with no arguments
    # by name, as a caller would: no scene -> refused; a real robot -> not started; from a turned head it nods
    # there (the head's part is a change from where it is) and ends where it began
    r = W.build("table", "turned")
    began = r.commanded_positions(p.joints)
    assert reg.run("test_nod", r).status == "refused"
    rc = reg.run("test_nod", r, scene=W.table_meas("table"), real=True, rehearsal={"ok": True})
    assert rc.status == "failed" and "real_ok" in rc.say and rc.data["monitor"]["ticks"] == 0
    rc = reg.run("test_nod", r, scene=W.table_meas("table"))
    assert rc.status == "done" and rc.data["scale"] == 1.0 and rc.data["form"] == "from here"
    assert rc.data["monitor"]["refused"] is None and rc.data["monitor"]["top_speed_rad_s"] <= 0.3
    assert r.commanded_positions(p.joints) == pytest.approx(began, abs=2e-3)
    assert began[0] != pytest.approx(p.neutral[p.joints[0]], abs=0.1)  # (it never went to the reference pose)
    # `end: stay` leaves the head where the clip ends; a tape timed for a faster class is refused whole here
    rc = reg.run("test_nod", r, {}, {"end": "stay"}, scene=W.table_meas("table"))
    assert rc.status == "done" and rc.data["lead_out_s"] == 0.0
    fast = m.model_copy(update={"name": "fast_nod", "commands": m.commands.model_copy(update={"max_joint_vel_rad_s": 1.5}),
                                "params": {**m.params, "speed": {"class": "transit", "joint_speed_rad_s": 1.2}}})
    reg.register(fast)
    rc = reg.run("fast_nod", r, scene=W.table_meas("table"))
    assert rc.status == "refused" and "1.5 rad/s" in rc.say and "0.3" in rc.say
    # the console's contract: parameters declared as data; values as the `params` argument, checked before moving
    assert set(p.params) >= {"amplitude", "tempo"} and all(tuple(d) == ("min", "max", "default", "step", "unit", "doc")
                                                            for d in p.params.values())
    assert p.values == {k: d["default"] for k, d in p.params.items()} and p.motion and p.clock
    small = {"amplitude": p.params["amplitude"]["min"]}
    rc = reg.run("test_nod", r, {}, {"params": json.dumps(small)}, scene=W.table_meas("table"))
    assert rc.status == "done" and rc.data["params"]["amplitude"] == small["amplitude"] and not rc.data["timed"]["stored"]
    assert rc.data["monitor"]["top_speed_rad_s"] <= 0.3
    rc = reg.run("test_nod", r, {}, {"params": json.dumps({"amplitude": 7})}, scene=W.table_meas("table"))
    assert rc.status == "failed" and "parameters not accepted" in rc.say and rc.data["monitor"]["ticks"] == 0


@pytest.mark.slow
def test_a_gesture_fits_itself_to_the_space_or_says_why_not(tmp_path):
    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.planner.stages import read_manifest
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.tabletop import BoxMeas
    from roplay.skills.registry import SkillRegistry

    clip = save_track(person(seconds=3.0, sideways=True), tmp_path / "clip.npz")
    job, st = _job(tmp_path, "test_raise", clip)
    assert job.result("student").verdict == "pass", st["reason"]  # (whatever the gate says of it at the table)
    rep = json.loads((job.stage_dir("gate") / "report.json").read_text())
    assert all(c["safe"] and not c["contacts"] and c["clearance_violations"] == 0 for c in rep["cases"])  # never a contact
    blocked = [c for c in rep["cases"] if c["world"] == "blocked"]
    assert blocked and all(c["refused"] and c["ticks"] == 0 for c in blocked)  # boxed in: the right answer is no
    assert all(c["scale"] == 1.0 for c in rep["cases"] if c["world"] == "open")
    m = read_manifest(job.stage_dir("student") / "manifest.yaml")
    p = GestureParams.model_validate(m.params)
    reg = SkillRegistry()
    reg.register(m)
    scales = []
    from roplay.embodiment.profile import load_profile

    profile = load_profile("agibot_g2_omnipicker")
    outer = min(a[2] for a in W._arm_boxes())  # the right arm's outer side at the reference pose (its geoms' bounds)
    for dy in (0.45, 0.25, 0.08):  # a wall beside the right arm, nearer each time
        meas = W.table_meas("open")
        meas = meas.model_copy(update={"obstacles": [BoxMeas(name="wall", x=0.3, y=outer - dy - 0.05, z=1.0, size=(1.2, 0.1, 2.0))]})
        r = W.twin(meas, W.start_joints(W.REFERENCE, profile))
        watch = ClearanceGate(r).attach()  # every physics step of the run, by the rehearsal gate's own gaps
        rc = reg.run("test_raise", r, scene=meas)
        assert not watch.hits and watch.report()["ok"] and not r.faults, (dy, watch.why())
        if rc.status == "done":
            scales.append(rc.data["scale"])
            assert p.min_scale <= rc.data["scale"] <= 1.0 and rc.data["monitor"]["refused"] is None
        else:  # no room even for its smallest size: it says what is in the way, and nothing moved
            scales.append(0.0)
            assert rc.stage == "fit" and "wall" in rc.say and rc.data["monitor"]["ticks"] == 0
    assert scales == sorted(scales, reverse=True) and scales[-1] < scales[0]  # the nearer the wall, the smaller
    # one arm: which arm is a parameter; the other one plays the mirror image (the left arm moves, the right not)
    assert p.params["side"]["max"] == 1 and set(p.motion["mirror"]) == set(p.joints)
    r = W.twin(W.table_meas("open"), W.start_joints(W.REFERENCE, profile))
    left = list(profile.arms["left"].joints)
    right0 = r.commanded_positions(list(profile.arms["right"].joints))
    sent = []
    rc = reg.run("test_raise", r, {}, {"params": json.dumps({"side": 1})}, scene=W.table_meas("open"),
                 watches=[lambda names, q: sent.append(set(names))])
    assert rc.status == "done" and rc.data["parts"] == ["l_arm"] and rc.data["monitor"]["refused"] is None, rc.say
    assert all(n <= set(left) for n in sent) and r.commanded_positions(list(profile.arms["right"].joints)) == right0


@pytest.mark.slow
def test_dance_fixes_torso_only_for_what_it_moves_rows_that_touch_and_ways_that_end_where_the_clip_starts(monkeypatch):
    """Three general fixes met on a dance (12-11): the torso is made smaller only for a pair its rotation moves
    apart (two arms crossed at the wrists ride the chest together); the rows where the gate's measure finds a pair
    too close (where the joint low-pass is undone); a way in that ends exactly on the clip's first pose (a joint
    within START_TOL_RAD of it used to be left a few mrad off: one tick over the cap)."""
    _twin_or_skip()
    from roplay.factory.gesture import retarget as RT
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import START_TOL_RAD, GestureSkill
    from roplay.robot.speed_cap import current_cap

    neutral = W.neutral_pose()
    rt = RT.Retargeter(W.build("open"), neutral)
    assert not RT.torso_moves(rt, "arm_r_link7|gripper_l_outer_link4")  # both on the chest
    assert RT.torso_moves(rt, "arm_r_link7|table_work")  # the chest against the world
    # a forward lean at the demo table: the parked hands ride into it from some row on, and stay there
    r = W.build("table")
    lean = "idx03_body_joint3"
    Q = np.array([[neutral[lean] + a] for a in np.linspace(0.0, 0.6, 13)])
    rows = RT.violating_rows(r, [lean], Q, neutral)
    assert rows and rows == list(range(rows[0], len(Q))) and 0 not in rows
    assert RT.violating_rows(r, [lean], Q[:1].repeat(3, axis=0), neutral) == []
    # a way in by groups (the straight line refused) still ends on b, the near joint moved under the cap too
    twin = W.build("open")
    sk = GestureSkill.__new__(GestureSkill)
    sk.names = ["idx11_head_joint1", "idx21_arm_l_joint1", "idx61_arm_r_joint1"]
    a = np.array([neutral[j] for j in sk.names])
    b = a + np.array([0.5 * START_TOL_RAD, 0.2, -0.2])
    sk.knots = (a - 0.1)[None]  # (the tape's reference pose: the arms' via)
    real = RT.clearance_walk
    # (the straight line and the way through the arms' reference pose, 2 and 3 rows, refused; by groups 4 rows)
    monkeypatch.setattr(RT, "clearance_walk", lambda robot, names, P, **kw: (
        {"ok": False, "violations": [{"pair": "x|y", "dist_m": 0.0, "need_m": 0.01}]} if len(P) <= 3
        else real(robot, names, P, **kw)))
    Qw, how = sk.way(twin, a, b)
    assert how["way"].startswith("one group after the other") and np.allclose(Qw[-1], b, atol=1e-9)
    dt = 1.0 / twin.profile.control.joint_servo_rate_hz
    assert np.abs(np.diff(np.vstack([a, Qw]), axis=0)).max() / dt <= current_cap(twin) + 1e-9
