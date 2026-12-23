"""Character controller M1 (docs/research/character_controller_plan_1212.md §3): phased clips, rehearsed pieces with a
run-time chainer, holds until a voice event, vendor clips at their own timing.

- the cut (roplay.factory.gesture.clip_phases): a synthetic clip and the real vendor clips (stable cut points);
- the chainer (roplay.runtime.g2.chain) refuses pieces that do not join;
- a hold of any length keeps every per-tick check (the stubbed RealG2 of tests/test_real_g2.py);
- `thinking` holds until the speaking flag clears, never past max_hold_s;
- phase-less clips play as before;
- every piece of the five session gestures passes check_rehearsal in the twin (open scene).
"""

import os
import time
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.test_gesture_player import HEAD, R_ARM, HeadArm, _cfg, _manifest, _plan, rig  # noqa: F401
from tests.test_real_g2 import _joints, g2  # noqa: F401

from roplay.factory.gesture import clip_phases as C
from roplay.runtime.g2 import chain as CH
from roplay.runtime.g2 import gesture_player as GP

VENDOR = Path(os.path.expanduser("~/roplay_data/gestures/registry_vendor_full"))
FACTORY = Path(os.path.expanduser("~/roplay_data/gestures/registry_modular_core_envelope"))
needs_vendor = pytest.mark.skipif(not VENDOR.is_dir(), reason="the vendor clips are not on this machine")
HZ = 20.0


def _bell(n):
    s = np.linspace(0.0, 1.0, n)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5  # min-jerk 0 -> 1


def _raise_wave_lower(cycles=3):
    """A two-joint clip: a min-jerk raise of 1.5 rad, `cycles` swings of +-0.15 rad at the top, a min-jerk lower."""
    up = 1.5 * _bell(30)
    swing = 1.5 + 0.15 * np.sin(np.linspace(0, 2 * np.pi * cycles, 12 * cycles + 1))[1:]
    down = 1.5 * (1 - _bell(40))[1:]
    a = np.concatenate([up, swing, down])
    b = 0.3 * np.sin(np.linspace(0, np.pi, len(a)))  # a slow second joint (secondary motion)
    return np.stack([a, b], axis=1), len(up) - 1, len(up) + len(swing) - 1


# --- the cut ------------------------------------------------------------------------------------------------------------
def test_a_synthetic_raise_wave_lower_is_cut_at_the_top_turning_points():
    K, top_in, top_out = _raise_wave_lower()
    cut = C.cut_phases(K, HZ)
    assert cut.source == C.AUTO and not cut.stroke_only
    # the stroke starts at a speed minimum near the top of the raise and ends before the lower starts
    assert abs(cut.ready - top_in) <= 4 and abs(cut.relax - top_out) <= 4
    d = C.excursion(K)
    assert d[cut.ready] >= C.REACH_RATIO * d.max() and d[cut.relax] >= C.REACH_RATIO * d.max()
    assert cut.ready <= cut.stroke_peak <= cut.relax
    assert C.cut_phases(K, HZ) == cut  # stable


def test_a_clip_that_comes_back_to_its_stance_is_one_stroke():
    t = np.linspace(0, 3 * 2 * np.pi, 97)
    K = np.stack([0.2 * np.sin(t / 2) ** 2, np.zeros_like(t)], axis=1)  # three dips from the stance (a nod)
    assert C.cut_phases(K, HZ).stroke_only


def test_a_manifests_own_phases_then_the_configs_cut_win_over_the_motions():
    p = types.SimpleNamespace(knots={"shape": [50, 2]}, tape_hz=HZ, phases={"ready": 5, "relax": 40}, origin={})
    assert C.phases_of("x", p, {}) == C.PhaseCut(5, 5, 40, 49, C.MANIFEST)
    p.phases = {}
    got = C.phases_of("x", p, {"cuts": {"x": {"ready": 3, "stroke_peak": 9, "relax": 30}}})
    assert (got.ready, got.stroke_peak, got.relax, got.source) == (3, 9, 30, C.OVERRIDE)
    assert C.phases_of("x", p, {}).source == C.NONE  # a factory clip not listed: one stroke, as before M1
    with pytest.raises(ValueError):
        C.PhaseCut(30, 30, 10, 49).checked()


# The cut points of the vendor clips (configs/gestures/character.yaml documents them); found in the motion
VENDOR_CUTS = {"vendor_wave_one_hand": (30, 30, 41, 84), "vendor_nod": (0, 0, 96, 96),
               "vendor_thinking": (33, 68, 84, 132), "vendor_bow_v2": (37, 45, 52, 104),
               "vendor_bow_v1": (27, 69, 74, 125), "vendor_wave_two_hand": (38, 39, 82, 122)}


@needs_vendor
@pytest.mark.parametrize("name", sorted(VENDOR_CUTS))
def test_the_vendor_clips_cut_points_are_stable(name):
    from roplay.factory.gesture.skill import GestureParams

    p = GestureParams.model_validate(yaml.safe_load((VENDOR / f"{name}.yaml").read_text())["params"])
    assert C.is_recorded(p)
    cut = C.phases_of(name, p, {})
    assert (cut.ready, cut.stroke_peak, cut.relax, cut.last) == VENDOR_CUTS[name] and cut.source == C.AUTO


# --- the chainer --------------------------------------------------------------------------------------------------------
def _piece(names, rows, start, dt=0.01, stage="gesture:play:"):
    return {"names": list(names), "dt": dt, "q": [list(map(float, r)) for r in rows], "stages": [[0, stage]],
            "start": dict(start)}


def _profile():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    return load_profile(PROFILE)


def test_the_chainer_joins_pieces_that_meet_and_refuses_one_that_does_not():
    P = _profile()
    start = {j: 0.0 for j in CH.body_joints(P)}
    a = _piece(HEAD, [[0, 0, x] for x in np.linspace(0, 0.2, 20)], start)
    end = {**start, HEAD[2]: 0.2}
    hold = _piece(HEAD, [[0, 0, 0.2]] * 5, end)
    b = _piece(HEAD, [[0, 0, x] for x in np.linspace(0.2, 0.0, 20)], end)
    plan = CH.chain([("stroke", a), ("hold", hold), ("way_out", b)], P, 0.01, hold_rows=300, gesture="g")
    assert len(plan.q) == 20 + 300 + 20 and plan.holds == [(20, 320)] and not GP.hold_problems(plan)
    assert [s for _, s in plan.stages] == ["stroke:gesture:play:", "hold:gesture:play:", "way_out:gesture:play:"]
    # a piece rehearsed from 20 mrad away (start_tol 10) does not join: refused, nothing chained
    off = _piece(HEAD, b["q"], {**end, HEAD[2]: 0.22})
    with pytest.raises(CH.ChainRefused, match="does not join"):
        CH.chain([("stroke", a), ("way_out", off)], P, 0.01)
    # a joint the gesture does not move counts too (the arms were elsewhere when the piece was rehearsed)
    elsewhere = _piece(HEAD, b["q"], {**end, R_ARM[0]: 0.5})
    with pytest.raises(CH.ChainRefused, match=R_ARM[0]):
        CH.chain([("stroke", a), ("way_out", elsewhere)], P, 0.01)
    # a hold that moves is no hold
    with pytest.raises(CH.ChainRefused, match="still"):
        CH.chain([("stroke", a), ("hold", _piece(HEAD, [[0, 0, 0.2], [0, 0, 0.21]], end))], P, 0.01)


def test_a_plan_whose_hold_span_moves_is_refused_by_the_players_check():
    plan = GP.Plan(HEAD, 0.01, np.array([[0, 0, x] for x in np.linspace(0, 0.1, 30)]), [], {}, holds=[(5, 25)])
    assert GP.hold_problems(plan) and "still" in GP.hold_problems(plan)[0]
    plan.holds = [(40, 50)]
    assert GP.hold_problems(plan)


# --- the hold on the robot (stubbed RealG2) -------------------------------------------------------------------------------
def _held_plan(robot, n_hold):
    """A wrist out and back with a still hold of n_hold rows at the top (as chain.chain makes it)."""
    rows = _swing_half(robot, 60)
    top = rows[-1]
    back = np.array([top + (rows[0] - top) * s for s in C_bell(60)])
    q = np.vstack([rows, np.repeat(top[None], n_hold, axis=0), back])
    p = _plan(robot, R_ARM, q)
    p.holds = [(60, 60 + n_hold)]
    return p


def C_bell(n):
    return _bell(n + 1)[1:]


def _swing_half(robot, n):
    q0 = np.array(robot.joint_positions(R_ARM), float)
    rows = np.repeat(q0[None], n, axis=0)
    rows[:, -1] += 0.05 * C_bell(n)
    return rows


def test_a_hold_of_any_length_streams_only_planned_rows_through_every_per_tick_check(rig):
    arm, _, gate, robot = rig
    plan = _held_plan(robot, 400)
    assert not GP.check_plan(plan, robot, _cfg())
    tube_seen = []
    arm.on_send = lambda a: tube_seen.append(robot.tube is not None)
    for release_after in (0, 37, 10_000):  # at once, part-way, never (the span's end: max_hold_s)
        arm.sent.clear()
        tube_seen.clear()
        n = {"k": 0}

        def hold():
            n["k"] += 1
            return n["k"] <= release_after
        rec = GP.play(robot, plan, _cfg(), hold=hold)
        assert rec["ok"], rec["why"]
        held = min(release_after, 400 - 1) + 1  # the span's first row, then one row per tick it is kept
        assert len(arm.sent) == 60 + held + 60
        sent = np.array([[dict(zip(n_, v))[j] for j in R_ARM] for n_, v in arm.sent])
        # every command is a planned row (the hold only shortens a still span) and every tick went through
        # RealG2.servo with the rehearsal's tube set
        assert all(np.abs(plan.q - r).max(axis=1).min() < 1e-9 for r in sent) and all(tube_seen)
        steps = np.abs(np.diff(sent, axis=0)).max() / plan.dt
        assert steps <= GP.speed_in_use(robot)["cap_rad_s"] + 1e-9
        assert (len(rec.get("holds") or []) == 1) == (release_after < 399)
        gate.rearm()


def test_a_stop_word_during_a_hold_stops_it_there(rig):
    arm, _, gate, robot = rig
    plan = _held_plan(robot, 400)
    trip = {"on": False}
    robot.reflex = lambda now: "stop" if trip["on"] else None
    arm.on_send = lambda a: trip.update(on=len(a.sent) >= 120)
    rec = GP.play(robot, plan, _cfg(), hold=lambda: True)
    assert not rec["ok"] and rec["abort"]["kind"] == "interrupted" and 60 < rec["abort"]["at_tick"] < 460
    robot.reflex = None


# --- holding until an event -------------------------------------------------------------------------------------------------
def _events(speaking=True, thinking=False, waiting=False):
    from roplay.social.voice_events import VoiceEvents

    state = {"speaking": speaking, "thinking": thinking, "waiting": waiting}
    intr = types.SimpleNamespace(busy=True, paused=False)
    resp = types.SimpleNamespace(_busy=False, _spoken=["words"])

    def interrupt():
        intr.busy = state["speaking"] or state["thinking"]
        return intr

    def respond():
        resp._busy, resp._spoken = state["thinking"], ([] if state["thinking"] else ["words"])
        return resp
    return VoiceEvents(interrupt, respond, next_act=lambda: state["waiting"]), state


def test_the_voice_events_are_read_from_the_voice_loops_flags():
    from roplay.social import voice_events as V

    ev, st = _events(speaking=False, thinking=True)
    assert ev.active() == {V.THINKING}
    st.update(thinking=False, speaking=True)
    assert ev.active() == {V.SPEAKING}
    st.update(speaking=False, waiting=True)
    assert ev.active() == {V.NEXT_ACT}
    assert not ev.keep_holding([V.THINKING, V.SPEAKING], [V.NEXT_ACT])
    st.update(speaking=True)
    assert not ev.keep_holding([V.THINKING, V.SPEAKING], [V.NEXT_ACT])  # a gesture waits: let go
    st.update(waiting=False)
    assert ev.keep_holding([V.THINKING, V.SPEAKING], [V.NEXT_ACT])
    assert V.VoiceEvents(lambda: None, lambda: None).active() == set()  # no voice: nothing holds


def _rg(robot, tmp_path, char, rest=None):
    from roplay.runtime.g2.real_gestures import RealGestures

    return RealGestures(robot, types.SimpleNamespace(activity=""), tmp_path, scene=None, char_cfg=char,
                        policy=types.SimpleNamespace(), rest_pose=lambda: rest)


def test_thinking_holds_until_the_speaking_flag_clears_and_never_past_max_hold_s(rig, tmp_path):
    arm, _, gate, robot = rig
    char = {"holds": {"thinking": {"hold_while": ["thinking", "speaking"], "release_on": ["next_act"],
                                   "max_hold_s": 3.0}}, "piece_cache": 4}
    rg = _rg(robot, tmp_path, char)
    ev, st = _events(speaking=True)
    rg.events = ev
    assert rg.hold_for("wave") is None  # a gesture with no hold in the config does not hold
    hold = rg.hold_for("thinking")
    n_hold = int(round(3.0 / 0.01))
    plan = _held_plan(robot, n_hold)
    # the robot stops speaking 0.8 s into the hold: the hand comes down then
    arm.on_send = lambda a: st.update(speaking=len(a.sent) < 60 + 80)
    rec = GP.play(robot, plan, _cfg(), hold=hold)
    assert rec["ok"] and rec["holds"][0]["released_at"] - 60 in range(78, 83)
    assert len(arm.sent) < 60 + n_hold
    # it never stops speaking: the hold lasts max_hold_s (the span) and not a tick more
    gate.rearm()
    arm.sent.clear()
    arm.on_send = None
    st.update(speaking=True)
    rec = GP.play(robot, plan, _cfg(), hold=hold)
    assert rec["ok"] and len(arm.sent) == 60 + n_hold + 60 and not rec.get("holds")
    # no voice at all (no events source): the hold ends at once
    gate.rearm()
    arm.sent.clear()
    rg.events = None
    rec = GP.play(robot, plan, _cfg(), hold=rg.hold_for("thinking"))
    assert rec["ok"] and len(arm.sent) == 60 + 1 + 60


def test_the_gesture_runner_says_when_another_gesture_waits():
    from roplay.social.gesture_runner import GestureRunner

    gate = {"go": False}

    def play(clip):
        while not gate["go"]:
            time.sleep(0.005)
    r = GestureRunner(play, types.SimpleNamespace(substitutes={}, defer_max_s=30.0))
    r.submit("thinking")
    time.sleep(0.05)
    assert not r.waiting()
    r.submit("wave")
    assert r.waiting()
    gate["go"] = True
    assert r.wait_idle(2.0) and not r.waiting()


# --- phase-less clips --------------------------------------------------------------------------------------------------------
def test_a_phase_less_clip_plays_as_before(rig, tmp_path):
    arm, _, gate, robot = rig
    from roplay.factory.planner.stages import write_manifest

    d = tmp_path / "reg"
    d.mkdir()
    write_manifest(d / "nod.yaml", _manifest(robot, "nod", HEAD, 2, 0.12, real_ok=True))
    rg = _rg(robot, d, {"holds": {}, "piece_cache": 4}, rest={j: 0.0 for j in CH.body_joints(robot.profile)})
    rg.dir = d
    rg._load()
    assert "nod" in rg._manifests and rg.phased("nod") is None  # a factory clip, not listed: one stroke
    # the player streams every row of a plan without holds, hold hook or not, as before M1
    plan = _plan(robot, R_ARM, np.vstack([_swing_half(robot, 50), _swing_half(robot, 50)[::-1]]))
    assert list(GP.ticks(plan, None, {})) == list(range(len(plan.q)))
    assert list(GP.ticks(plan, lambda: False, {})) == list(range(len(plan.q)))
    rec = GP.play(robot, plan, _cfg())
    assert rec["ok"] and len(arm.sent) == len(plan.q)
    assert len(GP.tube_rows(plan.q)) == len(plan.q) - 1  # (the two halves share their top row: one pose)


@needs_vendor
def test_a_vendor_clip_replaces_the_factory_one_only_when_cleared_itself(rig, tmp_path):
    arm, _, gate, robot = rig
    from roplay.factory.planner.stages import write_manifest
    from roplay.skills.manifest import parse_manifest

    d = tmp_path / "reg"
    d.mkdir()
    write_manifest(d / "nod.yaml", _manifest(robot, "nod", HEAD, 2, 0.12, real_ok=True))
    v = tmp_path / "vendor"
    v.mkdir()
    m = parse_manifest(yaml.safe_load((VENDOR / "vendor_nod.yaml").read_text()), "vendor_nod")
    write_manifest(v / "vendor_nod.yaml", m)
    char = {"vendor_registry": str(v), "library": {"nod": "vendor_nod"}, "holds": {}, "piece_cache": 4}
    rg = _rg(robot, d, char, rest={j: 0.0 for j in CH.body_joints(robot.profile)})
    rg.cfg = {**rg.cfg, "require_clearance": True}  # (the clear step on: robot_play.yaml has it off since 12-12)
    rg._reg_key = None  # (load again under that setting)
    rg._load()
    assert rg._manifests["nod"].name == "nod"  # the vendor's nod is not cleared: the factory nod plays
    eid = robot.profile.embodiment_id
    ver = m.verified_embodiments[eid].model_copy(update={"real_ok": True})
    write_manifest(v / "vendor_nod.yaml", m.model_copy(update={"verified_embodiments": {eid: ver}}))
    rg._load()
    assert rg._manifests["nod"].name == "vendor_nod" and "nod" in rg.cleared()
    ph = rg.phased("nod")
    assert ph is not None and ph.cut.stroke_only and ph.hold is None
    assert [label for label, _ in ph.sequence()] == ["way_in", "stroke", "way_out"]


def test_without_the_clear_step_the_vendor_clip_plays_uncleared(rig, tmp_path):
    """robot_play.yaml require_clearance: false (user 12-12): the vendor's clip replaces the factory one uncleared."""
    arm, _, gate, robot = rig
    from roplay.factory.planner.stages import write_manifest
    from roplay.skills.manifest import parse_manifest

    d = tmp_path / "reg"
    d.mkdir()
    write_manifest(d / "nod.yaml", _manifest(robot, "nod", HEAD, 2, 0.12, real_ok=False))
    v = tmp_path / "vendor"
    v.mkdir()
    write_manifest(v / "vendor_nod.yaml", parse_manifest(yaml.safe_load((VENDOR / "vendor_nod.yaml").read_text()),
                                                         "vendor_nod"))
    char = {"vendor_registry": str(v), "library": {"nod": "vendor_nod"}, "holds": {}, "piece_cache": 4}
    rg = _rg(robot, d, char, rest={j: 0.0 for j in CH.body_joints(robot.profile)})
    rg.cfg = {**rg.cfg, "require_clearance": False}
    rg._reg_key = None
    rg._load()
    assert rg._manifests["nod"].name == "vendor_nod" and "nod" in rg.cleared()


# --- the twin: every piece of the five session gestures -------------------------------------------------------------------------
SESSION = ("wave", "nod", "thinking", "bow", "shake_head")


def _twin_rg(char):
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import worlds as W
    from roplay.factory.planner.skill import PROFILE
    from roplay.runtime.g2.real_gestures import RealGestures, library_files
    from roplay.skills.manifest import parse_manifest

    P = load_profile(PROFILE)
    rest = {**W.neutral_pose(), **W.start_joints(W.REFERENCE, P)}
    robot = types.SimpleNamespace(profile=P, now=time.monotonic)
    rg = RealGestures(robot, types.SimpleNamespace(activity=""), FACTORY, scene=None, char_cfg=char,
                      policy=types.SimpleNamespace(), rest_pose=lambda: dict(rest))
    for n, f in library_files(char)[0].items():  # the vendor clips under their session names (twin: no clearance)
        rg._manifests[n], rg._files[n] = parse_manifest(yaml.safe_load(f.read_text()), str(f)), f
    rg._load = lambda: None
    return rg, rest


@needs_vendor
@pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")
@pytest.mark.parametrize("klass", ["envelope", "near"])
def test_every_piece_of_the_session_gestures_passes_in_the_twin(klass):
    from roplay.factory.gesture import worlds as W

    rg, rest = _twin_rg(C.load_config())
    meas = W.table_meas("open", 0)
    for name in SESSION:
        ph = rg.phased(name)
        if ph is None:  # shake_head: the factory clip (no vendor head shake), one stroke as before M1
            res, plan = rg._cached(name, meas, rest, klass)
            assert not GP.check_rehearsal(res, res["_at"], rg._plan_of(name, plan, klass), rg.cfg), (name, res.get("say"))
            continue
        res, plan, bad = rg._chained(name, ph, meas, rest, klass)
        assert not bad, (name, klass, bad)
        assert all(v["verdict"] == "pass" for v in res["pieces"].values())
        assert not GP.hold_problems(plan) and (len(plan.holds) == 1) == (ph.hold is not None)
        # it starts where the robot is and ends at the rest pose (the gesture's joints)
        assert all(abs(plan.start[j] - rest[j]) < 1e-5 for j in CH.body_joints(rg.r.profile))
        assert np.abs(plan.q[-1] - [rest[j] for j in plan.names]).max() < 1e-3
