"""vendor-safety-match on top of the character controller (M0 ways, M1 chained pieces and holds), and the nod's cycles.

- interlock OFF (contact detection off): a chained, held gesture is rehearsed at the session's class and held to the
  session's caps by check_plan and by RealG2.servo's per-tick check;
- interlock ON: every piece (way in, stroke, hold, way out) is rehearsed at vendor_limits and the chained plan plays
  under the vendor's per-joint limits, the pre-rehearsal class following it;
- a contact trip during a chained gesture's hold latches the gate to STOP;
- the stroke's cycles (clip_phases.cycle_bounds / with_cycles, character.yaml `cycles`);
- the twin: every piece of the session gestures passes at vendor_limits, the ways timed at that class.
Against the stubbed vendor GDK of tests/test_real_g2.py and tests/test_vendor_safety.py: nothing reaches a robot.
"""

import types

import numpy as np
import pytest

from tests.test_charctl_m1 import FACTORY, SESSION, VENDOR, _twin_rg, needs_vendor
from tests.test_gesture_player import R_ARM, _cfg, _manifest
from tests.test_real_g2 import g2  # noqa: F401  (the stubbed GDK and its fixture)
from tests.test_vendor_safety import vrig  # noqa: F401

from roplay.factory.gesture import clip_phases as C
from roplay.runtime.g2 import chain as CH
from roplay.runtime.g2 import gesture_player as GP

N_STILL = 20  # rows of each still piece (way in, way out) the fake rehearsal commands
N_STROKE = 25  # the stroke: the right wrist out 0.2 rad and back in 0.25 s (a 2.5 rad/s peak, tests/test_vendor_safety)
HOLD_S = 2.0


class Events:
    """voice_events.VoiceEvents' one call a hold reads."""

    def __init__(self, keep=True):
        self.keep = keep

    def keep_holding(self, hold_while, release_on):
        return self.keep


def _fake_rehearse(seen, amp=0.2):
    """A rehearsal that records the class it was asked for: the stroke swings the wrist (`amp` rad over N_STROKE
    ticks, from and back to where it starts), every other piece holds still where it starts."""

    def rehearse(manifest, meas, joints, klass):
        seen.append((manifest.name, klass))
        q0 = np.array([joints[j] for j in R_ARM], float)
        if manifest.name.endswith("stroke"):
            rows = np.repeat(q0[None], N_STROKE, axis=0)
            rows[:, -1] += amp * np.sin(np.pi * np.linspace(0.0, 1.0, N_STROKE)) ** 2
        else:
            rows = np.repeat(q0[None], N_STILL, axis=0)
        res = {"verdict": "pass", "ran": True, "scale": 1.0, "timing": {"class": klass}}
        return res, {"names": list(R_ARM), "dt": 0.01, "q": rows.tolist(), "stages": [[0, "gesture:play:"]],
                     "start": dict(joints)}

    return rehearse


def _phased_rg(robot, tmp_path, seen, amp=0.2):
    """A RealGestures with one cleared arm clip `wave` played as pieces (way in, stroke, hold, way out), a fake twin."""
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.planner.stages import write_manifest
    from roplay.runtime.g2.real_gestures import RealGestures

    d = tmp_path / "reg"
    d.mkdir()
    m = _manifest(robot, "wave", R_ARM, 6, 0.15, real_ok=True)
    write_manifest(d / "wave.yaml", m)
    last = int(GestureParams.model_validate(m.params).knots["shape"][0]) - 1
    char = {"phased": ["wave"], "cuts": {"wave": {"ready": 1, "stroke_peak": 2, "relax": last - 1}},
            "holds": {"wave": {"hold_while": ["speaking"], "release_on": [], "max_hold_s": HOLD_S}}, "piece_cache": 8}
    every = list(robot.profile.joints)
    here = dict(zip(every, robot.joint_positions(every)))
    from roplay.sim.tabletop import load
    from tests.test_real_g2 import SCENE

    rg = RealGestures(robot, types.SimpleNamespace(activity=""), d, scene=load(str(SCENE)), char_cfg=char,
                      policy=types.SimpleNamespace(), rest_pose=lambda: dict(here),
                      rehearse=_fake_rehearse(seen, amp))
    rg.events = Events(keep=False)
    assert rg.phased("wave") is not None
    return rg


def _answer(status, say, **data):
    return types.SimpleNamespace(status=status, say=say, data=data)


def _chained_fast(robot, hold_rows):
    """A chained wave as chain.chain makes it: still way in, the 2.5 rad/s stroke, a hold span, still way out."""
    every = list(robot.profile.joints)
    here = dict(zip(every, robot.joint_positions(every)))
    plan_of = _fake_rehearse([], 0.2)
    pieces = [(label, plan_of(types.SimpleNamespace(name=f"wave__{label}"), None, here, "x")[1])
              for label in (CH.WAY_IN, CH.STROKE, "hold", CH.WAY_OUT)]
    return CH.chain(pieces, robot.profile, 0.01, hold_rows, gesture="wave",
                    rehearsed=GP.rehearsed_speed(robot.profile, "vendor_limits", None))


# --- interlock off: the session's caps, in check_plan and per tick ---------------------------------------------------------
def test_interlock_off_rehearses_chained_held_pieces_at_the_session_class_and_holds_them_to_its_caps(vrig, tmp_path):
    from roplay.robot.safety import SafetyViolation

    gate, make = vrig
    arm, robot = make(operator=True, enabled=False)  # contact detection OFF: the interlock fails
    seen = []
    rg = _phased_rg(robot, tmp_path, seen)
    rc = rg._play_one("wave", _answer)
    assert {k for _, k in seen} == {"envelope"} and len(seen) == 4  # way in, stroke, hold, way out
    assert rg.last_class == rg.class_now() == "envelope"
    # the stroke the fake twin made is faster than the session allows: check_plan refuses it, nothing moves, and the
    # record says why the vendor's limits were not in use
    assert rc.status == "refused" and not arm.sent and "at most" in rc.say
    vn = rc.data["speed"]["in_use"]["vendor"]
    assert vn["on"] is False and "OFF" in vn["why"]
    # the same chained, held plan, rehearsed at vendor_limits, is still refused under the session's caps ...
    plan = _chained_fast(robot, int(HOLD_S / 0.01))
    use = GP.use_for_play(robot, _cfg())
    assert use.get("limits") is None and plan.holds
    assert GP.check_plan(plan, robot, _cfg(), use)
    # ... and RealG2.servo's per-tick check refuses its fastest tick on its own (no vendor caps were lent)
    assert robot.vendor_caps is None
    with pytest.raises(SafetyViolation, match="faster than"):
        for row in plan.q:
            robot.servo(list(plan.names), row.tolist())


def test_interlock_off_a_slow_chained_held_gesture_plays_at_the_session_caps(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=False)
    seen = []
    rg = _phased_rg(robot, tmp_path, seen, amp=0.004)  # 0.5 rad/s peak: under the session's caps
    rg.events = Events(keep=True)  # the robot keeps speaking: the hold runs to max_hold_s
    rc = rg._play_one("wave", _answer)
    assert rc.status == "done", rc.say
    assert {k for _, k in seen} == {"envelope"}
    assert len(arm.sent) == N_STILL + N_STROKE + int(HOLD_S / 0.01) + N_STILL
    assert rc.data["speed"]["in_use"].get("limits") is None and rc.data["speed"]["in_use"]["vendor"]["on"] is False


# --- interlock on: the vendor class for every piece --------------------------------------------------------------------------
def test_interlock_on_every_piece_is_rehearsed_and_played_at_the_vendor_class(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg = _phased_rg(robot, tmp_path, seen)
    rg.events = Events(keep=True)
    rc = rg._play_one("wave", _answer)
    assert rc.status == "done", rc.say
    assert {k for _, k in seen} == {"vendor_limits"} and len(seen) == 4
    assert rg.class_now() == "vendor_limits"  # the pre-rehearsal (gesture_seam.PreRehearse) follows the play's class
    sp = rc.data["speed"]
    assert sp["in_use"]["limits"] == "vendor" and sp["rehearsed"]["link_m_s"] is None
    sent = np.array([q for n, q in arm.sent if n == R_ARM])
    assert len(sent) == N_STILL + N_STROKE + int(HOLD_S / 0.01) + N_STILL
    step = float(np.abs(np.diff(sent[:, -1])).max()) * 100.0
    assert step > GP.speed_in_use(robot)["cap_rad_s"]  # streamed at the vendor's pace, over the session's caps
    assert robot.vendor_caps is None  # (lent for the play only)


# --- a trip during a chained gesture's hold --------------------------------------------------------------------------------
def test_a_contact_trip_during_a_chained_gesture_with_a_hold_latches_stop(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg = _phased_rg(robot, tmp_path, seen)
    rg.events = Events(keep=True)  # held: the trip comes inside the hold span
    arm.trip_at = N_STILL + N_STROKE + 50
    rc = rg._play_one("wave", _answer)
    assert rc.status == "failed" and rc.data["abort"]["kind"] == "contact"
    k = rc.data["abort"]["at_tick"]
    assert N_STILL + N_STROKE <= k < N_STILL + N_STROKE + int(HOLD_S / 0.01)  # inside the hold
    assert len(arm.sent) <= arm.trip_at + 2
    assert gate.state()[0] == "stop" and "contact" in gate.state()[1]  # latched: nothing restarts by itself
    assert robot.vendor_caps is None and not gate.owns_motion()
    n = len(arm.sent)
    again = rg._play_one("wave", _answer)
    assert again.status != "done" and len(arm.sent) == n  # nothing moves until a person clears it


# --- the stroke's cycles ------------------------------------------------------------------------------------------------
def _dips(n_dips=3, still=10, per=26, depth=0.2):
    """A head pitch clip at 20 Hz: still, `n_dips` dips (down and back to the stance), still."""
    t = np.linspace(0.0, 1.0, per + 1)[1:]
    one = depth * np.sin(np.pi * t) ** 2
    a = np.concatenate([np.zeros(still), np.tile(one, n_dips), np.zeros(still)])
    return np.stack([a, 0.01 * a, np.zeros_like(a)], axis=1)


def test_a_repeated_stroke_is_cut_at_its_own_cycle_boundaries():
    K = _dips(3)
    cut = C.cut_phases(K, 20.0)
    assert cut.stroke_only  # (a nod's dips come back: one stroke, M1)
    b = C.cycle_bounds(K, 20.0, cut)
    assert C.cycles_in(K, 20.0, cut) == 3 and len(b) == 4
    for n in (1, 2):
        c = C.with_cycles(cut, K, 20.0, n)
        assert c.relax == b[n] and c.ready == b[0] and c.ready <= c.stroke_peak <= c.relax
        # it starts and ends at matching poses (the stance), at speed minima
        assert np.abs(K[c.relax] - K[c.ready]).max() <= C.RETURN_RATIO * np.abs(K - K[0]).max()
        s = C.speed_profile(K, 20.0)
        assert s[c.relax] <= C.STILL_RATIO * s.max() + 1e-9 or s[c.relax] <= min(s[c.relax - 1], s[c.relax + 1])
    assert C.with_cycles(cut, K, 20.0, 3) == cut and C.with_cycles(cut, K, 20.0, 9) == cut
    assert C.with_cycles(cut, K, 20.0, None) == cut and C.with_cycles(cut, K, 20.0, 0).relax == b[1]
    # a stroke that never comes back (a raise / wave / lower) has one cycle: nothing to cut
    from tests.test_charctl_m1 import _raise_wave_lower

    W, _, _ = _raise_wave_lower()
    wc = C.cut_phases(W, 20.0)
    assert C.with_cycles(wc, W, 20.0, 1).relax <= wc.relax


@needs_vendor
def test_the_vendor_nod_plays_one_dip_by_default():
    import yaml

    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.gesture.timing import decode

    p = GestureParams.model_validate(yaml.safe_load((VENDOR / "vendor_nod.yaml").read_text())["params"])
    K = decode(p.knots)
    cut = C.phases_of("vendor_nod", p, {})
    assert C.cycle_bounds(K, p.tape_hz, cut) == [13, 39, 63, 90]
    assert C.load_config()["cycles"] == {"nod": 1}
    one = C.with_cycles(cut, K, p.tape_hz, 1)
    assert (one.ready, one.relax) == (13, 39) and (one.relax - one.ready) / p.tape_hz == pytest.approx(1.3)
    rg, _ = _twin_rg(C.load_config())
    ph = rg.phased("nod")
    assert (ph.cut.ready, ph.cut.relax) == (13, 39)
    assert len(decode(ph.stroke.params["knots"])) - 1 == pytest.approx(26, abs=1)  # (1.3 s at 20 Hz; the ease's knot)
    rg2, _ = _twin_rg({**C.load_config(), "cycles": {}})
    assert rg2.phased("nod").cut.stroke_only  # not listed: every cycle, as M1


# --- the twin at the vendor class ---------------------------------------------------------------------------------------
@needs_vendor
@pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")
def test_every_piece_of_the_session_gestures_passes_in_the_twin_at_the_vendor_class():
    from roplay.factory.gesture import worlds as W

    klass = "vendor_limits"
    rg, rest = _twin_rg(C.load_config())
    meas = W.table_meas("open", 0)
    for name in SESSION:
        ph = rg.phased(name)
        if ph is None:  # shake_head: the factory clip, one stroke with its ways (M0: at the clip's class)
            res, plan = rg._cached(name, meas, rest, klass)
            assert not GP.check_rehearsal(res, res["_at"], rg._plan_of(name, plan, klass), rg.cfg), (name, res.get("say"))
            assert (res.get("timing") or {}).get("class") == klass
            continue
        res, plan, bad = rg._chained(name, ph, meas, rest, klass)
        assert not bad, (name, bad)
        assert all(v["verdict"] == "pass" for v in res["pieces"].values())
        assert plan.rehearsed == GP.rehearsed_speed(rg.r.profile, klass, None)
        assert not GP.hold_problems(plan)
