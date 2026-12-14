"""Character controller M3 (docs/research/character_controller_plan_1212.md §2.5): a head layer over an arm/torso hold.

- each (head clip x hold pose) pair is pre-checked once in the twin, at the pre-rehearsal, and the verdict cached;
- a passing layer's rows are carried in the held plan (after the hold span, each closed by a row of the hold pose):
  check_plan, the tube and the per-tick checks cover them; the stream jumps into a layer only when it is asked;
- the gesture runner offers a head clip to the play under way: taken -> it plays over the hold, which goes on;
  a pair not checked, refused, or asked too late -> it plays after the hold, as before M3;
- a stop inside a layer brakes along the layer's own rows and holds;
- the twin: thinking + nod / shake_head pass or refuse as the pre-check says, and the layered plan stays valid.
Against the stubbed vendor GDK of tests/test_real_g2.py and tests/test_vendor_safety.py: nothing reaches a robot.
"""

import time
import types

import numpy as np
import pytest

from tests.test_charctl_m1 import FACTORY, _twin_rg, needs_vendor
from tests.test_charctl_vsafety import HOLD_S, N_STILL, N_STROKE, Events, _answer
from tests.test_gesture_player import HEAD, R_ARM, _cfg, _manifest
from tests.test_real_g2 import g2  # noqa: F401  (the stubbed GDK and its fixture)
from tests.test_vendor_safety import vrig  # noqa: F401

from roplay.factory.gesture.skill import LAYER_SEP
from roplay.runtime.g2 import chain as CH
from roplay.runtime.g2 import gesture_player as GP
from roplay.runtime.g2 import head_layer as HL

N_LAYER = 40  # the fake layer: the head pitch out LAYER_AMP rad and back over 0.4 s, the arm still
LAYER_AMP = 0.05
NAMES = R_ARM + HEAD


def _fake_rehearse(seen, layer_ok=True):
    """Every piece over the right arm and the head: the stroke swings the wrist, a head layer (its manifest's name
    has LAYER_SEP) swings the head pitch with the arm still -- passing, or refused as a twin contact with the hand at
    the head would be -- every other piece holds still where it starts."""

    def rehearse(manifest, meas, joints, klass):
        seen.append((manifest.name, klass))
        q0 = np.array([joints[j] for j in NAMES], float)
        res = {"verdict": "pass", "ran": True, "scale": 1.0, "timing": {"class": klass}}
        if LAYER_SEP in manifest.name:
            rows = np.repeat(q0[None], N_LAYER, axis=0)
            rows[:, -1] += LAYER_AMP * np.sin(np.pi * np.linspace(0.0, 1.0, N_LAYER)) ** 2
            if not layer_ok:
                res = {"verdict": "unsafe", "ran": True, "say": "the hand touched the head",
                       "contacts": ["gripper_r_link ~ head_link2"]}
        elif manifest.name.endswith("stroke"):
            rows = np.repeat(q0[None], N_STROKE, axis=0)
            rows[:, len(R_ARM) - 1] += 0.05 * np.sin(np.pi * np.linspace(0.0, 1.0, N_STROKE)) ** 2
        else:
            rows = np.repeat(q0[None], N_STILL, axis=0)
        return res, {"names": list(NAMES), "dt": 0.01, "q": rows.tolist(), "stages": [[0, "gesture:play:"]],
                     "start": dict(joints)}

    return rehearse


def _layered_rg(robot, tmp_path, seen, layer_ok=True):
    """A RealGestures with `wave` (arm + head, played as pieces with a hold) and a head-only `nod` laid over its hold
    (char `layers`), a fake twin."""
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.planner.stages import write_manifest
    from roplay.orchestrator.next.body_lane import load_body_policy
    from roplay.runtime.g2.real_gestures import RealGestures
    from roplay.sim.tabletop import load
    from tests.test_real_g2 import SCENE

    d = tmp_path / "reg"
    d.mkdir()
    m = _manifest(robot, "wave", R_ARM + HEAD, 6, 0.15, real_ok=True)
    write_manifest(d / "wave.yaml", m)
    write_manifest(d / "nod.yaml", _manifest(robot, "nod", HEAD, 1, 0.1, real_ok=True))
    last = int(GestureParams.model_validate(m.params).knots["shape"][0]) - 1
    char = {"phased": ["wave"], "cuts": {"wave": {"ready": 1, "stroke_peak": 2, "relax": last - 1}},
            "holds": {"wave": {"hold_while": ["speaking"], "release_on": [], "max_hold_s": HOLD_S}},
            "layers": {"wave": ["nod"]}, "piece_cache": 8}
    every = list(robot.profile.joints)
    here = dict(zip(every, robot.joint_positions(every)))
    rg = RealGestures(robot, types.SimpleNamespace(activity=""), d, scene=load(str(SCENE)), char_cfg=char,
                      policy=load_body_policy(), rest_pose=lambda: dict(here), rehearse=_fake_rehearse(seen, layer_ok))
    rg.cfg = {**rg.cfg, "require_clearance": False}
    rg.events = Events(keep=True)  # (held while "speaking": to its longest, HOLD_S)
    assert rg.phased("wave") is not None
    return rg, here


def _layer_seen(seen):
    return [n for n, _ in seen if LAYER_SEP in n]


# --- pure -----------------------------------------------------------------------------------------------------------
def test_a_head_clip_becomes_a_change_from_its_first_pose_that_ends_at_no_change_within_its_own_peak_speed():
    hz = 20.0
    t = np.linspace(0.0, 1.0, 27)
    K = np.zeros((27, 4))
    K[:, 1] = 0.2 * np.sin(np.pi * t) ** 2 + 0.3   # a dip from 0.3 and back
    K[:, 2] = 0.05 * t                               # ends 50 mrad off (the vendor nod's cut does, on joint2)
    D = HL.layer_deltas(K, ["a", "h1", "h2", "b"], ["h1", "h2"], hz)
    assert np.allclose(D[0], 0) and np.allclose(D[-1], 0) and not D[:, [0, 3]].any()
    assert np.allclose(D[:27, 1], K[:, 1] - 0.3)
    peak = float(np.abs(np.diff(D[:27], axis=0)).max()) * hz
    assert float(np.abs(np.diff(D[26:], axis=0)).max()) * hz <= peak * (1 + 1e-9)  # the return: no faster than it
    with pytest.raises(HL.LayerRefused):
        HL.layer_deltas(K, ["a", "x", "y", "b"], ["h1"], hz)
    # the share that fits the safe range; never under the clip's own least
    share = HL.fit_share(D[:, 1:3], np.array([0.33, 0.0]), [(-0.47, 0.47), (-0.31, 0.31)], 1 / 3)
    assert share == pytest.approx((0.47 - 0.33) / 0.2) and 0.33 + share * D[:, 1].max() <= 0.47 + 1e-12
    with pytest.raises(HL.LayerRefused):
        HL.fit_share(D[:, 1:3], np.array([0.45, 0.0]), [(-0.47, 0.47), (-0.31, 0.31)], 1 / 3)


def test_a_layer_offered_and_not_played_is_handed_back_unless_stopped():
    left = []
    q = HL.LayerQueue(["nod"], on_left=left.extend)
    assert not q.offer("wave") and q.offer("nod") and q.offer("nod")  # (once)
    assert q.close() == ["nod"] and left == ["nod"] and not q.offer("nod")
    q2 = HL.LayerQueue(["nod"], on_left=left.extend)
    q2.offer("nod")
    q2.close(hand_back=False)
    assert left == ["nod"]


def _chained(robot, seen, hold_rows=60):
    every = list(robot.profile.joints)
    here = dict(zip(every, robot.joint_positions(every)))
    f = _fake_rehearse(seen)
    pieces = [(lab, f(types.SimpleNamespace(name=f"wave__{lab}"), None, here, "x")[1])
              for lab in (CH.WAY_IN, CH.STROKE, "hold", CH.WAY_OUT)]
    plan = CH.chain(pieces, robot.profile, 0.01, hold_rows, gesture="wave",
                    rehearsed=GP.rehearsed_speed(robot.profile, "vendor_limits", None))
    lay = f(types.SimpleNamespace(name=f"nod{LAYER_SEP}wave"), None, here, "x")[1]
    return plan, lay


def test_the_layer_rows_sit_after_the_hold_closed_by_its_pose_and_stream_only_when_asked(vrig):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    plan, lay = _chained(robot, [])
    lp, left = HL.with_layers(plan, [("nod", lay)], 0.01)
    assert not left and set(lp.layers) == {"nod"}
    a, b = lp.layers["nod"]
    h0, h1 = lp.holds[0]
    assert a == h1 and b - a == N_LAYER and np.array_equal(lp.q[b], lp.q[h1 - 1])
    assert not GP.hold_problems(lp) and not GP.layer_problems(lp) and a in lp.joins
    use = GP.use_for_play(robot, _cfg())
    assert not GP.check_plan(lp, robot, _cfg(), use)
    # not asked: exactly the rows of the plan without layers
    rec = {}
    assert np.array_equal(lp.q[list(GP.ticks(lp, None, rec))], plan.q)
    # asked at the hold: hold, the layer, back into the hold, the hold's clock ran meanwhile, then the way out
    q = HL.LayerQueue(["nod"])
    q.offer("nod")
    rec = {}
    ks = list(GP.ticks(lp, None, rec, layer=q))
    i = ks.index(a)
    assert ks[i - 1] == h0 and ks[i:i + N_LAYER] == list(range(a, b)) and ks[i + N_LAYER] == h0 + 1 + N_LAYER
    assert rec["layers"] == [{"layer": "nod", "at_row": h0, "rows": N_LAYER}] and q.closed
    assert len(ks) == len(plan.q)  # (the layer took its rows out of the hold's, not more)
    # every step streamed is no bigger than the steps between adjacent rows of the plan (what check_plan checked)
    top = np.abs(np.diff(lp.q, axis=0)).max(axis=0)
    for x, y in zip(ks, ks[1:]):
        assert np.all(np.abs(lp.q[y] - lp.q[x]) <= top + 1e-12), (x, y)
    # a layer not closed by its hold's pose is refused before anything moves
    bad = GP.Plan(lp.names, lp.dt, lp.q.copy(), lp.stages, lp.start, rehearsed=lp.rehearsed, holds=lp.holds,
                  joins=lp.joins, layers=lp.layers)
    bad.q[b] += 0.02
    assert any("hold's pose" in p for p in GP.check_plan(bad, robot, _cfg(), use))


# --- the pre-check and the play (stubbed robot) -----------------------------------------------------------------------
def test_the_pair_is_prechecked_once_at_the_pre_rehearsal_and_never_on_the_plays_path(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg, here = _layered_rg(robot, tmp_path, seen)
    klass = rg.class_now()
    meas = rg.scene_now()
    # a play before any pre-rehearsal: no layer rehearsed, none carried
    res, plan, bad = rg._chained("wave", rg.phased("wave"), meas, here, klass)
    assert not bad and not plan.layers and not _layer_seen(seen)
    # the pre-rehearsal checks the pair in the twin, once
    out = rg.warm("wave", meas, here, klass)
    assert out["layers"]["nod"]["ok"] and _layer_seen(seen) == [f"nod{LAYER_SEP}wave"]
    rg.warm("wave", meas, here, klass)
    res, plan, bad = rg._chained("wave", rg.phased("wave"), meas, here, klass)
    assert len(_layer_seen(seen)) == 1 and set(plan.layers) == {"nod"} and not bad


def _runner(rg):
    from roplay.social.gesture_runner import GestureRunner

    ends = []
    runner = GestureRunner(rg.play, rg.policy, on_end=lambda c, r, h: ends.append((c, r)), layer=rg.acts.layer)
    rg.requeue = runner.submit
    return runner, ends


def _ask_in_hold(arm, runner, asked, clip="nod"):
    def on_send(a):
        if len(a.sent) == N_STILL + N_STROKE + 5 and not asked:
            asked.append(runner.submit(clip)[0])
    arm.on_send = on_send


def test_nod_asked_during_the_hold_plays_over_it_in_one_stream_and_the_hold_goes_on(vrig, tmp_path):
    from roplay.social.gesture_runner import LAYERED

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg, here = _layered_rg(robot, tmp_path, seen)
    rg.warm("wave", rg.scene_now(), here, rg.class_now())
    runner, ends = _runner(rg)
    asked = []
    _ask_in_hold(arm, runner, asked)
    runner.submit("wave")
    assert runner.wait_idle(20.0)
    arm.on_send = None
    runner.close(1.0)
    assert asked == [LAYERED]
    assert [c for c, _ in ends] == ["wave"] and ends[0][1].status == "done", ends[0][1].say  # nod never played apart
    head = np.array([r for r, _ in arm.head_stream])
    pitch = head[:, -1]
    assert float(pitch.max() - pitch.min()) == pytest.approx(LAYER_AMP, rel=1e-2)  # the layer's head, streamed
    arm_rows = np.array([q for n, q in arm.sent if list(n) == list(R_ARM)])
    i = int(np.argmax(pitch))  # while the head nods, the arm holds (one stream: the same tick count)
    assert np.ptp(arm_rows[i - N_LAYER // 2: i + N_LAYER // 2], axis=0).max() == 0.0
    # the hold went on after the nod, to its longest, then the way out
    assert len(arm_rows) == N_STILL + N_STROKE + int(round(HOLD_S / 0.01)) + N_STILL


def test_a_refused_pair_is_never_layered_and_nod_plays_after_the_hold(vrig, tmp_path):
    from roplay.social.gesture_runner import QUEUED

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg, here = _layered_rg(robot, tmp_path, seen, layer_ok=False)
    out = rg.warm("wave", rg.scene_now(), here, rg.class_now())
    chk = out["layers"]["nod"]
    assert not chk["ok"] and "touched" in chk["why"]
    rg.warm("wave", rg.scene_now(), here, rg.class_now())
    assert len(_layer_seen(seen)) == 1  # (the refusal is cached too: not rehearsed again)
    runner, ends = _runner(rg)
    asked = []
    _ask_in_hold(arm, runner, asked)
    runner.submit("wave")
    assert runner.wait_idle(30.0)
    arm.on_send = None
    runner.close(1.0)
    assert asked == [QUEUED] and [c for c, _ in ends] == ["wave", "nod"]


def test_a_stop_inside_the_layer_brakes_along_its_rows_holds_and_drops_the_rest(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg, here = _layered_rg(robot, tmp_path, seen)
    rg.warm("wave", rg.scene_now(), here, rg.class_now())
    ph = rg.phased("wave")
    _, plan, _ = rg._chained("wave", ph, rg.scene_now(), here, rg.class_now())
    a, b = plan.layers["nod"]
    left = []
    rg.requeue = left.append
    stop_at = len(arm.head_stream)

    def reflex(now):  # a person's stop word, half-way into the nod
        return "stop" if len(arm.head_stream) - stop_at >= N_STILL + N_STROKE + 5 + N_LAYER // 2 else None

    def on_send(a_):
        if len(a_.sent) == N_STILL + N_STROKE + 3:
            assert rg.layer("nod")
    arm.on_send = on_send
    robot.reflex = reflex
    rc = rg._play_one("wave", _answer)
    arm.on_send = None
    robot.reflex = None
    assert rc.status == "stopped" and not left  # (stopped: nothing queued after it)
    st = rg.stopped
    assert st is not None and a <= st.s <= b  # stopped on the layer's own rows
    pitch = np.array([r for r, _ in arm.head_stream])[:, -1]
    assert pitch[-1] - pitch.min() < LAYER_AMP  # held part-way, not on to the end of the nod
    # its way out rewinds to the layer's first row: the hold pose
    rw = rg.rewind_plan(st)
    assert rw is not None and np.allclose(rw.q[-1], plan.q[a])


# --- the twin -----------------------------------------------------------------------------------------------------------
@needs_vendor
@pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")
@pytest.mark.parametrize("klass", ["vendor_limits", "envelope"])
def test_in_the_twin_thinking_carries_nod_and_shake_head_as_its_precheck_says_and_the_plan_stays_valid(vrig, klass):
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import worlds as W

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, rest = _twin_rg(C.load_config())
    meas = W.table_meas("open", 0)
    ph = rg.phased("thinking")
    res, plan, bad = rg._chained("thinking", ph, meas, rest, klass, check_layers=True)
    assert not bad, bad
    checks = res["layers"]
    assert set(checks) == {"nod", "shake_head"}
    assert set(plan.layers) == {c for c, v in checks.items() if v["ok"]}  # carried exactly as the pre-check says
    for c, v in checks.items():
        if v["ok"]:  # the rehearsal of the pair: no contact, no violation of the self gap (the hand from the head)
            assert not v["contacts"] and v["clearance_violations"] == 0, (c, v)
    assert not GP.hold_problems(plan) and not GP.layer_problems(plan)
    # the stream stays valid: every row and step of the layered plan passes this robot's checks (the vendor's limits)
    if klass == "vendor_limits":
        assert not GP.check_plan(plan, robot, _cfg(), GP.use_for_play(robot, _cfg()))
    # a nod taken in the hold: the arm and torso columns never leave the hold's pose meanwhile
    if "nod" in plan.layers:
        a, b = plan.layers["nod"]
        h0, h1 = plan.holds[0]
        body = [i for i, n in enumerate(plan.names) if n not in rg.r.profile.groups["head"]]
        assert np.ptp(plan.q[a:b + 1][:, body], axis=0).max() <= float(rg.cfg["start_tol_rad"])
        q = HL.LayerQueue(["nod"])
        q.offer("nod")
        ks = list(GP.ticks(plan, None, {}, layer=q))
        assert ks.count(a) == 1 and ks[ks.index(a) - 1] == h0
