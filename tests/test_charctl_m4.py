"""Character controller M4 (docs/research/character_controller_plan_1212.md §3): the idle layer, and the factory's
good-motion check (plan §2.6).

- the breath stays inside its cleared box (pure; and as played: every streamed row);
- it yields to gestures (brakes, goes home along the rehearsed rows; the gesture starts from home) and to the glance;
- a person's stop holds it (M2: the next act rewinds first); it goes home after a quiet spell on its own;
- it is off outside the social session (the session's switch; character.yaml off for everyone else);
- the factory scores clips against the vendor's numbers (no interior stop, bell-shaped ways, palm-forward wave).
Against the stubbed vendor GDK of tests/test_real_g2.py and tests/test_vendor_safety.py: nothing reaches a robot.
"""

import re
import threading
import time
import types

import numpy as np
import pytest

from tests.test_charctl_m1 import FACTORY, VENDOR, _twin_rg, needs_vendor
from tests.test_gesture_player import HEAD, R_ARM, _cfg
from tests.test_real_g2 import g2  # noqa: F401  (the stubbed GDK and its fixture)
from tests.test_vendor_safety import vrig  # noqa: F401

from roplay.runtime.g2 import gesture_player as GP
from roplay.runtime.g2 import idle as ID
from roplay.social import idle_layer as IL

PITCH = "idx13_head_joint3"
WRIST = R_ARM[-1]
AMP = {PITCH: -0.057, WRIST: 0.02}  # (the stub streams arms and head: a wrist stands in for the waist here)
SPEC = ID.IdleSpec(dict(AMP), period_s=1.2, rehearse_s=0.4, resume_quiet_s=0.3, poll_s=0.01, yield_wait_s=2.0)
NAMES = R_ARM + HEAD
TOL = 2e-4  # a tape keeps its knots in units of timing.KNOT_RAD (1e-4 rad): a rehearsed row is home to within that


def _home(robot):
    every = list(robot.profile.joints)
    q = dict(zip(every, robot.joint_positions(every)))
    return {j: float(q[j]) for j in NAMES}


def _fake_rehearse(seen, grow=1.0, refuse=None):
    """A perfect twin: the manifest's own knots as servo rows (10 ms), from where it is asked; `grow` scales the
    motion (a rehearsal that leaves its box); `refuse`: a manifest name the twin refuses (a contact)."""
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.gesture.timing import decode, servo_samples

    def rehearse(manifest, meas, joints, klass):
        seen.append((manifest.name, klass))
        p = GestureParams.model_validate(manifest.params)
        K = decode(p.knots)
        K = K[0] + grow * (K - K[0])
        rows = np.vstack([K[:1], servo_samples(K, p.tape_hz, 0.01)])
        res = {"verdict": "pass", "ran": True, "scale": 1.0}
        if refuse and manifest.name == refuse:
            res = {"verdict": "unsafe", "ran": True, "say": "contact", "contacts": ["head_link2 ~ table"]}
        return res, {"names": list(p.joints), "dt": 0.01, "q": rows.tolist(), "stages": [[0, "gesture:play:"]],
                     "start": dict(joints)}
    return rehearse


def _rg(robot, tmp_path, seen, **kw):
    from roplay.orchestrator.next.body_lane import load_body_policy
    from roplay.runtime.g2.real_gestures import RealGestures
    from roplay.sim.tabletop import load
    from tests.test_real_g2 import SCENE

    d = tmp_path / "reg"
    d.mkdir(exist_ok=True)
    home = _home(robot)
    char = {"piece_cache": 8, "idle": {"enabled": False, "joints": dict(AMP), "period_s": SPEC.period_s,
                                       "rehearse_s": SPEC.rehearse_s, "resume_quiet_s": SPEC.resume_quiet_s,
                                       "poll_s": SPEC.poll_s, "yield_wait_s": SPEC.yield_wait_s}}
    rg = RealGestures(robot, types.SimpleNamespace(activity=""), d, scene=load(str(SCENE)), char_cfg=char,
                      policy=load_body_policy(), rest_pose=lambda: dict(home), rehearse=_fake_rehearse(seen, **kw))
    rg.cfg = {**rg.cfg, "require_clearance": False}
    return rg, home


def _cols(rows_by_name, names):
    return np.array([[r[n] for n in names] for r in rows_by_name])


def _streamed(arm):
    """Every arm row the stub was sent, and every head row: {joint: rad} per tick."""
    arm_rows = [{j: v for j, v in zip(n, q) if j in R_ARM} for n, q in arm.sent if set(R_ARM) <= set(n)]
    head_rows = [dict(zip(HEAD, r)) for r, _ in arm.head_stream]
    return arm_rows, head_rows


# --- pure: the box and the breath ---------------------------------------------------------------------------------
def test_the_breath_and_the_box_tour_stay_in_the_box_and_the_tour_reaches_every_corner():
    home = {j: 0.1 * k for k, j in enumerate(NAMES)}
    B = ID.breath_knots(home, NAMES, SPEC, 20.0)
    T = ID.box_knots(home, NAMES, SPEC, 20.0)
    assert not ID.out_of_box(NAMES, B, home, SPEC, 1e-9) and not ID.out_of_box(NAMES, T, home, SPEC, 1e-9)
    assert ID.corners_reached(NAMES, T, home, SPEC, 1e-9) and len(ID.corners(SPEC)) == 4
    assert np.allclose(B[0], B[-1]) and np.allclose(T[0], T[-1])  # at home at both ends (a join pose)
    i = NAMES.index(PITCH)
    assert B[:, i].min() == pytest.approx(home[PITCH] + AMP[PITCH])  # the swell's peak is the amplitude, signed
    bigger = B.copy()
    bigger[:, i] *= 1.5
    assert ID.out_of_box(NAMES, bigger - 0.5 * home[PITCH] * 0, home, SPEC, 1e-3)  # outside: said
    moved = B.copy()
    moved[:, NAMES.index(R_ARM[0])] += 0.01  # a joint that is not an idle joint leaves home
    assert ID.out_of_box(NAMES, moved, home, SPEC, 1e-3)


def test_a_slowed_plan_lies_between_the_rehearsed_rows_and_is_never_faster():
    rows = np.cumsum(np.full((50, 2), 0.001), axis=0)
    p = GP.Plan(["a", "b"], 0.01, rows, [[0, "x"]], {"a": 0.0, "b": 0.0}, gesture="idle__breath")
    s = ID.slowed(p, 4.0)
    assert len(s.q) == pytest.approx(4 * 49 + 1, abs=1) and np.allclose(s.q[-1], rows[-1]) and s.joins == [0]
    assert np.abs(np.diff(s.q, axis=0)).max() <= np.abs(np.diff(rows, axis=0)).max() / 4 + 1e-12
    with pytest.raises(ValueError):
        ID.slowed(p, 0.5)


def test_the_configured_numbers_are_the_vendor_idles():
    from roplay.runtime.g2.real_gestures import load_character_config

    s = ID.IdleSpec.from_config(load_character_config())
    assert s.period_s == pytest.approx(11.44 / 2) and s.joints[PITCH] == pytest.approx(-0.057)
    assert s.joints["idx03_body_joint3"] == pytest.approx(-0.0104)
    assert s.rehearse_s / 2 <= 0.5  # a yield's way home: at most half a rehearsed breath = head.yaml settle_s


# --- the cleared box in the rehearsal ------------------------------------------------------------------------------
def test_idle_plan_rehearses_box_and_breath_once_and_refuses_what_leaves_or_fails_the_box(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    seen = []
    rg, home = _rg(robot, tmp_path, seen)
    meas = rg.scene_now()
    p = rg.idle_plan(home, meas, "envelope")
    assert sorted(n for n, _ in seen) == [ID.BOX, ID.BREATH]
    assert rg.idle_plan(home, meas, "envelope") is not None and len(seen) == 2  # cached: not rehearsed again
    assert not ID.out_of_box(p.played.names, p.played.q, home, SPEC, TOL)
    assert p.played.duration_s == pytest.approx(SPEC.period_s, abs=0.02) and p.stretch > 1.0
    assert not GP.check_plan(p.played, robot, _cfg(), GP.use_for_play(robot, _cfg()))  # every row may play
    # a rehearsal that leaves the box (the twin moved more than asked), or a box the twin refused: no idle
    rg2, _ = _rg(robot, tmp_path, [], grow=1.5)
    with pytest.raises(ID.IdleRefused, match="leaves its cleared box"):
        rg2.idle_plan(home, meas, "envelope")
    rg3, _ = _rg(robot, tmp_path, [], refuse=ID.BOX)
    with pytest.raises(ID.IdleRefused, match="cleared box"):
        rg3.idle_plan(home, meas, "envelope")


# --- playing, yielding ---------------------------------------------------------------------------------------------
def _layer(rg, robot, **kw):
    lay = IL.IdleLayer(rg, robot, spec=SPEC, **kw)
    return lay


def test_a_breath_plays_inside_the_box_with_every_check_and_ends_home(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    lay = _layer(rg, robot)
    rec = lay.step()
    assert rec is not None and rec["ok"], rec.get("why")
    arm_rows, head_rows = _streamed(arm)
    box = ID.box(home, SPEC)
    for rows in (arm_rows, head_rows):
        for r in rows:
            for j, v in r.items():
                lo, hi = box.get(j, (home[j], home[j]))
                assert lo - TOL <= v <= hi + TOL, (j, v, lo, hi)
    assert abs(head_rows[-1][PITCH] - home[PITCH]) < TOL and abs(arm_rows[-1][WRIST] - home[WRIST]) < TOL
    assert min(r[PITCH] for r in head_rows) == pytest.approx(home[PITCH] + AMP[PITCH], abs=1e-3)


def _yield_when(arm, n, flag):
    def on_send(a):
        if len(a.sent) == n:
            flag.set()
    arm.on_send = on_send


@pytest.mark.parametrize("who", ["gesture", "glance"])
def test_a_breath_gives_the_body_up_mid_way_and_goes_home_along_the_rehearsed_rows(vrig, tmp_path, who):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    want = threading.Event()
    kw = {"busy": lambda: "wave" if want.is_set() else None} if who == "gesture" else {"wants_head": want.is_set}
    lay = _layer(rg, robot, **kw)
    mid = int(0.5 * SPEC.period_s / 0.01)  # half-way: the swell's peak
    _yield_when(arm, mid, want)
    rec = lay.step()
    arm.on_send = None
    assert not rec["ok"] and rec["left"] and rec["moved"]
    assert (rec.get("brake") or {}).get("made")
    arm_rows, head_rows = _streamed(arm)
    assert abs(head_rows[-1][PITCH] - home[PITCH]) < TOL and abs(arm_rows[-1][WRIST] - home[WRIST]) < TOL  # home
    # the way home ran along the rehearsed breath at its own pace: far quicker than the played half breath
    back = len(arm_rows) - mid - rec["brake"]["ticks"]
    assert back * 0.01 <= 0.5 * SPEC.rehearse_s * 1.6 + 0.05, back
    assert rg.stopped is None and lay.log[-1]["what"] == "home" and lay.log[-1]["ok"]
    assert lay.step() is None  # and while it is wanted, no breath starts


def test_a_gesture_from_the_runner_waits_for_the_idle_to_give_the_body_back_then_starts_from_home(vrig, tmp_path):
    from roplay.social.gesture_runner import GestureRunner

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    played = []

    def play(clip):  # a gesture: where was the robot when it began?
        played.append(_streamed(arm))
        return types.SimpleNamespace(status="done", say="ok")
    runner = GestureRunner(play, rg.policy)
    lay = _layer(rg, robot, busy=runner.busy)
    runner.play = lay.wrap(runner.play)
    lay.start()
    try:
        t_end = time.monotonic() + 10.0
        while len(arm.sent) < 30 and time.monotonic() < t_end:  # a breath under way
            time.sleep(0.005)
        runner.submit("wave")
        assert runner.wait_idle(10.0)
    finally:
        lay.close(5.0)
        runner.close(1.0)
    arm_rows, head_rows = played[0]
    assert abs(head_rows[-1][PITCH] - home[PITCH]) < TOL and abs(arm_rows[-1][WRIST] - home[WRIST]) < TOL
    assert any(e["what"] == "yield" for e in lay.log)


def test_no_breath_while_a_gesture_holds_the_head_or_its_stop_holds_the_robot(vrig, tmp_path):
    from roplay.runtime.g2.real_gestures import Stopped
    from roplay.social.head_owner import HeadOwner

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    owner = HeadOwner(time.monotonic)
    lay = _layer(rg, robot, head_owner=owner)
    with owner.holding("gesture nod"):
        assert lay.why_not(True) == "head in use: gesture nod" and lay.step() is None
    rg.stopped = Stopped(GP.Plan(R_ARM, 0.01, np.zeros((2, 7)), [], {}, gesture="wave"), 0.5, time.time(), "")
    assert lay.why_not(True) == "a gesture's stop holds the robot" and lay.step() is None
    rg.stopped = None
    with lay.paused("gesture wave"):
        assert lay.step() is None
    assert not arm.sent


def test_a_persons_stop_holds_the_breath_and_it_goes_home_only_after_a_quiet_spell(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    talking = threading.Event()
    now = [0.0]  # (the idle's clock: the rig's time.sleep does not wait)
    lay = _layer(rg, robot, talk=lambda: "the person is talking" if talking.is_set() else None, clock=lambda: now[0])
    mid = int(0.4 * SPEC.period_s / 0.01)
    robot.reflex = lambda now: "stop" if len(arm.sent) >= mid else None
    rec = lay.step()
    robot.reflex = None
    assert rec["abort"]["kind"] == "interrupted" and not rec.get("left")
    assert IL.is_idle_stop(rg.stopped)  # kept: a gesture asked next rewinds home first (M2)
    held = _streamed(arm)[1][-1][PITCH]
    assert abs(held - home[PITCH]) > 0.01
    talking.set()
    for _ in range(5):
        assert lay.step() is None  # still while they talk
    talking.clear()
    assert lay.step() is None  # quiet only just now: still held
    now[0] += SPEC.resume_quiet_s
    back = lay.step()
    assert back is not None and back["ok"] and rg.stopped is None
    assert abs(_streamed(arm)[1][-1][PITCH] - home[PITCH]) < TOL


def test_the_pre_rehearsal_rehearses_from_the_idles_home_while_it_breathes(vrig, tmp_path):
    from roplay.social.gesture_seam import PreRehearse

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    lay = _layer(rg, robot)
    assert lay.home() is None
    lay.plan = rg.idle_plan(home, rg.scene_now(), "envelope")
    lay.playing = True
    off = {**home, PITCH: home[PITCH] + AMP[PITCH]}
    assert lay.home() == home != off
    pre = PreRehearse(rg, robot, rg.scene_now(), {"join_s": 1.0, "nice": 0, "settle_s": 0.0, "refresh_s": 1.0,
                                                  "log_over_s": 1.0}, busy=lambda: False)
    pre.pose = lay.home
    asked = []
    rg.cleared = lambda: ["wave"]
    rg.phased = lambda name: None
    rg._cached = lambda name, meas, joints, klass, reuse=True: (asked.append(joints) or ({"verdict": "pass"}, None))
    pre.pass_once()
    assert asked and all(asked[0][j] == v for j, v in home.items())


# --- the glance's need ----------------------------------------------------------------------------------------------
def test_the_glance_wants_the_head_only_once_the_conversation_is_quiet():
    from roplay.orchestrator.sight import SightLane

    states = []
    lane = SightLane(types.SimpleNamespace(), lambda: None, states=lambda: list(states), out=None)
    q = lane.policy.quiet_after_s
    assert lane.wants_head(0.0)  # nobody has talked: the glance watches
    states.append("speaking")
    assert not lane.wants_head(1.0)
    lane.sched.busy(1.0)
    states.clear()
    assert not lane.wants_head(1.0 + q / 2) and lane.wants_head(1.0 + q)


# --- on for the social session only --------------------------------------------------------------------------------
def test_the_idle_is_on_for_the_social_session_and_off_for_every_other(monkeypatch):
    from roplay.runtime.g2.real_gestures import load_character_config
    from roplay.social.session_live import load_session_config

    monkeypatch.delenv("ROPLAY_IDLE", raising=False)
    char = load_character_config()
    assert char["idle"]["enabled"] is False  # every user of the gesture player: off
    assert IL.switch({}, char) is False  # a session that says nothing (the table session)
    assert IL.switch(load_session_config(), char) is True  # the social session: on
    monkeypatch.setenv("ROPLAY_IDLE", "0")
    assert IL.switch(load_session_config(), char) is False
    monkeypatch.setenv("ROPLAY_IDLE", "1")
    assert IL.switch({}, char) is True
    # no real gesture player (the twin's body lane): no idle, whatever the switch
    s = types.SimpleNamespace(gestures=types.SimpleNamespace(handle=types.SimpleNamespace()), brain=None)
    assert IL.attach(s, load_session_config()) is None


def test_only_the_social_session_attaches_the_idle():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "roplay"
    users = sorted(str(p.relative_to(root)) for p in root.rglob("*.py")
                   if re.search(r"import idle_layer|idle_layer import", p.read_text()) and p.name != "idle_layer.py")
    assert users == ["social/session_live.py"], users


# --- the twin ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("world", ["open", "table"])
def test_in_the_twin_the_box_and_the_breath_pass_and_every_row_stays_in_the_box(world):
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import worlds as W

    rg, rest = _twin_rg(C.load_config())
    spec = ID.IdleSpec.from_config(rg.char)
    p = rg.idle_plan(rest, W.table_meas(world, 0), "envelope")
    assert not ID.out_of_box(p.played.names, p.played.q, rest, spec, float(rg.cfg["start_tol_rad"]))
    assert p.played.duration_s == pytest.approx(spec.period_s, abs=0.05)
    assert p.fast.duration_s <= 2 * 0.5 * 1.3  # a yield's way home: about half of it


# --- the factory's good-motion check (plan §2.6) ---------------------------------------------------------------------
BELL_SIGMA = 0.25  # of the move's half-length: under 20 % of each half above 90 % of the peak (0.92 sigma wide)
RAMP = 20  # samples of a trapezoid's ramps (the rest of it at one speed: our joint-line ways)


def _min_jerk(n):
    s = np.linspace(0.0, 1.0, n)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def test_good_motion_passes_a_bell_and_catches_a_stop_and_a_plateau():
    from roplay.factory.gesture import good_motion as G

    dt, n = 0.01, 150
    names = ["idx11_head_joint1", "idx13_head_joint3"]
    there = np.outer(_min_jerk(n), [0.3, 0.2])
    back = there[::-1]
    # one bell-shaped move (a raise: the speed a Gaussian, as the vendor's peaked raises): no stop, no plateau
    t = np.linspace(-1.0, 1.0, 2 * n)
    v = np.exp(-0.5 * (t / BELL_SIGMA) ** 2)
    bell = np.outer(np.cumsum(v) / np.sum(v), [0.3, 0.2])
    s = G.score(names, bell, dt, transports=(n, n))
    assert s["pass"], s["fails"]
    still = np.repeat(there[-1:], 40, axis=0)  # a stop between the way there and back
    s = G.score(names, np.vstack([there, still, back]), dt, transports=(n, n + 40))
    assert not s["pass"] and s["no_stop"]["stops"] == 1 and s["no_stop"]["stop_s"] >= 0.3
    assert G.score(names, np.vstack([there, still, back]), dt, transports=(n, n + 40), holds=[(n - 15, n + 55)])[
        "no_stop"]["stops"] == 0  # (a declared hold, with the slow ends of the moves into and out of it, is no stop)
    up = np.linspace(0.0, 1.0, RAMP)
    v = np.concatenate([up, np.ones(2 * n - 2 * RAMP), up[::-1]])  # a constant-speed move: a plateau
    lin = np.outer(np.cumsum(v) / np.sum(v), [0.3, 0.2])
    s = G.score(names, lin, dt, transports=(n, n))
    assert any("plateaus" in f for f in s["fails"]), s


@needs_vendor
def test_the_vendor_wave_scores_as_the_vendor_comparison_measured_it():
    import yaml

    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import good_motion as G
    from roplay.factory.gesture.timing import decode

    p = yaml.safe_load((VENDOR / "vendor_wave_one_hand.yaml").read_text())["params"]
    M, fps = decode(p["motion"]["track"]), float(p["motion"]["fps"])
    cut = C.cut_phases(decode(p["knots"]), float(p["tape_hz"]))
    r = fps / float(p["tape_hz"])
    s = G.score(list(p["joints"]), M, 1.0 / fps, transports=(int(cut.ready * r), int(cut.relax * r)), wave=True)
    assert s["pass"], s["fails"]
    # vendor_vs_ours_motion_1212.md: 0 interior stops, LDLJ -11.4, palm 0.96, hand +0.24 up / +0.44 forward
    assert s["no_stop"]["stops"] == 0 and s["bell"]["ldlj"] == pytest.approx(-11.4, abs=0.2)
    assert s["palm"]["palm_forward"] == pytest.approx(0.96, abs=0.02)
    assert s["palm"]["hand_up_m"] == pytest.approx(0.24, abs=0.02) and s["palm"]["hand_fwd_m"] == pytest.approx(0.44, abs=0.04)


@pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")
def test_the_factory_gate_scores_our_wave_against_the_vendors_and_enforce_fails_it(monkeypatch):
    from roplay.factory.gesture import gate as GT
    from roplay.factory.gesture import worlds as W
    from roplay.factory.planner.stages import read_manifest

    m = read_manifest(FACTORY / "wave.yaml")
    row = GT.run_case(m, "open", W.REFERENCE)
    st = row["style"]
    assert st is not None and not st["pass"] and st["palm"]["palm_forward"] < 0.9  # the 43 deg-off palm
    assert any(f.startswith("palm") for f in st["fails"]) and any("plateaus" in f for f in st["fails"])
    # the gate: scored (default) -- the verdict unchanged; enforced -- a clip that does not pass fails
    rows = [{**row, "world": "open", "start": W.REFERENCE, "ok": True, "safe": True}]
    monkeypatch.setattr(GT, "run_case", lambda *a, **k: dict(rows[0]))
    monkeypatch.setattr(GT.W, "cases", lambda worlds: [("open", W.REFERENCE)] if worlds else [])
    monkeypatch.setattr(GT, "largest", lambda p: None)
    scored = GT.evaluate(m, ["open"])
    assert scored["style"] is not None and not scored["style"]["pass"] and scored["verdict"] == "pass"
    enforced = GT.evaluate(m, ["open"], style=GT.STYLE_ENFORCE)
    assert enforced["verdict"] == "fail" and "style" in enforced["reason"]


def test_attach_wires_the_hand_offs_on_the_real_player(vrig, tmp_path, monkeypatch):
    from roplay.social.gesture_seam import PreRehearse
    from roplay.social.gesture_runner import GestureRunner
    from roplay.social.session_live import load_session_config

    monkeypatch.delenv("ROPLAY_IDLE", raising=False)
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg, home = _rg(robot, tmp_path, [])
    inner = rg.play
    runner = GestureRunner(lambda c: None, rg.policy)
    pre = PreRehearse(rg, robot, rg.scene_now(), {"join_s": 1.0, "nice": 0, "settle_s": 0.0, "refresh_s": 1.0,
                                                  "log_over_s": 1.0}, busy=lambda: False)
    sess = types.SimpleNamespace(gestures=types.SimpleNamespace(handle=rg, pre=pre), brain=types.SimpleNamespace(
        runner=runner), robot=robot, sight=None, reflex=None, head_owner=None)
    idle = IL.attach(sess, load_session_config())
    try:
        assert idle is not None and pre.pose == idle.home and rg.play is not inner
        idle.on = False  # (nothing breathes in this test: only the wiring)
    finally:
        idle.close(2.0)
        runner.close(1.0)
