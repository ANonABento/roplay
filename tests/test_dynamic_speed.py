"""Phase-based, human-like arm speed (roplay.robot.speed_policy, roplay.motion.timing classes, docs/research/
dynamic_speed.md) and the lookahead's adaptive lead (roplay/runtime/g2/lead_adapt.py). Quick: no twin scene."""

import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from roplay.embodiment.profile import HARD_CEILING_RAD_S, load_profile
from roplay.motion import timing
from roplay.robot import speed_policy
from roplay.robot.safety import step_violations
from roplay.robot.speed_cap import current_cap, current_link_limit

ROOT = Path(__file__).resolve().parents[1]
P = load_profile("agibot_g2_omnipicker")
OP = P.model_copy(update={"speed_caps": P.speed_caps.model_copy(update={"operator_link_speed_m_s": 0.5})})


class Bot:
    """Enough of a robot for the speed rules: a profile, no governor, the operator flag."""

    def __init__(self, profile=P, operator=False):
        self.profile, self.operator_only, self.speed_cap = profile, operator, None

    def now(self):
        return 0.0


# --- 1. one source of truth ----------------------------------------------------------------------------------
MOTION_FILES = ["roplay/motion/timing.py", "roplay/motion/grab.py", "roplay/motion/cartesian.py",
                "roplay/motion/jointplan.py", "roplay/robot/safety.py", "roplay/robot/speed_cap.py",
                "roplay/robot/speed_policy.py", "roplay/robot/fake.py", "roplay/sim/robot.py", "roplay/sim/skills.py",
                "roplay/runtime/g2/real_g2.py", "roplay/runtime/g2/g2common.py", "roplay/runtime/g2/home.py",
                "roplay/runtime/g2/gpu_gate.py", "roplay/runtime/g2/arm_response.py",
                "roplay/runtime/navigation/trip.py", "roplay/runtime/navigation/real_base.py"]
MOTION_FILES += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "roplay" / "sim").glob("skills_*.py"))  # skills.py's parts
MOTION_FILES += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "roplay" / "motion").glob("grab_*.py"))  # grab.py's parts
LITERAL_CAP = re.compile(r"(MAX_VEL|max_vel|GO_VEL|vmax|cap|vel)\s*[=(,:]\s*0\.3\b|min\(0\.3|accel_rad_s2\"?,\s*0\.5")


def test_no_literal_speed_caps_in_motion_paths():
    bad = []
    for f in MOTION_FILES:
        for i, line in enumerate((ROOT / f).read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if LITERAL_CAP.search(code):
                bad.append(f"{f}:{i}: {line.strip()}")
    assert not bad, "literal speed caps (take them from the profile):\n" + "\n".join(bad)
    timing_cfg = (ROOT / "configs" / "motion_timing.yaml").read_text().splitlines()
    assert not any(x.startswith("accel_rad_s2") for x in timing_cfg)  # (the accel moved to the profile)


def test_the_thor_mirrors_agree_with_the_profile():
    from roplay.runtime.g2 import g2math

    assert g2math.NEAR_VEL == P.control.max_joint_vel_rad_s
    assert g2math.HARD_CEILING == HARD_CEILING_RAD_S == 2.0
    src = (ROOT / "roplay/runtime/g2/g2common.py").read_text()
    # (12-12: the stop test's ramp goes up to the vendor's fastest rated arm joint, the evidence for a higher ceiling;
    # tests/test_vendor_envelope.py pins g2math.RAMP_CEILING to the profile)
    assert "MAX_VEL = NEAR_VEL" in src and "RAMP_MAX_VEL = RAMP_CEILING" in src


def test_profile_values_and_validation(tmp_path):
    import yaml

    sc = P.speed_classes
    assert (sc.transit.vel_rad_s, sc.approach.vel_rad_s, sc.contact.vel_rad_s) == (1.5, 0.4, 0.2)  # 12-08 user: human speed or faster (1.5 passed the stop test with lookahead)
    assert (sc.transit.accel_rad_s2, sc.approach.accel_rad_s2, sc.near_accel_rad_s2) == (2.0, 1.0, 0.5)
    assert P.speed_caps.near_link_speed_m_s == 0.25 and P.speed_caps.operator_link_speed_m_s == 1.5  # set 12-08 (user: 1.0), raised 12-14 (user: 1.5)
    d = yaml.safe_load((ROOT / "configs/robots/agibot_g2_omnipicker.yaml").read_text())
    for bad in ({"transit": {"vel_rad_s": 2.5, "accel_rad_s2": 2.0}},  # above the code's ceiling
                {"approach": {"vel_rad_s": 1.8, "accel_rad_s2": 1.0}}):  # out of order
        dd = yaml.safe_load(yaml.safe_dump(d))
        dd["speed_classes"].update(bad)
        f = tmp_path / "bad.yaml"
        f.write_text(yaml.safe_dump(dd))
        with pytest.raises(ValueError):
            load_profile(f)


# --- 2. NEAR / CLEAR / operator-only -------------------------------------------------------------------------
def test_near_keeps_todays_numbers():
    b = Bot()
    lim = timing.limits_for(b)
    assert current_cap(b) == 0.3 and current_link_limit(b) == 0.25 and lim.cap == 0.3
    v = {n: lim.of(n) for n in ("transit", "approach", "contact")}
    assert v["transit"][0] == pytest.approx(0.3 * 0.95) and v["approach"][0] == pytest.approx(0.3 * 0.95)
    assert v["contact"][0] == pytest.approx(0.2 * 0.95)
    assert all(a == 0.5 for _, a, _ in v.values())  # near_accel_rad_s2 (the old motion_timing accel)
    assert v["transit"][2] == pytest.approx(1.0)  # TCP caps exactly as written at NEAR
    old = timing.limits(P)
    assert (old.vel, old.acc, old.cap) == (pytest.approx(0.285), 0.5, 0.3)  # the default class at NEAR = before


def test_operator_only_runs_the_class_speeds_under_its_link_limit(monkeypatch, capsys):
    monkeypatch.setenv(speed_policy.OPERATOR_ENV, "1")
    unset = P.model_copy(update={"speed_caps": P.speed_caps.model_copy(update={"operator_link_speed_m_s": None})})
    with pytest.raises(ValueError, match="operator_link_speed_m_s"):
        speed_policy.operator_only(unset)  # no value set: refuses
    assert speed_policy.operator_only(OP) is True
    assert "OPERATOR-ONLY" in capsys.readouterr().out  # loud
    b = Bot(OP, operator=True)
    lim = timing.limits_for(b)
    assert current_cap(b) == 1.5 and current_link_limit(b) == 0.5
    assert lim.of("transit")[:2] == (pytest.approx(1.5 * 0.95), 2.0)
    assert lim.of("approach")[:2] == (pytest.approx(0.38), 1.0)
    assert lim.of("contact")[:2] == (pytest.approx(0.19), 1.0)
    monkeypatch.setenv(speed_policy.OPERATOR_ENV, "0")
    assert speed_policy.operator_only(OP) is False


def test_clear_governor_uses_the_class_speeds():
    from roplay.robot.speed_cap import SpeedGovernor, WatchReading

    g = SpeedGovernor.from_profile(P, lambda now: WatchReading(now, 50.0, 50.0))
    assert g.clear == P.speed_classes.transit.vel_rad_s
    t = 0.0
    for _ in range(int(4.0 * 100)):
        t += 0.01
        g.update(t)
    b = Bot()
    b.speed_cap, b.now = g, (lambda: t)
    assert g.target == "clear" and current_cap(b) == pytest.approx(1.5) and speed_policy.mode(b) == "clear"
    assert timing.limits_for(b).of("transit")[1] == 2.0


def test_the_hard_ceiling_is_never_exceeded():
    q0, q1 = {"j": 0.0}, {"j": 0.025}  # 2.5 rad/s in 10 ms
    fast = P.model_copy(update={"control": P.control.model_copy(update={"max_joint_vel_clear_rad_s": 5.0})})
    assert step_violations(fast, q0, q1, 0.01, cap_rad_s=5.0)  # refused: over 2.0 whatever the caps say
    assert not step_violations(fast, q0, {"j": 0.0199}, 0.01, cap_rad_s=5.0)
    b = Bot(fast, operator=True)
    assert current_cap(b) == HARD_CEILING_RAD_S
    assert max(v for _, v, _, _ in timing.limits_for(b).classes) <= HARD_CEILING_RAD_S


def _twin_copy(vel=3.6):
    """What RallyTwin(vel_override=vel) builds: an in-memory copy carrying the twin-only marker."""
    return P.model_copy(update={"control": P.control.model_copy(update={"max_joint_vel_rad_s": vel,
                                                                         "twin_vel_override": vel})})


def test_only_a_twin_copy_lifts_the_ceiling():
    """The shared checks (safety / speed_policy / speed_cap) run a twin's simulated faster arm only on the
    twin-only marker; the same raised cap without it stays under the code's 2.0."""
    from roplay.embodiment.profile import speed_ceiling

    q0, q1 = {"j": 0.0}, {"j": 0.025}  # 2.5 rad/s in 10 ms
    tw = _twin_copy()
    assert speed_ceiling(P) == HARD_CEILING_RAD_S == 2.0 and speed_ceiling(tw) == 3.6
    assert not step_violations(tw, q0, q1, 0.01, cap_rad_s=3.6)
    assert current_cap(Bot(tw)) == 3.6 and speed_policy.session_top(tw) == 3.6
    assert speed_policy.class_limits(tw, 3.6)["transit"][0] == P.speed_classes.transit.vel_rad_s  # classes unchanged
    raised = P.model_copy(update={"control": P.control.model_copy(update={"max_joint_vel_rad_s": 3.6})})  # no marker
    assert step_violations(raised, q0, q1, 0.01, cap_rad_s=3.6) and current_cap(Bot(raised)) == HARD_CEILING_RAD_S


def test_a_profile_file_or_dict_carrying_the_twin_marker_is_refused(tmp_path):
    import yaml

    from roplay.embodiment.profile import EmbodimentProfile

    d = yaml.safe_load((ROOT / "configs/robots/agibot_g2_omnipicker.yaml").read_text())
    d["control"]["twin_vel_override"] = 3.6
    f = tmp_path / "marked.yaml"
    f.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match="twin-only"):
        load_profile(f)
    with pytest.raises(ValueError, match="twin-only"):
        EmbodimentProfile.model_validate(d)
    for y in (ROOT / "configs" / "robots").glob("*.yaml"):  # no profile on disk carries it
        assert "twin_vel_override" not in y.read_text(), y


def test_the_thor_servo_never_reads_the_twin_marker():
    """The Thor's Servo clips at its own code constant (g2math.HARD_CEILING = 2.0), whatever any profile says."""
    for f in ("roplay/runtime/g2/g2common.py", "roplay/runtime/g2/g2math.py"):
        src = (ROOT / f).read_text()
        assert "twin_vel_override" not in src and "speed_ceiling" not in src, f


# --- 3. classes per segment ----------------------------------------------------------------------------------
def test_tail_classes_mark_the_homing_in():
    poses = [((x, 0.0, 0.0), (1, 0, 0, 0)) for x in np.linspace(0.0, 0.40, 41)]  # 1 cm apart, 40 cm
    c = timing.tail_classes(poses, 0.10)
    assert c[:30] == ["transit"] * 30 and c[30:] == ["approach"] * 10
    assert timing.tail_classes(poses[::40], 0.10) == ["transit"]  # one long segment: its start decides
    assert timing._class_runs(c, 40, "approach") == [["transit", 30], ["approach", 10]]


def _line(n=200, total=1.2):
    s = np.linspace(0.0, total, n)
    return np.stack([s, 0.5 * s], axis=1)


def test_each_segment_runs_its_class_and_joins_smoothly():
    b = Bot(OP, operator=True)
    lim = timing.limits_for(b)
    Q = _line()
    k = 150  # the last quarter approach
    classes = ["transit"] * k + ["approach"] * (len(Q) - 1 - k)
    S = timing.time_path(Q, lim, classes=classes)
    v = np.abs(np.diff(np.vstack([Q[:1], S]), axis=0)).max(axis=1) / lim.dt
    assert v.max() <= lim.of("transit")[0] + 1e-6 and v.max() > 0.8  # transit runs near its class speed
    # where the approach part begins on the path, and a jerk window later: no faster than approach
    lead = np.abs(S[:, 0])
    i_app = int(np.searchsorted(lead, Q[k, 0]))
    w = int(round(lim.jerk_time / lim.dt))
    assert v[i_app + w // 2:].max() <= lim.of("approach")[0] * 1.02
    # no stop between the classes (human-like: one motion), and a bounded acceleration everywhere
    assert v[w:-w].min() > 0.05  # (the ends ramp from / to rest over the jerk window)
    a = np.abs(np.diff(v)) / lim.dt
    assert a.max() <= lim.of("transit")[1] * 1.05
    # vs all-approach: the transit part saves time
    slow = timing.time_path(Q, lim, classes="approach")
    assert len(S) < 0.72 * len(slow)  # (1.2 rad: 2.6 s vs 3.8 s; 12-08: the approach no longer borrows transit speed)


def test_tcp_caps_scale_with_the_class_and_stay_at_near():
    Q = _line(50, 0.3)
    caps = np.full(len(Q) - 1, 0.05)  # a TCP cap expressed as ds/dt, written for the NEAR cap
    near = timing.limits_for(Bot())
    op = timing.limits_for(Bot(OP, operator=True))
    t_near = len(timing.time_path(Q, near, caps, classes="transit"))
    t_op = len(timing.time_path(Q, op, caps, classes="transit"))
    t_near_contact = len(timing.time_path(Q, near, caps, classes="contact"))
    assert t_op < 0.5 * t_near  # x (1.0 / 0.3)
    assert t_near_contact > t_near  # contact under NEAR: (0.2 / 0.3) of the written cap
    old = timing.time_path(Q, timing.limits(P), caps)  # the default class at NEAR: today's timing
    assert len(old) == len(timing.time_path(Q, near, caps, classes="approach"))


# --- 4. lookahead: on with fast classes, the tube unchanged, the lead from settings -----------------------
def test_lookahead_defaults_and_tube():
    assert speed_policy.lookahead_default(P, operator=False, env={}) is None
    assert speed_policy.lookahead_default(OP, operator=True, env={}) == "uniform"
    assert speed_policy.lookahead_default(OP, operator=True, env={"ROPLAY_LOOKAHEAD": "0"}) is None  # (env rules)
    from roplay.runtime.g2.real_g2 import TUBE_RAD_MAX, tube_rad_from_env

    assert TUBE_RAD_MAX == 0.10 and tube_rad_from_env({}) == 0.10  # the tube unchanged (and tighten-only: B4 audit)
    from roplay.runtime.g2 import arm_lookahead as LA

    assert LA.taus(["idx61_arm_r_joint1"], "1", lead=0.05) == [0.05]
    assert LA.taus(["idx61_arm_r_joint1"], "1", lead=0.5) == [LA.TAU_MAX]  # the code's ceiling
    assert LA.taus(["idx61_arm_r_joint1"], "1") == [LA.TAU_UNIFORM] == [P.lookahead.lead_s]


def test_advance_still_checks_every_limit_with_a_learned_lead():
    from roplay.runtime.g2 import arm_lookahead as LA

    lim = timing.limits_for(Bot(OP, operator=True))
    S = timing.time_path(_line(), lim, classes="transit")
    Q = np.vstack([_line()[:1], S])
    C, Pp, info = LA.advance(Q, lim.dt, [0.14, 0.14], cap_step=lim.cap * lim.dt,
                             acc_step=2.0 * lim.dt * lim.dt)
    steps = np.abs(np.diff(C, axis=0)).max()
    assert steps <= lim.cap * lim.dt + 1e-9  # a longer lead never raises a step over the cap
    assert np.allclose(C[-1], Q[-1])


# --- 5. the adaptive lead ------------------------------------------------------------------------------------
NAMES = ["idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx64_arm_r_joint4"]


def _est(tmp_path, env=None, spec=None):
    from roplay.runtime.g2 import lead_adapt

    logs = []
    e = lead_adapt.LeadEstimator(spec or P.lookahead, "g2test", NAMES, data_dir=str(tmp_path), log=logs.append,
                                 env=env or {})
    return e, logs


@pytest.mark.parametrize("delay", [0.060, 0.100])
def test_lead_converges_to_the_arms_delay(tmp_path, delay):
    from roplay.runtime.g2 import lead_adapt

    e, logs = _est(tmp_path)
    lead_adapt.simulate_delay(e, NAMES, delay, speeds=(0.4, 0.8, 0.6), seconds=3.0)
    for n in NAMES:
        assert e.base[n] == pytest.approx(delay, abs=0.004), n
    assert logs and all("[lead]" in x for x in logs)  # every change logged
    assert e.save() and (tmp_path / "lookahead_lead.json").exists()
    e2, logs2 = _est(tmp_path)  # the next session starts from it
    assert e2.base[NAMES[0]] == pytest.approx(e.base[NAMES[0]], abs=1e-5) and "learned" in e2.source


def test_lead_ignores_unclean_ticks_and_stays_in_bounds(tmp_path):
    e, _ = _est(tmp_path)
    before = dict(e.base)
    # a hold / clip / contact flag: not clean, nothing learned (a huge apparent lag)
    assert e.observe(NAMES, [0.0] * 3, [0.01] * 3, [0.01] * 3, [-1.0] * 3, 0.01, clean=False) == 0
    assert e.base == before
    # slow (under adapt_min_speed) or speeding up: no sample
    assert e.observe(NAMES, [0.0] * 3, [0.001] * 3, [0.001] * 3, [0.0] * 3, 0.01, clean=True) == 0
    assert e.observe(NAMES, [0.0] * 3, [0.01] * 3, [0.002] * 3, [0.0] * 3, 0.01, clean=True) == 0
    # a crazy lag (the arm 1 rad behind at 1 rad/s): clamped to the bounds, however many samples
    for _ in range(2000):
        e.observe(NAMES, [0.0] * 3, [0.01] * 3, [0.01] * 3, [-1.0] * 3, 0.01, clean=True)
    assert all(e.base[n] == pytest.approx(P.lookahead.bounds_s[1], abs=1e-4) for n in NAMES)
    for _ in range(2000):  # ahead of its command: clamped below
        e.observe(NAMES, [0.0] * 3, [0.01] * 3, [0.01] * 3, [0.5] * 3, 0.01, clean=True)
    assert all(e.base[n] == pytest.approx(P.lookahead.bounds_s[0], abs=1e-4) for n in NAMES)
    assert all(P.lookahead.bounds_s[0] <= e.lead(n, v) <= P.lookahead.bounds_s[1] for n in NAMES for v in (0, 1, 2))


def test_lead_freeze_switch_uses_the_profile(tmp_path):
    from roplay.runtime.g2 import lead_adapt

    e, _ = _est(tmp_path, env={"ROPLAY_LEAD_FREEZE": "1"})
    lead_adapt.simulate_delay(e, NAMES, 0.10)
    assert e.frozen and e.base == e.profile_base and e.save() is None
    assert e.base["idx62_arm_r_joint2"] == 0.080 and e.lead("idx65_arm_r_joint5") == 0.0
    e2, _ = _est(tmp_path, spec=P.lookahead.model_copy(update={"adapt": False}))
    assert e2.frozen


def test_lead_shape_over_speed():
    e = types.SimpleNamespace()
    from roplay.runtime.g2 import lead_adapt

    f = lead_adapt.speed_factor
    assert f(P.lookahead, 0.5) == pytest.approx(1.0) and f(P.lookahead, 1.6) == pytest.approx(0.100 / 0.078)
    est = lead_adapt.LeadEstimator(P.lookahead, "x", NAMES, env={"ROPLAY_LEAD_FREEZE": "1"})
    assert est.taus(NAMES, 1.6) == [pytest.approx(0.077 * 0.100 / 0.078)] * 3  # the median joint, uniform
    del e


# --- 6. the Thor's Servo: the session cap needs its flag, never above the ceiling ---------------------------
@pytest.fixture
def g2c(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(str(ROOT / "roplay" / "runtime" / "g2"))
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate as flat

    monkeypatch.setattr(flat, "DIR", str(tmp_path))
    monkeypatch.setattr(g2common, "positions", lambda robot, names: [0.0 for _ in names])
    monkeypatch.setattr(g2common, "safe_limits", lambda robot: {"j": (-3.0, 3.0)})
    yield g2common
    flat.release_motion()
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)


def test_servo_session_cap(g2c, monkeypatch):
    sent = []
    robot = types.SimpleNamespace(joint_servo_control=lambda req: sent.append(list(req.joint_positions)) or 0)
    s = g2c.Servo(robot, ["j"], max_vel=5.0, rate=100.0)
    assert s.ceiling() == 0.3
    monkeypatch.delenv("ROPLAY_OPERATOR_ONLY", raising=False)
    with pytest.raises(ValueError):
        s.allow_session_cap(1.0)  # no flag in this process
    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")
    with pytest.raises(ValueError):
        s.allow_session_cap(2.5)  # over the hard ceiling
    s.allow_session_cap(1.0)
    s.max_step = 1.0 / 100
    assert s.ceiling() == 1.0
    s.send([1.0])
    assert sent[-1][0] == pytest.approx(0.01)
    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "0")  # the flag gone: back to the NEAR rule at once
    assert s.ceiling() == 0.3
    s.send([1.0])
    assert sent[-1][0] - sent[-2][0] == pytest.approx(0.003)
