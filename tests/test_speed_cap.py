"""Two-cap joint speed (roplay.robot.speed_cap), twin only: NEAR by default and whenever the person
watch is unsure; CLEAR only when it positively sees nobody inside reach + the separation distance.
The faster caps here (1.0 / 2.0 rad/s) are twin parameters; the robot's profile keeps 0.3 for both."""

import math

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.robot.speed_cap import (Retimer, Separation, SpeedGovernor, StopModel, WatchReading, clear_radius_m,
                                    current_cap, link_step_fn, path_distance, separation_m)

P = load_profile("agibot_g2_omnipicker")
RATE = P.control.joint_servo_rate_hz
DT = 1.0 / RATE


class ScriptedWatch:
    """A person watch for tests: nobody until `walk_in` (robot time), then someone at `at_m`."""

    def __init__(self, nearest=math.inf, covers=math.inf, walk_in=math.inf, at_m=0.5, healthy=True, lag=0.0):
        self.nearest, self.covers, self.walk_in, self.at_m, self.healthy, self.lag = nearest, covers, walk_in, at_m, healthy, lag

    def __call__(self, now):
        d = self.at_m if now >= self.walk_in else self.nearest
        return WatchReading(now - self.lag, d, self.covers, self.healthy)


def _gov(clear=1.0, brake=5.0, watch=None, hold=0.0):
    stop = StopModel(brake, 0.07, 2.14)
    return SpeedGovernor(0.3, clear, stop, Separation(), RATE, hold_s=hold, stale_s=0.2, watch=watch)


def _run(gov, t0, secs):
    t = t0
    for _ in range(int(round(secs * RATE))):
        t += DT
        gov.update(t)
    return t


# --- the profile: defaults keep today's one cap --------------------------------------------------------------
def test_profile_defaults_keep_one_cap_of_0_3():
    assert P.control.max_joint_vel_rad_s == 0.3 and P.control.clear_cap() == 0.3
    g = SpeedGovernor.from_profile(P, ScriptedWatch())  # a watch that sees nobody, forever
    _run(g, 0.0, 5.0)
    assert g.limit == 0.3 and g.target == "near" and "one cap" in g.why


def test_profile_rejects_a_clear_cap_below_near(tmp_path):
    import yaml

    d = yaml.safe_load(open("configs/robots/agibot_g2_omnipicker.yaml"))
    d["control"]["max_joint_vel_clear_rad_s"] = 0.2
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_profile(f)


# --- when the watch is unsure: NEAR ----------------------------------------------------------------------------
@pytest.mark.parametrize("watch, why", [
    (None, "no person watch"),
    (lambda now: None, "no reading"),
    (ScriptedWatch(lag=0.5), "stale"),
    (ScriptedWatch(healthy=False), "unhealthy"),
    (ScriptedWatch(covers=1.6), "the watch sees 1.60 m"),
    (ScriptedWatch(nearest=2.0), "someone 2.00 m"),
    (lambda now: 1 / 0, "failed"),
])
def test_an_unsure_stale_or_absent_watch_keeps_near(watch, why):
    g = _gov(clear=2.0, watch=watch)
    _run(g, 0.0, 3.0)
    assert g.limit == 0.3 and g.target == "near" and why in g.why, g.why


def test_clear_only_after_the_hold_then_ramps_at_the_braking_rate():
    g = _gov(clear=1.0, brake=5.0, watch=ScriptedWatch(), hold=1.0)
    t = _run(g, 0.0, 0.99)
    assert g.limit == 0.3 and "of 1.0 s" in g.why
    lims = []
    for _ in range(30):
        t += DT
        lims.append(g.update(t))
    assert g.target == "clear" and lims[-1] == 1.0
    assert max(np.diff([0.3] + lims)) <= 5.0 * DT + 1e-12


@pytest.mark.parametrize("brake", [5.0, 25.0])
def test_someone_walking_in_drops_the_cap_on_the_next_tick(brake):
    w = ScriptedWatch()
    g = _gov(clear=2.0, brake=brake, watch=w)
    t = _run(g, 0.0, 1.0)
    assert g.limit == 2.0
    w.walk_in = t + DT  # seen at the next tick
    t += DT
    first = g.update(t)
    assert g.target == "near" and first == pytest.approx(2.0 - brake * DT)  # falling from this tick on
    lims = [first]
    while lims[-1] > 0.3:
        t += DT
        lims.append(g.update(t))
    assert len(lims) == math.ceil((2.0 - 0.3) / (brake * DT) - 1e-9)  # no faster than the braking rate
    assert min(np.diff([2.0] + lims)) >= -brake * DT - 1e-12


# --- the stop and separation model -------------------------------------------------------------------------------
def test_stop_model_and_separation_distance():
    for brake in (5.0, 25.0):
        s = StopModel(brake, 0.07, 2.14)
        d = [s.stop_distance_m(v) for v in (0.3, 0.5, 1.0, 2.0)]
        assert d == sorted(d) and d[0] > 0
        assert s.stop_distance_m(1.0) == pytest.approx(2.14 * (0.07 + 1.0 / (2 * brake)))
    slow, fast = StopModel(5.0, 0.07, 2.14), StopModel(25.0, 0.07, 2.14)
    assert clear_radius_m(slow, Separation(), 2.0, DT) > clear_radius_m(fast, Separation(), 2.0, DT)
    # S_p = v_h (T_r + T_s) + v_r T_r + S_s + C + Z_d + Z_r
    sep, v = Separation(), 1.0
    t_r = sep.watch_latency_s + DT
    exp = (1.6 * (t_r + fast.stop_time_s(v)) + 2.14 * v * t_r + fast.stop_distance_m(v) + 0.2 + 0.1 + 0.05)
    assert separation_m(fast, sep, v, DT) == pytest.approx(exp)
    # a measured stop worse than the model wins, and bounds slower caps; above it, it scales up
    m = StopModel(25.0, 0.07, 2.14, measured=((1.0, 0.6, 0.5),))
    assert m.stop_distance_m(1.0) == 0.6 and m.stop_distance_m(0.5) == 0.6 and m.stop_time_s(1.0) == 0.5
    assert m.stop_distance_m(2.0) == pytest.approx(2.4)


# --- retiming: same path, slower ---------------------------------------------------------------------------------
def _min_jerk_line(q0, q1, peak):
    dist = float(np.max(np.abs(q1 - q0)))
    n = max(2, math.ceil(1.875 * dist / peak * RATE))
    s = np.arange(n + 1) / n
    a = s ** 3 * (10 - 15 * s + 6 * s * s)
    return q0 + a[:, None] * (q1 - q0)


def test_the_retimer_plays_the_plan_at_its_own_timing_when_the_cap_allows():
    path = _min_jerk_line(np.zeros(3), np.array([0.6, -0.3, 0.2]), 0.95)
    rt = Retimer(path, RATE, accel=25.0)
    out = [rt.next(1.0) for _ in range(len(path) + 50) if not rt.done]
    assert len(out) <= len(path) + 3  # (a tick or two of ease-in at most)
    assert np.allclose(out[-1], path[-1])


@pytest.mark.parametrize("brake", [5.0, 25.0])
def test_retimed_move_slows_on_the_envelope_and_stays_on_its_path(brake):
    w = ScriptedWatch()
    g = _gov(clear=1.0, brake=brake, watch=w)
    t = _run(g, 0.0, 0.5)
    path = _min_jerk_line(np.zeros(4), np.array([0.8, -0.5, 0.3, 0.6]), 0.95)
    rt = Retimer(path, RATE, accel=g.decel)
    q_prev, speeds, caps = path[0], [], []
    k = 0
    while not rt.done:
        if k == len(path) // 2:
            w.walk_in = t  # mid-move, at full speed
        cap = g.limit_at(t)
        q = rt.next(cap)
        speeds.append(float(np.max(np.abs(q - q_prev))) * RATE)
        caps.append(cap)
        assert path_distance(path, q) < 0.01  # on the path (the 100 mrad tube holds with room to spare)
        q_prev, t, k = q, t + DT, k + 1
        g.update(t)
    assert all(s <= c + 1e-9 for s, c in zip(speeds, caps))
    i = len(path) // 2
    assert speeds[i - 1] > 0.8 and caps[i + 1] < 1.0  # was fast; the cap fell from the next tick
    assert min(np.diff(speeds[i - 1:])) >= -brake * DT - 1e-6  # braking no harder than the measured rate
    assert max(speeds[i + math.ceil(0.7 / (brake * DT)) + 1:]) <= 0.3 + 1e-9  # at near after the ramp
    assert np.allclose(q_prev, path[-1])


def test_the_retimer_keeps_link_points_under_a_cartesian_limit():
    from roplay.sim.g2_model import ensure_built
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(ensure_built()))
    arm = P.arms["right"].joints
    step = link_step_fn(m, arm, ("arm_r", "gripper_r"))
    q0 = np.array([0.0, -0.3, 0.0, -0.3, 0.0, 0.0, 0.0])  # arm out: shoulder, upper arm and elbow together
    path = _min_jerk_line(q0, q0 + np.array([0.3, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0]), 0.29)
    peak_plain = max(step(a, b) for a, b in zip(path, path[1:])) * RATE
    rt = Retimer(path, RATE, accel=5.0, link_step=step, link_limit_m_s=0.25)
    q, peak = path[0], 0.0
    while not rt.done:
        n = rt.next(0.3)
        peak, q = max(peak, step(q, n) * RATE), n
    assert peak_plain > 0.25 >= peak - 1e-6, (peak_plain, peak)


# --- in the twin: SimRobot with a governor --------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim():
    from roplay.sim.robot import SimRobot

    clear = P.model_copy(update={"control": P.control.model_copy(update={"max_joint_vel_clear_rad_s": 1.0})})
    return SimRobot(seed=0, sensor_noise=False, profile=clear)


@pytest.mark.parametrize("brake", [5.0, 25.0])
def test_twin_person_walks_in_during_a_clear_cap_move(sim, brake):
    """Physics: the arm slows to NEAR from the next tick at the braking rate, never asked above the cap
    of its tick, every command on the planned path; the twin's own speed check never trips."""
    r = sim
    names = P.arms["right"].joints[:4]
    w = ScriptedWatch()
    r.speed_cap = SpeedGovernor.from_profile(r.profile, w, brake_accel=brake)
    r.speed_cap.hold_s = 0.0
    try:
        q0 = np.array(r.commanded_positions(names))
        mid = np.array([sum(P.safe_range(n)) / 2 for n in names])
        path = _min_jerk_line(q0, q0 + np.array([0.35, 0.3, 0.35, 0.3]) * np.sign(mid - q0), 0.95)
        rt = Retimer(path, RATE, accel=r.speed_cap.decel)
        k, walk_k = 0, len(path) // 2
        while not rt.done:
            if k == walk_k:
                w.walk_in = r.now()
            r.servo(names, list(rt.next(current_cap(r))))
            k += 1
        r.end_servo()
        log = [e for e in r.entries("servo")][-k:]
        Q = np.array([[e.data["q"][n] for n in names] for e in log])
        caps = np.array([e.data["cap"] for e in log])
        sp = np.max(np.abs(np.diff(np.vstack([q0, Q]), axis=0)), axis=1) * RATE
        assert np.all(sp <= caps + 1e-9)
        # they appear during tick walk_k (its command already out at CLEAR): the very next command is capped lower
        assert caps[walk_k] == 1.0 and caps[walk_k + 1] == pytest.approx(1.0 - brake * DT)
        assert sp[walk_k] > 0.8 and np.min(np.diff(sp[walk_k:])) >= -brake * DT - 1e-6
        ramp = math.ceil(0.7 / (brake * DT)) + 1
        assert np.all(caps[walk_k + ramp:] == 0.3) and np.all(sp[walk_k + ramp:] <= 0.3 + 1e-9)
        assert max(path_distance(path, q) for q in Q) < 0.01  # the tube (100 mrad) holds
        assert r.health() == [] and not r.faults
    finally:
        r.speed_cap = None


def test_twin_refuses_a_stream_that_ignores_the_cap_drop(sim):
    """The robot's check is independent of the planner: asking for CLEAR speed once the cap fell is refused."""
    from roplay.robot.safety import SafetyViolation
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False, profile=sim.profile)
    names = P.arms["right"].joints[:1]
    r.speed_cap = SpeedGovernor.from_profile(r.profile, ScriptedWatch(nearest=0.5))  # someone right there
    q = r.commanded_positions(names)[0]
    with pytest.raises(SafetyViolation, match="exceeds"):
        r.servo(names, [q + 0.6 * DT * np.sign(-q + 0.01)])  # 0.6 rad/s: fine at CLEAR, not at NEAR


def test_twin_with_no_watch_runs_at_near(sim):
    from roplay.robot.safety import SafetyViolation
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False, profile=sim.profile)
    r.speed_cap = SpeedGovernor.from_profile(r.profile, None)
    names = P.arms["right"].joints[:1]
    q = r.commanded_positions(names)[0]
    sgn = np.sign(-q + 0.01)
    r.servo(names, [q + 0.29 * DT * sgn])
    assert current_cap(r) == 0.3
    with pytest.raises(SafetyViolation):
        r.servo(names, [q + 0.29 * DT * sgn + 0.5 * DT * sgn])


def test_demo_1_runs_at_near():
    """Demo 1 has no live person watch (docs/research/two_cap_speed.md): its robots carry no governor,
    so the profile's one cap (0.3) is the rule; nothing on its path attaches one."""
    from pathlib import Path

    from roplay.sim.robot import SimRobot

    assert SimRobot(seed=0, sensor_noise=False).speed_cap is None
    for f in ("roplay/voice/table_live.py", "roplay/sim/rehearse.py", "roplay/runtime/g2/pick_place.py",
              "roplay/runtime/g2/rehearsed.py"):
        src = Path(f).read_text()
        assert "SpeedGovernor" not in src and ".speed_cap =" not in src, f


# --- ping pong at CLEAR 1.0 / 2.0 (twin parameters) --------------------------------------------------------------
@pytest.mark.parametrize("clear, when", [(1.0, "glide"), (2.0, "glide"), (2.0, "swing")])
def test_rally_at_clear_cap_slows_when_the_hitter_steps_in(clear, when):
    """glide: during the glide to ready (retimed); swing: during a swing or the glide back (smooth stop).
    (At 1.0 rad/s the twin's rally never swings above NEAR: its returns need more speed.)"""
    from roplay.rally.rally_play import play_rally
    from roplay.rally.schemas import RallyPhase
    from roplay.rally.swing import Limits
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, clear_cap=clear, brake_accel=25.0)
    tw.rally_mode = True
    gov = tw.robot.speed_cap
    hitter = float(np.linalg.norm(tw.persons.hand - tw.gate.shoulder_table))
    assert gov.radius_m < hitter, f"clear radius {gov.radius_m:.2f} m reaches the hitter at {hitter:.2f} m"
    lim = Limits(0.95 * clear, 25.0, 600.0)
    # at the start nothing has read clear for the hold yet: a rally refuses (no swing above NEAR)
    r0 = play_rally(tw.rally, lim)
    assert r0.abort_reason == "robot_refused" and "cap is 0.30" in r0.notes
    while gov.limit_at(tw.robot.now()) < clear:  # the area reads clear for the hold, the cap ramps up
        tw.robot.wait(0.05)
    step_in = tw.gate.shoulder_table + np.array([(gov.radius_m + 1.1) / 2, 0.0, 0.1])  # outside 1.1 m, inside the radius
    mark = len(tw.robot.log)
    names = tw.rally.names
    seen = {"q": tw.robot.commanded_positions(names), "fast": 0.0}
    meas = []  # measured joints, every tick

    def hook(now):  # the hitter steps in while the arm moves faster than NEAR (a swing or the glide back)
        tw.tick(now)
        meas.append(tw.robot.joint_positions(names))
        q = tw.robot.commanded_positions(names)
        v = max(abs(a - b) for a, b in zip(q, seen["q"])) * RATE
        seen["q"], seen["fast"] = q, max(seen["fast"], v)
        moving = (tw.rally.phase == RallyPhase.SETTING) == (when == "glide")
        if moving and v > max(0.4, 0.6 * clear) and not tw.persons.script:
            tw.persons.script = [(now, 1e9, step_in)]
            seen["at"], seen["phase"], seen["tick"] = v, tw.rally.phase, len([e for e in tw.robot.log[mark:] if e.kind == "servo"])

    tw.rally.on_tick = hook
    try:
        results = []
        while not tw.persons.script and len(results) < 8:  # points until one has a fast move to walk into
            while gov.limit_at(tw.robot.now()) < clear:
                tw.robot.wait(0.05)
            results.append(play_rally(tw.rally, lim, max_hits=3))
    finally:
        tw.persons.script = []
        tw.rally.on_tick = tw.tick
    r = results[-1]
    assert "at" in seen, f"no move above {max(0.4, 0.6 * clear)} rad/s in {len(results)} points (fastest {seen['fast']:.2f})"
    log = [e for e in tw.robot.log[mark:] if e.kind == "servo"]
    Q = np.array([[e.data["q"][n] for n in names] for e in log])
    caps = np.array([e.data["cap"] for e in log])
    sp = np.max(np.abs(np.diff(Q, axis=0)), axis=1) * RATE
    assert np.all(sp <= caps[1:] + 1e-9)  # never above the cap of its tick
    assert caps.max() == pytest.approx(clear) and gov.target == "near"
    k = seen["tick"]  # the hitter stepped in after this many commands (the tick's watch read already done):
    assert caps[k] == pytest.approx(clear) and caps[k + 1] < clear  # the next read lowers the next command's cap
    assert np.all(np.diff(caps[k:]) <= 1e-12)  # and it only falls from there
    # the arm itself (measured joints, twin physics) brakes no harder than the braking rate (+10 %: the
    # feedforward-led commands and the soft joints ripple a little around the planned deceleration)
    vm = np.max(np.abs(np.diff(np.array(meas), axis=0)), axis=1) * RATE
    km = len(meas) - (len(log) - k)
    dec = -np.min(np.diff(vm[km:]))
    print(f"measured: {vm[km]:.2f} rad/s when they stepped in, hardest braking {dec / DT:.1f} rad/s^2")
    assert dec <= 1.1 * 25.0 * DT
    ramp = math.ceil((clear - 0.3) / (25.0 * DT)) + 1
    assert np.all(sp[k + 1 + ramp:] <= 0.3 + 1e-9)  # and stays at NEAR while they are there
    if seen["phase"] == RallyPhase.SETTING:  # the glide to ready (retimed): slowed on its path, the point goes on
        assert r.outcome != "aborted" or r.abort_reason == "person_near", r
    else:  # a swing / the glide back: a smooth stop, the point called off
        assert r.outcome == "aborted" and r.abort_reason == "person_near" and "stopped smoothly" in r.notes, r
    print(f"clear {clear}: radius {gov.radius_m:.2f} m, hitter {hitter:.2f} m; stepped in at {seen['at']:.2f} rad/s "
          f"({seen['phase']}); {r.outcome} {r.abort_reason}")
    assert tw.robot.health() == []
    assert gov.switches[-1][1] == "near"


# --- the robot-day ramp check (scripts/speed_ramp_check.py) ------------------------------------------------------
def test_ramp_check_passes_the_12_02_stops_and_aborts_a_long_stop(tmp_path):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts").resolve()))
    import speed_ramp_check as rc

    real = "data/robot/a1/stop_test_20261202_071945.json"  # 6 stops at up to 0.25 rad/s, 0.3 cap
    assert rc.main(["--cap", "0.3", real]) == 0
    d = json.loads(Path(real).read_text())
    d["stops"][1]["travel_mrad"] = 60.0  # a stop that runs on 4x further than its neighbours
    f = tmp_path / "long.json"
    f.write_text(json.dumps(d))
    assert rc.main(["--cap", "0.3", str(f)]) == 1
    bad, _ = rc.check(d["stops"], 0.3, StopModel(5.0, 0.075, 2.14), 0.2, 0.05)
    assert any("travelled 60.0 mrad" in b for b in bad) and any("hand/elbow" in b for b in bad)
