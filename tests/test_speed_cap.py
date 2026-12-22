"""Two-cap joint speed (roplay.robot.speed_cap), twin only: NEAR by default and whenever the person
watch is unsure; CLEAR only when it positively sees nobody inside reach + the separation distance.
The faster caps here (1.0 / 2.0 rad/s) are twin parameters; the robot's profile keeps 0.3 for both."""

import math

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.robot.speed_cap import (Retimer, Separation, SpeedGovernor, StopModel, WatchReading, clear_radius_m,
                                    current_cap, current_link_limit, link_step_fn, path_distance, robot_link_step,
                                    separation_m)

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
    # 12-08 (docs/research/dynamic_speed.md): NEAR stays 0.3; CLEAR is the fastest speed class (transit). A governor
    # with CLEAR pinned to NEAR (ping pong's rig) keeps today's one cap
    assert P.control.max_joint_vel_rad_s == 0.3 and P.control.clear_cap() == P.speed_classes.transit.vel_rad_s
    g = SpeedGovernor.from_profile(P, ScriptedWatch(), clear=P.control.max_joint_vel_rad_s)  # nobody, forever
    _run(g, 0.0, 5.0)
    assert g.limit == 0.3 and g.target == "near" and "one cap" in g.why


def test_a_long_idle_spell_does_not_break_the_cap():
    # 12-12 twin dry run (rally_r1_kit rubber: a 240 s hold, then the glide back): limit_at's catch-up step after
    # > ~42 s idle overflowed exp() in the link envelope and the glide raised. Same envelope as a short idle
    for clear in (P.control.max_joint_vel_rad_s, P.control.clear_cap()):
        g = SpeedGovernor.from_profile(P, ScriptedWatch(), clear=clear)
        _run(g, 0.0, 1.0)
        # one catch-up step: no raise, and the joint cap still NEAR (a step up waits for the next ticks)
        assert g.limit_at(1.0 + 600.0) == g.near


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


def test_the_profile_stop_model_uses_the_measured_stops_and_only_grows_the_separation():
    """12-06 (arm_lag_fit.md): real stops averaged 0.9-2.5 rad/s^2 over the stop (lag, then 3.6-4.8 peak
    braking). The separation assumes the larger of lag + 3.6 braking and an even 1.0 over the stop; the
    governor still commands its envelope at 5.0 (kept apart: lowering it would slow down later)."""
    s = P.speed_caps
    g = SpeedGovernor.from_profile(P)
    assert (s.envelope_decel_rad_s2, s.stop_brake_rad_s2, s.stop_even_decel_rad_s2) == (5.0, 3.6, 1.0)
    assert g.decel == 5.0 and g.stop.even_decel_rad_s2 == 1.0 and g.stop.brake_accel_rad_s2 == 3.6
    before = StopModel(5.0, s.tracking_lag_s, s.lever_m_per_rad)  # the stop model before 12-06
    measured = [tuple(m) for m in s.measured_stops]  # 12-08 robot stop tests (profile, entered 12-10)

    def bound(v, k):  # the next measured cap at or above v bounds the stop from below (StopModel._measured_at)
        above = [m for m in measured if m[0] >= v - 1e-9]
        return min(above)[k] if above else 0.0
    for v in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
        lag_brake = v * s.tracking_lag_s + v * v / (2 * 3.6)
        model_m = s.lever_m_per_rad * max(lag_brake, v * v / 2.0)
        assert g.stop.stop_distance_m(v) == pytest.approx(max(model_m, bound(v, 1)))
        assert g.stop.stop_time_s(v) == pytest.approx(max(s.tracking_lag_s + v / 3.6, v / 1.0, bound(v, 2)))
        assert separation_m(g.stop, g.sep, v, DT) > separation_m(before, g.sep, v, DT)
    assert clear_radius_m(g.stop, g.sep, 1.0, DT) == pytest.approx(4.53, abs=0.01)
    assert clear_radius_m(g.stop, g.sep, 2.0, DT) == pytest.approx(9.58, abs=0.01)
    # the twin what-ifs (a simulated arm braking at 5 / 25) keep their own lag + braking model
    tw = SpeedGovernor.from_profile(P, brake_accel=25.0)
    assert tw.decel == 25.0 and tw.stop.even_decel_rad_s2 is None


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
        rt = Retimer(path, RATE, accel=r.speed_cap.decel, link_step=robot_link_step(r, names))
        k, walk_k = 0, len(path) // 2
        while not rt.done:
            if k == walk_k:
                w.walk_in = r.now()
            r.servo(names, list(rt.next(current_cap(r), current_link_limit(r))))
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
def _rally_step_in(clear, when, rig=False):
    """A rally at the CLEAR cap `clear` (twin parameter, 25 rad/s^2) and the hitter stepping in (outside the 1.1 m
    person rule, inside the clear radius) while the arm moves faster than NEAR: during the glide to ready
    (`when` "glide", retimed) or a swing / the glide back ("swing", smooth stop). rig=False: the twin's
    all-seeing person stand-in; rig=True: as on the robot -- the rally PersonWatch (head depth + both LiDARs,
    rendered, WATCH_RADIUS) through robot_rig.speed_watch, a sense step every SENSE_EVERY ticks."""
    from roplay.rally.rally_play import play_rally
    from roplay.rally.schemas import RallyPhase
    from roplay.rally.swing import Limits
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, clear_cap=clear, brake_accel=25.0)
    tw.rally_mode = True
    sense = None
    if rig:
        from roplay.rally.head_depth import WATCH_RADIUS, PersonWatch
        from roplay.rally.robot_rig import LIDARS, SenseLoop, TwinSensors, speed_watch

        try:
            sensors = TwinSensors(tw)
        except Exception as e:  # no offscreen GL here
            pytest.skip(f"no renderer: {e}")
        watch = PersonWatch(tw.gate.shoulder_table, tw.table, sources=("head_depth",) + LIDARS)
        sense = SenseLoop(sensors, watch, lambda: (getattr(tw, "blade", None), getattr(tw, "blade_R", None)))
        tw.rally.persons = watch  # the 1.1 m person rule reads it too
        tw.robot.speed_cap = SpeedGovernor.from_profile(tw.robot.profile, speed_watch(tw.rally), brake_accel=25.0)
        assert WATCH_RADIUS >= 3.0 > tw.robot.speed_cap.radius_m
    gov = tw.robot.speed_cap
    hitter = float(np.linalg.norm(tw.persons.hand - tw.gate.shoulder_table))
    assert gov.radius_m < hitter, f"clear radius {gov.radius_m:.2f} m reaches the hitter at {hitter:.2f} m"
    lim = Limits(0.95 * clear, 25.0, 600.0)

    def wait_clear():
        for _ in range(200):  # the area reads clear for the hold (2 s), the cap ramps up
            if gov.limit_at(tw.robot.now()) >= clear:
                return
            tw.robot.wait(0.05)
            if sense is not None:
                sense.step()
        raise AssertionError(f"never read clear: {gov.why}")

    if sense is not None:
        sense.step()
    # at the start nothing has read clear for the hold yet: a rally refuses (no swing above NEAR)
    r0 = play_rally(tw.rally, lim)
    assert r0.abort_reason == "robot_refused" and "cap is 0.30" in r0.notes
    wait_clear()
    sh = tw.gate.shoulder_table
    step_in = sh + np.array([(gov.radius_m + 1.1) / 2, 0.0, 0.1])  # outside 1.1 m, inside the radius
    stand = (float(sh[0]) + 0.85, float(sh[1]) - 1.45)  # rig: the stand-in beside the table, ~1.7 m from the shoulder
    mark = len(tw.robot.log)
    names = tw.rally.names
    seen = {"q": tw.robot.commanded_positions(names), "fast": 0.0, "n": 0}
    meas = []  # measured joints, every tick

    def hook(now):  # the hitter steps in while the arm moves faster than NEAR (a swing or the glide back)
        tw.tick(now)
        seen["n"] += 1
        if sense is not None and seen["n"] % SENSE_EVERY == 0:
            sense.step()
        meas.append(tw.robot.joint_positions(names))
        q = tw.robot.commanded_positions(names)
        v = max(abs(a - b) for a, b in zip(q, seen["q"])) * RATE
        seen["q"], seen["fast"] = q, max(seen["fast"], v)
        moving = (tw.rally.phase == RallyPhase.SETTING) == (when == "glide")
        if moving and v > max(0.4, 0.6 * clear) and "at" not in seen:
            if rig:  # they appear in the watch's look at this tick (then one look every SENSE_EVERY ticks)
                sensors.person_xy = stand
                sense.step()
            else:
                tw.persons.script = [(now, 1e9, step_in)]
            seen["at"], seen["phase"], seen["tick"] = v, tw.rally.phase, len([e for e in tw.robot.log[mark:] if e.kind == "servo"])

    tw.rally.on_tick = hook
    try:
        results = []
        while "at" not in seen and len(results) < 8:  # points until one has a fast move to walk into
            wait_clear()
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
    j = k + int(np.argmax(caps[k:] < clear))  # the first lowered cap
    assert np.all(np.diff(caps[j - 1:]) <= 1e-12)  # and it only falls from there
    # the arm itself (measured joints, twin physics) brakes no harder than the braking rate (+10 %: the
    # feedforward-led commands and the soft joints ripple a little around the planned deceleration)
    vm = np.max(np.abs(np.diff(np.array(meas), axis=0)), axis=1) * RATE
    km = len(meas) - (len(log) - k)
    dec = -np.min(np.diff(vm[km:]))
    print(f"measured: {vm[km]:.2f} rad/s when they stepped in, hardest braking {dec / DT:.1f} rad/s^2")
    assert dec <= 1.1 * 25.0 * DT
    ramp = math.ceil((clear - 0.3) / (25.0 * DT)) + 1
    assert np.all(sp[j + ramp:] <= 0.3 + 1e-9)  # and stays at NEAR while they are there
    if seen["phase"] == RallyPhase.SETTING:  # the glide to ready (retimed): slowed on its path, the point goes on
        assert r.outcome != "aborted" or r.abort_reason == "person_near", r
    else:  # a swing / the glide back: a smooth stop, the point called off
        assert r.outcome == "aborted" and r.abort_reason == "person_near" and "stopped smoothly" in r.notes, r
    print(f"clear {clear}: radius {gov.radius_m:.2f} m, hitter {hitter:.2f} m; stepped in at {seen['at']:.2f} rad/s "
          f"({seen['phase']}); {r.outcome} {r.abort_reason}")
    assert tw.robot.health() == []
    assert gov.switches[-1][1] == "near"
    return tw, gov


SENSE_EVERY = 10  # control ticks per person-watch look in the rig test (0.1 s: under the 0.2 s keep / stale)


@pytest.mark.parametrize("clear, when", [(1.0, "glide"), (2.0, "glide"), (2.0, "swing")])
def test_rally_at_clear_cap_slows_when_the_hitter_steps_in(clear, when):
    """glide: during the glide to ready (retimed); swing: during a swing or the glide back (smooth stop).
    (At 1.0 rad/s the twin's rally never swings above NEAR: its returns need more speed.)"""
    _rally_step_in(clear, when)


@pytest.mark.parametrize("clear, when", [(1.0, "glide"), (2.0, "swing")])
def test_rally_rig_watch_slows_or_stops_the_arm_when_the_hitter_steps_in(clear, when):
    """As robot_rig wires it: the governor on the arm, fed by the rally PersonWatch (rendered head depth + both
    LiDARs, 3.0 m radius: past the clear radius at 1.0 / 2.0 rad/s, 25 rad/s^2); the stand-in steps in beside
    the table ~1.7 m from the shoulder. The far-end hitter and the table never read as a person."""
    tw, gov = _rally_step_in(clear, when, rig=True)
    assert all(s[1] == "near" or s[2] == "clear" for s in gov.switches)


def test_robot_rig_puts_the_governor_on_the_arm_and_changes_nothing_at_one_cap():
    """build_rally's governor at the profile's caps (clear = near = 0.3): NEAR whatever the watch says."""
    from roplay.rally.robot_rig import build_rally, speed_watch
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2)
    assert tw.robot.speed_cap is None
    rally = build_rally(tw.robot, tw.table, tw.tracker, None)
    gov = tw.robot.speed_cap
    assert isinstance(gov, SpeedGovernor) and gov.near == gov.clear == 0.3 and gov.near_link == 0.25
    assert speed_watch(rally)(tw.robot.now()) is None  # no person watch yet: no reading (NEAR)
    rally.persons = tw.persons
    assert speed_watch(rally)(tw.robot.now()).covers_m == 0.0  # no LiDARs among its sources: sees nothing all round
    for _ in range(300):
        tw.robot.wait(0.01)
        gov.update(tw.robot.now())
    assert gov.limit == 0.3 and gov.target == "near" and "one cap" in gov.why and gov.link_limit == 0.25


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


def test_ramp_check_time_rule_skips_near_standstill_stops_only():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts").resolve()))
    import speed_ramp_check as rc

    m = StopModel(5.0, 0.075, 2.14)
    slow_tiny = {"speed": 0.02, "travel_mrad": 1.5, "halt_ms": 900.0, "lag": 0.0}  # barely moved, long halt
    bad, _ = rc.check([slow_tiny], 0.3, m, 0.2, 0.05)
    assert not any("halted" in b for b in bad)
    still = {"speed": 0.0, "travel_mrad": 0.7, "halt_ms": 43.0, "lag": 0.0022}  # 12-08 real stop at standstill
    bad, summ = rc.check([still, {"speed": 0.25, "travel_mrad": 15.1, "halt_ms": 73.0, "lag": 0.0174}], 0.3, m, 0.2, 0.05)
    assert not any("0.00 rad/s" in b for b in bad) and summ["brake_accel_rad_s2"] != 0.0  # (None: travel ~ lag)
    slow_real = dict(slow_tiny, travel_mrad=2.5)  # at/above 2 mrad: the time rule applies
    bad, _ = rc.check([slow_real], 0.3, m, 0.2, 0.05)
    assert any("halted" in b for b in bad)


def test_ramp_check_allows_a_turnaround_closing_its_lag_but_not_a_real_overrun():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts").resolve()))
    import speed_ramp_check as rc

    m = StopModel(5.0, 0.075, 2.14)
    turn = {"speed": 0.01, "travel_mrad": 4.1, "halt_ms": 36.0, "lag": 0.0027}  # 12-08 0.75 step
    fast = {"speed": 0.62, "travel_mrad": 45.5, "halt_ms": 99.0, "lag": 0.0408}
    small = {"speed": 0.05, "travel_mrad": 1.8, "halt_ms": 21.0, "lag": 0.0016}
    bad, _ = rc.check([turn, fast, small], 0.75, m, 0.2, 0.2)
    assert bad == []
    bad, _ = rc.check([dict(fast, travel_mrad=120.0)], 0.75, m, 0.2, 0.5)  # a real overrun still aborts
    assert any("travelled 120.0" in b for b in bad)


def test_ramp_check_uses_the_arms_measured_speed_at_a_lookahead_turnaround():
    """12-08 cap 2.0 with --lookahead: the command at its turnaround (0.02 rad/s) while the arm still ran at ~1.6;
    on the command's speed the stop 'travelled too far' and 'didn't scale'. With arm_speed the speed rules use
    the arm's; without it (older files) they use `speed` exactly as before. The cap rule takes the faster."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts").resolve()))
    import speed_ramp_check as rc

    m = StopModel(5.0, 0.075, 2.14)
    turn = {"speed": 0.015, "travel_mrad": 59.2, "halt_ms": 76.0, "lag": 0.0398, "lag_plan": 0.0038}
    fast = {"speed": 0.557, "travel_mrad": 22.6, "halt_ms": 60.0, "lag": 0.0093, "lag_plan": 0.0070}
    bad, _ = rc.check([turn, fast], 2.0, m, 0.2, 1.0, True)  # as recorded (command speed): the 12-08 artifacts
    assert any("stop at 0.01 rad/s: travelled 59.2" in b for b in bad) and any("don't scale" in b for b in bad)
    arm = [dict(turn, arm_speed=1.62, cmd_speed=0.015), dict(fast, arm_speed=1.23, cmd_speed=0.557)]
    bad, summ = rc.check(arm, 2.0, m, 0.2, 1.0, True)
    assert bad == [], bad
    assert rc.stop_speed(arm[0]) == 1.62 and rc.stop_speed(turn) == 0.015  # old files: the command's speed
    # still strict on the arm's speed: a real overrun at that speed aborts, and an arm over the cap does too
    bad, _ = rc.check([dict(arm[0], travel_mrad=600.0)], 2.0, m, 0.2, 1.0, True)
    assert any("stop at 1.62 rad/s (arm; command 0.01): travelled 600.0" in b for b in bad)
    bad, _ = rc.check([dict(arm[0], arm_speed=2.2)], 2.0, m, 0.2, 1.0, True)
    assert any("faster than the step's cap" in b for b in bad)
    bad, _ = rc.check([dict(arm[0], speed=2.2, arm_speed=1.0)], 2.0, m, 0.2, 1.0, True)
    assert any("faster than the step's cap" in b for b in bad)


def test_ramp_check_still_passes_old_files_and_backfills_arm_speed_from_a_trace(tmp_path):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts").resolve()))
    import speed_ramp_check as rc

    real = "data/robot/a1/stop_test_20261202_071945.json"  # no arm_speed, no trace: as before
    assert all("arm_speed" not in s for s in json.loads(Path(real).read_text())["stops"])
    assert rc.main(["--cap", "0.3", real]) == 0 and rc.main(["--cap", "0.3", "--from-trace", real]) == 0
    # a synthetic --track trace: joint 0 at +1.2 rad/s, joint 1 at -0.4, every 2nd tick; a hold at t = 0.5 whose
    # held rows carry the arm's reading as the command (the Servo's reset) and the frozen clock
    rows, _J = [], 2
    for k in range(26):
        t = 0.02 * k
        q = [1.2 * t, -0.4 * t]
        plan = [x + 0.01 for x in q]
        rows.append([t, False] + plan + [x + 0.08 for x in q] + q)
    q0 = [0.6, -0.2]
    rows.append([0.5, True, 0.61, -0.19] + q0 + [0.62, -0.21])
    rows.append([0.5, True, 0.61, -0.19] + q0 + [0.64, -0.22])
    trace = {"joints": ["a", "b"], "columns": [], "rows": rows}
    stop = {"kind": "pause", "speed": 0.02, "lag": 0.08, "lag_plan": 0.01, "travel_mrad": 90.0, "halt_ms": 120.0}
    ((v, _),) = rc.arm_speeds_from_trace([stop], trace)
    assert v == pytest.approx(1.2)
    ((v, why),) = rc.arm_speeds_from_trace([dict(stop, lag_plan=0.05)], trace)  # not this hold: refused
    assert v is None and "misaligned" in why
    f = tmp_path / "stop_test_x.json"
    f.write_text(json.dumps({"stops": [stop]}))
    (tmp_path / "stop_test_x_trace.json").write_text(json.dumps(trace))
    assert rc.main(["--cap", "1.5", "--lag-vs-plan", "--max-hand-m", "1.0", str(f)]) == 1  # command speed
    assert rc.main(["--cap", "1.5", "--lag-vs-plan", "--max-hand-m", "1.0", "--from-trace", str(f)]) == 0
    assert "arm_speed" not in json.loads(f.read_text())["stops"][0]  # the backfill writes nothing


# --- the stop rollout (12-08): the commands already sent, through the arm's fitted response, then braking ----------
RAMP_2_0 = "data/robot/a1/stop_test_20261208_140838"  # cap 2.0, --lookahead, --track; stop 2 = the turnaround case
RAMP_ARGS = ["--cap", "2.0", "--lag-vs-plan", "--max-hand-m", "1.0", "--from-trace"]


def _rc():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts").resolve()))
    import speed_ramp_check as rc

    return rc


def _copy_run(tmp_path, stops=None, trace=True):
    import json
    from pathlib import Path

    d = json.loads(Path(RAMP_2_0 + ".json").read_text())
    if stops is not None:
        d["stops"] = stops
    f = tmp_path / "stop_test_x.json"
    f.write_text(json.dumps(d))
    if trace:
        (tmp_path / "stop_test_x_trace.json").write_text(Path(RAMP_2_0 + "_trace.json").read_text())
    return f, d


def test_ramp_check_rollout_predicts_a_lookahead_turnaround_stop(capsys):
    """12-08 cap 2.0 stop 2: the command at its turnaround (1.42 rad/s the other way already), the arm nearly
    still (0.25), 117.9 mrad travelled: the old rule allowed 113.8 on either speed and ABORTed. The rollout replays
    the commands the arm still had to execute and predicts more than it travelled; the file PASSes, every stop
    with the rollout at or above what it travelled (conservative: the profile's braking)."""
    import json
    from pathlib import Path

    rc = _rc()
    assert rc.main(RAMP_ARGS + ["--no-rollout", RAMP_2_0 + ".json"]) == 1  # today's rule: the 12-08 artifact
    capsys.readouterr()
    assert rc.main(RAMP_ARGS + [RAMP_2_0 + ".json"]) == 0
    out = capsys.readouterr().out
    assert "rollout_ratio_max" in out and "old rule" not in out
    stops = json.loads(Path(RAMP_2_0 + ".json").read_text())["stops"]
    tr = json.loads(Path(RAMP_2_0 + "_trace.json").read_text())
    ros = rc.rollouts_from_trace(stops, tr, 5.0)
    assert all(ro is not None for ro, _ in ros)
    for s, (ro, _) in zip(stops, ros):
        assert ro["travel_rad"] * 1e3 >= s["travel_mrad"]  # never optimistic on this file
    turn = ros[1][0]
    assert 117.9 < turn["travel_rad"] * 1e3 < 2.5 * 117.9 and turn["time_s"] > 0.1
    assert abs(turn["v0"][0]) < 0.1  # the arm (joint 1) was nearly still at the hold: the old rule's blind spot


def test_ramp_check_rollout_still_aborts_a_real_overrun(tmp_path):
    rc = _rc()
    f, d = _copy_run(tmp_path)
    assert rc.main(RAMP_ARGS + [str(f)]) == 0
    stops = [dict(s) for s in d["stops"]]
    stops[1]["travel_mrad"] = 300.0  # 1.4x the rollout's 215 mrad: further than the arm could have gone
    f, _ = _copy_run(tmp_path, stops)
    assert rc.main(RAMP_ARGS + [str(f)]) == 1
    import json

    tr = json.loads((tmp_path / "stop_test_x_trace.json").read_text())
    for s, (ro, _) in zip(stops, rc.rollouts_from_trace(stops, tr, 5.0)):
        s["rollout"] = ro
    bad, _ = rc.check(stops, 2.0, StopModel(5.0, 0.075, 2.14), 0.2, 1.0, True)
    assert any("travelled 300.0 mrad" in b and "x rollout" in b for b in bad)
    slow = [dict(s) for s in stops]
    slow[1].update(travel_mrad=117.9, halt_ms=900.0)  # the same travel, but the arm took 0.9 s to stop
    bad, _ = rc.check(slow, 2.0, StopModel(5.0, 0.075, 2.14), 0.2, 1.0, True)
    assert any("halted in 900 ms" in b and "rollout" in b for b in bad)
    # the scaling rule on the rollout's expected travel: a stop expected to go far less that went far further
    small = min(range(len(stops)), key=lambda k: stops[k]["rollout"]["travel_rad"])
    odd = [dict(s) for s in stops]
    odd[small]["travel_mrad"] = 1.19 * odd[small]["rollout"]["travel_rad"] * 1e3  # within its own allowance
    big = max(range(len(stops)), key=lambda k: stops[k]["rollout"]["travel_rad"])
    odd[big]["travel_mrad"] = 5.0
    bad, _ = rc.check(odd, 2.0, StopModel(5.0, 0.075, 2.14), 0.2, 1.0, True)
    assert any("don't scale" in b and "rollout expected" in b for b in bad)


def test_ramp_check_without_a_trace_keeps_the_old_rule(tmp_path, capsys):
    rc = _rc()
    f, d = _copy_run(tmp_path, trace=False)
    assert rc.main(["--cap", "2.0", "--lag-vs-plan", "--max-hand-m", "1.0", str(f)]) == 1  # as before 12-08
    assert "no trace: the old lag + braking rule" in capsys.readouterr().out
    bad_main, _ = rc.check([dict(s) for s in d["stops"]], 2.0, StopModel(5.0, 0.075, 2.14), 0.2, 1.0, True)
    assert any("travelled 59.2" in b for b in bad_main)  # the old rule's command-speed artifact, unchanged
    # a trace whose joints have no response fit: the old rule for those stops too (no rollout attached)
    import json
    from pathlib import Path

    trace = json.loads(Path(RAMP_2_0 + "_trace.json").read_text())
    trace["joints"] = ["a", "b"]
    assert all(ro is None for ro, _ in rc.rollouts_from_trace(d["stops"], trace, 5.0))


def test_the_rollout_predicts_a_plant_with_its_own_assumptions_and_is_conservative_on_a_pd():
    """Known dynamics (scripts/analysis/stop_rollout_check.py): the stop test's swing on the SO+D fits as the plant,
    held like the Servo, traced like --track. A plant that brakes at the profile's decel once its last command has
    arrived (the rollout's own assumption): predicted within a few % at 1.0 and 2.0, with and without lookahead.
    The linear PD pulling back (a harder stop): the rollout over-predicts, never under."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path("scripts/analysis").resolve()))
    import stop_rollout_check as S

    for cap in (1.0, 2.0):
        r = S.twin_run("so_brake", cap, True, seed=3, n_holds=4)
        assert 0.93 <= r["ratio_median"] <= 1.05 and r["ratio_max"] <= 1.06, r
        r = S.twin_run("so", cap, False, seed=4, n_holds=4)
        assert r["ratio_max"] < 1.0, r


def test_a_stop_whose_hold_row_was_not_logged_is_rolled_out_from_the_trace_end():
    """Before 12-08 evening a STOP's hold tick was often not logged (every 2nd tick); the rollout places it 1-3
    ticks after the trace's end where the recorded lag matches, and predicts about what the logged row gives."""
    import json
    from pathlib import Path

    rc = _rc()
    stops = json.loads(Path(RAMP_2_0 + ".json").read_text())["stops"]
    tr = json.loads(Path(RAMP_2_0 + "_trace.json").read_text())
    full = rc.rollouts_from_trace(stops, tr, 5.0)[-1][0]
    cut = dict(tr, rows=tr["rows"][:rc._holds(tr)[-1]])  # the STOP's row (the trace's last) not logged
    ro, how = rc.rollouts_from_trace(stops, cut, 5.0)[-1]
    assert ro is not None and "placed" in how
    assert abs(ro["travel_rad"] - full["travel_rad"]) < 0.006
    bad = dict(stops[-1], lag=stops[-1]["lag"] + 0.02)  # a lag nothing after the trace matches: the old rule
    assert rc.rollouts_from_trace(stops[:-1] + [bad], cut, 5.0)[-1][0] is None


# --- the link-point limit at NEAR (speed_caps.near_link_speed_m_s, on: 0.25 m/s) ---------------------------------
def test_the_profile_turns_the_link_limit_on_at_near_and_keeps_the_joint_cap():
    assert P.speed_caps.near_link_speed_m_s == 0.25 and P.control.max_joint_vel_rad_s == 0.3
    from roplay.sim.robot import SimRobot

    assert current_link_limit(SimRobot(seed=0, sensor_noise=False)) == 0.25  # no governor: NEAR


def _arm_out_line(r, names):
    q0 = np.array(r.commanded_positions(names))
    mid = np.array([sum(P.safe_range(n)) / 2 for n in names])
    return q0, q0 + np.array([0.35, 0.35, 0.35, 0.35, 0.0, 0.0, 0.0]) * np.sign(mid - q0)


def test_timing_keeps_every_link_point_under_the_limit_and_leaves_slow_moves_alone():
    from roplay.motion import timing
    from roplay.robot.speed_cap import link_planner
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False)
    names = P.arms["right"].joints
    q0, q1 = _arm_out_line(r, names)
    lim = timing.limits(P)
    link = link_planner(r, names)
    plain = timing.time_path(np.array([q0, q1]), lim)
    linked = timing.time_path(np.array([q0, q1]), lim, link=link)
    peak = lambda S: float(np.max(link[0](np.vstack([q0, S])))) * RATE  # noqa: E731
    assert peak(plain) > 0.25 >= peak(linked) and len(linked) > len(plain)
    d = (q1 - q0) / np.linalg.norm(q1 - q0)
    off = [float(np.linalg.norm((q - q0) - np.dot(q - q0, d) * d)) for q in linked]
    assert np.allclose(linked[-1], q1) and max(off) < 1e-9  # the same straight line, only later
    wrist = q0 + np.array([0, 0, 0, 0, 0, 0, 0.3])  # the last wrist joint alone: link points barely move
    a, b = timing.time_path(np.array([q0, wrist]), lim), timing.time_path(np.array([q0, wrist]), lim, link=link)
    assert len(a) == len(b)


def test_the_twin_refuses_a_step_above_the_link_limit_under_the_joint_cap():
    from roplay.robot.safety import SafetyViolation
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False)
    names = P.arms["right"].joints
    q0, q1 = _arm_out_line(r, names)
    step = (q1 - q0) / np.max(np.abs(q1 - q0)) * 0.29 * DT  # 0.29 rad/s on four joints: under the joint cap
    with pytest.raises(SafetyViolation, match="link speed"):
        r.servo(names, list(q0 + step))
    r2 = SimRobot(seed=0, sensor_noise=False)
    r2.servo(names, list(q0 + step * 0.25))  # a quarter of it: fine


def test_move_joints_slows_to_the_link_limit():
    from roplay.robot.speed_cap import link_planner
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False)
    names = P.arms["right"].joints
    q0, q1 = _arm_out_line(r, names)
    steps_of, _ = link_planner(r, names)
    n0 = len(r.log)
    r.move_joints(names, list(q1), 0.3)
    assert np.allclose(r.commanded_positions(names), q1)
    # the blocking move's ticks (a straight line at constant speed): more than the joint cap needs, and its
    # link speed (FK) under the limit
    from roplay.robot.speed_cap import link_move_ticks

    n = math.ceil(0.35 / 0.3 * RATE)

    r3 = SimRobot(seed=0, sensor_noise=False)
    k = link_move_ticks(r3, names, q0, q1, n, lambda a: a)
    u = np.arange(k + 1) / k
    assert k > n and float(np.max(steps_of(q0 + u[:, None] * (q1 - q0)))) * RATE <= 0.25 + 1e-9
    assert n0 < len(r.log)


@pytest.mark.parametrize("brake", [5.0, 25.0])
def test_the_link_limit_follows_the_envelope_without_a_jump(brake):
    """CLEAR -> NEAR with near_link: no link limit while the joint envelope is above NEAR; then it starts above
    what the NEAR joint cap allows (1.25 x lever x near) and falls by decel x L / near per second to near_link;
    back up the same way before the joint envelope rises."""
    from roplay.robot.speed_cap import LINK_START

    w = ScriptedWatch()
    g = SpeedGovernor(0.3, 1.0, StopModel(brake, 0.07, 2.14), Separation(), RATE, hold_s=0.0, watch=w, near_link=0.25)
    assert g.link_limit == 0.25 and g.limit == 0.3  # at rest: NEAR
    t = _run(g, 0.0, 1.0)
    assert g.limit == 1.0 and g.link_limit is None
    w.walk_in = t
    links = []
    while g.link_limit is None or g.link_limit > 0.25:
        t += DT
        g.update(t)
        links.append(g.link_limit)
        assert len(links) < 1000
    k = next(i for i, x in enumerate(links) if x is not None)
    assert g.limit == 0.3 and links[k] == pytest.approx(LINK_START * 2.14 * 0.3 / math.exp(brake * DT / 0.3))
    L = np.array(links[k:])
    assert np.all(np.diff(L) <= 1e-12) and np.all(L[1:] >= L[:-1] / math.exp(brake * DT / 0.3) - 1e-12)
    w.walk_in = math.inf
    _run(g, t, 2.0)
    assert g.limit == 1.0 and g.link_limit is None


def test_link_timing_counts_the_gripper_at_any_opening_as_it_may_be_mid_move():
    """Twin 12-13 shelf pick: the grab's reach opens the fingers as it goes (a separate command), so a reach timed
    with them as they were (0.243 m/s) was checked with them open at 0.251 and refused (limit 0.25). The planner's link
    steps are the largest of the moved arm's gripper as it is and at GRIP_SAMPLES openings, shut to fully open; the
    per-tick check is unchanged."""
    from roplay.motion.shared import max_opening
    from roplay.motion.stance import set_gripper
    from roplay.robot.speed_cap import GRIP_SAMPLES, link_planner, link_speed_for, robot_qpos
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False)
    names = P.arms["right"].joints
    ee = P.arms["right"].end_effector
    half = np.array(robot_qpos(r), float)
    set_gripper(r.m, half, P, ee, 0.0)  # shut, as at rest: the reach then opens the fingers
    r.d.qpos[:] = half
    q0 = np.array(r.commanded_positions(names))
    Q = np.array([q0 + np.array([0, 0, 0, 0, 0, a, a]) for a in np.linspace(0.0, 0.3, 7)])  # the wrist turning
    ls = link_speed_for(r)
    ends = []
    for w in np.linspace(0.0, max_opening(P, ee), GRIP_SAMPLES):
        q = half.copy()
        set_gripper(r.m, q, P, ee, w)
        ends.append(ls.path_steps(names, Q, q))
    now = ls.path_steps(names, Q, half)
    assert max(float(np.max(e)) for e in ends) > float(np.max(now)) + 1e-5  # shut isn't the worst case
    steps_of, lim = link_planner(r, names)
    assert lim == 0.25 and np.allclose(steps_of(Q), np.max([now] + ends, axis=0))
    other = link_planner(r, P.arms["left"].joints)[0]  # a left arm move: the right gripper isn't its concern
    QL = np.tile(np.array(r.commanded_positions(P.arms["left"].joints)), (2, 1))
    assert np.allclose(other(QL), 0.0)
