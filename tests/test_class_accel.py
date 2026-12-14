"""Every commanded tick within its speed class's speed and acceleration (docs/research/dynamic_speed.md, "Per-tick
accel spikes"). Twin 12-08: the commanded stream reached 2.3-4.6 rad/s^2 (once 16) against the 2.0 transit class
under ROPLAY_OPERATOR_ONLY, and 2-3 rad/s^2 against 0.5 at NEAR; approach ran 0.47 rad/s against its 0.4. The
causes, each tested here at its source:

1. timing: the moving average leaked the faster class into the first / last ~0.12 s of a slower one, and the
   averaged polyline's corners and class joins accelerated past what the profile was solved for;
2. a rehearsed replay projected its samples 2 mrad inside a joint's range while timing.stream had kept them only
   CLIP_HAIR inside: a joint the rehearsal ran up to its range was stopped in one tick;
3. cartesian.move_tcp's fallback streamed the IK's steps tick by tick: a step the IK cut short (a limit binding)
   stopped a joint in one tick (the 16 rad/s^2);
4. the lookahead's warp was allowed the fastest class's accel on every tick, also inside approach stretches.

Quick: no twin scene. The twin picks' own paths (`data/bench/twin_pick_paths_1208.npz`, every time_path call of
demo_table 3 operator-only and demo_table 4 NEAR) are re-timed and checked tick by tick."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.motion import timing
from roplay.robot import speed_policy

ROOT = Path(__file__).resolve().parents[1]
P = load_profile("agibot_g2_omnipicker")
OP = P.model_copy(update={"speed_caps": P.speed_caps.model_copy(update={"operator_link_speed_m_s": 0.5})})
TOL = timing.CLASS_TOL + 1e-6
PATHS = ROOT / "data" / "bench" / "twin_pick_paths_1208.npz"


class Bot:
    def __init__(self, profile=P, operator=False):
        self.profile, self.operator_only, self.speed_cap = profile, operator, None

    def now(self):
        return 0.0


def _ticks(Q0, S, dt):
    """Per tick of a stream (from rest at Q0 to rest at its end): speed and accel (worst joint; accel: the change
    of step into the tick and out of it, the larger)."""
    full = np.vstack([Q0[None], Q0[None], S, S[-1:]])
    V = np.diff(full, axis=0) / dt
    A = np.abs(np.diff(V, axis=0)).max(axis=1) / dt
    return np.abs(V[1:-1]).max(axis=1), np.maximum(A[:-1], A[1:])


def _sent(r, js, start):
    """Every servo tick a FakeRobot took, as full rows of `js` from `start` (a stream names only the joints it moves)."""
    cur, out = dict(zip(js, map(float, start))), []
    for e in r.log:
        if e.kind == "servo":
            cur.update(e.data["q"])
            out.append([cur[j] for j in js])
    return np.array(out, float)


def _check_class(Q, lim, classes, sd_max=None):
    info = {}
    S = timing.time_path(Q, lim, sd_max=sd_max, classes=classes, info=info)
    if len(S) < 3:
        return S, 1.0, 1.0
    v, a = _ticks(np.asarray(Q, float)[0], S, lim.dt)
    return S, float((v / info["tick_vel"]).max()), float((a / info["tick_acc"]).max())


def _line(n=200, total=1.2):
    s = np.linspace(0.0, total, n)
    return np.stack([s, 0.5 * s], axis=1)


def _arc(n, total=1.6, bend=1.2):
    th = np.linspace(0, bend, n)
    r = total / bend
    return np.stack([r * np.sin(th), r * (1 - np.cos(th)), 0.3 * np.linspace(0, total, n)], axis=1)


LAYOUTS = {"transit_then_approach": ["transit"] * 150 + ["approach"] * 49,
           "approach_then_transit": ["approach"] * 50 + ["transit"] * 149,
           "approach_transit_approach": ["approach"] * 30 + ["transit"] * 120 + ["approach"] * 49,
           "contact_in_transit": ["transit"] * 80 + ["contact"] * 20 + ["transit"] * 99}


# --- 1. timing: each tick within its class ------------------------------------------------------------------
@pytest.mark.parametrize("operator", [True, False], ids=["operator", "near"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_every_timed_tick_keeps_its_class_speed_and_accel(layout, operator):
    lim = timing.limits_for(Bot(OP, operator=True) if operator else Bot())
    S, rv, ra = _check_class(_line(), lim, LAYOUTS[layout])
    assert rv <= 1.0 + TOL and ra <= 1.0 + TOL, (rv, ra)
    if operator:  # the approach part at or under its own speed (was 0.47 rad/s against 0.4, 0.434 planned vs 0.38)
        v, _ = _ticks(_line()[0], S, lim.dt)
        assert v.max() <= lim.of("transit")[0] * (1 + TOL) and v.max() > 0.8  # transit still runs near its speed


@pytest.mark.parametrize("n", [6, 8, 12, 40])
def test_a_bent_path_keeps_the_class_accel_at_its_corners(n):
    lim = timing.limits_for(Bot(OP, operator=True))
    S, rv, ra = _check_class(_arc(n), lim, "transit")
    assert rv <= 1.0 + TOL and ra <= 1.0 + TOL, (rv, ra)
    full = timing.time_path(_arc(40), lim, classes="transit")
    assert len(S) <= 1.15 * len(full)  # (the few corners cost little time: only their stretch slows)


def test_the_slower_class_reaches_past_its_segments_by_the_averaging_window():
    ss = np.array([0.0, 1.0, 2.0, 3.0])
    grid = np.linspace(0.0, 3.0, 31)
    v = timing._class_on_grid(ss, grid, np.array([1.0, 0.4, 1.0]), np.array([0.2, 0.2, 0.2]))
    assert np.all(v[(grid >= 0.8 - 1e-9) & (grid <= 2.2 + 1e-9)] == 0.4) and np.all(v[grid < 0.75] == 1.0)
    same = timing._class_on_grid(ss, grid, np.array([0.5, 0.5, 0.5]), np.array([0.2, 0.2, 0.2]))
    assert np.array_equal(same, timing._on_grid(ss, grid, np.array([0.5, 0.5, 0.5])))  # one class: as before


# --- the twin picks' own paths ------------------------------------------------------------------------------
def _twin_calls():
    z = np.load(PATHS)
    names = [str(x) for x in z["class_names"]]
    for i in range(len(z["mode"])):
        a, b = z["q_off"][i], z["q_off"][i + 1]
        Q = z["q"][a:b, : z["dof"][i]]
        c = z["cls"][a - i:b - i - 1]
        sd = z["sd"][a - i:b - i - 1]
        classes = None if c[0] < 0 else [names[k] for k in c]
        yield str(z["mode"][i]), Q, classes, None if np.isnan(sd).all() else sd


@pytest.mark.parametrize("mode", ["operator", "near"])
def test_the_twin_picks_paths_keep_every_tick_within_its_class(mode):
    lim = timing.limits_for(Bot(OP, operator=True) if mode == "operator" else Bot())
    n = worst_v = worst_a = 0
    for m, Q, classes, sd in _twin_calls():
        if m != mode:
            continue
        _, rv, ra = _check_class(Q, lim, classes, sd)
        worst_v, worst_a, n = max(worst_v, rv), max(worst_a, ra), n + 1
    assert n >= 20
    assert worst_v <= 1.0 + TOL and worst_a <= 1.0 + TOL, (worst_v, worst_a)


# --- 2. a rehearsed replay keeps a joint the rehearsal ran up to its range -----------------------------------
def test_a_replay_does_not_cut_a_joint_short_at_its_range():
    from roplay.robot.fake import FakeRobot
    from roplay.sim.skills import SimSkills

    js = list(P.arms["right"].joints)
    hi = P.safe_range(js[6])[1]
    r = FakeRobot(P)
    q0 = np.array(r.joint_positions(js), float)
    W = np.vstack([q0, q0, q0])
    W[1, 6], W[2, 6] = hi - 0.2, hi - timing.CLIP_HAIR  # the wrist up to its range while the elbow goes on
    W[1, 3], W[2, 3] = q0[3] - 0.2, q0[3] - 0.5
    lim = timing.limits_for(r)
    S = timing.time_path(W, lim, classes="transit")
    S = np.minimum(S, np.array([P.safe_range(j)[1] - timing.CLIP_HAIR for j in js]))  # (as timing.stream clips)
    seg = [{**dict(zip(js, map(float, q))), "_t": k * lim.dt} for k, q in enumerate(np.vstack([q0, S]))]
    me = SimpleNamespace(gp=SimpleNamespace(iks={"right": SimpleNamespace(joints=js)}), P=P, r=r, _doing=lambda s: None)
    assert SimSkills._replay(me, seg, "right", "retreat_how") is not None
    sent = _sent(r, js, q0)
    _, a = _ticks(q0, sent, lim.dt)
    _, a_plan = _ticks(q0, S, lim.dt)
    assert a.max() <= a_plan.max() * (1 + TOL)  # the replay is the rehearsal's own commands (was a one-tick stop)
    assert np.abs(sent[1:] - S).max() < 1e-9  # (sent[0]: the rehearsal's first sample, where the arm stands)


def test_a_replay_joined_part_way_where_the_rehearsal_moved_is_timed_again():
    from roplay.robot.fake import FakeRobot
    from roplay.sim.skills import SimSkills

    js = list(P.arms["right"].joints)
    q0 = np.array(FakeRobot(P).joint_positions(js), float)
    W = np.vstack([q0, q0 + np.array([0.0, 0.0, 0.0, -0.6, 0.0, 0.0, 0.0])])
    lim = timing.limits_for(FakeRobot(P))
    S = timing.time_path(W, lim)
    seg = [{**dict(zip(js, map(float, q))), "_t": k * lim.dt} for k, q in enumerate(np.vstack([q0, S]))]
    k = len(S) // 2  # the arm stands (at rest) 5 mrad from where the rehearsal was mid-motion
    start = np.array([seg[k][j] for j in js]) + np.array([0.0, 0.0, 0.0, 0.005, 0.0, 0.0, 0.0])
    r = FakeRobot(P, start=dict(zip(js, map(float, start))))
    me = SimpleNamespace(gp=SimpleNamespace(iks={"right": SimpleNamespace(joints=js)}), P=P, r=r, _doing=lambda s: None)
    assert SimSkills._replay(me, seg, "right", "carry_how") is not None
    assert any(e.data.get("how") == "replay_from" for e in r.log if e.kind == "carry_how")
    sent = _sent(r, js, start)
    _, a = _ticks(start, sent, lim.dt)
    assert a.max() <= lim.acc * (1 + TOL), a.max()  # (the lead-in to rest, then the rehearsal's speed: ~v / dt)
    assert np.abs(sent[-1] - S[-1]).max() < 1e-9


# --- 3. move_tcp's fallback stream is timed -------------------------------------------------------------------
def test_move_tcp_fallback_streams_the_ik_steps_as_one_timed_path(monkeypatch):
    from roplay.motion import cartesian
    from roplay.motion.ik import ArmIK
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="fries")
    ik = ArmIK(r.profile, r.m, "right")
    ik.sync(r.d.qpos)
    p0, quat = ik.fk(frame="base")
    monkeypatch.setattr(cartesian, "straight_path", lambda *a, **k: None)  # the line can't be rehearsed
    step0, n = ik.step, {"k": 0}

    def binding(*a, **k):  # half way the IK's limits bind: its steps stop dead (a collision / joint limit)
        n["k"] += 1
        return ik.arm_q() if n["k"] > 40 else step0(*a, **k)

    monkeypatch.setattr(ik, "step", binding)
    sent = []
    servo0 = r.servo
    monkeypatch.setattr(r, "servo", lambda names, q: (sent.append(list(q)), servo0(names, q))[1])
    cartesian.move_tcp(r, ik, p0 + np.array([0.0, 0.0, 0.08]), quat, speed=0.05, sync_qpos=r.d.qpos)
    lim = timing.limits_for(r)
    q0 = np.array(sent[0], float)
    v, a = _ticks(q0, np.array(sent[1:], float), lim.dt)
    assert len(sent) > 10 and v.max() > 0.01
    assert a.max() <= lim.acc * (1 + TOL), a.max()  # (tick by tick it was a dead stop: ~v / dt)
    assert not r.health()


# --- 4. lookahead: a led tick never accelerates harder than its stretch of the plan ---------------------------
def test_the_lead_keeps_a_slow_class_accel():
    from roplay.runtime.g2 import arm_lookahead as LA

    lim = timing.limits_for(Bot(OP, operator=True))
    Q = _line()
    info = {}
    S = timing.time_path(Q, lim, classes=LAYOUTS["approach_transit_approach"], info=info)
    plan = np.vstack([Q[:1], S])
    acc_floor = min(a for _, _, a, _ in lim.classes)
    C, Pp, out = LA.advance(plan, lim.dt, [0.078, 0.078], cap_step=lim.cap * lim.dt, acc_step=acc_floor * lim.dt ** 2)
    assert out["mode"] is not None, out
    k = out["preroll"]
    aC = np.abs(np.diff(C, 2, axis=0)).max(axis=1) / lim.dt ** 2  # aC[i]: at C row i + 1 = plan row i + 1 - k
    cls_acc = np.concatenate([[info["tick_acc"][0]], info["tick_acc"]])  # per plan row
    near = int(np.ceil(0.078 / lim.dt)) + 2
    for i, x in enumerate(aC):
        j = i + 1 - k
        lo, hi = max(0, j - near), min(len(cls_acc), j + near + 1)
        if lo < hi:  # within its class (or the plan's own nearby: the class accel next door)
            assert x <= max(cls_acc[lo:hi].max(), acc_floor) * (1 + TOL), (i, x)
    approach = np.flatnonzero(cls_acc == lim.of("approach")[1])
    deep = [j for j in approach if np.all(cls_acc[max(0, j - near):j + near + 1] == lim.of("approach")[1])]
    rows = [j + k - 1 for j in deep if 0 <= j + k - 1 < len(aC)]
    assert aC[rows].max() <= lim.of("approach")[1] * (1 + TOL)  # deep in approach: the approach accel, not transit's


def test_operator_lookahead_floor_is_the_slowest_class():
    lim = timing.limits_for(Bot(OP, operator=True))
    assert min(a for _, _, a, _ in lim.classes) == speed_policy.class_limits(OP, lim.cap)["approach"][1] == 1.0
