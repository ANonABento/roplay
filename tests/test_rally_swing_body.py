"""Run 3, stage 0: swings keep the arm off the robot's own body (swing.check_plan's body check).

Run 2 found a swing ending with the arm 13 mm inside the IK's body model (a 1.0 rad/s twin cap, 60 fps what-if):
check_plan checked joint limits and the table / net only. The fixture is that run's worst accepted plan, re-found
by scripts/analysis/swing_body_gap_probe.py --old-rule (body gap -14 mm at the end of the stop segment)."""

import json
from pathlib import Path

import numpy as np

from roplay.rally.swing import SWING_BODY_GAP, Limits, check_plan

CASE = Path(__file__).parent / "data" / "rally_swing_body_case.json"


class _Replay:
    """A recorded plan (joint samples every dt) with SwingPlan's contract."""

    def __init__(self, names, q, dt, t_contact_rel, t0=10.0):
        self.names, self.q, self.dt = list(names), np.asarray(q, float), dt
        self.t_start, self.t_end = t0, t0 + dt * (len(q) - 1)
        self.t_contact = t0 + t_contact_rel
        self.kind = "replay"

    def at(self, t, names=None):
        x = (t - self.t_start) / self.dt
        i = int(np.clip(np.floor(x), 0, len(self.q) - 2))
        a = float(np.clip(x - i, 0.0, 1.0))
        return dict(zip(self.names, ((1 - a) * self.q[i] + a * self.q[i + 1]).tolist()))


def _twin():
    from roplay.rally.twin import RallyTwin

    return RallyTwin(seed=7, vel_override=1.0, stand_name="rally_stand", contact="published")


def test_check_plan_refuses_the_run2_swing_into_the_body():
    case = json.loads(CASE.read_text())
    tw = _twin()
    r = tw.rally
    assert list(r.names) == case["names"]
    plan = _Replay(case["names"], case["q"], case["dt"], case["t_contact_rel"])
    lim = Limits(*case["lim"])
    gaps = [r.body_gap(plan.at(t)) for t in np.arange(plan.t_start, plan.t_end, 0.005)]
    assert min(gaps) < 0.0  # the case really goes inside the body model
    assert check_plan(plan, r, lim, body=False).ok  # run 2's rule accepted it (the test can fail)
    g = check_plan(plan, r, lim)
    assert not g.ok and g.reason == "robot_refused" and "body" in g.detail, g


def test_a_swing_may_leave_a_pose_near_the_body_but_not_come_closer():
    """As the routes (test_rally_route): an arm already nearer than SWING_BODY_GAP (stopped there) may swing
    away; the bar is its own start gap. The body gap is stubbed so the test controls it."""
    case = json.loads(CASE.read_text())
    tw = _twin()
    r = tw.rally
    plan = _Replay(case["names"], case["q"], case["dt"], case["t_contact_rel"])
    lim = Limits(*case["lim"])
    q0 = plan.at(plan.t_start)
    far = lambda q: -0.005 + 0.5 * max(abs(q[j] - q0[j]) for j in q0)  # noqa: E731 -- grows leaving q0
    r.body_gap = far
    assert check_plan(plan, r, lim).ok
    r.body_gap = lambda q: -0.005 - 0.5 * max(abs(q[j] - q0[j]) for j in q0)  # comes closer than it started
    g = check_plan(plan, r, lim)
    assert not g.ok and g.reason == "robot_refused"
    assert SWING_BODY_GAP == 0.01


def test_late_reaim_keeps_the_body_rule():
    """rally_play._correct (the late across-the-face re-aim) refuses an offset that would take the arm into the
    body model."""
    import roplay.rally.rally_play as rp

    case = json.loads(CASE.read_text())
    tw = _twin()
    r = tw.rally
    plan = _Replay(case["names"], case["q"], case["dt"], case["t_contact_rel"])
    pos, R = r.kin.fk(plan.at(plan.t_contact))
    plan.n = r.table.rot_to_table(R)[:, 2]  # the blade's face normal there
    plan.p = r.table.to_table(pos)
    lim = Limits(*case["lim"])

    class _Ekf:  # a ball 6 cm to the side of the planned contact, across the face
        t = plan.t_start

        def path(self, T):
            ts = np.arange(0, T, 0.005)
            p = plan.p + np.array([0.0, 0.06, 0.0])
            return ts, np.repeat(p[None], len(ts), 0), np.zeros((len(ts), 3)), []

        def state_at(self, t):
            return plan.p + np.array([0.0, 0.06, 0.0]), np.zeros(3)

    r.correct_stats = {}
    calls = []

    def gap(q):  # the arm's pose now is clear (the bar: SWING_BODY_GAP); every pose of the re-aimed path is not
        calls.append(1)
        return 0.05 if len(calls) == 1 else -0.5

    r.body_gap = gap
    off = rp._correct(r, lim, plan, None, _Ekf(), plan.t_start + 0.3)
    assert off is None
    assert r.correct_stats.get("robot body", 0) == 1, r.correct_stats
