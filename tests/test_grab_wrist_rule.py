"""The grab's reach keeps the coupled wrist rule (|j6| + |j7| <= 1.92) on every pose it streams.

Twin 12-11 (greeting demo, "put the can and the sock roll in the bin"): the sock roll's pick stopped at 38.8 s,
`sum|idx66_arm_r_joint6+idx67_arm_r_joint7| = 1.920 > 1.92`. The reach was a hand line whose wrist rode the rule
(the IK keeps RULE_MARGIN_RAD under it) with the plan's pre-grasp turn added along it (grab.turn_on_the_way): that
offset is no blend of checked poses, and where it turned the wrist further out the pose went over. The 12-06 fix
(jointplan.coupled_rules) covered the RRT's samples only. Quick: no rehearsal."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment.profile import load_profile  # noqa: E402
from roplay.robot.safety import position_violations  # noqa: E402

P = load_profile("agibot_g2_omnipicker")
J = list(P.arms["right"].joints)
J6, J7 = "idx66_arm_r_joint6", "idx67_arm_r_joint7"
RULE = next(r for r in P.safety_rules.sum_abs_max if r.joints == [J6, J7])
# the bench's sock-roll reach on demo_table (12-11, rounded): the hand line's first and last arm shapes
LINE_A = dict(zip(J, (-1.347, -1.106, 1.873, -2.191, -0.053, -0.563, 1.356)))
LINE_B = dict(zip(J, (-1.393, -1.268, 1.325, -1.715, -0.871, -0.976, 0.772)))
RIDE = 0.75  # share of the line the wrist rides the rule on (the bench's: 23 of 30 poses)
OUTWARD = (0.002, 0.01, 0.05)  # rad the pre-grasp's j7 sits past the line's end (1.2 mrad was enough on 12-11)


@pytest.fixture(scope="module")
def twin():
    import mujoco

    from roplay.motion.ik import ArmIK
    from roplay.sim.g2_model import load_model
    from roplay.sim.view import ready_ctrl

    m = load_model().compile()
    d = mujoco.MjData(m)
    ctrl = ready_ctrl(m, P)
    for i in range(m.nu):
        d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] = ctrl[i]
    return {a: ArmIK(P, m, a) for a in P.arms}, d.qpos.copy()


def _riding_line(n: int = 30):
    """A hand line's joints (as line_reach returns them) whose wrist rides the rule at the IK's margin, then eases
    off it to LINE_B's wrist."""
    from roplay.motion.shared import RULE_MARGIN_RAD

    top = RULE.max - RULE_MARGIN_RAD
    k_off = int(RIDE * n)
    rows = []
    for k in range(n):
        f = k / (n - 1)
        q = {j: LINE_A[j] + f * (LINE_B[j] - LINE_A[j]) for j in J}
        if k < k_off:
            q[J7] = top - abs(q[J6])
        else:
            g = (k - k_off + 1) / (n - k_off)
            q[J7] = (1 - g) * (top - abs(q[J6])) + g * LINE_B[J7]
        rows.append(q)
    return rows


def _wrist(rows):
    return np.array([abs(r[J6]) + abs(r[J7]) for r in rows])


@pytest.mark.parametrize("out", OUTWARD)
def test_the_reach_turned_on_the_way_keeps_the_coupled_wrist_rule(twin, out):
    """The pre-grasp's wrist a little further out than the line's end: every pose of the turned reach passes the
    safety check with RULE_MARGIN_RAD to spare, and the reach still starts and ends where it did."""
    from roplay.motion.grab import turn_on_the_way
    from roplay.motion.shared import RULE_MARGIN_RAD

    iks, qpos = twin
    line = _riding_line()
    assert not any(position_violations(P, r) for r in line)
    q_to = dict(line[-1])
    q_to[J7] += out
    assert _wrist([q_to])[0] <= RULE.max - RULE_MARGIN_RAD and not position_violations(P, q_to)

    path = turn_on_the_way(iks, line, q_to, qpos, None, P)
    assert path is not None  # the turn is clear: kept, not refused
    bad = [(k, position_violations(P, r)) for k, r in enumerate(path) if position_violations(P, r)]
    assert not bad, f"{len(bad)} poses the safety check refuses, first {bad[0]}"
    assert _wrist(path).max() <= RULE.max - RULE_MARGIN_RAD + 1e-12
    assert path[0] == {j: line[0][j] for j in J}
    assert max(abs(path[-1][j] - q_to[j]) for j in J) < 1e-12


def test_a_turn_that_keeps_inside_runs_as_it_was_planned(twin):
    """The pre-grasp's wrist further in than the line's end (the bench's own case): every pose as T = line + w d
    gives it, to the bit (the rehearsal goldens compare paths bit for bit)."""
    from roplay.motion.grab import turn_on_the_way

    iks, qpos = twin
    line = _riding_line()
    q_to = dict(line[-1])
    q_to[J7] -= 0.05
    path = turn_on_the_way(iks, line, q_to, qpos, None, P)
    assert path is not None
    Q = np.array([[r[j] for j in J] for r in line])
    end = np.array([q_to[j] for j in J])
    ss = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(Q, axis=0)).max(axis=1))])
    u = ss / ss[-1]
    T = Q + (u * u * (3 - 2 * u))[:, None] * (end - Q[-1])[None, :]
    assert np.array_equal(np.array([[r[j] for j in J] for r in path]), T)


def test_keep_in_rules_moves_only_what_crosses():
    """Rows inside are returned exactly; a row over the rule goes onto max - RULE_MARGIN_RAD; a reference row already
    closer than that (an IK point a round-off past it) is the bound instead, never past the rule; the joint box too."""
    from roplay.motion.jointplan import keep_in_rules
    from roplay.motion.shared import RULE_MARGIN_RAD

    i6, i7 = J.index(J6), J.index(J7)
    inside = np.array([LINE_B[j] for j in J])
    over = inside.copy()
    over[i6], over[i7] = -0.9, RULE.max - 0.9 + 0.01
    near = inside.copy()
    near[i6], near[i7] = -0.9, RULE.max - 0.9 - RULE_MARGIN_RAD + 7e-7  # the IK's 12-11 round-off
    lo4 = P.safe_range(J[3])[0]
    box = inside.copy()
    box[3] = lo4 - 0.01
    P_in = np.vstack([inside, over, over, box])
    ref = np.vstack([inside, inside, near, inside])
    out = keep_in_rules(P, J, P_in, ref)
    assert np.array_equal(out[0], inside)
    assert abs(out[1, i6]) + abs(out[1, i7]) == pytest.approx(RULE.max - RULE_MARGIN_RAD, abs=1e-12)
    assert abs(out[2, i6]) + abs(out[2, i7]) == pytest.approx(abs(near[i6]) + abs(near[i7]), abs=1e-12)
    assert out[3, 3] == pytest.approx(lo4 + RULE_MARGIN_RAD, abs=1e-12)
    assert not any(position_violations(P, dict(zip(J, map(float, r)))) for r in out)


def test_every_planner_keeps_the_same_margin_to_the_rules():
    """One margin for the IK's QP rows, the batched IK's projection, the RRT's floor and keep_in_rules."""
    from roplay.motion import grasp_search, ik, jointplan, shared

    import mujoco

    from roplay.sim.g2_model import load_model

    assert jointplan.COUPLED_MIN == shared.RULE_MARGIN_RAD
    m = load_model().compile()
    lim = ik._SafetyLimit(m, P, J)
    lo, hi = P.safe_range(J[0])
    assert lim.box[0] == (J[0], lo + shared.RULE_MARGIN_RAD, hi - shared.RULE_MARGIN_RAD)
    d = mujoco.MjData(m)
    chain = grasp_search.ArmChain(m, P, "right", d.qpos)
    Qa = np.zeros((1, len(J)))
    Qa[0, J.index(J6)], Qa[0, J.index(J7)] = -1.0, RULE.max
    got = chain.project(Qa)[0]
    assert abs(got[J.index(J6)]) + abs(got[J.index(J7)]) == pytest.approx(RULE.max - shared.RULE_MARGIN_RAD)
