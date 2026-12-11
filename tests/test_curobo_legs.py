"""cuRobo before the skills (step 4: roplay.sim.curobo_legs.ServiceLegs, jointplan's hook, the fit memo). None of
this needs CUDA or cuRobo: the service is absent or faked."""

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile

PROFILE = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075], x=0.64,
                                        y=-0.12, yaw=0.0, mass=0.1)])
    return SimRobot(scene=to_scene(meas), sensor_noise=False)


@pytest.fixture(scope="module")
def iks(twin):
    from roplay.motion.ik import ArmIK

    return {a: ArmIK(PROFILE, twin.m, a) for a in PROFILE.arms}


def _q_now(twin, joints):
    m = twin.m
    return {j: float(twin.d.qpos[m.jnt_qposadr[m.joint(j).id]]) for j in joints}


def _move(twin):
    """A small right-arm move from the twin's pose, and a joint-space box across its straight line (the caller's
    `valid`): the straight move fails, the RRT must go round."""
    J = list(PROFILE.arms["right"].joints)
    a = _q_now(twin, J)
    b = dict(a)
    b[J[0]] += 0.3
    b[J[1]] += 0.3
    mid = {j: 0.5 * (a[j] + b[j]) for j in J[:2]}

    def valid(q):
        return not (abs(q[J[0]] - mid[J[0]]) < 0.05 and abs(q[J[1]] - mid[J[1]]) < 0.05)

    return a, b, valid


@pytest.fixture
def no_hook():
    from roplay.motion import jointplan

    jointplan.set_hook(None)
    yield
    jointplan.set_hook(None)


# --- jointplan: the hook and path_clear ------------------------------------------------------------------------
def test_the_rrt_is_unchanged_without_a_hook_or_with_one_that_declines(twin, iks, no_hook):
    """plan_joint_path with no hook and with a hook that answers None gives the same path (the hook is only a
    first try); the hook is asked only once the straight move has failed, with the RRT's own edge check."""
    from roplay.motion import jointplan

    a, b, valid = _move(twin)
    base = jointplan.plan_joint_path(iks, a, b, sync_qpos=twin.d.qpos, profile=PROFILE, valid=valid)
    calls = []

    def hook(**kw):
        calls.append(kw)
        return None

    jointplan.set_hook(hook)
    again = jointplan.plan_joint_path(iks, a, b, sync_qpos=twin.d.qpos, profile=PROFILE, valid=valid)
    assert base is not None and again == base
    assert len(calls) == 1 and not calls[0]["edge"](calls[0]["a"], calls[0]["b"])  # (the straight move failed)
    jointplan.set_hook(hook)
    calls.clear()
    straight = jointplan.plan_joint_path(iks, a, b, sync_qpos=twin.d.qpos, profile=PROFILE)  # (clear: no RRT)
    assert straight is not None and len(straight) == 2 and not calls


def test_a_hook_path_is_what_the_rrt_returns(twin, iks, no_hook):
    """A hook's answer stands in for the RRT search (the poses as the RRT returns them: dicts over the names)."""
    from roplay.motion import jointplan

    a, b, valid = _move(twin)
    names = list(b)
    detour = dict(a)
    detour[names[0]] = b[names[0]]  # first one joint, then the other: round the box

    def hook(**kw):
        pts = [np.array([q[n] for n in kw["names"]]) for q in (a, detour, b)]
        return pts if all(kw["edge"](x, y) for x, y in zip(pts[:-1], pts[1:])) else None

    jointplan.set_hook(hook)
    got = jointplan.plan_joint_path(iks, a, b, sync_qpos=twin.d.qpos, profile=PROFILE, valid=valid)
    assert got is not None and len(got) == 3
    assert all(abs(got[1][n] - detour[n]) < 1e-12 for n in names)


def test_path_clear_is_the_rrts_rule(twin, iks):
    """path_clear: None for the RRT's straight move when it would take it; the caller's rule and the gap refuse."""
    from roplay.motion import jointplan

    a, b, valid = _move(twin)
    assert jointplan.path_clear(iks, [a, b], twin.d.qpos, profile=PROFILE) is None
    assert "caller" in jointplan.path_clear(iks, [a, b], twin.d.qpos, valid=valid, profile=PROFILE)
    J = list(PROFILE.arms["right"].joints)
    lo, hi = PROFILE.safe_range(J[1])
    far = {**a, J[1]: hi + 0.1}
    assert jointplan.path_clear(iks, [a, far], twin.d.qpos, profile=PROFILE) == "outside a safe range"
    q_before = {k: ik.cfg.q.copy() for k, ik in iks.items()}
    jointplan.path_clear(iks, [a, b], twin.d.qpos, profile=PROFILE)
    assert all(np.array_equal(q_before[k], ik.cfg.q) for k, ik in iks.items())  # (the IKs put back)


# --- ServiceLegs ------------------------------------------------------------------------------------------------
def test_an_unbound_planner_answers_nothing(iks):
    """Not bound to a rehearsal (or after it): no reach, no retreat, the grips in their order, no RRT stand-in."""
    from roplay.sim.curobo_legs import ServiceLegs
    from roplay.sim.curobo_service import Client

    lp = ServiceLegs(Client("/nonexistent/roplay_curobo.sock"))
    J = list(PROFILE.arms["right"].joints)
    q = {j: 0.0 for j in J}
    assert lp.reach(iks, "right", q, q, np.zeros(1), 0.08, "grab") is None
    assert lp.retreat(iks, "right", q, q, np.zeros(1)) is None
    cands = ["a", "b", "c"]
    assert lp.rank_grips(object(), None, cands, [], (0, 0, 0), 0.08) == cands
    assert lp.trial([q]) is None
    assert not lp.asks


def test_thin_keeps_the_ends_and_spaces_the_rest():
    from roplay.sim.curobo_legs import SUB_STEP, thin

    Q = np.linspace(0, 1, 101)[:, None] * np.array([[1.0, 0.5]])
    W = thin(Q)
    assert np.array_equal(W[0], Q[0]) and np.array_equal(W[-1], Q[-1])
    steps = np.abs(np.diff(W, axis=0)).max(axis=1)
    assert (steps[:-1] >= SUB_STEP - 1e-9).all() and (steps <= SUB_STEP + 0.0101).all()


@pytest.mark.slow
def test_no_service_is_the_split_rehearsal_exactly(monkeypatch):
    """Split on, ServiceLegs with nothing listening (every ask fails fast): the 12-05 cube look gives exactly the
    split rehearsal's result -- verdict, grip, tries, the twin's time, the gate's report -- (the fit memo and the
    kept unseen space are the same answers), and the planner leaves no hook behind."""
    from pathlib import Path

    from roplay.motion import jointplan
    from roplay.sim.curobo_legs import ServiceLegs
    from roplay.sim.curobo_service import Client
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "off")
    meas = load(root / "data" / "robot" / "a1" / "cube_1205" / "scene.yaml")
    j0 = dict(meas.views[0].joints)
    a = rehearse_grips(meas, "obj_4", j0, arms=["right"], prior=False, split=True)
    lp = ServiceLegs(Client("/nonexistent/roplay_curobo.sock"))
    b = rehearse_grips(meas, "obj_4", j0, arms=["right"], prior=False, split=True, planner=lp)

    def key(o):
        cl = {k: v for k, v in (o.get("clearance") or {}).items() if k != "cost_s"}
        return (o["ok"], o.get("why"), (o.get("pick") or {}).get("data", {}).get("grip"),
                [t.get("grip") for t in o["tries"]], o.get("t_sim_s"), cl)

    assert key(a) == key(b)
    asked = [x for x in lp.asks if x["where"] not in ("grip_rank",) and x.get("curobo") != "cached"]
    assert asked and all(str(x.get("curobo", "")).startswith("no service") for x in asked)
    assert not any(x.get("used") for x in lp.asks)  # (nothing of cuRobo's ran)
    assert jointplan._HOOK is None
    assert lp._fit_memo  # (the memo was used: the tries shared their finger fits)
