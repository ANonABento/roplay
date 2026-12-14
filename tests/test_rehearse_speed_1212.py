"""Rehearsal speed 12-12 (docs/research/rehearse_speed_1212.md): less work for the very same answers. Each faster piece
against the plain one it replaced, bit for bit (or, for a yes / no check, the same yes / no): the joint planner's pose
check and leg order, the grasp search's batched restarts, the finger profile's cross-sections."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.embodiment.profile import load_profile  # noqa: E402
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")
PROFILE = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76, depth=0.9, length=1.6),
                        bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.06, 0.06, 0.07], x=0.64,
                                        y=-0.12, yaw=0.3, mass=0.1)])
    r = SimRobot(scene=to_scene(meas), sensor_noise=False)
    return r, SimSkills(r, stationary=True, allow_torso=False)


# --- jointplan ---------------------------------------------------------------------------------------------------
def test_edge_order_checks_every_pose_once():
    from roplay.motion.jointplan import _edge_order

    for n in range(1, 80):
        o = _edge_order(n)
        assert sorted(o) == list(range(1, n + 1)), n
    assert _edge_order(9)[0] == 5  # (the middle first)


def _poses(sk, n, seed):
    """Arm (and some torso) poses around the arm now, many of them near the table, the cube or the body."""
    rng = np.random.default_rng(seed)
    ik = sk.gp.iks["right"]
    now = sk.r.joint_positions(ik.joints)
    out = []
    for k in range(n):
        q = {j: float(np.clip(v + rng.normal(0.0, 0.6), *PROFILE.safe_range(j))) for j, v in zip(ik.joints, now)}
        if k % 3 == 0:
            for j in PROFILE.groups.get("body", [])[:2]:
                lo, hi = PROFILE.safe_range(j)
                q[j] = float(rng.uniform(max(lo, -0.3), min(hi, 0.3)))
        out.append(q)
    return out


def test_pose_check_is_the_gap_rule(twin):
    """jointplan._clear(q, need) == (_gap(q) >= need) at every need around each pose's own gap (where the early
    stop matters), with items ignored or not; ArmIK.min_gap(below=) is the smallest gap whenever that isn't under
    `below`, and under it exactly when the smallest is."""
    from roplay.motion.jointplan import _clear, _gap

    r, sk = twin
    iks = sk.gp.iks
    for ik in iks.values():
        ik.sync(r.d.qpos)
    checked = below = 0
    for q in _poses(sk, 60, 7):
        for ignore in ((), ("cube_0",)):
            g = _gap(iks, q, ignore)
            for need in (g - 1e-9, g, g + 1e-9, g - 0.01, g + 0.01, 0.003, 0.02, 0.05):
                assert _clear(iks, q, ignore, need) == (g >= need), (q, ignore, g, need)
                checked += 1
                below += g < need
            for ik in iks.values():
                ik.set_joints(q)
                full = ik.min_gap(ignore)
                for b in (full - 1e-6, full, full + 1e-6, 0.02):
                    got = ik.min_gap(ignore, below=b)
                    assert (got < b) == (full < b) and (got == full or got < b), (full, b, got)
    assert checked > 500 and below > 100


def test_planned_joint_paths_are_unchanged(twin):
    """plan_joint_path with the faster pose check and leg order gives the same path, pose for pose, as with the plain
    ones (every pose's _gap, legs walked from their start), on moves whose straight way is blocked (the RRT runs)."""
    from roplay.motion import jointplan as JP

    r, sk = twin
    iks = sk.gp.iks
    ik = iks["right"]
    now = dict(zip(ik.joints, r.joint_positions(ik.joints)))
    plain_clear = lambda iks_, q, ignore, need: JP._gap(iks_, q, ignore) >= need  # noqa: E731
    plain_order = lambda n: tuple(range(1, n + 1))  # noqa: E731
    rrt = 0
    for q in _poses(sk, 14, 11):
        goal = {j: q[j] for j in ik.joints}
        new = JP.plan_joint_path(iks, now, goal, sync_qpos=r.d.qpos, profile=PROFILE)
        fast_clear, fast_order = JP._clear, JP._edge_order
        JP._clear, JP._edge_order = plain_clear, plain_order
        try:
            old = JP.plan_joint_path(iks, now, goal, sync_qpos=r.d.qpos, profile=PROFILE)
        finally:
            JP._clear, JP._edge_order = fast_clear, fast_order
        assert (new is None) == (old is None)
        if new is not None:
            assert len(new) == len(old) and all(a == b for a, b in zip(new, old))
            rrt += len(new) > 2
    assert rrt >= 2  # (some moves did need the search)


# --- grasp search: the restarts in one batch ---------------------------------------------------------------------
def _old_solve(gs, ch, P, R, T, qa_now, monkeypatch):
    """GraspSearch._solve as before 12-12: the warm starts, then each random restart solved on its own."""
    from roplay.motion import grasp_search as G

    n_restarts = G.RESTARTS
    monkeypatch.setattr(G, "RESTARTS", 0)
    try:
        Q, pe, re = gs._solve(ch, P, R, T, qa_now)
    finally:
        monkeypatch.setattr(G, "RESTARTS", n_restarts)
    e = gs._err(pe, re)
    miss = np.flatnonzero(e > 1.0)
    if len(miss) and n_restarts:
        rng = np.random.default_rng(G.RESTART_SEED)
        best_nat = np.full(len(miss), np.inf)
        for _ in range(n_restarts):
            Q0 = ch.project(rng.uniform(ch.lo, ch.hi, (len(miss), 7)))
            Qr, per, rer = ch.ik(P[miss], R[miss], Q0, T[miss], q_pref=None)
            er_ = gs._err(per, rer)
            nat = (np.abs(Qr - qa_now) * np.array([3.0] + [1.0] * 6)).sum(1)
            take = ((er_ <= 1.0) & ((e[miss] > 1.0) | (nat < best_nat))) | ((e[miss] > 1.0) & (er_ < e[miss]))
            Q[miss[take]], pe[miss[take]], re[miss[take]] = Qr[take], per[take], rer[take]
            best_nat = np.where(take & (er_ <= 1.0), nat, best_nat)
            e[miss] = gs._err(pe[miss], re[miss])
    return Q, pe, re


@pytest.mark.parametrize("lean", [False, True])
def test_batched_restarts_give_the_sequential_answers(twin, lean, monkeypatch):
    """The grasp IK with its random restarts solved as one batch: the same joints and errors, bit for bit, as each
    restart on its own (reachable targets, ones only a restart reaches, and ones out of reach; one torso pose for all,
    or several)."""
    from roplay.motion.grasp_search import ArmChain, GraspSearch

    r, sk = twin
    ch = ArmChain(sk.gp.m, sk.P, "right", r.d.qpos)
    gs = GraspSearch(sk.gp)
    rng = np.random.default_rng(3)
    n = 90
    Qa = ch.project(rng.uniform(ch.lo, ch.hi, (n, 7)))
    T = np.repeat(ch.q_now[None, :ch.nt], n, 0)
    if lean and ch.nt:
        T[::3, -1] += 0.2
    P, R, _ = ch.fk(ch.full(Qa, T))
    P[::4] += rng.normal(0.0, 0.4, (len(P[::4]), 3))  # (a quarter moved off: many out of reach)
    qa = ch.q_now[ch.nt:]
    new = gs._solve(ch, P.copy(), R.copy(), T.copy(), qa.copy())
    old = _old_solve(gs, ch, P.copy(), R.copy(), T.copy(), qa.copy(), monkeypatch)
    for a, b in zip(new, old):
        assert np.array_equal(a, b)
    assert (gs._err(new[1], new[2]) > 1.0).sum() >= 5  # (misses: the restarts ran)


# --- the finger profile ------------------------------------------------------------------------------------------
def _section_loop(V, z, sign):
    """fingers._section as it was: one height at a time."""
    i, j = np.triu_indices(len(V), 1)
    za, zb = V[i, 2], V[j, 2]
    ya, yb = sign * V[i, 1], sign * V[j, 1]
    lo, hi = np.minimum(za, zb), np.maximum(za, zb)
    out = np.full(len(z), np.inf)
    for k, zk in enumerate(z):
        m = (lo <= zk) & (hi >= zk)
        if not m.any():
            continue
        dz = zb[m] - za[m]
        t = np.where(np.abs(dz) > 1e-12, (zk - za[m]) / np.where(np.abs(dz) > 1e-12, dz, 1.0), 0.0)
        y = ya[m] + t * (yb[m] - ya[m])
        y = np.minimum(y, np.where(np.abs(dz) <= 1e-12, np.minimum(ya[m], yb[m]), np.inf))
        out[k] = float(y.min())
    return out


def test_finger_sections_are_the_loops(twin):
    """fingers._section (all heights at once) == the height-by-height loop, bit for bit: on the real finger bodies at
    several openings and on random hulls with flat edges and heights they don't reach."""
    from roplay.motion import fingers as F
    from roplay.motion.stance import set_gripper

    r, sk = twin
    m = sk.gp.m
    z = np.arange(F.Z_LO, F.Z_HI + 1e-9, F.Z_STEP)
    d = mujoco.MjData(m)
    ee = PROFILE.arms["right"].end_effector
    site = m.site(f"{ee}_tcp").id
    n = 0
    for w in (0.0, 0.03, 0.09):
        set_gripper(m, d.qpos, PROFILE, ee, w)
        mujoco.mj_kinematics(m, d)
        for b in F.pad_bodies(m, "right"):
            V = F.finger_vertices(m, d, b, site)
            for sign in (1.0, -1.0):
                assert np.array_equal(F._section(V, z, sign), _section_loop(V, z, sign))
                n += 1
    rng = np.random.default_rng(5)
    for _ in range(20):
        V = rng.normal(0.0, 0.02, (rng.integers(2, 40), 3))
        V[: len(V) // 3, 2] = V[0, 2]  # flat edges
        assert np.array_equal(F._section(V, z, 1.0), _section_loop(V, z, 1.0))
    assert n >= 6
