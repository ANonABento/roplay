"""Reach maps: agree with the IK, safe seeds, follow the torso when it leans."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
mink = pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.motion import ArmIK  # noqa: E402
from roplay.motion.reach import ReachMap, build, torso_frame  # noqa: E402
from roplay.robot.safety import position_violations  # noqa: E402

P = load_profile("agibot_g2_omnipicker")
LEAN = P.groups["body"][2]  # waist pitch


@pytest.fixture(scope="module")
def model():
    from roplay.sim.g2_model import load_model

    return load_model().compile()


@pytest.fixture(scope="module")
def small(model):
    """A quick, coarse map (the real one has ~15x the samples)."""
    return build(P, model, "right", samples=120_000, refine=60_000, log=None)


@pytest.fixture(scope="module")
def ik(model):
    from roplay.sim.view import ready_ctrl

    d = mujoco.MjData(model)
    ctrl = ready_ctrl(model, P)
    for i in range(model.nu):
        d.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = ctrl[i]
    a = ArmIK(P, model, "right")
    a.sync(d.qpos)
    return a


def _turn_z_to(R, a):
    """R rotated (smallest turn) so its z axis points along a."""
    z = R[:, 2]
    v, c = np.cross(z, a), float(np.dot(z, a))
    if np.linalg.norm(v) < 1e-9:
        return R
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + K + K @ K / (1 + c)) @ R


def test_stored_seeds_are_safe(small):
    bad = [i for i in range(0, len(small.q), 97)
           if position_violations(P, dict(zip(small.joints, map(float, small.q[i]), strict=True)))]
    assert not bad


def test_where_the_map_says_comfy_the_ik_gets_there(small, ik, model):
    t, _ = torso_frame(model, P)
    rng = np.random.default_rng(0)
    cells = np.argwhere(small.score > 0.5)
    ok, n = 0, 30
    for k in rng.choice(len(cells), n, replace=False):
        i, j, l, b = cells[k]
        p = small.origin + small.cell * np.array([i, j, l])
        seed = {jn: float(v) for jn, v in zip(small.joints, small.q[small.q_index[i, j, l, b]], strict=True)}
        saved = ik.cfg.q.copy()
        R_seed = mink.SO3(ik.fk(seed, frame="base")[1]).as_matrix()
        ik.sync(saved)
        quat = mink.SO3.from_matrix(_turn_z_to(R_seed, small.dirs[b])).wxyz
        # the map leaves the other arm out (it can move away); judge the map on the same terms
        r = ik.solve(t + p, quat, frame="base", seed=seed, ignore=("arm_l_", "gripper_l_"))
        ok += r.ok
    assert ok >= n - 3, f"{ok}/{n}"


def test_where_the_map_says_no_the_ik_cant_either(small, ik, model):
    """Points just past the edge of the map's reach (nothing in any direction)."""
    t, _ = torso_frame(model, P)
    rng = np.random.default_rng(1)
    misses, n = 0, 0
    while n < 15:
        p = np.array([rng.uniform(0.6, 1.1), rng.uniform(-0.9, 0.2), rng.uniform(-0.8, 0.2)])
        if small.score_at(p) > 0 or np.linalg.norm(p) > 0.95:  # skip far-away freebies
            continue
        n += 1
        misses += not ik.solve(t + p, None, frame="base").ok
    assert misses >= n - 2, f"IK reached {n - misses}/{n} points the map calls unreachable"


def test_leaning_moves_the_reach_forward(small, model):
    up, lean = torso_frame(model, P), torso_frame(model, P, {LEAN: 0.5})
    assert lean[0][0] > up[0][0] + 0.10  # the arm mount comes forward
    far = (0.85, -0.25, 0.76 + 0.03 - 0.067)  # 0.85 m out, just above a 0.76 m table
    assert small.score_base(up, far) == 0.0
    assert small.score_base(lean, far) > 0.2


def test_seed_and_best_approach_in_base_frame(small, model):
    T = torso_frame(model, P)
    p = (0.5, -0.25, 0.75)
    s, a = small.best_approach_base(T, p)
    assert s > 0.5 and abs(np.linalg.norm(a) - 1) < 1e-6
    assert small.score_base(T, p, a) == pytest.approx(s)
    assert small.seed_base(T, p, a) is not None
    assert small.score_base(T, (3.0, 0, 0)) == 0.0 and small.seed_base(T, (3.0, 0, 0)) is None


def test_save_and_read_round_trip(small, tmp_path):
    f = tmp_path / "m.npz"
    small.save(f)
    back = ReachMap.read(f)
    assert back.joints == small.joints and np.allclose(back.origin, small.origin)
    assert np.allclose(back.score, small.score, atol=1e-3) and np.array_equal(back.q_index, small.q_index)
    p = (0.55, -0.2, -0.5)
    assert back.score_at(p) == pytest.approx(small.score_at(p), abs=1e-3)


def test_cached_load_builds_once(model, tmp_path):
    kw = dict(samples=8_000, refine=0, log=None)
    a = ReachMap.load(P, "left", model, cache_dir=tmp_path, **kw)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    b = ReachMap.load(P, "left", model, cache_dir=tmp_path, **kw)
    assert np.allclose(a.score, b.score, atol=1e-3)
    assert math.isclose(a.cell, b.cell)


def test_map_cache_key_ignores_float_noise_but_not_the_model():
    """The cached map's key: the same model compiled on two machines (last-bit float differences)
    gets the same key; a real change to the model gets a new one (the map is rebuilt, never reused
    stale). The key also covers reach.py's code and the twin's source hash."""
    import copy

    from roplay.embodiment import load_profile
    from roplay.motion.reach import _fingerprint
    from roplay.sim.g2_model import load_model

    P = load_profile("agibot_g2_omnipicker")
    m = load_model().compile()
    m2 = copy.deepcopy(m)
    m2.body_pos[3] += 1e-12
    assert _fingerprint(m, P, {}) == _fingerprint(m2, P, {})
    m2.body_pos[3] += 1e-3
    assert _fingerprint(m, P, {}) != _fingerprint(m2, P, {})
