"""Stroke learning on today's base (12-14, step 4): the GPU env's dead-time replay, the numpy PPO policy, the
deployed forward pass and its time budget. TWIN ONLY code; nothing here is on the robot path."""
import time

import numpy as np

from roplay.rally.np_policy import Adam, GaussianMLP
from roplay.rally.stroke_rebuild import apply_dead_time, targets_of
from roplay.rally.stroke_residual import N_ACT, N_OBS, TGT_PRE, ResidualPolicy

RATE, SUBSTEPS = 100.0, 5


def _zoh_tick_means(tgt, dead):
    """SimRobot._apply_delay, step by step: at each physics step the last target sent >= dead ago; per tick the mean."""
    L, J = tgt.shape
    H = L - TGT_PRE
    dt = 1.0 / RATE / SUBSTEPS
    out = np.zeros((H, J))
    for i in range(H):
        for s in range(SUBSTEPS):
            t = (TGT_PRE + i) / RATE + s * dt
            for j in range(J):
                k = int(np.floor((t - dead[j]) * RATE + 1e-9))  # sent at tick times k / RATE
                out[i, j] += tgt[k, j] / SUBSTEPS
    return out


def test_dead_time_replay_is_the_cpu_twins_hold_per_tick():
    rng = np.random.default_rng(0)
    tgt = np.cumsum(rng.normal(0, 0.01, (TGT_PRE + 30, 7)), 0)
    dead = np.array([0.040, 0.040, 0.040, 0.070, 0.050, 0.055, 0.045])  # arm_dyn.ARM_RESPONSE_FAST_1208
    got = apply_dead_time(tgt[None], dead[None], RATE, SUBSTEPS)[:, 0]
    np.testing.assert_allclose(got, _zoh_tick_means(tgt, dead), atol=1e-6)
    # a whole-tick dead time is a pure shift
    got4 = apply_dead_time(tgt[None], np.full((1, 7), 0.04), RATE, SUBSTEPS)[:, 0]
    np.testing.assert_allclose(got4, tgt[TGT_PRE - 4:TGT_PRE - 4 + 30], atol=1e-6)


def test_targets_of_pads_short_history():
    rec = {"tgt": np.arange(12 * 7, dtype=float).reshape(12, 7), "tgt_pre": 2}
    t = targets_of(rec, 20)
    assert t.shape == (TGT_PRE + 20, 7)
    np.testing.assert_array_equal(t[TGT_PRE - 2], rec["tgt"][0])
    np.testing.assert_array_equal(t[0], rec["tgt"][0])  # (front-padded with the first target)
    np.testing.assert_array_equal(t[-1], rec["tgt"][-1])  # (held past the recording)


def test_ppo_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    pol = GaussianMLP(N_OBS, N_ACT, hid=8, std0=0.4, seed=2)
    pol.W[-1] *= 50  # (away from the near-zero start so every term matters)
    obs = rng.normal(size=(16, N_OBS))
    u, _, lp = pol.sample(obs, rng)
    lp = lp - 0.05  # ratio != 1, some samples clipped
    adv = rng.normal(size=16)
    loss, grads = pol.ppo_grads(obs, u, lp, adv, clip=0.2, ent=0.01, l2_mean=0.1)
    eps = 1e-6
    for p, g in zip(pol.params(), grads):
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(3)]:
            old = p[idx]
            p[idx] = old + eps
            lp_, _ = pol.ppo_grads(obs, u, lp, adv, clip=0.2, ent=0.01, l2_mean=0.1)
            p[idx] = old - eps
            lm_, _ = pol.ppo_grads(obs, u, lp, adv, clip=0.2, ent=0.01, l2_mean=0.1)
            p[idx] = old
            assert abs((lp_ - lm_) / (2 * eps) - g[idx]) < 1e-5 * max(1.0, abs(g[idx]))


def test_adam_moves_the_policy_toward_a_better_action():
    """One-step bandit: reward = -(a - 0.5)^2 on action 0. PPO + Adam moves the mean action toward 0.5."""
    rng = np.random.default_rng(3)
    pol = GaussianMLP(N_OBS, N_ACT, hid=16, std0=0.3, seed=4)
    opt = Adam(pol.params(), lr=3e-3)
    obs = rng.normal(size=(256, N_OBS))
    for _ in range(40):
        u, a, lp = pol.sample(obs, rng)
        r = -(a[:, 0] - 0.5) ** 2
        adv = (r - r.mean()) / (r.std() + 1e-8)
        for _ in range(4):
            _, g = pol.ppo_grads(obs, u, lp, adv)
            opt.step(g)
    assert abs(pol.act_mean(obs)[:, 0].mean() - 0.5) < 0.15


def test_saved_policy_is_the_deployed_forward_and_fits_the_budget(tmp_path):
    rng = np.random.default_rng(5)
    pol = GaussianMLP(N_OBS, N_ACT, hid=64, seed=6)
    pol.W[-1] *= 30
    pol.mu, pol.sd = rng.normal(size=N_OBS), rng.uniform(0.5, 2.0, N_OBS)
    pol.save(tmp_path / "p.npz")
    dep = ResidualPolicy.load(tmp_path / "p.npz")
    obs = rng.normal(size=(5, N_OBS))
    np.testing.assert_allclose(np.array([dep(o) for o in obs]), pol.act_mean(obs), atol=1e-12)
    # the brief's budget: under 2 ms per decision added (one forward per plan; measured ~0.02 ms here)
    o = obs[0]
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        dep(o)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 2e-3
