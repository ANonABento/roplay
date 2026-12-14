"""A small Gaussian MLP policy + PPO update in numpy (12-14, stroke learning; TWIN ONLY training code).

Neither venv on the desktop has torch, and the residual policy is tiny (36 -> 64 -> 64 -> 7), so the trainer's
policy and its gradient are plain numpy. The saved weights are `stroke_residual.ResidualPolicy`'s format (W0.., b0..,
obs_mu, obs_sd, act_scale): the deployed forward pass is the same code the twin and the robot path would run.

The policy: u ~ N(mlp(norm(obs)), exp(log_std)^2), action = tanh(u) in [-1, 1]^7. One-step episodes (a contextual
bandit: one stroke per episode), so PPO here is the clipped surrogate on per-stroke advantages, no value function
(the trainer's advantage is paired: reward of the residual stroke - reward of the planner's own stroke on the same
randomised ball).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

OUT_INIT_SCALE = 0.01  # last layer starts near zero: the initial policy is the planner (no residual)


class GaussianMLP:
    def __init__(self, n_obs: int, n_act: int, hid: int = 64, std0: float = 0.3, seed: int = 0):
        rng = np.random.default_rng(seed)
        sizes = [n_obs, hid, hid, n_act]
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            w = rng.standard_normal((a, c)) * np.sqrt(1.0 / a)
            if i == len(sizes) - 2:
                w *= OUT_INIT_SCALE
            self.W.append(w)
            self.b.append(np.zeros(c))
        self.log_std = np.full(n_act, np.log(std0))
        self.mu = np.zeros(n_obs)
        self.sd = np.ones(n_obs)

    # --- forward ----------------------------------------------------------------------------
    def _fwd(self, obs: np.ndarray):
        x = (np.asarray(obs, float) - self.mu) / self.sd
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            hs.append(x)
        return x, hs

    def mean_u(self, obs: np.ndarray) -> np.ndarray:
        return self._fwd(obs)[0]

    def act_mean(self, obs: np.ndarray) -> np.ndarray:
        """The deterministic action (deployment): tanh of the mean."""
        return np.tanh(self.mean_u(obs))

    def sample(self, obs: np.ndarray, rng: np.random.Generator):
        """(u, action = tanh(u), logp(u))."""
        m = self.mean_u(obs)
        std = np.exp(self.log_std)
        u = m + std * rng.standard_normal(m.shape)
        return u, np.tanh(u), self.logp(m, u)

    def logp(self, m: np.ndarray, u: np.ndarray) -> np.ndarray:
        std = np.exp(self.log_std)
        return (-0.5 * ((u - m) / std) ** 2 - self.log_std - 0.5 * np.log(2 * np.pi)).sum(1)

    # --- PPO ---------------------------------------------------------------------------------
    def params(self) -> List[np.ndarray]:
        return self.W + self.b + [self.log_std]

    def ppo_grads(self, obs, u, logp_old, adv, clip: float = 0.2, ent: float = 0.0, l2_mean: float = 0.0):
        """(loss, grads in params() order) of the clipped surrogate (+ an entropy bonus, + l2_mean x |tanh(m)|^2:
        a pull toward the planner's own stroke)."""
        m, hs = self._fwd(obs)
        std = np.exp(self.log_std)
        lp = self.logp(m, u)
        ratio = np.exp(lp - logp_old)
        n = len(adv)
        s1, s2 = ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv
        loss = -np.minimum(s1, s2).mean() - ent * self.log_std.sum()
        active = (s1 <= s2)  # gradient flows through the unclipped branch only where it is the min
        g_lp = -(ratio * adv * active) / n  # dL/dlogp per sample
        z = (u - m) / std
        g_m = g_lp[:, None] * z / std  # dlogp/dm = (u - m) / std^2
        g_ls = (g_lp[:, None] * (z ** 2 - 1)).sum(0) - ent
        if l2_mean:
            t = np.tanh(m)
            loss += l2_mean * (t ** 2).sum(1).mean()
            g_m = g_m + l2_mean * 2 * t * (1 - t ** 2) / n
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        g = g_m
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = hs[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (1 - hs[i] ** 2)  # tanh'
        return float(loss), gW + gb + [g_ls]

    # --- save / load (ResidualPolicy's format) ------------------------------------------------
    def weights(self, act_scale: float = 1.0) -> Dict[str, np.ndarray]:
        d = {f"W{i}": W for i, W in enumerate(self.W)}
        d.update({f"b{i}": b for i, b in enumerate(self.b)})
        d.update(obs_mu=self.mu, obs_sd=self.sd, act_scale=np.array(act_scale), log_std=self.log_std)
        return d

    def save(self, path) -> None:
        np.savez(path, **self.weights())


class Adam:
    def __init__(self, params: List[np.ndarray], lr: float = 3e-4, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
                 max_norm: float = 1.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.max_norm = params, lr, b1, b2, eps, max_norm
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads: List[np.ndarray]) -> None:
        nrm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
        k = min(1.0, self.max_norm / (nrm + 1e-12))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * k
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)  # in place: the policy's arrays
