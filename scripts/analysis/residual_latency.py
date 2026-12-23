"""What a stroke residual policy costs per decision (12-14, learn step): the policy's forward pass on this machine's
CPU (numpy, the deployed path: `stroke_residual.ResidualPolicy`, one decision per stroke build) and on its GPU (a
Warp kernel, for comparison), the forward's FLOPs, and a Thor estimate. The policy's *planning* cost (the pose step,
the extra stroke build + check_plan) is measured in the twin runs themselves (rally_eval `residual_ms`).

    PYTHONPATH=. $WPY scripts/analysis/residual_latency.py --policy out/ping_pong/learn/ppo/policy_best.npz --out results/pingpong/...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# Thor-class estimate: the repo's only hint is per-tick IK at 0.5 ms on the Mac vs 1 ms on the Thor (step 3's report,
# ASSUMED ~2x slower than this desktop for single-thread Python / numpy work)
THOR_SLOWDOWN_ASSUMED = 2.0
REPS = 2000


def flops(pol) -> int:
    return int(sum(2 * W.shape[0] * W.shape[1] + W.shape[1] for W in pol.W) + 2 * pol.mu.size)


def cpu_ms(pol, obs) -> np.ndarray:
    ts = np.empty(REPS)
    for i in range(REPS):
        t0 = time.perf_counter()
        pol(obs[i % len(obs)])
        ts[i] = time.perf_counter() - t0
    return ts * 1e3


def gpu_ms(pol, obs):
    """One decision on the GPU: upload the observation, a fused MLP kernel (one thread per output), read back."""
    import warp as wp

    wp.config.quiet = True
    Ws = [wp.array(W.astype(np.float32), dtype=float) for W in pol.W]
    bs = [wp.array(b.astype(np.float32), dtype=float) for b in pol.b]
    mu, sd = wp.array(pol.mu.astype(np.float32), dtype=float), wp.array(pol.sd.astype(np.float32), dtype=float)
    hid = [wp.zeros(W.shape[1], dtype=float) for W in pol.W]
    x_in = wp.zeros(pol.mu.size, dtype=float)

    @wp.kernel
    def norm_k(x: wp.array[float], mu: wp.array[float], sd: wp.array[float], y: wp.array[float]):
        i = wp.tid()
        y[i] = (x[i] - mu[i]) / sd[i]

    @wp.kernel
    def layer_k(x: wp.array[float], W: wp.array2d[float], b: wp.array[float], y: wp.array[float], act: int):
        j = wp.tid()
        s = b[j]
        for i in range(W.shape[0]):
            s += x[i] * W[i, j]
        y[j] = wp.tanh(s)

    xn = wp.zeros(pol.mu.size, dtype=float)
    ts = np.empty(REPS // 4)
    for r in range(len(ts)):
        o = obs[r % len(obs)].astype(np.float32)
        t0 = time.perf_counter()
        x_in.assign(o)
        wp.launch(norm_k, pol.mu.size, inputs=[x_in, mu, sd, xn])
        x = xn
        for W, b, h in zip(Ws, bs, hid):
            wp.launch(layer_k, h.shape[0], inputs=[x, W, b, h, 1])
            x = h
        x.numpy()
        ts[r] = time.perf_counter() - t0
    return ts * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from roplay.rally.stroke_residual import N_OBS, ResidualPolicy

    pol = ResidualPolicy.load(a.policy)
    obs = np.random.default_rng(0).normal(size=(64, N_OBS)) * pol.sd + pol.mu
    c = cpu_ms(pol, obs)
    out = {"policy": a.policy, "layers": [list(W.shape) for W in pol.W], "flops_per_decision": flops(pol),
           "cpu_numpy_ms": {"p50": round(float(np.median(c)), 4), "p90": round(float(np.percentile(c, 90)), 4),
                            "p99": round(float(np.percentile(c, 99)), 4)}}
    try:
        g = gpu_ms(pol, obs)
        out["gpu_warp_ms"] = {"p50": round(float(np.median(g)), 4), "p90": round(float(np.percentile(g, 90)), 4)}
    except Exception as e:  # (the main venv has no warp)
        out["gpu_warp_ms"] = f"not measured: {e!r}"[:120]
    out["thor_estimate_ms_p90"] = round(out["cpu_numpy_ms"]["p90"] * THOR_SLOWDOWN_ASSUMED, 4)
    out["thor_note"] = (f"ASSUMED {THOR_SLOWDOWN_ASSUMED}x this desktop's single-thread numpy time; the forward is "
                        f"{out['flops_per_decision']} FLOPs, i.e. call overhead, not arithmetic, on any CPU")
    print(json.dumps(out, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
