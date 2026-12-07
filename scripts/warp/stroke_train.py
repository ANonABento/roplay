"""Stroke learning on the batched GPU twin (docs/research/stroke_learning_warp.md): a residual on the low-cap
planner's contact choice (roplay.rally.stroke_residual), trained on WarpRally episodes from a CPU-recorded stroke
bank (roplay.sim.warp_stroke_env), judged later in the CPU RallyTwin (scripts/rally_eval.py --residual).

Per iteration: N worlds, each a recorded ball with the planner's last plan; the policy picks a residual per world;
CPU workers rebuild each modified stroke with the planner's own builder and check it with `check_plan` (refused ->
the planner's stroke), and turn it into servo commands (Rebuilder); Warp plays all N balls at once (cap enforced in
the env); reward from the touch log. PPO on these one-step episodes (a contextual bandit), or CEM on one constant
residual for every stroke (a bias-correction baseline).

    $PY scripts/warp/stroke_train.py --cap 2.0 --mode ppo --iters 120 --n 2048 --out out/strokes/ppo_c2.0
    $PY scripts/warp/stroke_train.py --cap 2.0 --mode cem --iters 15 --out out/strokes/cem_c2.0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np

# --- CPU workers (each holds a Rebuilder and the bank) ------------------------------------------------
_W = {}


def _winit(bank_path, cap, config):
    import warnings

    warnings.filterwarnings("ignore")
    os.environ.setdefault("MUJOCO_GL", "egl")
    from roplay.rally.stroke_residual import Rebuilder

    with open(bank_path, "rb") as f:
        _W["bank"] = pickle.load(f)["records"]
    _W["rb"] = Rebuilder(cap, config)
    _W["H"] = None


def _wjob(args):
    idx, acts, H, check = args
    rb, bank = _W["rb"], _W["bank"]
    out = []
    for i, a in zip(idx, acts):
        c, inf = rb.commands(int(i), bank[int(i)], np.asarray(a, float), check=check, horizon=H)
        out.append((c.astype(np.float32), inf))
    return out


def gpu_mem_mb() -> float:
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout
        return float(sum(float(x.split(",")[1]) for x in r.strip().splitlines() if int(x.split(",")[0]) == os.getpid()))
    except Exception:
        return float("nan")


# --- bank ----------------------------------------------------------------------------------------------
def build_bank(pattern: str, cap: float, out: Path, H: int, val_seeds) -> dict:
    """Records of this cap from `rally_eval --record` pickles, with delays and observations, saved as one file."""
    import warp as wp

    from roplay.rally.stroke_residual import make_lowcap
    from roplay.sim.warp_stroke_env import infer_delays, load_bank

    files = [f for f in sorted(glob.glob(pattern)) if f"_c{cap}_" in Path(f).name]
    recs = load_bank(files, horizon=H)
    wp.config.quiet = True
    tw, _ = make_lowcap(cap)
    miss = [i for i, r in enumerate(recs) if "delay" not in r]
    if miss:
        d = infer_delays([recs[i] for i in miss], tw.scene.air)
        for i, x in zip(miss, d):
            recs[i]["delay"] = int(x)
    for r in recs:
        r["val"] = r["seed"] in val_seeds
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"records": recs, "files": files, "cap": cap}, f)
    return {"records": recs}


# --- policy ----------------------------------------------------------------------------------------------
def make_nets(n_obs, n_act, hid, torch):
    nn = torch.nn
    pi = nn.Sequential(nn.Linear(n_obs, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, n_act))
    vf = nn.Sequential(nn.Linear(n_obs, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))
    with torch.no_grad():
        pi[-1].weight.mul_(0.01)
        pi[-1].bias.zero_()
    return pi, vf


def save_policy(path, pi, mu, sd, act_scale=1.0):
    lin = [m for m in pi if hasattr(m, "weight")]
    d = {f"W{i}": m.weight.detach().cpu().numpy().T.astype(np.float64) for i, m in enumerate(lin)}
    d.update({f"b{i}": m.bias.detach().cpu().numpy().astype(np.float64) for i, m in enumerate(lin)})
    d.update(obs_mu=mu.astype(np.float64), obs_sd=sd.astype(np.float64), act_scale=np.array(act_scale))
    np.savez(path, **d)


# --- reward -----------------------------------------------------------------------------------------------
def reward(res, infos, acts, a):
    """returned 1, touched 0.2, landing near the planner's aim (0.75, 0) up to +0.2, clipped ticks -w_clip each, a
    refused residual -0.05, the contact pose's naturalness worse than the planner's -w_style * dU, |a|^2 x 0.02."""
    n = len(infos)
    used = np.array([i["used"] for i in infos])
    clip = np.array([i["clip_ticks"] for i in infos]) + res["clipped"]
    dU = np.array([max(0.0, (i["U"] or 0.0) - (i["U_base"] or 0.0)) for i in infos])
    land = res["land"]
    d = np.where(np.isnan(land[:, 0]), 1.0, np.minimum(1.0, np.hypot(land[:, 0] - 0.75, land[:, 1]) / 0.6))
    r = 1.0 * res["returned"] + 0.2 * res["touched"] + 0.2 * res["returned"] * (1 - d) - a.w_clip * clip \
        - 0.05 * (~used & (np.abs(acts).sum(1) > 1e-6)) - a.w_style * dU - 0.02 * (acts ** 2).sum(1)
    return r.astype(np.float32), {"used": used, "dU": dU, "clip": clip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--config", default="natural_chain")
    ap.add_argument("--bank-glob", default="out/strokes/bank/natural_chain/*.pkl")
    ap.add_argument("--bank", default=None, help="prepared bank file (default out/strokes/bank_<config>_c<cap>.pkl; built if absent)")
    ap.add_argument("--val-seeds", type=int, nargs="+", default=[113, 114, 115])
    ap.add_argument("--mode", choices=["ppo", "cem", "base", "headroom"], default="ppo")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--H", type=int, default=190)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--std0", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--w-style", type=float, default=0.5)
    ap.add_argument("--w-clip", type=float, default=0.002, help="per clipped tick (the clipped commands are what the physics plays: a small extra term)")
    ap.add_argument("--jitter", type=float, nargs=3, default=[0.002, 0.005, 0.05], help="launch jitter: pos m, vel frac, spin frac")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--paired", action="store_true", help="PPO: half the worlds replay the planner's stroke on the same jittered ball; advantage = the difference")
    ap.add_argument("--no-check", action="store_true", help="skip check_plan in training (faster; eval always checks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/strokes/run")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    import multiprocessing as mp

    import torch
    import warp as wp

    from roplay.rally.stroke_residual import N_ACT, N_OBS, make_lowcap
    from roplay.sim.warp_stroke_env import StrokeEnv

    wp.config.quiet = True
    t_start = time.time()
    bank_path = Path(a.bank or f"out/strokes/bank_{a.config}_c{a.cap}.pkl")
    if not bank_path.exists():
        build_bank(a.bank_glob, a.cap, bank_path, a.H, set(a.val_seeds))
    with open(bank_path, "rb") as f:
        recs = pickle.load(f)["records"]
    with_plan = np.array([r["plan"] is not None for r in recs])
    is_val = np.array([r["val"] for r in recs])
    tr_idx = np.flatnonzero(with_plan & ~is_val)
    va_idx = np.flatnonzero(with_plan & is_val)
    if len(tr_idx) == 0:  # (a smoke test on one seed: train on the val records)
        tr_idx = va_idx
    all_va = np.flatnonzero(is_val)
    print(json.dumps({"records": len(recs), "with_plan": int(with_plan.sum()), "train": len(tr_idx), "val": len(va_idx),
                      "val_all_balls": len(all_va)}), flush=True)
    O = np.stack([r["obs"] if r.get("obs") is not None else np.zeros(N_OBS, np.float32) for r in recs])
    mu, sd = O[tr_idx].mean(0), O[tr_idx].std(0) + 1e-3
    tw, _ = make_lowcap(a.cap, a.config)
    jit = dict(zip(("pos_m", "vel_frac", "spin_frac"), a.jitter))
    env = StrokeEnv(tw, n=a.n, bank=recs, cap=a.cap, horizon=a.H, jitter=jit, seed=a.seed)
    env_val = None  # (built lazily; same n)
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(str(bank_path), a.cap, a.config))

    from roplay.sim.warp_stroke_env import pad

    def rollout(idx, acts, jitter=True, check=True, paired=False):
        """paired: idx / acts are the first half; the second half replays the same records with the planner's own
        stroke (recorded commands) under the same launch jitter."""
        chunks = np.array_split(np.arange(len(idx)), a.workers * 4)
        jobs = [(idx[c], acts[c], a.H, check) for c in chunks if len(c)]
        t0 = time.perf_counter()
        res = pool.map(_wjob, jobs)
        t_cpu = time.perf_counter() - t0
        cmds = np.stack([c for part in res for c, _ in part], 1)
        infos = [inf for part in res for _, inf in part]
        if paired:
            cmds = np.concatenate([cmds, np.stack([pad(recs[i]["cmd"], a.H) for i in idx], 1).astype(np.float32)], 1)
            idx = np.concatenate([idx, idx])
        env.jitter = jit if jitter else {}
        env.reset(idx, paired=paired)
        t1 = time.perf_counter()
        r = env.run(cmds)
        return r, infos, t_cpu, time.perf_counter() - t1

    def evaluate(policy_fn, idx, reps=1, jitter=False):
        """Deterministic action per record (no jitter: the recorded balls; jitter: `reps` launch-jittered copies)."""
        rows = []
        if len(idx) == 0:
            return {"return_rate": float("nan"), "n": 0}
        for _ in range(reps):
            for s in range(0, len(idx), a.n):
                ii = idx[s:s + a.n]
                pad = np.concatenate([ii, np.full(a.n - len(ii), ii[0])])
                acts = policy_fn(O[pad])
                r, infos, _, _ = rollout(pad, acts, jitter=jitter)
                rows.append({k: r[k][:len(ii)] for k in ("returned", "touched")} | {"used": np.array([x["used"] for x in infos[:len(ii)]]),
                                                                                       "U": np.array([x["U"] or np.nan for x in infos[:len(ii)]], float),
                                                                                       "U_base": np.array([x["U_base"] or np.nan for x in infos[:len(ii)]], float)})
        cat = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
        return {"return_rate": round(float(cat["returned"].mean()), 4), "touch_rate": round(float(cat["touched"].mean()), 4),
                "used": round(float(cat["used"].mean()), 3), "U": round(float(np.nanmedian(cat["U"])), 3),
                "U_base": round(float(np.nanmedian(cat["U_base"])), 3), "n": int(len(cat["returned"]))}

    log = []
    zero = lambda o: np.zeros((len(o), N_ACT))  # noqa: E731
    base_val = evaluate(zero, va_idx)
    base_val["jitter4"] = evaluate(zero, va_idx, reps=4, jitter=True)["return_rate"]
    base_tr = evaluate(zero, tr_idx[:a.n])
    print(json.dumps({"base_val": base_val, "base_train_sample": base_tr}), flush=True)
    hist = {"args": vars(a), "base_val": base_val, "base_train_sample": base_tr, "iters": log}

    if a.mode == "base":
        (out / "train.json").write_text(json.dumps(hist, indent=1))
        return

    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.mode == "headroom":  # per recorded stroke: K random residuals (and the base under launch jitter only)
        K = max(1, a.n // max(1, len(tr_idx) + len(va_idx)))
        P = np.concatenate([tr_idx, va_idx])
        K = 16
        rows = {}
        for scale in (0.3, 0.7):
            I = np.repeat(P, K)
            A = rng.uniform(-scale, scale, (len(I), N_ACT))
            got = {"returned": [], "used": []}
            for s0 in range(0, len(I), a.n):
                ii, aa = I[s0:s0 + a.n], A[s0:s0 + a.n]
                m = len(ii)
                ii = np.concatenate([ii, np.full(a.n - m, ii[0])])
                aa = np.concatenate([aa, np.zeros((a.n - m, N_ACT))])
                r, infos, _, _ = rollout(ii, aa, jitter=False)
                got["returned"].append(r["returned"][:m])
                got["used"].append(np.array([x["used"] for x in infos[:m]]))
            R = np.concatenate(got["returned"]).reshape(len(P), K)
            U = np.concatenate(got["used"]).reshape(len(P), K)
            rows[f"random_{scale}"] = {"any_returned": float(R.any(1).mean()), "mean_returned": float(R.mean()),
                                       "used": float(U.mean())}
        # base: exact replay, and under the launch jitter (how chaotic is one stroke's outcome?)
        I = np.repeat(P, K)
        got = []
        for s0 in range(0, len(I), a.n):
            ii = I[s0:s0 + a.n]
            m = len(ii)
            ii = np.concatenate([ii, np.full(a.n - m, ii[0])])
            r, _, _, _ = rollout(ii, np.zeros((a.n, N_ACT)), jitter=True)
            got.append(r["returned"][:m])
        Rj = np.concatenate(got).reshape(len(P), K)
        zero_r = evaluate(zero, P)
        rows["base_exact_return_rate"] = zero_r["return_rate"]
        rows["base_jitter_mean_returned"] = float(Rj.mean())
        rows["base_jitter_flip_share"] = float(((Rj.mean(1) > 0) & (Rj.mean(1) < 1)).mean())
        rows["jitter"] = jit
        rows["records"] = int(len(P))
        print(json.dumps(rows), flush=True)
        (out / "headroom.json").write_text(json.dumps(rows, indent=1))
        pool.close()
        return
    if a.mode == "cem":
        m, s = np.zeros(N_ACT), np.full(N_ACT, 0.5)
        best = None
        for it in range(a.iters):
            K = 32
            cand = np.clip(m + s * rng.standard_normal((K, N_ACT)), -1, 1)
            cand[0] = m
            per = a.n // K
            idx = rng.choice(tr_idx, per)
            I = np.tile(idx, K)
            A = np.repeat(cand, per, 0)
            r, infos, tc, tg = rollout(I, A)
            R, ex = reward(r, infos, A, a)
            score = R.reshape(K, per).mean(1)
            ret = r["returned"].reshape(K, per).mean(1)
            elite = np.argsort(-score)[:6]
            m, s = cand[elite].mean(0), np.maximum(cand[elite].std(0), 0.05)
            row = {"it": it, "mean_action": np.round(m, 3).tolist(), "std": np.round(s, 3).tolist(),
                   "best_score": float(score.max()), "ret_base_cand": float(ret[0]), "ret_best": float(ret[elite[0]]),
                   "used": float(ex["used"].mean()), "t_cpu": round(tc, 1), "t_gpu": round(tg, 1),
                   "sim_s": round(env.sim_s, 1), "wall_s": round(time.time() - t_start, 1), "gpu_mb": gpu_mem_mb()}
            print(json.dumps(row), flush=True)
            log.append(row)
        np.save(out / "const_action.npy", m)
        hist["val_const"] = evaluate(lambda o: np.tile(m, (len(o), 1)), va_idx)
        print(json.dumps({"val_const": hist["val_const"], "action": m.tolist()}), flush=True)
        (out / "train.json").write_text(json.dumps(hist, indent=1))
        pool.close()
        return

    # --- PPO on one-step episodes --------------------------------------------------------------------------
    pi, vf = make_nets(N_OBS, N_ACT, a.hid, torch)
    pi, vf = pi.to(dev), vf.to(dev)
    log_std = torch.nn.Parameter(torch.full((N_ACT,), float(np.log(a.std0)), device=dev))
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()) + [log_std], lr=a.lr)
    mu_t, sd_t = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)

    def norm(o):
        return (torch.as_tensor(o, device=dev, dtype=torch.float32) - mu_t) / sd_t

    def act_mean(o):
        with torch.no_grad():
            return torch.tanh(pi(norm(o))).cpu().numpy().astype(float)

    best_val, best_it = -1.0, -1
    nb = a.n // 2 if a.paired else a.n
    for it in range(a.iters):
        idx = rng.choice(tr_idx, nb)
        x = norm(O[idx])
        with torch.no_grad():
            m_u = pi(x)
            std = log_std.exp()
            u = m_u + std * torch.randn_like(m_u)
            logp_old = torch.distributions.Normal(m_u, std).log_prob(u).sum(1)
            v_old = vf(x).squeeze(1)
        acts = torch.tanh(u).cpu().numpy().astype(float)
        r, infos, tc, tg = rollout(idx, acts, check=not a.no_check, paired=a.paired)
        if a.paired:
            rb = {k: v[nb:] for k, v in r.items()}
            r = {k: v[:nb] for k, v in r.items()}
            R0, _ = reward(rb, [{"used": False, "clip_ticks": 0, "U": None, "U_base": None}] * nb, np.zeros_like(acts), a)
        R, ex = reward(r, infos, acts, a)
        Rt = torch.tensor(R, device=dev)
        adv = (Rt - torch.tensor(R0, device=dev)) if a.paired else (Rt - v_old)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(a.epochs):
            perm = torch.randperm(nb, device=dev)
            for s in range(0, nb, 512):
                b = perm[s:s + 512]
                dist = torch.distributions.Normal(pi(x[b]), log_std.exp())
                lp = dist.log_prob(u[b]).sum(1)
                ratio = (lp - logp_old[b]).exp()
                l_pi = -torch.min(ratio * adv[b], ratio.clamp(0.8, 1.2) * adv[b]).mean()
                l_v = ((vf(x[b]).squeeze(1) - Rt[b]) ** 2).mean()
                loss = l_pi + 0.5 * l_v - 0.001 * dist.entropy().sum(1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 1.0)
                opt.step()
        row = {"it": it, "R": round(float(R.mean()), 4), "returned": round(float(r["returned"].mean()), 4),
               **({"paired_base_returned": round(float(rb["returned"].mean()), 4), "paired_gain": round(float((R - R0).mean()), 4)} if a.paired else {}),
               "touched": round(float(r["touched"].mean()), 4), "used": round(float(ex["used"].mean()), 3),
               "dU": round(float(ex["dU"].mean()), 4), "clip": round(float(ex["clip"].mean()), 3),
               "std": np.round(log_std.exp().detach().cpu().numpy(), 3).tolist(),
               "mean_abs_action": round(float(np.abs(act_mean(O[idx[:256]])).mean()), 3),
               "t_cpu": round(tc, 1), "t_gpu": round(tg, 1), "sim_s": round(env.sim_s, 1),
               "wall_s": round(time.time() - t_start, 1), "gpu_mb": gpu_mem_mb(),
               "torch_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)}
        if (it + 1) % a.eval_every == 0 or it == a.iters - 1:
            row["val"] = evaluate(act_mean, va_idx)
            row["val"]["jitter4"] = evaluate(act_mean, va_idx, reps=4, jitter=True)["return_rate"]
            save_policy(out / f"policy_it{it + 1}.npz", pi, mu, sd)
            score = 0.5 * (row["val"]["return_rate"] + row["val"]["jitter4"])
            if score > best_val:
                best_val, best_it = score, it + 1
                save_policy(out / "policy_best.npz", pi, mu, sd)
        print(json.dumps(row), flush=True)
        log.append(row)
        hist["best_val"], hist["best_it"] = best_val, best_it
        (out / "train.json").write_text(json.dumps(hist, indent=1))
    save_policy(out / "policy_last.npz", pi, mu, sd)
    pool.close()


if __name__ == "__main__":
    main()
