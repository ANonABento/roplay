"""Stroke learning on today's base (12-14, step 4 "learn", TWIN ONLY): a residual policy on the planner's stroke,
trained by PPO on the batched GPU twin with domain randomisation, judged later on the CPU scorecard
(scripts/rally_scorecard_base.sh ... --residual POLICY.npz).

What is new vs scripts/warp/stroke_train.py (12-08, run 5's natural_chain twin, torch):
  - the bank is the P2 base (grip B in the sleeve, arm "fast", command lead, acc 22): `rally_eval --record`;
  - strokes are rebuilt by `roplay.rally.stroke_rebuild.LeadRebuilder` (the recorded run's own setup, the command-lead
    delta) and replayed through the arm's dead time on the GPU (`warp_stroke_env.apply_dead_time`; replay agreement
    with the CPU twin: scripts/warp/stroke_bank_check.py);
  - domain randomisation per world (common to both halves of a pair): the arm's dead times, the launch (eye-scale
    position, speed and spin errors), the policy's view of the ball (eye noise), and per batch the table's friction;
  - numpy PPO (roplay.rally.np_policy), one policy for every cap in the bank (the cap is an input).

Every residual stroke is built by the planner and must pass `check_plan` (else the planner's own stroke is played and
the residual is charged a refusal); the env clips every target to the safe range and the cap (counted, charged).

    $WPY scripts/warp/stroke_learn.py --mode headroom --out out/ping_pong/learn/headroom
    $WPY scripts/warp/stroke_learn.py --mode ppo --iters 60 --out out/ping_pong/learn/ppo
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

# --- domain randomisation: the measured spreads ---------------------------------------------------------
# arm dead time (s): arm_dyn.ARM_RESPONSE_FAST_1208 per joint, then a common shift + a per-joint spread. The fit
# matches the real arm's lag "within 2-10 ms at every cap" (12-08 stop-test traces, results/ping_pong_p1/
# arm_match_fit.json): +-10 ms common, 3 ms per joint.
DEAD_COMMON_S = 0.010
DEAD_JOINT_S = 0.003
DEAD_MAX_S = 0.09  # (stroke_residual.TGT_PRE ticks of history)
# launch: the truth vs what the planner's track saw. Eye sigma0 4 mm (rally_eval EYES["colour"]); speed 1 %;
# spin 15 % (the spin predictor's DM prior is a band, not a value: spin_fit).
JIT_POS_M, JIT_VEL_FRAC, JIT_SPIN_FRAC = 0.004, 0.01, 0.15
# the policy's input: eye noise on the predicted contact point / ball velocity (colour tracker ~5-14 mm at 1-2 m)
OBS_POS_M, OBS_VEL_MS = 0.01, 0.1
# ball-table sliding friction per stroke: the scene pair 0.25 (ping_pong_scene; ball_physics cites Sony 2026), the 2026
# serve paper 0.3 (Gossard), and as far below
TABLE_MU = (0.2, 0.3)
TABLE_MU_NOMINAL = 0.25

# --- reward --------------------------------------------------------------------------------------------------
LAND_AIM = (0.75, 0.0)  # lowcap.LAND_X: the planner's landing aim, m past the net, on the centre line
LAND_BONUS, LAND_R = 0.3, 0.6  # a clean return landing near the aim (the person's easy ball: the rally goes on)
R_TOUCH, R_REFUSED, R_ACT2, R_CLIP = 0.2, 0.05, 0.02, 0.002

_W = {}


def _winit(bank_paths, args_by_cap):
    import warnings

    warnings.filterwarnings("ignore")
    os.environ.setdefault("MUJOCO_GL", "egl")
    _W["bank"] = {}
    for cap, p in bank_paths.items():
        with open(p, "rb") as f:
            _W["bank"][cap] = pickle.load(f)["records"]
    _W["args"] = args_by_cap
    _W["rb"] = {}


def _wjob(job):
    from roplay.rally.stroke_rebuild import LeadRebuilder

    cap, idx, acts, H, check = job
    if cap not in _W["rb"]:
        _W["rb"][cap] = LeadRebuilder(_W["args"][cap])
    rb, bank = _W["rb"][cap], _W["bank"][cap]
    out = []
    for i, a in zip(idx, acts):
        t, inf = rb.targets(int(i), bank[int(i)], np.asarray(a, float), check=check, H=H)
        out.append((t.astype(np.float32), inf))
    return out


def prepare_bank(pattern: str, cap: float, out: Path, val_seeds) -> Path:
    from roplay.sim.warp_stroke_env import load_bank

    files = [f for f in sorted(glob.glob(pattern)) if f"_c{cap}_" in Path(f).name]
    recs = load_bank(files)
    for r in recs:
        r["val"] = r["seed"] in val_seeds
    args = pickle.load(open(files[0], "rb"))["args"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"records": recs, "files": files, "cap": cap, "args": args}, f)
    return out


def reward(res, infos, acts):
    used = np.array([i["used"] for i in infos])
    clip = np.array([i["clip_ticks"] for i in infos]) + res["clipped"]
    land = res["land"]
    d = np.where(np.isnan(land[:, 0]), 1.0, np.minimum(1.0, np.hypot(land[:, 0] - LAND_AIM[0], land[:, 1] - LAND_AIM[1]) / LAND_R))
    tried = np.abs(acts).sum(1) > 1e-6
    r = 1.0 * res["returned"] + R_TOUCH * res["touched"] + LAND_BONUS * res["returned"] * (1 - d) \
        - R_CLIP * clip - R_REFUSED * (~used & tried) - R_ACT2 * (acts ** 2).sum(1)
    return r.astype(np.float64), {"used": used, "clip": clip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-glob", default="out/ping_pong/learn/bank/*.pkl")
    ap.add_argument("--caps", type=float, nargs="+", default=[1.5, 2.0])
    ap.add_argument("--val-seeds", type=int, nargs="+", default=[124, 125, 126, 127])
    ap.add_argument("--mode", choices=["ppo", "headroom", "base", "robust"], default="ppo")
    ap.add_argument("--policy", default=None, help="robust: the policy .npz to judge across the randomisation range")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--n", type=int, default=1024, help="residual strokes per cap per iteration (paired: 2n worlds)")
    ap.add_argument("--H", type=int, default=190)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--std0", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--mb", type=int, default=256)
    ap.add_argument("--l2-mean", type=float, default=0.0)
    ap.add_argument("--no-dr", action="store_true", help="no domain randomisation (the ablation)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--K", type=int, default=16, help="headroom: random actions per stroke")
    ap.add_argument("--M", type=int, default=4, help="headroom: randomised draws per action (half pick, half judge)")
    ap.add_argument("--scale", type=float, default=0.5, help="headroom: random actions in [-scale, scale]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    import multiprocessing as mp

    import warp as wp

    from roplay.rally.arm_dyn import ARM_RESPONSE_FAST_1208
    from roplay.rally.np_policy import Adam, GaussianMLP
    from roplay.rally.stroke_rebuild import setup_from_args
    from roplay.rally.stroke_residual import N_ACT, N_OBS
    from roplay.sim.warp_stroke_env import StrokeEnv, apply_dead_time

    wp.config.quiet = True
    t_start = time.time()
    rng = np.random.default_rng(a.seed)
    banks, recs, envs, args_by_cap = {}, {}, {}, {}
    for cap in a.caps:
        p = out.parent / f"bank_c{cap}.pkl"
        if not p.exists():
            prepare_bank(a.bank_glob, cap, p, set(a.val_seeds))
        banks[cap] = str(p)
        with open(p, "rb") as f:
            d = pickle.load(f)
        recs[cap], args_by_cap[cap] = d["records"], d["args"]
    tr, va = {}, {}
    for cap in a.caps:
        has = np.array([r["plan"] is not None for r in recs[cap]])
        isv = np.array([r["val"] for r in recs[cap]])
        tr[cap], va[cap] = np.flatnonzero(has & ~isv), np.flatnonzero(has & isv)
    O = {cap: np.stack([r["obs"] if r.get("obs") is not None else np.zeros(N_OBS, np.float32) for r in recs[cap]]) for cap in a.caps}
    allO = np.concatenate([O[c][tr[c]] for c in a.caps])
    head = {"records": {c: len(recs[c]) for c in a.caps}, "train": {c: len(tr[c]) for c in a.caps},
            "val": {c: len(va[c]) for c in a.caps}}
    print(json.dumps(head), flush=True)
    W = 2 * a.n  # worlds per cap env: residual half + the planner's own stroke on the same randomised balls
    for cap in a.caps:
        tw, _, _ = setup_from_args(args_by_cap[cap])
        envs[cap] = StrokeEnv(tw, n=W, bank=recs[cap], cap=cap, horizon=a.H, seed=a.seed)
        names = list(tw.rally.names)
    dead0 = np.array([ARM_RESPONSE_FAST_1208[j][0] for j in names])
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(banks, args_by_cap))

    def draw_dr(n, dr=True):
        """Per stroke: dead times (n, 7), obs noise (n, N_OBS) -- the same for both halves of a pair."""
        if not dr:
            return np.tile(dead0, (n, 1)), np.zeros((n, N_OBS))
        dead = dead0 + rng.uniform(-DEAD_COMMON_S, DEAD_COMMON_S, (n, 1)) + DEAD_JOINT_S * rng.standard_normal((n, 7))
        on = np.zeros((n, N_OBS))
        on[:, 0:3] = OBS_POS_M * rng.standard_normal((n, 3))
        on[:, 3:6] = OBS_VEL_MS / 5.0 * rng.standard_normal((n, 3))  # (obs_of scales velocity by 1/5)
        return np.clip(dead, 0.0, DEAD_MAX_S), on

    def rollout(cap, idx, acts, dead, dr=True, check=True, mu=None, jit_scale=1.0):
        """Residual strokes for records idx with acts, paired with the planner's own stroke on the same randomised
        balls: (res_residual, res_base, infos, t_cpu, t_gpu). mu: (n,) table friction per stroke (None: drawn
        per stroke when dr, else the nominal); the pair shares it."""
        n = len(idx)
        env = envs[cap]
        chunks = np.array_split(np.arange(n), a.workers * 3)
        t0 = time.perf_counter()
        res = pool.map(_wjob, [(cap, idx[c], acts[c], a.H, check) for c in chunks if len(c)])
        t_cpu = time.perf_counter() - t0
        T = np.stack([t for part in res for t, _ in part])
        infos = [inf for part in res for _, inf in part]
        env.jitter = {"pos_m": JIT_POS_M * jit_scale, "vel_frac": JIT_VEL_FRAC * jit_scale,
                      "spin_frac": JIT_SPIN_FRAC * jit_scale} if dr else {}
        if mu is None:
            mu = rng.uniform(*TABLE_MU, n) if dr else np.full(n, TABLE_MU_NOMINAL)
        env.set_table_mu(np.concatenate([mu, mu]))
        I = np.concatenate([idx, idx])
        env.reset(I, paired=True)
        Tb = env.recorded_targets()[n:]
        cmds = apply_dead_time(np.concatenate([T, Tb]), np.concatenate([dead, dead]), env.env.rate, env.env.substeps)
        t1 = time.perf_counter()
        r = env.run(cmds)
        return {k: v[:n] for k, v in r.items()}, {k: v[n:] for k, v in r.items()}, infos, t_cpu, time.perf_counter() - t1

    def batched(cap, idx, acts, dead, dr, mu=None, jit_scale=1.0):
        rows = []
        for s in range(0, len(idx), a.n):
            ii, aa, dd = idx[s:s + a.n], acts[s:s + a.n], dead[s:s + a.n]
            m = len(ii)
            if m < a.n:  # pad the batch (the env's world count is fixed)
                k = a.n - m
                ii, aa, dd = np.concatenate([ii, np.full(k, ii[0])]), np.concatenate([aa, np.zeros((k, N_ACT))]), np.concatenate([dd, np.tile(dd[:1], (k, 1))])
            mm = None if mu is None else np.full(a.n, mu)
            r1, r0, inf, _, _ = rollout(cap, ii, aa, dd, dr, mu=mm, jit_scale=jit_scale)
            rows.append(({k: v[:m] for k, v in r1.items()}, {k: v[:m] for k, v in r0.items()}, inf[:m]))
        r1 = {k: np.concatenate([x[0][k] for x in rows]) for k in rows[0][0]}
        r0 = {k: np.concatenate([x[1][k] for x in rows]) for k in rows[0][1]}
        return r1, r0, [i for x in rows for i in x[2]]

    def evaluate(act_fn, reps=1, dr=False, split="val"):
        out_ = {}
        for cap in a.caps:
            idx = va[cap] if split == "val" else tr[cap][: 2 * a.n]
            got1, got0, used = [], [], []
            for _ in range(reps):
                dead, on = draw_dr(len(idx), dr)
                acts = act_fn(O[cap][idx] + on)
                r1, r0, inf = batched(cap, idx, acts, dead, dr)
                got1.append(r1["returned"])
                got0.append(r0["returned"])
                used.append([i["used"] for i in inf])
            g1, g0 = np.concatenate(got1).astype(float), np.concatenate(got0).astype(float)
            dlt = g1 - g0
            out_[str(cap)] = {"policy": round(g1.mean(), 4), "planner": round(g0.mean(), 4), "paired_gain": round(dlt.mean(), 4),
                              "se": round(dlt.std() / np.sqrt(len(dlt)), 4), "used": round(float(np.mean(np.concatenate(used))), 3),
                              "n": int(len(dlt))}
        return out_

    hist = {"args": vars(a), "head": head, "dr": {"dead_common_s": DEAD_COMMON_S, "dead_joint_s": DEAD_JOINT_S,
            "jit": [JIT_POS_M, JIT_VEL_FRAC, JIT_SPIN_FRAC], "obs": [OBS_POS_M, OBS_VEL_MS], "table_mu": TABLE_MU}, "iters": []}

    if a.mode == "base":
        zero = lambda o: np.zeros((len(o), N_ACT))  # noqa: E731
        hist["base_exact"] = evaluate(zero)
        hist["base_dr"] = evaluate(zero, reps=2, dr=True)
        print(json.dumps(hist["base_exact"]), json.dumps(hist["base_dr"]), flush=True)
        (out / "train.json").write_text(json.dumps(hist, indent=1))
        return

    if a.mode == "robust":
        # The policy vs the planner on the val strokes, one randomisation factor at a time (the others nominal), at the
        # ends of the training range and past it; then everything randomised together.
        from roplay.rally.stroke_residual import ResidualPolicy

        pol_r = ResidualPolicy.load(a.policy)
        act = lambda o: np.array([pol_r(x) for x in o])  # noqa: E731

        def cond(dead_shift=0.0, mu=TABLE_MU_NOMINAL, jit_scale=0.0, obs_scale=0.0, reps=2):
            res_ = {}
            for cap in a.caps:
                idx = va[cap]
                d1, d0 = [], []
                for _ in range(reps):
                    dead = np.clip(np.tile(dead0, (len(idx), 1)) + dead_shift, 0.0, DEAD_MAX_S)
                    _, on = draw_dr(len(idx), True)
                    r1, r0, _ = batched(cap, idx, act(O[cap][idx] + obs_scale * on), dead, jit_scale > 0, mu, max(jit_scale, 1e-9))
                    d1.append(r1["returned"]), d0.append(r0["returned"])
                g1, g0 = np.concatenate(d1).astype(float), np.concatenate(d0).astype(float)
                res_[str(cap)] = {"policy": round(g1.mean(), 4), "planner": round(g0.mean(), 4),
                                  "gain": round((g1 - g0).mean(), 4), "se": round((g1 - g0).std() / np.sqrt(len(g1)), 4)}
            res_["mean_gain"] = round(float(np.mean([v["gain"] for k, v in res_.items() if k != "mean_gain"])), 4)
            return res_

        rows = {
            "nominal (no randomisation)": cond(reps=1),
            "dead time -10 ms": cond(dead_shift=-DEAD_COMMON_S),
            "dead time +10 ms": cond(dead_shift=DEAD_COMMON_S),
            "dead time +20 ms (past training)": cond(dead_shift=2 * DEAD_COMMON_S),
            "table friction 0.20": cond(mu=TABLE_MU[0], reps=1),
            "table friction 0.30": cond(mu=TABLE_MU[1], reps=1),
            "launch / eye errors x1": cond(jit_scale=1.0, obs_scale=1.0),
            "launch / eye errors x2 (past training)": cond(jit_scale=2.0, obs_scale=2.0),
        }
        for k, v in rows.items():
            print(json.dumps({k: v}), flush=True)
        (out / "robust.json").write_text(json.dumps({"policy": a.policy, "dr": hist["dr"], "rows": rows}, indent=1))
        pool.close()
        return

    if a.mode == "headroom":
        # Per val stroke: K random actions (the planner's own = action 0), each on M randomised draws shared by every
        # action (common random numbers). Pick each stroke's best action on the first M/2 draws, judge it on the
        # other M/2: the ceiling of a perfect per-stroke policy that sees what the planner saw, without the
        # selection's luck. Also: how often a stroke's own outcome flips across the draws alone.
        rows = {}
        for cap in a.caps:
            P = va[cap]
            K, M = a.K, a.M
            A = rng.uniform(-a.scale, a.scale, (len(P), K, N_ACT))
            A[:, 0] = 0.0
            R = np.zeros((len(P), K, M))
            used = np.zeros((len(P), K))
            for mdraw in range(M):
                dead, _ = draw_dr(len(P), True)
                st = envs[cap].rng.bit_generator.state  # the same launch jitter for every action of this draw
                mu_t = rng.uniform(*TABLE_MU, len(P))
                for k in range(K):
                    envs[cap].rng.bit_generator.state = st
                    for s in range(0, len(P), a.n):
                        ii = P[s:s + a.n]
                        m = len(ii)
                        pad_ = a.n - m
                        iip = np.concatenate([ii, np.full(pad_, ii[0])])
                        aa = np.concatenate([A[s:s + a.n, k], np.zeros((pad_, N_ACT))])
                        dd = np.concatenate([dead[s:s + a.n], np.tile(dead[:1], (pad_, 1))])
                        mm = np.concatenate([mu_t[s:s + a.n], np.full(pad_, TABLE_MU_NOMINAL)])
                        r1, _, inf, _, _ = rollout(cap, iip, aa, dd, True, mu=mm)
                        R[s:s + m, k, mdraw] = r1["returned"][:m]
                        used[s:s + m, k] += np.array([x["used"] for x in inf[:m]]) / M
                print(json.dumps({"cap": cap, "draw": mdraw, "planner_ret": round(float(R[:, 0, mdraw].mean()), 4)}), flush=True)
            h = M // 2
            pick = R[:, :, :h].mean(2).argmax(1)  # ties -> the planner (action 0 first)
            judged = R[np.arange(len(P)), pick, h:].mean(1)
            rows[str(cap)] = {
                "strokes": int(len(P)), "K": K, "M": M, "scale": a.scale,
                "planner": round(float(R[:, 0].mean()), 4),
                "random_mean": round(float(R[:, 1:].mean()), 4),
                "oracle_best_of_K_same_draws": round(float(R.mean(2).max(1).mean()), 4),
                "best_picked_on_half_judged_on_other_half": round(float(judged.mean()), 4),
                "planner_on_judge_half": round(float(R[:, 0, h:].mean()), 4),
                "planner_flips_across_draws": round(float(((R[:, 0].mean(1) > 0) & (R[:, 0].mean(1) < 1)).mean()), 4),
                "random_used": round(float(used[:, 1:].mean()), 3)}
            print(json.dumps(rows[str(cap)]), flush=True)
        (out / "headroom.json").write_text(json.dumps({"dr": hist["dr"], "rows": rows}, indent=1))
        pool.close()
        return

    # --- PPO --------------------------------------------------------------------------------------------------
    pol = GaussianMLP(N_OBS, N_ACT, a.hid, a.std0, a.seed)
    pol.mu, pol.sd = allO.mean(0), allO.std(0) + 1e-3
    opt = Adam(pol.params(), lr=a.lr)
    zero = lambda o: np.zeros((len(o), N_ACT))  # noqa: E731
    hist["val0"] = evaluate(zero, reps=1, dr=True)
    print(json.dumps({"val_planner_dr": hist["val0"]}), flush=True)
    best, best_it = -9.0, 0
    for it in range(a.iters):
        row = {"it": it}
        Rs, R0s, rets, ret0s, useds = [], [], [], [], []
        X, U, LP, ADV = [], [], [], []
        t_cpu = t_gpu = 0.0
        for cap in a.caps:
            idx = rng.choice(tr[cap], a.n)
            dead, on = draw_dr(a.n, not a.no_dr)
            x = O[cap][idx] + on
            u, acts, lp = pol.sample(x, rng)
            r1, r0, inf, tc, tg = rollout(cap, idx, acts, dead, not a.no_dr)
            t_cpu, t_gpu = t_cpu + tc, t_gpu + tg
            R, ex = reward(r1, inf, acts)
            R0, _ = reward(r0, [{"used": False, "clip_ticks": 0}] * a.n, np.zeros_like(acts))
            X.append(x), U.append(u), LP.append(lp), ADV.append(R - R0)
            Rs.append(R), R0s.append(R0), rets.append(r1["returned"]), ret0s.append(r0["returned"]), useds.append(ex["used"])
            row[f"gain_{cap}"] = round(float((r1["returned"].astype(float) - r0["returned"]).mean()), 4)
        X, U, LP, ADV = (np.concatenate(z) for z in (X, U, LP, ADV))
        adv = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(a.epochs):
            perm = rng.permutation(len(adv))
            for s in range(0, len(adv), a.mb):
                b = perm[s:s + a.mb]
                _, g = pol.ppo_grads(X[b], U[b], LP[b], adv[b], l2_mean=a.l2_mean)
                opt.step(g)
        row.update({"R_gain": round(float(ADV.mean()), 4), "returned": round(float(np.concatenate(rets).mean()), 4),
                    "planner_returned": round(float(np.concatenate(ret0s).mean()), 4),
                    "used": round(float(np.concatenate(useds).mean()), 3),
                    "std": np.round(np.exp(pol.log_std), 3).tolist(),
                    "mean_abs_action": round(float(np.abs(pol.act_mean(X[:512])).mean()), 3),
                    "t_cpu": round(t_cpu, 1), "t_gpu": round(t_gpu, 1), "wall_s": round(time.time() - t_start, 1)})
        if (it + 1) % a.eval_every == 0 or it == a.iters - 1:
            row["val_dr"] = evaluate(pol.act_mean, reps=2, dr=True)
            pol.save(out / f"policy_it{it + 1}.npz")
            score = float(np.mean([v["paired_gain"] for v in row["val_dr"].values()]))
            if score > best:
                best, best_it = score, it + 1
                pol.save(out / "policy_best.npz")
        print(json.dumps(row), flush=True)
        hist["iters"].append(row)
        hist["best_val_gain"], hist["best_it"] = best, best_it
        (out / "train.json").write_text(json.dumps(hist, indent=1))
    pol.save(out / "policy_last.npz")
    pool.close()


if __name__ == "__main__":
    main()
