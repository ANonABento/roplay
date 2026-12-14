"""Does the GPU stroke env replay today's base like the CPU twin? (12-14, stroke learning step, TWIN ONLY)

On a 12-14 stroke bank (`rally_eval --record` on the P2 base: grip B in the sleeve, arm "fast", command lead, acc 22):
  1. lead: the rebuilt base plan at (tick + offset) vs the recorded sent targets, over the plan's ticks before any
     late re-aim, for a few offsets -> the offset `stroke_rebuild.LeadRebuilder` must use (0 error = exact);
  2. agreement: every record replayed on Warp (a) with the recorded actuator commands (the 12-08 way: the CPU's dead
     time already in them, sampled once per tick) and (b) with the sent targets through the env's dead time
     (`apply_dead_time`, the fit's dead times) -> same touched / same clean return as the CPU, per cap;
  3. residual: for random small actions, how many rebuilt strokes pass check_plan, and the targets' change.

    PYTHONPATH=. $WPY scripts/warp/stroke_bank_check.py --bank 'out/ping_pong/learn/bank/*_c1.5_*.pkl' --out out/ping_pong/learn/check_c1.5.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
from pathlib import Path

import numpy as np

PRE_CONTACT_S = 0.06  # (late re-aims change the targets in the last ~60 ms: rally_play._correct)


def clean_return(cpu: dict) -> bool:
    """The CPU record's clean return (the first table / net touch after the hit is the far half's table)."""
    if not cpu["touched"]:
        return False
    hit = False
    for _, g, x in cpu["touches"]:
        if g in ("blade", "handle") and not hit:
            hit = True
            continue
        if hit and g == "net":
            return False
        if hit and g == "table_top":
            return x > 0
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--n-lead", type=int, default=40)
    ap.add_argument("--n-res", type=int, default=60)
    ap.add_argument("--H", type=int, default=190)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    import warp as wp

    from roplay.rally.arm_dyn import ARM_RESPONSE_FAST_1208
    from roplay.rally.stroke_rebuild import LeadRebuilder
    from roplay.sim.warp_stroke_env import StrokeEnv, apply_dead_time, load_bank, pad, targets_of

    wp.config.quiet = True
    files = sorted(glob.glob(a.bank))
    recs = load_bank(files)
    args0 = pickle.load(open(files[0], "rb"))["args"]
    rb = LeadRebuilder(args0)
    out = {"files": len(files), "records": len(recs), "with_plan": int(sum(r["plan"] is not None for r in recs))}

    # 1. lead offset
    import roplay.rally.rally_play as rp

    offs = {"LAG_S": rp.LAG_S, "LAG_S+tick": rp.LAG_S + 0.01, "LAG_S+2tick": rp.LAG_S + 0.02, "LAG_S-tick": rp.LAG_S - 0.01}
    errs = {k: [] for k in offs}
    done = 0
    for i, r in enumerate(recs):
        if r["plan"] is None or done >= a.n_lead:
            continue
        base, _, k0, _, _ = rb._base(("lead", i), r)
        if base is None:
            continue
        t = np.asarray(r["t"])
        T = targets_of(r, a.H)[10:]
        done += 1
        for name, o in offs.items():  # the stroke's ticks (from its start to just before contact)
            ks = [k for k in range(k0, len(t)) if base.t_start <= t[k] + o < base.t_contact - PRE_CONTACT_S]
            if ks:
                q = np.array([[base.at(t[k] + o, rb.names)[j] for j in rb.names] for k in ks])
                errs[name].extend(np.abs(q - T[ks]).max(1).tolist())
    out["lead_offset_tick_err_rad"] = {k: {"median": round(float(np.median(v)), 5), "exact_share": round(float(np.mean(np.array(v) < 1e-6)), 3),
                                           "ticks": len(v)} for k, v in errs.items() if v}
    print(json.dumps(out["lead_offset_tick_err_rad"]), flush=True)

    # 2. agreement, Warp vs CPU
    cap = float(args0["cap"])
    n = len(recs)
    env = StrokeEnv(rb.tw, n=n, bank=recs, cap=cap, horizon=a.H)
    idx = np.arange(n)
    dead0 = np.tile(np.array([ARM_RESPONSE_FAST_1208[j][0] for j in rb.names]), (n, 1))
    cpu_t = np.array([r["cpu"]["touched"] for r in recs])
    cpu_c = np.array([clean_return(r["cpu"]) for r in recs])
    rows = {}
    for name in ("recorded_ctrl", "targets_dead_time", "targets_no_dead_time"):
        env.reset(idx)
        if name == "recorded_ctrl":
            cmds = env.recorded()
        else:
            T = env.recorded_targets()
            d = dead0 if name == "targets_dead_time" else np.zeros_like(dead0)
            cmds = apply_dead_time(T, d, env.env.rate, env.env.substeps)
        res = env.run(cmds)
        rows[name] = {"same_touched": round(float((res["touched"] == cpu_t).mean()), 4),
                      "same_clean": round(float((res["returned"] == cpu_c).mean()), 4),
                      "cpu_clean": int(cpu_c.sum()), "warp_clean": int(res["returned"].sum()),
                      "cpu_touched": int(cpu_t.sum()), "warp_touched": int(res["touched"].sum()),
                      "clipped_worlds": int((res["clipped"] > 0).sum())}
        print(name, json.dumps(rows[name]), flush=True)
    out["agreement"] = rows

    # 3. residual rebuilds
    rng = np.random.default_rng(0)
    used, why, dmax = 0, {}, []
    P = [i for i, r in enumerate(recs) if r["plan"] is not None][: a.n_res]
    for i in P:
        act = rng.uniform(-0.5, 0.5, 7)
        T0 = targets_of(recs[i], a.H)
        T1, inf = rb.targets(("res", i), recs[i], act, H=a.H)
        used += inf["used"]
        if not inf["used"]:
            why[inf["why"][:30]] = why.get(inf["why"][:30], 0) + 1
        else:
            dmax.append(float(np.abs(T1 - T0).max()))
        z, _ = rb.targets(("res", i), recs[i], np.zeros(7), H=a.H)
        assert np.array_equal(z, T0)
    out["residual"] = {"tried": len(P), "used": used, "refused": why,
                       "target_change_max_rad_median": round(float(np.median(dmax)), 4) if dmax else None}
    print(json.dumps(out["residual"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
