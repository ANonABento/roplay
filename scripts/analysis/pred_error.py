"""Run 7 stage 2: where the planner's contact-prediction error comes from (twin, offline, read-only).

Reads `rally_eval.py --pred-log DIR` pickles (roplay.rally.pred_probe) and, for every accepted plan, compares the
plan's predicted ball position at its contact time with the true ball there. The true ball is a ball-only replay of
the shot's launch in the same published-contact scene (the paddle parked away), so it is the flight the planner
had to predict even when the paddle met the ball earlier. Then the same prediction is re-made offline with one
error source removed at a time:

  replica     the spin fit re-run cold on the plan's own frames (checks the offline fit matches the online one)
  no_noise    the same frames' stamps with the true positions (the eyes' noise removed)
  no_latency  plus the frames captured but not yet delivered at plan time (the 50 ms latency removed; noisy)
  true_spin   the plan's frames, spin fixed at the true spin (spin estimation removed)
  true_state  the true p, v, w at the last frame through the predictor's physics (only the model left: flight +
              table bounce); `true_state_twinbounce` = the same through the twin's own scene (should be ~0)
  later_X     the online predictor's error had the plan been made X s before contact (frames delivered by then)

Error at contact: |pred - true| at the plan's contact time; `across` = the part in the face plane (what makes the
blade miss), `along` = along the face normal (timing: the stroke's cruise absorbs some); `plane_miss` = across-face
offset when the true ball crosses the predicted contact plane (the blade sweeps along its normal).

P2 (12-13): with `rally_eval --diag`, each ball also carries the scorecard's reason it wasn't returned (`why`:
no_swing / missed / net_or_wide / too_fast / ...; `returned` otherwise) and its aim: a touched ball's contact point
off the blade centre (across the last plan's face, cm), a missed ball's closest pass (`miss_off_cm`). `by_why`
splits the last plan's error and the aim by that reason, with the balls that never got a plan counted apart.

    python scripts/analysis/pred_error.py DIR [DIR ...] --out results/ping_pong_run7_1208/pred_error.json
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

CHUNK = 0.002


def replay(launch, t_end, air):
    """Ball-only flight from a launch record in the published scene: (times, p, v, w) at CHUNK steps."""
    from roplay.rally.ball_physics import BallParams
    from roplay.sim.ping_pong_scene import PingPongScene

    sc = PingPongScene(contact="published", air=BallParams(**air) if air else None)
    sc.set_paddle(np.array([0.0, 3.0, -2.0]))  # parked far away
    sc.hold_paddle()
    _, t0, p, v, w = launch
    sc.launch(p, v, w)
    T, P, V, W = [t0], [sc.ball_pos()], [sc.ball_vel()], [sc.ball_spin()]
    t = t0
    while t < t_end:
        sc.step(CHUNK)
        t += CHUNK
        T.append(t)
        P.append(sc.ball_pos())
        V.append(sc.ball_vel())
        W.append(sc.ball_spin())
        if P[-1][2] < -0.5:
            break
    return np.array(T), np.array(P), np.array(V), np.array(W)


def interp(T, X, t):
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
    a = (t - T[i]) / max(T[i + 1] - T[i], 1e-12)
    return X[i] + np.clip(a, 0, 1) * (X[i + 1] - X[i])


def fit_predict(obs_t, obs_p, obs_s, prm, prior, t_c, fix_spin=None):
    """Cold spin fit (roplay.rally.spin_fit.fit_track) on frames -> predicted position at t_c."""
    from roplay.rally import ball_physics as bp
    from roplay.rally.spin_fit import _spin_basis, fit_track, prior_for

    kind, sigma, mean = prior
    ts, zs, sg = np.asarray(obs_t), np.asarray(obs_p), np.asarray(obs_s)
    m, s = prior_for(kind or "flat", ts, zs, sigma if sigma is not None else 120.0, mean)
    if fix_spin is not None:  # the true spin as the prior's centre, nearly pinned
        B = _spin_basis(zs[-1] - zs[0] if len(zs) > 1 else np.array([-1.0, 0.0, 0.0]))
        m, s = np.array([fix_spin @ B[0], fix_spin @ B[1]]), np.array([0.5, 0.5])
    x, _ = fit_track(ts, zs, sg, prm, s, spin_mean=m)
    spin = x[6:8] @ _spin_basis(x[3:6])
    _, ps, _, _, _ = bp.fly(x[:3], x[3:6], spin, max(0.0, t_c - ts[0]), prm, dt=0.002, max_bounces=3)
    return ps[-1]


def model_predict(p, v, w, t0, t_c, prm):
    from roplay.rally import ball_physics as bp

    _, ps, _, _, _ = bp.fly(p, v, w, max(0.0, t_c - t0), prm, dt=0.002, max_bounces=3)
    return ps[-1]


def components(err, n):
    along = float(err @ n)
    return float(np.linalg.norm(err)), abs(along), float(np.linalg.norm(err - along * n))


def plane_miss(T, P, p_pred, n, t_c):
    """Across-face offset where the true ball crosses the predicted contact plane (nearest crossing to t_c), and
    the crossing time minus t_c; None if it doesn't cross within +-0.25 s."""
    s = (P - p_pred) @ n
    idx = np.flatnonzero(np.sign(s[:-1]) != np.sign(s[1:]))
    idx = [i for i in idx if abs(T[i] - t_c) < 0.25]
    if not idx:
        return None, None
    i = min(idx, key=lambda i: abs(T[i] - t_c))
    a = s[i] / (s[i] - s[i + 1])
    pc = P[i] + a * (P[i + 1] - P[i])
    d = pc - p_pred
    return float(np.linalg.norm(d - (d @ n) * n)), float(T[i] + a * (T[i + 1] - T[i]) - t_c)


def outcome(c):
    if c["contact_t"] is None:
        return "missed"
    for t, g, x in c["touch_x"]:
        if t > c["contact_t"] and g in ("table_top", "net"):
            return "returned" if (g == "table_top" and x > 0) else "touched"
    return "touched"


def _rk(why: str) -> str:
    """A refusal's reason without its numbers: 're-plan refused: run-up: ...' -> 're-plan: run-up'."""
    if why.startswith("re-plan refused: "):
        return "re-plan: " + why[len("re-plan refused: "):].split(":")[0][:40]
    return why.split(":")[0][:40]


def one_file(path):
    from roplay.rally.ball_physics import BallParams

    d = pickle.load(open(path, "rb"))
    prm = BallParams(**d["ball_prm"]) if d["ball_prm"] else BallParams()
    lat = d["tracker"]["latency"]
    frames = defaultdict(list)
    for k, t, z, p, v, w in d["frames"]:
        frames[k].append((t, z, p, v, w))
    launches = {L[0]: L for L in d["launches"]}
    truth_by = defaultdict(list)
    for row in d["truth"]:
        truth_by[row[0]].append(row)
    contacts = {c["ball"]: c for c in d["contacts"]}
    diag = {}  # truth index -> the eval's ball row (rally_eval: one row per truth that isn't a net / long serve)
    brows = (d.get("extra") or {}).get("balls") or []
    j = 0
    for c in d["contacts"]:
        if c["kind"] in (None, "net", "long"):
            continue
        if j < len(brows):
            diag[c["ball"]] = brows[j]
        j += 1
    plans = defaultdict(list)
    for e in d["plans"]:
        plans[e["ball"]].append(e)
    refused = defaultdict(list)
    for k, now, why in d["refused"]:
        refused[k].append((now, why))
    rows = []
    for k, evs in plans.items():
        if k not in launches:
            continue
        c = contacts.get(k)
        t_end = max(e["t_contact"] for e in evs) + 0.3
        T, P, V, W = replay(launches[k], t_end, d["air"])
        # check: the replay matches the twin's recorded truth before the paddle contact
        fr = frames[k]
        ct = c["contact_t"] if c and c["contact_t"] is not None else 1e9
        # (the 2 ms truth log: a tracker frame's true position is sampled up to one 2 ms chunk after its stamp --
        # SimBallTracker.capture -- so frames are not a clean check)
        chk = [np.linalg.norm(interp(T, P, t) - p) for kk, t, p, v, w in truth_by.get(k, []) if t < min(ct - 0.01, T[-1])]
        replay_err = float(max(chk)) if chk else None
        ft = np.array([f[0] for f in fr])
        last_now = max(e["now"] for e in evs)
        for e in evs:
            t_c, n, p_pred = e["t_contact"], e["n"], e["p"]
            p_true = interp(T, P, t_c)
            b = diag.get(k) or {}
            row = {"file": Path(path).name, "ball": k, "now": e["now"], "lead": t_c - e["now"], "replan": e["replan"],
                   "why": ("returned" if b.get("returned") else b.get("why", "?")) if b else "?",
                   "miss_off_cm": b.get("miss_off_cm"), "n_plans": len(evs),
                   "last": e["now"] == last_now, "outcome": outcome(c) if c else "?", "kind": c["kind"] if c else None,
                   "replay_err_mm": None if replay_err is None else round(1000 * replay_err, 2)}
            row["err"], row["along"], row["across"] = components(p_pred - p_true, n)
            row["plane_miss"], row["plane_dt"] = plane_miss(T, P, p_pred, n, t_c)
            if c and c.get("paddle_contact") is not None and c.get("blade_centre") is not None:
                off = np.asarray(c["paddle_contact"], float) - np.asarray(c["blade_centre"], float)
                row["contact_off_across"] = float(np.linalg.norm(off - (off @ n) * n))  # m, in the last plan's face
                row["paddle_speed"] = c.get("paddle_speed")
            row["dz"], row["z_pred"] = float(p_pred[2] - p_true[2]), float(p_pred[2])  # signed: predicted above the truth > 0
            # bounce status at plan time / contact: did the true ball bounce on our half before now?
            st = e["pred"]
            obs = st.get("obs")
            row["n_obs"] = len(obs) if obs else 0
            if obs:  # the eyes' error on this plan's frames: vs the true ball at the frame's stamp
                row["obs_err_mm"] = round(1000 * float(np.median([np.linalg.norm(o[1] - interp(T, P, o[0])) for o in obs])), 1)
            bz = [T[i] for i in range(1, len(T) - 1) if V[i - 1][2] < -0.2 and V[i + 1][2] > 0.2 and P[i][0] < 0 and P[i][2] < 0.05]
            t_b = bz[0] if bz else None
            row["after_bounce_at_plan"] = bool(t_b is not None and e["now"] > t_b + lat)
            row["bounce_before_contact"] = bool(t_b is not None and t_b < t_c)
            if obs and len(obs) >= 4:
                ot = [o[0] for o in obs]
                op = [o[1] for o in obs]
                os_ = [o[2] for o in obs]
                prior = st.get("prior") or ("flat", 120.0, None)
                try:
                    row["replica"] = float(np.linalg.norm(fit_predict(ot, op, os_, prm, prior, t_c) - p_true))
                    tp = [interp(T, P, t) for t in ot]
                    row["no_noise"] = float(np.linalg.norm(fit_predict(ot, tp, os_, prm, prior, t_c) - p_true))
                    extra = [(f[0], f[1]) for f in fr if ot[-1] < f[0] <= e["now"]]
                    if extra:
                        row["no_latency"] = float(np.linalg.norm(fit_predict(ot + [x[0] for x in extra], op + [x[1] for x in extra],
                                                                             os_ + [os_[-1]] * len(extra), prm, prior, t_c) - p_true))
                    else:
                        row["no_latency"] = row["replica"]
                    w_true = interp(T, W, ot[-1])
                    row["true_spin"] = float(np.linalg.norm(fit_predict(ot, op, os_, prm, prior, t_c, fix_spin=w_true) - p_true))
                    row["true_state"] = float(np.linalg.norm(model_predict(interp(T, P, ot[-1]), interp(T, V, ot[-1]), w_true, ot[-1], t_c, prm) - p_true))
                    row["spin_true"] = np.round(w_true, 1).tolist()
                    row["spin_fit"] = np.round(st["fit"]["spin"], 1).tolist() if st.get("fit") else None
                    for lead in (0.5, 0.4, 0.35, 0.3, 0.25, 0.15, 0.10):
                        t_plan = t_c - lead  # (the error had the prediction been made at this lead, frames delivered by then)
                        sel = [f for f in fr if ot[0] <= f[0] <= t_plan - lat]
                        if len(sel) >= 4:
                            row[f"later_{lead}"] = float(np.linalg.norm(
                                fit_predict([f[0] for f in sel], [f[1] for f in sel], [os_[-1]] * len(sel), prm, prior, t_c) - p_true))
                except Exception as ex:  # a degenerate fit: record and go on
                    row["fit_error"] = str(ex)[:80]
            rows.append(row)
        ref = refused.get(k, [])
        for r in rows:
            if r["ball"] == k and r["file"] == Path(path).name and r["last"]:
                r["refused_after_last"] = sum(1 for now, _ in ref if now > last_now)
                r["refused_after_why"] = dict(sorted(((_rk(w), sum(1 for now, w2 in ref if now > last_now and _rk(w2) == _rk(w)))
                                                      for now, w in ref if now > last_now), key=lambda x: -x[1])[:3])
    planned = {r["ball"] for r in rows}
    noplan = [{"file": Path(path).name, "ball": k, "why": "returned" if b.get("returned") else b.get("why", "?"),
               "miss_off_cm": b.get("miss_off_cm"), "refused": len(refused.get(k, [])),
               "refused_why": dict(sorted(((_rk(w), sum(1 for _, w2 in refused.get(k, []) if _rk(w2) == _rk(w)))
                                           for _, w in refused.get(k, [])), key=lambda x: -x[1])[:3])}
              for k, b in diag.items() if k not in planned]
    return rows, noplan


def aim(rows):
    """The aim part per reason: touched balls' contact off the blade centre across the face, missed balls' closest pass."""
    c = [100 * r["contact_off_across"] for r in rows if r.get("contact_off_across") is not None]
    m = [float(np.linalg.norm(r["miss_off_cm"])) for r in rows if r.get("miss_off_cm")]
    out = {}
    if c:
        out["contact_off_cm"] = {"n": len(c), "median": round(float(np.median(c)), 1), "p90": round(float(np.percentile(c, 90)), 1)}
    if m:
        out["miss_pass_cm"] = {"n": len(m), "median": round(float(np.median(m)), 1), "p90": round(float(np.percentile(m, 90)), 1)}
    return out


def summarize(rows, keys=("err", "across", "along", "plane_miss", "replica", "no_noise", "no_latency", "true_spin", "true_state",
                          "later_0.5", "later_0.4", "later_0.35", "later_0.3", "later_0.25", "later_0.15", "later_0.1")):
    def med(xs):
        xs = [x for x in xs if x is not None]
        return None if not xs else round(100 * float(np.median(xs)), 1)

    def p90(xs):
        xs = [x for x in xs if x is not None]
        return None if not xs else round(100 * float(np.percentile(xs, 90)), 1)

    out = {"n": len(rows)}
    for k in keys:
        xs = [r.get(k) for r in rows]
        out[k] = {"median_cm": med(xs), "p90_cm": p90(xs), "n": sum(x is not None for x in xs)}
    out["lead_s_median"] = round(float(np.median([r["lead"] for r in rows])), 3) if rows else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(f for d in a.dirs for f in glob.glob(str(Path(d) / "*.pkl")))
    with mp.Pool(min(a.workers, len(files))) as pool:
        got = pool.map(one_file, files)
    rows = [r for rs, _ in got for r in rs]
    noplan = [r for _, nps in got for r in nps]
    last = [r for r in rows if r["last"]]
    res = {"files": [Path(f).name for f in files], "all_plans": summarize(rows), "last_plan": summarize(last),
           "last_by_outcome": {o: summarize([r for r in last if r["outcome"] == o]) for o in ("returned", "touched", "missed")},
           "last_by_bounce": {"planned_before_bounce": summarize([r for r in last if not r["after_bounce_at_plan"]]),
                              "planned_after_bounce": summarize([r for r in last if r["after_bounce_at_plan"]])},
           "by_why": {}, "no_plan_by_why": {},
           "return_rate_by_err_cm": {}, "return_rate_by_plane_miss_cm": {},
           "replay_check_mm_max": max((r["replay_err_mm"] or 0) for r in rows) if rows else None}
    for w in sorted({r["why"] for r in last}):
        sel = [r for r in last if r["why"] == w]
        s = summarize(sel, keys=("err", "across", "along", "plane_miss", "no_noise", "no_latency", "true_spin", "true_state",
                                 "later_0.3", "later_0.15", "later_0.1"))
        s["aim"] = aim(sel)
        s["n_plans_median"] = float(np.median([r["n_plans"] for r in sel]))
        s["replan_share"] = round(float(np.mean([r["replan"] for r in sel])), 3)
        s["refused_after_last_median"] = float(np.median([r.get("refused_after_last", 0) for r in sel]))
        why_ref = defaultdict(int)
        for r in sel:
            for k2, v in (r.get("refused_after_why") or {}).items():
                why_ref[k2] += v
        s["refused_after_why"] = dict(sorted(why_ref.items(), key=lambda x: -x[1])[:4])
        res["by_why"][w] = s
    for w in sorted({r["why"] for r in noplan}):
        sel = [r for r in noplan if r["why"] == w]
        why_ref = defaultdict(int)
        for r in sel:
            for k2, v in r["refused_why"].items():
                why_ref[k2] += v
        res["no_plan_by_why"][w] = {"n": len(sel), "aim": aim(sel), "refused_median": float(np.median([r["refused"] for r in sel])),
                                    "refused_why": dict(sorted(why_ref.items(), key=lambda x: -x[1])[:4])}
    for name, key in (("return_rate_by_err_cm", "err"), ("return_rate_by_plane_miss_cm", "plane_miss")):
        for lo, hi in ((0, 3), (3, 5), (5, 10), (10, 1000)):
            sel = [r for r in last if r.get(key) is not None and lo <= 100 * r[key] < hi]
            res[name][f"[{lo},{hi})"] = [len(sel), round(sum(r["outcome"] == "returned" for r in sel) / len(sel), 3) if sel else None]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out).with_suffix(".rows.json").write_text(json.dumps(rows, default=float))
    print(json.dumps({k: res[k] for k in ("last_plan", "last_by_outcome", "by_why", "no_plan_by_why", "return_rate_by_err_cm")}, indent=1))


if __name__ == "__main__":
    main()
