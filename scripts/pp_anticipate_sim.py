"""Fast anticipation benchmark (12-18, pp-anticipate): thousands of the pose opponent's strokes, each classified by
difficulty (roplay.rally.shot_class), each judged for three robots on the same reach / timing bound:

  react     today: waits in the ready pose, base still, moves when the ball's flight is read (0.27 s after the hit)
  arm       anticipation, arm only: the ready pose drifts toward the read of the person's body (roplay.rally.anticipate)
  arm+base  anticipation, arm + base (the base's caps: shot_class.BaseLimits; brakes to rest once the ball flies)

"Returnable" = the least arm cap a return needs from where the robot is when the ball is read <= the cap (the cap
study's upper bound: perfect prediction from then on, no jerk limit) -- the same bound for every robot, so the
differences are what positioning buys. The physics twin (rally_eval --opponent pose, ROPLAY_RALLY_ANTICIPATE=1) checks
the arm robot with the real planner.

    PYTHONPATH=. .venv/bin/python scripts/pp_anticipate_sim.py --strokes 400 --cap 1.5 --out docs/research/pp_anticipate_sim_c1.5.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# the scorecard base's twin (scripts/rally_scorecard_base.sh + rally_run8_matrix.sh's common args, gentle shots, no DM)
BASE_ARGS = ["--mode", "lowcap", "--spread", "0.15", "--contact", "published", "--predictor", "spin", "--stance",
             "--standoff", "0.764", "--chain", "--reach-margin", "0.05", "--handle", "measured", "--mount", "0", "90", "0",
             "--paddle-grip", "sleeve", "--grip-load", "--ready", "docs/research/ping_pong_run8_1208/ready/Bsleeve_c1.5.json",
             "--acc", "17.4", "--arm-response", "fast", "--lag-comp", "lead", "--table-watch", "window",
             "--correct-partial", "0.6", "0.35", "--shots", "gentle", "--seeds", "2", "--workers", "1"]


def twin_args(extra):
    import rally_eval as RE

    got = {}
    keep = RE.main_lowcap
    RE.main_lowcap = lambda a: got.update(a=a)
    argv = sys.argv
    try:
        sys.argv = ["rally_eval.py", *BASE_ARGS, *extra]
        RE.main()
    finally:
        sys.argv, RE.main_lowcap = argv, keep
    return got["a"]


def setup(cap: float, seed: int = 2):
    import rally_eval as RE

    a = twin_args(["--cap", str(cap)])
    a["_setup_only"] = True
    s = RE.one_seed_lowcap((seed, a))
    return s["tw"], s["lim"], a


def arm_at(rally, lim, glides, t, q_ready):
    """The arm's waiting pose at time t along its chain of rest-to-rest glides [(t0, q_from, q_to, dur)]."""
    from roplay.rally.anticipate import min_jerk

    q = dict(q_ready)
    for t0, qa, qb, dur in glides:
        if t <= t0:
            break
        s = min_jerk((t - t0) / dur)
        q = {j: qa[j] + s * (qb[j] - qa[j]) for j in qa}
    return q


def one_stroke(tw, clf, opp, ant_cls, lim, cap, q_ready, names, rng, react_commit, ball_live_s=0.10):
    from roplay.rally.anticipate import BaseMover, fit_glide
    from roplay.rally.opponent import IntentReader, stroke_cue_stream
    from roplay.rally.routine import READY_X
    from roplay.rally.sim_launcher import SimHuman
    from roplay.rally.opponent import SHOT_KIND

    r = tw.rally
    st = opp.stroke()
    mid = float(r.zones["middle"][1])
    tgt = opp.target(st, mid, READY_X)
    hum = SimHuman(rng, aim_sigma=0.03, mix={SHOT_KIND[st.speed]: 1.0}, prm=clf.prm)
    try:
        shot = hum.shot_at(tgt)
    except RuntimeError:
        return None
    v = clf.classify(shot, legible_s=st.legible_s(opp.params))
    rows = clf.last_rows
    out = {"stroke": st.row(), "legible_s": round(st.legible_s(opp.params), 3), **v.row(), "kind": shot.kind}
    zero = lambda t: 0.0
    out["ok_react"] = bool(v.cls != "over_rule" and v.need_stance <= cap + 1e-9)
    if v.cls == "over_rule" or not rows:
        out.update(ok_arm=False, ok_base=False)
        return out
    # the body read -> decisions (times relative to the hit; a frame usable `latency` after it was taken)
    res = {}
    for variant in ("arm", "arm+base"):
        base = BaseMover() if variant == "arm+base" else None
        if base is not None:
            base.t = -0.7
        ant = ant_cls(IntentReader(opp.params), opp.params.y_wide, base=base)
        glides, t_free = [], -9.0
        stream = stroke_cue_stream(opp, st, t_from=0.6 + max(0.0, opp.params.dir_start - 0.3)) if variant == "arm" \
            else res["_stream"]
        res["_stream"] = stream
        for tau, t_av, c in stream:
            t_now = -t_av  # s relative to the hit: the frame taken at -tau is usable at -tau + latency
            if t_now >= ball_live_s:
                break
            ant.observe(c, tau, t_frame=-tau)
            if base is not None:
                base.step_to(t_now)
            d = ant.decide(t_now)
            if d is None:
                continue
            t0 = max(t_now, t_free)
            q_from = glides[-1][2] if glides else dict(q_ready)  # (each glide ends at rest at its target)
            fit = fit_glide(r, lim, q_from, d[0], d[1], t0, ant.deadline())
            if fit is None:
                ant._bump("no drift (no time / no pose)")
                continue
            glides.append((t0, q_from, fit[0], fit[1]))
            t_free = t0 + fit[1]
            ant.applied(t_now, fit[2], fit[3])
        ant.ball_flies(ball_live_s)
        b0 = np.zeros(2)
        if base is not None:
            base.step_to(ball_live_s + 0.8)
            b0 = base.pos.copy()
            out["base_smooth"] = base.smoothness()
            out["base_at_rest_m"] = [round(float(x), 3) for x in b0]
        q_c = arm_at(r, lim, glides, react_commit, q_ready)
        qs = np.array([q_c[j] for j in names])
        c, _, _ = clf._cap_at(rows, react_commit, zero, q_start=qs, b0=b0)
        key = "ok_arm" if variant == "arm" else "ok_base"
        out[key] = bool(c <= cap + 1e-9)
        out["need_" + variant] = None if not math.isfinite(c) else round(c, 3)
        if variant == "arm":
            out["decisions"] = [(round(dd.t, 3), dd.dy, dd.dx, round(dd.belief.confidence, 2)) for dd in ant.decisions]
            final = ant.decisions[-1] if ant.decisions else None
            out["read_side"] = 0 if final is None else int(np.sign(final.dy))
            out["arm_glides"] = len(glides)
            out["arm_reversal"] = bool(len(ant.decisions) > 1 and ant.decisions[0].dy * ant.decisions[-1].dy < 0)
    return out


def summarize(rows, cap):
    from roplay.rally.shot_class import CLASSES

    out = {"n": len(rows), "cap": cap}
    for pol in ("react", "arm", "base"):
        k = "ok_" + pol
        out[pol] = {"all": round(np.mean([r[k] for r in rows]), 3)}
        fair = [r for r in rows if r["cls"] not in ("outplayed", "over_rule")]
        out[pol]["fair"] = round(np.mean([r[k] for r in fair]), 3) if fair else None
        for c in CLASSES:
            rs = [r for r in rows if r["cls"] == c]
            if rs:
                out[pol][c] = [round(np.mean([r[k] for r in rs]), 3), len(rs)]
    out["classes"] = dict(Counter(r["cls"] for r in rows))
    for pol in ("arm", "base"):
        k = "ok_" + pol
        lost = [r for r in rows if r["ok_react"] and not r[k]]
        won = [r for r in rows if not r["ok_react"] and r[k]]
        out[f"{pol}_vs_react"] = {"gained": len(won), "lost_to_wrong_read": len(lost),
                                  "lost_disguised": sum(r["stroke"]["disguised"] for r in lost),
                                  "lost_read_wrong_side": sum(r.get("read_side", 0) not in (0, r["stroke"]["dir"]) for r in lost)}
    # by disguise / by read correctness
    for tag, sel in (("disguised", lambda r: r["stroke"]["disguised"]), ("honest", lambda r: not r["stroke"]["disguised"])):
        rs = [r for r in rows if sel(r)]
        if rs:
            out[tag] = {p: round(np.mean([r["ok_" + p] for r in rs]), 3) for p in ("react", "arm", "base")} | {"n": len(rs)}
    sided = [r for r in rows if r["stroke"]["dir"] != 0]
    if sided:
        out["read_side_correct_on_sided"] = round(np.mean([r.get("read_side") == r["stroke"]["dir"] for r in sided]), 3)
        out["read_side_wrong_on_sided"] = round(np.mean([r.get("read_side", 0) == -r["stroke"]["dir"] for r in sided]), 3)
    sm = [r["base_smooth"] for r in rows if r.get("base_smooth")]
    if sm:
        out["base_smooth_mean"] = {k: round(float(np.mean([s[k] for s in sm])), 3) for k in sm[0]}
        out["base_reversal_strokes"] = round(float(np.mean([s["reversals"] > 0 for s in sm])), 3)
        out["base_travel_at_rest_m_p50_p90"] = [round(float(np.percentile([abs(r["base_at_rest_m"][1]) for r in rows if r.get("base_at_rest_m")], q)), 3) for q in (50, 90)]
    out["arm_glides_mean"] = round(float(np.mean([r.get("arm_glides", 0) for r in rows])), 3)
    out["arm_reversal_strokes"] = round(float(np.mean([r.get("arm_reversal", False) for r in rows])), 3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strokes", type=int, default=300)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--p-disguise", type=float, default=None)
    ap.add_argument("--earlier", type=float, default=0.0, help="every body cue legible this much earlier (s; CueParams.earlier)")
    ap.add_argument("--opponent", default=None, help="CueParams JSON (default: the module's)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "research" / "pp_anticipate_sim.json"))
    a = ap.parse_args(argv)
    from roplay.rally import rally_play as rp
    from roplay.rally.anticipate import Anticipator
    from roplay.rally.opponent import OpponentModel
    from roplay.rally.shot_class import ShotClassifier

    t0 = time.time()
    tw, lim, targs = setup(a.cap)
    r = tw.rally
    q_ready = rp.ready_pose(r)
    names = list(r.swing_lib.names)
    clf = ShotClassifier(r, r.swing_lib, q_ready, cap=a.cap, acc=float(targs["acc"]), prm=r.ball_prm or tw.scene.air)
    rng = np.random.default_rng(a.seed)
    opp = OpponentModel.from_json(rng, a.opponent) if a.opponent else OpponentModel(rng)
    if a.p_disguise is not None:
        opp.params.p_disguise = a.p_disguise
    if a.earlier:
        opp.params = opp.params.earlier(a.earlier)
    print(f"setup {time.time() - t0:.0f} s; ready blade {np.round(clf.study.ready_blade, 3)}", flush=True)
    rows = []
    for k in range(a.strokes):
        o = one_stroke(tw, clf, opp, Anticipator, lim, a.cap, q_ready, names, rng, react_commit=0.27)
        if o is not None:
            rows.append(o)
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{a.strokes} ({(time.time() - t0) / (k + 1):.1f} s each): {json.dumps(summarize(rows, a.cap)['react'])} "
                  f"arm {summarize(rows, a.cap)['arm']['all']} base {summarize(rows, a.cap)['base']['all']}", flush=True)
    s = summarize(rows, a.cap)
    s["opponent"] = opp.params.__dict__
    s["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps({"summary": s, "rows": rows}, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
