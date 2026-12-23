"""Run 5: a player's ready stance for the G2 -- the ready pose picked for naturalness *and* reach-in-time.

1. The stance (roplay.rally.natural.stance_posture): torso leaned ~17 deg by the body pitch joints, the head
   pitched back by as much, the free arm bent in front. Static (set before play, frozen like today's torso).
2. The paddle IK with the human posture prior (NaturalKin: null space of the blade's position + face).
3. The library seed: among many ready-pose solves (blade positions, faces, IK seeds), the most natural one
   (lowest U against READY_BANDS) that passes the gate with FAST_MARGIN, the position rules and the body
   gap, with its face within LIB_FACE_DEG of READY_FACE (the library's flood fill starts there).
4. The swing library from that pose (one arm family: the natural one) -- cached.
5. Run 2's ready study (scripts/analysis/lowcap_ready.py) on the natural library: plan --balls gentle balls
   on the TRUE flight at --cap, collect each stroke's backswing pose, and score candidate ready poses by
   reach-in-time. Candidates: the library seed, the stroke poses, their median, blends; each also scored
   for U. Pick = the best reach-in-time among candidates with U <= --u-max (default: the library seed's U +
   0.25), so the stance stays natural; the full trade-off is written out.

Twin only; the robot's profile stays at 0.3 rad/s.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/natural_ready.py --cap 1.0 --out out/ping_pong/natural_1207/ready_c1.0.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

LIB_FACE_DEG = 30.0


class TrueTrack:
    """The EKF interface the low-cap planner reads, from the true flight (as lowcap_ready.py)."""

    def __init__(self, shot, prm):
        from roplay.rally import ball_physics as bp

        self.t = 0.0
        w0 = np.zeros(3) if shot.spin is None else np.asarray(shot.spin, float)
        self.ts, self.ps, self.vs, self.ws, self.b = bp.fly(shot.start, shot.vel, w0, 1.6, prm, max_bounces=2)
        self.path_spin = None

    def path(self, T):
        k = int(np.searchsorted(self.ts, T))
        self.path_spin = self.ws[:k]
        return self.ts[:k], self.ps[:k], self.vs[:k], [i for i in self.b if i < k]


def natural_twin(seed: int, cap: float, prior=None, stance: bool = True, kin_prior: bool = True, standoff=None, mount=None):
    """A RallyTwin in the player's stance with the natural paddle IK (twin cap = `cap`). mount: run 6's paddle mount
    (RallyTwin(mount=))."""
    from roplay.embodiment.profile import load_profile
    from roplay.rally.natural import stance_posture, use_natural_kin
    from roplay.rally.twin import RallyTwin

    prof = load_profile("agibot_g2_omnipicker")
    post = stance_posture(prof) if stance else None
    tw = RallyTwin(seed=seed, vel_override=cap if cap > 0.3 + 1e-9 else None, stand_name="rally_stand",
                   contact="published", posture=post, standoff=standoff, mount=mount)
    if kin_prior:
        use_natural_kin(tw, prior)
    return tw


def hold_ok(tw, q, frac, contact="vtip", mu_t=None) -> bool:
    """Run 8: the paddle at pose q held still: every friction axis' gravity torque <= frac x its capacity."""
    if frac is None:
        return True
    from roplay.rally.grip_slip import static_hold

    _, R = tw.kin.fk(q)  # blade axes in the base frame (z up)
    h = static_hold(tw.cfg, R, contact=contact, mu_t=mu_t)
    return all(v["tau_Nm"] <= frac * v["cap_Nm"] for v in h.values() if v["kind"] == "friction")


def library_seed(tw, log=print, hold=None):
    """The most natural gate-cleared ready pose whose face is near READY_FACE (the library's start)."""
    import roplay.rally.rally_play as rp
    from roplay.rally.natural import READY_BANDS, RobotSkeleton, features, unnaturalness
    from roplay.rally.swing import FAST_MARGIN
    from roplay.rally.swing_lib import face
    from roplay.robot.safety import position_violations

    r, prof = tw.rally, tw.kin.profile
    sk = RobotSkeleton(tw.kin, tw.table)
    rng = np.random.default_rng(0)
    seeds = [r.zone_q("middle")] + [{j: float(rng.uniform(*prof.safe_range(j))) for j in r.names} for _ in range(14)]
    sx = float(tw.gate.shoulder_table[0])
    rows = []
    for fwd, dy, up, pitch, yaw in itertools.product((0.36, 0.42), (0.0, 0.08, 0.16), (0.28, 0.34), (15, 25), (0, 15, 25)):
        n = face(pitch, yaw)
        if np.degrees(np.arccos(np.clip(n @ rp.READY_FACE, -1, 1))) > LIB_FACE_DEG:
            continue
        p = np.array([sx + fwd, float(r.zones["middle"][1]) + dy, up])
        for i, sd in enumerate(seeds):
            ok, q, *_ = tw.kin.solve(tw.table.to_base(p), tw.table.dir_to_base(n), sd, rounds=2)
            if not ok or position_violations(prof, q) or not tw.gate.pose(q, FAST_MARGIN).ok or r.body_gap(q) < 0.01:
                continue
            if hold is not None and not hold(q):  # run 8: a grip-aware ready pose
                continue
            U, _ = unnaturalness(features(sk.points(q)), READY_BANDS)
            rows.append((U, dict(fwd=fwd, dy=dy, up=up, pitch=pitch, yaw=yaw, seed=i), q))
    rows.sort(key=lambda x: x[0])
    log(f"library seed: {len(rows)} gate-cleared ready solves; best U {rows[0][0]:.2f} at {rows[0][1]}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--plan-frac", type=float, default=0.93)
    ap.add_argument("--balls", type=int, default=60)
    ap.add_argument("--spread", type=float, default=0.15)
    ap.add_argument("--first-plan-s", type=float, default=0.17)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--u-max", type=float, default=None)
    ap.add_argument("--standoff", type=float, default=None, help="twin placement (m behind the end line); 0.764 = the stance's shoulder where today's is")
    ap.add_argument("--mount", type=float, nargs=3, default=None, metavar=("TILT", "TWIST", "OFFSET"),
                    help="run 6: paddle mount (deg, deg, m), rigid paddle model")
    ap.add_argument("--paddle-grip", default="handle", choices=["handle", "in_hand", "sleeve", "tube"], help="run 7: how the fingers hold the paddle")
    ap.add_argument("--paddle-out", type=float, default=None, help="pp6, with --mount: blade centre past the TCP, m (default: the profile's)")
    ap.add_argument("--handle", default="profile", choices=["profile", "measured"], help="run 8: the profile's handle box or the measured one")
    ap.add_argument("--hold-frac", type=float, default=None, help="run 8 (grip-aware ready pose): keep the paddle's gravity torque about every "
                    "friction axis of the grip (roplay.rally.grip_slip.static_hold) under this share of its capacity, in the library seed and the pick")
    ap.add_argument("--grip-contact", default="vtip", choices=["pad", "vtip"], help="run 8, with --hold-frac: the fingertips' contact")
    ap.add_argument("--grip-mu-t", type=float, default=None, help="run 8, with --hold-frac: torsional friction length, m (default: the grip's)")
    ap.add_argument("--upright", action="store_true", help="run 6: run 4's upright stance, no IK prior (standoff: the venue's)")
    ap.add_argument("--lib-from", default=None, help="JSON with 'q': build the library from this pose instead of searching")
    ap.add_argument("--out", default="out/ping_pong/natural_1207/ready_c1.0.json")
    a = ap.parse_args()

    import roplay.rally.rally_play as rp
    from roplay.rally import lowcap as L
    from roplay.rally.natural import READY_BANDS, RobotSkeleton, features, unnaturalness
    from roplay.rally.swing import FAST_MARGIN, RHOS, Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.robot.safety import position_violations

    t0 = time.time()
    mount = {"tilt": a.mount[0], "twist": a.mount[1], "offset": a.mount[2], "model": "body", "grip": a.paddle_grip} if a.mount else None
    if mount and a.handle == "measured":  # run 8: the real handle
        from roplay.rally.mount import MEASURED_HANDLE_M

        mount["handle_box"] = MEASURED_HANDLE_M
    if mount and a.paddle_out:  # pp6: the crosswise grip holds the handle nearer its end
        mount["paddle_out"] = a.paddle_out
    tw = natural_twin(a.seed, a.cap, standoff=a.standoff, mount=mount, stance=not a.upright, kin_prior=not a.upright)
    tw.rally_spread = a.spread
    r = tw.rally
    sk = RobotSkeleton(tw.kin, tw.table)
    names = r.names
    if a.lib_from:
        q_lib = {k: float(v) for k, v in json.loads(Path(a.lib_from).read_text())["q"].items()}
        seed_info = {"from": a.lib_from}
    else:
        hold = (lambda q: hold_ok(tw, q, a.hold_frac, a.grip_contact, a.grip_mu_t)) if a.hold_frac is not None else None
        rows = library_seed(tw, hold=hold)
        _, seed_info, q_lib = rows[0]
    U_lib = unnaturalness(features(sk.points(q_lib)), READY_BANDS)[0]
    r._q_rally_ready = q_lib
    r.swing_lib = SwingLibrary.build_or_load(r, q_lib)
    print(f"library: {int(r.swing_lib.ok.sum())} exact poses ({time.time() - t0:.0f} s)", flush=True)
    r.ball_prm = tw.scene.air
    lim = Limits(a.cap * a.plan_frac, 25.0, 600.0)
    lc = L.LowCapStroke(r)
    rows = []
    for k in range(a.balls):
        shot = tw.human.shot_at(tw._rally_target())
        trk = TrueTrack(shot, tw.scene.air)
        now = a.first_plan_s
        cands, why = lc._candidates(trk, now, rp.LAG_S, False)
        if cands is None:
            rows.append({"ok": False, "why": why})
            continue
        opts = lc._options(cands, lim)
        ex = None
        for ch in opts[:L.MAX_EXACT]:
            ex = lc._exact(ch, cands, lim, q_lib)
            if ex is not None:
                break
        if ex is None:
            rows.append({"ok": False, "why": "no landing option"})
            continue
        xh = np.array([ex.q_hit[j] for j in names])
        x1 = xh - ex.dq * L.CRUISE_S
        V = float(np.abs(ex.dq).max())
        Tr = max(L.RAMP_S, 1.5 * V / lim.acc * 1.2)
        x_pre = x1 - ex.dq * Tr / 2
        T = (ex.t_c - L.CRUISE_S) - (now + rp.LAG_S)
        U_hit = unnaturalness(features(sk.points(ex.q_hit)), READY_BANDS)[0]
        rows.append({"ok": True, "x_pre": x_pre.tolist(), "T_avail": float(T - Tr), "U_hit": U_hit,
                     "p": np.round(ex.p_ball, 3).tolist()})
    good = [x for x in rows if x["ok"]]
    print(f"planned {len(good)} / {a.balls} on the true flight ({time.time() - t0:.0f} s)", flush=True)
    X = np.array([x["x_pre"] for x in good])
    Tav = np.array([x["T_avail"] for x in good])

    def score(q):
        D = np.abs(X - np.asarray(q)[None]).max(1)
        t = np.array([min(lim.min_time(d, rho) for rho in RHOS if rho is not None) for d in D])
        s = t - Tav
        return float((s <= 0).mean()), float(np.median(s))

    def admissible(q):
        qd = dict(zip(names, np.asarray(q, float).tolist()))
        return not position_violations(r.kin.profile, qd) and r.gate.pose(qd, FAST_MARGIN).ok and r.body_gap(qd) >= 0.01 \
            and hold_ok(tw, qd, a.hold_frac, a.grip_contact, a.grip_mu_t)

    x0 = np.array([q_lib[j] for j in names])
    med = np.median(X, 0)
    cands = [("libseed", x0), ("median", med)] + [(f"stroke{i}", X[i]) for i in range(len(X))]
    for w in (0.25, 0.5, 0.75):
        cands.append((f"blend{w}", (1 - w) * x0 + w * med))
    scored = []
    for name, q in cands:
        if not admissible(q):
            continue
        qd = dict(zip(names, q.tolist()))
        U = unnaturalness(features(sk.points(qd)), READY_BANDS)[0]
        scored.append({"name": name, "reach": score(q)[0], "slack": score(q)[1], "U": U, "q": qd})
    u_max = a.u_max if a.u_max is not None else U_lib + 0.25
    pool = [s for s in scored if s["U"] <= u_max] or scored
    best = max(pool, key=lambda s: (s["reach"], -s["U"]))
    qb = best["q"]
    p, R = r.kin.fk(qb)
    ft = features(sk.points(qb))
    out = {"cap": a.cap, "balls": a.balls, "planned": len(good), "library_seed": seed_info, "U_libseed": U_lib,
           "u_max": u_max, "pick": best["name"], "pick_reach_in_time": best["reach"], "pick_median_slack_s": best["slack"],
           "pick_U": best["U"], "pick_features": ft, "q": qb, "q_lib": q_lib,
           "blade_table": np.round(r.table.to_table(p), 3).tolist(), "face_table": np.round(r.table.R @ R[:, 2], 3).tolist(),
           "posture": tw.posture, "standoff": a.standoff, "contact_U_median": float(np.median([x["U_hit"] for x in good])) if good else None,
           "tradeoff": sorted([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "q"} for s in scored],
                              key=lambda s: (-s["reach"], s["U"]))[:80],
           "fails": {w: sum(1 for x in rows if not x["ok"] and x["why"] == w) for w in {x.get("why") for x in rows if not x["ok"]}},
           # run 6: each study stroke's contact (table frame) and backswing pose -> roplay.rally.split_step
           "split_names": list(names), "split_set": [{"p": x["p"], "x_pre": np.round(x["x_pre"], 5).tolist()} for x in good],
           "mount": list(a.mount) if a.mount else None, "paddle_grip": a.paddle_grip, "paddle_out": a.paddle_out, "upright": a.upright,
           "hold_frac": a.hold_frac, "handle": a.handle, "grip_contact": a.grip_contact,
           "hold_at_pick": __import__("roplay.rally.grip_slip", fromlist=["static_hold"]).static_hold(
               tw.cfg, R, contact=a.grip_contact, mu_t=a.grip_mu_t),
           "wall_s": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("tradeoff", "q", "q_lib", "posture")}, indent=1, default=float))
    print("trade-off (reach-in-time, U):", [(s["name"], s["reach"], s["U"]) for s in out["tradeoff"][:10]])


if __name__ == "__main__":
    main()
