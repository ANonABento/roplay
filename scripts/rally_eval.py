"""Rallies in the twin with per-ball metrics (return rate by shot kind, speed, spin, placement), the ball
scene's contact model, the predictor, and the arm's speed cap as options. Twin only: the robot's profile
stays at 0.3 rad/s.

    .venv/bin/python scripts/rally_eval.py --contact published --predictor spin --shots mixed --out out/ping_pong/eval_pub_spin.json
    .venv/bin/python scripts/rally_eval.py --vel 1.0 --spread 0.15 --out out/ping_pong/eval_cap1.0.json   # a lower cap

Stage R2, "block the drive" (roplay.rally.block) at the robot's own 0.3 rad/s cap -- no speed override:
    .venv/bin/python scripts/rally_eval.py --mode block --contact published --shots attack --points 30 --out out/ping_pong/block_pub_attack.json
    .venv/bin/python scripts/rally_eval.py --mode block --contact published --shots dm --dm rallies.json --out out/ping_pong/block_pub_dm.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

# Twin eye noise presets for the low-cap study (sigma per axis = sigma0 + k * range^2, m): "colour" is the twin's
# default (SimBallTracker; ~5 / 14 / 31 mm at 1 / 2 / 3 m). "net" is a what-if from the 12-05 ball eye on synthetic
# held-out footage (net v3 + stereo refine, whole DeepMind flights: median 3-D error 1.6 / 9 / 13 mm at < 1.5 /
# 1.5-2.5 / 2.5-3.5 m vs the colour tracker's 7 / 16 / 29): ~0.45x the colour model at far range. Unverified on
# real frames.
# "real_1216": the real colour tracker's scatter on 12-16 serves (scripts/ball_replay_eval.py, data/robot/pp_1215/
# 20261216_154420 + 153004: median 3-D residual 11-14 mm at < 1.5 m, 44-48 mm at 1.5-2.5 m; per axis ~ /1.54), with an
# ASSUMED lens (fx 1014, no distortion: the robot's stereo_calib.json wasn't on the Mac) -- ~2.5-3x "colour".
from roplay.rally.twin_real import EYE_NOISE_REAL_1216  # noqa: E402 -- one source for the measured scatter

EYES = {"colour": (0.004, 0.003), "net": (0.003, 0.0013), "real_1216": EYE_NOISE_REAL_1216}


def one_seed(args):
    seed, a = args
    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.metrics import ball_rows
    from roplay.rally.sim_launcher import MIXED
    from roplay.rally.swing import Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=seed, vel_override=a["cap"], stand_name="rally_stand", contact=a["contact"],
                   shots=MIXED if a["shots"] == "mixed" else None)
    tw.rally_mode, tw.rally_spread = True, a["spread"]
    tw.rally.swing_lib = SwingLibrary.build_or_load(tw.rally, rp.ready_pose(tw.rally))
    if a["predictor"] == "spin":
        tw.rally.predictor = "spin"
        tw.rally.ball_prm = bp.BallParams.load(a["params"]) if a["params"] else (tw.scene.air or bp.BallParams())
    if a["lever"] is not None:
        import roplay.rally.swing as sw

        sw.LEVER = a["lever"]
    tw.rally.plan_stats = {}
    lim = Limits(a["vel"], a["acc"], a["jerk"])
    rallies = []
    for _ in range(a["rallies"]):
        r = rp.play_rally(tw.rally, lim, max_hits=a["max_hits"])
        rallies.append({"outcome": r.outcome, "returns": r.rally_hits, "notes": r.notes[:80]})
    return {"seed": seed, "rallies": rallies, "balls": ball_rows(tw.truths, float(tw.rally.zones["middle"][1])),
            "faults": tw.robot.health(), "min_table_clear_m": tw.min_table_clear, "plan_rejections": tw.rally.plan_stats}


def dm_shot_at(target, rng, rows, prm, sigma: float = 0.03, skips=None, start=None):
    """A DeepMind human hit (its speed and spin, relative to its direction) aimed at the robot's zone:
    the real shot distribution attacking the called zone. Tries rows until one can reach (None if none);
    `skips` (a list) collects the kinds of the rows that couldn't be aimed there."""
    import numpy as np

    from roplay.rally.shot_data import local_spin, spin_class
    from roplay.rally.sim_launcher import aim

    while rows:
        sh = rows.pop()
        sp = float(np.linalg.norm(sh.vel))
        loc = local_spin(sh)
        t = np.asarray(target, float) + np.array([0.0, *rng.normal(0, sigma, 2)])
        s = aim(t, rng, (sp - 0.25, sp + 0.25), spin_kind="local", spin_mag=tuple(loc), kind="dm_" + spin_class(loc), prm=prm,
                start=start)
        if s is not None:
            return s
        if skips is not None:
            skips.append("dm_" + spin_class(loc))
    return None


def one_seed_block(args):
    """Block-the-drive points (roplay.rally.block) at the robot's own speed cap: per point a zone is called,
    the paddle set, the person attacks it, the robot holds / pushes."""
    seed, a = args
    import numpy as np

    from roplay.rally import ball_physics as bp
    from roplay.rally.block import BlockGame
    from roplay.rally.metrics import ball_rows
    from roplay.rally.sim_launcher import ATTACK, MIXED
    from roplay.rally.twin import RallyTwin

    mix = {"attack": ATTACK, "mixed": MIXED, "gentle": None, "dm": ATTACK}[a["shots"]]
    tw = RallyTwin(seed=seed, stand_name=a["stand"], contact=a["contact"], shots=mix)  # profile cap: 0.3 rad/s
    r = tw.rally
    r.predictor = a["predictor"]
    prm = bp.BallParams.load(a["params"]) if a["params"] else (tw.scene.air or bp.BallParams())
    r.ball_prm = prm
    game = BlockGame(r, prm=prm, seed=seed, fixed_face=a["fixed_face"], max_push=a["max_push"], fast_push=a["fast_push"],
                     use_spin_prior=not a["no_spin_prior"])
    rows = None
    if a["shots"] == "dm":
        from roplay.rally.shot_data import load_dm_shots

        rows = load_dm_shots(a["dm"])
        rows = [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))]
    rng = np.random.default_rng(seed + 100)
    zones = [z for z in a["zones"] if z in r.zones]
    points, skipped, dm_skips = [], 0, []
    for k in range(a["points"]):
        zone = zones[k * len(zones) // a["points"]]
        zs = game.set_for(zone)
        if rows is not None and zs is not None:
            tw.next_shot = dm_shot_at(zs.point, rng, rows, tw.human.prm, skips=dm_skips)
            if tw.next_shot is None:
                skipped += 1
                break
        res = game.play(zone)
        tr = tw.truths[-1] if tw.truths else None
        points.append({"zone": zone, "outcome": res.outcome, "reason": res.abort_reason, "notes": res.notes[:100],
                       "kind": tr.shot.kind if tr else None, "decision": dict(game.last) if game.last else None,
                       "paddle_peak_ms": round(tr.paddle_peak, 3) if tr else None})
        game.last = None
    sets = {z: {"face": np.round(s.face, 3).tolist(), "push_max_ms": round(s.push_max, 3), "prior_share": round(s.prior_share, 3),
                "point": np.round(s.point, 3).tolist()} for z, s in game.sets.items()}
    return {"seed": seed, "points": points, "balls": ball_rows(tw.truths, float(r.zones["middle"][1])), "sets": sets,
            "faults": tw.robot.health(), "min_table_clear_m": tw.min_table_clear, "min_net_clear_m": tw.min_net_clear,
            "paddle_peak_ms": tw.paddle_peak, "paddle_peak_play_ms": tw.paddle_peak_play, "plan_stats": game.stats,
            "commanded_cap": r.robot.profile.control.max_joint_vel_rad_s, "dm_unaimable": dm_skips}


def main_block(a):
    import multiprocessing as mp
    from collections import Counter

    from roplay.rally.metrics import breakdown

    t0 = time.time()
    with mp.Pool(min(a["workers"], 3, len(a["seeds"]))) as pool:
        res = pool.map(one_seed_block, [(s, a) for s in a["seeds"]])
    balls = [b for s in res for b in s["balls"]]
    pts = [p for s in res for p in s["points"]]
    per_seed = {s["seed"]: round(sum(b["returned"] for b in s["balls"]) / max(1, len(s["balls"])), 3) for s in res}
    summary = {"balls": len(balls), "returned": sum(b["returned"] for b in balls),
               "return_rate": round(sum(b["returned"] for b in balls) / max(1, len(balls)), 3), "per_seed": per_seed,
               "return_rate_loose": round(sum(b.get("returned_loose", False) for b in balls) / max(1, len(balls)), 3),
               "touched": round(sum(b["touched"] for b in balls) / max(1, len(balls)), 3),
               "outcomes": dict(Counter(p["outcome"] for p in pts)), "abort_reasons": dict(Counter(p["reason"] for p in pts if p["reason"] != "none")),
               "decisions": dict(Counter((p["decision"] or {}).get("kind", "hold / none") for p in pts)),
               "by_zone": {z: [sum(p["outcome"] == "returned" for p in pts if p["zone"] == z),
                               sum(p["outcome"] != "aborted" for p in pts if p["zone"] == z)] for z in a["zones"]},
               "per_ball": breakdown(balls), "faults": [f for s in res for f in s["faults"]],
               "min_table_clear_m": round(min(s["min_table_clear_m"] for s in res), 3),
               "min_net_clear_m": round(min(s["min_net_clear_m"] for s in res), 3),
               "paddle_peak_ms": round(max(s["paddle_peak_ms"] for s in res), 3),
               "paddle_peak_in_play_ms": round(max(s["paddle_peak_play_ms"] for s in res), 3),
               "commanded_cap_rad_s": max(s["commanded_cap"] for s in res), "wall_s": round(time.time() - t0, 1),
               "dm_unaimable": dict(Counter(k for s in res for k in s["dm_unaimable"]))}
    if any(s.get("route_stats") for s in res):  # run 6
        summary["route_stats"] = dict(sum((Counter(s["route_stats"]) for s in res if s.get("route_stats")), Counter()))
    if any(s.get("split_stats") for s in res):
        summary["split_step"] = dict(sum((Counter(s["split_stats"]) for s in res if s.get("split_stats")), Counter()))
    if res[0].get("mount"):  # run 6
        summary["mount"] = res[0]["mount"]
    if any(s.get("grip_load") for s in res):
        from roplay.rally.grip_load import GripLoadLog

        summary["grip_load"] = GripLoadLog.merge([s["grip_load"] for s in res if s.get("grip_load")])
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps({"args": a, "summary": summary, "seeds": res}, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_ball"}))
    for dim, bins in summary["per_ball"].items():
        print(" ", dim, bins)


def mount_arg(a):
    """Run 6: --mount TILT TWIST OFFSET / --paddle-model -> RallyTwin(mount=) (None: today's paddle, untouched)."""
    grip = a.get("paddle_grip") or "handle"  # run 7
    if a.get("mount") is None and (a.get("paddle_model") or "site") == "site" and grip == "handle":
        return None
    t, w, o = a.get("mount") or (0.0, 0.0, 0.0)
    out = {"tilt": t, "twist": w, "offset": o, "model": a.get("paddle_model") or "body", "grip": grip}
    if a.get("handle") == "measured":  # run 8: the real handle (26 x 97.5 x 25 mm) instead of the profile's box
        from roplay.rally.mount import MEASURED_HANDLE_M

        out["handle_box"] = MEASURED_HANDLE_M
    if a.get("paddle_out"):  # pp6: blade centre past the TCP for this grip (the crosswise grip holds the handle nearer its end)
        out["paddle_out"] = a["paddle_out"]
    return out


def one_seed_lowcap(args):
    """Stage R3 prep: rallies (the person hits the returns back) with the low-cap stroke
    (roplay.rally.lowcap) or the current planner, at a cap that is a *twin parameter*: the arm's command cap
    is exactly --cap (0.3 = the robot's own profile, no override) and plans use --plan-frac of it."""
    seed, a = args
    import numpy as np

    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.metrics import ball_rows
    from roplay.rally.swing import Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    cap = a["cap"]
    override = None if cap <= 0.3 + 1e-9 else cap  # 0.3: the robot's own profile, untouched
    if a.get("robot_motion"):  # 12-22: as play_rally_robot's play stages (this seed's process)
        from roplay.rally.fast_mode import apply_motion, motion_switches

        apply_motion(motion_switches())
    posture = None
    if a.get("stance"):  # run 5: a player's stance (torso lean, head level, free arm), static during play
        from roplay.embodiment.profile import load_profile as _lp
        from roplay.rally.natural import stance_posture

        posture = stance_posture(_lp("agibot_g2_omnipicker"))
    if a.get("head"):  # 12-13 (twin): the head's pose at the start (fixed: for the whole run) -- the session's -0.20 yaw
        from roplay.rally.head_view import HEAD_YAW

        posture = {**(posture or {}), HEAD_YAW: float(a["head_yaw"])}
    place = {"standoff": a.get("standoff")}
    if a.get("y_off") is not None:  # 12-14 (twin placement what-if): the base this far left of the centre line (m)
        place["y_off"] = float(a["y_off"])
    if a.get("session_dir"):  # 12-13 (twin): this seed's self-calibrated state (scripts/rally_setup_eval.py): where the
        # robot really stands after the setup's advice, the table it believes in, the setup's stance for the table's height
        from roplay.rally.table_setup import load_session, session_table

        f = Path(a["session_dir"]) / f"cal_s{seed}.json"
        sess = load_session(f)
        if sess is None:
            raise SystemExit(f"--session-dir: no {f}")
        tr = sess["truth"]
        place = {"standoff": tr["standoff"], "y_off": tr["y"], "table_yaw": tr["yaw"], "table_h": tr["table_h"],
                 "believed_table": session_table(f)}
        posture = {**(posture or {}), **{k: float(v) for k, v in sess["posture"].items()}}
    if a.get("place_err") or a.get("belief_err"):  # 12-16 (pp6-twinreal, twin): the measured placement / table-fit
        # errors (roplay.rally.twin_real), a fixed random direction per seed
        import yaml

        from roplay.rally.twin import VENUE
        from roplay.rally.twin_real import place_offsets

        st = yaml.safe_load(VENUE.read_text())[a.get("lc_stand") or "rally_stand"]
        so = st["standoff"] if place.get("standoff") is None else place["standoff"]
        yo = st["y"] if place.get("y_off") is None else place["y_off"]
        if a.get("place_err"):
            ds, dy, dyaw = place_offsets(seed, *a["place_err"], salt=1)
            place.update(standoff=so + ds, y_off=yo + dy, table_yaw=place.get("table_yaw", 0.0) + dyaw)
        if a.get("belief_err"):
            place["belief_offset"] = place_offsets(seed, *a["belief_err"], salt=2)
    tw = RallyTwin(seed=seed, vel_override=override, stand_name=a.get("lc_stand") or "rally_stand", contact=a["contact"],
                   camera_hz=a.get("camera_hz"), posture=posture, mount=mount_arg(a), **place)
    if a.get("prior"):  # run 5: the paddle IK's human posture prior (null space of the blade's position + face)
        from roplay.rally.natural import use_natural_kin

        prior = None
        if a.get("prior_iters") is not None:  # run 6: a weaker prior at contact (fewer null-space iterations)
            from roplay.rally.natural import HumanPrior

            prior = HumanPrior(iters=int(a["prior_iters"]))
        use_natural_kin(tw, prior)
    if a.get("arm_response"):  # P1 (12-11), TWIN ONLY: the arm's command -> joint response (roplay.rally.arm_dyn)
        from roplay.rally.arm_dyn import apply_arm_response

        apply_arm_response(tw.robot, a["arm_response"])
        from roplay.rally.feedforward import TwinFeedforward  # read the controller's D term as now set

        tw.rally.feedforward = TwinFeedforward(tw.robot.m, tw.robot.d, tw.kin.joints)
    if a.get("lag_comp") == "lead":  # P1 (12-12), TWIN ONLY: the robot's own compensation -- the command leads the
        # plan by a fixed time (RealG2's lookahead), no model feedforward (the twin's is a perfect inverse dynamics
        # of its own arm that the robot doesn't have)
        import roplay.rally.rally_play as _rp

        tw.rally.feedforward = None
        _rp.LAG_S = float(a["lead_s"])
    if a.get("table_watch") == "window":  # P1 (12-12), TWIN ONLY: the in-swing table / net backstop predicts the stop
        # judges the measured paddle against the plan's last WINDOW_S (the arm's lag), not this tick's plan
        import roplay.rally.rally_play as _rp

        _rp.TABLE_WATCH = "window"
    if a.get("legacy_paddle_step"):  # the twin's blade stepping before the 12-13 fix (twin.PADDLE_STEP_FIX)
        import roplay.rally.twin as _tw

        _tw.PADDLE_STEP_FIX = False
    if a.get("plan_latency") is not None:  # 12-14 (twin): the plan budget the twin charges (rally_play.PLAN_LATENCY_S,
        # 0.05): a planner running beside the control loop that takes this long (the robot path's measured compute)
        import roplay.rally.rally_play as _rp

        _rp.PLAN_LATENCY_S = float(a["plan_latency"])
    if a.get("link_limit") is not None:  # 12-14 (twin): the robot's link-point limit as RealG2 enforces it for an
        # operator-only play (its mirror's measure, no paddle body; the rally Drive clips each tick to 0.98 of it)
        from roplay.rally.robot_play import use_robot_link_limit

        use_robot_link_limit(tw.robot, float(a["link_limit"]))
    tw.rally_mode, tw.rally_spread = True, a["spread"]
    tw.person_from_landing = bool(a.get("person_from_landing"))  # 12-14 (twin option): the person hits where the return is
    eye = EYES[a.get("eye") or "colour"]  # twin what-if: the tracker's noise model (sigma0 + k r^2 per axis)
    tw.tracker.sigma0, tw.tracker.k = eye
    r = tw.rally
    if a.get("spin_prior"):
        r.spin_prior_kind = a["spin_prior"]
    if a.get("ready"):  # a given ready pose (e.g. scripts/analysis/lowcap_ready.py): cleared by the gate here
        d_r = json.loads(Path(a["ready"]).read_text())
        q_r = {k: float(v) for k, v in d_r["q"].items()}
        from roplay.rally import mount as _mnt
        from roplay.rally.swing import FAST_MARGIN
        from roplay.robot.safety import position_violations

        # 12-13: a ready file picked for another mount (e.g. the bare handle under grip B's quarter turn) holds the
        # face far from where it was picked: the pose follows today's mount (same blade point + face, re-solved)
        q_f, note = _mnt.ready_follows_mount(r, q_r, d_r.get("blade_table"), d_r.get("face_table"))
        if note:
            print(f"--ready {a['ready']}: {note}")
        if q_f is None:
            raise SystemExit(f"--ready {a['ready']}: {note}")
        q_r = q_f
        if position_violations(r.kin.profile, q_r) or not r.gate.pose(q_r, FAST_MARGIN).ok:
            raise SystemExit(f"--ready {a['ready']}: refused by the gate / position rules")
        r._q_rally_ready = q_r
        from roplay.rally import mount as _mnt

        if _mnt.reposed(tw.cfg):  # run 6: a tilted mount's zone poses in the ready pose's arm family (run 7: in-hand too)
            lim = None if a.get("reach_margin") is None else float(r.cfg.person_reach_m) - float(a["reach_margin"])
            r.zone_shifts = _mnt.zones_from_ready(r, q_r, lim)
    from roplay.rally import mount as _mnt

    if _mnt.reposed(tw.cfg) or tw.cfg.paddle_model == "body":  # run 6: refused routes retry (mount.route_fallback)
        _mnt.install_route_fallback(r)
    if a.get("lib_ready"):  # run 4: the swing library (a reach map) from this pose; the arm still waits at --ready
        q_l = {k: float(v) for k, v in json.loads(Path(a["lib_ready"]).read_text())["q"].items()}
        from roplay.rally import mount as _mnt

        q_lf, note = _mnt.ready_follows_mount(r, q_l)  # the library's flood fill starts at READY_FACE (12-13)
        if note:
            print(f"--lib-ready {a['lib_ready']}: {note}")
        r.swing_lib = SwingLibrary.build_or_load(r, q_lf if q_lf is not None else q_l)
    else:
        r.swing_lib = SwingLibrary.build_or_load(r, rp.ready_pose(r))
    waist = None
    if a.get("waist"):  # run 5, TWIN-ONLY study: the waist turns with the stroke (roplay.rally.natural.WaistTurn).
        # Installed after the library: the library (reach map + IK seeds, frozen waist) is the natural one; every
        # pose the planner uses is re-solved by the waist-coupled IK and checked by the gate / check_plan with it
        from roplay.rally.natural import WaistTurn

        wl = {}
        if a.get("waist_limits") == "vendor":  # 12-13: the waist's vendor speed / acceleration + its measured lag
            from roplay.embodiment.profile import vendor_joint_limits
            from roplay.rally.natural import WAIST

            lim_w = vendor_joint_limits(tw.robot.profile)[WAIST]
            wl = {"vmax": float(lim_w.vel_rad_s), "amax": float(lim_w.accel_rad_s2)}
            tw.robot.use_measured_body_response()  # the torso's 0.15 s command dead time (and the head's)
        waist = WaistTurn(tw, gain=a["waist"], limit=a.get("waist_limit") or 0.5, q_ref=rp.ready_pose(r), **wl).install()
    if a["ready_dy"]:  # wait sideways of the middle (the arm's joint-space centre of the feed is off its middle)
        q_s = rp.shifted_ready(r, float(r.zones["middle"][1]) + a["ready_dy"])
        if q_s is not None:
            r._q_rally_ready = q_s
    if a.get("reach_margin") is not None:  # run 6 (twin): plans keep every paddle corner this far inside the person rule
        r.reach_limit_m = float(r.cfg.person_reach_m) - float(a["reach_margin"])
    split = None
    if a.get("split_step"):  # run 6 (twin): glide toward the predicted backswing at the first read of the ball
        from roplay.rally.split_step import SplitStep

        split = SplitStep.from_ready_json(a["split_step"], share=a.get("split_share") or 1.0).install(r)
    r.predictor = a["predictor"]
    r.ball_prm = bp.BallParams.load(a["params"]) if a["params"] else (tw.scene.air or bp.BallParams())
    r.judge = a.get("judge") or "clean"  # run 7: the clean return rule + dead-ball ending (rally_play / twin)
    r.plan_stats = {}
    lc = None
    if a["planner"] == "lowcap":
        lc = LowCapStroke(r, replan=not a["no_replan"], plan_use=a["push_use"]).install()
        lc.push_ref = a.get("push_ref")  # P1 (12-12): None = today's grid
        from roplay.rally import lowcap_fast as _lf

        if _lf.enabled():  # 12-22 (ROPLAY_RALLY_LEARNED_PLAN=1): the fast plan path (pose-net pre-check)
            _lf.install_from_env(lc)
        if a.get("ball_speed_rule") is not None:  # P1 (12-12), TWIN ONLY what-if: the fast-ball rule's threshold
            # (profile rally.max_safe_ball_speed_ms, 6.5: faster balls get no stroke); the profile is untouched
            r.cfg = r.cfg.model_copy(update={"max_safe_ball_speed_ms": float(a["ball_speed_rule"])})
            tw.cfg = r.cfg
        if a.get("jacobian"):  # 12-14: the screen's / exact pose's blade Jacobian (lowcap.JACOBIAN)
            lc.jacobian = a["jacobian"]
        for k in ("apex_weight", "land_x", "net_margin", "push_weight"):  # 12-14 coaching options (lowcap's score)
            if a.get(k) is not None:
                setattr(lc, k, float(a[k]))
        if a.get("fwd"):  # 12-14 (twin option): the contact window in front of the shoulder (lowcap.FWD)
            lc.fwd = tuple(float(x) for x in a["fwd"])
        if a.get("max_exact"):  # 12-14 (planner size, twin option; defaults lowcap.MAX_EXACT / MAX_CANDIDATES / SCALES)
            lc.max_exact = int(a["max_exact"])
        if a.get("max_candidates"):
            lc.max_candidates = int(a["max_candidates"])
        if a.get("push_scales"):
            import numpy as _np

            lc.scales = _np.linspace(0.25, 1.0, int(a["push_scales"]))
        lc.measure_shape = True  # run 3: every accepted plan's blade path vs a human stroke's (decisions)
        lc.chain = bool(a.get("chain"))  # run 5: kinetic-chain timing (proximal joints lead, follow through longer)
        # run 7 (twin options): contact prediction -- uncertainty-aware contact choice, a first plan that waits for a
        # firmer track, re-plan thresholds (defaults: today's planner)
        if a.get("unc_weight"):
            lc.unc_weight = float(a["unc_weight"])
        if a.get("defer_sigma") is not None or a.get("defer_frames"):
            if a.get("defer_sigma") is not None:
                lc.defer_sigma = float(a["defer_sigma"])
            if a.get("defer_frames"):
                lc.defer_frames = int(a["defer_frames"])
            if a.get("defer_lead") is not None:
                lc.defer_lead = float(a["defer_lead"])
        if a.get("replan_m") is not None:
            lc.replan_m = float(a["replan_m"])
        if a.get("replan_until") is not None:
            lc.replan_until = float(a["replan_until"])
        if a.get("off_centre"):  # P2 (12-13, twin): contact up to this far off the blade centre
            lc.off_centre = float(a["off_centre"])
            lc.off_mode = a.get("off_mode") or "fallback"
        if a.get("correct_partial"):  # P2 (12-13, twin): a refused late re-aim tried again at these shares of the move
            rp.CORRECT_PARTIAL = tuple(float(x) for x in a["correct_partial"])
        if a.get("replan_near"):  # P2 (12-13, twin): re-plans prefer contact poses near the current plan's
            lc.replan_near = float(a["replan_near"])
        if a.get("shape") == "human":  # run 3 stage 5: human-shaped backswing / follow-through
            from roplay.rally.stroke_shape import StrokeShape

            lc.shape = StrokeShape(travel=a.get("shape_travel") or 2.0)
        if a.get("residual"):  # stroke learning (docs/research/stroke_learning_warp.md): a learned residual on the
            # planner's contact choice; the modified stroke is built by the planner and checked by check_plan (else the
            # planner's own stroke)
            from roplay.rally import stroke_residual as sr

            pol = sr.ConstantPolicy([float(x) for x in a["residual"].split(",")]) if "," in a["residual"] \
                else sr.ResidualPolicy.load(a["residual"])
            residual_log = []
            sr.install(lc, pol, residual_log, scope=a.get("residual_scope") or "all")
    elif a["lever"] is not None:
        import roplay.rally.swing as sw

        sw.LEVER = a["lever"]
    hv = None
    if a.get("head"):  # 12-13 (twin): the head stereo's field of view at the head's pose per frame (fixed head or the
        # head tracker, roplay.rally.head_view) + the contact-prediction probe; read-only apart from the head itself
        from roplay.rally import head_view

        rig = None
        if a.get("head_lens") == "vendor":  # 12-16: the vendor's lens figure (twin_real.LENS_FX_VENDOR) for the view
            from roplay.rally.twin_real import real_lens_rig

            rig = real_lens_rig()
        hv = head_view.install_view(tw, a["head"], sync_s=float(a.get("head_sync_ms") or 0.0) / 1e3,
                               lead=a.get("head_lead"), cap=cap, vmax=a.get("head_vmax"),
                               body_lag=None if a.get("body_lag") is None else a["body_lag"] == "measured", rig=rig)
    real_eye = None
    if a.get("real_eye") or a.get("eye_latency") is not None or a.get("frame_drop") or a.get("flight_miss") \
            or a.get("eye_noise"):
        # 12-16 (pp6-twinreal, twin): the robot's ball pipeline as measured 12-15 (roplay.rally.twin_real): the age of
        # each observation, dropped pairs, whole flights unseen; a preset, then any explicit value on top
        from roplay.rally.twin_real import EYE_NOISES, PRESETS, RealEye

        pr = dict(PRESETS[a.get("real_eye") or "twin"])
        for k, kk in (("eye_latency", "latency"), ("frame_drop", "drop"), ("flight_miss", "miss")):
            if a.get(k) is not None:
                pr[kk] = float(a[k])
        real_eye = RealEye(tw, pr["latency"], pr["drop"], pr["miss"], seed,
                           noise=EYE_NOISES[a["eye_noise"]] if a.get("eye_noise") else None).install()
    if a.get("plan_vsig") is not None or a.get("plan_after") is not None:  # 12-14 (twin option): when the first plan
        # is asked (rally_play.PLAN_VSIG: the track's velocity sigma; PLAN_AFTER: frames)
        import roplay.rally.rally_play as _rp

        if a.get("plan_vsig") is not None:
            _rp.PLAN_VSIG = float(a["plan_vsig"])
        if a.get("plan_after") is not None:
            _rp.PLAN_AFTER = int(a["plan_after"])
    if a.get("min_lead") is not None:  # 12-14 (twin option): lowcap.MIN_LEAD_S, the shortest stroke start -> contact
        import roplay.rally.lowcap as _lcm

        _lcm.MIN_LEAD_S = float(a["min_lead"])
    worker = None
    if a.get("plan_async") is not None:  # 12-14 (twin): planning beside the loop (roplay.rally.plan_async): every plan /
        # re-plan / re-aim applied `plan_async` s after it was asked ("fixed": deterministic; "wall": dropped when this
        # machine's wall time was over it, as the robot would)
        from roplay.rally import plan_async

        worker = plan_async.install(r, float(a["plan_async"]), a.get("plan_async_mode") or "fixed",
                                    a.get("plan_async_update"))
    pred_log = None
    if a.get("pred_log"):  # run 7 (read-only): the predictor's state at every plan + the true ball (roplay.rally.pred_probe)
        from roplay.rally.pred_probe import PredLog

        pred_log = PredLog(tw).install()
    recorder = None
    if a.get("record") and lc is not None:  # stroke learning: the Warp trainer's stroke bank (read-only hooks)
        from roplay.rally.stroke_residual import Recorder

        recorder = Recorder(tw, lc)
    reader_twin = None
    if a.get("swing_read"):  # run 3: swing reading -> an early plan (roplay.rally.swing_read; twin stand-in)
        from roplay.rally.human import Style
        from roplay.rally.swing_read import KeypointNoise, SwingReader, TwinSwingRead, default_view, pitched

        up = {"stereo": 0.0, "stereo_up": 0.18}[a.get("read_view") or "stereo_up"]
        view = pitched(default_view("stereo"), up)
        reader = None
        if a["swing_read"] == "model":
            reader = SwingReader.load(Path(a.get("read_weights") or f"models/swing_read/reader_{a.get('read_view') or 'stereo_up'}.pt"))
        style = Style.sample(np.random.default_rng(90_000 + seed))  # a person the reader never saw (train: 10_000 + id)
        reader_twin = TwinSwingRead(tw, reader, view, KeypointNoise().scaled(a.get("read_noise") or 1.0), style,
                                    np.random.default_rng(seed + 500), t_read=tuple(a.get("read_t") or (0.0, 1.0 / 30)),
                                    mode=a["swing_read"])
    dm_skips = []
    if a["shots"] == "dm":
        from roplay.rally.shot_data import load_dm_shots

        rows = load_dm_shots(a["dm"])
        rows = [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))]
        rng = np.random.default_rng(seed + 100)
        gentle = tw.human.shot_at

        def dm_shot(target, start=None):
            s = dm_shot_at(target, rng, rows, tw.human.prm, skips=dm_skips, start=start)
            return s if s is not None else (gentle(target) if start is None else gentle(target, start=start))

        tw.human.shot_at = dm_shot
    lim = Limits(cap * a["plan_frac"], a["acc"], a["jerk"])
    # miss diagnostics: per incoming ball, the ball's closest pass to the blade (in the blade's plane, when
    # it crosses the plane within 3 cm) -- "swung and missed" by how much and which way
    near = {}
    tick0 = r.on_tick

    def tick(now):
        tick0(now)
        if not tw.truths or tw.truths[-1].paddle_contact is not None:
            return
        b = tw.scene.ball_pos() - tw.blade
        nrm = tw.blade_R[:, 2]
        dn = float(b @ nrm)
        if abs(dn) < 0.04 and b[0] > -0.3:
            off = b - dn * nrm
            k = len(tw.truths) - 1
            if k not in near or np.linalg.norm(off) < np.linalg.norm(near[k]):
                near[k] = off

    r.on_tick = tick
    tw.miss_near = near  # diagnose(): each missed ball's closest pass (read-only)
    dyn = None
    if a.get("diag"):  # run 4: what the arm actually did (speed / accel / torque / lag / braking), read-only
        from roplay.rally.arm_dyn import ArmDynLog

        dyn = ArmDynLog(tw)
        tick1 = r.on_tick

        def tick_dyn(now):
            tick1(now)
            dyn.tick(now)

        r.on_tick = tick_dyn
    nat = None
    if a.get("natural"):  # run 5: every tick's body + arms -> naturalness of the ready pose and each stroke (read-only)
        from roplay.rally.natural import NaturalLog

        nat = NaturalLog(tw)
        tick2 = r.on_tick

        def tick_nat(now):
            tick2(now)
            nat.tick(now)

        r.on_tick = tick_nat
    grip = None
    if a.get("grip_load") or a.get("grip_slip"):  # run 6: the wrench the grip must hold (payload inertia + gravity + ball hits), read-only
        from roplay.rally.grip_load import GripLoadLog

        if a.get("grip_slip"):  # run 7 option: the excess turns the paddle in the fingers; the twin plays on with it
            from roplay.rally.grip_slip import GripSlip

            hold = {}
            if a.get("grip_hold"):  # pp6: a hold calibrated to robot 1, at the vendor force (or a given squeeze)
                from roplay.rally.grip_cal import squeeze_n

                hold = {"hold": a["grip_hold"], "hold_mu": a.get("grip_hold_mu"),
                        "squeeze": a.get("grip_squeeze") or squeeze_n(a.get("grip_force") or 0.85)}
            grip = GripSlip(tw, **({"mu_t": a["grip_mu_t"]} if a.get("grip_mu_t") else {}),
                            contact=a.get("grip_contact") or "pad", trace=bool(a.get("grip_trace")),
                            start=a.get("grip_slip_from") or "start", **hold)
            tw.grip_slip = grip
        else:
            grip = GripLoadLog(tw)
        tick3 = r.on_tick

        def tick_grip(now):
            tick3(now)
            grip.tick(now)

        r.on_tick = tick_grip
    opp_twin = ant = None
    if a.get("opponent") == "pose":  # 12-18 (pp-anticipate, twin): the opponent with a body (roplay.rally.opponent);
        # with ROPLAY_RALLY_ANTICIPATE=1 the robot reads it and drifts its ready pose (roplay.rally.anticipate)
        from roplay.rally import anticipate as _ant
        from roplay.rally.opponent import CueParams, IntentReader, TwinOpponent

        prm_o = CueParams()
        if a.get("opp_disguise") is not None:
            prm_o.p_disguise = float(a["opp_disguise"])
        if a.get("opp_wide") is not None:
            prm_o.y_wide = float(a["opp_wide"])
        if a.get("opp_earlier"):
            prm_o = prm_o.earlier(float(a["opp_earlier"]))
        if a.get("opp_speeds") is not None:
            prm_o.p_speed = tuple(float(x) for x in a["opp_speeds"])
        ant = _ant.Anticipator(IntentReader(prm_o), prm_o.y_wide) if _ant.enabled() else None
        opp_twin = TwinOpponent(tw, np.random.default_rng(seed + 500), prm_o, ant)
        r.anticipator = ant
        tick4 = r.on_tick

        def tick_opp(now):
            tick4(now)
            opp_twin.tick(now)

        r.on_tick = tick_opp
    if a.get("_setup_only"):  # 12-14 (stroke learning, roplay.rally.stroke_rebuild): this run's twin + planner, unplayed
        return {"tw": tw, "lc": lc, "lim": lim}
    rallies = []
    ends = {}  # truth index -> how the rally that ended on that ball ended
    t0 = time.time()
    setup_failed = None if "middle" in r.zones else no_zone_note(tw)  # pp-robotpath3: this seed's setup can't play
    while setup_failed is None and len(ball_rows(tw.truths)) < a["balls"] and len(rallies) < 4 * a["balls"]:
        rec = rp.play_rally(r, lim, max_hits=a["max_hits"])
        rallies.append({"outcome": rec.outcome, "returns": rec.rally_hits, "reason": rec.abort_reason, "notes": rec.notes[:100]})
        if tw.truths:
            ends[len(tw.truths) - 1] = (rec.outcome, rec.notes[:100])
    balls = ball_rows(tw.truths, float(r.zones["middle"][1]) if setup_failed is None else 0.0)[: a["balls"]]
    if a.get("diag"):
        balls = diagnose(tw, r, balls, ends, cap)
    if a.get("shot_class") or opp_twin is not None:  # 12-18 (pp-anticipate): each ball's difficulty class
        balls = classify_balls(tw, r, balls, cap, a)
    if a.get("grip_trace") and grip is not None and hasattr(grip, "save_trace"):  # run 8: offline friction sweeps
        Path(a["grip_trace"]).mkdir(parents=True, exist_ok=True)
        grip.save_trace(Path(a["grip_trace"]) / f"{a['shots']}_c{cap}_s{seed}.npz")
    if pred_log is not None:
        pred_log.save(Path(a["pred_log"]) / f"{a['shots']}_c{cap}_s{seed}.pkl", extra={"args": a, "seed": seed, "balls": balls})
    if recorder is not None:
        import pickle

        Path(a["record"]).mkdir(parents=True, exist_ok=True)
        with open(Path(a["record"]) / f"{a['shots']}_c{cap}_s{seed}.pkl", "wb") as f:
            pickle.dump({"args": a, "seed": seed, "balls": recorder.balls(int(a.get("record_horizon") or 190))}, f)
    return {"seed": seed, "rallies": rallies, "balls": balls, "faults": tw.robot.health(), "setup_failed": setup_failed,
            "min_table_clear_m": tw.min_table_clear, "min_net_clear_m": tw.min_net_clear,
            "min_table_distance_m": tw.min_table_distance, "paddle_peak_ms": tw.paddle_peak,
            "paddle_peak_play_ms": tw.paddle_peak_play,
            "contact_paddle_speeds": [round(t.paddle_speed, 3) for t in tw.truths if t.paddle_contact is not None],
            "planner_stats": lc.stats if lc else r.plan_stats, "decisions": lc.decisions if lc else [],
            "correct_stats": getattr(r, "correct_stats", {}), "dm_unaimable": dm_skips,
            "plan_worker": worker.stats.summary() if worker is not None else None,
            "fast_plan": dict(lc.fast.stats) if lc is not None and getattr(lc, "fast", None) is not None else None,
            "miss_offsets_cm": {k: np.round(v * 100, 1).tolist() for k, v in near.items()
                                if tw.truths[k].paddle_contact is None},
            "command_cap": r.robot.profile.control.max_joint_vel_rad_s, "plan_vel": lim.vel, "wall_s": round(time.time() - t0, 1),
            "read_stats": getattr(r, "read_stats", {}),
            "shape_stats": lc.shape.stats if (lc is not None and lc.shape is not None) else {}, "read_log": reader_twin.log if reader_twin else [],
            "arm_dyn": dyn.summary() if dyn is not None else None,
            "natural": nat.summary(rp_ready(r)) if nat is not None else None,
            "waist": waist.summary() if waist is not None else None,
            "kin_refine": [getattr(r.kin, "refined", None), getattr(r.kin, "kept", None)], "mount": tw.mount_info,
            "grip_load": grip.summary() if grip is not None else None, "route_stats": getattr(r, "route_stats", None), "zone_shifts": getattr(r, "zone_shifts", None), "split_stats": split.stats if split is not None else None,
            "residual_stats": getattr(lc, "residual_stats", None) if lc else None,
            "residual_ms": _ms_summary(getattr(lc, "residual_ms", None)) if lc else None,
            "view": hv["fov"].summary() if hv else None,
            "contact_pred": _pred_rows(hv["probe"].errors(), balls) if hv else None,
            "head_track": hv["tracker"].summary() if hv and hv["tracker"] is not None else None,
            "real_eye": real_eye.stats.summary() if real_eye is not None else None,
            "anticipate": ({"stats": ant.stats, "decisions": len(ant.decisions)} if ant is not None else None),
            "opponent": (_opp_summary(opp_twin) if opp_twin is not None else None)}


def _opp_summary(opp_twin):
    from roplay.rally.opponent import summarize_strokes

    return {"strokes": summarize_strokes(opp_twin.strokes), "params": dict(opp_twin.opp.params.__dict__)}


def classify_balls(tw, r, balls, cap, a):
    """12-18 (pp-anticipate): each ball's difficulty class (roplay.rally.shot_class) from its true shot, the stroke's
    legibility (the pose opponent's; 0 = only the ball's flight told it) and the robot's limits; plus whether the read
    of the body (anticipation) took the right side."""
    from roplay.rally.shot_class import ShotClassifier

    clf = ShotClassifier(r, r.swing_lib, rp_ready(r), cap=float(cap), acc=float(a["acc"]), prm=r.ball_prm or tw.scene.air)
    out, k = [], 0
    for tr in tw.truths:
        s = tr.shot
        if s is None or s.kind in ("net", "long"):
            continue
        if k >= len(balls):
            break
        b = dict(balls[k])
        k += 1
        it = getattr(s, "intent", None) or {}
        v = clf.classify(s, legible_s=float(it.get("legible_s", 0.0)))
        b.update({"class": v.cls, "class_reason": v.reason, "need_stance": v.row()["need_stance"],
                  "need_best": v.row()["need_best"], "ratio_stance": v.row()["ratio_stance"],
                  "placement_y": round(v.placement_y, 3), "legible_s": v.legible_s,
                  "landed_far": bool(b.get("returned"))})
        if it:
            b["stroke"] = {kk: it[kk] for kk in ("dir", "long", "speed", "disguised", "shown_dir")}
        out.append(b)
    return out


def _ms_summary(d):
    """12-14: {name: {n, p50, p90, max}} of per-call times (ms), e.g. the stroke residual's added compute."""
    if not d:
        return None
    import numpy as np

    return {k: {"n": len(v), "p50": round(float(np.percentile(v, 50)), 3), "p90": round(float(np.percentile(v, 90)), 3),
                "max": round(float(np.max(v)), 3)} for k, v in d.items() if v}


def _pred_rows(errs, balls):
    """12-13: each planned ball's last-plan prediction error at contact, with whether it came back."""
    ret = {i: b["returned"] for i, b in enumerate(balls)}
    return [{**e, "returned": bool(ret.get(e["ball"], False))} for e in errs if e["ball"] in ret]


def diagnose(tw, r, balls, ends, cap):
    """Run 4: why each ball that didn't come back didn't. The rally's own ending for that ball (no swing / swung
    and missed / net or wide / aborted / too fast) and the cap study's upper bound for that exact shot
    (roplay.rally.cap_analysis: perfect prediction, reacting from the ready pose 0.27 s after the hit) ->
    one reason per ball, first match wins:
      too_fast      the profile's max_safe_ball_speed_ms rule held the arm (a safety rule, not the cap)
      out_of_reach  no point of the ball's path is in the swing library's reach from this stance
      cap_bound     reachable, but even the upper bound needs more than this cap (push or the move in time)
      aborted       a safety layer ended the rally (gate / measured-paddle watch)
      no_swing      the bound says this cap could, the planner found no stroke (time / screen / window)
      missed        a stroke ran and missed the ball (prediction / timing)
      net_or_wide   touched, not landed (contact model / prediction / face choice)"""
    from roplay.rally.cap_analysis import CapStudy

    st = CapStudy(r, r.swing_lib, rp_ready(r), prm=r.ball_prm)
    rows, k = [], 0
    for i, tr in enumerate(tw.truths):
        s = tr.shot
        if s is None or s.kind in ("net", "long"):
            continue
        if k >= len(balls):
            break
        b = dict(balls[k])
        k += 1
        v = st.verdict(s, s.kind)  # the upper bound for this exact ball (every ball: the bound's share on the same balls)
        b.update(reachable=v.reachable, cap_react=round(v.cap_react, 2), cap_preset=round(v.cap_preset, 2),
                 push_need=round(v.push, 2))
        off = getattr(tw, "miss_near", {}).get(i)
        if off is not None and tr.paddle_contact is None:
            b["miss_off_cm"] = [round(float(x) * 100, 1) for x in off]
        if not b["returned"]:
            out, note = ends.get(i, ("?", ""))
            b.update(end=out, end_note=note[:70])
            if "too fast" in note:
                why = "too_fast"
            elif not v.reachable:
                why = "out_of_reach"
            elif v.cap_react > cap + 1e-9:
                why = "cap_bound"
            elif out == "aborted":
                why = "aborted"
            elif out == "return_out" or b["touched"]:
                why = "net_or_wide"
            elif "swung and missed" in note:
                why = "missed"
            else:
                why = "no_swing"
            b["why"] = why
        rows.append(b)
    return rows


def no_zone_note(tw) -> str:
    """pp-robotpath3 (12-22): why a twin seed can't play: no blade point along the end line (Rally.zones empty), e.g.
    seed 73's right gripper stopped on the generated booth's counter in the walk-up (SimRobot's random scene), so the
    arm never reached the tuck and the stance was off. The seed is reported as unplayed, not a crash."""
    m, d = tw.robot.m, tw.robot.d
    root = m.body_rootid[m.body(tw.robot.profile.base_frame).id]
    touching = set()
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (m.body_rootid[b1] == root) != (m.body_rootid[b2] == root):  # the robot against something else
            touching.add(m.body(b2 if m.body_rootid[b1] == root else b1).name)
    touching = sorted(touching - {"world", "floor"})
    return "no middle zone (zones_for found no blade point)" + (f"; robot touching {', '.join(touching)}" if touching else "")


def rp_ready(r):
    import roplay.rally.rally_play as rp

    return rp.ready_pose(r)


def main_lowcap(a):
    from roplay.rally.metrics import breakdown

    t0 = time.time()
    with mp.Pool(min(a["workers"], len(a["seeds"]))) as pool:
        res = pool.map(one_seed_lowcap, [(s, a) for s in a["seeds"]])
    balls = [b for s in res for b in s["balls"]]
    rallies = [x for s in res for x in s["rallies"]]
    n = len(balls)
    ret = sum(b["returned"] for b in balls)
    stats = Counter()
    for s in res:
        stats.update(s["planner_stats"])
    ends = Counter(f"{x['outcome']}: {x['notes'][:60]}" for x in rallies)
    speeds = [v for s in res for v in s["contact_paddle_speeds"]]
    loose = sum(b.get("returned_loose", False) for b in balls)
    summary = {"balls": n, "returned": ret, "return_rate": round(ret / max(1, n), 3),  # run 7: the clean rule
               "return_rate_loose": round(loose / max(1, n), 3),  # the rule before run 7 (own-half dribbles count)
               "return_rate_clean": round(ret / max(1, n), 3),  # = return_rate (the 12-08 name)
               "judge": a.get("judge") or "clean",
               "per_seed_loose": {s["seed"]: round(sum(b.get("returned_loose", False) for b in s["balls"]) / max(1, len(s["balls"])), 3) for s in res if s["balls"]},
               "per_seed": {s["seed"]: round(sum(b["returned"] for b in s["balls"]) / max(1, len(s["balls"])), 3) for s in res if s["balls"]},
               "setup_failed": {s["seed"]: s["setup_failed"] for s in res if s.get("setup_failed")},  # pp-robotpath3: unplayed
               "touched": round(sum(b["touched"] for b in balls) / max(1, n), 3),
               "longest_rally": max((x["returns"] for x in rallies), default=0), "rallies": len(rallies),
               "faults": [f for s in res for f in s["faults"]],
               "aborts": dict(Counter(x["reason"] for x in rallies if x["outcome"] == "aborted")),
               "min_table_clear_m": round(min(s["min_table_clear_m"] for s in res), 3),
               "min_net_clear_m": round(min(s["min_net_clear_m"] for s in res), 3),
               "min_table_distance_m": round(min(s["min_table_distance_m"] for s in res), 3),
               "paddle_peak_ms": round(max(s["paddle_peak_ms"] for s in res), 3),
               "paddle_peak_in_play_ms": round(max(s["paddle_peak_play_ms"] for s in res), 3),
               "contact_paddle_speed_ms": {"n": len(speeds), "median": round(float(sorted(speeds)[len(speeds) // 2]), 3) if speeds else None,
                                           "max": round(max(speeds), 3) if speeds else None},
               "command_cap_rad_s": res[0]["command_cap"], "plan_vel_rad_s": res[0]["plan_vel"],
               "planner_stats": dict(stats.most_common(12)), "ends": dict(ends.most_common(10)),
               "residual_stats": dict(sum((Counter(s["residual_stats"] or {}) for s in res), Counter())),
               "residual_ms_per_seed": [s.get("residual_ms") for s in res if s.get("residual_ms")],
               "dm_unaimable": dict(Counter(k for s in res for k in s["dm_unaimable"])), "wall_s": round(time.time() - t0, 1),
               "per_ball": breakdown(balls)}
    if any("class" in b for b in balls):  # 12-18 (pp-anticipate): returns by difficulty class + the fair rate
        from roplay.rally.shot_class import by_class

        summary["by_class"] = by_class(balls)
        summary["per_seed_fair"] = {s["seed"]: by_class(s["balls"])["fair"]["rate"] for s in res}
        if any(s.get("anticipate") for s in res):
            summary["anticipate"] = dict(sum((Counter(s["anticipate"]["stats"]) for s in res if s.get("anticipate")), Counter()))
    if a.get("diag"):
        from roplay.rally.arm_dyn import ArmDynLog

        summary["why_not_returned"] = dict(Counter(b["why"] for b in balls if not b["returned"]).most_common())
        summary["bound_same_balls"] = {  # the cap study's upper bound on exactly these balls (perfect prediction)
            "reachable": round(sum(b["reachable"] for b in balls) / max(1, n), 3),
            "react_at_cap": round(sum(b["cap_react"] <= a["cap"] + 1e-9 for b in balls) / max(1, n), 3),
            "preset_at_cap": round(sum(b["cap_preset"] <= a["cap"] + 1e-9 for b in balls) / max(1, n), 3)}
        summary["arm_dyn"] = ArmDynLog.merge([s["arm_dyn"] for s in res if s.get("arm_dyn")])
        summary["per_seed_min"] = min(summary["per_seed"].values(), default=None)
    if a.get("natural"):  # run 5: naturalness over every seed's strokes (roplay.rally.natural)
        import numpy as np

        strokes = [x for s in res for x in (s.get("natural") or {}).get("strokes", [])]

        def nmed(k):
            v = [x[k] for x in strokes if x.get(k) is not None and np.isfinite(x[k])]
            return round(float(np.median(v)), 3) if v else None

        summary["natural"] = {"ready_U": (res[0].get("natural") or {}).get("ready_U"),
                              "ready_features": (res[0].get("natural") or {}).get("ready_features"),
                              "strokes": len(strokes),
                              "median": {k: nmed(k) for k in ("contact_U", "stroke_U", "trunk_turn", "backswing", "follow",
                                                               "follow_rise", "chain_order", "blade_ldlj", "blade_peak_ms",
                                                               "c_elbow_flex", "c_upper_arm_elev", "c_tip_elev", "c_wrist_dev",
                                                               "c_torso_lean", "c_free_elbow_flex", "c_wrist_bend", "c_elbow_drop")}}
        summary["per_seed_min"] = min(summary["per_seed"].values(), default=None)
        ws = [s["waist"] for s in res if s.get("waist")]
        if ws:
            summary["waist"] = {"gain_rad_per_m": ws[0]["gain_rad_per_m"], "range_deg_max": max(w["range_deg"] for w in ws),
                                "rate_bound_ticks": sum(w["rate_bound_ticks"] for w in ws),
                                "servo_ticks": sum(w["servo_ticks"] for w in ws),
                                "shoulder_shift_max_m": max(w["shoulder_shift_max_m"] for w in ws)}
    if res[0].get("real_eye"):  # 12-16 (pp6-twinreal): what the robot's ball pipeline dropped
        es = [s["real_eye"] for s in res]
        tot = {k: sum(e[k] for e in es) for k in ("obs", "dropped", "flights", "flights_missed")}
        summary["real_eye"] = {**tot, "drop_frac": round(tot["dropped"] / max(1, tot["obs"]), 4)}
    if res[0].get("view"):  # 12-13: the head stereo's view of each incoming flight, and the prediction error at contact
        import numpy as np

        vs = [s["view"] for s in res]
        tot = {k: sum(v[k] for v in vs) for k in ("incoming", "incoming_seen", "near", "near_seen")}
        pe = [x for s in res for x in s["contact_pred"] or []]

        def emed(rows, q=50):
            v = [x["err_m"] for x in rows]
            return round(float(np.percentile(v, q)) * 100, 1) if v else None

        summary["view"] = {"incoming_in_view": round(tot["incoming_seen"] / max(1, tot["incoming"]), 4),
                           "near_in_view": round(tot["near_seen"] / max(1, tot["near"]), 4), **tot,
                           "per_seed_in_view": {s["seed"]: s["view"]["incoming_in_view"] for s in res},
                           "sync_ms": vs[0]["sync_ms"],
                           "sync_err_mm_p90_head_moving": max((v["sync_err_mm_p90_head_moving"] or 0.0) for v in vs)}
        summary["contact_pred_cm"] = {"n": len(pe), "median": emed(pe), "p90": emed(pe, 90),
                                      "returned_median": emed([x for x in pe if x["returned"]]),
                                      "missed_median": emed([x for x in pe if not x["returned"]]),
                                      "age_s_median": round(float(np.median([x["age_s"] for x in pe])), 3) if pe else None}
        hts = [s["head_track"] for s in res if s.get("head_track")]
        if hts:
            summary["head_track"] = {"cost_us_median": round(float(np.median([h["cost_us_median"] for h in hts])), 1),
                                     "cost_us_p99_max": max(h["cost_us_p99"] for h in hts),
                                     "peak_head_vel_rad_s": max(h["peak_head_vel_rad_s"] for h in hts),
                                     "vmax": hts[0]["vmax"], "amax": hts[0]["amax"], "lead_s": hts[0]["lead_s"],
                                     "modes": dict(sum((Counter(h["modes"]) for h in hts), Counter()))}
    dec = [x for s in res for x in s.get("decisions", []) if x.get("back_deg") is not None]
    if dec:
        import numpy as np

        def med(rows, k):
            v = [x[k] for x in rows if x.get(k) is not None]
            return round(float(np.median(v)), 1) if v else None

        summary["blade_path"] = {
            "note": "deg between the blade's path 0.12 s before / after contact and the human backswing / follow-through (stroke frame)",
            "all": {"n": len(dec), "back_deg_med": med(dec, "back_deg"), "follow_deg_med": med(dec, "follow_deg")},
            "shaped": {"n": sum(1 for x in dec if x.get("shaped")), "back_deg_med": med([x for x in dec if x.get("shaped")], "back_deg"),
                       "follow_deg_med": med([x for x in dec if x.get("shaped")], "follow_deg")},
            "straight": {"n": sum(1 for x in dec if not x.get("shaped")), "back_deg_med": med([x for x in dec if not x.get("shaped")], "back_deg"),
                         "follow_deg_med": med([x for x in dec if not x.get("shaped")], "follow_deg")}}
    if a.get("shape"):
        sh, pl = Counter(), Counter()
        for s in res:
            sh.update(s.get("shape_stats") or {})
            pl.update({k: v for k, v in s["planner_stats"].items() if "shape" in k or "stroke" in k})
        summary["shape"] = {"kind": a["shape"], "travel": a.get("shape_travel"), "pose_refusals": dict(sh), "plans": dict(pl)}
    if any(s.get("read_log") for s in res):
        import numpy as np

        lg = [x for s in res for x in s["read_log"]]
        rs = Counter()
        for s in res:
            rs.update(s["read_stats"])
        summary["swing_read"] = {"reads": len(lg), "stats": dict(rs),
                                 "contact_err_cm_med": float(np.median([x["contact_err_cm"] for x in lg])),
                                 "vel_err_ms_med": float(np.median([x["vel_err_ms"] for x in lg])),
                                 "t_c_err_ms_med_abs": float(np.median([abs(x["t_c_err_ms"]) for x in lg])),
                                 "spin_acc": float(np.mean([x["spin_ok"] for x in lg]))}
    if any(s.get("route_stats") for s in res):  # run 6
        summary["route_stats"] = dict(sum((Counter(s["route_stats"]) for s in res if s.get("route_stats")), Counter()))
    if any(s.get("split_stats") for s in res):
        summary["split_step"] = dict(sum((Counter(s["split_stats"]) for s in res if s.get("split_stats")), Counter()))
    if res[0].get("mount"):  # run 6
        summary["mount"] = res[0]["mount"]
    if any(s.get("grip_load") for s in res):
        from roplay.rally.grip_load import GripLoadLog

        summary["grip_load"] = GripLoadLog.merge([s["grip_load"] for s in res if s.get("grip_load")])
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps({"args": a, "summary": summary, "seeds": res}, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_ball"}))
    for dim, bins in summary["per_ball"].items():
        print(" ", dim, bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rallies", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 7, 11])
    ap.add_argument("--vel", type=float, default=2.5, help="swing speed limit, rad/s (twin only)")
    ap.add_argument("--acc", type=float, default=25.0)
    ap.add_argument("--jerk", type=float, default=600.0)
    ap.add_argument("--cap", type=float, default=3.6, help="twin-only command cap")
    ap.add_argument("--spread", type=float, default=0.45)
    ap.add_argument("--shots", choices=["gentle", "mixed", "attack", "dm"], default="gentle",
                    help="attack: topspin + fast drives at the zone (block mode); dm: DeepMind human hits aimed at the zone (--dm)")
    ap.add_argument("--mode", choices=["rally", "block", "lowcap"], default="rally",
                    help="block: stage R2 at the robot's own cap; lowcap: stage R3 prep, rallies at an exact twin cap (--cap)")
    ap.add_argument("--planner", choices=["lowcap", "current"], default="lowcap", help="lowcap mode: roplay.rally.lowcap or swing.plan_swing")
    ap.add_argument("--balls", type=int, default=30, help="lowcap mode: incoming balls per seed")
    ap.add_argument("--plan-frac", type=float, default=0.93, help="lowcap mode: plans use this share of --cap")
    ap.add_argument("--push-use", type=float, default=0.8, help="lowcap mode: the push may use this share of the plan speed (the rest: headroom for late re-aims)")
    ap.add_argument("--ready-dy", type=float, default=0.0, help="lowcap mode: the ready pose this far sideways of the middle zone (m, +y = robot's left)")
    ap.add_argument("--no-replan", action="store_true", help="lowcap mode ablation: no re-plan from a firmer prediction")
    ap.add_argument("--spin-prior", default=None, choices=["flat", "ramp", "dm", "dm_ramp", "dm_wide"],
                    help="lowcap mode: the spin-aware predictor's prior (spin_fit.prior_for; default flat)")
    ap.add_argument("--eye", default=None, choices=sorted(EYES), help="lowcap mode, twin what-if: the eye's noise model")
    ap.add_argument("--camera-hz", type=float, default=None, help="lowcap mode, twin what-if: camera rate (the robot: 30)")
    ap.add_argument("--lc-stand", default=None, help="lowcap mode: venue stand (default rally_stand)")
    ap.add_argument("--ready", default=None, help="lowcap mode: JSON file with a ready pose (arm joints) to wait in")
    ap.add_argument("--lib-ready", default=None, help="lowcap mode: build the swing library from this ready-pose JSON (default: --ready)")
    ap.add_argument("--swing-read", default=None, choices=["model", "oracle"],
                    help="lowcap mode (run 3): swing reading -> an early plan; model = the trained reader on the procedural hitter, oracle = the true launch state")
    ap.add_argument("--read-view", default="stereo_up", choices=["stereo", "stereo_up"], help="the head stereo at the twin's pitch / pitched up 0.18 rad")
    ap.add_argument("--read-weights", default=None)
    ap.add_argument("--read-noise", type=float, default=1.0, help="keypoint noise scale (1 = KeypointNoise defaults)")
    ap.add_argument("--read-t", type=float, nargs=2, default=None, help="the reader's last frame, s relative to contact (default 0 .. 1/30)")
    ap.add_argument("--shape", default=None, choices=["human"], help="lowcap mode (run 3): human-shaped backswing / follow-through (roplay.rally.stroke_shape)")
    ap.add_argument("--shape-travel", type=float, default=2.0, help="the shaped poses' max-joint distance from contact, x the straight stroke's own")
    ap.add_argument("--diag", action="store_true",
                    help="lowcap mode (run 4): arm dynamics vs the URDF limits, braking stop distances, and why each missed ball was missed")
    ap.add_argument("--standoff", type=float, default=None, help="lowcap mode (run 5), twin placement: the base's standoff behind the end line, m (default: the venue's rally_stand, 0.60); 0.764 puts the leaned stance's shoulder where today's upright one is")
    ap.add_argument("--stance", action="store_true", help="lowcap mode (run 5): the player's stance (roplay.rally.natural.stance_posture)")
    ap.add_argument("--prior", action="store_true", help="lowcap mode (run 5): the paddle IK's human posture prior (NaturalKin)")
    ap.add_argument("--waist", type=float, default=None, help="lowcap mode (run 5), TWIN-ONLY: the waist turns with the stroke, rad per m of forward blade travel")
    ap.add_argument("--waist-limit", type=float, default=0.5, help="lowcap mode (run 5): the waist turn's limit, rad either way")
    ap.add_argument("--chain", action="store_true", help="lowcap mode (run 5): kinetic-chain stroke timing (lowcap.CHAIN_LEAD / CHAIN_FOLLOW)")
    ap.add_argument("--mount", type=float, nargs=3, default=None, metavar=("TILT", "TWIST", "OFFSET"),
                    help="lowcap mode (run 6), twin: paddle mount (deg about the pads' normal, deg about the handle, m bend past the TCP); implies --paddle-model body")
    ap.add_argument("--paddle-model", default=None, choices=["site", "body"],
                    help="lowcap mode (run 6): 'body' = the rigid paddle (+ adapter) in the self-body check and its mass on the twin (default with --mount)")
    ap.add_argument("--split-step", default=None, help="lowcap mode (run 6): ready JSON with a split_set (natural_ready.py): glide toward the predicted backswing at the first read")
    ap.add_argument("--split-share", type=float, default=1.0, help="run 6: how far toward the split pose (1 = all the way)")
    ap.add_argument("--prior-iters", type=int, default=None, help="run 6: the IK prior's null-space iterations (run 5: 60; fewer = a weaker pull at contact)")
    ap.add_argument("--reach-margin", type=float, default=None, help="lowcap mode (run 6): reject plans whose paddle corners come within this of the person rule's radius (m from the shoulder)")
    ap.add_argument("--paddle-grip", default=None, choices=["handle", "in_hand", "sleeve", "tube"],
                    help="lowcap mode (run 7), twin: how the fingers hold the paddle (roplay.rally.mount; default today's handle)")
    ap.add_argument("--arm-response", choices=["built", "measured", "fast"], default=None,
                    help="lowcap mode, TWIN ONLY (P1): the arm's response -- built (default), measured (slow fit), fast "
                         "(fitted on the 12-08 stop traces at speed; roplay.rally.arm_dyn.ARM_RESPONSE_FAST_1208)")
    ap.add_argument("--lag-comp", choices=["ff", "lead"], default="ff",
                    help="lowcap mode, TWIN ONLY (P1): ff = the twin's inverse-dynamics feedforward (today); lead = "
                         "the command leads the plan by --lead-s (what the robot can do: RealG2 lookahead)")
    ap.add_argument("--legacy-paddle-step", action="store_true",
                    help="the twin's blade between ticks as before 12-13 (a 2 ms 'at rest' blade every tick, the turn in one chunk): to reproduce older results")
    ap.add_argument("--table-watch", choices=["lag", "window"], default="lag",
                    help="TWIN ONLY (P1 12-12): the in-swing table/net backstop; window = vs the plan's last 0.12 s (lag-compensated)")
    ap.add_argument("--lead-s", type=float, default=0.085, help="--lag-comp lead: the lead (s); the 12-08 fits: 76-100 ms")
    ap.add_argument("--push-ref", type=float, default=None,
                    help="lowcap mode, TWIN ONLY (P1): push grid always includes SCALES x min(cap, this) and scores push "
                         "speed against this (not the cap): a higher cap only adds faster pushes")
    ap.add_argument("--ball-speed-rule", type=float, default=None,
                    help="lowcap mode, TWIN ONLY what-if (P1): the fast-ball rule's threshold, m/s (profile: 6.5)")
    ap.add_argument("--grip-slip", action="store_true", help="lowcap mode (run 7), TWIN ONLY: the paddle turns in the fingers when the grip load "
                    "exceeds the holding torque (roplay.rally.grip_slip; implies --grip-load); the planner is not told")
    ap.add_argument("--grip-mu-t", type=float, default=None, help="run 7, with --grip-slip: the pads' torsional friction length, m (default 0.003)")
    ap.add_argument("--handle", default="profile", choices=["profile", "measured"], help="run 8, with a mount / grip: the paddle's "
                    "handle box -- the profile's (30 x 100 x 24 mm) or the measured real handle (26 x 97.5 x 25 mm, roplay.rally.mount.MEASURED_HANDLE_M)")
    ap.add_argument("--grip-contact", default=None, choices=["pad", "vtip"], help="run 8, with --grip-slip: the fingertips' contact "
                    "('pad' = run 7's flat pads; 'vtip' = the real V tips: line contacts at the tip ends, free play inside the V)")
    ap.add_argument("--grip-slip-from", default=None, choices=["start", "serve"], help="run 8, with --grip-slip: slip from the twin's "
                    "first tick (default, run 7: the walk-up to the ready pose included) or from the first ball (the paddle seated at the ready pose)")
    ap.add_argument("--grip-trace", default=None, help="run 8, with --grip-slip: save each seed's grip load trace here (offline friction sweeps)")
    ap.add_argument("--paddle-out", type=float, default=None, help="pp6, with --mount: the blade centre this far past "
                    "the TCP along the handle, m (default: the profile's paddle_out_m)")
    ap.add_argument("--grip-hold", default=None, choices=["sleeve_now", "bare", "flatcaps", "lipcaps", "lock"],
                    help="pp6 (12-16), with --grip-slip: a hold calibrated to robot 1 (roplay.rally.grip_cal): passive tip "
                         "hinges about x, the pinch axis by this hold's friction / stop (default: run 8's grip_axes)")
    ap.add_argument("--grip-force", type=float, default=None, help="pp6, with --grip-hold: vendor gripper force "
                    "fraction (squeeze = x 30 N; default 0.85, 12-15)")
    ap.add_argument("--grip-squeeze", type=float, default=None, help="pp6, with --grip-hold: squeeze in N (overrides "
                    "--grip-force; e.g. 8 = the crept sleeve, grip_cal.SQUEEZE_CREPT_N)")
    ap.add_argument("--grip-hold-mu", type=float, default=None, help="pp6, with --grip-hold: the pinch axis' friction "
                    "coefficient (default: the hold's)")
    ap.add_argument("--grip-load", action="store_true", help="lowcap mode (run 6): the torque the gripper must hold on the paddle (roplay.rally.grip_load)")
    ap.add_argument("--record", default=None, help="lowcap mode (stroke learning): write every incoming ball's start state, commands and final plan here (roplay.rally.stroke_residual.Recorder)")
    ap.add_argument("--record-horizon", type=int, default=None, help="run 8, with --record: servo ticks kept after each launch (default 190)")
    ap.add_argument("--residual-scope", choices=["all", "accepted", "final"], default=None, help="lowcap (12-14, with --residual): "
                    "the residual on every build try (all, default: 12-08) or only on the strokes the planner itself built "
                    "(accepted: what the GPU trainer learns on; far less planning time)")
    ap.add_argument("--residual", default=None, help="lowcap mode (stroke learning, TWIN ONLY): a residual policy .npz (roplay.rally.stroke_residual), or 7 comma-separated constants")
    ap.add_argument("--natural", action="store_true", help="lowcap mode (run 5): naturalness of the ready pose and every stroke (read-only)")
    ap.add_argument("--pred-log", default=None, help="lowcap mode (run 7, read-only): log the predictor at every plan and the true ball, per seed, into this directory (roplay.rally.pred_probe)")
    ap.add_argument("--unc-weight", type=float, default=None, help="lowcap mode (run 7, twin): penalise contact candidates by the prediction's spread across the face (score per 5 cm of 1-sigma spread)")
    ap.add_argument("--defer-sigma", type=float, default=None, help="lowcap mode (run 7, twin): a first plan whose predicted contact spread across the face is over this (m) waits for more frames ...")
    ap.add_argument("--defer-frames", type=int, default=None, help="lowcap mode (run 7, twin): a first plan from fewer tracker frames than this waits (same --defer-lead rule)")
    ap.add_argument("--defer-lead", type=float, default=None, help="... while its contact is more than this far off (s; default 0.45)")
    ap.add_argument("--replan-m", type=float, default=None, help="lowcap mode (run 7, twin): re-plan when the predicted contact moved this far (m; default 0.025)")
    ap.add_argument("--off-centre", type=float, default=None, help="lowcap mode (P2, twin): meet the ball up to this far (m) off the blade centre in the face plane (default: the centre)")
    ap.add_argument("--waist-limits", choices=["cap", "vendor"], default="cap", help="--waist (12-13): 'vendor' = the waist command under the vendor waist model's speed / acceleration (1.21 rad/s, 2.0 rad/s^2) with its measured 0.15 s lag; 'cap' = run 5's (the arm's cap per tick only)")
    ap.add_argument("--session-dir", default=None, help="lowcap mode (12-13, twin): run each seed from its self-calibrated state, DIR/cal_s<seed>.json (scripts/rally_setup_eval.py --session-dir): the true placement, the believed table, the setup's stance")
    ap.add_argument("--head", choices=["fixed", "lead"], default=None, help="lowcap mode (12-13, twin): the head stereo's field of view at the head's pose per frame (roplay.rally.head_view); 'fixed' = the head held at --head-yaw, 'lead' = the head tracker (leads the ball with the EKF, the head's measured lag and vendor limits). Default: today's eye with no field of view")
    ap.add_argument("--head-yaw", type=float, default=-0.20, help="--head: the head's yaw at the start / fixed (rad, + = left; the 12-13 session's -0.20)")
    ap.add_argument("--head-sync-ms", type=float, default=0.0, help="--head: the camera / joint stamp mismatch (ms) the robot's table-frame ball carries while the head moves (ASSUMED until R0)")
    ap.add_argument("--head-vmax", type=float, default=None, help="--head lead: the head's speed cap (rad/s; default the vendor head's 2.5 under the arm cap; 0.3 = the robot's head rule today)")
    ap.add_argument("--body-lag", choices=["none", "measured"], default=None, help="--head (12-13, a diagnostic): the head / torso command dead times (0.105 / 0.15 s, SimRobot.use_measured_body_response) on or off; default on with 'lead', off with 'fixed'")
    ap.add_argument("--head-lead", type=float, default=None, help="--head lead: how far ahead the head aims at the ball (s; default the head's dead time 0.105 + the eye's latency)")
    ap.add_argument("--correct-partial", type=float, nargs="+", default=None, help="lowcap mode (P2, twin): a late re-aim refused whole (speed / acceleration / gate) is tried again at these shares of the move, largest first, through the same checks (default: all or nothing)")
    ap.add_argument("--replan-near", type=float, default=None, help="lowcap mode (P2, twin): a re-plan ranks options by score + this x the contact pose's joint change from the current plan's (per 0.3 rad; default 0 = by score)")
    ap.add_argument("--off-mode", choices=["fallback", "always"], default=None, help="lowcap mode (P2): off-centre points only where the centre is out of reach (fallback, default) or always tried")
    ap.add_argument("--replan-until", type=float, default=None, help="lowcap mode (run 7, twin): no full re-plan closer to contact than this (s; default 0.15)")
    ap.add_argument("--judge", choices=["clean", "loose"], default="clean", help="run 7: 'clean' (default) = a return must first land on the person's half (return_rate), dead balls end the point; 'loose' = the judge before run 7 (to reproduce older numbers; return_rate_loose is reported either way)")
    ap.add_argument("--points", type=int, default=30, help="block mode: points per seed")
    ap.add_argument("--zones", nargs="+", default=["middle", "forehand", "backhand"], help="block mode: zones called, in turn")
    ap.add_argument("--stand", default="twin_stand", help="block mode: venue stand (rally mode uses rally_stand)")
    ap.add_argument("--dm", default=None, help="DeepMind rallies.json (CC-BY 4.0) for --shots dm")
    ap.add_argument("--fixed-face", action="store_true", help="block mode ablation: never turn the face per ball")
    ap.add_argument("--max-push", type=float, default=0.5, help="block mode: push limit along the face, m/s")
    ap.add_argument("--fast-push", action="store_true", help="block mode (twin flag): push balls over max_safe_ball_speed_ms too")
    ap.add_argument("--no-spin-prior", action="store_true", help="block mode ablation: zero-mean spin prior in the predictor")
    ap.add_argument("--contact", choices=["soft", "published"], default="soft")
    ap.add_argument("--predictor", choices=["ekf", "spin"], default="ekf")
    ap.add_argument("--params", default=None, help="BallParams JSON for the spin predictor")
    ap.add_argument("--lever", type=float, default=None, help="planner push pre-screen, m/s per rad/s (swing.LEVER, default 0.6)")
    ap.add_argument("--max-hits", type=int, default=8)
    ap.add_argument("--plan-latency", type=float, default=None, help="lowcap mode, twin (12-14): the plan budget (s) "
                    "the twin charges in simulated time (default rally_play.PLAN_LATENCY_S 0.05)")
    ap.add_argument("--plan-async", type=float, default=None, help="lowcap mode, twin (12-14): plan beside the loop "
                    "(roplay.rally.plan_async) with this budget (s): every job applied this long after it was asked")
    ap.add_argument("--plan-async-update", type=float, default=None, help="--plan-async: the re-plan / re-aim jobs' "
                    "budget (s) when it differs from the first plan's")
    ap.add_argument("--plan-async-mode", choices=["fixed", "wall"], default="fixed", help="--plan-async: fixed "
                    "(deterministic) or wall (drop a job whose wall time here was over the budget)")
    ap.add_argument("--robot-motion", action="store_true", help="lowcap (12-22, twin): the play stages' command "
                    "smoothing (roplay.rally.fast_mode.MOTION_DEFAULTS: cmdtime + the 30 rad/s^2 acceleration clip; "
                    "ROPLAY_RALLY_CMDTIME / ROPLAY_RALLY_ACC_CLIP override) instead of rally_play's module values")
    ap.add_argument("--person-from-landing", action="store_true", help="lowcap (12-14, twin): in a rally the person "
                    "hits the robot's return from where it is when they meet it (twin.PERSON_HIT_*), not a random spot")
    ap.add_argument("--apex-weight", type=float, default=None, help="lowcap (12-14 coaching): score weight per m/s of the "
                    "ball's vertical speed at contact away from lowcap.APEX_VZ (meet it at / just after its peak)")
    ap.add_argument("--land-x", type=float, default=None, help="lowcap (12-14 coaching): the landing target, m past the net (lowcap.LAND_X 0.75)")
    ap.add_argument("--net-margin", type=float, default=None, help="lowcap (12-14 coaching): clear the net by this much (m; lowcap.NET_MARGIN 0.03)")
    ap.add_argument("--push-weight", type=float, default=None, help="lowcap (12-14 coaching): score weight on the push speed (lowcap.PUSH_WEIGHT 0.2)")
    ap.add_argument("--y-off", type=float, default=None, help="lowcap (12-14, twin placement): the robot's base this far "
                    "left of the table's centre line (m; default the venue stand's y)")
    ap.add_argument("--plan-vsig", type=float, default=None, help="(12-14) the first plan waits for this track velocity sigma (m/s; rally_play.PLAN_VSIG 0.8)")
    ap.add_argument("--plan-after", type=int, default=None, help="(12-14) ... and this many frames (rally_play.PLAN_AFTER 2)")
    ap.add_argument("--min-lead", type=float, default=None, help="lowcap (12-14): shortest stroke start -> contact (s; lowcap.MIN_LEAD_S 0.12)")
    ap.add_argument("--fwd", type=float, nargs=2, default=None, help="lowcap (12-14): the contact window, m in front of the shoulder (lowcap.FWD 0.15 0.62)")
    ap.add_argument("--max-exact", type=int, default=None, help="lowcap (12-14): screened options solved exactly per plan (default 12)")
    ap.add_argument("--max-candidates", type=int, default=None, help="lowcap (12-14): contact candidates per plan (default 14)")
    ap.add_argument("--push-scales", type=int, default=None, help="lowcap (12-14): push speeds in the screen's grid (default 13)")
    ap.add_argument("--jacobian", choices=["fd", "analytic"], default=None, help="lowcap mode (12-14): the planner's "
                    "blade Jacobian (default lowcap.JACOBIAN)")
    ap.add_argument("--link-limit", type=float, default=None, help="lowcap mode, twin (12-14): the robot's link-point "
                    "limit (m/s) as RealG2 enforces it in an operator-only play (profile operator_link_speed_m_s, 1.0); "
                    "default: none (the twin's raised-cap runs drop it)")
    ap.add_argument("--real-eye", choices=["twin", "today", "today_p90", "today_live", "fixed"], default=None,
                    help="lowcap (12-16, twin): the ball pipeline as measured on robot 1 12-15 "
                    "(roplay.rally.twin_real.PRESETS): today = 76 ms per observation, 17.8 %% of pairs dropped; "
                    "today_p90 = 92 ms; today_live = today + 83 %% of flights unseen (5 of ~30 tracked live); fixed = "
                    "after pp6-sensing / pp6-compute: 54 ms, 16 %% of in-flight frames missed, 19 %% of flights unseen")
    ap.add_argument("--eye-noise", choices=["real_1216"], default=None, help="(12-16, twin) the eye's scatter as "
                    "measured on the 12-16 replays (twin_real.EYE_NOISES; over --eye)")
    ap.add_argument("--eye-latency", type=float, default=None, help="(12-16, twin) camera stamp -> observation (s), over the preset")
    ap.add_argument("--frame-drop", type=float, default=None, help="(12-16, twin) share of frames dropped, over the preset")
    ap.add_argument("--flight-miss", type=float, default=None, help="(12-16, twin) share of flights never seen, over the preset")
    ap.add_argument("--head-lens", choices=["assumed", "vendor"], default="assumed", help="--head (12-16): the view's "
                    "lens: the twin's assumed fx 1100 or the vendor's figure fx 1014 (twin_real.LENS_FX_VENDOR)")
    ap.add_argument("--place-err", type=float, nargs=2, default=None, metavar=("M", "DEG"), help="lowcap (12-16, "
                    "twin): the robot truly stands this far / turned this much off its spot (12-15 setup: 0.028 2.2), "
                    "a random direction per seed")
    ap.add_argument("--belief-err", type=float, nargs=2, default=None, metavar=("M", "DEG"), help="lowcap (12-16, "
                    "twin): the table the robot believes in is off the true one by this (12-15 table fits: 0.012 1.0)")
    ap.add_argument("--opponent", choices=["pose"], default=None, help="lowcap (12-18, twin): the opponent with a body "
                    "(roplay.rally.opponent): direction / depth / speed intents its pose shows before the hit, sometimes "
                    "disguised; with ROPLAY_RALLY_ANTICIPATE=1 the robot reads it (roplay.rally.anticipate). Implies "
                    "--shot-class")
    ap.add_argument("--opp-disguise", type=float, default=None, help="--opponent pose: share of disguised strokes (0.15)")
    ap.add_argument("--opp-earlier", type=float, default=None, help="--opponent pose: every body cue legible this much "
                    "earlier (s; CueParams.earlier)")
    ap.add_argument("--opp-wide", type=float, default=None, help="--opponent pose: a sided stroke's target y off the middle (m; 0.35)")
    ap.add_argument("--opp-speeds", type=float, nargs=3, default=None, metavar=("PUSH", "DRIVE", "SMASH"),
                    help="--opponent pose: the speed mix (0.45 0.40 0.15)")
    ap.add_argument("--shot-class", action="store_true", help="lowcap (12-18): each ball's difficulty class "
                    "(roplay.rally.shot_class) in the rows and the summary's by_class")
    ap.add_argument("--workers", type=int, default=3, help="processes (the Mac is shared: <= 3)")
    ap.add_argument("--out", default="out/ping_pong/rally_eval.json")
    a = vars(ap.parse_args())
    if a["mode"] == "lowcap":
        return main_lowcap(a)
    if a["mode"] == "block":
        if a["predictor"] == "ekf" and "--predictor" not in __import__("sys").argv:
            a["predictor"] = "spin"  # the block's face / push come from the spin-aware contact model
        return main_block(a)
    from roplay.rally.metrics import breakdown

    t0 = time.time()
    with mp.Pool(min(a["workers"], 3, len(a["seeds"]))) as pool:
        res = pool.map(one_seed, [(s, a) for s in a["seeds"]])
    rallies = [r for s in res for r in s["rallies"]]
    balls = [b for s in res for b in s["balls"]]
    returns = sum(r["returns"] for r in rallies)
    n_balls = returns + len(rallies)
    summary = {"balls": n_balls, "returns": returns, "return_rate": round(returns / max(1, n_balls), 3),
               "longest_rally": max(r["returns"] for r in rallies),
               "ends": dict(Counter(r["outcome"] for r in rallies)),
               "per_ball": breakdown(balls), "faults": [f for s in res for f in s["faults"]],
               "min_table_clear_m": round(min(s["min_table_clear_m"] for s in res), 3), "wall_s": round(time.time() - t0, 1)}
    if any(s.get("route_stats") for s in res):  # run 6
        summary["route_stats"] = dict(sum((Counter(s["route_stats"]) for s in res if s.get("route_stats")), Counter()))
    if any(s.get("split_stats") for s in res):
        summary["split_step"] = dict(sum((Counter(s["split_stats"]) for s in res if s.get("split_stats")), Counter()))
    if res[0].get("mount"):  # run 6
        summary["mount"] = res[0]["mount"]
    if any(s.get("grip_load") for s in res):
        from roplay.rally.grip_load import GripLoadLog

        summary["grip_load"] = GripLoadLog.merge([s["grip_load"] for s in res if s.get("grip_load")])
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps({"args": a, "summary": summary, "seeds": res}, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_ball"}))
    for dim, bins in summary["per_ball"].items():
        print(" ", dim, bins)


if __name__ == "__main__":
    main()
