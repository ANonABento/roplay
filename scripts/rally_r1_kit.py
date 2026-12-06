"""Stage R1 measurement kit (robot day, at the profile's 0.3 rad/s): table bounce, paddle rubber, the eyes'
noise / latency, the arm's lag and push. One page: docs/research/ping_pong_r1_protocol.md. Runs ON the Thor
(voice env, like scripts/play_rally_robot.py, whose rig / gate / person watch / pass-line plumbing it reuses);
every step also dry-runs on the twin (--twin: rendered stereo, the simulated arm, the published contact
model -- the fits must recover its known numbers) and re-fits a saved run with no robot (--replay RUN_DIR).

    python scripts/rally_r1_kit.py eyes                 # no motion: a ball on a stand at 1-4 m, then carried slowly
    python scripts/rally_r1_kit.py table                # no motion: ~20 hand tosses bouncing once on the robot's half
    python scripts/rally_r1_kit.py rubber --zone middle # paddle set at the zone (0.3 rad/s glide), held; balls tossed at its face
    python scripts/rally_r1_kit.py arm --ball-on-blade  # short pushes / sweeps at <= 0.28 rad/s through the rally's checks
    python scripts/rally_r1_kit.py table --replay $ROPLAY_DATA/ping_pong/<run>   # re-fit a saved run (Mac or Thor)

Output: $ROPLAY_DATA/ping_pong/<time>_r1_<step>/summary.json (pass lines + the fit), the recording (stereo
JPEG pairs, arm log), and for table / rubber a BallParams JSON (`ball_params_<step>.json`); passing runs
also merge their fields into $ROPLAY_DATA/ping_pong/ball_params_r1.json, the file the predictor / block game
load (BallParams.load). Exit 0 only if every pass line passed. "targets" in the summary (e.g. push timing
+-20 ms) are measurements against what the twin plans with: reported, not gating.

Motion (rubber, arm) needs a console page open and START; the arm moves only through the rally's Robot
interface (RealG2: motion gate, 0.3 rad/s Servo cap, watchdog), every pose / plan cleared by the rally's
gate (route + glide, swing.check_plan), the person watch and stop words live, the profile never edited.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless twin rendering

import numpy as np  # noqa: E402

import play_rally_robot as prr  # noqa: E402

STEP_PASS = {
    # table
    "table_bounces": 15,             # bounces fitted (of ~20 tosses)
    "table_fit_rms_mm": 12.0,        # median flight-fit residual (in / out of the bounce)
    "table_e_resid": 0.05,           # scatter of the measured e about the fitted line
    "table_vn_spread": 1.0,          # m/s of normal speed spanned (else the slope can't be fitted)
    "table_e_2p45": (0.80, 0.96),    # e at 2.45 m/s (ITTF drop 30.5 cm -> ~23-26 cm: e ~0.87-0.92)
    "table_mu": (0.08, 0.50),
    # rubber
    "rubber_impacts": 12,            # impacts on the blade
    "rubber_e_resid": 0.05,
    "rubber_vt_resid": 0.40,         # m/s, tangential velocity after the impact, fit vs measured
    "rubber_e_3": (0.60, 0.95),      # e at 3 m/s (Sony 2026: 0.82; slower rubbers lower)
    "rubber_et0": (0.05, 0.98),      # inside the grid (not stuck at an end)
    "rubber_et0_sd": 0.12,
    "rubber_slip_max": 1.0,          # m/s: some impacts must slide across the face (or the grip isn't seen)
    "rubber_face_offset_mm": 15.0,   # where the fitted paths meet vs the modelled face (paddle model / mount)
    # eyes
    "eyes_found_frac": 0.90,         # of frames, each hold <= 3.5 m
    "eyes_noise_ratio": 2.0,         # measured 3-D scatter / the twin's assumption, per range bin
    "eyes_min_range": 1.2, "eyes_max_range": 3.0,
    "eyes_track_ms_p90": 25.0,       # tracker per pair on the Thor
    "eyes_transport_p90_s": 0.05,    # stamp -> the pair in hand (when the stamps are wall clock)
    # arm
    "arm_moves": 6,                  # pushes / sweeps completed
    "arm_lag_rms": 0.05,             # rad/s left after aligning command and motion (a usable lag fit)
    "arm_cam_resid_mm": 15.0,        # ball on the blade: sightings vs the blade from the joints, after the fit
}
# braking (12-06): a stop word mid-sweep -> the rally's smooth stop (BLOCK_LIM: 0.28 rad/s, 25 rad/s2 -> ~11 ms
# commanded); the measured arm adds its lag and settling. blade_mm: the stop must fit in swing.FAST_MARGIN
# (5 cm), the margin every swing plan clears beyond the gate's limits; stop_ms: still (every joint under
# still_rad_s) within 0.5 s. The twin (12-06): 340 ms, 44 mm, measured decel 3.6 rad/s2 (its soft joint
# controller, 55 ms lag) -- the robot's numbers replace these assumptions
P_BRAKE = {"still_rad_s": 0.02, "stop_ms": 500.0, "blade_mm": 50.0}
TARGETS = {"push_timing_ms": 20.0, "push_speed_rel": 0.25, "push_lp_share": 0.75, "sweep_share": 0.75}
TWIN_TOL = {"table_e": 0.035, "table_mu": 0.08, "rubber_e": 0.04, "rubber_et0": 0.12, "lag_ms": 8.0, "cam_ms": 6.0}


def _in(v, lo_hi) -> bool:
    return v is not None and lo_hi[0] <= v <= lo_hi[1]


def jdump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# --- eyes: shared set-up / replay ------------------------------------------------------------------------
def make_tracker(stereo_rig, T_head, detector: str):
    """The tracker the rally uses: "colour" (the colour blobs, default) or "net" (the learned eye,
    roplay.rally.ball_net, with the stereo refinement; "net:<weights.pt>" for other weights)."""
    from roplay.rally.stereo import StereoTracker

    if detector == "colour":
        return StereoTracker(stereo_rig, T_head)
    if detector.startswith("robust"):  # 12-06: the net + full-res far crops where it pairs nothing; "robust+still":
        from roplay.rally.ball_eye import RobustBallDetector  # + the colour blobs (still balls: the eye holds)
        from roplay.rally.ball_net import NetBallDetector

        w = detector.split(":", 1)[1] if ":" in detector else None
        colour = "fallback" if detector.split(":", 1)[0] == "robust+still" else None
        return StereoTracker(stereo_rig, T_head, detector=RobustBallDetector(NetBallDetector(w or None), colour=colour), refine=True)
    if detector == "net" or detector.startswith("net:"):
        from roplay.rally.ball_net import NetBallDetector

        w = detector.split(":", 1)[1] if ":" in detector else None
        th = None
        if w and "@" in w:  # net:<weights>@<threshold>
            w, th = w.rsplit("@", 1)
        kw = {"thresh": float(th)} if th else {}
        return StereoTracker(stereo_rig, T_head, detector=NetBallDetector(w or None, **kw), refine=True)
    raise ValueError(f"unknown detector {detector!r} (colour, net, net:<weights>, robust, robust:<weights>)")


def setup_eyes(rig, d: Path, detector: str = "colour"):
    """Table pose (head depth), stereo calibration, the tracker recording into d/stereo. Returns
    (table, tracker, source, lines)."""
    from roplay.rally.robot_rig import calibrate_table, head_pose_table

    calib = prr.latest_calib(rig)
    jdump(d / "stereo_calib.json", calib)
    fit, fits = calibrate_table(rig.sensors, wait=rig.wait)
    lines = prr.table_lines(fit, fits)
    if fit is None:
        return None, None, None, lines
    prr.save_table(d, fit, rig.sensors.joints())
    tracker, src = rig.stereo(fit.table, calib, record_dir=d / "stereo")
    if detector != "colour":
        T = prr.tracker_of(tracker)
        new = make_tracker(T.rig, head_pose_table(rig.sensors.joints(), fit.table), detector)
        if hasattr(tracker, "tracker"):
            tracker.tracker = new  # the twin's RenderedStereo
        else:
            src.tracker = new
        tracker = tracker if hasattr(tracker, "tracker") else new
    return fit.table, tracker, src, lines


def replay_run(run: Path, detector: str = "colour"):
    """A saved run's stereo through the tracker again: (seen, tracker, table, joints)."""
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.stereo import StereoRig
    from roplay.rally.stereo_robot import replay

    calib = json.loads((run / "stereo_calib.json").read_text()) if (run / "stereo_calib.json").exists() else \
        json.loads(sorted(run.parent.glob("*_check/stereo_calib.json"))[-1].read_text())
    tb = json.loads((run / "table.json").read_text())
    table = TableFrame(np.array(tb["R"]), np.array(tb["t"]))
    joints = json.loads((run / "joints.json").read_text())
    tr = make_tracker(StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"]), head_pose_table(joints, table), detector)
    replay(str(run / "stereo"), tr)
    return tr.seen, tr, table, joints


def twin_ball_holder(eyes, scene, pos_fn, img_noise: float = 0.0, seed: int = 0) -> None:
    """Twin: before each rendered pair the scene's ball is put at pos_fn(capture time) (None: leave it),
    still -- a ball on a stand / carried / fixed on the blade; img_noise: sensor noise (DN) added to the
    rendered images (a still ball in a noiseless render would show no scatter at all)."""
    orig = eyes.renderer.render
    rng = np.random.default_rng(seed)
    tile = None
    if img_noise > 0:
        w, h = eyes.rig.left.size
        tile = np.clip(rng.normal(0, img_noise, (h + 64, w + 64, 3)), -127, 127).astype(np.int16)

    def render(px=None):
        p = pos_fn(eyes.next_capture)
        if p is not None:
            scene.d.qpos[scene._jq:scene._jq + 3] = p
            scene.d.qvel[scene._jv:scene._jv + 6] = 0.0
        imgs = orig(px)
        if tile is not None:
            out = []
            for im in imgs:
                y, x = rng.integers(0, 64, 2)
                n = tile[y:y + im.shape[0], x:x + im.shape[1]]
                out.append(np.clip(im.astype(np.int16) + n, 0, 255).astype(np.uint8))
            imgs = out
        return imgs

    eyes.renderer.render = render


def refit_dir(run: Path) -> Path:
    """Where a --replay writes (the run's own summary.json stays as recorded)."""
    d = run / time.strftime("refit_%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d


def merge_params(fields: dict, d: Path) -> Path:
    """Fields into $ROPLAY_DATA/ping_pong/ball_params_r1.json (published defaults where nothing was measured)."""
    from roplay.rally.ball_physics import BallParams

    dst = prr.DATA / "ping_pong" / "ball_params_r1.json"
    prm = BallParams.load(dst) if dst.exists() else BallParams()
    prm = prm.replace(**fields)
    prm.save(dst)
    prm.save(d / "ball_params_r1_after.json")
    return dst


def to_ready(rally, a, clear: dict, extra: dict) -> bool:
    """Glide to the ready pose (0.3 rad/s, the gate on the route), then restart the measured-clearance
    record: the kit's lines are about its own motion. The way in (from the tuck, stage 1b's route) is
    reported apart (`route_in_clearance`) and gated at the runbook's 14 cm (`route_in_line`; 12-06: it
    was 4.6 cm before routine.route kept ROUTE_CLEAR_M from the table)."""
    import roplay.rally.rally_play as rp

    path, bad = rally.route(rp.ready_pose(rally), "middle")
    if path is None:
        extra["ready_refused"] = bad.detail
        return False
    if prr.ask(f"GLIDE the paddle to READY at {rally.vel} rad/s", a.yes) == "q":
        raise KeyboardInterrupt
    rally.glide(path)
    extra["route_in_clearance"] = {"min_table_clear_m": clear["table"], "min_table_distance_m": round(clear["near"], 3),
                                   "ticks": clear["n"]}
    clear.update(table=float("inf"), near=float("inf"), net=float("inf"), n=0)
    return True


def route_in_line(extra: dict) -> dict:
    r = extra.get("route_in_clearance")
    if not r:
        return {}
    return {"route_in_clearance": prr.route_line(float(r["min_table_distance_m"]), int(r["ticks"]))}


def watch_wait(rig, sense, secs: float) -> None:
    """Let time pass with the arm held; on the twin the person watch is fed meanwhile (on the robot its
    own thread does that), so a later glide doesn't read a silent watch (= a stop)."""
    t_end = rig.now() + secs
    while rig.now() < t_end - 1e-9:
        rig.wait(min(0.1, t_end - rig.now()))
        if rig.twin_mode and sense is not None:
            sense.step()


def ask_record(rig, secs: float, msg: str, yes: bool, progress=None, sense=None) -> bool:
    if prr.ask(msg, yes) == "q":
        return False
    t_end = rig.now() + secs
    next_note = rig.now() + 10.0
    while rig.now() < t_end:
        watch_wait(rig, sense, 0.1)
        if progress and rig.now() >= next_note:
            print(f"    {progress()}", flush=True)
            next_note += 10.0
    return True


# --- 1: table bounce -------------------------------------------------------------------------------------
def table_fit_lines(rep: dict, twin: bool) -> dict:
    from roplay.rally.ball_physics import BallParams

    P = STEP_PASS
    L = {}
    if not rep:
        return {"table_bounces": prr.line(0, f">= {P['table_bounces']}", False)}
    e245 = rep["table_e0"] - rep["table_e_slope"] * 2.45
    L["table_bounces"] = prr.line(rep["events"], f">= {P['table_bounces']} bounces fitted", rep["events"] >= P["table_bounces"])
    L["table_fit_rms"] = prr.line(f"{rep['flight_fit_rms_mm_median']} mm", f"<= {P['table_fit_rms_mm']} mm (flights either side)",
                                  (rep["flight_fit_rms_mm_median"] or 99) <= P["table_fit_rms_mm"])
    L["table_e_scatter"] = prr.line(rep["e_resid_std"], f"<= {P['table_e_resid']}", rep["e_resid_std"] <= P["table_e_resid"])
    spread = rep["vn_range"][1] - rep["vn_range"][0]
    how = (f"slope {rep['table_e_slope']} fitted (sd {rep['slope_sd']})" if rep["slope_fitted"] else
           f"slope kept at {rep['table_e_slope']}" + (f" (fit sd {rep['slope_sd']} too big)" if rep.get("slope_sd") else ""))
    L["table_vn_spread"] = prr.line(f"{rep['vn_range']} m/s; {how}", f">= {P['table_vn_spread']} m/s of normal speed spanned",
                                    spread >= P["table_vn_spread"])
    L["table_e_at_2.45"] = prr.line(round(e245, 3), f"{P['table_e_2p45']} (ITTF drop)", _in(e245, P["table_e_2p45"]))
    L["table_mu"] = prr.line(rep["table_mu"], f"{P['table_mu']}", _in(rep["table_mu"], P["table_mu"]))
    if twin:
        t = BallParams()
        te = t.table_e0 - t.table_e_slope * 2.45
        L["twin_recovered"] = prr.line(f"e(2.45) {e245:.3f} vs {te:.3f}, mu {rep['table_mu']} vs {t.table_mu}",
                                       f"within {TWIN_TOL['table_e']} / {TWIN_TOL['table_mu']} of the twin's table",
                                       abs(e245 - te) <= TWIN_TOL["table_e"] and abs(rep["table_mu"] - t.table_mu) <= TWIN_TOL["table_mu"])
    return L


def ittf_drop(prm) -> float:
    """Rebound height (cm) of a ball dropped from 30.5 cm onto the fitted table (ITTF law 2.1.3: ~23 cm)."""
    from roplay.rally import ball_physics as bp

    ts, ps, vs, ws, b = bp.fly([0.0, 0.0, 0.305 + prm.radius], [0, 0, 0], [0, 0, 0], 1.0, prm, dt=0.0005, max_bounces=1)
    P, V = ps[-1], vs[-1]
    return round(100 * (P[2] - prm.radius + V[2] ** 2 / (2 * bp.G)), 1)


def cmd_table(a) -> int:
    from roplay.rally import ball_physics as bp
    from roplay.rally.ball_calib import calibrate_table, split_tracks
    from roplay.rally.r1_kit import aim_ball, spin_vec, toss_plan

    start = bp.BallParams.load(a.params) if a.params else bp.BallParams()
    twin = a.twin
    if a.replay:
        run = Path(a.replay)
        seen, *_ = replay_run(run, a.detector)
        twin = json.loads((run / "meta.json").read_text()).get("twin", False) if (run / "meta.json").exists() else False
        d, lines = refit_dir(run), {}
    else:
        d = prr.out_dir("r1_table")
        rig = prr.Rig(a.twin, arm=False, contact="published")
        table, tracker, src, lines = setup_eyes(rig, d, a.detector)
        if table is None:
            return prr.report(d, lines, {})
        jdump(d / "meta.json", {"twin": a.twin, "step": "table"})
        src.start()
        T = prr.tracker_of(tracker)
        if a.twin:
            tw = rig.tw
            tw.serve = False
            rng = np.random.default_rng(a.seed)
            for k in range(a.tosses):
                st, tgt, Tf, kind = toss_plan(rng, ("flat", "top", "back")[k % 3])
                w = None
                for _ in range(2):  # spin depends on the direction; aim with it
                    v = aim_ball(st, tgt, Tf, w, start)
                    w = spin_vec(kind, v, rng.uniform(40, 120))
                tw.scene.park_ball()
                rig.wait(0.4)
                tw.scene.launch(st, aim_ball(st, tgt, Tf, w, start), w)
                rig.wait(1.3)
        else:
            ask_record(rig, a.secs, "TABLE BOUNCE: from the side of the table or beyond the net, toss ~20 balls so each bounces "
                       "ONCE on the robot's half, 0.5-1.2 m in front of its end line (flat, and some with top / back spin; "
                       "some high, some low: different bounce speeds). Stay > 1.5 m from the robot's arm.", a.yes,
                       progress=lambda: f"{len(split_tracks(T.seen))} flights so far")
        src.stop()
        seen = T.seen
    tracks = split_tracks(seen)
    prm, rep = calibrate_table(tracks, start=start)
    lines.update(table_fit_lines(rep, twin))
    extra = {"fit": rep, "flights": len(tracks), "ittf_drop_rebound_cm": ittf_drop(prm) if rep else None,
             "published": {f: getattr(bp.BallParams(), f) for f in ("table_e0", "table_e_slope", "table_mu")}}
    if rep:
        prm.save(d / "ball_params_table.json")
        if all(v["ok"] for v in lines.values()) and not a.replay:
            extra["merged_into"] = str(merge_params({k: rep[k] for k in ("table_e0", "table_e_slope", "table_mu")}, d))
    return prr.report(d, lines, extra)


# --- 2: paddle rubber ----------------------------------------------------------------------------------
def blade_pose(rally, q) -> tuple:
    pos, R = rally.kin.fk(q)
    return rally.table.to_table(pos), rally.table.rot_to_table(R)


def rubber_fit_lines(rep: dict, twin: bool) -> dict:
    from roplay.rally.ball_physics import BallParams

    P = STEP_PASS
    if not rep:
        return {"rubber_impacts": prr.line(0, f">= {P['rubber_impacts']} on the blade", False)}
    e3 = rep["paddle_e0"] - rep["paddle_e_slope"] * 3.0
    L = {"rubber_impacts": prr.line(f"{rep['events']} used (of {rep['events_total']} impacts; {rep['inconsistent']} inconsistent)",
                                    f">= {P['rubber_impacts']} on the blade",
                                    rep["events"] >= P["rubber_impacts"]),
         "rubber_e_scatter": prr.line(rep["e_resid_std"], f"<= {P['rubber_e_resid']}", rep["e_resid_std"] <= P["rubber_e_resid"]),
         "rubber_vt_resid": prr.line(f"{rep['vt_resid_rms_ms']} m/s", f"<= {P['rubber_vt_resid']} m/s",
                                     rep["vt_resid_rms_ms"] <= P["rubber_vt_resid"]),
         "rubber_e_at_3": prr.line(round(e3, 3), f"{P['rubber_e_3']}", _in(e3, P["rubber_e_3"])),
         "rubber_grip": prr.line(f"e_t0 {rep['paddle_et0']} +- {rep['et0_sd']}", f"in {P['rubber_et0']}, sd <= {P['rubber_et0_sd']}",
                                 _in(rep["paddle_et0"], P["rubber_et0"]) and (rep["et0_sd"] or 9) <= P["rubber_et0_sd"]),
         "rubber_slip_seen": prr.line(f"{rep['slip_range']} m/s", f"max >= {P['rubber_slip_max']} (angled tosses)",
                                      rep["slip_range"][1] >= P["rubber_slip_max"]),
         "rubber_face_model": prr.line(f"{rep['face_offset_mm_median']} mm", f"|.| <= {P['rubber_face_offset_mm']} mm (paths meet on the modelled face)",
                                       abs(rep["face_offset_mm_median"]) <= P["rubber_face_offset_mm"])}
    if twin:
        t = BallParams()
        te = t.paddle_e0 - t.paddle_e_slope * 3.0
        L["twin_recovered"] = prr.line(f"e(3) {e3:.3f} vs {te:.3f}, e_t0 {rep['paddle_et0']} vs {t.paddle_et0}",
                                       f"within {TWIN_TOL['rubber_e']} / {TWIN_TOL['rubber_et0']}",
                                       abs(e3 - te) <= TWIN_TOL["rubber_e"] and abs(rep["paddle_et0"] - t.paddle_et0) <= TWIN_TOL["rubber_et0"])
    return L


def cmd_rubber(a) -> int:
    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.ball_calib import fit_rubber, split_tracks, surface_events
    from roplay.rally.config import load_rally
    from roplay.rally.r1_kit import rubber_tosses
    from roplay.robot.interface import Interrupted

    prm = bp.BallParams.load(a.params) if a.params else bp.BallParams()
    cfg = load_rally()
    box = cfg.paddle_blade_box_m
    twin = a.twin
    extra = {}
    if a.replay:
        run = Path(a.replay)
        seen, *_ = replay_run(run, a.detector)
        meta = json.loads((run / "meta.json").read_text())
        c, R, twin = np.array(meta["blade_centre"]), np.array(meta["blade_R"]), meta.get("twin", False)
        d, lines = refit_dir(run), {}
    else:
        d, rig, rally, ws, src, lines, clear = prr.build_motion_rig(a, "r1_rubber", with_ball=True, contact="published")
        if rally is None:
            return prr.report(d, lines, {})
        watch, sense = ws
        jdump(d / "stereo_calib.json", prr.latest_calib(rig))
        if not rig.twin_mode:
            prr.stdin().rally = rally
        T = prr.tracker_of(rally.tracker)
        src.start()
        c = R = None
        try:
            if not to_ready(rally, a, clear, extra):  # ready first, then the zone (as stage 1b)
                lines["ready_pose"] = prr.line(extra.get("ready_refused"), "the ready pose cleared by the gate", False)
                raise RuntimeError("no ready pose")
            q_t = rally.zone_q(a.zone)
            legs, bad = rally.route(q_t, a.zone) if q_t is not None else (None, None)
            if legs is None:
                lines["zone_pose"] = prr.line(bad.detail if bad else "no IK", "the zone pose reachable and cleared by the gate", False)
                raise RuntimeError("no zone pose")
            if prr.ask(f"GLIDE the paddle to the {a.zone} zone at {rally.vel} rad/s; it then HOLDS still", a.yes) == "q":
                raise KeyboardInterrupt
            rally.glide(legs)
            rally.robot.end_servo()  # holds where it is (RealG2 / SimRobot hold the last target)
            watch_wait(rig, sense, 0.5)
            q = dict(zip(rally.names, rig.arm.joint_positions(rally.names)))  # measured
            c, R = blade_pose(rally, q)
            jdump(d / "meta.json", {"twin": rig.twin_mode, "step": "rubber", "zone": a.zone, "q": q,
                                    "blade_centre": c, "blade_R": R, "blade_box_m": box})
            print(f"  blade centre {np.round(c, 3).tolist()} (table frame), face normal {np.round(R[:, 2], 2).tolist()}")
            if rig.twin_mode:
                tw = rig.tw
                tw.serve = False
                tw.scene.hold_paddle()
                rng = np.random.default_rng(a.seed)
                for start, v, w in rubber_tosses(rng, c, R[:, 2], R, a.tosses, prm):
                    tw.scene.park_ball()  # out of view a moment: one toss = one track, as by hand
                    watch_wait(rig, sense, 0.4)
                    tw.scene.launch(start, v, w)
                    watch_wait(rig, sense, 1.0)
            else:
                ask_record(rig, a.secs, "RUBBER: the paddle holds still. From >= 1.5 m from the robot's shoulder (across the "
                           "table / beside it), toss ~20 balls gently AT THE FACE: some straight on, some from 30-45 deg to the "
                           "side or above (they must slide across the face), 1.5-4 m/s. Let each one fly off untouched.", a.yes,
                           progress=lambda: f"{len(split_tracks(T.seen, split_reversal=False))} flights so far", sense=sense)
            if prr.ask("back to READY (0.3 rad/s glide)", a.yes) != "q":
                path, refusal = rally.route(rp.ready_pose(rally), "middle")
                if path is not None:
                    rally.glide(path)
                    rally.robot.end_servo()
        except (KeyboardInterrupt, RuntimeError) as e:
            print(f"  ended: {e}")
        except Interrupted as e:
            print(f"  stopped (held): {e}")
            lines["stopped"] = prr.line(str(e), "no stop needed", False)
        finally:
            sense.stop()
            src.stop()
        lines.update(prr.clearance_lines(clear))
        lines.update(route_in_line(extra))
        lines["robot_receipt"] = prr.receipt_line(rig)
        seen = T.seen
        if c is None:
            return prr.report(d, lines, {})
    tracks = split_tracks(seen, split_reversal=False)
    rejects: dict = {}
    ev = surface_events(tracks, c, R, prm, half_t=box[2] / 2, blade_half=(box[0] / 2, box[1] / 2), rejects=rejects,
                        near_m=a.near_m)
    rep = fit_rubber(ev, prm)
    extra["rejected_tracks"] = rejects
    lines.update(rubber_fit_lines(rep, twin))
    extra.update({"fit": rep, "flights": len(tracks), "impacts": [{k: e[k] for k in ("vn", "e", "slip", "on_blade", "local_mm",
                                                                                      "face_offset")} for e in ev],
                  "published": {f: getattr(bp.BallParams(), f) for f in ("paddle_e0", "paddle_e_slope", "paddle_et0")}})
    if rep:
        prm.replace(paddle_e0=rep["paddle_e0"], paddle_e_slope=rep["paddle_e_slope"], paddle_et0=rep["paddle_et0"]).save(
            d / "ball_params_rubber.json")
        if all(v["ok"] for v in lines.values()) and not a.replay:
            extra["merged_into"] = str(merge_params({k: rep[k] for k in ("paddle_e0", "paddle_e_slope", "paddle_et0")}, d))
    return prr.report(d, lines, extra)


# --- 3: eyes: noise vs range, detection, latency --------------------------------------------------------
def eyes_lines(holds, bins, proc_ms, transport) -> dict:
    P = STEP_PASS
    L = {}
    near = [h for h in holds if h.get("range_m", 9) <= 3.5]
    bad = [h["hold"] for h in near if h["found_frac"] < P["eyes_found_frac"]]
    lost = [h["hold"] for h in holds if "range_m" not in h]
    L["eyes_found"] = prr.line(f"{len(near) - len(bad)}/{len(near)} holds <= 3.5 m" + (f"; not seen: {lost}" if lost else ""),
                               f">= {P['eyes_found_frac']:.0%} of frames in every hold <= 3.5 m", near and not bad)
    rs = [h["range_m"] for h in holds if "range_m" in h]
    L["eyes_ranges"] = prr.line(f"{min(rs):.2f}-{max(rs):.2f} m" if rs else "none",
                                f"<= {P['eyes_min_range']} to >= {P['eyes_max_range']} m covered",
                                bool(rs) and min(rs) <= P["eyes_min_range"] and max(rs) >= P["eyes_max_range"])
    for k, b in bins.items():
        L[f"eyes_noise {k}"] = prr.line(f"{b['sigma3d_mm']} mm (twin {b['twin_sigma3d_mm']}, x{b['ratio_to_twin']})",
                                        f"<= {P['eyes_noise_ratio']}x the twin's", b["ratio_to_twin"] <= P["eyes_noise_ratio"])
    ms = float(np.percentile(proc_ms, 90)) if len(proc_ms) else float("inf")
    L["eyes_track_ms_p90"] = prr.line(round(ms, 1), f"<= {P['eyes_track_ms_p90']}", ms <= P["eyes_track_ms_p90"])
    if transport is not None:
        L["eyes_transport_p90"] = prr.line(f"{transport['p90_s']} s ({transport['clock']})", f"<= {P['eyes_transport_p90_s']} s",
                                           transport["p90_s"] <= P["eyes_transport_p90_s"])
    return L


def transport_latency(run: Path):
    """Stamp -> pair in hand (GdkStereoSource writes the read time): meaningful when the stamps are wall clock."""
    idx = [json.loads(x) for x in (run / "stereo" / "index.jsonl").read_text().splitlines() if x.strip()]
    dl = np.array([r["read"] - r["stamp"] for r in idx if "read" in r])
    if len(dl) == 0:
        return None
    return {"median_s": round(float(np.median(dl)), 4), "p90_s": round(float(np.percentile(dl, 90)), 4),
            "lr_skew_ms_p90": round(float(np.percentile([abs(r["ns_l"] - r["ns_r"]) * 1e-6 for r in idx if "ns_l" in r], 90)), 2),
            "clock": "stamps read as wall clock: true transport" if dl.min() > 0 else "stamps shifted by the transport floor: a lower bound"}


def cmd_eyes(a) -> int:
    from roplay.rally.r1_kit import noise_by_bin, static_noise

    ranges = a.ranges
    if a.replay:
        run = Path(a.replay)
        seen, tr, _, _ = replay_run(run, a.detector)
        meta = json.loads((run / "meta.json").read_text())
        holds_t, move_t = [tuple(h) for h in meta["holds"]], meta.get("move")
        head, proc = tr.T_cam_table[:3, 3], tr.proc_ms
        d, lines = refit_dir(run), {}
    else:
        d = prr.out_dir("r1_eyes")
        rig = prr.Rig(a.twin, arm=False)
        table, tracker, src, lines = setup_eyes(rig, d, a.detector)
        if table is None:
            return prr.report(d, lines, {})
        T = prr.tracker_of(tracker)
        head = T.T_cam_table[:3, 3]
        holds_t, move_t = [], None
        holder = {"p": None}
        if a.twin:
            rig.tw.serve = False
            far = np.array([1.6, 0.3, 0.12])
            u = (far - head) / np.linalg.norm(far - head)
            twin_ball_holder(tracker, rig.tw.scene, lambda t: holder["p"](t) if holder["p"] else None, img_noise=a.twin_img_noise,
                             seed=a.seed)
        src.start()
        for k, r in enumerate(ranges):
            if a.twin:
                p = head + r * u + np.array([0.0, 0.25 * np.sin(1.7 * k), 0.0])
                holder["p"] = lambda t, p=p: p
            if prr.ask(f"HOLD {k + 1}/{len(ranges)}: the ball on its stand ~{r:.1f} m from the robot's head (in front, over or "
                       f"beyond the table), everyone out of the camera's view; recording {a.hold_secs:.0f} s", a.yes) == "q":
                break
            t0 = rig.now()
            rig.wait(a.hold_secs)
            holds_t.append((t0, rig.now(), f"{r:.1f} m"))
        if prr.ask(f"MOVE: carry the ball slowly (~0.3 m/s) from ~1 m out to ~4 m and back, held up in the camera's view "
                   f"({a.move_secs:.0f} s)", a.yes) != "q":
            t0 = rig.now()
            if a.twin:
                holder["p"] = lambda t: head + (1.0 + 3.0 * min(1.0, max(0.0, (t - t0) / a.move_secs))) * u
            rig.wait(a.move_secs)
            move_t = (t0, rig.now())
        src.stop()
        jdump(d / "meta.json", {"twin": a.twin, "step": "eyes", "holds": holds_t, "move": move_t, "ranges": ranges})
        seen, proc = T.seen, T.proc_ms
    holds = static_noise(seen, holds_t, head)
    bins = noise_by_bin(holds)
    rec = Path(a.replay) if a.replay else d  # the recording
    transport = transport_latency(rec)
    lines.update(eyes_lines(holds, bins, proc, transport))
    extra = {"holds": holds, "noise_by_bin": bins, "transport": transport,
             "track_ms": {"median": round(float(np.median(proc)), 2), "p90": round(float(np.percentile(proc, 90)), 2)} if len(proc) else None,
             "twin_assumes": "per-axis 4 mm + 3 mm/m^2 (roplay.rally.tracker; 3-D = x1.73)",
             "latency_note": "true capture -> stamp: the `arm --ball-on-blade` step (stamp_late_ms); "
                             "pipeline = transport + track_ms + stamp_late (profile rally.pipeline_latency_s assumes 0.05 s)"}
    if move_t:
        mv = [(t, o) for t, o in seen if move_t[0] <= t <= move_t[1]]
        extra["moving_noise_by_range"] = prr.flight_residuals(mv, head)
    idx = (rec / "stereo" / "index.jsonl")
    if idx.exists() and '"truth"' in idx.read_text()[:2000]:
        extra["twin_true_error_by_range"] = prr.truth_errors(rec, seen, head)
    return prr.report(d, lines, extra)


# --- 4: arm lag + push at the cap --------------------------------------------------------------------------
def make_sweep(rally, q0, n, lim, t0, travel: float = 0.05):
    """All 7 joints at the swing limit together, signs picked so the blade moves fastest along n (the
    joint box's vertex: rally doc section 4.1's 'along the face normal' number), `travel` m along n."""
    from roplay.rally.block import task_jacobian
    from roplay.rally.swing import Segment, SwingPlan

    Jp, Jn, (p, _), names = task_jacobian(rally.kin, rally.table, q0)
    g = Jp.T @ n
    sgn = np.sign(g)
    per = float(np.abs(g).sum())  # m/s of blade along n per rad/s on every joint
    A = travel / per
    qb = {j: q0[j] + sgn[i] * A for i, j in enumerate(names)}
    T = lim.min_time(A, 0.3) * 1.02
    seg = Segment(t0, t0 + T, [dict(q0), qb], 0.3)
    pm, _ = rally.kin.fk(seg.at(t0 + T / 2, names))
    return SwingPlan(t0 + T / 2, rally.table.to_table(pm), n, per * lim.vel, np.zeros(2), [seg], "sweep"), per * lim.vel


def cmd_arm(a) -> int:
    import roplay.rally.rally_play as rp
    from roplay.rally.block import BLOCK_LIM, BlockGame, _time_push
    from roplay.rally.r1_kit import DelayedRobot
    from roplay.rally.rally_play import Drive, _check_stop, _glide_fast, _Stop
    from roplay.rally.swing import check_plan
    from roplay.robot.interface import Interrupted
    from roplay.robot.safety import SafetyViolation

    lim = BLOCK_LIM
    if a.replay:
        return analyse_arm(Path(a.replay), {}, a, replay=True)
    d, rig, rally, ws, src, lines, clear = prr.build_motion_rig(a, "r1_arm", with_ball=a.ball_on_blade)
    if rally is None:
        return prr.report(d, lines, {})
    watch, sense = ws
    if not rig.twin_mode:
        prr.stdin().rally = rally
    if rig.twin_mode and a.twin_delay:
        rally.robot = DelayedRobot(rally.robot, a.twin_delay)  # a known extra lag the fit must find
    names = rally.names
    log = {"t": [], "cmd": [], "meas": []}
    tick0 = rally.on_tick

    def tick(now):
        tick0(now)
        log["t"].append(now)
        log["cmd"].append(rally.robot.commanded_positions(names))
        log["meas"].append(rig.arm.joint_positions(names))

    rally.on_tick = tick
    if a.ball_on_blade:
        jdump(d / "stereo_calib.json", prr.latest_calib(rig))
        if rig.twin_mode:
            import mujoco

            sc = rig.tw.scene
            o = np.array([0.03, 0.02, -(rally.cfg.paddle_blade_box_m[2] / 2 + 0.02)])  # on the back face (toward the head)

            def on_blade(t):
                Rm = np.zeros(9)
                mujoco.mju_quat2Mat(Rm, sc.d.mocap_quat[sc._mocap])
                return sc.d.mocap_pos[sc._mocap] + Rm.reshape(3, 3) @ o

            twin_ball_holder(rally.tracker, sc, on_blade, seed=a.seed)
            if a.twin_stamp_err:
                T0 = rally.tracker.tracker
                sub = T0.submit
                T0.submit = lambda s, l, r: sub(s + a.twin_stamp_err, l, r)
        src.start()
    if rig.twin_mode:
        rig.tw.serve = False
    game = BlockGame(rally, point_offsets=((0.0, 0.0),), prior_n=12)
    moves, refusals = [], []
    status, extra_in = "done", {}
    try:
        if not to_ready(rally, a, clear, extra_in):
            raise RuntimeError(f"no ready pose: {extra_in.get('ready_refused')}")
        for zone in a.zones:
            zs = game.set_for(zone)
            if zs is None:
                refusals.append((zone, "no block set pose"))
                continue
            legs, bad = rally.route(zs.q, zone)
            if legs is None:
                refusals.append((zone, bad.detail))
                continue
            if prr.ask(f"ARM {zone}: glide to the block set pose, then {a.pushes} pushes at 0.25 m/s, {a.pushes} at the "
                       f"zone's most ({zs.push_max:.2f} m/s), {a.pushes} sweeps (all joints at {lim.vel} rad/s), {a.brakes} sweeps "
                       f"stopped mid-way by the stop word (braking); no ball", a.yes) == "q":
                break
            rally.glide(legs)
            drive = Drive(rally)
            plan_list = [("push", 0.25)] * a.pushes + [("push_max", zs.push_max)] * a.pushes + [("sweep", None)] * a.pushes \
                + [("brake", None)] * a.brakes
            for kind, u in plan_list:
                now = rally.robot.now()
                q0 = dict(drive.des)
                if kind in ("sweep", "brake"):
                    # brake: the same sweep (every joint at the swing limit), a stop word sent into the rally's own
                    # reflex at its middle -> the rally's smooth stop (rally_play.smooth_stop at BLOCK_LIM's
                    # acceleration), as a typed / spoken stop would; the joints show how the arm really stops
                    plan, pred = make_sweep(rally, q0, zs.face, lim, now + 0.1, travel=0.05 if kind == "sweep" else 0.08)
                    p_ref = rally.table.to_table(rally.kin.fk(plan.at(plan.t_contact, names))[0])
                else:
                    sn = 1.0 / max(abs(x) for x in zs.dq.values())
                    plan = _time_push(q0, zs.q_hit, zs.dq, sn, u, zs.point, zs.face, now + 0.6, now + 0.05, lim, np.ones(64, bool))
                    pred, p_ref = zs.push_max, zs.hit_blade
                if plan is None:
                    refusals.append((zone, f"{kind}: no plan"))
                    continue
                g = check_plan(plan, rally, lim)
                if not g.ok:
                    refusals.append((zone, f"{kind}: gate: {g.detail}"))
                    continue
                i0 = len(log["t"])
                t_trig = None
                try:
                    while rally.robot.now() < plan.t_end + 0.25:
                        if kind == "brake" and t_trig is None and rally.robot.now() >= plan.t_contact:
                            t_trig = rally.robot.now()
                            rally.reflex.heard("stop")  # the stop word, as the operator's `stop` + Enter sends it
                        _check_stop(rally, lim, drive)
                        drive.follow(lambda t: plan.at(t, names), rally.robot.now() + 1.0 / rally.rate)
                except _Stop as e:
                    if kind != "brake" or e.reason != "voice_stop_word":
                        raise
                    t_hold = rally.robot.now() + 0.4
                    while rally.robot.now() < t_hold:  # hold still: the joints settle (logged every tick)
                        drive.go(dict(drive.des))
                moves.append({"zone": zone, "kind": kind, "t_contact": plan.t_contact, "push_planned": plan.push,
                              "lp_or_vertex_pred": pred, "p_ref": p_ref, "n": zs.face, "ticks": [i0, len(log["t"])],
                              "t_trigger": t_trig})
                back = rally.gate.path(dict(drive.des), zs.q)
                if not back.ok:
                    refusals.append((zone, f"back to the set pose: {back.detail}"))
                    break
                _glide_fast(rally, lim, drive, zs.q)
                for _ in range(int(0.3 * rally.rate)):
                    _check_stop(rally, lim, drive)
                    drive.go(dict(drive.des))
            rally.robot.end_servo()
        path, refusal = rally.route(rp.ready_pose(rally), "middle")
        if path is not None and prr.ask("back to READY (0.3 rad/s glide)", a.yes) != "q":
            rally.glide(path)
        rally.robot.end_servo()
    except KeyboardInterrupt:
        status = "quit by the operator"
    except (Interrupted, _Stop) as e:
        status = f"stopped (held): {e}"
    except SafetyViolation as e:
        status = f"refused by the robot: {e}"
    except RuntimeError as e:
        status = str(e)
    finally:
        sense.stop()
        if src is not None:
            src.stop()
        try:
            rally.robot.end_servo()
        except Exception:  # noqa: BLE001
            pass
    print(f"  {status}")
    np.savez(d / "arm_log.npz", t=np.array(log["t"]), cmd=np.array(log["cmd"]), meas=np.array(log["meas"]), names=np.array(names))
    jdump(d / "moves.json", {"moves": moves, "refusals": refusals, "status": status, **extra_in})
    jdump(d / "meta.json", {"twin": rig.twin_mode, "step": "arm", "twin_delay": a.twin_delay, "twin_stamp_err": a.twin_stamp_err,
                            "ball_on_blade": a.ball_on_blade})
    lines["arm_no_stop"] = prr.line(status, "done (no stop / refusal by the robot)", status == "done")
    lines.update(prr.clearance_lines(clear))
    lines.update(route_in_line(extra_in))
    lines["robot_receipt"] = prr.receipt_line(rig)
    seen = prr.tracker_of(rally.tracker).seen if a.ball_on_blade else None
    return analyse_arm(d, lines, a, replay=False, seen=seen)


def brake_metrics(t, cmd, meas, blade, t_trig):
    """One braking move, from the logged joints: v0 the fastest measured joint at the stop word; stop_ms
    until every measured joint stays under P_BRAKE['still_rad_s']; blade travel after the stop word; peak
    measured deceleration; overshoot = how far the measured joints pass where the command came to rest."""
    if t_trig is None or len(t) < 8:
        return None
    t, cmd, meas = np.asarray(t), np.asarray(cmd), np.asarray(meas)
    v = np.gradient(meas, t, axis=0)
    k0 = int(np.searchsorted(t, t_trig))
    if k0 >= len(t) - 3:
        return None
    sp = np.abs(v).max(axis=1)
    moving = np.nonzero(sp[k0:] >= P_BRAKE["still_rad_s"])[0]
    k_still = k0 + int(moving[-1]) + 1 if len(moving) else k0
    stop_ms = 1e3 * (t[k_still] - t_trig) if k_still < len(t) else None
    acc = np.gradient(v, t, axis=0)
    vsign = np.sign(v[k0])
    decel = float((-(acc[k0:] * vsign)).max())  # against each joint's direction of travel at the stop word
    rest = cmd[-1]
    over = float(np.max(np.abs(meas[k0:] - rest) * (np.sign(meas[k0:] - rest) == vsign)))
    return {"v0_rad_s": round(float(sp[k0]), 3), "stop_ms": None if stop_ms is None else round(stop_ms, 1),
            "blade_after_mm": round(1e3 * float(np.linalg.norm(blade[-1] - blade[k0])), 1),
            "blade_path_after_mm": round(1e3 * float(np.linalg.norm(np.diff(blade[k0:], axis=0), axis=1).sum()), 1),
            "peak_decel_rad_s2": round(decel, 2), "overshoot_mrad": round(1e3 * over, 2)}


def analyse_arm(d: Path, lines: dict, a, replay: bool, seen=None) -> int:
    from roplay.rally.r1_kit import fit_lag, fit_time_offset, push_metrics

    z = np.load(d / "arm_log.npz")
    t, cmd, meas, names = z["t"], z["cmd"], z["meas"], [str(x) for x in z["names"]]
    mv = json.loads((d / "moves.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    _, kin, _ = prr.geometry(json.loads((d / "joints.json").read_text()), _table(d))
    table = _table(d)
    blade = np.array([table.to_table(kin.fk(dict(zip(names, q)))[0]) for q in meas])
    lag = fit_lag(t, cmd, meas, names) if len(t) > 50 else {"lag_ms": None}
    rows, brakes = [], []
    for m in mv["moves"]:
        i0, i1 = m["ticks"]
        if m["kind"] == "brake":
            b = brake_metrics(t[i0:i1], cmd[i0:i1], meas[i0:i1], blade[i0:i1], m.get("t_trigger"))
            if b is not None:
                brakes.append({"zone": m["zone"], **b})
            continue
        r = push_metrics(t[i0:i1], blade[i0:i1], np.array(m["p_ref"]), np.array(m["n"]), m["t_contact"], m["push_planned"])
        rows.append({"zone": m["zone"], "kind": m["kind"], "pred": round(m["lp_or_vertex_pred"], 3), **(r or {})})
    if brakes:
        ts = [b["stop_ms"] for b in brakes if b["stop_ms"] is not None]
        ok = len(ts) == len(brakes) and max(ts) <= P_BRAKE["stop_ms"] and max(b["blade_after_mm"] for b in brakes) <= P_BRAKE["blade_mm"]
        lines["arm_brake"] = prr.line(
            f"{len(brakes)} stops from {max(b['v0_rad_s'] for b in brakes):.2f} rad/s: still in <= {max(ts or [float('nan')]):.0f} ms, "
            f"blade <= {max(b['blade_after_mm'] for b in brakes):.0f} mm past the stop word, peak measured decel "
            f"{max(b['peak_decel_rad_s2'] for b in brakes):.1f} rad/s2, overshoot <= {max(b['overshoot_mrad'] for b in brakes):.1f} mrad",
            f"every stop still (|v| < {P_BRAKE['still_rad_s']} rad/s) within {P_BRAKE['stop_ms']} ms, blade <= {P_BRAKE['blade_mm']} mm", ok)
    P = STEP_PASS
    lines["arm_moves"] = prr.line(f"{len(rows)} done, {len(mv['refusals'])} refused by the gate", f">= {P['arm_moves']}",
                                  len(rows) >= P["arm_moves"])
    rms = [j["rms_rad_s"] for j in lag.get("joints", {}).values()]
    lines["arm_lag_fit"] = prr.line(f"{lag['lag_ms']} ms (spread {lag.get('lag_spread_ms')} ms over {len(rms)} joints)",
                                    f"found, velocity residual <= {P['arm_lag_rms']} rad/s",
                                    lag["lag_ms"] is not None and max(rms or [9]) <= P["arm_lag_rms"])
    targets = {}
    pushes = [r for r in rows if r["kind"] == "push" and r.get("crossed")]
    allp = [r for r in rows if r["kind"] in ("push", "push_max")]
    if allp:
        te = [abs(r["timing_err_ms"]) for r in allp if r.get("crossed")]
        crossed = len(te)
        p90 = float(np.percentile(te, 90)) if te else float("inf")
        targets["push_timing"] = {"value": f"p90 |err| {p90:.0f} ms ({crossed}/{len(allp)} pushes crossed the contact plane)",
                                  "target": f"<= {TARGETS['push_timing_ms']:.0f} ms", "met": p90 <= TARGETS["push_timing_ms"] and crossed == len(allp)}
    if pushes:
        rel = [abs(r["speed_at_contact"] / r["push_planned"] - 1) for r in pushes if r["push_planned"] > 0.05]
        targets["push_speed_0.25"] = {"value": f"median |rel err| {np.median(rel):.2f} (speeds {[r['speed_at_contact'] for r in pushes]})",
                                      "target": f"within {TARGETS['push_speed_rel']:.0%} of planned", "met": float(np.median(rel)) <= TARGETS["push_speed_rel"]}
    pm = [r for r in rows if r["kind"] == "push_max" and r.get("crossed")]
    if pm:
        sh = [r["speed_at_contact"] / r["pred"] for r in pm]
        targets["push_max_vs_lp"] = {"value": f"median {np.median(sh):.2f} of the LP's push ({[r['pred'] for r in pm]} m/s)",
                                     "target": f">= {TARGETS['push_lp_share']}", "met": float(np.median(sh)) >= TARGETS["push_lp_share"]}
    sw = [r for r in rows if r["kind"] == "sweep"]
    if sw:
        sh = [r["peak_speed"] / r["pred"] for r in sw]
        targets["sweep_vs_twin"] = {"value": f"median peak {np.median([r['peak_speed'] for r in sw]):.2f} m/s = "
                                             f"{np.median(sh):.2f} of the joint-box vertex ({np.median([r['pred'] for r in sw]):.2f})",
                                    "target": f">= {TARGETS['sweep_share']} (rally doc 4.1: ~0.5 m/s at 0.3 rad/s)",
                                    "met": float(np.median(sh)) >= TARGETS["sweep_share"]}
    extra = {"lag": lag, "moves": rows, "brakes": brakes, "refusals": mv["refusals"], "targets": targets, "meta": meta,
             "route_in_clearance": mv.get("route_in_clearance")}
    if meta.get("ball_on_blade") and (d / "stereo" / "index.jsonl").exists():
        if seen is None:
            seen, *_ = replay_run(d, a.detector)
        cam = [(s, o.pos_table_m) for s, o in seen if o is not None]
        Rs = np.array([table.rot_to_table(kin.fk(dict(zip(names, q)))[1]) for q in meas])
        if len(cam) >= 10:
            off = fit_time_offset(np.array([c[0] for c in cam]), np.array([c[1] for c in cam]), t, blade, Rs)
            extra["camera_stamp"] = off
            lines["arm_cam_fit"] = prr.line(f"stamps {off['stamp_late_ms']} ms late, resid {off['resid_mm']} mm "
                                            f"(+20 ms: {off['resid_at_plus20ms_mm']} mm; {off.get('dropped')} of "
                                            f"{off['sightings']} sightings dropped as strays)", f"resid <= {P['arm_cam_resid_mm']} mm",
                                            off["resid_mm"] is not None and off["resid_mm"] <= P["arm_cam_resid_mm"]
                                            and off.get("dropped", 0) <= 0.2 * off["sightings"])
            if meta.get("twin") and not replay and off["stamp_late_ms"] is not None:  # (a replay re-reads the true stamps)
                want = 1e3 * (meta.get("twin_stamp_err") or 0.0)
                lines["twin_cam_recovered"] = prr.line(f"{off['stamp_late_ms']} vs injected {want:.0f} ms", f"within {TWIN_TOL['cam_ms']} ms",
                                                       abs(off["stamp_late_ms"] - want) <= TWIN_TOL["cam_ms"])
        else:
            lines["arm_cam_fit"] = prr.line(f"{len(cam)} sightings of the ball on the blade", ">= 10", False)
    if replay:
        d = refit_dir(d)
    print("\n=== targets (measured vs what the twin plans with; not gating) ===")
    for k, v in targets.items():
        print(f"  {'MET ' if v['met'] else 'MISS'}  {k}: {v['value']}  (target {v['target']})")
    print(f"  lag (command -> measured joints): {lag.get('lag_ms')} ms; per joint: "
          f"{ {k: v['lag_ms'] for k, v in lag.get('joints', {}).items()} }")
    return prr.report(d, lines, extra)


def _table(d: Path):
    from roplay.rally.geometry import TableFrame

    tb = json.loads((d / "table.json").read_text())
    return TableFrame(np.array(tb["R"]), np.array(tb["t"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("table", "rubber", "eyes", "arm"):
        p = sub.add_parser(name)
        p.add_argument("--twin", action="store_true", help="dry-run on the twin: no robot, no GDK")
        p.add_argument("--yes", action="store_true", help="don't wait for Enter between steps")
        p.add_argument("--replay", default=None, help="re-fit a saved run directory (no robot)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--detector", default="colour", help="ball detector: colour (default), net / net:<weights.pt> (the learned eye, ping_pong_ball_eye.md), "
                                                                 "robust / robust:<weights.pt> (net + full-res far crops where it pairs nothing), "
                                                                 "robust+still (+ colour blobs: for still balls, e.g. the eyes step's holds)")
        if name in ("table", "rubber"):
            p.add_argument("--params", default=None, help="BallParams JSON to start from (e.g. ball_params_r1.json: air / table)")
            p.add_argument("--secs", type=float, default=120.0, help="robot: recording time for the tosses")
            p.add_argument("--tosses", type=int, default=20, help="twin: tosses")
        if name == "rubber":
            p.add_argument("--zone", default="middle")
            p.add_argument("--near-m", type=float, default=0.10,
                           help="sightings this close to the face (either side of the impact) are not fitted: the blob "
                                "merges with the blade / the blade hides the ball (twin render: found in 0-30%% of "
                                "frames within 6 cm, p90 error ~80 mm within 30 cm; 0.04 biased the grip e_t0 high)")
        if name == "eyes":
            p.add_argument("--ranges", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
            p.add_argument("--hold-secs", type=float, default=3.0)
            p.add_argument("--move-secs", type=float, default=12.0)
            p.add_argument("--twin-img-noise", type=float, default=3.0, help="twin: sensor noise (DN) on the rendered images")
        if name == "arm":
            p.add_argument("--zones", nargs="+", default=["middle", "forehand", "backhand"])
            p.add_argument("--pushes", type=int, default=3, help="of each kind per zone")
            p.add_argument("--brakes", type=int, default=2, help="per zone: a sweep stopped mid-way by the stop word (braking)")
            p.add_argument("--ball-on-blade", action="store_true", help="a ball taped on the blade's back: the camera's time offset")
            p.add_argument("--twin-delay", type=float, default=0.0, help="twin: extra command delay (s) the lag fit must find")
            p.add_argument("--twin-stamp-err", type=float, default=0.0, help="twin: stamp error (s) the ball-on-blade fit must find")
    a = ap.parse_args(argv)
    if getattr(a, "twin", False) or a.replay:
        a.yes = True
    return {"table": cmd_table, "rubber": cmd_rubber, "eyes": cmd_eyes, "arm": cmd_arm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
