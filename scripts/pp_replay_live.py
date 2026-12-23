"""Real serves through the robot's live ball path (pp-robotpath, 12-22): when would the robot have known enough to plan,
and would a stroke have fit? The 12-15 head-stereo recordings at their real times through the robot's own tracker
process, then the robot's predictor, plan gate and planner on what arrived when, against the offline truth.

    # 1. live: each recording through sense_procs.TrackerProc (its own process, the robot's StereoTracker) at its recorded
    #    read times, real time; the parent logs when each sighting became ready (recording clock). ~1x the recording.
    python scripts/pp_replay_live.py live data/robot/pp_1215/*_sensors --out out/pp_replay_live
    # 2. score (offline, deterministic): per truth flight reaching the paddle plane (roplay.rally.replay_live.truth_serves)
    python scripts/pp_replay_live.py score out/pp_replay_live --budget 0.09 --arrival live --out results/.../score.json

score, per flight (t0: the flight's first truth frame; t_c: it crosses the paddle plane x = -1.30):
- first detection: the first sighting ready to the loop (s after t0; s before t_c)
- plan gate: the tick the rally would ask its first plan (rally_play: PLAN_AFTER sightings, velocity sigma <= PLAN_VSIG,
  the ball coming at the robot); plan ready = gate + the plan budget (plan_async: a job asked at t is applied at
  t + budget; the Thor's plan time 65-80 ms fits a 0.09 s budget, so every first plan is applied then)
- the first plan: the robot's planner (robot_play.configure_returns on a twin rally at the morning cap) on the
  predictor as it stood at the gate, applied at plan ready: a stroke or why not; its contact time / point vs the truth
- contact error over time: after every sighting, the predictor's crossing of the paddle plane vs the truth's, by the
  time left to the crossing (0-0.1, 0.1-0.2, 0.2-0.3, 0.3-0.5, > 0.5 s)
--arrival live: the ready times logged by `live` (this machine's tracker: the Mac's CPU path); thor:<ms>: each
sighting ready at its recorded read time + <ms> (the Thor's GPU tracker: pp-detect4 bench p50 ~20, p90 ~23 ms).
Reach: the twin rally stands at its own spot; a real serve's crossing outside its window reads "no contact point in
reach" -- the planner's own reason, kept apart in the summary.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CALIB = ROOT / "docs" / "research" / "pp_detect_truth_calib.json"
LEAD_BINS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 9.0)]
TICK_S = 0.01
MIN_STROKE_S = 0.12  # lowcap.MIN_LEAD_S: the shortest stroke start -> contact the planner builds (plan ready this early)


def head_pose(run: Path):
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table

    tb = json.loads((run / "table.json").read_text())
    joints = json.loads((run / "joints.json").read_text())
    return head_pose_table(joints, TableFrame(np.array(tb["R"]), np.array(tb["t"])))


def cmd_live(a) -> int:
    from roplay.rally.replay_live import live_replay

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    calib = json.loads(CALIB.read_text())
    for r in a.runs:
        run = Path(r)
        if not (run / "stereo" / "index.jsonl").exists():
            print(f"{run.name}: no stereo recording, skipped")
            continue
        dst = out / f"{run.name}.json"
        if dst.exists() and not a.force:
            print(f"{run.name}: done already")
            continue
        res = live_replay(str(run), calib, head_pose(run), lead_s=a.lead, i1=a.max_pairs)
        dst.write_text(json.dumps(res))
        s = res["summary"]
        print(f"{run.name}: {res['pairs']} pairs, {len(res['obs'])} sightings, track ms p50 {s['track_ms_p50']} "
              f"p90 {s['track_ms_p90']}, {res['wall_s']} s", flush=True)
    return 0


# --- score ------------------------------------------------------------------------------------------------------------
def build_planner(cap: float, acc: float):
    """A twin rally with the robot's returns planner (robot_play.configure_returns), its ready pose and limits."""
    from roplay.rally import robot_play as P
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, vel_override=cap)
    P.configure_returns(tw.rally)
    return tw.rally, P.limits(cap, acc)


def arrivals(live: dict, mode: str) -> list:
    """[(ready time, stamp, P, C)] in ready order (recording clock), as the loop gets them (at its next 10 ms tick)."""
    out = []
    if mode == "live":
        for o in live["obs"]:
            out.append((o[1], o[0], np.array(o[2:5]), np.array(o[5:14]).reshape(3, 3)))
    else:
        ms = float(mode.split(":")[1]) / 1e3
        read = live["read_of"]
        for o in live["obs"]:
            out.append((read.get(round(o[0], 4), o[0] + 0.024) + ms, o[0], np.array(o[2:5]), np.array(o[5:14]).reshape(3, 3)))
    out = [(math.ceil(t / TICK_S - 1e-6) * TICK_S, s, p, c) for t, s, p, c in out]
    return sorted(out, key=lambda x: (x[0], x[1]))


def _crossing_pred(ekf, t_c: float):
    from roplay.rally.replay_live import path_crossing

    horizon = min(2.0, max(0.05, t_c - ekf.t + 0.5))
    ts, ps, _, _ = ekf.path(horizon)
    return path_crossing(np.asarray(ts) + ekf.t, np.asarray(ps))


def score_serve(rally, lim, serve: dict, arr: list, budget: float, center_y: bool = False) -> dict:
    """One truth flight (module doc). center_y: the flight (sightings and truth) moved across the table so it crosses
    the paddle plane at the ready blade's y (as if the robot had stood in its line: reach apart from timing)."""
    from roplay.rally import rally_play as rp
    from roplay.rally.schemas import BallObservation

    t0, t_c, P_c = serve["t0"], serve["t_c"], np.array(serve["P_c"])
    dy = np.zeros(3)
    if center_y:
        dy[1] = float(rally.table.to_table(rally.kin.fk(rally._q_rally_ready)[0])[1]) - P_c[1]
        P_c = P_c + dy
    ekf = rp.make_predictor(rally)
    speed = rp.SettledSpeed()
    row = {"t0": round(t0, 3), "t_c": round(t_c, 3), "P_c": [round(x, 3) for x in P_c], "speed": round(serve["speed"], 2),
           "first_det": None, "gate": None, "plan_ready": None, "plan": None, "why": None, "errs": []}
    peak, snap, bounced = 0.0, None, False
    for ready, stamp, P, C in arr:
        if stamp < t0 - 0.1 or stamp > t_c + 0.02 or ready > t_c + 0.2:
            continue
        ekf.update(BallObservation(stamp_s=float(stamp), pos_table_m=P + dy, cov_m2=C, confidence=0.9, source="stereo"))
        peak = max(peak, speed.feed(ekf))
        if row["first_det"] is None:
            row["first_det"] = round(ready - t0, 3)
            row["first_det_lead"] = round(t_c - ready, 3)
        if ekf.n_updates >= 2 and ready < t_c:
            pc = _crossing_pred(ekf, t_c)
            row["errs"].append([round(t_c - ready, 3), None if pc is None else round(float(np.linalg.norm(pc[1] - P_c)), 4),
                                None if pc is None else round(pc[0] - t_c, 4)])
        if ekf.bounces and getattr(ekf, "last_bounce_x", None) is not None and ekf.last_bounce_x < 0:
            bounced = True
        if snap is None and ekf.n_updates >= rp.PLAN_AFTER and ekf.vel_sigma() <= rp.PLAN_VSIG and ekf.x[3] < -0.5:
            snap = copy.deepcopy(ekf)
            row["gate"] = round(t_c - ready, 3)
            row["_gate_t"] = ready
            row["_bounced"], row["_peak"] = bounced, peak
    if snap is None:
        row["why"] = "no plan gate before the crossing"
        return row
    return _first_plan(rally, lim, row, snap, budget, t_c, P_c)


def _first_plan(rally, lim, row: dict, snap, budget: float, t_c: float, P_c: np.ndarray) -> dict:
    """The robot's planner on the gate's predictor, applied budget s after the gate (score_serve)."""
    from roplay.rally import rally_play as rp

    t_apply = row.pop("_gate_t") + budget
    row["plan_ready"] = round(t_c - t_apply, 3)
    if t_apply >= t_c:
        row["why"] = "plan ready after the crossing"
        return row
    rally.ball_peak = row.pop("_peak")
    q0 = dict(rally._q_rally_ready)
    start = max(t_apply + TICK_S + rp.LAG_S, t_apply + rp.PLAN_LATENCY_S)
    plan, why = rally.planner(rally, snap, t_apply, lim, start - t_apply, bounced=row.pop("_bounced"), q0=q0)
    row["why"] = why
    if plan is not None:
        row["plan"] = {"t_contact_err": round(float(plan.t_contact - t_c), 3),
                       "p_err": round(float(np.linalg.norm(np.asarray(plan.p) - P_c)), 3),
                       "lead": round(float(plan.t_contact - t_apply), 3), "start_after_ready": round(float(plan.t_start - t_apply), 3)}
    return row


def _pct(xs, q):
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, q)), 3) if xs else None


def summarise(rows: list) -> dict:
    n = len(rows)
    det = [r for r in rows if r["first_det"] is not None]
    gated = [r for r in rows if r["gate"] is not None]
    ready = [r for r in rows if r["plan_ready"] is not None and r["plan_ready"] > 0]
    planned = [r for r in rows if r["plan"] is not None]
    why = {}
    for r in rows:
        if r["plan"] is None:
            k = (r["why"] or "?").split("(")[0].strip()[:60]
            why[k] = why.get(k, 0) + 1
    errs = {}
    for lo, hi in LEAD_BINS:
        e = [x[1] for r in rows for x in r["errs"] if lo <= x[0] < hi and x[1] is not None]
        miss = sum(1 for r in rows for x in r["errs"] if lo <= x[0] < hi and x[1] is None)
        errs[f"{lo:g}-{hi:g}s"] = {"n": len(e), "p50_cm": None if not e else round(100 * float(np.median(e)), 1),
                                   "p90_cm": None if not e else round(100 * float(np.percentile(e, 90)), 1),
                                   "no_crossing": miss}
    return {"flights": n, "detected": len(det), "gated": len(gated), "plan_ready_before_crossing": len(ready),
            "stroke_planned": len(planned),
            "time_for_a_stroke": sum(1 for r in gated if r["plan_ready"] is not None and r["plan_ready"] >= MIN_STROKE_S),
            "first_det_after_t0_s": {"p50": _pct([r["first_det"] for r in det], 50), "p90": _pct([r["first_det"] for r in det], 90)},
            "first_det_lead_s": {"p10": _pct([r["first_det_lead"] for r in det], 10), "p50": _pct([r["first_det_lead"] for r in det], 50)},
            "gate_lead_s": {"p10": _pct([r["gate"] for r in gated], 10), "p50": _pct([r["gate"] for r in gated], 50)},
            "plan_ready_lead_s": {"p10": _pct([r["plan_ready"] for r in gated], 10), "p50": _pct([r["plan_ready"] for r in gated], 50)},
            "planned_contact_err_cm": {"p50": _pct([100 * r["plan"]["p_err"] for r in planned], 50),
                                       "p90": _pct([100 * r["plan"]["p_err"] for r in planned], 90)},
            "planned_t_err_ms": {"p50": _pct([1e3 * abs(r["plan"]["t_contact_err"]) for r in planned], 50),
                                 "p90": _pct([1e3 * abs(r["plan"]["t_contact_err"]) for r in planned], 90)},
            "no_stroke_why": why, "contact_err_by_lead": errs}


def cmd_score(a) -> int:
    from roplay.rally.replay_live import truth_serves

    rally, lim = build_planner(a.cap, a.acc)
    rows_all, per_run = [], {}
    for f in sorted(Path(a.live).glob("*_sensors.json")):
        live = json.loads(f.read_text())
        run = Path(a.data) / live["run"]
        if a.arrival != "live":
            idx = [json.loads(x) for x in (run / "stereo" / "index.jsonl").read_text().splitlines()]
            live["read_of"] = {round(r["stamp"], 4): float(r.get("read", r["stamp"] + 0.024)) for r in idx}
        try:
            serves = truth_serves(str(run))
        except FileNotFoundError:
            print(f"{live['run']}: no truth (pp_truth2), skipped")
            continue
        arr = arrivals(live, a.arrival)
        rows = [dict(score_serve(rally, lim, s, arr, a.budget, a.center_y), run=live["run"]) for s in serves]
        rows_all += rows
        per_run[live["run"]] = {"track": live.get("summary"), **summarise(rows)}
        print(f"{live['run']}: {len(rows)} flights, {per_run[live['run']]['stroke_planned']} strokes", flush=True)
    res = {"arrival": a.arrival, "center_y": a.center_y, "budget_s": a.budget, "cap": a.cap, "acc": a.acc, "all": summarise(rows_all),
           "per_run": per_run, "flights": rows_all}
    txt = json.dumps(res, indent=1, default=float)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)
    print(json.dumps(res["all"], indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("live")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--lead", type=float, default=20.0, help="s for the tracker child to come up before the first pair")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("live")
    p.add_argument("--data", default=str(ROOT / "data" / "robot" / "pp_1215"))
    p.add_argument("--budget", type=float, default=0.09)
    p.add_argument("--arrival", default="live", help="live | thor:<ms>")
    p.add_argument("--cap", type=float, default=1.5)
    p.add_argument("--acc", type=float, default=17.4)
    p.add_argument("--center-y", action="store_true", help="move each flight across so it crosses the paddle plane at the "
                   "ready blade's y (the twin robot stands elsewhere than the 12-15 robot: reach apart from timing)")
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return {"live": cmd_live, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
