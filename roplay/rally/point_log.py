"""P5 data from every real point (12-14, step `robot`): what the robot saw, sent and did, one file per point, so the
first robot session feeds the next twin round; plus the shadow swings' software-only ball.

`PointLog` (installed on a Rally's on_tick, ~10 us a tick: list appends, no I/O until the point ends):
- per control tick: time, the command sent (rally._q_cmd), the measured arm joints, the rally's phase;
- the ball track: every observation the tracker produced in the point (stamp, table-frame position, confidence);
- the planner's decisions in the point (LowCapStroke.decisions), the receipt, the person's verdict.
Each point -> <run>/points/pNNN.npz (arrays) + pNNN.json (receipt, verdict, decisions, joint names, table).

`analyse(run_dir)` (offline, Mac or Thor; numpy only): per point and over the run, where the twin's assumptions and
the robot disagree -- the arm's command -> joint lag (fitted per joint; the twin's H2 arm assumes the 12-08 fit,
76-100 ms) and tracking error, the ball pipeline (frames per flight, gaps, the camera rate) and the stroke (peak
joint speed sent vs measured). A full twin replay of a point (the same feed into RallyTwin) is the next step.

`VirtualBall`: a tracker whose ball exists only in software -- one gentle feed (the twin person's SimHuman model,
ballistics with the published-physics params) observed at the camera rate after the pipeline latency, with stereo-like
noise. The shadow swings (runbook R3) plan and swing at it at full speed with no ball in the air.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from roplay.rally.schemas import BallObservation

# the twin's eye (scripts/rally_eval.py EYES "colour": sigma0 0.004 m + k r^2) and pipeline numbers, for VirtualBall
CAMERA_HZ = 30.0  # the head stereo's rate (play_rally_robot PASS pairs_per_s: the stream is 30 fps)
PIPELINE_S = 0.05  # capture -> observation: the twin's assumed whole-pipeline latency (play_rally_robot PASS note)
NOISE_M = 0.004  # per-axis noise at close range (EYES colour sigma0)
NOISE_K = 0.003  # + k r^2 per axis (EYES colour k), r = distance from the head (m)
HEAD_TABLE = np.array([-1.9, 0.0, 0.55])  # roughly where the head is in the table frame at the robot's spot (m)
FLIGHT_S = 2.5  # longest flight simulated (s)
SERVE_AFTER_S = 0.8  # the virtual feed leaves this long after the rally is ready (a person's feed, roughly)
# arm lag fit (analyse): candidate delays, s
LAG_GRID_S = np.arange(0.0, 0.2001, 0.005)
MOVING_RAD_S = 0.2  # a joint counts as moving (for the lag fit) above this commanded speed


class PointLog:
    def __init__(self, rally, robot, tracker, out_dir: Path, effort_fn=None):
        """effort_fn (pp-speed 12-18, twin diagnostics; None: not logged): names -> each joint's motor torque (N*m)
        per tick, saved as `eff` beside `meas`."""
        self.rally, self.robot, self.tracker = rally, robot, tracker
        self.effort_fn = effort_fn
        self.dir = Path(out_dir) / "points"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.names = list(rally.names)
        self.n = 0
        self._reset()

    def _reset(self):
        self.t: List[float] = []
        self.cmd: List[List[float]] = []
        self.meas: List[List[float]] = []
        self.phase: List[str] = []
        self.eff: List[List[float]] = []
        self.t0 = self.robot.now()
        self._seen0 = len(getattr(_inner(self.tracker), "seen", []) or [])
        lc = getattr(self.rally, "planner", None)
        self._dec0 = len(getattr(lc, "decisions", []) or [])

    def tick(self, now: float, q_meas: Dict[str, float]) -> None:
        qc = self.rally._q_cmd()
        self.t.append(now)
        self.cmd.append([qc[n] for n in self.names])
        self.meas.append([q_meas[n] for n in self.names])
        self.phase.append(str(getattr(self.rally, "phase", "")))
        if self.effort_fn is not None:
            self.eff.append(list(self.effort_fn(self.names)))

    def end(self, receipt, verdict: Optional[Dict[str, Any]] = None, extra: Optional[Dict[str, Any]] = None) -> Path:
        """Write the point; start the next one."""
        seen = (getattr(_inner(self.tracker), "seen", []) or [])[self._seen0:]
        ball = np.array([[t, *o.pos_table_m, o.confidence] for t, o in seen if o is not None]) if seen else np.zeros((0, 5))
        frames = np.array([t for t, _ in seen]) if seen else np.zeros(0)
        lc = getattr(self.rally, "planner", None)
        dec = (getattr(lc, "decisions", []) or [])[self._dec0:]
        stem = self.dir / f"p{self.n:03d}"
        np.savez_compressed(stem.with_suffix(".npz"), t=np.array(self.t), cmd=np.array(self.cmd),
                            meas=np.array(self.meas), ball=ball, frames=frames,
                            **({"eff": np.array(self.eff), "phase": np.array(self.phase)} if self.effort_fn is not None else {}))
        tb = self.rally.table
        stem.with_suffix(".json").write_text(json.dumps({
            "point": self.n, "t0": self.t0, "names": self.names, "phases": sorted(set(self.phase)),
            "receipt": _receipt_dict(receipt), "verdict": verdict, "decisions": dec[-40:],
            "table": {"R": np.asarray(tb.R).tolist(), "t": np.asarray(tb.t).tolist()}, **(extra or {})},
            indent=1, default=str))
        self.n += 1
        self._reset()
        return stem


def _inner(tracker):
    return getattr(tracker, "tracker", tracker)  # RenderedStereo wraps the StereoTracker


def _receipt_dict(r) -> Dict[str, Any]:
    if r is None:
        return {}
    keys = ("outcome", "abort_reason", "zone", "peak_ball_speed_ms", "min_table_clearance_m", "min_net_clearance_m",
            "contact_offset_m", "rally_hits", "notes")
    return {k: getattr(r, k, None) for k in keys}


# --- analysis -----------------------------------------------------------------------------------------------------
def _lag_fit(t, cmd, meas) -> Dict[str, Any]:
    """Per joint: the delay d minimising |meas(t) - cmd(t - d)| over the moving ticks, and the error left."""
    out = {}
    if len(t) < 20:
        return out
    dt = np.diff(t)
    v = np.vstack([np.zeros((1, cmd.shape[1])), np.diff(cmd, axis=0) / np.maximum(dt, 1e-6)[:, None]])
    for j in range(cmd.shape[1]):
        mov = np.abs(v[:, j]) > MOVING_RAD_S
        if mov.sum() < 10:
            continue
        errs = [float(np.sqrt(np.mean((meas[mov, j] - np.interp(t[mov] - d, t, cmd[:, j])) ** 2))) for d in LAG_GRID_S]
        k = int(np.argmin(errs))
        out[j] = {"lag_s": round(float(LAG_GRID_S[k]), 3), "rms_mrad_at_lag": round(1e3 * errs[k], 1),
                  "rms_mrad_no_lag": round(1e3 * errs[0], 1), "moving_ticks": int(mov.sum()),
                  "peak_cmd_rad_s": round(float(np.abs(v[:, j]).max()), 2),
                  "peak_meas_rad_s": round(float(np.abs(np.diff(meas[:, j]) / np.maximum(dt, 1e-6)).max()), 2)}
    return out


def _ball_stats(ball, frames) -> Dict[str, Any]:
    if len(frames) < 2:
        return {"frames": int(len(frames)), "found": int(len(ball))}
    gaps = np.diff(frames)
    return {"frames": int(len(frames)), "found": int(len(ball)), "found_frac": round(len(ball) / len(frames), 3),
            "camera_hz": round(float(1.0 / np.median(gaps)), 1), "max_gap_s": round(float(gaps.max()), 3)}


def analyse(run_dir) -> Dict[str, Any]:
    """Every point of a run: arm lag / tracking per joint, the ball pipeline, outcomes. -> run_dir/points_analysis.json"""
    run = Path(run_dir)
    rows, lags = [], {}
    for js in sorted((run / "points").glob("p*.json")):
        meta = json.loads(js.read_text())
        z = np.load(js.with_suffix(".npz"))
        lf = _lag_fit(z["t"], z["cmd"], z["meas"]) if len(z["t"]) else {}
        for j, r in lf.items():
            lags.setdefault(meta["names"][j], []).append(r["lag_s"])
        rows.append({"point": meta["point"], "outcome": meta["receipt"].get("outcome"),
                     "hits": meta["receipt"].get("rally_hits"), "verdict": meta.get("verdict"),
                     "ticks": int(len(z["t"])), "ball": _ball_stats(z["ball"], z["frames"]),
                     "arm": {meta["names"][j]: r for j, r in lf.items()}})
    out = {"points": len(rows), "rows": rows,
           "arm_lag_median_s": {k: round(float(np.median(v)), 3) for k, v in lags.items()},
           "twin_assumes": {"arm_lag_s": "0.076-0.100 (12-08 fits; H2 'fast' arm, command lead 0.085)",
                            "camera_hz": CAMERA_HZ, "pipeline_s": PIPELINE_S}}
    (run / "points_analysis.json").write_text(json.dumps(out, indent=1, default=str))
    return out


# --- shadow swings: a ball only in software -------------------------------------------------------------------------
class VirtualBall:
    """BallTracker (poll) for one simulated gentle feed at a time (module doc). `arm(now)` schedules the next feed
    SERVE_AFTER_S from now; `truth` keeps each flight (times, positions) for the log."""

    def __init__(self, rng, spread: float = 0.15, prm=None, camera_hz: float = CAMERA_HZ, latency_s: float = PIPELINE_S,
                 aim_xy=None, aim_dx=(0.0, 0.25), aim_z: float = 0.30, speeds=None):
        """aim_xy (12-17 pp9, opt-in): the feeds pass (x + U(aim_dx), y + U(+-spread), aim_z) in the table frame -- e.g.
        the ready blade, the middle of what the arm reaches -- instead of (READY_X + U(0, 0.25), U(+-spread), 0.30)
        across the table's centre line; speeds: the feed's speed range at the person's bat (None: the gentle 5-6.5)."""
        from roplay.rally import ball_physics as bp
        from roplay.rally.sim_launcher import SimHuman

        self.rng, self.spread = rng, float(spread)
        self.aim_xy, self.aim_dx, self.aim_z, self.speeds = aim_xy, tuple(aim_dx), float(aim_z), speeds
        self.prm = prm or bp.BallParams()
        self.human = SimHuman(rng, prm=self.prm)
        self.dt, self.latency = 1.0 / float(camera_hz), float(latency_s)
        self.flight = None  # (t0, ts, ps)
        self.next_frame = 0
        self.seen: List[Any] = []  # (stamp, BallObservation) as StereoTracker.seen
        self.truth: List[Dict[str, Any]] = []

    def arm(self, now: float) -> None:
        from roplay.rally import ball_physics as bp
        from roplay.rally.routine import READY_X

        if self.aim_xy is None:
            target = np.array([READY_X + self.rng.uniform(0.0, 0.25), self.rng.uniform(-self.spread, self.spread), 0.30])
            s = self.human.shot_at(target)
        else:
            from roplay.rally.sim_launcher import aim

            x0, y0 = (float(v) for v in self.aim_xy)
            target = np.array([x0 + self.rng.uniform(*self.aim_dx), y0 + self.rng.uniform(-self.spread, self.spread),
                               self.aim_z])
            s = aim(target, self.rng, self.speeds or (5.0, 6.5), prm=self.prm) or self.human.shot_at(target)
        ts, ps, *_ = bp.fly(s.start, s.vel, s.spin, FLIGHT_S, self.prm)
        t0 = now + SERVE_AFTER_S
        self.flight, self.next_frame = (t0, np.asarray(ts), np.asarray(ps)), 0
        self.truth.append({"t0": t0, "target": target.tolist(), "start": np.asarray(s.start).tolist(),
                           "vel": np.asarray(s.vel).tolist()})

    def poll(self, now: float) -> list:
        if self.flight is None:
            return []
        t0, ts, ps = self.flight
        out = []
        while True:
            stamp = t0 + self.next_frame * self.dt
            if stamp + self.latency > now:
                break
            k = stamp - t0
            if k > ts[-1]:
                self.flight = None
                break
            p = np.array([np.interp(k, ts, ps[:, i]) for i in range(3)])
            sig = NOISE_M + NOISE_K * float(np.linalg.norm(p - HEAD_TABLE)) ** 2
            o = BallObservation(stamp, p + self.rng.normal(0.0, sig, 3), np.eye(3) * sig * sig, 1.0, "sim")
            self.seen.append((stamp, o))
            out.append(o)
            self.next_frame += 1
        return out
