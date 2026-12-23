"""Real serves through the robot's live ball path (pp-robotpath, 12-22): scripts/pp_replay_live.py.

The 12-15 head-stereo recordings (data/robot/pp_1215/*_sensors/stereo: each pair's camera stamp and the robot's read
time) are fed to the robot's own tracker process (sense_procs.TrackerProc: a child running StereoTracker, results over
the pipe) at their recorded read times, on a clock that runs at wall speed in the recording's time base (`TimedReplay`:
the child's source). The parent records when each sighting became ready to the control loop (TrackerProc.poll: stamp +
processing, never before it arrived). `truth_serves` reads the offline truth's flight fits (~/roplay_data/pp_truth2:
scripts/pp_truth_label.py pass 2) for the flights that reach the robot's paddle plane: when and where each crosses it.
The scoring (the predictor, the plan gate and the planner on those arrivals) is in the script.

Nothing here is used by the robot.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from roplay.rally import ballistics as bl

TRUTH = Path(os.environ.get("PP_TRUTH2", Path.home() / "roplay_data" / "pp_truth2"))
PADDLE_PLANE_X = -1.30  # table frame: rally_play.READY_X (the blade just over the robot's end line)
SERVE_SPEED = (1.5, 15.0)  # m/s: a flight in play (pp_detect_score's PLAY_SPEED / PLAY_MAX_SPEED)
CHAIN_GAP_FRAMES = 3  # truth pieces this close together are one flight (a hit's piece and its bounces)


class TimedReplay:
    """A recording's pairs submitted at their recorded read times (or stamp + read_lat_s without one), stamped with their
    camera stamps, both moved onto the parent's clock: parent time = recording time + (start_at - the first pair's
    stamp). A thread in the tracker child (GdkStereoSource's interface: start / stop / pairs / unpaired / errors /
    clock.domain). JPEGs are read from disk as they are due (as the robot's reader gets them)."""

    def __init__(self, tracker, now: Callable[[], float], run: str, start_at: float, read_lat_s: float = 0.024,
                 i0: int = 0, i1: Optional[int] = None):
        d = Path(run)
        self.dir = d
        idx = [json.loads(x) for x in (d / "index.jsonl").read_text().splitlines()]
        self.idx = idx[i0:i1]
        self.tracker, self.now = tracker, now
        self.base = float(start_at) - float(self.idx[0]["stamp"]) if self.idx else 0.0
        self.read_lat = float(read_lat_s)
        self.pairs = self.unpaired = 0
        self.late_ms: List[float] = []
        self.errors: List[str] = []
        self.clock = type("Clock", (), {"domain": "replay-timed"})()
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def _run(self) -> None:
        for r in self.idx:
            if self._stop.is_set():
                return
            due = float(r.get("read", r["stamp"] + self.read_lat)) + self.base
            wait = due - self.now()
            if wait > 0:
                self._stop.wait(wait)
            self.late_ms.append(max(0.0, (self.now() - due) * 1e3))
            try:
                lb = (self.dir / f"{r['n']:06d}_l.jpg").read_bytes()
                rb = (self.dir / f"{r['n']:06d}_r.jpg").read_bytes()
                self.tracker.submit(float(r["stamp"]) + self.base, lb, rb)
            except (OSError, ValueError, RuntimeError) as e:
                self.errors.append(f"{type(e).__name__}: {e}")
            self.pairs += 1

    def start(self) -> None:
        self._t = threading.Thread(target=self._run, name="stereo-timed-replay", daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t is not None:
            self._t.join(2.0)


def timed_stereo(tracker, now: Callable[[], float], run: str, start_at: float, read_lat_s: float = 0.024,
                 i0: int = 0, i1: Optional[int] = None, record_dir=None):
    """sense_procs source factory ("roplay.rally.replay_live:timed_stereo")."""
    return TimedReplay(tracker, now, run, start_at, read_lat_s, i0, i1)


# --- truth ------------------------------------------------------------------------------------------------------------
def fly_signed(p0, v0, ts, dt: float = 0.001) -> np.ndarray:
    """The ball (gravity + drag, ballistics.DRAG_K; no bounce) at times ts (either side of 0) from (p0, v0) at t = 0:
    the truth fit's flight model (scripts/pp_truth_label.fly_signed, midpoint steps)."""
    ts = np.asarray(ts, float)
    out = np.empty((len(ts), 3))
    for sign, sel in ((1.0, ts >= 0), (-1.0, ts < 0)):
        if not sel.any():
            continue
        tt = np.abs(ts[sel])
        order = np.argsort(tt)
        p, v, t = np.asarray(p0, float).copy(), np.asarray(v0, float).copy(), 0.0
        res = np.empty((len(tt), 3))
        for j in order:
            while t + dt <= tt[j]:
                w = v * sign
                a = -bl.DRAG_K * np.linalg.norm(w) * w
                a[2] -= bl.G
                vm = v + 0.5 * dt * a
                w = vm * sign
                a2 = -bl.DRAG_K * np.linalg.norm(w) * w
                a2[2] -= bl.G
                p = p + dt * vm
                v = v + dt * a2
                t += dt
            res[j] = p + (tt[j] - t) * v
        out[sel] = res
    return out


def _crossing(seg: dict, stamps: np.ndarray, x_plane: float):
    """(t, P, v) where the piece's fitted flight crosses x = x_plane toward the robot, within its frames (+ 0.15 s
    after its last: the plane can lie just past the last frame), or None."""
    t0, t1 = float(stamps[seg["i0"]]), float(stamps[min(seg["i1"], len(stamps) - 1)]) + 0.15
    ts = np.arange(t0, t1, 0.002)
    if len(ts) < 2:
        return None
    P = fly_signed(seg["p0"], seg["v0"], ts - seg["t_ref"])
    j = np.flatnonzero((P[:-1, 0] > x_plane) & (P[1:, 0] <= x_plane))
    if not len(j):
        return None
    j = int(j[0])
    a = (P[j, 0] - x_plane) / (P[j, 0] - P[j + 1, 0])
    return float(ts[j] + a * 0.002), P[j] + a * (P[j + 1] - P[j]), (P[j + 1] - P[j]) / 0.002


def truth_serves(run: str, x_plane: float = PADDLE_PLANE_X) -> List[Dict]:
    """The truth flights that reach the robot's paddle plane: [{"t0": the flight's first frame (its hit's piece), "t_c",
    "P_c" (table m), "v_c", "speed", "pieces"}], in time order. A flight: fit2 pieces at play speed moving toward the
    robot, chained when one starts within CHAIN_GAP_FRAMES of the last (a hit's piece and its bounces); its crossing:
    the first piece's fit that crosses the plane, inside the table's width + 0.5 m and between 0.1 m under and 1 m
    over the top. (A simplified pp_detect_score.play_pieces: no SAM / slow-piece review; good for timing and contact
    error, not for recall.)"""
    d = TRUTH / Path(run).name
    fit = json.loads((d / "fit2.json").read_text())
    stamps = np.load(d / "cands.npz")["stamps"]
    segs = sorted(fit["segments"], key=lambda s: s["i0"])
    out, chain, last_i1 = [], [], -99
    for s in segs:
        if not SERVE_SPEED[0] <= float(s["speed"]) <= SERVE_SPEED[1] or float(s["v0"][0]) > -0.5:
            chain, last_i1 = [], -99
            continue
        chain = chain + [s] if s["i0"] - last_i1 <= CHAIN_GAP_FRAMES else [s]
        last_i1 = s["i1"]
        c = _crossing(s, stamps, x_plane)
        if c is None:
            continue
        t_c, P_c, v_c = c
        if abs(P_c[1]) > bl.TABLE_Y + 0.5 or not -0.1 <= P_c[2] <= 1.0:
            continue
        if out and abs(out[-1]["t_c"] - t_c) < 0.3:  # (the same flight's crossing from two pieces)
            continue
        out.append({"t0": float(stamps[chain[0]["i0"]]), "t_c": t_c, "P_c": P_c.tolist(), "v_c": v_c.tolist(),
                    "speed": float(np.linalg.norm(v_c)), "pieces": [int(x["i0"]) for x in chain]})
    return out


def path_crossing(ts: np.ndarray, ps: np.ndarray, x_plane: float = PADDLE_PLANE_X):
    """(t, P) where a predicted path (times, positions) first crosses x = x_plane toward the robot, or None."""
    j = np.flatnonzero((ps[:-1, 0] > x_plane) & (ps[1:, 0] <= x_plane))
    if not len(j):
        return None
    j = int(j[0])
    a = (ps[j, 0] - x_plane) / (ps[j, 0] - ps[j + 1, 0])
    return float(ts[j] + a * (ts[j + 1] - ts[j])), ps[j] + a * (ps[j + 1] - ps[j])


def live_replay(run: str, calib: dict, T_head: np.ndarray, lead_s: float = 20.0, tick_s: float = 0.01,
                i0: int = 0, i1: Optional[int] = None, tracker_kw: Optional[dict] = None, log=print) -> Dict:
    """The recording through a TrackerProc at its recorded times (module doc). -> {"base", "obs": [[stamp, ready, x, y,
    z, cov 9]] in recording time, "summary" (TrackerProc's), "late_ms" (the source's lateness to its due times, from
    the child's errors only if it fell behind), "wall_s"}."""
    from roplay.rally.sense_procs import TrackerProc

    stereo = str(Path(run) / "stereo")
    idx = [json.loads(x) for x in (Path(stereo) / "index.jsonl").read_text().splitlines()][i0:i1]
    n = len(idx)
    start_at = time.monotonic() + lead_s
    base = start_at - float(idx[0]["stamp"])
    tp = TrackerProc({"calib": calib, "T_head": np.asarray(T_head, float).tolist(),
                      "source": "roplay.rally.replay_live:timed_stereo",
                      "source_kw": {"run": stereo, "start_at": start_at, "i0": i0, "i1": i1},
                      "tracker_kw": dict(tracker_kw or {})}, now=time.monotonic)
    t_wall = time.perf_counter()
    tp.start(timeout=lead_s)
    late_start = time.monotonic() - start_at
    if late_start > 0:
        log(f"[replay] the tracker child came up {late_start:.1f} s after the first pair was due: its first pairs are late")
    obs = []
    end_by = start_at + float(idx[-1]["stamp"]) - float(idx[0]["stamp"]) + 30.0
    try:
        while time.monotonic() < end_by:
            now = time.monotonic()
            for o in tp.poll(now):
                obs.append([float(o.stamp_s) - base, now - base, *np.asarray(o.pos_table_m, float).tolist(),
                            *np.asarray(o.cov_m2, float).ravel().tolist()])
            if tp.frames >= n and not tp.pending:
                break
            if not tp.alive():
                log("[replay] the tracker child died: " + "; ".join(tp.errors[:3]))
                break
            time.sleep(max(0.0, tick_s - (time.monotonic() - now)))
        summ = tp.summary()
    finally:
        tp.stop()
    return {"run": Path(run).name, "pairs": n, "obs": obs, "summary": summ, "child_late_start_s": round(late_start, 3),
            "wall_s": round(time.perf_counter() - t_wall, 1)}
