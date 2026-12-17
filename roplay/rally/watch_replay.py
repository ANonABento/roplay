"""Replay a recorded person-watch session (scratchpad watch_rec.py on the Thor: head depth + both LiDARs, each frame
with its sensor stamp, arrival time and joints) through PersonWatch offline, in arrival order, so every watch change is
measured on real data.

    meta, frames = load_recording(run_dir)                 # unique frames (the getters repeat: see below)
    res = replay(watch, frames, check_every_s=0.01)        # each frame processed at its arrival; points(now) checked
    res.false_person_frac(1.1), res.near_clumps(1.1)

The getters return the same frame again until a new one lands (12-15: the recorder saw ~54 Hz head depth for a 30 Hz
camera, ~50 Hz per LiDAR for 10 Hz scans), and the stamp of a repeat differs by microseconds (StampClock's wall offset
is read again on each call), so a frame is one frame when its stamp is within DUP_STAMP_S of the last one.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from roplay.rally.geometry import TableFrame
from roplay.rally.watch_timing import DUP_STAMP_S

SOURCES = ("head_depth", "lidar_front", "lidar_rear")


@dataclass
class Frame:
    source: str
    stamp: float  # robot clock (StampClock), s
    arrival: float  # robot clock when the getter first returned it, s
    data: np.ndarray  # head depth (H, W) uint16 mm, or LiDAR (N, 3) base_link points
    joints: Dict[str, float]
    reads: int = 1  # how many times the getter returned it


def load_recording(run_dir: str, sources=SOURCES, stride: int = 1, t_max: Optional[float] = None,
                   t_min: float = 0.0) -> Tuple[dict, List[Frame]]:
    """meta.json + the unique frames of each source, sorted by arrival. stride: keep every n-th unique frame of each
    source (a quick look); t_min / t_max: only frames arriving in that window (s after the first frame)."""
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    heads = []  # per source: [file, stamp, arrival, reads] of each unique frame (the data is loaded only if kept)
    for src in sources:
        rows: List[list] = []
        for f in sorted(glob.glob(os.path.join(run_dir, f"{src}_*.npz"))):
            z = np.load(f)
            st, ar = float(z["stamp"]), float(z["arrival"])
            if rows and abs(st - rows[-1][1]) < DUP_STAMP_S:
                rows[-1][3] += 1
                continue
            rows.append([f, st, ar, 1])
        heads += [(src, r) for r in rows[::stride]]
    if not heads:
        return meta, []
    t0 = min(r[2] for _, r in heads)
    hi = float("inf") if t_max is None else t_max
    out: List[Frame] = []
    for src, (f, st, ar, n) in heads:
        if t_min <= ar - t0 <= hi:
            z = np.load(f)
            data = z["depth"] if src == "head_depth" else z["points"].astype(float)
            out.append(Frame(src, st, ar, data, json.loads(str(z["joints"])), n))
    out.sort(key=lambda fr: fr.arrival)
    return meta, out


def meta_table(meta: dict) -> TableFrame:
    return TableFrame(np.asarray(meta["table_R"], float), np.asarray(meta["table_t"], float))


@dataclass
class FrameResult:
    source: str
    stamp: float
    arrival: float
    points: List  # PersonPoints from this frame
    proc_ms: float


@dataclass
class ReplayResult:
    shoulder: np.ndarray
    frames: List[FrameResult] = field(default_factory=list)
    checks: List[Tuple[float, float, str]] = field(default_factory=list)  # (now, nearest m, why: "" / "no <src>")

    def false_person_frac(self, near_m: float = 1.1) -> float:
        """Of the checks (watch.points(now) at a steady rate): the share with any point < near_m -- what the sensors
        stage's false_person_frac counts (a silent source reads as a point at the shoulder, so it counts too)."""
        if not self.checks:
            return float("nan")
        return float(np.mean([d < near_m for _, d, _ in self.checks]))

    def stale_frac(self) -> Dict[str, float]:
        n = max(1, len(self.checks))
        out: Dict[str, float] = {}
        for _, _, why in self.checks:
            if why:
                out[why] = out.get(why, 0.0) + 1.0 / n
        return out

    def near_clumps(self, near_m: float = 1.1) -> Dict[str, np.ndarray]:
        """Per source: every frame clump point (table frame) closer than near_m to the shoulder."""
        out: Dict[str, list] = {}
        for fr in self.frames:
            for p in fr.points:
                if np.linalg.norm(p.pos_table_m - self.shoulder) < near_m:
                    out.setdefault(fr.source, []).append(p.pos_table_m)
        return {k: np.array(v) for k, v in out.items()}

    def frame_frac_near(self, near_m: float = 1.1) -> Dict[str, float]:
        """Per source: share of its frames with a clump closer than near_m."""
        out: Dict[str, List[bool]] = {}
        for fr in self.frames:
            out.setdefault(fr.source, []).append(
                any(np.linalg.norm(p.pos_table_m - self.shoulder) < near_m for p in fr.points))
        return {k: float(np.mean(v)) for k, v in out.items()}

    def proc_ms(self) -> Dict[str, Tuple[float, float]]:
        """Per source: (median, p90) ms per frame."""
        out: Dict[str, list] = {}
        for fr in self.frames:
            out.setdefault(fr.source, []).append(fr.proc_ms)
        return {k: (float(np.median(v)), float(np.percentile(v, 90))) for k, v in out.items()}


def replay(watch, frames: List[Frame], check_every_s: float = 0.01,
           paddle: Optional[Callable[[Dict[str, float]], Tuple]] = None) -> ReplayResult:
    """Each frame into the watch at its arrival (update / update_points, as SenseLoop does), watch.points(now)
    checked every check_every_s of arrival time. paddle(joints) -> (blade centre, blade R) in the table frame, or
    (None, None). A frame counts from its arrival (the watch's own processing time is in res.frames[].proc_ms)."""
    import time

    res = ReplayResult(np.asarray(watch.shoulder, float))
    if not frames:
        return res
    pending: List[Tuple[float, Frame]] = []
    t = frames[0].arrival
    i = 0
    while i < len(frames) or pending:
        nxt = frames[i].arrival if i < len(frames) else float("inf")
        if nxt <= t:
            fr = frames[i]
            i += 1
            p, R = paddle(fr.joints) if paddle is not None else (None, None)
            t0 = time.perf_counter()
            if fr.source == "head_depth":
                pts = watch.update(fr.stamp, fr.data, fr.joints, p, R)
            else:
                pts = watch.update_points(fr.source, fr.stamp, fr.data, fr.joints, p, R)
            ms = (time.perf_counter() - t0) * 1e3
            res.frames.append(FrameResult(fr.source, fr.stamp, fr.arrival, pts, ms))
            continue
        if i >= len(frames):
            break
        if not all(np.isfinite(st) for st, _ in watch.latest.values()):  # the stages wait for every source first
            t = frames[i].arrival
            continue
        pts = watch.points(t)
        d = min((float(np.linalg.norm(q.pos_table_m - res.shoulder)) for q in pts), default=float("inf"))
        why = next((q.name for q in pts if q.name.startswith("no ")), "")
        res.checks.append((t, d, why))
        t += check_every_s
    return res


def record_watch(sensors, out_dir, meta: dict, now: Callable[[], float], until: Callable[[], bool],
                 poll_s: float = 0.01) -> Dict[str, int]:
    """Write the watch's inputs in this module's format until `until()`: each new head depth frame and LiDAR scan
    (sensors: GdkSensors-like: joints(), head_depth(), lidar(name) -> (stamp, data) or None) with its stamp, its
    arrival (now()) and the joints read with it; meta.json first (table_R / table_t / corners / joints / label).
    Read-only. scripts/watch_rec.py and play_rally_robot.py sensors --record-watch use it."""
    import time
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta))
    last: Dict[str, float] = {}
    n = {k: 0 for k in SOURCES}
    while not until():
        j = sensors.joints()
        for src in SOURCES:
            r = sensors.head_depth() if src == "head_depth" else sensors.lidar(src)
            if r is None or r[0] == last.get(src):
                continue
            last[src] = r[0]
            n[src] += 1
            kw = {"depth": r[1]} if src == "head_depth" else {"points": np.asarray(r[1], np.float32)}
            np.savez(out / f"{src}_{n[src]:05d}.npz", stamp=r[0], arrival=now(), joints=json.dumps(j), **kw)
        time.sleep(poll_s)
    return n

