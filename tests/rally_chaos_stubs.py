"""Stand-ins the rally's sensor processes open in tests (pp-robotpath2, 12-22): a spawned child imports these by name
(`rally_chaos_stubs:...`; tests/ is on the child's sys.path, which it takes from the parent's).

- `chaos_sensors`: SyntheticSensors (empty head depth, empty LiDAR unless a person file) with faults switched by files
  in `ctl`: `delay_<source>` (seconds each read of that source waits: a slow LiDAR), `freeze_<source>` (its stamp
  stops changing: a stuck driver; the file may hold the stamp to stick at);
- `tick_stereo` + `FlightTracker`: the tracker child's source and tracker: pairs at 30 Hz, and the tracker answers
  with the scripted flight in `ctl/flight.npz` (t0 robot s, ts, ps table frame) while one is in the air (no images)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from roplay.rally import sense_procs as SP
from roplay.rally.schemas import BallObservation


class ChaosSensors:
    def __init__(self, inner, ctl: str):
        self.inner, self.ctl = inner, Path(ctl)
        self.frozen: Dict[str, float] = {}

    def joints(self):
        return self.inner.joints()

    def _apply(self, src: str, r):
        d = self.ctl / f"delay_{src}"
        if d.exists():
            try:
                time.sleep(float(d.read_text() or 0.0))
            except (OSError, ValueError):  # (the test removed or is writing it)
                pass
        fz = self.ctl / f"freeze_{src}"
        if fz.exists():  # its content: the stamp to hold (robot s), else the first one seen frozen
            try:
                held = float(fz.read_text())
            except (OSError, ValueError):
                held = r[0]
            return self.frozen.setdefault(src, held), r[1]
        self.frozen.pop(src, None)
        return r

    def head_depth(self):
        return self._apply("head_depth", self.inner.head_depth())

    def lidar(self, name):
        return self._apply(name, self.inner.lidar(name))


def chaos_sensors(now, sources=None, ctl: str = "", **kw):
    return ChaosSensors(SP.SyntheticSensors(now, **kw), ctl)


class FlightTracker:
    """StereoTracker's interface for the tracker child, answering the scripted flight (module doc)."""

    gpu = None

    def __init__(self, rig, T_head, transport_s: float = 0.0, ctl: str = ""):
        self.ctl = Path(ctl)
        self.proc_ms: List[float] = []
        self.seen: List = []
        self._mt = None
        self.flight = None

    def _load(self):
        f = self.ctl / "flight.npz"
        try:
            mt = f.stat().st_mtime_ns
        except OSError:
            return
        if mt != self._mt:
            try:
                with np.load(f) as z:
                    self.flight = (float(z["t0"]), z["ts"].copy(), z["ps"].copy())
                self._mt = mt
            except (OSError, ValueError, KeyError):  # (being written: next pair)
                pass

    def submit(self, stamp, left, right):
        self._load()
        obs = None
        if self.flight is not None:
            t0, ts, ps = self.flight
            u = stamp - t0
            if 0.0 <= u <= ts[-1]:
                p = np.array([np.interp(u, ts, ps[:, k]) for k in range(3)])
                obs = BallObservation(stamp_s=float(stamp), pos_table_m=p, cov_m2=np.eye(3) * 1e-4, confidence=0.9,
                                      source="stereo")
        self.proc_ms.append(2.0)
        self.seen.append((stamp, obs))
        return obs

    def poll(self, now):
        return []


class TickStereo:
    """The tracker child's pair source: a pair every 1/hz s (stamped 10 ms old), no images."""

    def __init__(self, tracker, now, hz: float = 30.0, record_dir=None):
        self.tracker, self.now, self.dt = tracker, now, 1.0 / hz
        self.pairs = self.unpaired = 0
        self.errors: List[str] = []
        self.clock = type("Clock", (), {"domain": "test"})()
        self._stop = threading.Event()
        self._t = None

    def _run(self):
        while not self._stop.wait(self.dt):
            self.tracker.submit(self.now() - 0.01, None, None)
            self.pairs += 1

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(2.0)


def tick_stereo(tracker, now, **kw):
    return TickStereo(tracker, now, **kw)


def write_flight(ctl: str, t0: float, ts: np.ndarray, ps: np.ndarray) -> None:
    tmp = os.path.join(ctl, "flight.tmp.npz")
    np.savez(tmp, t0=np.float64(t0), ts=np.asarray(ts, float), ps=np.asarray(ps, float))
    os.replace(tmp, os.path.join(ctl, "flight.npz"))
