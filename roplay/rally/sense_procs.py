"""The ball tracker and the person watch in their own processes (12-16), beside the rally's control process.

Why (robot 1, 12-15, `play_rally_robot.py sensors`): the tracker and the watch shared one Python process with the
control loop's machinery. Watch alone 86 % of a core, watch + tracker 121 % (one GIL: the process could not use more),
tracker p90 48-54 ms against a 25 ms bar, 24.4-24.7 pairs/s against 25. We have three Thor cores (11-13, vendor
perfguard), ~0.9 of one taken by vendor work. Each sensor now runs in its own process (no GIL shared with the control
loop or each other); only small results cross:

- the watch (12-16 pp7: one process per source, `watch_groups`, so head depth never waits behind a LiDAR sweep):
  per source update, the source's stamp and its nearest MAX_POINTS person points (table frame) -- the
  arm gate's rule (`SafetyGate.person`: any point inside the reach) and the speed watch (the nearest point) only need
  the nearest ones; ~220 bytes a record;
- the tracker: per stereo pair, the stamp, the processing time and the observation (position, covariance) or none;
  ~140 bytes.

Handoff: a one-way pipe of fixed-size records (`os.pipe` from mp.Pipe(duplex=False)), written non-blocking by the
child (a record is far under PIPE_BUF, so each write is atomic; a full pipe drops the record and counts it), read
non-blocking by the parent when the control loop asks (`points(now)` / `poll(now)`): no reader thread in the control
process, no frames over pickle. Not shared memory: a seqlock in numpy has no memory barrier, and the Thor's ARM cores
reorder stores; a pipe write is a syscall, so ordering comes free at ~10 us a record (measured: `handoff_latency`).

Fail safe (the stop path keeps its timing): the watch's sensor stamps travel unchanged, so the existing rule holds
(any source older than keep_s = a point at the shoulder = no motion). On top: a dead watch process reads as a point
at the shoulder at once (exit code checked on every read), and a live one whose heartbeat is older than keep_s reads
the same (hung). The tracker failing only loses balls (the rally holds), as a camera stall does today. A dead (or
hung watch) child is restarted within a small budget, the watch reading as a stop until the new child sends fresh
frames (roplay.rally.sense_restart, 12-22).

Clock: CLOCK_MONOTONIC is system-wide, so the child's robot clock is `time.monotonic() - off` with the parent's
offset; stamps and the handoff time mean the same thing on both sides.

On the robot each child opens its own GDK (`gdk_sensors` / `gdk_stereo`: as the console's feed process does). On the
Mac the same processes run from the 12-15 recordings (`replay_sensors` / `replay_stereo`): the budget harness and the
tests (tests/test_rally_sense_procs.py).
"""

from __future__ import annotations

import errno
import importlib
import multiprocessing as mp
import os
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from roplay.rally.schemas import BallObservation, PersonPoint

MAX_POINTS = 16  # nearest person points kept per source update (a clump gives one; 12-15 debug runs: <= 6 clumps)
HEARTBEAT_S = 0.05  # the watch child says it is alive this often even with nothing new
POLL_S = 0.002  # a child's sleep when no sensor had anything new (adds <= 2 ms to the stop path; the 12-15 loop
#                 polled with no sleep and copied the depth frame each turn)
START_TIMEOUT_S = 90.0  # the watch child builds the robot model's self filter (~10 s on the Thor) before it is ready
READ_S = 0.02  # the parent's tracker reader wakes this often (the control loop's poll reads at its own 100 Hz too)
STATS_S = 0.5  # the tracker child's counters (pairs, unpaired, errors, drops) this often
# the sensor processes' nice: the control loop (100 Hz, the HAL's 15 ms watchdog, ~0.2 core) wins any wakeup race with
# them; CFS still gives them ~2 / 3 of a contested core each. 12-16 Mac container, 3 cores + a 0.9-core vendor
# stand-in, sensors only: control ticks over 15 ms 47 -> see pp6_compute_REPORT.md
SENSE_NICE = int(os.environ.get("ROPLAY_SENSE_NICE", "3"))
_RING = 4096  # stats lists kept (proc_ms, handoff_ms): ~80 s of tracker frames
# the parent's pump thread drains each child's pipe this often, so a parent busy elsewhere (a prompt, a long step) never
# lets the pipe fill: a full pipe drops the child's NEWEST records (its non-blocking write) and the first read after it
# reads only stale ones -- "watch process silent" (12-16 robot: take's glide stopped 15.9 s after its prompt; the
# sensors stage's watch_age p99 37-44 s and its 0.00 m "person" at the shoulder). The pipe holds 64 KiB / REC_SIZE
# (>= 128) records: ~2.5 s of a watch child's; a pump every 50 ms keeps it near empty
PUMP_S = 0.05
PUMP_KEEP = 4096  # records kept between the parent's reads (the oldest dropped): ~80 s of a watch child's

# records: kind (u8), seq (u32), stamp (robot s), sent (robot s), proc_ms (f32), then per kind
K_READY, K_ERROR, K_WATCH, K_HEART, K_FRAME, K_STATS, K_MASK = 1, 2, 3, 4, 5, 6, 7
HDR = struct.Struct("<BIddf")
HEART_REC = struct.Struct(HDR.format + "f")  # + the child's joint record's worst spacing (s; SenseLoop.record.gap_s)
MASK_REC = struct.Struct(HDR.format + "B300s")  # + the empty-scene capture's verdict (ok) and why (scene_mask)
# + source index, n points, xyz table frame, then each point's clump sphere: centre xyz + radius (inf: unknown)
WATCH_REC = struct.Struct(HDR.format + "BH" + "f" * (3 * MAX_POINTS) + "f" * (4 * MAX_POINTS))
FRAME_REC = struct.Struct(HDR.format + "B" + "d" * 12)  # + found, position (3), covariance (9)
STATS_REC = struct.Struct(HDR.format + "IIII16s")  # + pairs, unpaired, errors, dropped, clock domain
ERROR_REC = struct.Struct(HDR.format + "200s")
REC_SIZE = max(WATCH_REC.size, FRAME_REC.size, STATS_REC.size, ERROR_REC.size, HEART_REC.size, MASK_REC.size)  # every record padded to this
assert REC_SIZE <= 512  # PIPE_BUF on macOS (4096 on Linux): one write is one atomic record


def _pad(b: bytes) -> bytes:
    return b + bytes(REC_SIZE - len(b))


def _pctl(xs, q) -> Optional[float]:
    return round(float(np.percentile(xs, q)), 2) if len(xs) else None


def _push(lst: List[float], x: float) -> None:
    lst.append(x)
    if len(lst) > 2 * _RING:
        del lst[:_RING]


def _resolve(path: str) -> Callable:
    mod, name = path.split(":")
    return getattr(importlib.import_module(mod), name)


# --- child side ---------------------------------------------------------------------------------------
class _Writer:
    """The child's end: fixed-size records, non-blocking (a full pipe drops the record and counts it)."""

    def __init__(self, conn, off: float):
        self.fd, self.off = conn.fileno(), off
        self._conn = conn  # kept: the Connection owns the fd
        os.set_blocking(self.fd, False)
        self.seq = self.dropped = 0
        self.lock = threading.Lock()  # the tracker child writes from its source thread and its stats loop

    def now(self) -> float:
        return time.monotonic() - self.off

    def send(self, st: struct.Struct, kind: int, stamp: float, proc_ms: float, *rest) -> None:
        with self.lock:
            self.seq += 1
            b = _pad(st.pack(kind, self.seq & 0xFFFFFFFF, stamp, self.now(), proc_ms, *rest))
            try:
                os.write(self.fd, b)
            except BlockingIOError:
                self.dropped += 1
            except OSError as e:  # the parent went away: nothing to report to
                if e.errno in (errno.EPIPE, errno.EBADF):
                    raise SystemExit(0)
                raise

    def error(self, text: str) -> None:
        self.send(ERROR_REC, K_ERROR, self.now(), 0.0, text.encode()[:200])


def _child_setup(spec: Dict[str, Any]) -> None:
    if spec.get("nice"):
        os.nice(int(spec["nice"]))  # lower priority than the control process (a process may raise its own nice)
    for p in spec.get("sys_path", []):
        if p not in sys.path:
            sys.path.insert(0, p)
    for k, v in spec.get("env", {}).items():
        os.environ.setdefault(k, v)


def _child_mask(spec: Dict[str, Any], sensors, watch, paddle, w: "_Writer") -> None:
    """The watch child's empty-scene mask: learned (spec capture_s, once, before READY: the mask lives where the frames
    are; refused -> no mask, the still clutter then reads as a person) and saved for a restart (mask_file), or a
    restarted child's reload of it (mask_load: never re-learned, somebody is likely near now). Sends the verdict."""
    from roplay.rally.robot_rig import capture_scene_mask
    from roplay.rally.sense_restart import load_mask, save_mask

    if spec.get("capture_s") is not None:
        ok, why = capture_scene_mask(sensors, watch, paddle, w.now, time.sleep, secs=float(spec["capture_s"]))
        if ok and spec.get("mask_file"):
            save_mask(spec["mask_file"], watch.scene_mask)
    elif spec.get("mask_load"):
        watch.scene_mask = load_mask(spec["mask_load"])
        ok = watch.scene_mask is not None
        why = "reloaded after a restart" if ok else "no mask was learned before the restart"
    else:
        return
    w.send(MASK_REC, K_MASK, w.now(), 0.0, int(ok), why.encode()[:300])


def _watch_main(conn, spec: Dict[str, Any]) -> None:
    """The person watch process: its own sensors, PersonWatch and paddle kinematics; results down the pipe."""
    _child_setup(spec)
    w = _Writer(conn, spec["off"])
    try:
        from roplay.rally.geometry import TableFrame
        from roplay.rally.robot_rig import SenseLoop, blade_from, paddle_at, paddle_geometry

        srcs = tuple(spec["sources"])  # this child's sources (WatchProc: one source per child by default)
        sensors = _resolve(spec["sensors"])(now=w.now, sources=srcs, **spec.get("sensors_kw", {}))
        if spec.get("max_hz"):
            sensors = Throttled(sensors, float(spec["max_hz"]))
        table = TableFrame(np.asarray(spec["table"][0], float), np.asarray(spec["table"][1], float))
        joints = sensors.joints()
        _, kin, gate = paddle_geometry(joints, table)
        watch = _resolve(spec["watch"])(gate.shoulder_table, table, spec.get("keep_s"), srcs)
        # now=w.now: the joints are recorded with their robot-clock times, so each frame is placed with the joints at
        # its capture and a LiDAR scan with the joints across its span (joints_window; watch_timing rule 3)
        sense = SenseLoop(sensors, watch, blade_from(kin, table, sensors.joints), lidars=tuple(
            s for s in srcs if s != "head_depth"), paddle_at=paddle_at(kin, table), now=w.now,
            head="head_depth" in srcs)
        _child_mask(spec, sensors, watch, paddle_at(kin, table), w)
    except BaseException as e:  # noqa: BLE001 -- reported; the parent then reads the watch as dead (= stop)
        w.error(f"start: {type(e).__name__}: {e}")
        return
    names = list(srcs)
    index = list(spec.get("index", range(len(names))))  # each source's index in the parent's list
    w.send(HDR, K_READY, w.now(), 0.0)
    sent: Dict[str, float] = {}
    last_hb = 0.0
    while True:
        t0 = time.perf_counter()
        try:
            sense.step()
        except Exception as e:  # noqa: BLE001 -- keep watching; a silent source fails closed anyway
            w.error(f"{type(e).__name__}: {e}")
            time.sleep(0.05)
        new = False
        for i, src in enumerate(names):
            stamp, pts = watch.latest.get(src, (-np.inf, []))
            if stamp == sent.get(src) or not np.isfinite(stamp):
                continue
            sent[src], new = stamp, True
            pos = np.array([p.pos_table_m for p in pts], float).reshape(-1, 3)
            sph = np.array([list(p.centre_table_m if p.centre_table_m is not None else (0.0, 0.0, 0.0)) + [p.radius_m]
                            for p in pts], float).reshape(-1, 4)
            if len(pos) > MAX_POINTS:  # the nearest to the shoulder: the gate's and the speed watch's rule
                keep = np.argsort(np.linalg.norm(pos - watch.shoulder, axis=1))[:MAX_POINTS]
                pos, sph = pos[keep], sph[keep]
            flat = np.zeros(3 * MAX_POINTS, np.float32)
            flat[:pos.size] = pos.ravel()
            fs = np.full(4 * MAX_POINTS, np.inf, np.float32)
            fs[:sph.size] = sph.ravel()
            ms = watch.proc_ms[-1] if watch.proc_ms else 0.0
            w.send(WATCH_REC, K_WATCH, float(stamp), float(ms), index[i], len(pos), *flat, *fs)
        if len(watch.proc_ms) > 2 * _RING:
            del watch.proc_ms[:_RING]
        now = w.now()
        if now - last_hb >= HEARTBEAT_S:
            last_hb = now
            w.send(HEART_REC, K_HEART, now, (time.perf_counter() - t0) * 1e3, sense.record.gap_s())
        if not new:
            time.sleep(POLL_S)


def _tracker_main(conn, spec: Dict[str, Any]) -> None:
    """The ball tracker process: its own stereo source and StereoTracker; one record per pair down the pipe."""
    _child_setup(spec)
    w = _Writer(conn, spec["off"])
    try:
        from roplay.rally.stereo import StereoRig, StereoTracker

        rig = StereoRig.from_calib(spec["calib"])
        make = _resolve(spec["tracker"]) if spec.get("tracker") else StereoTracker  # (tests: a stand-in tracker)
        tracker = make(rig, np.asarray(spec["T_head"], float), transport_s=spec.get("transport_s", 0.0),
                       **spec.get("tracker_kw", {}))
        g = tracker.gpu  # pp7: which pixel path this child runs (the log shows whether the GPU path came up)
        print(f"[rally-tracker] pixel path: {'cpu' if g is None else 'gpu'}"
              + (f" (fused kernel {g.fused}, sleeping waits {g.sleep_waits})" if g is not None else ""),
              file=sys.stderr, flush=True)
        pub = _PublishingTracker(tracker, w)
        src = _resolve(spec["source"])(pub, now=w.now, **spec.get("source_kw", {}))
    except BaseException as e:  # noqa: BLE001
        w.error(f"start: {type(e).__name__}: {e}")
        return
    w.send(HDR, K_READY, w.now(), 0.0)
    src.start()
    n_err = 0
    try:
        while True:
            time.sleep(STATS_S)
            errs = list(getattr(src, "errors", []) or [])
            for e in errs[n_err:n_err + 3]:
                w.error(str(e))
            n_err = len(errs)
            dom = getattr(getattr(src, "clock", None), "domain", "unknown")
            w.send(STATS_REC, K_STATS, w.now(), 0.0, src.pairs, src.unpaired, len(errs), w.dropped,
                   dom.encode()[:16])
    finally:
        src.stop()


class _PublishingTracker:
    """StereoTracker for the source thread: submit -> the tracker -> one record down the pipe."""

    def __init__(self, tracker, writer: _Writer):
        self.t, self.w = tracker, writer

    def submit(self, stamp, left, right):
        obs = self.t.submit(stamp, left, right)
        ms = self.t.proc_ms[-1]
        if len(self.t.proc_ms) > 2 * _RING:  # the child runs for hours: keep its lists bounded
            del self.t.proc_ms[:_RING]
            del self.t.seen[:_RING]
        if obs is None:
            self.w.send(FRAME_REC, K_FRAME, stamp, ms, 0, *([0.0] * 12))
        else:
            self.w.send(FRAME_REC, K_FRAME, stamp, ms, 1, *np.asarray(obs.pos_table_m, float).ravel(),
                        *np.asarray(obs.cov_m2, float).ravel())
        return obs

    def poll(self, now):  # the child's own poll is never read; kept empty so its pending list doesn't grow
        return self.t.poll(now)


# --- parent side --------------------------------------------------------------------------------------
class _Child:
    """A spawned child and the parent's non-blocking reading end."""

    def __init__(self, target, spec: Dict[str, Any], now: Callable[[], float], name: str):
        self.now = now
        spec = dict(spec, off=time.monotonic() - now())
        spec.setdefault("nice", SENSE_NICE)
        spec.setdefault("sys_path", [p for p in sys.path if p])
        ctx = mp.get_context("spawn")  # the robot process has threads (GDK): never fork it
        r, wconn = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=target, args=(wconn, spec), daemon=True, name=name)
        self.proc.start()
        wconn.close()  # the child holds its own copy: EOF here when it dies
        self._conn = r
        self.fd = r.fileno()
        os.set_blocking(self.fd, False)
        self._buf = b""
        self.errors: List[str] = []
        self.ready = False
        self.handoff_ms: List[float] = []
        self.eof = False
        self._q: "deque[Tuple[int, bytes, float]]" = deque(maxlen=PUMP_KEEP)
        self._lock = threading.Lock()
        self._pump_stop = threading.Event()
        threading.Thread(target=self._pump, daemon=True, name=f"{name}-pump").start()

    def _pump(self) -> None:
        while not self.eof and not self._pump_stop.wait(PUMP_S):
            with self._lock:
                self._drain()

    def records(self) -> List[Tuple[int, bytes, float]]:
        """Every whole record waiting: [(kind, record, received robot time)] -- what the pump kept plus what is in the
        pipe now (each stamped when it left the pipe)."""
        with self._lock:
            self._drain()
            out = list(self._q)
            self._q.clear()
        return out

    def _drain(self) -> None:
        """Read the pipe dry and parse every whole record into the queue (the caller holds the lock)."""
        while not self.eof:
            try:
                b = os.read(self.fd, 64 * REC_SIZE)
            except BlockingIOError:
                break
            except OSError:
                self.eof = True
                break
            if not b:
                self.eof = True
                break
            self._buf += b
            if len(b) < 64 * REC_SIZE:
                break
        if len(self._buf) >= REC_SIZE:
            t = self.now()
            n = len(self._buf) // REC_SIZE
            for i in range(n):
                rec = self._buf[i * REC_SIZE:(i + 1) * REC_SIZE]
                kind = rec[0]
                if kind == K_ERROR:
                    self.errors.append(ERROR_REC.unpack(rec[:ERROR_REC.size])[-1].rstrip(b"\0").decode(errors="replace"))
                    if len(self.errors) > 1000:
                        del self.errors[:500]
                    continue
                if kind == K_READY:
                    self.ready = True
                sent = HDR.unpack(rec[:HDR.size])[3]
                _push(self.handoff_ms, (t - sent) * 1e3)
                self._q.append((kind, rec, t))
            self._buf = self._buf[n * REC_SIZE:]

    def wait_ready(self, timeout: float, drain: Callable[[], None]) -> None:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end and not self.ready:
            drain()
            if self.errors and not self.ready and self.errors[-1].startswith("start:"):
                raise RuntimeError(f"{self.proc.name}: {self.errors[-1]}")
            if not self.proc.is_alive() and not self.ready:
                drain()
                raise RuntimeError(f"{self.proc.name} died while starting: {self.errors[-1:] or self.proc.exitcode}")
            time.sleep(0.02)
        drain()  # the pump may have seen READY first: the records it queued with it (the mask's verdict) are read now
        if not self.ready:
            raise RuntimeError(f"{self.proc.name} not ready in {timeout:.0f} s")

    def alive(self) -> bool:
        return not self.eof and self.proc.exitcode is None

    def stop(self) -> None:
        self._pump_stop.set()
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc.join(timeout=3.0)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(timeout=1.0)


def watch_groups(sources: List[str]) -> List[List[str]]:
    """The watch's sources split over processes: one source per process (12-16 robot budget). In one process the
    sources queued behind each other: a head depth update (p50 27 / p90 46-51 ms on the Thor) waited behind both
    LiDARs' (each ~the same), so head depth aged past its 0.16 s keep on 12-14 % of control ticks while the process sat
    at 96 % of one core (30 + 2 x 10 frames/s x ~27 ms = 1.35 cores of work offered). Alone, each source's age is its own
    latency + at most one of its own updates; we have 8 cores (user.slice 3-7,11-13). `spec["groups"]` overrides."""
    return [[s] for s in sources]


class _WatchChild:
    """One watch process (its sources, its heartbeat) and what the parent has heard from it."""

    def __init__(self, child: _Child, sources: List[str], keep: Dict[str, float], spec: Optional[Dict[str, Any]] = None,
                 max_restarts: Optional[int] = None):
        from roplay.rally.sense_restart import Restarts

        self.child, self.sources = child, sources
        self.keep_s = max(keep[k] for k in sources)  # its heartbeat limit: its loosest source's keep
        self.last_heart = -np.inf
        self.scene_mask: Optional[Tuple[bool, str]] = None
        self.loop_ms: List[float] = []
        self.spec = spec or {}  # what it was started with (a restart reuses it: sense_restart)
        self.restarts = Restarts(f"watch {'+'.join(sources)}", max_restarts)
        self.fresh = True  # False from a restart until each source sent a frame stamped after it
        self.restarted_at = -np.inf
        self.fresh_src: set = set()
        self.started_at = -np.inf

    @property
    def name(self) -> str:
        return "+".join(self.sources)


class WatchProc:
    """The person watch in its own processes (one per source group, `watch_groups`), read through PersonWatch's
    interface (`points(now)`, `latest`, `shoulder`, `keep_s`, `proc_ms`) and SenseLoop's (`start`, `stop`, `step`,
    `errors`), so the rally, the gate's speed watch and the stage scripts use it unchanged. Points cross as the nearest
    MAX_POINTS per source update; each child has its own sensor handle and processes only each source's newest frame.

    spec: sensors ("module:function", called in each child as f(now=..., sources=(its sources), **sensors_kw) ->
    GdkSensors-like), table (R, t), sources, keep_s (None: each source's own, watch_timing; a number or {source: s} as
    PersonWatch takes); watch ("module:function" building the PersonWatch: default `make_watch`); capture_s (optional:
    each child learns its sources' empty-scene mask for this long before it is ready; `scene_mask` then holds (ok, why),
    ok only if every child's was); groups (optional: [[source, ...], ...], default one source per process).

    Fail closed, per child: any child dead, or silent longer than its sources' loosest keep = a point at the shoulder
    (no motion), on top of PersonWatch's own age rules on the sensor stamps that crossed (a source older than its keep
    = a stop; every point pulled toward the shoulder by v_h x its age: watch_timing rules 1-2). `age` (per source,
    stamp -> received here) and `record.gap_s()` (the children's joint records) feed the watch_age lines."""

    def __init__(self, spec: Dict[str, Any], shoulder: np.ndarray, now: Callable[[], float]):
        from roplay.rally.geometry import TableFrame
        from roplay.rally.head_depth import PersonWatch

        spec = dict(spec)
        spec.setdefault("watch", "roplay.rally.sense_procs:make_watch")
        self.spec, self.shoulder, self.now = spec, np.asarray(shoulder, float), now
        self.sources = list(spec["sources"])
        self.groups = [list(g) for g in (spec.get("groups") or watch_groups(self.sources))]
        flat = [k for g in self.groups for k in g]
        if sorted(flat) != sorted(self.sources):
            raise ValueError(f"watch groups {self.groups} must hold each of {self.sources} once")
        table = TableFrame(np.asarray(spec["table"][0], float), np.asarray(spec["table"][1], float))
        self._rule = PersonWatch(self.shoulder, table, keep_s=spec.get("keep_s"), sources=tuple(self.sources), gpu=False)
        self.keep, self.keep_s = self._rule.keep, self._rule.keep_s  # per source; keep_s the loosest
        self._latest: Dict[str, Tuple[float, List[PersonPoint]]] = {k: (-np.inf, []) for k in self.sources}
        self._age: Dict[str, List[float]] = {}
        self._ms_by: Dict[str, List[float]] = {}
        self._record = _JointGap()
        self.proc_ms: List[float] = []
        self.nearest: List[Tuple[float, float]] = []
        self.kids: List[_WatchChild] = []
        self.dead_reads = 0
        self._lock = threading.RLock()  # step (the control loop) vs a restart's swap (the supervisor thread)
        self._sup_stop = threading.Event()
        self._sup: Optional[threading.Thread] = None
        self._mask_dir: Optional[str] = None
        self._start_timeout = START_TIMEOUT_S

    # SenseLoop's interface
    def start(self, timeout: float = START_TIMEOUT_S) -> "WatchProc":
        import tempfile

        keep_spec = self.spec.get("keep_s")
        self._start_timeout = timeout
        self._mask_dir = tempfile.mkdtemp(prefix="rally-watch-mask-")  # each child's learned mask, for a restart
        for g in self.groups:  # all spawned first: they build their self filters side by side
            sub = dict(self.spec, sources=g, index=[self.sources.index(k) for k in g],
                       keep_s=({k: self.keep[k] for k in g} if isinstance(keep_spec, dict) else keep_spec),
                       mask_file=os.path.join(self._mask_dir, f"{'+'.join(g)}.npz"))
            self.kids.append(_WatchChild(_Child(_watch_main, sub, self.now, f"rally-watch-{'+'.join(g)}"), g,
                                         self.keep, sub, self.spec.get("restarts")))
        try:
            for k in self.kids:
                k.child.wait_ready(timeout, self.step)
        except BaseException:
            self.stop()
            raise
        t = self.now()
        for k in self.kids:
            k.last_heart = k.started_at = t
        if any(k.restarts.max_n > 0 for k in self.kids):
            self._sup = threading.Thread(target=self._supervise_loop, name="rally-watch-supervise", daemon=True)
            self._sup.start()
        return self

    def stop(self) -> None:
        self._sup_stop.set()
        if self._sup is not None:
            self._sup.join(5.0)
        if self.kids:
            self.step()
        for k in self.kids:
            k.child.stop()
        if self._mask_dir:
            import shutil

            shutil.rmtree(self._mask_dir, ignore_errors=True)

    # --- restarts (sense_restart): the supervisor thread, never the control loop, spawns -----------------------
    def _supervise_loop(self) -> None:
        from roplay.rally.sense_restart import SUPERVISE_S

        while not self._sup_stop.wait(SUPERVISE_S):
            self.step()  # (the heartbeats read now: the control process may be busy elsewhere, e.g. a library build)
            for kid in list(self.kids):
                try:
                    self._supervise(kid, self.now())
                except Exception as e:  # noqa: BLE001 -- logged; the child stays down = a stop (fail closed)
                    kid.restarts._log(self.now(), "restart failed", why=f"{type(e).__name__}: {e}")
                    kid.restarts.at = None

    def _supervise(self, kid: "_WatchChild", now: float) -> None:
        from roplay.rally.sense_restart import HUNG_KILL_S

        ch = kid.child
        if ch.alive():
            hung = kid.fresh and now - kid.last_heart > HUNG_KILL_S
            never_ready = not ch.ready and now - kid.started_at > self._start_timeout
            if not (hung or never_ready):
                return
            ch.stop()  # (it already reads as a stop: silent past its keep, or not fresh)
            kid.restarts.died(now, f"silent {now - kid.last_heart:.1f} s: killed" if hung else "never ready: killed")
            return
        kid.restarts.died(now, f"exit {ch.proc.exitcode}; {(ch.errors or ['no error sent'])[-1][:120]}")
        if not kid.restarts.due(now):
            return
        new = _Child(_watch_main, dict(kid.spec, capture_s=None, mask_load=kid.spec.get("mask_file")), self.now,
                     f"rally-watch-{kid.name}")
        with self._lock:
            kid.fresh, kid.fresh_src = False, set()  # (first: a reader between these lines still sees a stop)
            kid.restarted_at = kid.started_at = kid.last_heart = self.now()
            old, kid.child = kid.child, new
            for s in kid.sources:  # nothing the dead child said is used again
                self._latest[s] = (-np.inf, [])
        old.stop()
        kid.restarts.spawned(now)

    def restart_summary(self) -> Dict[str, Any]:
        return {k.name: k.restarts.summary() for k in self.kids}

    @property
    def child(self) -> Optional[_Child]:
        """The first child (the head depth's by default): kept for callers of the one-process watch."""
        return self.kids[0].child if self.kids else None

    def pids(self) -> Dict[str, int]:
        return {f"watch_{k.name}": k.child.proc.pid for k in self.kids}

    @property
    def errors(self) -> List[str]:
        return [f"{k.name}: {e}" for k in self.kids for e in k.child.errors]

    @property
    def handoff_ms(self) -> List[float]:
        return [x for k in self.kids for x in k.child.handoff_ms]

    @property
    def loop_ms(self) -> List[float]:
        return [x for k in self.kids for x in k.loop_ms]

    @property
    def scene_mask(self) -> Optional[Tuple[bool, str]]:
        """(ok, why) once every child has learned its mask (ok only if all did); None before."""
        got = [k.scene_mask for k in self.kids]
        if not got or any(m is None for m in got):
            return None
        if len(got) == 1:
            return got[0]
        return all(m[0] for m in got), "; ".join(f"{k.name}: {k.scene_mask[1]}" for k in self.kids)

    def step(self) -> None:
        """Read whatever the children sent (the control loop calls this through points / latest)."""
        with self._lock:
            for kid in self.kids:
                self._step_kid(kid)

    def _step_kid(self, kid: "_WatchChild") -> None:
        for kind, rec, t in kid.child.records():
            if kind == K_WATCH:
                v = WATCH_REC.unpack(rec[:WATCH_REC.size])
                stamp, ms, i, n = v[2], v[4], v[5], v[6]
                src = self.sources[i]
                pos = np.asarray(v[7:7 + 3 * n], float).reshape(n, 3)
                o = 7 + 3 * MAX_POINTS
                sph = np.asarray(v[o:o + 4 * n], float).reshape(n, 4)
                self._latest[src] = (stamp, [PersonPoint(stamp, p, "body", c[:3] if np.isfinite(c[3]) else None,
                                                         float(c[3])) for p, c in zip(pos, sph)])
                _push(self.proc_ms, ms)
                _push(self._ms_by.setdefault(src, []), ms)
                _push(self._age.setdefault(src, []), t - stamp)
                if n:
                    self.nearest.append((stamp, float(np.min(np.linalg.norm(pos - self.shoulder, axis=1)))))
                    if len(self.nearest) > 2 * _RING:
                        del self.nearest[:_RING]
                kid.last_heart = max(kid.last_heart, v[3])
                if not kid.fresh and stamp > kid.restarted_at:  # a restarted child: a frame taken after the restart
                    kid.fresh_src.add(src)
                    if kid.fresh_src >= set(kid.sources):
                        kid.fresh = True
                        kid.restarts.recovered(self.now())
            elif kind == K_HEART:
                v = HEART_REC.unpack(rec[:HEART_REC.size])
                kid.last_heart = max(kid.last_heart, v[3])
                _push(kid.loop_ms, v[4])
                self._record.note(v[5])
            elif kind == K_MASK:
                v = MASK_REC.unpack(rec[:MASK_REC.size])
                kid.scene_mask = (bool(v[5]), v[6].rstrip(b"\0").decode(errors="replace"))

    @property
    def age(self) -> Dict[str, List[float]]:
        """SenseLoop.age's counterpart: per source, each update's stamp -> received here (s)."""
        self.step()
        return self._age

    @property
    def record(self) -> "_JointGap":
        """SenseLoop.record's counterpart: `gap_s()`, the children's joint records' worst spacing."""
        self.step()
        return self._record

    @property
    def last_heart(self) -> float:
        """The stalest child's last word (robot s): the watch is only as alive as its quietest process."""
        return min((k.last_heart for k in self.kids), default=-np.inf)

    def healthy(self, now: float) -> Optional[str]:
        """None, or why the watch must read as a stop: a process died, or one's heartbeat is older than its keep."""
        if not self.kids:
            return "watch process not started"
        for k in self.kids:
            if not k.child.alive():
                return f"watch process dead ({k.name})"
            if not k.fresh:  # restarted (sense_restart): a stop until each of its sources sent a frame taken after it
                return f"watch process restarting ({k.name})"
            if now - k.last_heart > k.keep_s:
                return f"watch process silent {now - k.last_heart:.2f} s ({k.name})"
        return None

    def reset_stats(self) -> None:
        self.step()
        self.proc_ms.clear()
        self._ms_by.clear()
        self._age.clear()
        self._record = _JointGap()
        self.dead_reads = 0
        for k in self.kids:
            k.loop_ms.clear()
            k.child.handoff_ms.clear()

    # PersonWatch's interface
    @property
    def latest(self) -> Dict[str, Tuple[float, List[PersonPoint]]]:
        self.step()
        if self.healthy(self.now()) is not None:
            return {k: (-np.inf, []) for k in self.sources}
        return dict(self._latest)

    @property
    def ball_source(self):
        """PersonWatch.ball_source on the parent's rule (the tracker's history lives in this process)."""
        return self._rule.ball_source

    @ball_source.setter
    def ball_source(self, f) -> None:
        self._rule.ball_source = f

    def points(self, now: float) -> List[PersonPoint]:
        self.step()
        why = self.healthy(now)
        if why is not None:
            self.dead_reads += 1
            return [PersonPoint(now, self.shoulder.copy(), why)]
        self._rule.latest = self._latest  # PersonWatch's own rules on the stamps that crossed: per-source keep, age pull
        return self._rule.points(now)

    def summary(self) -> Dict[str, Any]:
        ho = self.handoff_ms
        return {"pid": self.child.proc.pid if self.child else None, "pids": self.pids(),
                "watch_ms_p50": _pctl(self.proc_ms, 50), "watch_ms_p90": _pctl(self.proc_ms, 90),
                "watch_ms_by_source": {k: [_pctl(v, 50), _pctl(v, 90)] for k, v in self._ms_by.items()},
                "loop_ms_p90": _pctl(self.loop_ms, 90), "handoff_ms_p50": _pctl(ho, 50), "handoff_ms_p90": _pctl(ho, 90),
                "updates": len(self.proc_ms), "errors": self.errors[:5], "dead_reads": self.dead_reads,
                "restarts": self.restart_summary()}


class _JointGap:
    """SenseLoop.record's `gap_s()` on the parent's side: the worst spacing of the child's joint record seen since the
    last reset (from its heartbeats); inf until one arrives (the self_filter_registration line is then left out)."""

    def __init__(self):
        self.worst = float("inf")

    def note(self, gap: float) -> None:
        if np.isfinite(gap):
            self.worst = gap if not np.isfinite(self.worst) else max(self.worst, gap)

    def gap_s(self) -> float:
        return self.worst


def make_watch(shoulder_table, table, keep_s, sources):
    """The PersonWatch the child runs (the same construction as play_rally_robot.person_watch)."""
    from roplay.rally.head_depth import PersonWatch, _robot

    _robot().self_filter  # built before the loop (~10 s on the Thor), or the first frames wait for it
    watch = PersonWatch(shoulder_table, table, keep_s=keep_s, sources=sources)
    watch.warm()  # the GPU engine (CUDA context, tables, kernels) before READY too (roplay.rally.watch_gpu)
    return watch


class TrackerProc:
    """The ball tracker in its own process, read through StereoTracker's interface (`poll(now)`, `seen`,
    `proc_ms`, `frames`, `found`) and the stereo source's (`start`, `stop`, `pairs`, `unpaired`, `clock.domain`,
    `errors`): rig.stereo returns it as both. An observation is ready at stamp + transport + processing time, as
    in-process (StereoTracker.submit), and never before it arrived.

    spec: calib (intrinsics, extrinsics), T_head (head_link3 in the table frame), source ("module:function", called
    in the child as f(tracker, now=..., **source_kw) -> GdkStereoSource-like), tracker_kw, transport_s; tracker
    (optional "module:function" built as StereoTracker is: tests' stand-ins), restarts (sense_restart's budget)."""

    def __init__(self, spec: Dict[str, Any], now: Callable[[], float]):
        self.spec, self.now = dict(spec), now
        self.transport = float(spec.get("transport_s", 0.0))
        self.pending: List[Tuple[float, BallObservation]] = []
        self.seen: List[Tuple[float, Optional[BallObservation]]] = []
        self.proc_ms: List[float] = []
        self.frames = self.found = 0
        self.unpaired = self.dropped = 0
        self.clock = type("Clock", (), {"domain": "unknown"})()
        self.child: Optional[_Child] = None
        self._stats_errors = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader: Optional[threading.Thread] = None
        from roplay.rally.sense_restart import Restarts

        self.restarts = Restarts("tracker", spec.get("restarts"))
        self._await_first = False  # a restarted child: log when its first pair arrives

    def start(self, timeout: float = 30.0) -> "TrackerProc":
        self.child = _Child(_tracker_main, self.spec, self.now, "rally-tracker")
        self.child.wait_ready(timeout, self._drain)
        # a light reader (wakes every READ_S, ~20 us a pair): stages that never poll (sensors) still get every pair,
        # and the pipe never fills; the control loop's poll() drains too, so a ready ball waits for neither
        self._reader = threading.Thread(target=self._read_loop, name="tracker-read", daemon=True)
        self._reader.start()
        return self

    def _read_loop(self) -> None:
        while not self._stop.wait(READ_S):
            self._drain()
            if self.child is not None and not self.child.alive() and self.restarts.max_n > 0:
                try:
                    self._restart(self.now())
                except Exception as e:  # noqa: BLE001 -- logged; the tracker stays down (balls lost: the rally holds)
                    self.restarts._log(self.now(), "restart failed", why=f"{type(e).__name__}: {e}")
                    self.restarts.at = None

    def _restart(self, now: float) -> None:
        """A dead tracker child (sense_restart): restarted within its budget, off the control loop (this reader thread).
        Until the new one is ready no ball arrives (as while it was dead); what the dead one had pending is dropped."""
        ch = self.child
        self.restarts.died(now, f"exit {ch.proc.exitcode}; {(ch.errors or ['no error sent'])[-1][:120]}")
        if not self.restarts.due(now):
            return
        new = _Child(_tracker_main, self.spec, self.now, "rally-tracker")
        with self._lock:
            old, self.child = self.child, new
            self.pending = []
        old.stop()
        self.restarts.spawned(now)
        self._await_first = True

    def stop(self) -> None:
        self._stop.set()
        if self._reader is not None:
            self._reader.join(1.0)
        if self.child is not None:
            self._drain()
            self.child.stop()

    @property
    def pairs(self) -> int:
        """Pairs the tracker processed (GdkStereoSource.pairs: every pair submitted)."""
        self._drain()
        return self.frames

    def reset_stats(self) -> None:
        with self._lock:
            self.proc_ms.clear()
            if self.child:
                self.child.handoff_ms.clear()

    @property
    def errors(self) -> List[str]:
        return self.child.errors if self.child else []

    @property
    def handoff_ms(self) -> List[float]:
        return self.child.handoff_ms if self.child else []

    def alive(self) -> bool:
        return self.child is not None and self.child.alive()

    def _drain(self) -> None:
        if self.child is None:
            return
        with self._lock:
            self._drain_locked()

    def _drain_locked(self) -> None:
        for kind, rec, t in self.child.records():
            if kind == K_FRAME:
                v = FRAME_REC.unpack(rec[:FRAME_REC.size])
                stamp, ms, found = v[2], v[4], v[5]
                self.frames += 1
                if self._await_first:
                    self._await_first = False
                    self.restarts.recovered(t)
                _push(self.proc_ms, ms)
                obs = None
                if found:
                    self.found += 1
                    obs = BallObservation(stamp_s=stamp, pos_table_m=np.asarray(v[6:9], float),
                                          cov_m2=np.asarray(v[9:18], float).reshape(3, 3), confidence=0.9,
                                          source="stereo")
                    self.pending.append((max(stamp + self.transport + ms * 1e-3, t), obs))
                self.seen.append((stamp, obs))
            elif kind == K_STATS:
                v = STATS_REC.unpack(rec[:STATS_REC.size])
                _, self.unpaired, self._stats_errors, self.dropped = v[5:9]
                self.clock.domain = v[9].rstrip(b"\0").decode()

    def poll(self, now: float) -> List[BallObservation]:
        if self.child is None:
            return []
        with self._lock:
            self._drain_locked()
            ready = [o for t, o in self.pending if t <= now]
            self.pending = [(t, o) for t, o in self.pending if t > now]
        return ready

    def summary(self) -> Dict[str, Any]:
        self._drain()
        return {"pid": self.child.proc.pid if self.child else None, "track_ms_p50": _pctl(self.proc_ms, 50),
                "track_ms_p90": _pctl(self.proc_ms, 90), "frames": self.frames, "found": self.found,
                "pairs": self.pairs, "unpaired": self.unpaired, "dropped_records": self.dropped,
                "handoff_ms_p50": _pctl(self.handoff_ms, 50), "handoff_ms_p90": _pctl(self.handoff_ms, 90),
                "errors": self.errors[:5], "restarts": self.restarts.summary()}


# --- sources the children open ---------------------------------------------------------------------
def _g2_path() -> str:
    return str(Path(__file__).resolve().parents[1] / "runtime" / "g2")


def _open_gdk():
    """The vendor GDK in this (child) process; held for the process's life (GDK 4.1.5 can abort in gdk_release)."""
    if _g2_path() not in sys.path:
        sys.path.insert(0, _g2_path())
    from g2common import gdk  # noqa: E402 -- only on the Thor

    cm = gdk(discovery_s=0.0)  # Robot() / Camera() block ~1 s themselves (12-15 Thor probe); no fixed sleep
    g = cm.__enter__()
    _open_gdk.keep = cm  # type: ignore[attr-defined]
    return g


def gdk_sensors(now: Callable[[], float], lidar: bool = True, sources: Optional[Tuple[str, ...]] = None):
    """A watch child's robot senses (robot_rig.GdkSensors): joints (with the grippers' readings), and of head depth and
    the LiDARs only what `sources` names (None: all), each frame read only when its stamp changed (FreshSensors)."""
    from roplay.rally.robot_rig import GdkSensors

    g = _open_gdk()
    head = sources is None or "head_depth" in sources
    lid = lidar and (sources is None or any(k != "head_depth" for k in sources))
    return FreshSensors(GdkSensors(g, g.Robot(), now, lidar=lid, camera=head))


def gdk_stereo(tracker, now: Callable[[], float], record_dir: Optional[str] = None):
    """The tracker child's head stereo pair (stereo_robot.GdkStereoSource)."""
    from roplay.rally.stereo_robot import GdkStereoSource

    return GdkStereoSource(tracker, now=now, gdk=_open_gdk(), record_dir=record_dir)


class FreshSensors:
    """GdkSensors whose head depth / LiDAR getters skip the copy and the transform when the frame is the one already
    returned (the 12-15 loop copied the 400x640 depth frame and transformed each ~16k-point sweep on every turn)."""

    def __init__(self, s):
        self.s = s
        self._last: Dict[str, Tuple[int, Any]] = {}

    def joints(self):
        return self.s.joints()

    def _fresh(self, key, peek, read):
        ns = peek()
        if ns is None:
            return None
        if key in self._last and self._last[key][0] == ns:
            return self._last[key][1]
        r = read()
        self._last[key] = (ns, r)
        return r

    def head_depth(self):
        if self.s.cam is None:
            return None

        def peek():
            try:
                im = self.s.cam.get_latest_image(self.s.D, 0.0)
            except RuntimeError:
                return None
            return None if im is None else im.timestamp_ns
        return self._fresh("head_depth", peek, self.s.head_depth)

    def lidar(self, name):
        if self.s.lid is None:
            return None

        def peek():
            try:
                pc = self.s.lid.get_latest_pointcloud(self.s.ltypes[name], 0.0)
            except RuntimeError:
                return None
            return None if pc is None else pc.timestamp_ns
        return self._fresh(name, peek, lambda: self.s.lidar(name))


class Throttled:
    """At most `max_hz` frames per source reach the watch (opt-in, default off): a frame newer than the last one handed
    out by less than 1 / max_hz is held back and the last one is returned again (SenseLoop skips a repeated stamp).
    The cost: up to 1 / max_hz - (the source's own frame gap) more before a person is seen; the watch's CPU falls about
    in proportion. The keep_s rule is unchanged (a held frame keeps its true stamp, so it ages)."""

    def __init__(self, s, max_hz: float):
        self.s, self.gap = s, 1.0 / max_hz
        self._out: Dict[str, Any] = {}

    def joints(self):
        return self.s.joints()

    def _take(self, key, r):
        prev = self._out.get(key)
        if r is None or (prev is not None and r[0] - prev[0] < self.gap - 1e-4):
            return prev if r is not None else None
        self._out[key] = r
        return r

    def head_depth(self):
        return self._take("head_depth", self.s.head_depth())

    def lidar(self, name):
        return self._take(name, self.s.lidar(name))


class ReplaySensors:
    """A 12-15 watch recording (scratchpad watch_rec.py: head_depth_* / lidar_{front,rear}_*.npz, meta.json) served at
    its recorded arrival times, looped: the Mac stand-in for GdkSensors in the watch process. Stamps keep each frame's
    recorded age (arrival - stamp). `secs`: the first this many seconds are held in memory and looped."""

    def __init__(self, run: str, now: Callable[[], float], secs: float = 8.0,
                 sources: Optional[Tuple[str, ...]] = None):
        import json

        d = Path(run)
        self.now = now
        self.meta = json.loads((d / "meta.json").read_text())
        self.frames: Dict[str, List[Tuple[float, float, np.ndarray]]] = {}
        t0 = None
        for key, field in (("head_depth", "depth"), ("lidar_front", "points"), ("lidar_rear", "points")):
            if sources is not None and key not in sources:  # a child serves only its own sources
                continue
            out = []
            for f in sorted(d.glob(f"{key}_*.npz")):
                z = np.load(f)
                arr = float(z["arrival"])
                t0 = arr if t0 is None else min(t0, arr)
                if out and arr - out[0][1] > secs:
                    break
                a = z[field]
                out.append((float(z["stamp"]), arr, a.astype(float) if field == "points" else a))
            self.frames[key] = out
        self.t_rec0 = min(v[0][1] for v in self.frames.values() if v)
        self.span = max(v[-1][1] for v in self.frames.values() if v) - self.t_rec0
        self.t_play0 = now()
        self.joints_ = dict(self.meta["joints"])

    def joints(self):
        return dict(self.joints_)

    def _get(self, key):
        fr = self.frames.get(key) or []
        if not fr:
            return None
        el = self.now() - self.t_play0
        loop, t = divmod(el, self.span)
        rec_t = self.t_rec0 + t
        i = int(np.searchsorted([f[1] for f in fr], rec_t, side="right")) - 1
        if i < 0:
            i, loop = len(fr) - 1, loop - 1
        stamp, arr, a = fr[i]
        base = self.t_play0 + loop * self.span - self.t_rec0  # recorded arrival -> robot clock now
        return stamp + base, a

    def head_depth(self):
        return self._get("head_depth")

    def lidar(self, name):
        return self._get(name)


def replay_sensors(now: Callable[[], float], run: str, secs: float = 6.0,
                   sources: Optional[Tuple[str, ...]] = None):
    return ReplaySensors(run, now, secs, sources)


class ReplayStereo:
    """A 12-15 stereo recording (stereo_robot's record_dir) fed to the tracker at its recorded pair rate, looped: the
    Mac stand-in for GdkStereoSource (a thread; pairs / unpaired / errors / clock.domain)."""

    def __init__(self, tracker, now: Callable[[], float], run: str, n: int = 200, record_dir=None):
        import json

        from roplay.rally.stereo_robot import recorded_pairs

        self.tracker, self.now = tracker, now
        idx = [json.loads(x) for x in (Path(run) / "index.jsonl").read_text().splitlines()][:n]
        self.dt = float(np.median(np.diff([r["stamp"] for r in idx]))) if len(idx) > 1 else 0.04
        self.pairs_data = [(lb, rb) for _, lb, rb in list(recorded_pairs(run))[:n]]
        self.pairs = self.unpaired = 0
        self.errors: List[str] = []
        self.clock = type("Clock", (), {"domain": "replay"})()
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def _run(self):
        t_next = time.monotonic()
        k = 0
        while not self._stop.is_set():
            lb, rb = self.pairs_data[k % len(self.pairs_data)]
            try:
                self.tracker.submit(self.now(), lb, rb)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{type(e).__name__}: {e}")
            self.pairs += 1
            k += 1
            t_next += self.dt
            time.sleep(max(0.0, t_next - time.monotonic()))
            if time.monotonic() - t_next > 1.0:  # far behind (a loaded machine): don't burst to catch up
                t_next = time.monotonic()

    def start(self):
        self._t = threading.Thread(target=self._run, name="stereo-replay", daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(2.0)


def replay_stereo(tracker, now: Callable[[], float], run: str, n: int = 200, record_dir=None):
    return ReplayStereo(tracker, now, run, n, record_dir)


# --- the handoff alone ----------------------------------------------------------------------------
def _pipe_main(conn, spec) -> None:
    w = _Writer(conn, spec["off"])
    for _ in range(spec["n"]):
        w.send(WATCH_REC, K_WATCH, w.now(), 0.0, 0, 0, *([0.0] * 3 * MAX_POINTS), *([float("inf")] * 4 * MAX_POINTS))
        time.sleep(spec["gap_s"])


def measure_pipe(n: int = 300, gap_s: float = 0.005) -> Dict[str, Any]:
    """The pipe's own latency (child write -> parent read, the parent blocked in select on it): what the process split
    adds to the watch's verdict beyond the control loop's own read cadence (one tick)."""
    import select

    t0 = time.monotonic()
    ch = _Child(_pipe_main, {"n": n, "gap_s": gap_s}, lambda: time.monotonic() - t0, "pipe-probe")
    got = 0
    t_end = time.monotonic() + n * gap_s + 30.0
    while got < n and time.monotonic() < t_end and not ch.eof:
        select.select([ch.fd], [], [], 0.5)
        got += sum(1 for k, _, _ in ch.records() if k == K_WATCH)
    ch.stop()
    ms = ch.handoff_ms
    return {"n": got, "p50_ms": _pctl(ms, 50), "p90_ms": _pctl(ms, 90), "p99_ms": _pctl(ms, 99),
            "max_ms": round(max(ms), 3) if ms else None, "record_bytes": REC_SIZE}


# --- synthetic sources (tests) ----------------------------------------------------------------------
class SyntheticSensors:
    """No GDK, no recording: empty head depth, and LiDAR sweeps that are empty or hold one person-sized box of points at
    `person_base` (base_link) -- set by the file `person_file` when it exists (a test moves the person between
    processes), `person_h_m` tall. Joints: the profile's zero pose. Frames at `hz`, stamped with their age `age_s`."""

    def __init__(self, now: Callable[[], float], hz: float = 30.0, age_s: float = 0.02, person_file: Optional[str] = None,
                 joints: Optional[Dict[str, float]] = None, person_h_m: float = 0.6):
        self.now, self.hz, self.age, self.person_file = now, hz, age_s, person_file
        self.person_h = person_h_m
        self.joints_ = dict(joints or {})
        self.depth = np.zeros((400, 640), np.uint16)

    def joints(self):
        return dict(self.joints_)

    def _stamp(self) -> float:
        return float(np.floor(self.now() * self.hz) / self.hz) - self.age

    def head_depth(self):
        return self._stamp(), self.depth

    def lidar(self, name):
        st = self._stamp()
        if self.person_file and os.path.exists(self.person_file):
            c = np.array([float(x) for x in Path(self.person_file).read_text().split()], float)
            nz = max(10, round(10 * self.person_h / 0.6))  # the 0.6 m box's 6.7 cm row spacing at any height
            g = np.stack(np.meshgrid(np.linspace(-0.15, 0.15, 8), np.linspace(-0.15, 0.15, 8),
                                     np.linspace(0, self.person_h, nz)), -1).reshape(-1, 3)
            return st, c + g
        return st, np.zeros((0, 3))


def synthetic_sensors(now: Callable[[], float], sources=None, **kw):
    return SyntheticSensors(now, **kw)


class FrameListStereo:
    """Stereo pairs from a list of (left, right) RGB arrays, one every `dt` s, then idle (tests)."""

    def __init__(self, tracker, now: Callable[[], float], frames_npz: str, dt: float = 0.04, record_dir=None):
        z = np.load(frames_npz)
        self.L, self.R = z["L"], z["R"]
        self.tracker, self.now, self.dt = tracker, now, dt
        self.pairs = self.unpaired = 0
        self.errors: List[str] = []
        self.clock = type("Clock", (), {"domain": "test"})()
        self._t: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def _run(self):
        for k in range(len(self.L)):
            if self._stop.is_set():
                return
            self.tracker.submit(float(z_stamp(k, self.dt)), self.L[k], self.R[k])
            self.pairs += 1
            time.sleep(self.dt)

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(2.0)


def z_stamp(k: int, dt: float) -> float:
    """The stamp FrameListStereo gives pair k (tests compare against an in-process tracker fed the same)."""
    return 1.0 + k * dt


def frame_list_stereo(tracker, now: Callable[[], float], **kw):
    return FrameListStereo(tracker, now, **kw)
