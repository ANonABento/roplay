"""The device-independent teleop input: timestamped 6-DoF controller poses, buttons and episode signals.

Everything downstream (controller.py, session.py) reads `PoseSample`s from a `PoseSource` and knows nothing about
the device. A source converts its device's frame and buttons to this one:

    operator frame   x forward, y left, z up, metres, gravity-aligned (z is up in the room); its origin and its
                     heading are the device's own (wherever the headset started). Quaternions are (w, x, y, z).
    clutch           the dead-man: True while the operator holds it. The arm moves only while it is held.
    trigger          0 (released) .. 1 (fully pressed): the gripper
    signals          episode events, each delivered ONCE, in the sample returned by the first `read` after it
                     happened: SIGNALS below
    t                when the sample was taken, on the clock the session reads `now` from (a live source stamps
                     arrival on that clock; a scripted one is asked for a time)

    src = ScriptedSource(program)      # a generator: tests and the twin's stand-in operator
    src = ReplaySource(path)           # a pose log (PoseLog) played back by time
    s = src.read(now)                  # the latest sample at `now`, or None when the device has sent nothing yet
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

START, STOP, OK, NOT_OK, NEXT_LAYOUT = "start", "stop", "ok", "not_ok", "next_layout"
SIGNALS = (START, STOP, OK, NOT_OK, NEXT_LAYOUT)
HANDS = ("left", "right")
LOG_FORMAT = "roplay_pose_log/1"
IDENTITY = (1.0, 0.0, 0.0, 0.0)


# --- quaternions (w, x, y, z), numpy only (this module is imported by tests without the twin) ---------------------
def quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q: Sequence[float]) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_unit(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, float)
    n = float(np.linalg.norm(q))
    if not n > 0:
        raise ValueError("a zero quaternion is not a rotation")
    return q / n


def quat_rotate(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    return quat_mul(quat_mul(q, [0.0, *v]), quat_conj(q))[1:]


def quat_yaw(yaw: float) -> np.ndarray:
    """The rotation by `yaw` rad about z (up)."""
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_angle(a: Sequence[float], b: Sequence[float]) -> float:
    """The angle (rad) of the rotation from a to b."""
    return 2 * math.acos(min(1.0, abs(float(np.dot(quat_unit(a), quat_unit(b))))))


def quat_slerp(a: Sequence[float], b: Sequence[float], f: float) -> np.ndarray:
    a, b = quat_unit(a), quat_unit(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    th = math.acos(min(1.0, d))
    if th < 1e-9:
        return a
    return (math.sin((1 - f) * th) * a + math.sin(f * th) * b) / math.sin(th)


def heading(q: Sequence[float]) -> float:
    """The yaw (rad about z) a pose faces: where its x axis points, flattened onto the floor."""
    f = quat_rotate(q, [1.0, 0.0, 0.0])
    return math.atan2(float(f[1]), float(f[0]))


# --- samples --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pose:
    pos: Tuple[float, float, float]
    quat: Tuple[float, float, float, float] = IDENTITY  # (w, x, y, z)

    @classmethod
    def of(cls, pos: Sequence[float], quat: Sequence[float] = IDENTITY) -> "Pose":
        return cls(tuple(float(x) for x in pos), tuple(float(x) for x in quat_unit(quat)))


@dataclass(frozen=True)
class ControllerState:
    pose: Pose
    clutch: bool = False
    trigger: float = 0.0


@dataclass(frozen=True)
class PoseSample:
    t: float
    controllers: Mapping[str, ControllerState] = field(default_factory=dict)  # "left" / "right": the hands tracked now
    head: Optional[Pose] = None  # the operator's head, when the device tracks it (the heading at clutch time)
    signals: Tuple[str, ...] = ()
    seq: int = 0  # the device's own sample counter (drops show as holes)

    def with_signals(self, signals: Sequence[str]) -> "PoseSample":
        return PoseSample(self.t, self.controllers, self.head, tuple(signals), self.seq)


@runtime_checkable
class PoseSource(Protocol):
    device: str  # what the operator drives with, in words (the recording's meta)

    def read(self, now: float) -> Optional[PoseSample]:
        """The latest sample at `now` (None: nothing yet). Its `signals` are every event since the last read."""

    def feedback(self, status: Mapping[str, Any], view: Optional[bytes] = None) -> None:
        """What the session wants the operator to see: its state in words / numbers, and (optionally) a JPEG of
        the scene. A source without a display ignores it."""

    def close(self) -> None: ...


def sample_to_dict(s: PoseSample) -> Dict[str, Any]:
    out: Dict[str, Any] = {"t": s.t, "seq": s.seq, "signals": list(s.signals), "controllers": {
        h: {"pos": list(c.pose.pos), "quat": list(c.pose.quat), "clutch": c.clutch, "trigger": c.trigger}
        for h, c in s.controllers.items()}}
    if s.head is not None:
        out["head"] = {"pos": list(s.head.pos), "quat": list(s.head.quat)}
    return out


def sample_from_dict(d: Mapping[str, Any]) -> PoseSample:
    for sig in d.get("signals", ()):
        if sig not in SIGNALS:
            raise ValueError(f"unknown signal {sig!r} (signals: {', '.join(SIGNALS)})")
    ctrl = {h: ControllerState(Pose.of(c["pos"], c["quat"]), bool(c.get("clutch", False)), float(c.get("trigger", 0.0)))
            for h, c in d.get("controllers", {}).items()}
    if bad := [h for h in ctrl if h not in HANDS]:
        raise ValueError(f"unknown hand {bad[0]!r} (hands: {', '.join(HANDS)})")
    head = d.get("head")
    return PoseSample(float(d["t"]), ctrl, None if head is None else Pose.of(head["pos"], head["quat"]),
                      tuple(d.get("signals", ())), int(d.get("seq", 0)))


class _NoDisplay:
    def feedback(self, status: Mapping[str, Any], view: Optional[bytes] = None) -> None:
        pass

    def close(self) -> None:
        pass


# --- a scripted source ----------------------------------------------------------------------------------------------
Program = Generator[Optional[PoseSample], float, None]


class ScriptedSource(_NoDisplay):
    """A source driven by a generator: `program` is sent each `now` and yields the sample for it (None: the
    device is silent, as a headset that lost tracking). When the generator ends the last sample goes stale (its
    time stays), which is how a script ends a session's stream.

        def program():
            now = yield None                          # the first read's time
            while ...:
                now = yield PoseSample(now, {"right": ControllerState(Pose.of(p), clutch=True)})
    """

    def __init__(self, program: Program, device: str = "scripted hand (no device)"):
        self.device = device
        self._g: Optional[Program] = program
        self._last: Optional[PoseSample] = None
        self.done = False
        next(self._g)  # run to the first yield: from here on every read is a send

    def read(self, now: float) -> Optional[PoseSample]:
        if self._g is None:
            return None if self._last is None else self._last.with_signals(())
        try:
            self._last = self._g.send(now)
        except StopIteration:
            self._g, self.done = None, True
            return None if self._last is None else self._last.with_signals(())
        return self._last


# --- a pose log and its replayer --------------------------------------------------------------------------------------
class PoseLog:
    """Samples as read by a session, one JSON object per line after a header line: what ReplaySource plays."""

    def __init__(self, path: str | Path, device: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w")
        self._f.write(json.dumps({"format": LOG_FORMAT, "device": device}) + "\n")
        self._seen: Optional[Tuple[float, int]] = None

    def write(self, s: Optional[PoseSample]) -> None:
        if s is None or (self._seen == (s.t, s.seq) and not s.signals):
            return  # (the same sample read again on a later tick)
        self._seen = (s.t, s.seq)
        self._f.write(json.dumps(sample_to_dict(s)) + "\n")

    def close(self) -> None:
        self._f.close()


class ReplaySource(_NoDisplay):
    """A recorded stream played back by time: the sample in force at `now - start` (start = the first read's
    `now`, so the log's first sample is read first). Signals between two reads are delivered together. The
    samples keep their spacing, holes included, so a stream that went stale replays as stale."""

    def __init__(self, path: str | Path, speed: float = 1.0):
        lines = Path(path).read_text().splitlines()
        try:
            head = json.loads(lines[0]) if lines else {}
        except ValueError:
            head = {}
        if not isinstance(head, dict) or head.get("format") != LOG_FORMAT:
            raise ValueError(f"{path}: not a pose log ({LOG_FORMAT})")
        self.samples: List[PoseSample] = [sample_from_dict(json.loads(x)) for x in lines[1:] if x.strip()]
        if not self.samples:
            raise ValueError(f"{path}: an empty pose log")
        self.device = f"replay of: {head.get('device') or 'a pose log'}"
        self.speed = float(speed)
        self._t0: Optional[float] = None
        self._i = -1  # the last sample given out

    @property
    def done(self) -> bool:
        return self._i == len(self.samples) - 1

    def read(self, now: float) -> Optional[PoseSample]:
        if self._t0 is None:
            self._t0 = now
        at = self.samples[0].t + (now - self._t0) * self.speed
        j, sig = self._i, []
        while j + 1 < len(self.samples) and self.samples[j + 1].t <= at + 1e-9:
            j += 1
            sig += list(self.samples[j].signals)
        if j < 0:
            return None
        self._i = j
        s = self.samples[j]
        return PoseSample(self._t0 + (s.t - self.samples[0].t) / self.speed, s.controllers, s.head, tuple(sig), s.seq)


def constant_source(sample: Callable[[float], Optional[PoseSample]], device: str = "scripted hand (no device)") -> ScriptedSource:
    """A ScriptedSource from a plain function of time (no state): `sample(now)` every read, for ever."""

    def program() -> Program:
        now = yield None
        while True:
            now = yield sample(now)

    return ScriptedSource(program(), device)
