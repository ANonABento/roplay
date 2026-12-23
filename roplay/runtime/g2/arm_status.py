"""The real arm's live status for the operator console: read-only publishing, never an input to anything.

RealG2 (the process that moves the arm: the voice session's table job, pick_place --real, ...) writes one small JSON
file on tmpfs, like the motion gate's own files (`$ROPLAY_GATE_DIR` or /dev/shm, else /tmp; `$ROPLAY_ARM_STATUS`
names another path, "0" turns it off). The console (console/ramp.py ArmStatus) reads it for the speed pill, the
arm tracking strip and the hand:

- speed: the mode in force (near / operator / clear / between), the joint cap now, each speed class's limit under
  it, the link-point limit, whether a person watch runs (without one the arm is always treated as people-near),
  the Servo's ceiling;
- tracking (while it streams): distance from the rehearsed tube now and worst, the gap to the plan, speed now and
  top against the cap, clipped ticks, refusals, the speed class the plan runs now, lookahead lead now and worst and
  the per-joint lead bases;
- the hand: what the skills believe it holds, the last grip's result, the last in-hand check, the contact watch's
  "would have stopped" (logging only: contact_watch).

How it stays out of the 100 Hz servo loop: RealG2 calls `Publisher.tick` from the tick's slack (after the command
went out, with the time left before the next one): at most every PERIOD_S, and only when MIN_SLACK_S is left, it
reads attributes RealG2 already keeps (no GDK call, no file) into a dict and hands it to a writer thread
(non-blocking: the newest dict replaces an unwritten one). The thread does the JSON and the file. Outside a stream
(a tool's end, a new look, release) `publish` does the same. Every failure is swallowed and counted.

Fake data (the Mac, no robot): `python -m roplay.runtime.g2.console.fake_live` writes a scripted cycle of it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

FILE = "roplay_arm_live.json"
ENV = "ROPLAY_ARM_STATUS"
PERIOD_S = 0.25  # 4 Hz while the arm streams
MIN_SLACK_S = 0.004  # a tick with less than this left before the next one publishes nothing (a later one will)
IDLE_EXIT_S = 0.5  # the writer thread ends after this long with nothing to write (a new offer starts another)
VERSION = 1


def status_dir(env=None) -> str:
    """The gate directory, resolved by the one rule every process uses (motion_gate.gate_dir)."""
    from roplay.runtime.g2.motion_gate import gate_dir

    return gate_dir(env)


def path(env=None) -> Optional[str]:
    """Where the status lives; None when switched off (ROPLAY_ARM_STATUS=0)."""
    e = os.environ if env is None else env
    p = e.get(ENV)
    if p in ("0", "off"):
        return None
    return p or os.path.join(status_dir(e), FILE)


class Writer:
    """A daemon thread that writes the newest offered dict (atomically: tmp + rename). offer() never blocks."""

    def __init__(self, p: str):
        self.path = p
        self._slot: Optional[Dict[str, Any]] = None
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._busy = False  # a snapshot taken and not yet written (or failed): wait_idle waits for it
        self.written = 0
        self.errors = 0
        self.last_error: Optional[str] = None

    def offer(self, snap: Dict[str, Any]) -> None:
        self._slot = snap  # (one reference swap: the writer takes the newest)
        with self._lock:  # (held for microseconds: only the thread's own exit takes it too)
            self._ev.set()
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="arm-status", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            if not self._ev.wait(IDLE_EXIT_S):  # nothing to write for a while (the arm is idle): the thread goes
                with self._lock:
                    if not self._ev.is_set():
                        self._thread = None
                        return
            self._busy = True  # (set before the event clears: wait_idle never sees a gap)
            self._ev.clear()
            snap, self._slot = self._slot, None
            try:
                if snap is not None:
                    self.write_now(snap)
            except Exception as e:  # noqa: BLE001 -- a status file is never worth anything else
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"
            finally:
                self._busy = False

    def write_now(self, snap: Dict[str, Any]) -> None:
        s = json.dumps(snap, separators=(",", ":"), default=str)
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(s)
        os.replace(tmp, self.path)
        self.written += 1

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """Tests: until nothing is waiting to be written."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self._slot is None and not self._ev.is_set() and not self._busy:
                return True
            time.sleep(0.005)
        return False


class Publisher:
    """RealG2's side: tick() from the servo tick's slack, publish() outside a stream."""

    def __init__(self, writer: Writer, period_s: float = PERIOD_S, min_slack_s: float = MIN_SLACK_S,
                 clock: Callable[[], float] = time.monotonic):
        self.writer, self.period_s, self.min_slack_s, self.clock = writer, period_s, min_slack_s, clock
        self._last = -1e9
        self.errors = 0

    def tick(self, robot, slack_s: float) -> None:
        """From a servo tick's slack. Never raises."""
        if slack_s < self.min_slack_s or self.clock() - self._last < self.period_s:
            return
        self.publish(robot, moving=True)

    def publish(self, robot, moving: bool = False) -> None:
        """Never raises."""
        self._last = self.clock()
        try:
            snap = snapshot(robot, moving=moving)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            snap = {"v": VERSION, "t": time.time(), "pid": os.getpid(), "error": f"{type(e).__name__}: {e}"}
        try:
            self.writer.offer(snap)
        except Exception:  # noqa: BLE001
            self.errors += 1


def make_publisher(env=None) -> Optional[Publisher]:
    p = path(env)
    if p is None:
        return None
    try:
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    except OSError:
        return None
    return Publisher(Writer(p))


# ---- the snapshot: attributes RealG2 already keeps, nothing read from the robot ---------------------------
def _r(x: Any, k: int = 3) -> Optional[float]:
    try:
        return None if x is None else round(float(x), k)
    except (TypeError, ValueError):
        return None


def active_class(robot) -> Optional[str]:
    """The speed class of the planned sample this tick sends (timing.stream tags its streams: tag_stream), or None
    (a rehearsed replay, a Cartesian line, a joint move: not timed by class)."""
    tag = getattr(robot, "_class_tag", None)
    if not tag:
        return None
    base, starts, n = tag
    k = int(getattr(robot, "checked", 0)) - base - 1
    if k < 0 or k > n + 2:
        return None
    cls = None
    for tk, c in starts:
        if tk <= k:
            cls = c
        else:
            break
    return cls


def _speed(robot) -> Dict[str, Any]:
    from roplay.embodiment.profile import HARD_CEILING_RAD_S
    from roplay.robot import speed_policy

    P = robot.profile
    gov = getattr(robot, "speed_cap", None)
    op = bool(getattr(robot, "operator_only", False))
    near = speed_policy.near_cap(P)
    if gov is not None:  # the governor's envelope as it stands (read, never refreshed from here: that is its tick's)
        lim = float(gov.limit)
        cap = min(lim, HARD_CEILING_RAD_S)
        mode = "near" if lim <= gov.near + 1e-9 and gov.target == "near" else "clear" if lim >= gov.clear - 1e-9 else "between"
        link = gov.link_limit
        person = {"watch": True, "state": gov.target, "why": gov.why}
    else:
        cap = speed_policy.session_top(P) if op else near
        mode = "operator" if op else "near"
        link = P.speed_caps.operator_link_speed_m_s if op else P.speed_caps.near_link_speed_m_s
        person = {"watch": False, "state": None,
                  "why": "no person watch: operator-only session flag (only the operator at the e-stop may be near)"
                  if op else "no person watch: always people-near"}
    classes = {n: {"vel_rad_s": _r(v), "accel_rad_s2": _r(a)} for n, (v, a) in speed_policy.class_limits(P, cap).items()} \
        if P.speed_classes is not None else {}
    sv = getattr(robot, "_servo", None)
    ceiling = None
    if sv is not None and hasattr(sv, "ceiling"):
        try:
            ceiling = _r(sv.ceiling())
        except Exception:  # noqa: BLE001
            ceiling = None
    return {"mode": mode, "cap_rad_s": _r(cap), "near_cap_rad_s": _r(near), "session_top_rad_s": _r(speed_policy.session_top(P)),
            "hard_ceiling_rad_s": HARD_CEILING_RAD_S, "operator_only": op, "governor": gov is not None,
            "link_limit_m_s": _r(link), "near_link_m_s": _r(P.speed_caps.near_link_speed_m_s),
            "operator_link_m_s": _r(P.speed_caps.operator_link_speed_m_s), "classes": classes,
            "person": person, "servo_ceiling_rad_s": ceiling, "servo_step_rad_s": _r(sv.max_step * sv.rate) if sv is not None
            and hasattr(sv, "max_step") and hasattr(sv, "rate") else None}


def _lookahead(robot) -> Dict[str, Any]:
    mode = getattr(robot, "lookahead", None)
    out: Dict[str, Any] = {"on": bool(mode), "mode": mode if mode else None,
                           "lead_now_mrad": _r(getattr(robot, "lead_now", 0.0) * 1e3, 1),
                           "lead_max_mrad": _r(getattr(robot, "lead_max", 0.0) * 1e3, 1),
                           "ticks": int(getattr(robot, "lead_ticks", 0) or 0)}
    est = getattr(robot, "lead", None)
    if est is not None:
        out.update(lead_ms={j: round(v * 1e3, 1) for j, v in dict(est.base).items()},
                   frozen=bool(getattr(est, "frozen", False)), source=str(getattr(est, "source", "")))
    elif mode:
        out["lead_ms"] = {"all": round(float(robot.profile.lookahead.lead_s) * 1e3, 1)}
    return out


def _tracking(robot, moving: bool) -> Dict[str, Any]:
    sv = getattr(robot, "_servo", None)
    tube = getattr(robot, "tube", None)
    viol = list(getattr(robot, "violations", []) or [])
    return {"moving": moving, "streaming": sv is not None, "held": bool(sv is not None and getattr(sv, "held", None) is not None),
            "class": active_class(robot) if moving else None,
            "tube_rad": _r(tube["rad"]) if isinstance(tube, dict) else None,
            "tube_now_mrad": _r(getattr(robot, "tube_now", 0.0) * 1e3, 1) if isinstance(tube, dict) else None,
            "tube_max_mrad": _r(getattr(robot, "tube_max", 0.0) * 1e3, 1),
            "plan_gap_now_mrad": _r(getattr(robot, "plan_gap_now", 0.0) * 1e3, 1),
            "plan_gap_max_mrad": _r(getattr(robot, "plan_gap", 0.0) * 1e3, 1),
            "speed_now_rad_s": _r(getattr(robot, "speed_now", 0.0)) if moving else 0.0,
            "top_speed_rad_s": _r(getattr(robot, "top_speed", 0.0)),
            "req_top_speed_rad_s": _r(getattr(robot, "req_top_speed", 0.0)),
            "cap_top_rad_s": _r(getattr(robot, "cap_top", None)),
            "clipped_ticks": int(getattr(robot, "clipped", 0) or 0) + int(getattr(sv, "clipped", 0) or 0),
            "checked": int(getattr(robot, "checked", 0) or 0), "refused": len(viol), "last_refused": viol[-1][:200] if viol else None,
            "stops": len(getattr(robot, "stops", []) or []) + len(getattr(sv, "stops", []) or []),
            "rejoins": len(getattr(robot, "rejoins", []) or [])}


def _last_entry(robot, kind: str, n: int = 80) -> Optional[Dict[str, Any]]:
    log = getattr(robot, "log", None) or []
    for e in reversed(log[-n:]):
        if getattr(e, "kind", None) == kind:
            return {"t": _r(e.t, 2), **{k: v for k, v in dict(e.data).items() if isinstance(v, (str, int, float, bool, type(None)))}}
    return None


def _hand(robot) -> Dict[str, Any]:
    out: Dict[str, Any] = {"in_hand_check": {"on": os.environ.get("ROPLAY_IN_HAND") == "1",
                                             "last": _last_entry(robot, "in_hand_check")}}
    c = getattr(robot, "contact", None)
    if c is None:
        out["contact"] = {"on": False}
    else:
        cur = getattr(c, "cur", None) or {}
        moves = list(getattr(c, "moves", []) or [])
        flagged = [m for m in moves if m.get("would_stop_ticks")]
        last = flagged[-1] if flagged else None
        out["contact"] = {"on": True, "logging_only": True,
                          "now_would_stop_ticks": int(cur.get("would_stop_ticks") or 0) if cur else 0,
                          "now_track_max_mrad": _r(cur.get("track_max_mrad"), 1) if cur else None,
                          "now_first": cur.get("first_would_stop") if cur else None,
                          "moves": len(moves), "moves_would_stop": len(flagged),
                          "last_alarm": {"what": last.get("what"), "ticks": last.get("would_stop_ticks"),
                                         "first": last.get("first_would_stop"), "move": moves.index(last) + 1}
                          if last is not None else None}
    extra = getattr(robot, "status_extra", None)  # the skills' side (TableLive): what the hand holds, the last grip
    if extra is not None:
        try:
            out.update(extra() or {})
        except Exception as e:  # noqa: BLE001
            out["extra_error"] = f"{type(e).__name__}: {e}"
    return out


def snapshot(robot, moving: bool = False) -> Dict[str, Any]:
    """The status dict (see the module doc). Reads attributes only."""
    return {"v": VERSION, "t": time.time(), "pid": os.getpid(), "who": getattr(robot, "who", None),
            "robot_t": _r(robot.now(), 2) if hasattr(robot, "now") else None,
            "embodiment": getattr(robot.profile, "embodiment_id", None),
            "speed": _speed(robot), "lookahead": _lookahead(robot), "tracking": _tracking(robot, moving),
            "hand": _hand(robot)}


def skills_extra(skills) -> Callable[[], Dict[str, Any]]:
    """For RealG2.status_extra: the skills' belief about the hand (SimSkills.held, .last_grip, .activity). Attribute
    reads only (it runs in a servo tick's slack)."""
    def extra() -> Dict[str, Any]:
        h = getattr(skills, "held", None)
        g = getattr(skills, "last_grip", None)
        return {"holding": getattr(h, "item", None) if h is not None else None,
                "holding_arm": getattr(h, "arm", None) if h is not None else None,
                "activity": getattr(skills, "activity", "") or "",
                "last_grip": dict(g) if isinstance(g, dict) else None}
    return extra


def class_starts(classes, bound_ticks: Sequence[int], bounds: Sequence[int], default: str,
                 off: int = 0) -> List[Tuple[int, str]]:
    """timing.stream's classes as [(first tick, class)]: `bounds` the segments where the class changes, `bound_ticks`
    the ticks the move passes them (time_path's `at`), `off` the lookahead's pre-roll."""
    if classes is None or isinstance(classes, str):
        return [(off, classes or default)]
    out = [(off, classes[0])] if len(classes) else [(off, default)]
    for b, tk in zip(bounds, bound_ticks):
        out.append((int(tk) + off, classes[b]))
    return out


def class_bounds(classes) -> List[int]:
    if classes is None or isinstance(classes, str):
        return []
    return [i for i in range(1, len(classes)) if classes[i] != classes[i - 1]]
