"""One motion gate that every motion loop checks on every tick (run ON the robot's Thor).

A convenience stop, not a safety system: the robot's physical E-stop stays the real one, and a
hung process checks nothing. The GDK has no software E-stop call, so "stop" here means the motion
loops stop moving the robot:

- arms: `g2common.Servo.send()` keeps sending the last commanded position (the arm holds still,
  it does not go limp). PAUSE holds until re-armed, then the loop carries on (each tick's step is
  still capped by the Servo's max_vel). STOP holds for one tick and raises `MotionStopped`, which
  ends the script the way any other abort does.
- base: `base_move.py` cancels its Pnc task (a relative move can't be paused, so both cancel).

The operator closes the gate (the console, this CLI); the system latches STOP on its own (lost
heartbeat, END SESSION). Voice never touches it: what a customer says can't move or hold the robot. A
console that is driving the robot also sends a heartbeat; if it goes quiet for HB_TIMEOUT_S
(laptop asleep, Wi-Fi gone, tab closed) the gate latches to STOP. Only `rearm()` opens it again.

The state is two small files on tmpfs, so any process (any language) can read or set it and a
check costs a couple of microseconds:

    python3 motion_gate.py status | stop [reason] | pause [reason] | start [reason] | rearm

Three closed kinds: "pause" (a task holds and may carry on), "stop" (the task ends; latched) and
"start" (nothing running; waiting for the operator's START). Motion loops treat "start" like
"stop". The console opens the gate as START (only from "start", and only with the arms at the
start pose) and RESUME (only from "pause"); RESET (from pause, stop or start) cancels any task,
drives the arms to the start pose (home.py) and leaves the gate at "start".
"""

from __future__ import annotations

import os
import sys
import time
from typing import Optional, Tuple

DIR = os.environ.get("ROPLAY_GATE_DIR") or ("/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
HB_TIMEOUT_S = 0.5


def _path(name: str) -> str:
    return os.path.join(DIR, name)


def _stop_file() -> str:
    return _path("roplay_motion_stop")


def _hb_file() -> str:
    return _path("roplay_motion_heartbeat")


def _active_file() -> str:
    return _path("roplay_motion_active")


def _write(path: str, text: str) -> None:
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)  # readers never see a half-written file


def _read() -> Optional[Tuple[str, str, float]]:
    with open(_stop_file()) as f:
        kind, reason, t = (f.read().rstrip("\n").split("\t") + ["", "", "0"])[:3]
    try:
        at = float(t)
    except ValueError:
        at = 0.0
    return (kind if kind in ("pause", "start") else "stop"), (reason or kind), at


def stop(reason: str = "stop", pause: bool = False) -> None:
    """Close the gate. A pause never downgrades a stop (or a start: nothing is running); a second
    pause adds its reason (two consoles, say; one RESUME clears them all). The time is the first
    closing's, so a motion loop can tell how long its reaction took."""
    if pause:
        try:
            kind, why, at = _read()
            if kind in ("stop", "start"):
                return
            if reason in why.split(" + "):
                return
            reason, t = f"{why} + {reason}", at
        except FileNotFoundError:
            t = time.time()
        except OSError:
            t = time.time()
    else:
        t = time.time()
    _write(_stop_file(), f"{'pause' if pause else 'stop'}\t{reason}\t{t:.3f}\n")


def pause(reason: str = "pause") -> None:
    stop(reason, pause=True)


def start(reason: str = "press START") -> None:
    """Closed, waiting for START: what the console sets when it comes up and after RESET has put
    the arms at the start pose. Motion loops treat it like a stop."""
    _write(_stop_file(), f"start\t{reason}\t{time.time():.3f}\n")


def closed_at() -> Optional[float]:
    """When the gate closed (time.time()), or None when open."""
    try:
        return _read()[2] or None
    except OSError:
        return None


def rearm() -> None:
    for p in (_stop_file(), _hb_file()):  # a stale heartbeat would close it again at once
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def heartbeat() -> None:
    """Called several times a second by whoever is driving (the console). Arms the dead-man."""
    _write(_hb_file(), f"{time.time():.3f}\n")


def end_heartbeat() -> None:
    """A clean disconnect: stop watching the heartbeat without closing the gate."""
    try:
        os.remove(_hb_file())
    except FileNotFoundError:
        pass


def state() -> Optional[Tuple[str, str]]:
    """None when motion may run, else ("stop" | "pause", reason). Called every tick."""
    try:
        kind, reason, _ = _read()
        return kind, reason
    except FileNotFoundError:
        pass
    except OSError:
        return ("stop", "gate unreadable")
    try:
        age = time.time() - os.stat(_hb_file()).st_mtime
    except FileNotFoundError:
        return None
    if age > HB_TIMEOUT_S:
        stop(f"heartbeat lost ({age:.1f} s)")  # latch: the link coming back doesn't restart motion
        end_heartbeat()
        return ("stop", f"heartbeat lost ({age:.1f} s)")
    return None


class MotionStopped(RuntimeError):
    pass


ACTIVE_EVERY_S, ACTIVE_STALE_S = 0.5, 1.5
_active_t = 0.0


def active(name: str) -> None:
    """Called from a motion loop each tick; writes at most every ACTIVE_EVERY_S, so the console
    can show MOVING (with the script's name) vs IDLE."""
    global _active_t
    t = time.time()
    if t - _active_t >= ACTIVE_EVERY_S:
        _active_t = t
        _write(_active_file(), f"{name}\t{t:.3f}\n")


def activity() -> Optional[str]:
    """The name of the motion running now (reported in the last ACTIVE_STALE_S), else None."""
    try:
        with open(_active_file()) as f:
            name, t = (f.read().split("\t") + ["0"])[:2]
        return name if time.time() - float(t) < ACTIVE_STALE_S else None
    except (OSError, ValueError):
        return None


def check() -> None:
    """Before a one-shot vendor command (head, gripper, end-effector pose): those run to the end
    inside the vendor controller once sent, so the gate can only refuse to send them."""
    if (s := state()):
        raise MotionStopped(f"{s[0]}: {s[1]}")


def main(argv) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    reason = " ".join(argv[2:]) or cmd
    if cmd == "stop":
        stop(reason)
    elif cmd == "pause":
        pause(reason)
    elif cmd == "start":
        start(reason if len(argv) > 2 else "press START")
    elif cmd == "rearm":
        rearm()
    elif cmd != "status":
        print(__doc__)
        return 2
    s = state()
    print("OPEN (motion allowed)" if s is None else f"{s[0].upper()}: {s[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
