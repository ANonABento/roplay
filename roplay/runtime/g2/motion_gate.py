"""One motion gate that every motion loop checks on every tick (run ON the robot's Thor).

A convenience stop, not a safety system: the robot's physical E-stop stays the real one, and a
hung process checks nothing. The GDK has no software E-stop call, so "stop" here means the motion
loops stop moving the robot:

- arms: `g2common.Servo.send()` keeps sending the last commanded position (the arm holds still,
  it does not go limp). PAUSE holds until re-armed, then the loop carries on (each tick's step is
  still capped by the Servo's max_vel). STOP holds for one tick and raises `MotionStopped`, which
  ends the script the way any other abort does.
- base: `base_move.py` cancels its Pnc task (a relative move can't be paused, so both cancel).

Anything can close the gate: the console's STOP/PAUSE buttons, the voice "stop", this CLI. A
console that is driving the robot also sends a heartbeat; if it goes quiet for HB_TIMEOUT_S
(laptop asleep, Wi-Fi gone, tab closed) the gate latches to STOP. Only `rearm()` opens it again.

The state is two small files on tmpfs, so any process (any language) can read or set it and a
check costs a couple of microseconds:

    python3 motion_gate.py status | stop [reason] | pause [reason] | rearm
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


def _write(path: str, text: str) -> None:
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)  # readers never see a half-written file


def stop(reason: str = "stop", pause: bool = False) -> None:
    _write(_stop_file(), f"{'pause' if pause else 'stop'}\t{reason}\t{time.time():.3f}\n")


def pause(reason: str = "pause") -> None:
    stop(reason, pause=True)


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
        with open(_stop_file()) as f:
            kind, reason = (f.read().split("\t") + ["", ""])[:2]
        return ("pause" if kind == "pause" else "stop", reason or kind)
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
