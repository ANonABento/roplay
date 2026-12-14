"""The vendor's own contact (external collision) detection on the G2, read and watched from our side (12-12).

User 12-12: "Remove our safety limits: the vendor's numbers are way more valid than ours." Operator-mode gestures run
under the maker's per-joint limits only (roplay.runtime.g2.gesture_player `vendor_use`) -- and only while the maker's
own safety layer is on: its contact detection, at the sensitivity its own gestures run with.

What the vendor has (read on the Thor 12-12, read-only; docs/research/vendor_safety_match_1212.md):
- GDK `Robot.get_collision_detection_config()` / `set_collision_detection_config(cfg)`: a CollisionDetectionConfig
  {is_enabled bool, sensitivity int 1 low / 2 medium / 3 high ("higher is more sensitive"), checkout_timeout_ms int}.
  The motion control's WBC observer (MC/wbc_observer/default.yaml collision.external) compares each arm joint's
  estimated external torque with its threshold (N*m, J1-2 / J3-7: high 2.1 / 0.8, medium 4.2 / 1.7, low 6.2 / 2.5)
  and enters COLLIDED when at least 3 joints are over for `checkout_timeout_ms` control cycles (the MC log calls it
  enter_cycles). Off after every boot (`is_enable: false` in the yaml); the robot read back 12-12: off, sensitivity 3,
  checkout 5. The vendor's own gestures run it at MEDIUM, checkout 10, dynamic threshold on
  (~/app/conf/task_manager/guangtie/safety_conf.json passive_safety).
- On a trip (GDK docs, set_collision_detection_config; MC fault table ~/app/share/fault_codes): the controller switches
  the arm to joint position control (control_mode 1) and stops the motion in progress; the fault is
  MC_SAFETY_COMMON_EXTERNAL_COLLISION (0x0103040000000002, "exceeded the external collision threshold"); the motion
  control holds STOP and refuses to leave it while a WBC safety error is set ("mc has detected error from state {},
  reject to exit STOP"); `Robot.clear_motion_control_error()` clears it (after the cause is gone).
  `get_motion_control_status()` carries mode (0 stop, 1 servo, 2 plan), control_mode (1 position, 2 cartesian
  impedance, 3 joint impedance: the boot default), error_code, error_msg and arm_disturbance_force (N*m per arm joint).
  What exactly our 100 Hz servo stream sees during a trip has not been observed yet: robot-day step 2.

What we do with it:
- `read_contact(robot)`: the config as read back (a getter, ~0.3 ms: a service call; once per play).
- `TripWatch(robot)`: the motion control's state at the start of a play, then `check()` every tick (a cached topic,
  ~3 us): an error code, a switch of control_mode, or the motion control going to STOP is a trip. gesture_player then
  latches our gate to STOP, records kind "contact", and nothing restarts by itself.
- Robot-day commands (run on the Thor; each prints what it read back):

    python -m roplay.runtime.g2.vendor_safety show     # read only: the config, the motion control status
    python -m roplay.runtime.g2.vendor_safety on       # contact detection ON at MEDIUM (checkout 10), read back
    python -m roplay.runtime.g2.vendor_safety off      # the undo: back to what `on` found (off), read back
    python -m roplay.runtime.g2.vendor_safety watch [secs]   # the push test: a trip latches our gate to STOP
    python -m roplay.runtime.g2.vendor_safety clear    # after a trip, nothing streaming: clear_motion_control_error
    python -m roplay.runtime.g2.vendor_safety payload-doc   # read only: set_payload's doc + what get_payload reads
    python -m roplay.runtime.g2.vendor_safety payload-get   # read only: get_payload, both arms
    python -m roplay.runtime.g2.vendor_safety payload-check [right|left] [kg]   # set (default right 0.35 kg: a
                       # full can at the TCP), read back, clear, read back; nothing streaming, nothing moves

Picks (12-13): the same TripWatch and ContactTrip guard every pick motion (roplay.runtime.g2.pick_guard, run by
RealG2); `clear` also sets the vendor payload back to 0 kg when the payload half is on (pick_guard.reset_payload;
the GDK call is pick_guard.GdkPayload, bound 12-13).

Nothing here moves the robot. `on` / `off` change the vendor's detection config (until the next boot); `watch` reads
the motion control at 100 Hz (TripWatch, as a play does) and on a trip latches our gate to STOP and prints what it
read, for at most `secs` (default 60); `clear` clears the motion control's error (it refuses while any process holds
our motion lock, so no stream can carry on, and unless our gate is at STOP).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Optional

from roplay.robot.safety import SafetyViolation
from roplay.runtime.g2 import g2math  # (pure numbers, no GDK)

HERE = os.path.dirname(os.path.abspath(__file__))

# MC_SAFETY_COMMON_EXTERNAL_COLLISION in the vendor's fault table (~/app/share/fault_codes/json/mc.json)
EXTERNAL_COLLISION_CODES = (0x0103040000000002,)
CONTACT_WORDS = ("collision", "碰撞", "external force", "外力")
POSITION_CONTROL = 1  # control_mode the vendor switches the arm to on a trip (GDK docs)
MC_STOP = 0  # MotionControlStatus.mode: 0 stop, 1 servo, 2 plan


class ContactTrip(SafetyViolation):
    """The vendor's contact detection (or its motion control) stopped the arm (TripWatch): the gate is latched to
    STOP; `trip` says what was read. Raised by a gesture play under the vendor's limits (gesture_player) and by any
    pick motion (pick_guard, RealG2). A SafetyViolation: nothing in the skills catches it, and no caller moves the arm
    on its own after it (RealG2.NO_RECOVER)."""

    def __init__(self, trip: Dict[str, Any]):
        super().__init__(str(trip.get("why")))
        self.trip = trip


def read_contact(robot) -> Dict[str, Any]:
    """The vendor's contact detection as it reads back now: {enabled, sensitivity, checkout_timeout_ms}."""
    c = robot.get_collision_detection_config()
    return {"enabled": bool(getattr(c, "is_enabled", False)), "sensitivity": int(getattr(c, "sensitivity", 0) or 0),
            "checkout_timeout_ms": int(getattr(c, "checkout_timeout_ms", 0) or 0)}


def contact_ok(cd: Dict[str, Any], need: int = g2math.VENDOR_CONTACT_SENSITIVITY_MIN) -> Optional[str]:
    """Why the config read back (`read_contact`) does not allow the vendor's limits; None when it does."""
    return g2math.contact_detection_ok(cd.get("enabled"), cd.get("sensitivity"), need)


def mc_state(robot) -> Dict[str, Any]:
    """The motion control's status now (GDK get_motion_control_status): mode, control_mode, error, disturbance."""
    m = robot.get_motion_control_status()
    dist = [float(x) for x in (getattr(m, "arm_disturbance_force", None) or [])]
    return {"mode": getattr(m, "mode", None), "control_mode": getattr(m, "control_mode", None),
            "error_code": int(getattr(m, "error_code", 0) or 0), "error_msg": str(getattr(m, "error_msg", "") or ""),
            "disturbance_nm": [round(x, 2) for x in dist]}


def is_contact(code: int, msg: str) -> bool:
    return int(code) in EXTERNAL_COLLISION_CODES or any(w in (msg or "").lower() for w in CONTACT_WORDS)


class TripWatch:
    """The motion control's state at the start of a play (`start`), then `check()` once per tick: why it tripped
    (a dict, kept in `trip`) or None. A trip: an error code set, the control mode switched (to position control: the
    vendor's documented reaction to a contact), or the motion control gone to STOP. `kind` is "contact" when the code
    or message is the vendor's external collision or the switch went to position control, else "mc_error"."""

    def __init__(self, robot):
        self.r = robot
        self.start = mc_state(robot)
        self.trip: Optional[Dict[str, Any]] = None
        self.checks = 0
        self.peak_disturbance = max([abs(x) for x in self.start["disturbance_nm"]], default=0.0)

    def refused(self) -> Optional[str]:
        """Why a play may not start (the motion control is in error already), or None."""
        s = self.start
        if s["error_code"]:
            return f"the vendor's motion control reports error {s['error_code']:#x} '{s['error_msg']}': clear it first"
        if s["mode"] == MC_STOP:
            return "the vendor's motion control is in STOP"
        return None

    def check(self) -> Optional[Dict[str, Any]]:
        if self.trip is not None:
            return self.trip
        now = mc_state(self.r)
        self.checks += 1
        self.peak_disturbance = max([self.peak_disturbance] + [abs(x) for x in now["disturbance_nm"]])
        s0, why, kind = self.start, None, "mc_error"
        if now["error_code"] and now["error_code"] != s0["error_code"]:
            why = f"the vendor's motion control set error {now['error_code']:#x} '{now['error_msg']}'"
            kind = "contact" if is_contact(now["error_code"], now["error_msg"]) else "mc_error"
        elif now["control_mode"] != s0["control_mode"]:
            why = f"the vendor switched the arm's control mode {s0['control_mode']} -> {now['control_mode']}"
            kind = "contact" if now["control_mode"] == POSITION_CONTROL else "mc_error"
        elif now["mode"] == MC_STOP and s0["mode"] != MC_STOP:
            why = "the vendor's motion control went to STOP"
        if why is None:
            return None
        if kind == "contact":
            why = "contact: the vendor's collision detection tripped (" + why + ")"
        self.trip = {"kind": kind, "why": why, "at": time.time(), "start": s0, "now": now,
                     "peak_disturbance_nm": round(self.peak_disturbance, 2)}
        return self.trip

    def summary(self) -> Dict[str, Any]:
        return {"checks": self.checks, "start": self.start, "trip": self.trip,
                "peak_disturbance_nm": round(self.peak_disturbance, 2)}


def payload_doc(robot) -> Dict[str, Any]:
    """READ ONLY: what the GDK says about its payload calls -- set_payload's docstring / signature (pybind puts the
    signature in the docstring) and get_payload's reading now. Never calls set_payload. For binding
    pick_guard.gdk_payload_port (its arguments were never read before 12-13)."""
    import inspect

    out: Dict[str, Any] = {}
    for name in ("set_payload", "get_payload"):
        fn = getattr(robot, name, None)
        if fn is None:
            out[name] = {"exists": False}
            continue
        try:
            sig = str(inspect.signature(fn))
        except (TypeError, ValueError):
            sig = None
        out[name] = {"exists": True, "doc": inspect.getdoc(fn) or "", "signature": sig}
    if getattr(robot, "get_payload", None) is not None:
        try:
            out["get_payload"] = repr(robot.get_payload())
        except Exception as e:  # noqa: BLE001 -- a reading that fails is still worth printing
            out["get_payload"] = f"{type(e).__name__}: {e}"
    for mod in (type(robot).__module__,):  # the payload struct the setter may take, if the GDK module has one
        m = sys.modules.get(mod)
        if m is not None:
            out["structs"] = {n: inspect.getdoc(getattr(m, n)) or "" for n in dir(m) if "payload" in n.lower()}
    return out


def payload_get(g, robot) -> int:
    """READ ONLY: get_payload, both arms (mass kg, COM m in arm_*_end_link, inertia row-major kg*m^2)."""
    from roplay.runtime.g2 import pick_guard

    port, why = pick_guard.gdk_payload_port(robot, g)
    if port is None:
        print(f"no payload call: {why}")
        return 1
    t0 = time.monotonic()
    back = port.read()
    print(json.dumps({"get_payload": back, "ms": round((time.monotonic() - t0) * 1e3, 1)}))
    print("read only: nothing was set")
    return 0


def payload_check(g, robot, side: str, kg: float) -> int:
    """Set `kg` on one arm (COM at the TCP, a full can's inertia; the other arm 0 kg), read back, clear both, read
    back. Nothing moves (but if the vendor feeds the payload to its gravity model the held arm may ease a little:
    the user at the e-stop). Pass: the arm reads `kg` (the other 0) after the set, and both 0 after the clear."""
    from roplay.runtime.g2 import pick_guard as PG

    if side not in PG.SIDES or not 0.0 < kg <= 1.0:
        print(f"refused: side must be left / right and 0 < kg <= 1.0 (got {side!r}, {kg})")
        return 2
    port, why = PG.gdk_payload_port(robot, g)
    if port is None:
        print(f"no payload call: {why}")
        return 1
    print(json.dumps({"before": port.read()}))
    com, inertia = list(PG.TCP_IN_END_LINK), PG.inertia_of("cylinder", list(PG.CAN_DIMS), kg)
    ok = True
    try:
        t0 = time.monotonic()
        back = port(side, kg, com=com, inertia=inertia)
        ms = round((time.monotonic() - t0) * 1e3, 1)
        print(json.dumps({"set": {"side": side, "kg": kg, "com": com, "inertia": inertia}, "set_and_read_ms": ms,
                          "read_back": back}))
        print(f"SET OK: the {side} arm reads {back[side]['mass']:.3f} kg")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"SET FAILED: {type(e).__name__}: {e}")
    finally:
        try:
            back = port.clear_all()
            print(json.dumps({"after_clear": back}))
            print("CLEARED: both arms read 0 kg")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"CLEAR FAILED: {type(e).__name__}: {e} -- run `payload-get`; RESET (home.py go) clears it too "
                  f"when ROPLAY_PICK_TRIP=payload")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


# --- robot-day commands (run on the Thor) -----------------------------------------------------------------------------
def _before_file() -> str:
    d = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "vendor_safety")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "before_on.json")


def _set(g, robot, enabled: bool, sensitivity: int, checkout_ms: int) -> Dict[str, Any]:
    c = g.CollisionDetectionConfig()
    c.is_enabled, c.sensitivity, c.checkout_timeout_ms = bool(enabled), int(sensitivity), int(checkout_ms)
    rc = robot.set_collision_detection_config(c)
    time.sleep(0.2)
    back = read_contact(robot)
    return {"rc": rc, "read_back": back}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("show", "on", "off", "watch", "clear", "payload-doc", "payload-get",
                                   "payload-check") or \
            len(argv) > {"watch": 2, "payload-check": 3}.get(argv[0], 1):
        print(__doc__)
        return 2
    what = argv[0]
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    import motion_gate  # noqa: E402

    with gdk() as g:
        robot = g.Robot()
        cd = read_contact(robot)
        print(json.dumps({"contact_detection": cd, "motion_control": mc_state(robot)}))
        if what == "payload-doc":  # read only: nothing is set
            print(json.dumps(payload_doc(robot), indent=1, default=str))
            print("read only: nothing was set")
            return 0
        if what == "payload-get":  # read only
            return payload_get(g, robot)
        if what == "payload-check":
            if (who := motion_gate.owner()) is not None:
                print(f"refused: {who} holds the motion lock (a stream may be alive); stop it first")
                return 1
            side = argv[1] if len(argv) > 1 else "right"
            kg = float(argv[2]) if len(argv) > 2 else 0.35
            return payload_check(g, robot, side, kg)
        if what == "show":
            why = contact_ok(cd)
            print("vendor limits allowed by the contact detection" if why is None else f"vendor limits NOT allowed: {why}")
            return 0
        if what == "on":
            if not os.path.exists(_before_file()):  # (the first `on` keeps what it found: `off` goes back to it)
                with open(_before_file(), "w") as f:
                    json.dump({**cd, "at": time.time()}, f)
            out = _set(g, robot, True, g2math.VENDOR_CONTACT_SENSITIVITY_MIN, g2math.VENDOR_CONTACT_CHECKOUT_MS)
            ok = contact_ok(out["read_back"])
            print(json.dumps(out))
            print("ON and read back" if ok is None else f"NOT confirmed: {ok}")
            return 0 if ok is None else 1
        if what == "off":
            try:
                with open(_before_file()) as f:
                    b = json.load(f)
            except (OSError, ValueError):
                b = {"enabled": False, "sensitivity": 3, "checkout_timeout_ms": 5}  # (the MC yaml's boot values)
            out = _set(g, robot, False, int(b.get("sensitivity") or 3), int(b.get("checkout_timeout_ms") or 5))
            print(json.dumps(out))
            if out["read_back"]["enabled"]:
                print("NOT off: it still reads back enabled")
                return 1
            try:
                os.remove(_before_file())
            except OSError:
                pass
            print("OFF and read back (as after a boot); vendor-limit gestures fall back to the operator caps")
            return 0
        if what == "watch":
            secs = float(argv[1]) if len(argv) > 1 else 60.0
            w = TripWatch(robot)
            if why := w.refused():
                print(f"not watching: {why}")
                return 1
            print(f"watching the vendor's motion control for {secs:g} s (contact detection: "
                  f"{'ON' if cd['enabled'] else 'OFF'} at {cd['sensitivity']}); push gently now", flush=True)
            t_end = time.monotonic() + secs
            while time.monotonic() < t_end:
                if (t := w.check()) is not None:
                    motion_gate.stop(f"{t['why']}"[:200])
                    print(json.dumps(t, default=str))
                    print(f"TRIP ({t['kind']}): our gate latched to STOP -- {motion_gate.state()}")
                    return 0
                time.sleep(0.01)
            print(json.dumps(w.summary(), default=str))
            print("no trip seen")
            return 1
        # clear: only with nothing streaming (no mover holds our lock) and the gate STOPPED
        if (who := motion_gate.owner()) is not None:
            print(f"refused: {who} holds the motion lock (a stream may still be alive); stop it first")
            return 1
        if (st := motion_gate.state()) is None or st[0] != "stop":
            print("refused: the gate is not at STOP; press STOP in the console first")
            return 1
        m = mc_state(robot)
        if not m["error_code"]:
            print("nothing to clear: the motion control reports no error")
            return 0
        rc = robot.clear_motion_control_error()
        time.sleep(0.5)
        from roplay.runtime.g2 import pick_guard  # (payload ON: back to 0 kg; off: nothing)

        pick_guard.reset_payload(robot, log=print, gdk_module=g)
        print(json.dumps({"rc": rc, "motion_control": mc_state(robot)}))
        print("cleared; RESET in the console before anything else moves" if not mc_state(robot)["error_code"]
              else "NOT cleared: the error is still set (is the arm still touching something?)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
