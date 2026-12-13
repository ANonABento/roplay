"""Picks notice a vendor collision-detection trip, and the vendor payload follows the hand (user 12-13).

The vendor's (AgiBot's) contact detection is switched on at robot bring-up now (vendor_safety.py `on`), so it guards
our pick-and-place motions too. Before 12-13 only a gesture play watched for its trip (gesture_player: TripWatch every
tick, ContactTrip, the gate latched to STOP); a pick carried on as if nothing had happened. This module is the pick
side of the same thing, run by RealG2 (one PickGuard per RealG2):

1. **A trip stops the pick.** A pick span (`span()`: a pick, a drop, a put-back, a way home; spans nest) takes a
   vendor_safety.TripWatch at its start -- the motion control's state then, refused when it is already in error or
   STOP -- and RealG2 reads it on every servo tick, before every gripper command, and on every tick a PAUSE holds
   (`tick()`, a cached topic, ~3 us). A trip raises vendor_safety.ContactTrip (the gesture path's own class, a
   SafetyViolation: nothing in the skills catches it and the voice session / pick_place hold for a person). RealG2
   then latches the gate to STOP and lets go of the arm, exactly as a gesture's trip does. The trip says where:
   "tripped at <phase>" (`phase_of`: reach, grasp, lift, carry, drop, return), from the skills' activity
   (SimSkills.activity, e.g. "discard:carry:can_0"). It is in the robot log (`contact_trip`), RealG2's receipt
   (`contact_trip`) and the exception (pick_place's run log, the voice receipt).
   The trip stays LATCHED: every later servo tick or gripper command raises the same ContactTrip, so no `finally`, no
   recovery and no next step of the plan moves the arm. It clears only on the explicit path: the vendor's error
   cleared (`vendor_safety clear`), then RESET and START on the console (the gate open again) -- checked at the next
   command, logged.
2. **The payload is the item's estimated weight while it is in the hand.** Told 0 kg, the vendor's observer sees a
   full can as an external torque. After a confirmed grasp (the close passed grab's stall checks and the lift or the
   lift probe starts: activity "pick:lift:<item>" / "pick:probe:<item>"), the arm's payload is set to the item's
   ESTIMATED mass (the scene's `mass`: the eyes' estimate, the number the squeeze is sized from, without the +1 sigma
   the squeeze adds -- an inflated payload makes the detection less sensitive). It goes back to 0 kg on any gripper
   command that opens (the drop, a miss, a put-back), on a trip, when a span ends by an exception (an abort: STOP, a
   safety refusal, a stop word, an error), at RealG2's start (whatever a previous process left) and on RESET
   (home.py go: `reset_payload`).
   **The GDK call is not bound.** `Robot.set_payload` / `get_payload` exist by name (docs/research/
   vendor_assets_thor_1212.md #7, read on the Thor 12-12), but their arguments (which arm, units, centre of mass,
   the struct) were never read, and no doc or code on this side says. `gdk_payload_port` therefore returns None with
   that reason, and the payload half stays OFF even when asked for. Robot day: `python -m
   roplay.runtime.g2.vendor_safety payload-doc` (read only) prints the call's docstring and what get_payload reads;
   then bind it in `gdk_payload_port` (the sequencing above is done and tested against a fake port).

One setting, env ROPLAY_PICK_TRIP (read once per RealG2, loud):
    unset / "on" / "1"   the trip watch ON, the payload OFF (the default)
    "payload"            the trip watch ON and the payload ON -- only once the GDK call is bound; until then: OFF, why
    "off" / "0"          neither (picks as before 12-13)
Nothing here changes a speed limit or any other safety rule: it only stops (and tells the vendor the hand's load).
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from roplay.robot.safety import SafetyViolation
from roplay.runtime.g2 import vendor_safety as VS
from roplay.runtime.g2.vendor_safety import ContactTrip

ENV = "ROPLAY_PICK_TRIP"
SIDES = ("left", "right")
# the skills' stage (SimSkills.activity "<tool>:<stage>:<item>"; grab.py's stage names) -> the phase said and logged
PHASES = {"reach": "reach", "pre": "reach", "reach_replay": "reach",
          "grasp": "grasp", "close": "grasp", "open": "grasp",
          "lift": "lift", "probe": "lift", "put_back": "lift",
          "carry": "carry",
          "lower": "drop", "release": "drop",
          "rise": "return", "retreat": "return", "back_off": "return"}
LIFT_STAGES = ("lift", "probe")  # a confirmed grasp starts lifting the item: the payload is set here


def setting(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """ROPLAY_PICK_TRIP read: {"watch": bool, "payload": bool (asked for), "raw": str}. A value it doesn't know is
    the default (watch on), said in "bad"."""
    raw = (os.environ if env is None else env).get(ENV, "").strip().lower()
    if raw in ("", "on", "1", "true", "yes", "watch"):
        return {"watch": True, "payload": False, "raw": raw}
    if raw == "payload":
        return {"watch": True, "payload": True, "raw": raw}
    if raw in ("off", "0", "false", "no"):
        return {"watch": False, "payload": False, "raw": raw}
    return {"watch": True, "payload": False, "raw": raw, "bad": f"{ENV}={raw!r} unknown: the default (watch on)"}


def phase_of(activity: str) -> Tuple[str, str, str]:
    """(phase, stage, item) of a SimSkills activity ("discard:carry:can_0" -> ("carry", "carry", "can_0")). No
    activity (between the skills' stages: the way home after a drop or a miss, a recovery) -> "return"."""
    parts = (activity or "").split(":")
    tool = parts[0] if parts else ""
    stage = parts[1] if len(parts) > 1 else ""
    item = parts[2] if len(parts) > 2 else ""
    if not stage:
        return ("return" if not tool or tool in ("pick", "discard", "place") else tool), stage, item
    if tool == "hand_over":
        return "hand_over", stage, item
    if tool == "go_to":
        return "drive", stage, item
    return PHASES.get(stage, stage), stage, item


def side_of(end_effector: str) -> str:
    """The arm of a profile end effector ("right_tool" -> "right")."""
    return end_effector.split("_")[0]


class PayloadUnavailable(RuntimeError):
    """The vendor payload can't be set from here (the GDK call is not bound / not there)."""


def gdk_payload_port(gdk_robot) -> Tuple[Optional[Callable[[str, float], None]], str]:
    """(set(side, kg), "") when the vendor payload can be set from here, else (None, why). NOT BOUND (module doc 2):
    the GDK's set_payload exists by name only; its arguments were never read, so nothing guesses them."""
    if not callable(getattr(gdk_robot, "set_payload", None)):
        return None, "the GDK Robot has no set_payload"
    return None, ("the GDK's Robot.set_payload exists but its arguments are unconfirmed (never read: run "
                  "`python -m roplay.runtime.g2.vendor_safety payload-doc` on the Thor, then bind it in "
                  "roplay.runtime.g2.pick_guard.gdk_payload_port)")


class PickGuard:
    """RealG2's pick-side trip watch and payload (module doc). `gdk`: the GDK Robot (get_motion_control_status);
    `gate`: the motion gate module; `scene_mass(item)`: the item's estimated mass (kg) or None; `port(side, kg)`: the
    payload setter (None: payload off). Nothing here moves the robot."""

    def __init__(self, gdk, gate, *, log: Callable[[str], None] = print,
                 record: Callable[..., None] = lambda kind, **d: None,
                 scene_mass: Callable[[str], Optional[float]] = lambda item: None,
                 watch: bool = True, port: Optional[Callable[[str, float], None]] = None,
                 open_dir: Optional[Dict[str, float]] = None, now: Callable[[], float] = time.time):
        self.gdk, self.gate, self.log, self.record = gdk, gate, log, record
        self.scene_mass, self.watch_on, self.port, self.now = scene_mass, bool(watch), port, now
        self.open_dir = dict(open_dir or {})  # end effector -> +1 / -1: the sign of a command step that opens it
        self.depth = 0  # pick spans open (they nest: a drop's way home inside the drop)
        self.span_what = ""
        self.watch: Optional[VS.TripWatch] = None
        self.trip: Optional[Dict[str, Any]] = None  # LATCHED until the explicit clear (module doc 1)
        self.trips: List[Dict[str, Any]] = []  # every trip this RealG2 saw
        self.activity = ""
        self.payload_kg: Dict[str, float] = {s: 0.0 for s in SIDES}
        self.payload_log: List[Dict[str, Any]] = []  # every set: side, kg, why, ok
        self._grip_cmd: Dict[str, float] = {}  # end effector -> its last command
        self._closed: Dict[str, bool] = {}  # end effector -> closed since its last opening command

    # --- 1. the trip ---------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def span(self, what: str) -> Iterator[None]:
        """A pick span: watched from its start (the outermost one takes the TripWatch). Ends by an exception: the
        payload back to 0 (an abort). The trip (if any) stays latched after it."""
        if self.depth == 0:
            self.span_what = what
            self.before_command()
            if self.watch_on:
                try:
                    w = VS.TripWatch(self.gdk)
                except Exception as e:  # noqa: BLE001 -- unwatched is not moved (as gesture_player)
                    raise SafetyViolation(f"refused before moving: the vendor's motion control could not be read "
                                          f"({type(e).__name__}: {e})"[:300]) from e
                if why := w.refused():
                    self.record("pick_refused", why=why, what=what)
                    self.log(f"[real] {what} refused before moving: {why}")
                    raise SafetyViolation("refused before moving: " + why)
                self.watch = w
        self.depth += 1
        try:
            yield
        except BaseException as e:
            self.payload_zero(f"{what} ended: {type(e).__name__}")
            raise
        finally:
            self.depth -= 1
            if self.depth == 0:
                if self.watch is not None:
                    self.record("trip_watch", what=what, **{k: v for k, v in self.watch.summary().items()
                                                            if k in ("checks", "peak_disturbance_nm")})
                self.watch = None

    def before_command(self) -> None:
        """Before any servo tick or gripper command: a latched trip refuses it (the same ContactTrip), unless the
        explicit path cleared it -- the gate open again (RESET + START) and the motion control out of error."""
        if self.trip is None:
            return
        st = self.gate.state()
        if st is None:
            try:
                m = VS.mc_state(self.gdk)
            except Exception:  # noqa: BLE001 -- unreadable: still tripped
                m = {"error_code": 1, "mode": VS.MC_STOP}
            if not m["error_code"] and m["mode"] != VS.MC_STOP:
                was, self.trip = self.trip, None
                self.record("trip_cleared", phase=was.get("phase"), activity=was.get("activity"))
                self.log(f"[real] the trip at {was.get('phase')} is cleared (the motion control out of error, the "
                         f"gate open again after RESET / START): the arm may move again")
                return
        raise ContactTrip(self.trip)

    def tick(self) -> None:
        """Once per servo tick (and before a gripper command, and while a PAUSE holds): the latch, then the watch.
        A new trip: recorded, the payload to 0, ContactTrip (RealG2 latches the gate and lets go)."""
        if self.trip is not None:
            raise ContactTrip(self.trip)
        if self.watch is None:
            return
        t = self.watch.check()
        if t is None:
            return
        phase, stage, item = phase_of(self.activity)
        t = dict(t, phase=phase, stage=stage, item=item, activity=self.activity, span=self.span_what,
                 vendor_why=t.get("why"), why=f"tripped at {phase} ({self.activity or self.span_what}): {t.get('why')}")
        self.trip = t
        self.trips.append(t)
        self.record("contact_trip", trip_kind=t["kind"], **{k: t[k] for k in ("phase", "stage", "item", "activity",
                                                                               "span", "why", "peak_disturbance_nm")})
        self.log(f"[real] TRIPPED at {phase}: {t['vendor_why']} -- the arm holds; the gate is latched to STOP; "
                 f"clear the vendor's error, then RESET")
        self.payload_zero(f"tripped at {phase}")
        raise ContactTrip(t)

    # --- 2. the payload ------------------------------------------------------------------------------------------
    def on_activity(self, what: str) -> None:
        """SimSkills.activity changed. A lift (or the lift probe) of an item a gripper has closed on since it last
        opened: that arm's payload = the item's estimated mass."""
        self.activity = what or ""
        if self.port is None:
            return
        _, stage, item = phase_of(self.activity)
        if stage not in LIFT_STAGES or not item:
            return
        closed = [ee for ee, c in self._closed.items() if c]
        if len(closed) != 1:
            return  # (no hand closed on it, or two: nothing to tell which)
        side = side_of(closed[0])
        if self.payload_kg.get(side):
            return  # already set for this hold
        kg = self.scene_mass(item)
        if kg is None or not kg > 0.0:
            self.record("payload_skip", side=side, item=item, why="no mass estimate")
            self.log(f"[real] payload: no mass estimate for {item}: the {side} arm's payload stays 0 kg")
            return
        self._set(side, float(kg), f"holding {item} (estimated mass)")

    def on_gripper(self, end_effector: str, command: float) -> None:
        """A gripper command is about to go out: closing marks the hand closed; opening (any step toward open)
        sets its arm's payload back to 0 first."""
        prev = self._grip_cmd.get(end_effector)
        self._grip_cmd[end_effector] = float(command)
        if prev is None or abs(command - prev) < 1e-6:
            return
        opening = (command - prev) * self.open_dir.get(end_effector, -1.0) > 0
        self._closed[end_effector] = not opening
        if opening:
            side = side_of(end_effector)
            if self.payload_kg.get(side):
                self._set(side, 0.0, "the gripper opens")

    def payload_zero(self, why: str) -> None:
        """Every arm with a payload set back to 0 kg (a trip, an abort, RESET)."""
        for side, kg in list(self.payload_kg.items()):
            if kg:
                self._set(side, 0.0, why)

    def _set(self, side: str, kg: float, why: str) -> None:
        if self.port is None:
            return
        ok, err = True, None
        try:
            self.port(side, kg)
        except Exception as e:  # noqa: BLE001 -- never a reason to move or not: logged (0 kg is the safe side)
            ok, err = False, f"{type(e).__name__}: {e}"[:200]
        if ok:  # (a failed reset keeps the old number: the next reset tries again)
            self.payload_kg[side] = kg
        row = {"side": side, "kg": round(kg, 4), "why": why, "ok": ok, "t": round(self.now(), 3),
               **({"error": err} if err else {})}
        self.payload_log.append(row)
        self.record("payload_set", **row)
        self.log(f"[real] payload {side} arm -> {kg:.3f} kg ({why})" + ("" if ok else f" FAILED: {err}"))

    def summary(self) -> Dict[str, Any]:
        return {"watch": self.watch_on, "payload": self.port is not None, "trip": self.trip, "trips": len(self.trips),
                "payload_kg": dict(self.payload_kg), "payload_log": list(self.payload_log[-20:])}


def reset_payload(gdk_robot, log: Callable[[str], None] = print, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """RESET (home.py go): both arms' payload to 0 kg when the payload half is on (ROPLAY_PICK_TRIP=payload and the GDK
    call bound). Returns what it did or why not; never raises (RESET must still bring the arms home)."""
    s = setting(env)
    if not s["payload"]:
        return None
    port, why = gdk_payload_port(gdk_robot)
    if port is None:
        log(f"[reset] payload not reset: {why}")
        return why
    try:
        for side in SIDES:
            port(side, 0.0)
    except Exception as e:  # noqa: BLE001
        log(f"[reset] payload reset FAILED: {type(e).__name__}: {e}")
        return f"failed: {type(e).__name__}: {e}"
    log("[reset] payload 0 kg on both arms")
    return "payload 0 kg on both arms"
