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
   (home.py go: `reset_payload`) and on `vendor_safety clear`.
3. **The GDK call (bound 12-13, `GdkPayload`).** Read on the Thor 12-13 and from the vendor's own tool
   (docs/vendor/payload_gdk.py): `Robot.set_payload(PayloadInfo) -> int`, `Robot.get_payload() -> PayloadInfo`;
   PayloadInfo {left_arm, right_arm: InertiaInfo}; InertiaInfo {mass kg, center_of_mass [3] m, inertia [9]
   row-major kg*m^2}. The vendor hangs a virtual link arm_{l,r}_payload under arm_{l,r}_end_link: the COM is in
   that frame; mass <= 0 is "no payload"; an inertia left out is diag(1, 1, 1) on the server (huge: never left out
   here); a side never set reads mass 0, inertia diag(1, 1, 1); a motion-control restart drops the link (so it is set
   again at every grasp, never assumed to persist). One message carries both arms: the other arm gets what we last
   told it. What a hold sends:
   - mass: the scene's estimated mass (above), as is;
   - COM: the item's centre in arm_*_end_link at the lift's start, from RealG2's mirror (the joints read now, the
     item where the eyes put it: the hand has just closed round it). Further than COM_MAX_FROM_TCP from the TCP
     (a stale mirror) or not computable: the TCP point (TCP_IN_END_LINK, the fingertips' grasp centre);
   - inertia: the item's fitted shape and size as a solid body of that mass, turned into arm_*_end_link
     (`inertia_of`: ~5e-4 kg*m^2 for a can), never the server's default.
   Every set is read back with get_payload (logged, in the receipt's payload_log) and must read the mass sent;
   otherwise it failed. A failed set never leaves a nonzero payload believed cleared (`PickGuard._set`).
   Robot day: `python -m roplay.runtime.g2.vendor_safety payload-get` (read only) and `payload-check right 0.35`
   (set, read back, clear, read back; nothing moves).

One setting, env ROPLAY_PICK_TRIP (read once per RealG2, loud):
    unset / "payload"    the trip watch ON and the payload ON (the default since 12-14, user: with the effort squeeze
                         the full can is lifted, and unbound its weight reads as a collision mid-carry; the tap test
                         -- a real bump mid-carry must still trip -- is first on 12-15)
    "on" / "1" / "watch" the trip watch ON, the payload OFF (the default until 12-14)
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
    if raw in ("", "payload"):
        return {"watch": True, "payload": True, "raw": raw}
    if raw in ("on", "1", "true", "yes", "watch"):
        return {"watch": True, "payload": False, "raw": raw}
    if raw in ("off", "0", "false", "no"):
        return {"watch": False, "payload": False, "raw": raw}
    return {"watch": True, "payload": True, "raw": raw, "bad": f"{ENV}={raw!r} unknown: the default (watch + payload)"}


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


class PayloadFailed(RuntimeError):
    """A set_payload that did not take: a nonzero return code, or get_payload read back something else."""


# --- 3. the GDK call (module doc 3) ------------------------------------------------------------------------------------
# The OmniPicker's TCP (the fingertips' grasp centre) in arm_{l,r}_end_link: the twin model's site {left,right}_tool_tcp
# (data/twin/g2 g2.xml: 0.1383 m on the gripper base, which sits 5.1 mm out of the flange; tests check it against the
# compiled model, both arms within 0.1 mm). The fallback centre of mass when the mirror can't place the item, and the
# COM the robot-day check uses for a full can.
TCP_IN_END_LINK = (0.0, 0.0, 0.1434)
COM_MAX_FROM_TCP = 0.08  # m: an item centre further than this from the TCP is not in the hand (a stale mirror): TCP
MASS_TOL = 0.005  # kg: get_payload must read back the mass set within this
POINT_RADIUS = 0.03  # m: an item without a shape is a solid ball this size (inertia 2/5 m r^2: ~1e-4 kg m^2 for a can)
CAN_DIMS = (0.033, 0.122)  # m: a 355 ml can (radius, height), for the robot-day check
ZERO9 = (0.0,) * 9


def inertia_of(shape: Optional[str], dims: Optional[List[float]], kg: float,
               rot: Optional[Any] = None) -> List[float]:
    """A solid body's 3x3 inertia about its centre, row-major, kg*m^2, in the frame `rot` maps it into (rot: a 3x3
    rotation, item frame -> arm_*_end_link; None: the item's own axes). Cylinder dims (radius, height), axis z; a box /
    mesh / superquadric / tray its full x, y, z; nothing known: a ball of POINT_RADIUS. NEVER the vendor's default
    diag(1, 1, 1) (module doc 3: ~1000x a can's)."""
    kg = max(float(kg), 0.0)
    if shape == "cylinder" and dims and len(dims) >= 2:
        r, h = float(dims[0]), float(dims[1])
        d = [kg * (3 * r * r + h * h) / 12.0] * 2 + [kg * r * r / 2.0]
    elif shape in ("box", "mesh", "superquadric", "tray") and dims and len(dims) >= 3:
        x, y, z = (float(v) for v in dims[:3])
        d = [kg * (y * y + z * z) / 12.0, kg * (x * x + z * z) / 12.0, kg * (x * x + y * y) / 12.0]
    else:
        d = [0.4 * kg * POINT_RADIUS ** 2] * 3
    if rot is None:
        return [d[0], 0.0, 0.0, 0.0, d[1], 0.0, 0.0, 0.0, d[2]]
    R = [[float(rot[i][j]) for j in range(3)] for i in range(3)]
    out = [sum(R[i][k] * d[k] * R[j][k] for k in range(3)) for i in range(3) for j in range(3)]  # R diag(d) R^T
    return [round(v, 9) for v in out]


def _side_read(info) -> Dict[str, Any]:
    return {"mass": float(getattr(info, "mass", 0.0) or 0.0),
            "center_of_mass": [float(v) for v in (getattr(info, "center_of_mass", None) or [])],
            "inertia": [float(v) for v in (getattr(info, "inertia", None) or [])]}


class GdkPayload:
    """The vendor payload through the GDK (read on the Thor 12-13; docs/vendor/payload_gdk.py, the vendor's own tool):
    Robot.set_payload(PayloadInfo) -> int (0: done), Robot.get_payload() -> PayloadInfo; PayloadInfo.left_arm /
    .right_arm are InertiaInfo {mass kg, center_of_mass [3] m in arm_{l,r}_end_link, inertia [9] row-major kg*m^2}.
    One message carries BOTH arms, so every set sends the other arm what this side last told the vendor for it
    (`told`; 0 kg at first) -- never a default that would clobber a hand that holds something. mass <= 0 is the
    vendor's "no payload" (it writes mass, COM and inertia zero). Every set is read back (get_payload): the side set
    must read the mass sent, else PayloadFailed (and `told` keeps what was there before)."""

    def __init__(self, robot, mod):
        self.robot, self.mod = robot, mod
        self.told: Dict[str, Tuple[float, Tuple[float, ...], Tuple[float, ...]]] = {
            s: (0.0, (0.0, 0.0, 0.0), ZERO9) for s in SIDES}
        self.last_read: Optional[Dict[str, Any]] = None

    @staticmethod
    def _norm(kg: float, com, inertia) -> Tuple[float, Tuple[float, ...], Tuple[float, ...]]:
        kg = float(kg)
        if not kg > 0.0:  # the vendor's clear (payload_gdk.py --clear: mass 0, COM 0)
            return 0.0, (0.0, 0.0, 0.0), ZERO9
        com = tuple(float(v) for v in (com if com is not None else TCP_IN_END_LINK))
        inertia = tuple(float(v) for v in (inertia if inertia is not None else inertia_of(None, None, kg)))
        if len(com) != 3 or len(inertia) != 9:
            raise ValueError(f"payload: COM needs 3 numbers, inertia 9 (got {len(com)}, {len(inertia)})")
        return kg, com, inertia

    def _info(self, t):
        ii = self.mod.InertiaInfo()
        ii.mass, ii.center_of_mass, ii.inertia = t[0], list(t[1]), list(t[2])
        return ii

    def send(self, want: Dict[str, Tuple[float, Tuple[float, ...], Tuple[float, ...]]]) -> Dict[str, Any]:
        """Both arms as `want`, then read back; PayloadFailed unless each arm reads the mass sent."""
        p = self.mod.PayloadInfo()
        p.left_arm, p.right_arm = self._info(want["left"]), self._info(want["right"])
        rc = self.robot.set_payload(p)
        if rc != 0:
            raise PayloadFailed(f"set_payload returned {rc!r}")
        back = self.read()
        bad = [f"{s} reads {back[s]['mass']:.3f} kg, sent {want[s][0]:.3f}" for s in SIDES
               if abs(back[s]["mass"] - want[s][0]) > MASS_TOL]
        if bad:
            raise PayloadFailed("get_payload after set_payload: " + "; ".join(bad))
        self.told = dict(want)
        return back

    def __call__(self, side: str, kg: float, com=None, inertia=None) -> Dict[str, Any]:
        """One arm's payload (the other arm as last told); returns what get_payload read back."""
        if side not in SIDES:
            raise ValueError(f"payload: unknown arm {side!r}")
        want = dict(self.told)
        want[side] = self._norm(kg, com, inertia)
        return self.send(want)

    def clear_all(self) -> Dict[str, Any]:
        """Both arms 0 kg in one message, read back."""
        return self.send({s: self._norm(0.0, None, None) for s in SIDES})

    def read(self) -> Dict[str, Any]:
        """get_payload: {"left": {mass, center_of_mass, inertia}, "right": {...}}. A side never set (or dropped by a
        motion-control restart) reads mass 0, COM 0, inertia diag(1, 1, 1): mass 0 is "no payload"."""
        p = self.robot.get_payload()
        self.last_read = {"left": _side_read(getattr(p, "left_arm", None)),
                          "right": _side_read(getattr(p, "right_arm", None))}
        return self.last_read


def _gdk_module(gdk_robot, gdk_module=None):
    if gdk_module is not None:
        return gdk_module
    import sys

    for name in (type(gdk_robot).__module__, "agibot_gdk"):
        m = sys.modules.get(name)
        if m is not None and hasattr(m, "PayloadInfo"):
            return m
    return sys.modules.get("agibot_gdk")


def gdk_payload_port(gdk_robot, gdk_module=None) -> Tuple[Optional[GdkPayload], str]:
    """(GdkPayload, "") when the vendor payload can be set from here, else (None, why). `gdk_module`: the agibot_gdk
    module (PayloadInfo, InertiaInfo); None: looked up from the robot's class / sys.modules."""
    if not callable(getattr(gdk_robot, "set_payload", None)):
        return None, "the GDK Robot has no set_payload"
    if not callable(getattr(gdk_robot, "get_payload", None)):
        return None, "the GDK Robot has no get_payload (a set could not be read back)"
    mod = _gdk_module(gdk_robot, gdk_module)
    missing = [n for n in ("PayloadInfo", "InertiaInfo") if not hasattr(mod, n)]
    if mod is None or missing:
        return None, f"the GDK module has no {', '.join(missing) or 'PayloadInfo / InertiaInfo'}"
    return GdkPayload(gdk_robot, mod), ""


class PickGuard:
    """RealG2's pick-side trip watch and payload (module doc). `gdk`: the GDK Robot (get_motion_control_status);
    `gate`: the motion gate module; `scene_mass(item)`: the item's estimated mass (kg) or None; `port(side, kg)`: the
    payload setter (None: payload off). Nothing here moves the robot."""

    def __init__(self, gdk, gate, *, log: Callable[[str], None] = print,
                 record: Callable[..., None] = lambda kind, **d: None,
                 scene_mass: Callable[[str], Optional[float]] = lambda item: None,
                 watch: bool = True, port: Optional[Callable[..., Any]] = None,
                 open_dir: Optional[Dict[str, float]] = None, now: Callable[[], float] = time.time,
                 geometry: Callable[[str, str, float], Optional[Dict[str, Any]]] = lambda side, item, kg: None):
        self.gdk, self.gate, self.log, self.record = gdk, gate, log, record
        self.scene_mass, self.watch_on, self.port, self.now = scene_mass, bool(watch), port, now
        self.geometry = geometry  # (side, item, kg) -> {"com": [3], "inertia": [9], "how": str} in arm_*_end_link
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
        geo: Dict[str, Any] = {}
        try:
            geo = dict(self.geometry(side, item, float(kg)) or {})
        except Exception as e:  # noqa: BLE001 -- the COM / inertia unknown: the TCP and a small ball (GdkPayload)
            self.log(f"[real] payload: {item}'s centre in the hand not computed ({type(e).__name__}: {e}): the TCP")
        self._set(side, float(kg), f"holding {item} (estimated mass)", com=geo.get("com"),
                  inertia=geo.get("inertia"), how=geo.get("how"))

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

    def _call(self, side: str, kg: float, com=None, inertia=None) -> Tuple[bool, Optional[str], Any]:
        try:
            if kg > 0.0 and (com is not None or inertia is not None):
                back = self.port(side, kg, com=com, inertia=inertia)
            else:
                back = self.port(side, kg)
            return True, None, back
        except Exception as e:  # noqa: BLE001 -- never a reason to move or not: logged (0 kg is the safe side)
            return False, f"{type(e).__name__}: {e}"[:200], None

    def _set(self, side: str, kg: float, why: str, com=None, inertia=None, how: Optional[str] = None) -> None:
        """One arm's payload. A failed set never leaves a nonzero payload believed cleared: a failed clear keeps the
        old number (every later clear -- the next opening, an abort, a trip, RESET -- tries again); a failed set of a
        nonzero mass (the vendor may or may not hold it) is cleared at once, and when that fails too the arm is
        believed to hold the mass (so the clears above retry it)."""
        if self.port is None:
            return
        ok, err, back = self._call(side, kg, com, inertia)
        if ok:
            self.payload_kg[side] = kg
        row = {"side": side, "kg": round(kg, 4), "why": why, "ok": ok, "t": round(self.now(), 3),
               **({"com": [round(float(v), 4) for v in com]} if com is not None and kg > 0 else {}),
               **({"inertia": [float(f"{float(v):.3g}") for v in inertia]} if inertia is not None and kg > 0 else {}),
               **({"how": how} if how and kg > 0 else {}),
               **({"read_back": {s: round(float(back[s]["mass"]), 4) for s in SIDES}}
                  if isinstance(back, dict) and all(s in back for s in SIDES) else {}),
               **({"error": err} if err else {})}
        self.payload_log.append(row)
        self.record("payload_set", **row)
        self.log(f"[real] payload {side} arm -> {kg:.3f} kg ({why})"
                 + (f" com {row['com']} ({how})" if "com" in row else "")
                 + (f"; get_payload reads {row['read_back']}" if "read_back" in row else "")
                 + ("" if ok else f" FAILED: {err}"))
        if not ok and kg > 0.0:  # maybe half-done: back to 0 now, else believed set (the clears retry it)
            ok0, err0, back0 = self._call(side, 0.0)
            if ok0:
                self.payload_kg[side] = 0.0
            else:
                self.payload_kg[side] = kg
            row0 = {"side": side, "kg": 0.0, "why": f"the set of {kg:.3f} kg failed: cleared", "ok": ok0,
                    "t": round(self.now(), 3), **({"error": err0} if err0 else {})}
            self.payload_log.append(row0)
            self.record("payload_set", **row0)
            self.log(f"[real] payload {side} arm -> 0.000 kg (the set failed)" + (
                "" if ok0 else f" FAILED too: {err0} -- believed {kg:.3f} kg until a clear reads back 0"))

    def summary(self) -> Dict[str, Any]:
        return {"watch": self.watch_on, "payload": self.port is not None, "trip": self.trip, "trips": len(self.trips),
                "payload_kg": dict(self.payload_kg), "payload_log": list(self.payload_log[-20:])}


def reset_payload(gdk_robot, log: Callable[[str], None] = print, env: Optional[Dict[str, str]] = None,
                  gdk_module=None) -> Optional[str]:
    """RESET (home.py go) and `vendor_safety clear`: both arms' payload to 0 kg in one message, read back, when the
    payload half is on (ROPLAY_PICK_TRIP=payload). Returns what it did or why not; never raises (RESET must still
    bring the arms home)."""
    s = setting(env)
    if not s["payload"]:
        return None
    port, why = gdk_payload_port(gdk_robot, gdk_module)
    if port is None:
        log(f"[reset] payload not reset: {why}")
        return why
    try:
        back = port.clear_all()
    except Exception as e:  # noqa: BLE001
        log(f"[reset] payload reset FAILED: {type(e).__name__}: {e}")
        return f"failed: {type(e).__name__}: {e}"
    log(f"[reset] payload 0 kg on both arms (get_payload reads left {back['left']['mass']:.3f} kg, "
        f"right {back['right']['mass']:.3f} kg)")
    return "payload 0 kg on both arms"
