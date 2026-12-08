"""Demo 1 live: a person talks, the robot clears the table -- the voice loop drives the table job.

The brain, toolbox and arm code are the table job's (`roplay.orchestrator.table_job`, and on the
robot `RealG2` + `RehearsedSkills`, as `talk_table --real` runs them); this module only joins them
to a live voice session:

- **Hold on speech.** The voice loop's barge-in "hold" (a real word over the robot, while it talks
  *or* moves) trips `LiveReflex`; the arm holds on its next control tick, the tool's receipt says
  "stopped", and the brain stops deciding -- the person's words come next, as the next turn.
- **Safety first.** An operator stop (PAUSE/STOP) or a safety violation leaves the arm where it is
  for the human and refuses every further tool; a software error retreats up, then home, then the
  same. The brain is told, so it can tell the person.
- **A system PAUSE is not the person.** The console's PAUSE holds the real arm on the motion gate
  and invalidates the rehearsal. RESUME clears the system's speech cancel so a new request can start
  with a fresh look (`on_system`, called by system_state.follow).
- **A fresh look per real pick.** Each real `fetch` / `pick` refuses unless the scene is still
  fresh (roplay.runtime.g2.freshlook: captured less than $ROPLAY_LOOK_MAX_AGE_S ago and after the
  robot's last motion). Without eyes a real session opens only on a fresh look and does one pick.
- **The eyes in the loop** (`eyes`: roplay.runtime.g2.eyes_look -- eyes_scene.py --local on the
  Thor, or TwinEyes on a twin table). The menu is open: whatever the person names, the brain may
  order and fetch. The fetch's `look` step takes a fresh look for the person's words; one item
  chosen -> the look becomes the session's scene (the real arm's mirror is rebuilt around it, the
  item is labelled with the person's words) -> the pick rehearses on that very look, the look is
  checked again right before the arm moves, and the real pick + drop stay in the rehearsed tube.
  Several could be it, or nothing matches -> nothing moves and the brain is told to ask the person
  (never a guess). A `pick` on a stale look looks again first. A system PAUSE any time after a look
  began makes it stale (the table may have been touched): the next pick looks again. Short progress
  lines are said as it goes ("Let me take a look.", "Practising it first.", "Here goes."). A real
  fetch that finishes says "unchecked": nothing looks into the bin yet.
- **The look starts while the person is still being heard** (`prelook`). When the brain's prefetch
  (on the words heard so far, before the end of the turn is confirmed) goes for an item, the eyes
  start looking for it at once, in parallel with the end-of-turn wait, the speech recheck and the
  spoken reply (12-05: the request ended 17:10:24, the fetch's look began 17:10:28). The fetch's look
  step then uses that look instead of taking another -- the freshness rule, all of it checked when the
  look step claims it: the same item (the person's words, articles and case aside); started at most
  PRELOOK_MAX_AGE_S ($ROPLAY_PRELOOK_MAX_AGE_S, 6 s) before the claim (its frame is captured after
  it starts, so the frame is younger than that); no tool that moves anything ran since it started
  and no system PAUSE came; it didn't fail; and, real, its scene passes freshlook (captured after
  the robot's last motion). Anything else: a new look, as before (one for another item still in
  flight is waited out first: one look at a time). The frame a pick rehearses on is thus at most a
  few seconds older than a look taken at the claim would be, and still checked again (freshlook)
  right before the arm moves. Only the first item of a request gains: every later pick comes after
  the arm moved, so it looks afresh.
- **Every drop is checked** (roplay.perception.drop_check). The head camera's depth frame from right
  before the pick (taken in the background while the pick rehearses, or right before it) and one after
  the drop: new pixels in the bin -> "in the bin (checked)"; gone from its spot and from the table and
  the hand but hidden by the bin's wall -> done, "it should be in the bin"; the item still at its spot,
  fallen on the table, still under the hand, or nowhere to be seen -> the drop's receipt fails with
  where it is, the fetch looks again and picks it again once when it is back on the table, else the
  brain says what happened. "It's in the bin" is said only when the check saw it there. With the arm
  in the twin and no frames (no rendering in this process) the drop stays "unchecked" and the receipt
  goes by where the simulator has the item, said as "twin truth (drop check not exercised)" -- never
  as a check that saw it (checked stays False).
- **Several items are one queue.** "The cube, the can and the sock" is one order; a fetch that went in
  the bin goes straight on to the next item of the order -- a fresh look for each one, nothing reused --
  until the order is done or something says stop. An item that doesn't go in (after the fetch's fresh
  look and one more try, robot policy: tools._pick_again) is skipped, said plainly, and the queue goes on
  with the next one; it stops at a failure it can't go on past (something in the hand, the arm out of
  service) or when something says stop (the person speaks, PAUSE / STOP, the
  session ends). "Clear the table" is the order "everything": each fresh look takes the nearest thing
  on the table, until a look finds nothing. Spoken: one line per item that went in ("The cube is in."),
  the look / rehearse / move lines for the first item only; the brain sums up at the end.
- **A ready pose between items.** While more of the order is still to come the rehearsal ends the drop
  at a ready pose by the table (roplay.motion.ready: same gate, same clearances, replayed by the real
  arm) instead of the start pose; the last item of an order, and `close()`, take the arm to the start pose.
  Its head-camera view check casts rays (no rendering), so it works where nothing renders.
- **Home at the end.** `close()` (session over, SIGTERM from the console) holds any move in flight,
  waits for the brain, takes the arm home -- not while the hand holds an item, and not after an
  operator stop or a refusal -- and logs the session to $ROPLAY_DATA/a4/<time>_live_*.json.

    table = TableLive.open("data/robot/a4/demo_table.yaml", persona, decider, arm="twin")
    respond = BrainVoice(table.brain)
    interrupt.on("hold", table.reflex.trip)
    ...
    table.close(respond)
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("roplay.voice")

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
STALE_S = 0.5  # a trip not taken by a moving robot within this is old news (nothing was moving)
OPERATOR_STOPS = ("MotionStopped", "MotionOwned", "SafetyViolation")  # by name: their modules need the GDK
# the robot refused, or a person must look before anything moves: no automatic way home either
NO_RECOVER = OPERATOR_STOPS + ("HalRefused", "OutOfRange")
FRESH_TOOLS = ("fetch", "pick")  # tools that reach into the table: on the real arm each needs a fresh look
# a look started early for the item the person is naming (prelook) is used by the fetch's look step only if
# it began at most this long before (module doc: the freshness rule)
PRELOOK_MAX_AGE_S = float(os.environ.get("ROPLAY_PRELOOK_MAX_AGE_S", "6"))
STILL_TOOLS = ("order", "say", "look", "fetch", "recall")  # tools that move nothing themselves (fetch's steps do)
CLEAR_WORD = "everything"  # the order word for "clear the table" (roplay.orchestrator.tools.CLEAR_WORDS)
CLEAR_PHRASE = "the thing"  # ... the eyes' phrase for it: any thing the hand could hold (eyes.objects.find)
QUEUE_MAX = 12  # items one request may take in a row (a look that keeps finding things: a loop guard)
TWIN_TRUTH = "twin truth (drop check not exercised)"  # the label of a twin-arm drop's simulator fallback
# the torso may lean / turn in a pick (rehearsed like every move, RealG2 streams it): OFF until the robot-day torso
# check (docs/robot_day_runbook.md step 6) has passed; ROPLAY_TORSO=1 turns it on for a session
TORSO = os.environ.get("ROPLAY_TORSO", "0") == "1"
STAGE_LINES = ("Let me take a look.", "Practising it first.", "Here goes.")  # said for a request's first item only


class StampedEvent(threading.Event):
    """threading.Event that remembers when it was last set (the brain's cancel): a cancel set while
    the system was paused is the pause's, not the person's."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.clock = clock
        self.set_at: Optional[float] = None

    def set(self) -> None:
        self.set_at = self.clock()
        super().set()


class LiveReflex:
    """The robot's reflex hook for a live session. `trip()` comes from the voice loop's thread; the
    robot calls the hook every control tick while it moves (the brain's thread) and holds when it
    returns a reason. A trip while nothing moves is dropped after `STALE_S` -- the next move must
    not stop for words said before it began."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._trip: Optional[tuple] = None  # (why, when)
        self.held: List[Dict[str, Any]] = []  # each hold: why, robot time
        self.moving: Callable[[], bool] = lambda: False
        self.on_trip: Optional[Callable[[], None]] = None  # while moving: stop the brain deciding
        # the brain's turn was cut (the person barged in, maybe while the move was still being
        # planned, when a trip is dropped as old news): the move in flight holds too -- their words
        # come next, and the next turn must not wait out a whole fetch (12-04 robot day)
        self.cancelled: Callable[[], bool] = lambda: False
        self.paused_at: Optional[float] = None  # a system PAUSE (console) began: its cancels aren't the person's

    def system_cancel(self, set_at: Optional[float]) -> bool:
        """Was a cancel set at `set_at` the system pause's (set while paused)?"""
        return set_at is not None and self.paused_at is not None and set_at >= self.paused_at

    def trip(self, why: str = "the person started talking") -> None:
        with self._lock:
            self._trip = (why, self.clock())
        if self.moving():
            log.info("[voice] arm     hold: %s", why)
            if self.on_trip is not None:
                self.on_trip()

    def __call__(self, now: float) -> Optional[str]:
        with self._lock:
            t, self._trip = self._trip, None
        if t is None or self.clock() - t[1] > STALE_S:
            if not self.cancelled():
                return None
            t = ("the person cut in",)
        self.held.append({"why": t[0], "t": round(now, 3)})
        return t[0]


class TableLive:
    """The table job behind a live voice session: `brain`, `reflex`, `close()`."""

    def __init__(self, brain, skills, robot, reflex: LiveReflex, meas, real: bool, home: Optional[dict],
                 scene_path: str, eyes=None):
        self.brain, self.skills, self.robot, self.reflex = brain, skills, robot, reflex
        self.meas, self.real, self.home, self.scene_path = meas, real, home, scene_path
        self.down: Optional[str] = None  # why the arm is out of service (operator stop, error)
        self.out: Dict[str, Any] = {}
        self.t0 = time.time()
        self._closed = False
        self._log_path: Optional[Path] = None
        self._save_lock = threading.Lock()
        reflex.moving = lambda: bool(getattr(skills, "activity", ""))
        reflex.on_trip = brain.cancel.set  # the person is talking: their words come next, no new decision
        if not isinstance(brain.cancel, StampedEvent):  # (before BrainVoice: it reads brain.cancel each time)
            old, brain.cancel = brain.cancel, StampedEvent(reflex.clock)
            if old.is_set():
                brain.cancel.set()
            reflex.on_trip = brain.cancel.set
        cancel = brain.cancel
        reflex.cancelled = lambda: cancel.is_set() and not reflex.system_cancel(cancel.set_at)
        if real:
            brain.on_system = self.on_system
        self.look: Optional[Callable[[], str]] = None  # () -> a new scene.yaml (the eyes): the per-pick hook
        tb = brain.tb
        self._call = tb.call
        tb.call = self.call  # every tool goes through the guard
        # the eyes (a fresh look per pick; roplay.runtime.g2.eyes_look): None = the scene as opened
        self.eyes = eyes
        self.labels: Dict[str, str] = {}  # item id -> the person's word for it (the brain's label)
        self.looks: List[Dict[str, Any]] = []  # every look this session (for the log)
        self._want: Optional[str] = None  # what the fetch in flight is for (the person's words)
        self._looked_for: Optional[str] = None  # the word the current look found
        self._look_valid = False  # the current look may still be used (nothing moved, no pause since)
        self._paused_since_look = False
        self.not_now: Optional[str] = None  # why the last real pick didn't start after its rehearsal
        self._moves = 0  # tools that may have moved something (the robot, the table) so far: a prelook's must match
        self._pre: Optional[Dict[str, Any]] = None  # the look started early (prelook), until a look step claims it
        self._pre_lock = threading.Lock()
        self._eyes_lock = threading.Lock()  # one look at a time (the eyes' worker serves one)
        # the drop check: capture() -> drop_check.Frame (the head depth now) or None; set by open() / the harness
        self.capture: Optional[Callable[[], Any]] = None
        self.capture_async = False  # take the frame before the pick in the background (a capture with no renderer)
        self._dc = None  # the DropCheck (built at the first check: it loads the robot-only model)
        self.frame_why: Optional[str] = None  # why the last frame couldn't be taken (said in an unchecked drop)
        self._before: Optional[Dict[str, Any]] = None  # {"frame", "moves", "thread"}: the frame before the pick
        self.drops: List[Dict[str, Any]] = []  # every drop check (for the log)
        self._quiet = False  # an order's later items: no look / rehearse / move lines
        self._skip: set = set()  # menu words this queue skipped (tried, retried, didn't go in): not fetched again in it
        self.queue = True  # a fetch goes on with the rest of the order (False: one item per brain call, as before)
        if eyes is not None:
            self._use_eyes(eyes)

    def on_system(self, what: str) -> None:
        """The system state changed (system_state.follow): "pause" opens a window in which the brain's
        cancel is the pause's; "resume" lifts that speech cancel. The motion gate independently
        invalidates the paused rehearsal. A cancel the person made before the pause stays."""
        c = self.brain.cancel
        if what == "pause":
            self.reflex.paused_at = self.reflex.clock()
            self._paused_since_look = True  # the table may be touched while paused: the look is suspect
            pre = self._pre
            if pre is not None:
                pre["paused"] = True  # and so is a look started early
        elif what == "resume":
            if c.is_set() and self.reflex.system_cancel(getattr(c, "set_at", None)):
                c.clear()
                log.info("[voice] arm     RESUME: cleared the system's speech cancel")
            self.reflex.paused_at = None

    def look_status(self) -> Dict[str, Any]:
        """May a real pick use the scene now? (roplay.runtime.g2.freshlook.check_look)"""
        from roplay.runtime.g2.freshlook import check_look

        return check_look(self.scene_path)

    # -- building --------------------------------------------------------------------------------
    @classmethod
    def open(cls, scene_path: str, persona, decider, arm: str = "twin", arms=("right",), eyes=None) -> "TableLive":
        """`arm`: "twin" (a simulated robot on the measured table; anywhere) or "real" (the Thor:
        the GDK, the motion gate open -- console START -- and every pick rehearsed in a twin first).
        `eyes`: None (the scene as opened), "local" (eyes_scene.py --local: the Thor), "twin"
        (TwinEyes on the twin's table), or a looker (look(phrase) -> LookResult, cancel()). With
        eyes the real arm needs no fresh look to open: every pick takes its own."""
        from roplay.orchestrator.reflex import Ears
        from roplay.orchestrator.table_job import table_brain
        from roplay.sim.skills import SimSkills
        from roplay.sim.tabletop import load, to_scene

        meas = load(scene_path)
        reflex = LiveReflex()
        if arm == "real" and eyes is None:
            from roplay.runtime.g2.freshlook import check_look

            fl = check_look(scene_path)
            if not fl["ok"]:
                raise RuntimeError(f"the real arm needs a fresh eyes look of the table: {fl['why']}")
        if arm == "real":
            robot = _real_robot(to_scene(meas))
            from roplay.runtime.g2.rehearsed import RehearsedSkills

            sk = RehearsedSkills(robot, stationary=True, allow_torso=TORSO, arms=list(arms))
            from roplay.runtime.g2.arm_status import skills_extra

            robot.status_extra = skills_extra(sk)  # the hand as the skills believe it, in the console's live status
        elif arm == "twin":
            from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
            from roplay.sim.robot import SimRobot

            robot = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False,
                             start_joints=_snapshot_joints(SNAPSHOT))
            sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
        else:
            raise ValueError(f"arm is twin or real, not {arm!r}")
        from roplay.sim.tabletop import pose_stds

        sk.pose_std = pose_stds(meas)  # the eyes' position spreads (the rehearsal reads the same)
        names = [j for a in robot.profile.arms.values() for j in a.joints] if arm == "twin" else robot.arm_joints
        home = dict(zip(names, robot.joint_positions(names), strict=True))
        if arm == "real":
            _save_home(home)
            sk.rest = dict(home)  # as in every rehearsal: after the drop the empty hand goes back here
            sk.home_pose = dict(home)  # ... the order's last item; the ones before wait at a ready pose by the table
        # with the eyes the menu is open: what's on the table is whatever the person names (the look decides)
        brain = table_brain(meas if eyes is None or arm == "twin" else meas.model_copy(update={"items": []}),
                            persona, sk, decider, Ears())
        robot.reflex = reflex
        log.info("[voice] arm     %s, table %s: %s%s", arm, scene_path,
                 ", ".join(it.kind.replace("_", " ") for it in meas.items) or "nothing on it",
                 f"; eyes {eyes if isinstance(eyes, str) else type(eyes).__name__}" if eyes is not None else "")
        t = cls(brain, sk, robot, reflex, meas, arm == "real", home, scene_path)
        if arm == "real":  # the drop check's frames: capture_view.py, as the looks take theirs
            from roplay.runtime.g2.eyes_look import capture_frame

            t.capture, t.capture_async = capture_frame, True
        else:  # the twin's own head camera
            t.capture = t.twin_frame
        t.wrap_drop_check()
        if arm == "real":  # each real pick's rehearsal, for the console's plan view (a4/picks: logging only)
            sk.on_rehearsed, sk.on_real = t.pick_rehearsed, t.pick_real
        if eyes is not None:
            from roplay.runtime.g2.eyes_look import make_eyes

            t._use_eyes(make_eyes(eyes, world=t.twin_table) if isinstance(eyes, str) else eyes)
        return t

    def _use_eyes(self, eyes) -> None:
        """Turn the eyes on after building (TwinEyes needs the session to read the twin's table)."""
        self.eyes = eyes
        self.out["eyes"] = type(eyes).__name__
        self.brain.tb.open_menu = True
        self.brain.prelook = self.prelook  # BrainVoice: the item the prefetched decision goes for
        self._wrap_labels()
        if hasattr(self.skills, "before_real"):
            self.skills.before_real = self._before_real
        if hasattr(self.skills, "on_stage"):
            self.skills.on_stage = self._stage

    # -- the guard -------------------------------------------------------------------------------
    def call(self, name: str, args=None):
        """Every tool, through the guard; the session record is written after each one (a crash or a
        stuck session still leaves it)."""
        if name not in STILL_TOOLS:
            self._moves += 1  # it may move the robot or the table: a look started before it is stale
        try:
            return self._on_motion(self._call_guarded, name, args)
        finally:
            if not self._closed:
                self._save(quiet=True)
            pub = getattr(self.robot, "publish_status", None)  # (RealG2: the console's live status, non-blocking)
            if pub is not None:
                try:
                    pub()
                except Exception:  # noqa: BLE001
                    pass

    def _on_motion(self, fn, *a):
        """The real arm's work on the process's motion thread (roplay.runtime.g2.servo_rt.boot: it keeps the
        CPU priority the process started with while voice runs lower); no motion thread, or the twin: here.
        Either way the servo segment guard is let go after (the GC back on between tools)."""
        from roplay.runtime.g2 import servo_rt

        def run():
            try:
                return fn(*a)
            finally:
                if self.real and hasattr(self.robot, "rt_idle"):
                    self.robot.rt_idle()

        mt = servo_rt.motion_thread() if self.real else None
        return run() if mt is None else mt.run(run)

    def _call_guarded(self, name: str, args=None):
        from roplay.storage.schemas import Receipt

        if self.down and name != "say":
            r = Receipt(tool=name, args=dict(args or {}), status="refused",
                        say=f"The arm is out of service ({self.down}). Don't try again: tell the "
                            f"{self.brain.role.words.get('who', 'person')} a staff member has to reset you.")
            self.brain.tb.log.append(r)
            return r
        if self.eyes is not None and name in ("fetch", "pick", "look"):
            return getattr(self, f"_eyes_{name}")(dict(args or {}))
        if self.real and name in FRESH_TOOLS and (why := self._stale()):
            return self._refuse_stale(name, args, why)
        return self._guarded(name, args)

    def _refuse_stale(self, name: str, args, why: str):
        from roplay.storage.schemas import Receipt

        self.out.setdefault("stale_refusals", []).append({"tool": name, "why": why, "t": round(time.time() - self.t0, 1)})
        log.warning("[voice] arm     %s refused: %s", name, why)
        r = Receipt(tool=name, args=dict(args or {}), status="refused",
                    say=f"Not started: I need to look at the table again first ({why}). Nothing moved.")
        self.brain.tb.log.append(r)
        return r

    def _guarded(self, name: str, args=None):
        """The tool itself; the arm's errors become a receipt (and take the arm out of service).

        On the robot most of them arrive as a receipt, not an exception: the skills turn an error mid-
        move into a failed receipt (stage "error", data error "MotionStopped: console STOP"), and so
        does the toolbox. Those are read here too -- else an operator STOP or a HAL refusal would read
        as "that didn't work" and the brain would simply try again."""
        try:
            r = self._call(name, args)
        except Exception as e:  # noqa: BLE001 -- the arm's errors become a receipt; the loop keeps talking
            log.exception("[voice] arm     %s raised", name)
            return self._arm_error(name, args, f"{type(e).__name__}: {e}", {c.__name__ for c in type(e).__mro__})
        err = str((getattr(r, "data", None) or {}).get("error") or "")
        kind = err.split(":")[0].strip()
        if err and getattr(r, "status", "") == "failed" and (kind in OPERATOR_STOPS or
                                                             (self.real and getattr(r, "stage", None) == "error")):
            return self._arm_error(name, args, err, {kind}, said=r.say)
        return r

    def _arm_error(self, name: str, args, why: str, kinds: set, said: str = ""):
        """An operator stop, a refusal or a software error on the arm: out of service (real), the way
        home only when nothing says not to and it rehearsed cleanly. The receipt the brain gets."""
        from roplay.storage.schemas import Receipt

        if kinds & set(OPERATOR_STOPS):
            self.down = "stopped by the operator or a safety check"
            self.out.update(why=why, held_for_operator=True)
            log.warning("[voice] arm     stopped (%s): holding for the operator; "
                        "pick_place ... --recover brings it home", why)
        elif self.real:
            self.down = "a software error" if not kinds & set(NO_RECOVER) else "the robot refused a command"
            self.out["why"] = why
            block = self._no_recover(kinds, why)
            if hasattr(self.robot, "set_tube"):
                self.robot.set_tube(None)
            if block:
                self.out.update(held_for_operator=True, no_recover=block)
                log.error("[voice] arm     error (%s): not moving on its own (%s)", why, block)
            else:  # the way home rehearsed in a twin of the robot as it is now, first
                from roplay.runtime.g2.pick_place import rehearse_recover_now
                from roplay.sim.rehearse import recover

                names = list(self.robot.profile.joints)
                now_scene = self.skills._scene_now() if hasattr(self.skills, "_scene_now") else self.meas
                rr = rehearse_recover_now(now_scene, dict(zip(names, self.robot.joint_positions(names), strict=True)),
                                          self.home, arms=list(getattr(self.skills, "arm_names", ["right"])))
                self.out["recover_rehearsal"] = rr
                if rr.get("ok"):
                    log.error("[voice] arm     error (%s): retreating up, then home (rehearsed)", why)
                    recover(self.robot, self.skills, self.home, self.out)
                else:
                    self.out.update(held_for_operator=True, no_recover=f"the way home didn't rehearse: {rr.get('why')}")
                    log.error("[voice] arm     error (%s): the way home didn't rehearse cleanly; holding", why)
        else:  # the twin: say it failed, keep going
            log.warning("[voice] arm     twin error in %s: %s", name, why)
        r = Receipt(tool=name, args=dict(args or {}), status="failed", stage="error", data={"error": why[:300]},
                    say=(said or f"{name} failed ({why.split(':')[0]}).") + (
                        f" The arm is out of service ({self.down}): don't try again; tell the "
                        f"{self.brain.role.words.get('who', 'person')} a staff member has to reset you."
                        if self.down else ""))
        if not said:  # (a receipt that came back was logged by the toolbox already)
            self.brain.tb.log.append(r)
        return r

    # -- the eyes: a fresh look per pick -------------------------------------------------------------
    def _say(self, line: str) -> None:
        if not line or (self._quiet and line in STAGE_LINES):
            return  # an order's later items: the same look / rehearse / move lines again are chatter
        fn = getattr(self.brain, "progress", None)  # BrainVoice.say_now: into the turn being spoken
        if callable(fn):
            try:
                fn(line)
            except Exception:  # noqa: BLE001 -- a progress line is never a reason to stop
                log.debug("progress line not said", exc_info=True)

    def _stage(self, what: str) -> None:
        """RehearsedSkills' stages, said short."""
        self._say({"rehearsing": "Practising it first.", "moving": "Here goes."}.get(what, ""))

    def twin_table(self):
        """The twin's table now (TabletopMeas): the items standing on it where they stand (TwinEyes)."""
        items = []
        h = self.meas.table.height
        held = getattr(getattr(self.skills, "held", None), "item", None)
        for it in self.meas.items:
            try:
                p = self.robot.d.body(it.name).xpos
            except KeyError:
                continue
            hz = it.dims[1] if it.shape == "cylinder" else it.dims[2]
            if it.name == held or abs(float(p[2]) - (h + hz / 2)) > 0.03:
                continue  # in the hand, in the bin: not on the table
            items.append(it.model_copy(update={"x": float(p[0]), "y": float(p[1])}))
        return self.meas.model_copy(update={"items": items})

    def _wrap_labels(self) -> None:
        """The brain knows items by the person's words (`labels`); the skills by the scene's own kind
        (the rehearsal's): perceive relabels, the arm's tools get the kind back."""
        sk = self.skills
        if getattr(sk, "_labels_wrapped", False):
            return
        perceive, pick, discard, place = sk.perceive, sk.pick, sk.discard, sk.place

        def kind(obj):
            it = next((i for i in self.robot.scene.items if i.name == obj.object_id), None)
            return obj.model_copy(update={"label": it.kind.replace("_", " ")}) if it is not None else obj

        sk.perceive = lambda place_: [o.model_copy(update={"label": self.labels[o.object_id]})
                                      if o.object_id in self.labels else o for o in perceive(place_)]
        sk.pick = lambda obj, *a, **k: pick(kind(obj), *a, **k)
        sk.discard = lambda obj, *a, **k: discard(kind(obj), *a, **k)
        sk.place = lambda obj, *a, **k: place(kind(obj), *a, **k)
        sk._labels_wrapped = True

    # -- the drop check: did it land in the bin? ---------------------------------------------------
    def twin_frame(self):
        """The twin's head depth frame now (drop_check.Frame), or None (no camera on this robot, or no rendering in
        this process: roplay.sim.gl -- checked before any renderer is made, since a second GL try after a failed one
        aborts the process; 12-08 Thor crash). Why it is None goes in `frame_why`, logged once."""
        import numpy as np

        from roplay.perception.drop_check import Frame
        from roplay.sim import gl

        try:
            if not gl.available():
                raise gl.RenderUnavailable(gl.why() or "no rendering")
            img = self.robot.camera_frame("head_depth").image
        except Exception as e:  # noqa: BLE001 -- (RealG2 has no camera: the real capture is capture_view)
            why = ("no camera render on this computer" if isinstance(e, gl.RenderUnavailable)
                   else f"the twin's camera failed ({type(e).__name__})")
            if why != self.frame_why:  # once: the details (the receipt keeps it short, the brain may say it)
                log.warning("[voice] check   no twin frame: %s: %s", why, e)
            self.frame_why = why
            return None
        finally:  # its renderer closed in this thread (one left to the garbage collector deadlocks on macOS)
            cams = getattr(self.robot, "_cameras", None)
            if cams is not None:
                cams.close()
        names = list(self.robot.profile.joints)
        return Frame(np.asarray(img).copy(), dict(zip(names, self.robot.joint_positions(names), strict=True)), time.time())

    def _grab(self):
        try:
            return self.capture() if self.capture is not None else None
        except Exception:  # noqa: BLE001 -- a frame that can't be taken leaves the drop unchecked, never a crash
            log.exception("[voice] check   frame capture failed")
            return None

    def grab_before(self, wait: bool = False, fresh: bool = False) -> None:
        """The frame before the pick, unless there is one since the arm last moved (`fresh`: a new one anyway).
        With `capture_async` (the real capture: a subprocess) it is taken in the background -- the arm is
        still: a look was just adopted, the pick is rehearsing -- and `wait` waits for it. The twin's own
        camera renders right here (an OpenGL context left in a finished thread deadlocks its cleanup on
        macOS). Dropped after every drop and every pick that moved the arm without the item."""
        if self.capture is None:
            return
        b = self._before
        if b is None or fresh:
            b = {"frame": None, "done": threading.Event()}
            self._before = b

            def run():
                try:
                    b["frame"] = self._grab()
                finally:
                    b["done"].set()

            if self.capture_async:
                threading.Thread(target=run, daemon=True, name="before-frame").start()
            else:
                run()
        if wait:
            b["done"].wait(90.0)

    def wrap_drop_check(self) -> None:
        """skills.pick takes the frame before (if none since the arm last moved); skills.discard checks the drop."""
        sk = self.skills
        if getattr(sk, "_check_wrapped", False):
            return
        pick, discard, place = sk.pick, sk.discard, sk.place

        def pick_(obj, *a, **k):
            # before anything moves: a rehearsed pick waits for it only right before the real arm moves (_before_real)
            self.grab_before(wait=getattr(sk, "before_real", None) is None)
            r = pick(obj, *a, **k)
            if not r.ok and r.stage != "plan":
                self._before = None  # the arm moved (and may have pushed things): the next pick takes its own
            return r

        def place_(obj, *a, **k):
            self._before = None
            return place(obj, *a, **k)

        def discard_(obj, *a, **k):
            h = getattr(sk, "held", None)
            arm = getattr(h, "arm", None)
            ext = getattr(h, "extents", None)
            spot = getattr(h, "picked_from", None)
            spot = (float(spot[0]), float(spot[1])) if spot is not None else (float(obj.pose[0]), float(obj.pose[1]))
            r = discard(obj, *a, **k)
            if r.status == "done" or (r.status == "failed" and r.stage == "release"):  # let go over the bin
                checked = self._checked(obj, r, spot, arm, ext)
                if (checked.data or {}).get("checked") is True and checked.ok:
                    remember = getattr(sk, "remember_bin_drop", None)
                    if remember is not None:
                        check = checked.data.get("check", {})
                        if "bin_x_mm" in check and "bin_y_mm" in check:
                            remember(obj, (check["bin_x_mm"] / 1000, check["bin_y_mm"] / 1000))
                return checked
            return r

        sk.pick, sk.discard, sk.place = pick_, discard_, place_
        sk._check_wrapped = True

    def _twin_truth(self, item: str) -> Optional[Dict[str, Any]]:
        """The arm in the twin, the drop check without frames (no rendering): where the simulator has `item` and
        whether it is in the bin, labelled TWIN_TRUTH -- the vision check did not run, and nothing says it passed.
        None on the real arm (the mirror's poses are a model, not the truth) or without the skills' bin test."""
        if self.real or not hasattr(self.robot, "d") or not getattr(self.robot, "sees_truth", True):
            return None
        in_bin = getattr(self.skills, "in_bin", None)
        if not callable(in_bin):
            return None
        try:
            pos = [round(float(x), 3) for x in self.robot.d.body(item).xpos]
            return {"label": TWIN_TRUTH, "in_bin": bool(in_bin(item)), "pos": pos}
        except Exception:  # noqa: BLE001 -- no such body: stays plainly unchecked
            log.debug("no twin truth for %s", item, exc_info=True)
            return None

    def _checked(self, obj, r, spot, arm, ext):
        """The drop's receipt as the check says (module doc): done only when it was seen in the bin."""
        from roplay.perception.drop_check import DropCheck

        t0 = time.time()
        b = self._before
        if b is not None:
            b["done"].wait(30.0)
        before = b["frame"] if b is not None else None
        after = self._grab()
        word = self.labels.get(obj.object_id) or obj.label
        rec: Dict[str, Any] = {"t": round(time.time() - self.t0, 1), "item": obj.object_id, "word": word}
        if before is None or after is None:
            why = "no frame before the pick" if before is None else "no frame after the drop"
            rec.update(where="unchecked", why=f"{why}: {self.frame_why}" if self.frame_why else why)
            truth = self._twin_truth(obj.object_id)  # the twin arm: where the simulator has it (never a vision pass)
            if truth is not None:
                rec["twin_truth"] = truth
        else:
            try:
                if self._dc is None:
                    self._dc = DropCheck(self.robot.profile)
                # under the hand: only what is new there since the frame before (the in-hand column below the
                # ready pose can see the bin's corner or another item standing there, twin 12-06)
                hand = (arm, [float(x) for x in ext]) if arm is not None and ext is not None else None
                v = self._dc.check(before, after, self.meas, spot_xy=spot,
                                   radius=0.5 * float(max(ext[0], ext[1])) + 0.01 if ext is not None else 0.04, hand=hand)
                rec.update(v.to_dict())
            except Exception as e:  # noqa: BLE001 -- a check that crashes leaves the drop unchecked
                log.exception("[voice] check   drop check failed")
                rec.update(where="unchecked", why=f"the check failed ({type(e).__name__}: {e})")
        rec["secs"] = round(time.time() - t0, 2)
        if before is not None and after is not None:  # the two frames, for tuning the check on real ones
            try:
                import numpy as np

                d = DATA / "a4" / "drops"
                d.mkdir(parents=True, exist_ok=True)
                f = d / f"{time.strftime('%Y%m%d_%H%M%S')}_{obj.object_id}.npz"
                np.savez_compressed(f, before=before.depth_mm, after=after.depth_mm,
                                    joints=json.dumps({"before": before.joints, "after": after.joints}),
                                    rec=json.dumps(rec, default=str), spot=np.asarray(spot, float))
                rec["frames"] = str(f)
            except Exception:  # noqa: BLE001 -- a record, never a reason to fail
                log.debug("drop frames not saved", exc_info=True)
        if hasattr(self.robot, "d") and getattr(self.robot, "sees_truth", True):
            in_bin = getattr(self.skills, "in_bin", None)
            if callable(in_bin):
                rec["truth_in_bin"] = bool(in_bin(obj.object_id))  # the twin's truth, for grading the check
        self.drops.append(rec)
        self.out["drops"] = self.drops
        self._before = None  # the arm moved: the next pick takes its own
        log.info("[voice] check   %s (%s): %s -- %s%s", word, obj.object_id, rec["where"], rec.get("why", ""),
                 f" -- {TWIN_TRUTH}: {'in the bin' if rec['twin_truth']['in_bin'] else 'not in the bin'} at "
                 f"{rec['twin_truth']['pos']}" if rec.get("twin_truth") else "")
        where = rec["where"]
        data = dict(r.data or {}, check=rec, holding=None)
        if where == "bin":
            return r.model_copy(update={"status": "done", "stage": None, "say": f"{obj.object_id} in the bin (checked: "
                                        f"I saw it land in the bin).", "data": dict(data, checked=True, verdict="in the bin")})
        if where == "gone":  # off the table and out of the hand, let go over the bin; the bin's wall hides it
            return r.model_copy(update={"status": "done", "stage": None, "say": (
                f"Let go of {obj.object_id} over the bin: it's gone from the table and from my hand, but the bin's wall "
                f"hides it from my camera, so say it should be in the bin."),
                "data": dict(data, checked="partly", verdict="in the bin (not seen: gone from the table and the hand)")})
        tt = rec.get("twin_truth")
        if where == "unchecked" and tt is not None:  # twin arm, no frames: the simulator's truth, said as such
            if tt["in_bin"]:
                return r.model_copy(update={"status": "done", "stage": None, "say": (
                    f"Let go of {obj.object_id} over the bin. I couldn't check it with the camera ({rec['why']}); "
                    f"{TWIN_TRUTH}: it is in the bin."),
                    "data": dict(data, checked=False, truth=TWIN_TRUTH, verdict=f"in the bin ({TWIN_TRUTH})")})
            x, y, z = tt["pos"]
            return r.model_copy(update={"status": "failed", "stage": "check", "say": (
                f"Let go over the bin, but {obj.object_id} isn't in it: {TWIN_TRUTH} has it at x {x:.2f}, y {y:.2f}, "
                f"z {z:.2f} m. I couldn't check it with the camera ({rec['why']})."),
                "data": dict(data, checked=False, truth=TWIN_TRUTH, where="not in the bin",
                         verdict=f"not in the bin ({TWIN_TRUTH})")})
        if where == "unchecked":
            return r.model_copy(update={"say": f"Let go of {obj.object_id} over the bin, but I couldn't check where it "
                                               f"landed ({rec['why']}): say you think it's in the bin.",
                                        "data": dict(data, checked=False, verdict="done (unchecked)")})
        say = {"spot": f"Let go over the bin, but {obj.object_id} is still on the table where it was: the hand didn't "
                       f"take it.",
               "perched": f"Let go over the bin, but {obj.object_id} landed on top of what's already in the bin and "
                          f"sticks out above the rim: it isn't in properly.",
               "table": f"Let go over the bin, but {obj.object_id} missed: it fell on the table.",
               "hand": f"Let go over the bin, but something still hangs under the hand: {obj.object_id} may be stuck in "
                       f"the fingers. Tell the {self.brain.role.words.get('who', 'person')}.",
               "unseen": f"Let go over the bin, but I can't see {obj.object_id} in the bin or on the table: it may have "
                         f"fallen on the floor. Tell the {self.brain.role.words.get('who', 'person')}."}[where]
        return r.model_copy(update={"status": "failed", "stage": "check", "say": say,
                                    "data": dict(data, checked=True, where=where, verdict=f"not in the bin ({where})")})

    def _look_ok(self) -> Optional[str]:
        """Why the current look may not be used for a pick now (None: it may)."""
        if not self._look_valid:
            return "no look since the arm last moved"
        if self._paused_since_look:
            return "the system was paused after the look (the table may have changed)"
        if self.real:
            v = self.look_status()
            if not v["ok"]:
                return v["why"]
        return None

    def _phrase(self, word: str) -> str:
        """The eyes' phrase for a word: 'white cube' -> 'the white cube' (as the look was run by hand)."""
        w = word.strip()
        if w.lower() == CLEAR_WORD:  # clearing the table: any thing the hand could hold
            return CLEAR_PHRASE
        return w if w.lower().startswith(("the ", "a ", "an ", "that ", "this ", "my ")) else f"the {w}"

    def _look_for(self, word: str):
        """Look at the table for `word`. Returns None when the item was found and the look adopted,
        else the receipt to hand back (several could be it / nothing / the eyes failed: nothing moves)."""
        from roplay.runtime.g2.eyes_look import where_words
        from roplay.storage.schemas import Receipt

        who = self.brain.role.words.get("who", "person")
        clear = word == CLEAR_WORD
        phrase = self._phrase(word)
        self._say("Let me take a look.")
        self._paused_since_look = False  # a pause from here on makes this look suspect
        self._look_valid = False
        res, early = self._claim_prelook(word)
        if res is None:
            res = self._eyes_look_now(phrase)
        rec = {"t": round(time.time() - self.t0, 1), "word": word, **res.to_dict(), **early}
        self.looks.append(rec)
        self.out["looks"] = self.looks
        if clear and res.kind in ("chosen", "ambiguous"):
            self._clear_pick(res, rec)  # any thing will do: the nearest
        if res.kind == "chosen":
            why = self._adopt(res, word)
            if why is None:
                rec["adopted"] = True
                log.info("[voice] eyes    %r is %s (%s): the session's table now", word, res.chosen, res.scene)
                return None
            res.kind, res.why = "error", why
            rec.update(kind="error", why=why)
        if res.kind == "ambiguous":
            oids = [h.get("oid") for h in res.hits if h.get("oid")]
            ww = [w for w in where_words(res.scene, oids) if w]
            how = f" ({', '.join(ww)})" if ww else ""
            say = (f"Not started: I can see {len(oids)} things that could be {phrase!r}{how}. Ask the {who} which one "
                   f"they mean -- never guess -- then fetch again with their words. Nothing moved.")
        elif res.kind == "none" and clear:
            self._clear_done()
            say = f"I looked: the table is clear, nothing left on it I can pick up. Tell the {who}. Nothing moved."
        elif res.kind == "none":
            say = f"I looked: I can't see {phrase!r} on the table. Tell the {who}. Nothing moved."
        else:
            say = (f"Not started: looking at the table failed ({res.why}). Tell the {who} you can't see the table "
                   f"right now. Nothing moved.")
        log.warning("[voice] eyes    %s for %r: %s", res.kind, word, res.why)
        return Receipt(tool="look", args={"place": "table", "for": word}, status="failed", stage="look", say=say,
                       data={"look": res.kind, "scene": res.scene, "hits": res.hits})

    def _clear_pick(self, res, rec: Dict[str, Any]) -> None:
        """Clearing the table: of the things the look found, the nearest one is next (res becomes "chosen").
        The first look of the order also sets how many there are (the order lists "everything" that often)."""
        oids = [h.get("oid") for h in res.hits if h.get("oid")] or ([res.chosen] if res.chosen else [])
        if not oids:
            return
        try:
            from roplay.sim.tabletop import load

            pos = {it.name: (it.x, it.y) for it in load(res.scene).items}
        except Exception:  # noqa: BLE001 -- no positions: the eyes' order
            pos = {}
        near = min(oids, key=lambda o: math.hypot(*pos[o]) if o in pos else 9.0)
        res.kind, res.chosen = "chosen", near
        rec.update(kind="chosen", chosen=near, clear_of=len(oids))
        o = self.brain.tb.world.order
        if o.items == [CLEAR_WORD] and not self.brain.tb.delivered:  # the order's first look: everything = these
            o.items = [CLEAR_WORD] * len(oids)

    def _clear_done(self) -> None:
        """Clearing the table and a look finds nothing left: the order is done (what went in stays in)."""
        tb = self.brain.tb
        o = tb.world.order
        n = sum(1 for d in tb.delivered if d == CLEAR_WORD)
        if o.items and all(i == CLEAR_WORD for i in o.items):
            o.items = [CLEAR_WORD] * max(n, 1)
            o.served = n > 0

    def _eyes_look_now(self, phrase: str):
        """One look by the eyes now (after the robot's last motion record, real), one at a time."""
        with self._eyes_lock:
            if self.real:
                self._settle()
            t0 = time.time()
            try:
                return self.eyes.look(phrase)
            except Exception as e:  # noqa: BLE001 -- the eyes failing is a receipt, not a crash
                from roplay.runtime.g2.eyes_look import LookResult

                log.exception("[voice] eyes    look failed")
                return LookResult("error", phrase, why=f"{type(e).__name__}: {e}", secs=time.time() - t0)

    @staticmethod
    def _same_item(a: str, b: str) -> bool:
        from roplay.orchestrator.tools import strip_articles

        return bool(a) and strip_articles(a) == strip_articles(b)

    def prelook(self, word: str) -> bool:
        """Start the look for `word` now, in the background, while the person's turn is still being
        confirmed (BrainVoice: the brain's prefetched decision goes for this item). The fetch's look step
        uses it if it is still fresh (`_claim_prelook`; the rule: module doc), else looks again. Nothing
        is said or moved. False: not started (no eyes, the arm busy or out of service, a pause, holding
        something, a look already running or fresh for it)."""
        word = (word or "").strip()
        if not word or self.eyes is None or self._closed or self.down:
            return False
        why = ("holding something" if self.brain.tb.world.holding is not None else
               "the arm is moving" if getattr(self.skills, "activity", "") else
               "the system is paused" if self.reflex.paused_at is not None else
               "a look is running" if self._eyes_lock.locked() else None)
        with self._pre_lock:
            pre = self._pre
            if why is None and pre is not None and self._same_item(pre["word"], word) and pre["moves"] == self._moves \
                    and time.time() - pre["t0"] <= PRELOOK_MAX_AGE_S:
                why = "one for it already started"
            if why is not None:
                log.info("[voice] eyes    no early look for %r: %s", word, why)
                return False
            pre = {"word": word, "t0": time.time(), "moves": self._moves, "paused": False, "res": None,
                   "done": threading.Event()}
            self._pre = pre
        log.info("[voice] eyes    early look for %r (while the turn ends)", word)
        threading.Thread(target=self._run_prelook, args=(pre,), daemon=True, name="prelook").start()
        return True

    def _run_prelook(self, pre: Dict[str, Any]) -> None:
        try:
            pre["res"] = self._eyes_look_now(self._phrase(pre["word"]))
            r = pre["res"]
            log.info("[voice] eyes    early look for %r: %s in %.1f s", pre["word"], r.kind, r.secs)
        finally:
            pre["done"].set()

    def _claim_prelook(self, word: str):
        """(LookResult, record fields) of the early look, if the look step may use it for `word` now --
        the freshness rule (module doc) -- else (None, record fields): look again."""
        with self._pre_lock:
            pre, self._pre = self._pre, None
        if pre is None:
            return None, {}
        age = time.time() - pre["t0"]  # the frame was captured after the look began: at most this old
        why = ("it was for another item" if not self._same_item(pre["word"], word) else
               "something moved since it began" if pre["moves"] != self._moves else
               "the system was paused since it began" if pre["paused"] else
               f"it began {age:.1f} s ago (over {PRELOOK_MAX_AGE_S:.0f} s)" if age > PRELOOK_MAX_AGE_S else None)
        rec: Dict[str, Any] = {"early": {"for": pre["word"], "age_at_claim_s": round(age, 2)}}
        if why is None:
            # still looking: its result comes sooner than a new look's would (and it holds the eyes anyway)
            timeout = float(getattr(self.eyes, "timeout_s", 150.0)) + 10.0
            if not pre["done"].wait(timeout):
                why = "it did not finish"
            elif pre["res"] is None or pre["res"].kind == "error":
                why = f"it failed ({getattr(pre['res'], 'why', 'no result')})"
            elif pre["paused"] or pre["moves"] != self._moves:
                why = "a pause or a move came while it finished"
        if why is None and self.real and pre["res"].scene:
            from roplay.runtime.g2.freshlook import check_look

            v = check_look(pre["res"].scene)
            if not v["ok"]:
                why = f"not fresh: {v['why']}"
        if why is not None:
            rec["early"]["used"], rec["early"]["why_not"] = False, why
            self.out.setdefault("early_looks", []).append(dict(rec["early"], t=round(time.time() - self.t0, 1)))
            log.info("[voice] eyes    early look for %r not used: %s: looking again", pre["word"], why)
            return None, rec
        rec["early"]["used"] = True
        rec["early"]["waited_s"] = round(time.time() - pre["t0"] - age, 2)
        self.out.setdefault("early_looks", []).append(dict(rec["early"], t=round(time.time() - self.t0, 1)))
        log.info("[voice] eyes    using the early look for %r (began %.1f s before the look step, waited %.1f s)",
                 pre["word"], age, rec["early"]["waited_s"])
        return pre["res"], rec

    def _adopt(self, res, word: str) -> Optional[str]:
        """The look becomes the session's table (real: the arm's mirror, the rehearsal's scene; twin:
        the look's item is the twin's own); the chosen item is labelled with the person's word.
        Returns why it couldn't be adopted, or None."""
        if not self.real:  # the twin's table stays the twin's truth: find the twin's item the eyes chose
            twin = getattr(self.eyes, "names", {}).get(res.chosen)
            if twin is None:
                return f"the eyes chose {res.chosen}, which isn't one of the twin's items"
            self.labels = {k: v for k, v in self.labels.items() if v != word}
            self.labels[twin] = word
        else:
            from roplay.sim.tabletop import load, to_scene

            meas = load(res.scene)
            # fail-safe physics for the eyes' items, as pick_place; with what this session dropped in the bin standing in
            # it, as the rehearsal has them (RehearsedSkills._with_binned): the real drop plans the same spot
            binned = getattr(self.skills, "_with_binned", None)
            self.robot.set_scene(to_scene(binned(meas) if binned is not None else meas))
            sk = self.skills
            gp = sk.gp
            from roplay.motion.stance import GrabPlanner

            sk.gp = GrabPlanner(sk.P, self.robot.m, allow_base=gp.allow_base, allow_torso=gp.allow_torso, arms=gp.arms)
            sk.gp.prior = getattr(gp, "prior", None)
            for attr in ("lost", "missed"):  # the old ids are gone: the look is the truth now
                if isinstance(getattr(sk, attr, None), (set, dict)):
                    getattr(sk, attr).clear()
            sk.look_meas = meas  # the pick rehearses on the look itself (unseen space kept out too)
            from roplay.sim.tabletop import pose_stds

            sk.pose_std = pose_stds(meas)  # and its position spreads
            self.meas, self.scene_path = meas, res.scene
            self.labels = {res.chosen: word}
        w = self.brain.tb.world
        w.see(self.skills.perceive("table"), self.skills.now(), "table")  # the old look's items are gone
        self._looked_for, self._look_valid = word, True
        self.grab_before(fresh=True)  # the drop check's frame before the pick, while the pick rehearses
        return None

    def _settle(self, max_s: float = 5.0) -> None:
        """Before a look: the robot's last motion record (+ its 0.5 s margin, a gripper's 'until') is in
        the past, so the frame the eyes grab counts as after it (freshlook). At most `max_s`."""
        try:
            from roplay.runtime.g2 import motion_gate

            t_end = time.time() + max_s
            while (lm := motion_gate.last_motion_time()) is not None and lm + 0.05 >= time.time() < t_end \
                    and not self._closed:
                time.sleep(0.05)
        except Exception:  # noqa: BLE001 -- the look is checked anyway
            pass

    def _eyes_look(self, args: Dict[str, Any]):
        """`look` (the fetch's step, or the brain's own): a fresh eyes look for what is wanted."""
        word = self._want or self._looked_for
        if word is None:
            return self._guarded("look", args)  # nothing named yet: the table as last seen
        if self.brain.tb.world.holding is None and (self._look_ok() or word != self._looked_for):
            r = self._look_for(word)
            if r is not None:
                self.brain.tb.log.append(r)
                return r
        return self._guarded("look", args)

    def _eyes_pick(self, args: Dict[str, Any]):
        """`pick`: on a stale look, or one that wasn't for this item, look again first."""
        tb = self.brain.tb
        item = str(args.get("item", ""))
        word = self.labels.get(item) or tb.learn(item) or tb._menu_word(item) or item
        if tb.world.holding is None and (self._look_ok() or word != self._looked_for):
            r = self._look_for(word)
            if r is not None:
                r = r.model_copy(update={"tool": "pick", "args": {"item": item}})
                tb.log.append(r)
                return r
        if item not in self.labels:  # an id from an older look, or a word: the word finds it now
            args = dict(args, item=word)
        try:
            return self._guarded("pick", args)
        finally:
            self._look_valid = False  # the arm may have moved: the next pick looks again
            if hasattr(self.skills, "look_meas"):
                self.skills.look_meas = None

    def _eyes_fetch(self, args: Dict[str, Any]):
        """`fetch`, and then the rest of the order, one item at a time (module doc: a queue): each one a
        fresh fetch -- its own look, rehearsal, pick, drop and drop check. An item that doesn't go in the bin
        (after its fetch's own fresh look and retry) is skipped and the queue goes on (`_skippable`); it stops
        at a failure it can't go past, when the person speaks, on PAUSE / STOP, or when the session ends. One
        receipt for the brain: what went in, what was skipped and why, and how the last one went (not "done"
        unless everything went in)."""
        tb = self.brain.tb
        done: List[str] = []
        unchecked: List[str] = []
        simulated: List[str] = []
        skipped: List[Tuple[str, str]] = []
        r = self._fetch_one(args)
        if not self.queue:
            return r
        why_stop = None
        for i in range(QUEUE_MAX):
            word = self._said_word(args)
            if r.ok:
                evidence = r.data or {}
                if evidence.get("checked") is True:
                    done.append(word)
                    progress = f"{word.capitalize()} is in."
                elif evidence.get("truth") == TWIN_TRUTH:
                    simulated.append(word)
                    progress = f"The simulator shows {word} in the bin. The camera couldn't check it."
                else:
                    unchecked.append(word)
                    progress = f"I released {word} over the bin. I couldn't confirm where it landed."
            elif self._skippable(r):
                skipped.append((word, r.say))
                self._skip.add(tb._menu_word(str(args.get("item", ""))) or str(args.get("item", "")))
                progress = f"I couldn't get {word}; going on with the next one."
            else:
                break
            if i + 1 == QUEUE_MAX or (nxt := self._next_queued()) is None:
                break
            why_stop = self._queue_stop()
            if why_stop:
                break
            self._say(progress)
            self._quiet = True
            args = {"item": nxt}
            try:
                r = self._fetch_one(args)
            finally:
                self._quiet = False
        self._skip.clear()
        if len(done) + len(unchecked) + len(simulated) + len(skipped) <= 1 and not why_stop:
            return r
        self.out.setdefault("queues", []).append({"t": round(time.time() - self.t0, 1), "done": done,
                                                  "unchecked": unchecked, "simulated": simulated,
                                                  "skipped": [w for w, _ in skipped], "last": r.status,
                                                  "stopped": why_stop})
        parts = []
        if done:
            parts.append(f"In the bin, each one checked: {', '.join(done)}.")
        if unchecked:
            parts.append(f"Released over the bin, landing unconfirmed: {', '.join(unchecked)}.")
        if simulated:
            parts.append(f"The simulator shows these in the bin, without a camera check: {', '.join(simulated)}.")
        parts.extend(f"Couldn't get {w}: {why}" for w, why in skipped)
        if why_stop:
            parts.append(f"Stopped before the next item ({why_stop}); still to do: {tb.todo()}.")
        elif not r.ok and (not skipped or r.say != skipped[-1][1]):
            parts.append(f"Then: {r.say}")
        status = "failed" if skipped and r.ok else r.status
        all_checked = r.ok and bool(done) and not (unchecked or simulated or skipped or why_stop)
        return r.model_copy(update={"say": " ".join(parts), "status": status,
                                    "data": dict(r.data or {}, checked=all_checked,
                                                 verdict="in the bin" if all_checked else "queue: see per-item results",
                                                 queue_done=done, queue_unchecked=unchecked, queue_simulated=simulated,
                                                 queue_skipped=[w for w, _ in skipped], queue_stopped=why_stop)})

    def _skippable(self, r) -> bool:
        """A fetch that failed in a way the order can go on past (the item is skipped): the hand is empty, the arm
        is in service, nobody cut in. Not a stop, not a held item, not the arm out of service."""
        return (r.status == "failed" and self.brain.tb.world.holding is None and not self.down
                and not self._closed and not self.brain.cancel.is_set())

    @staticmethod
    def _said_word(args) -> str:
        """How the person called the item a fetch went for ('the white cube'), for a progress line."""
        it = str(args.get("item", ""))
        return "the thing" if it == CLEAR_WORD else f"the {it}"

    def _next_queued(self) -> Optional[str]:
        """The order's next item still to fetch (None: the order is done, or the hand isn't empty)."""
        from roplay.orchestrator.tools import PICK_CAP

        tb = self.brain.tb
        if tb.world.holding is not None or tb.world.order.served:
            return None
        return next((m for m in tb._missing() if tb.failed_picks.get(m, 0) < PICK_CAP and m not in self._skip), None)

    def _queue_stop(self) -> Optional[str]:
        """Why the order's next item must not start now (None: go on)."""
        if self._closed:
            return "the session is ending"
        if self.down:
            return f"the arm is out of service ({self.down})"
        if self.reflex.paused_at is not None or self._paused_since_look:
            return "the system was paused"
        if self.brain.cancel.is_set():
            return "the person spoke"
        return None

    def _fetch_one(self, args: Dict[str, Any]):
        """One `fetch`: the look happens in its look step (after the job's own checks, so a fetch the job
        refuses costs no look). A real pick that didn't start after its rehearsal because the look
        went stale (a pause, too old) looks again, once."""
        tb = self.brain.tb
        self._want = tb.learn(str(args.get("item", ""))) or str(args.get("item", ""))
        try:
            for attempt in range(2):
                self.not_now = None
                r = self._guarded("fetch", args)
                if not (self.not_now and r.status == "failed" and attempt == 0):
                    break
                word = tb._menu_word(self._want or "")
                if word and tb.failed_picks.get(word):  # it didn't try: not a failed pick
                    tb.failed_picks[word] -= 1
                log.info("[voice] eyes    looking again: %s", self.not_now)
        finally:
            self._want = None
        if self.real and r.status == "done" and not (r.data or {}).get("checked"):  # nobody saw it land: say so
            word = tb._menu_word(str(args.get("item", ""))) or str(args.get("item", ""))
            r.say = (f"The {word} should be in the bin (done, unchecked: I couldn't see into the bin, so say you "
                     f"think it's in).")
            r.data = dict(r.data or {}, verdict="done (unchecked)", checked=False)
        return r

    def _before_real(self) -> Optional[str]:
        """Right before the real arm moves (after the rehearsal passed): why not (None: go). A PAUSE
        is waited out first (the gate holds the arm anyway); a look from before it is suspect."""
        while self.reflex.paused_at is not None and not self._closed:
            time.sleep(0.05)
        b = self._before
        if b is not None:  # the drop check's frame before the pick: taken while the arm is still
            b["done"].wait(30.0)
        why = "the session is ending" if self._closed else self._gate_ok() or self._look_ok()
        if why:
            self.not_now = why
            log.warning("[voice] arm     not moving after the rehearsal: %s", why)
        return why

    def _gate_ok(self) -> Optional[str]:
        """Why the real arm may not move now as far as the motion gate goes (None: open). A system PAUSE
        is waited out by the caller; anything else (no START yet, a STOP, a lost heartbeat) is a no."""
        gate = getattr(self.robot, "gate", None) if self.real else None
        st = gate.state() if gate is not None else None
        if st is None or st[0] == "pause":
            return None
        return f"the motion gate is closed ({st[1]}): press START on the console, then ask again"

    def _stale(self) -> Optional[str]:
        """Why the scene may not be used for a real pick now (None: fresh). With a `look` hook, looks
        again first (a new scene file; adopting it into the brain and the mirror is the follow-up)."""
        v = self.look_status()
        if v["ok"]:
            return None
        if self.look is not None:
            try:
                path = self.look()
            except Exception as e:  # noqa: BLE001 -- the eyes failing is a refusal, not a crash
                return f"{v['why']}; looking again failed ({type(e).__name__}: {e})"
            from roplay.runtime.g2.freshlook import check_look

            v2 = check_look(path)
            if v2["ok"] and os.path.realpath(path) == os.path.realpath(self.scene_path):
                return None
            return f"{v['why']}; a new look ({path}) can't be adopted mid-session yet"
        return v["why"]

    def _no_recover(self, kinds: set, why: str = "") -> Optional[str]:
        """Why the arm must not go home on its own after an error of these kinds (None: it may)."""
        if kinds & set(NO_RECOVER):
            return f"{why.split(':')[0] or 'error'}: the robot refused"
        if (h := self._holding()):
            return h
        try:
            bad = self.robot.health()
        except Exception as x:  # noqa: BLE001
            return f"health unreadable ({type(x).__name__})"
        return ("robot not healthy: " + "; ".join(bad)) if bad else None

    def _away_from_home(self) -> float:
        """How far (rad, worst arm joint) the arm is from the session's start pose now."""
        try:
            names = [j for j in (self.home or {}) if "_arm_" in j]
            return max((abs(v - self.home[j]) for j, v in zip(names, self.robot.joint_positions(names))), default=0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def _holding(self) -> Optional[str]:
        h = getattr(self.skills, "held", None)
        return f"the hand holds {getattr(h, 'item', h)}" if h is not None else None

    # -- the end ---------------------------------------------------------------------------------
    def close(self, respond=None, join_s: float = 20.0) -> Dict[str, Any]:
        """Hold any move in flight, wait for the brain's turn, take the arm home (unless it is held
        for the operator), log the session. Safe to call twice."""
        if self._closed:
            return self.out
        self._closed = True
        eyes = getattr(self, "eyes", None)
        if eyes is not None and hasattr(eyes, "cancel"):
            eyes.cancel()  # a look in flight ends now: nothing may start after the session
        self.reflex.trip("the session is over")
        self.brain.cancel.set()
        worker = getattr(respond, "_worker", None)
        if worker is not None and worker.is_alive():
            worker.join(join_s)
            if worker.is_alive():
                self.out["brain_still_running"] = True
        self._save()  # first, so a session that dies on the way home (SIGKILL, a hang) still has its log
        if self.out.get("brain_still_running"):  # a tool still has the arm: two movers at once is worse than none
            log.warning("[voice] arm     the brain's tool is still running after %.0f s: not taking the arm home", join_s)
        elif (h := self._holding()) is not None:  # swinging the arm home with the item could fling it
            self.out["home_skipped"] = f"{h}: the operator takes it out, then RESET"
            log.warning("[voice] arm     not going home: %s", h)
        elif not self.out.get("held_for_operator") and not (self.real and self.down):
            self.reflex.moving = lambda: False
            self.robot.reflex = None  # nothing holds the trip home
            self._on_motion(self._go_home)
        if self.real:
            try:
                self.out["safety"] = self.robot.receipt()
            except Exception:  # noqa: BLE001
                pass
        log.info("[voice] arm     session over: home %s, %d holds%s", self.out.get("home_ok"), len(self.reflex.held),
                 f", {self.down}" if self.down else "")
        self._save()  # again, with how the way home went
        return self.out

    def _go_home(self) -> None:
        """close()'s way home (on the motion thread when there is one)."""
        try:
            from roplay.sim.rehearse import _home

            away = self._away_from_home()
            if self.real and away > 0.01:
                # the arm waits at the ready pose (an order cut short): the way home rehearsed in a twin of the
                # robot as it is now, like every other real move; only a clean pass moves it
                from roplay.runtime.g2.pick_place import rehearse_recover_now
                from roplay.sim.rehearse import recover

                names = list(self.robot.profile.joints)
                now_scene = self.skills._scene_now() if hasattr(self.skills, "_scene_now") else self.meas
                rr = rehearse_recover_now(now_scene, dict(zip(names, self.robot.joint_positions(names), strict=True)),
                                          self.home, arms=list(getattr(self.skills, "arm_names", ["right"])))
                self.out["home_rehearsal"] = {k: rr.get(k) for k in ("ok", "why")}
                if rr.get("ok"):
                    recover(self.robot, self.skills, self.home, self.out)
                    self.out["home_ok"] = (self.out.get("recover") or {}).get("home_ok")
                else:
                    self.out.update(home_ok=False, home_skipped=f"the way home didn't rehearse: {rr.get('why')}")
                    log.warning("[voice] arm     not going home: the way home didn't rehearse (%s)", rr.get("why"))
            else:
                _home(self.robot, self.skills, self.home, self.out)
        except Exception as e:  # noqa: BLE001
            self.out["home_error"] = f"{type(e).__name__}: {e}"
            log.exception("[voice] arm     home failed")

    def _save(self, quiet: bool = False) -> None:
        """$ROPLAY_DATA/a4/<start>_live_<real|twin>.json, replaced atomically: written after every tool
        (`quiet`: no log line) and at the end. Holds the turns, every receipt so far (the turn in flight's
        too), the rehearsals and, on the real arm, the safety receipt so far (RealG2.receipt_now)."""
        with self.__dict__.setdefault("_save_lock", threading.Lock()):
            self._write_record(quiet)

    def _write_record(self, quiet: bool) -> None:
        try:  # (the brain may still be finishing a turn on its thread: never a reason to lose the log)
            turns = [{"heard": t.heard, "steps": [{"say": s.decision.say, "tool": s.decision.tool, "args": s.decision.args,
                                                    **({"status": s.receipt.status, "result": s.receipt.say}
                                                       if s.receipt else {})} for s in list(t.steps)]}
                     for t in list(self.brain.turns)]
        except Exception as e:  # noqa: BLE001
            turns = [{"error": f"{type(e).__name__}: {e}"}]
        try:
            scene = self.meas.model_dump()
        except Exception:  # noqa: BLE001
            scene = None
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)), "live": True, "real": self.real,
               "scene": scene, "scene_file": self.scene_path, "persona": self.brain.persona.persona_id, "turns": turns,
               "holds": self.reflex.held, "out": self.out, "labels": getattr(self, "labels", {}), "wall_s": round(time.time() - self.t0, 1),
               "rehearsals": getattr(self.skills, "rehearsals", None), "receipts": self._receipts(),
               "closed": self._closed, "models": getattr(self, "models", None)}
        if self.real and hasattr(self.robot, "receipt_now"):
            try:
                rec["safety_now"] = self.robot.receipt_now()
            except Exception as e:  # noqa: BLE001
                rec["safety_now"] = {"error": f"{type(e).__name__}: {e}"}
        try:
            d = DATA / "a4"
            d.mkdir(parents=True, exist_ok=True)
            if self._log_path is None:  # one file per session, however many times it is written
                self._log_path = d / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(self.t0))}_live_{'real' if self.real else 'twin'}.json"
            p = self._log_path
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1, default=str))
            tmp.replace(p)
            if not quiet:
                log.info("[voice] arm     log %s", p)
        except OSError as e:
            log.warning("[voice] arm     log not saved: %s", e)


    # -- the console's plan view: one log per real pick, as pick_place writes a1's ------------------------------
    def pick_rehearsed(self, item: str, out: Dict[str, Any], rec: Dict[str, Any], meas) -> None:
        """After a real pick's rehearsal (RehearsedSkills.on_rehearsed): $ROPLAY_DATA/a4/picks/<time>_<item>.json in
        pick_place's shape (scene_file, scene, rehearsal, real), and beside it <same>.traj.json (the rehearsal's twin
        trajectory) and <same>.gate.json (what its gate checked against), so the console's 3D Sim -> Plan view lists it
        under its look and replays the ghost. Logging only: a failure is logged, the pick goes on."""
        from roplay.runtime.g2.pick_place import gate_geometry

        d = DATA / "a4" / "picks"
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        p, k = d / f"{stamp}_{item}.json", 2
        while p.exists():
            p, k = d / f"{stamp}_{item}_{k}.json", k + 1
        try:
            scene = meas.model_dump()
        except Exception:  # noqa: BLE001
            scene = None
        reh = {k: rec.get(k) for k in ("ok", "why", "hits", "summary", "grip", "drop", "violations", "arms", "torso", "timing")}
        clr = out.get("clearance")
        if isinstance(clr, dict):
            reh["clearance"] = {"violations": list(clr.get("violations") or [])[:20]}
        if "keepout" in out:
            reh["keepout"] = out["keepout"]  # (gate_geometry takes it out into the .gate.json)
        sf = self.scene_path
        log = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "a4_pick", "item": item, "label": self.labels.get(item),
               "session": self._log_path.name if self._log_path is not None else None,
               "scene_file": str(Path(sf).resolve()) if sf else None, "scene": scene, "rehearsal": reh, "real": None}
        if out.get("traj"):
            tp = p.with_suffix(".traj.json")
            tp.write_text(json.dumps({"item": item, "rehearsal": out["traj"]}, separators=(",", ":"), default=str))
            log["traj_file"] = tp.name
        gate = gate_geometry(log)
        if gate is not None:
            gp = p.with_suffix(".gate.json")
            gp.write_text(json.dumps(gate, separators=(",", ":"), default=str))
            log["gate_file"] = gp.name
        log["log_file"] = p.name
        self._write_pick(p, log)
        self._pick = (item, p, log)

    def pick_real(self, tool: str, item: str, r) -> None:
        """After the real pick / drop that followed a rehearsal (RehearsedSkills.on_real): its outcome into that pick's
        log (`real`: ok, verdict, why, stage; the drop under real.drop)."""
        cur = getattr(self, "_pick", None)
        if cur is None or cur[0] != item:
            return
        _, p, log = cur
        what = {"ok": bool(r.ok), "verdict": r.status, "why": r.say, "stage": r.stage}
        if tool == "pick":
            log["real"] = dict(what)
        else:
            real = dict(log.get("real") or {})
            real["drop"] = what
            real["ok"] = bool(real.get("ok", True)) and what["ok"]
            if not what["ok"]:
                real.update(verdict=f"drop {r.status}", why=r.say)
            log["real"] = real
        self._write_pick(p, log)

    @staticmethod
    def _write_pick(p: Path, log: Dict[str, Any]) -> None:
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(log, indent=1, default=str))
        tmp.replace(p)

    def _receipts(self) -> List[Dict[str, Any]]:
        """Every tool receipt so far (the toolbox's log: the turn in flight's too), short."""
        out = []
        for r in list(getattr(getattr(self.brain, "tb", None), "log", None) or [])[-300:]:
            try:
                d = r.data or {}
                out.append({"tool": r.tool, "args": r.args, "status": r.status, "stage": r.stage, "say": r.say,
                            "t": [r.t_start, r.t_end], **({"reason": d["reason"]} if d.get("reason") else {}),
                            **({"error": d["error"]} if d.get("error") else {})})
            except Exception as e:  # noqa: BLE001
                out.append({"error": f"{type(e).__name__}: {e}"})
        return out


_GDK_KEEP: list = []  # the GDK context of this process (see _real_robot)


def _real_robot(scene):
    """RealG2 on the Thor, in this process. The voice loop itself uses the HAL, not the GDK, so this
    is the process's one GDK init (never released: GDK 4.1.5 can abort in gdk_release)."""
    here = str(Path(__file__).resolve().parents[1] / "runtime" / "g2")
    if here not in sys.path:
        sys.path.insert(0, here)
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    if _GDK_KEEP:  # a warm voice process's next session (roplay.runtime.g2.voice.warm): the same GDK context
        handle = _GDK_KEEP[0][2]
    else:
        cm = gdk()
        g = cm.__enter__()
        handle = g.Robot()
        _GDK_KEEP.append((cm, g, handle))  # held for the process's life: a dropped context manager is collected at once and
        # its `finally` runs gdk_release (robot day 12-05: "GDK is not initialized" -> GetMotionControlStatus failed)
    # a new RealG2 per session: the dead-man, the one-mover lock and the robot's health are checked again
    # its lines (a join, each move's command gaps and contact numbers: [servo] / [contact]) into the session log
    robot = RealG2(handle, scene, log=lambda s: log.info("[voice] arm     %s", s), torso=TORSO)
    if (st := robot.gate.state()) is not None:  # fine to open: the console's Start session RESETs first and
        # leaves the gate waiting at START until GO; each real move checks it (_before_real)
        log.info("[voice] arm     the motion gate is closed (%s: %s): GO / START on the console before a pick", *st)
    return robot


def _save_home(home: dict) -> None:
    """The start pose, for `pick_place ... --recover` after an operator stop."""
    try:
        from roplay.runtime.g2.pick_place import HOME_FILE

        HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
        HOME_FILE.write_text(json.dumps(home))
    except OSError:
        pass
