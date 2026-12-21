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
  and RESUME carries the move on; the cancel the pause puts on the brain's reply is the system's,
  so the move isn't held as if the person had cut in (`on_system`, called by system_state.follow).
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
- **The order is read back first** (roplay.orchestrator.readback; on unless $ROPLAY_READBACK=0). Once the
  decider writes an order down the robot says it back in one line ("Bottle, then cube, then cup, okay?") and
  the turn ends; nothing that reaches into the table runs until the person says yes (the toolbox refuses it,
  and so does the guard here, before any look). A correction is the decider's (a new order, a new read-back);
  a plain no drops the order. While the read-back is said and answered the eyes check the ordered words
  (`readback_seen`: one look for all of them where the eyes can, else the early look of the first): at the yes, a
  word that matches nothing seen gets "I don't see a cap. Did you mean the cup?" instead of motion.
- **The pick rehearses while the read-back is said and answered** (`_rehearse_early`; $ROPLAY_EARLY_REHEARSE=0:
  off). Once the early look is back and a read-back waits whose first item is the look's (or was just said yes to and
  the look step hasn't claimed the look yet: a look slower than the read-back), the twin rehearsal of that pick runs
  in the background on that look, from the robot's joints then (twin-only: nothing moves, nothing is said; one at a
  time). At the yes the fetch's look step claims the early look as before and then the early rehearsal --
  used only if it was made from that very look (no closer look changed it since), for the same item, nothing moved
  and no PAUSE since it began, and the person said yes to the very read-back it was made for with the same words (a
  no, a correction, a new order or an expired yes: thrown away). Still running then: the look step waits for it (it
  ends sooner than a new one would). Then the pick holds it to the same rule as a ready plan
  (roplay.runtime.g2.ready_plans.mismatch: the same inputs -- scene, joints, item, grips to avoid, arms, speed cap,
  end pose, code and settings -- or it rehearses afresh), and everything after that is unchanged: the gate, the
  look checked again right before the arm moves, the tube, the drop check. Only the first item of a request gains.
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
# by name: their modules need the GDK
OPERATOR_STOPS = ("MotionStopped", "MotionOwned", "SafetyViolation", "ContactTrip")
# the vendor's contact detection stopped the arm mid-pick (roplay.runtime.g2.pick_guard, vendor_safety.ContactTrip,
# 12-13): said as such, out of service, never a way home on its own -- a person clears the vendor's error and RESETs
CONTACT_TRIP = "ContactTrip"
BUMPED_SAY = "I bumped something and stopped."
# the robot refused, or a person must look before anything moves: no automatic way home either
NO_RECOVER = OPERATOR_STOPS + ("HalRefused", "OutOfRange")
SCENE_REFUSED = "SceneRejected"  # RealG2.check_scene refused a look (a SafetyViolation by class; not out of service)
# A run that left its rehearsed path (RealG2's tube, real_g2._check_tube: "left the rehearsed path") stops there. Since
# 12-10 (safety review D7) the first one doesn't take the arm out of service: the way home is rehearsed in a twin of
# the robot as it is now and run (as after a software error), and the session carries on. A second in a row (no
# finished arm tool between them) holds for the operator as before. Not for an operator STOP, a HAL refusal or a joint
# out of range: those stay with a person.
TUBE_TRIP = "left the rehearsed path"
TUBE_TRIPS_RECOVER = 1  # trips in a row the arm comes back from on its own
STALE_JOINTS = "StaleJoints"  # the joint readings froze mid-move (a MotionStopped: out of service, said as such)
FRESH_TOOLS = ("fetch", "pick")  # tools that reach into the table: on the real arm each needs a fresh look
# a look started early for the item the person is naming (prelook) is used by the fetch's look step only if
# it began at most this long before (module doc: the freshness rule)
# (12-11 profiling #18, user: fix): 6 s dropped it on most orders with the read-back on (said and answered first), and
# a dropped one still running was waited out and then a second full look taken (8-24 s on the Thor). 30 s keeps it
# well inside the profile's look-age limit (120 s), which freshlook still checks at the claim and before the arm moves
PRELOOK_MAX_AGE_S = float(os.environ.get("ROPLAY_PRELOOK_MAX_AGE_S", "30"))
SEEN_WAIT_MIN_S = 3.0  # the read-back's yes waits at least this for its look of the ordered words (readback.SEEN_WAIT_S)
# the pick rehearsed while the read-back is said and answered (`_rehearse_early`; module doc): 12-15 a pick's rehearsal
# cost 14-16 s per item after the yes. $ROPLAY_EARLY_REHEARSE=0: off (read at each start)
EARLY_ENV = "ROPLAY_EARLY_REHEARSE"
# the next item of an order rehearsed while its own fresh look runs (`_next_ahead_start`; cycle-time cut P3, 12-21): on
# the last adopted look (the item just binned left out, the one the person names given the physics the eyes give a
# named item, the bin as the session has it now), from the arm at rest. Used only through the ready-plan rule
# (ready_plans.mismatch against the fresh look's inputs, with its bookkeeping tolerances), else the pick rehearses as
# before. Default off ($ROPLAY_NEXT_AHEAD=1: on): docs/research/cycle_time_1221.md "Cuts, 12-21"
from roplay.runtime.g2.ready_plans import NEXT_AHEAD_ENV, next_ahead_on  # noqa: E402,F401


EARLY_WAIT_S = 120.0  # the look step waits at most this long for an early rehearsal still running for its very look


def early_rehearse_on() -> bool:
    return os.environ.get(EARLY_ENV, "1").strip().lower() not in ("0", "off", "false", "no")
STILL_TOOLS = ("order", "say", "look", "fetch", "recall")  # tools that move nothing themselves (fetch's steps do)
CLEAR_WORD = "everything"  # the order word for "clear the table" (roplay.orchestrator.tools.CLEAR_WORDS)
CLEAR_PHRASE = "the thing"  # ... the eyes' phrase for it: any thing the hand could hold (eyes.objects.find)
QUEUE_MAX = 12  # items one request may take in a row (a look that keeps finding things: a loop guard)
TWIN_TRUTH = "twin truth (drop check not exercised)"
TWIN_ON_TABLE_TOL_M = 0.03  # m: a twin item's centre within this of resting height (upright or lying) is on the table  # the label of a twin-arm drop's simulator fallback
# the torso may lean / turn in a pick (rehearsed like every move, RealG2 streams it): OFF until the robot-day torso
# check (docs/robot_day_runbook.md step 6) has passed; ROPLAY_TORSO=1 turns it on for a session
TORSO = os.environ.get("ROPLAY_TORSO", "0") == "1"
STAGE_LINES = ("Let me take a look.", "Practising it first.", "Here goes.")  # said for a request's first item only
SLOW_LOOK_LINE = "Still looking."  # said once when a look runs past twice this session's usual (VO-14)
# -- waits derived from this session's own measurements (audit VO-14 / VO-23); until enough are measured, the
# old fixed waits stand. All are caps: nothing waits longer than before.
MEASURED_MIN = 3  # measurements before a wait is derived from them
LOOK_GRACE_S = 10.0  # s past the eyes' own timeout an early look is still waited for (the eyes kill it by then)
SLOW_LOOK_X = 2.0  # a look running past this x the session's p95 look time is slow: said and logged
FRAME_WAIT_X = 3.0  # the frame before the pick is waited for this x the session's p95 capture time ...
FRAME_WAIT_MIN_S = 5.0  # ... at least (a capture subprocess starting cold) ...
FRAME_WAIT_MAX_S = 30.0  # ... and at most (the fixed wait before 12-08)
FRAME_WAIT_FIRST_S = 90.0  # grab_before(wait=True) with nothing measured yet (as before)
# before a look, the last motion record must be this far in the past (freshlook counts a frame as after the
# motion only then) -- waited for at most SETTLE_MAX_S (VO-15 / RT-59: named; the margin is the gate's own)
SETTLE_MAX_S = 5.0
SETTLE_POLL_S = 0.05


def p95(xs) -> Optional[float]:
    """The 95th percentile of a short list (nearest rank), None when empty."""
    xs = sorted(float(x) for x in xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(math.ceil(0.95 * len(xs))) - 1)]
# every new order is read back and needs the person's yes before anything moves (roplay.orchestrator.readback)
READBACK = os.environ.get("ROPLAY_READBACK", "1") != "0"


def real_frame(robot) -> Callable[[], Any]:
    """The drop check's frame source on the real arm: RealG2.head_depth_frame (the voice process's own head Camera:
    ~0.05-0.6 s, the arm's settle included) and, when it can't give one, capture_view.py in a subprocess as the looks
    take theirs (eyes_look.capture_frame: 1.6 s on the Thor 12-15, 3.0 s before). The frame after the drop is on every
    item's critical path (12-15 robot: 3.2-3.5 s from the arm's stop to the bin verdict)."""
    from roplay.runtime.g2.eyes_look import capture_frame

    def grab(label: str = "drop"):
        own = getattr(robot, "head_depth_frame", None)
        if callable(own):
            t0 = time.time()
            f = own()
            if f is not None:
                log.info("[voice] check   head frame in-process in %.0f ms", 1000 * (time.time() - t0))
                return f
            log.info("[voice] check   no in-process head frame: capture_view.py")
        return capture_frame(label)

    return grab


def _far_hit(hits) -> Optional[dict]:
    """The eyes' hit for a named thing they see on the table past the arms' reach (objects.Hit.far), or None."""
    return next((h for h in hits or [] if isinstance(h, dict) and h.get("far")), None)


class StampedEvent(threading.Event):
    """threading.Event that remembers when it was set (the brain's cancel; the first set until it is cleared):
    a cancel set while the system was paused is the pause's, not the person's."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.clock = clock
        self.set_at: Optional[float] = None
        self.why: Optional[str] = None  # who/what set it (S8): "stop word: ...", "console: ...", "hold: ..."
        self.history: List[Tuple[float, str]] = []

    def set(self, why: str = "") -> None:
        """Setting it again while it is set keeps the first stamp and reason: the pause's own cut (one more
        set()) must not turn a cancel the person made before it into the system's, which RESUME then clears
        (and the move would carry on). Every set is in `history`."""
        now = self.clock()
        if not self.is_set():
            self.set_at, self.why = now, why or "unspecified"
            log.info("[voice] cancel  the brain's turn: %s", self.why)
        else:
            log.info("[voice] cancel  (already cancelled: %s) also: %s", self.why, why or "unspecified")
        self.history = (self.history + [(round(now, 3), why or "unspecified")])[-100:]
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
        self.cancel_why: Callable[[], str] = lambda: ""  # why the brain's turn was cut (S8: logged with each hold)
        self.last_why = ""  # the last trip's words

    def system_cancel(self, set_at: Optional[float]) -> bool:
        """Was a cancel set at `set_at` the system pause's (set while paused)?"""
        return set_at is not None and self.paused_at is not None and set_at >= self.paused_at

    def trip(self, why: str = "the person started talking") -> None:
        with self._lock:
            self._trip = (why, self.clock())
            self.last_why = why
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
        rec = {"why": t[0], "t": round(now, 3)}
        cut = self.cancel_why()
        if cut:  # S8: who/what cut the turn the arm holds for
            rec["cut"] = cut
            if cut.startswith("timeout"):
                rec["wordless"] = True
                log.warning("[voice] arm     WORDLESS hold (S8): %s", cut)
        self.held.append(rec)
        log.info("[voice] arm     held: %s%s", t[0], f" ({cut})" if cut else "")
        return t[0]


class TableLive:
    """The table job behind a live voice session: `brain`, `reflex`, `close()`."""

    def __init__(self, brain, skills, robot, reflex: LiveReflex, meas, real: bool, home: Optional[dict],
                 scene_path: str, eyes=None):
        self.brain, self.skills, self.robot, self.reflex = brain, skills, robot, reflex
        self.meas, self.real, self.home, self.scene_path = meas, real, home, scene_path
        self.down: Optional[str] = None  # why the arm is out of service (operator stop, error)
        self.tube_trips = 0  # tube trips in a row (TUBE_TRIP): the first recovers on its own
        self.out: Dict[str, Any] = {}
        self.t0 = time.time()
        self._closed = False
        self._log_path: Optional[Path] = None
        self._save_lock = threading.Lock()
        reflex.moving = lambda: bool(getattr(skills, "activity", ""))
        if not isinstance(brain.cancel, StampedEvent):  # (before BrainVoice: it reads brain.cancel each time)
            old, brain.cancel = brain.cancel, StampedEvent(reflex.clock)
            if old.is_set():
                brain.cancel.set("set before the session")
        cancel = brain.cancel
        # the person is talking over a move: their words come next, no new decision
        reflex.on_trip = lambda: cancel.set(f"hold: {reflex.last_why}") if not cancel.is_set() else None
        reflex.cancelled = lambda: cancel.is_set() and not reflex.system_cancel(cancel.set_at)
        reflex.cancel_why = lambda: (cancel.why or "") if cancel.is_set() else ""
        if real:  # the gate holds the real arm on a system PAUSE: the move carries on after RESUME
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
        self._not_now_gate = False  # ... and whether that was the motion gate (looking again doesn't open it)
        self._moves = 0  # tools that may have moved something (the robot, the table) so far: a prelook's must match
        self._pre: Optional[Dict[str, Any]] = None  # the look started early (prelook), until a look step claims it
        self._pre_lock = threading.Lock()
        self._early: Optional[Dict[str, Any]] = None  # the pick rehearsed on the early look during the read-back
        self._early_lock = threading.Lock()
        self._ahead_prev: Optional[Tuple[str, Any]] = None  # (chosen oid, its look) of the last adopted look
        self._claimed_pre: Optional[Dict[str, Any]] = None  # the early look the current look step claimed
        self._eyes_lock = threading.Lock()  # one look at a time (the eyes' worker serves one)
        # the drop check: capture() -> drop_check.Frame (the head depth now) or None; set by open() / the harness
        self.capture: Optional[Callable[[], Any]] = None
        self.capture_async = False  # take the frame before the pick in the background (a capture with no renderer)
        self._dc = None  # the DropCheck (built in the background when the drop check is wired: it loads the robot-only
        # model, 0.5 s Mac / ~1.5-2 s Thor, which the first drop used to wait for: 12-11 profiling #22)
        self._dc_thread: Optional[threading.Thread] = None
        self.frame_why: Optional[str] = None  # why the last frame couldn't be taken (said in an unchecked drop)
        self._before: Optional[Dict[str, Any]] = None  # {"frame", "moves", "thread"}: the frame before the pick
        self.drops: List[Dict[str, Any]] = []  # every drop check (for the log)
        self._quiet = False  # an order's later items: no look / rehearse / move lines
        self._skip: set = set()  # menu words this queue skipped (tried, retried, didn't go in): not fetched again in it
        self.queue = True  # a fetch goes on with the rest of the order (False: one item per brain call, as before)
        self.scene_refused: Optional[str] = None  # why the arm refused the last look as its scene (S4), else None
        self.look_secs: List[float] = []  # how long each look took (the eyes), this session
        self.capture_secs: List[float] = []  # how long each drop-check frame took (the camera), this session
        # S10: the words for what the eyes see (each look's item labels + the person's words) -> the ears (run.py:
        # the STT's boost list, the recheck's prompt and the barge-in's item words)
        self.on_words: Optional[Callable[[List[str]], None]] = None
        self.seen_words: List[str] = []
        # the latest look's item names only ("yellow perforated ball"): what "the yellow thing" can mean now
        self.scene_names: List[str] = []
        # the words the job knows besides the items' (run.py: the vocab's core / role / gesture words): never re-heard
        self.known_words: Callable[[], List[str]] = lambda: []
        from roplay.voice.hear_items import ItemEars

        # a misheard item name in a turn -> the seen thing it sounds like, before the brain reads it (run.py sets it as
        # BrainVoice.hear_as; 12-15 "The can." heard as "The canon." / "The Ken")
        self.hear_items = ItemEars(names=lambda: self.scene_names + self.seen_words,
                                   known=lambda: self.known_words(), scene=lambda: self.scene_names)
        # ready plans (roplay.runtime.g2.ready_plans): the background loop that keeps a look fresh and a pick rehearsed
        # for every item while the session is idle; None: off (start_ready turns it on)
        self.ready = None
        self.heard_words: List[str] = []  # the words the person named items by this session (newest first)
        # the real gesture player (roplay.voice.table_gestures: wave / nod / bow by voice); None: the persona's clips
        self.gestures = None  # roplay.runtime.g2.real_gestures.RealGestures
        self.gesture_pre = None  # its pre-rehearsal thread (roplay.social.gesture_seam.PreRehearse)
        self._tools_in = 0  # tools running now (the brain's turn): a gesture's pre-rehearsal stays out of their way
        rb = getattr(tb, "readback", None)
        if rb is not None:  # the read-back checks the ordered words with the eyes, and offers the table's words
            rb.seen = self.readback_seen
            rb.seen_wait = self.readback_wait_s
            rb.vocab = list(dict.fromkeys(list(rb.vocab) + list(getattr(tb, "menu", {}) or {})))
        if eyes is not None:
            self._use_eyes(eyes)

    def on_system(self, what: str) -> None:
        """The system state changed (system_state.follow): "pause" opens a window in which the brain's
        cancel is the pause's; "resume" closes it and lifts that cancel, so the move held on the gate
        carries on (and the brain's turn with it). A cancel the person made before the pause stays."""
        c = self.brain.cancel
        if what == "pause":
            self.reflex.paused_at = self.reflex.clock()
            self._paused_since_look = True  # the table may be touched while paused: the look is suspect
            if self.ready is not None:
                self.ready.paused()  # ... and so is the ready look, and every plan on it
            pre = self._pre
            if pre is not None:
                pre["paused"] = True  # and so is a look started early
            ep = getattr(self, "_early", None)
            if ep is not None:
                ep["paused"] = True  # ... and a pick rehearsed early on it
        elif what == "resume":
            if c.is_set() and self.reflex.system_cancel(getattr(c, "set_at", None)):
                c.clear()
                log.info("[voice] arm     RESUME: the move held on the gate carries on")
            self.reflex.paused_at = None

    def look_status(self) -> Dict[str, Any]:
        """May a real pick use the scene now? (roplay.runtime.g2.freshlook.check_look)"""
        from roplay.runtime.g2.freshlook import check_look

        return check_look(self.scene_path)

    # -- building --------------------------------------------------------------------------------
    @classmethod
    def open(cls, scene_path: str, persona, decider, arm: str = "twin", arms=("right",), eyes=None,
             readback: Optional[bool] = None, skill_set=None) -> "TableLive":
        """`arm`: "twin" (a simulated robot on the measured table; anywhere) or "real" (the Thor:
        the GDK, the motion gate open -- console START -- and every pick rehearsed in a twin first).
        `eyes`: None (the scene as opened), "local" (eyes_scene.py --local: the Thor), "twin"
        (TwinEyes on the twin's table), or a looker (look(phrase) -> LookResult, cancel()). With
        eyes the real arm needs no fresh look to open: every pick takes its own. `readback`: read every new
        order back and wait for a yes (None: $ROPLAY_READBACK, on by default). `skill_set`: the persona x scenario
        skill set (roplay.skillsets.SessionSet): on the real arm `act` plays the cleared gestures it allows through
        the real gesture player (roplay.voice.table_gestures; None: every cleared one)."""
        from roplay.orchestrator.reflex import Ears
        from roplay.orchestrator.table_job import table_brain
        from roplay.sim.skills import SimSkills
        from roplay.paths import repo_path
        from roplay.sim.tabletop import load, to_scene

        scene_path = repo_path(scene_path)  # a relative one is the checkout's, whatever the cwd (roplay.paths)
        meas = load(scene_path)
        reflex = LiveReflex()
        if arm == "real" and eyes is None:
            from roplay.runtime.g2.freshlook import check_look

            fl = check_look(scene_path)
            if not fl["ok"]:
                raise RuntimeError(f"the real arm needs a fresh eyes look of the table: {fl['why']}")
        if arm == "real" and eyes is not None:  # VO-20: the mirror opens on this file until the first look is adopted
            from roplay.runtime.g2.freshlook import check_look

            fl = check_look(scene_path)
            if not fl["ok"]:
                log.warning("[voice] arm     the mirror opens on a stale table (%s): until the first look is adopted, "
                            "only the way home rehearses on it", fl["why"])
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
                            persona, sk, decider, Ears(), readback=READBACK if readback is None else readback)
        from roplay.orchestrator.next.failure_log import attach as log_failures
        log_failures(brain.tb)  # failed / refused receipts -> the factory's failure log ($ROPLAY_FAILURE_LOG=0: off)
        robot.reflex = reflex
        log.info("[voice] arm     %s, table %s: %s%s", arm, scene_path,
                 ", ".join(it.kind.replace("_", " ") for it in meas.items) or "nothing on it",
                 f"; eyes {eyes if isinstance(eyes, str) else type(eyes).__name__}" if eyes is not None else "")
        t = cls(brain, sk, robot, reflex, meas, arm == "real", home, scene_path)
        if arm == "real":  # the drop check's frames: this process's own head camera, else capture_view.py
            t.capture, t.capture_async = real_frame(robot), True
        else:  # the twin's own head camera
            t.capture = t.twin_frame
        t.wrap_drop_check()
        if arm == "real":  # each real pick's rehearsal, for the console's plan view (a4/picks: logging only)
            sk.on_rehearsed, sk.on_real = t.pick_rehearsed, t.pick_real
        if arm == "real":
            t.preflight()
        if eyes is not None:
            from roplay.runtime.g2.eyes_look import make_eyes

            t._use_eyes(make_eyes(eyes, world=t.twin_table) if isinstance(eyes, str) else eyes)
            from roplay.runtime.g2 import ready_plans

            if ready_plans.enabled():  # $ROPLAY_READY_PLANS (console Setup `ready_plans`, run.py --ready-plans)
                t.start_ready()
        from roplay.voice.sight_live import attach as attach_sight

        t.sight = attach_sight(t, arm)  # sight turns: OFF here unless $ROPLAY_SIGHT=1 (configs/social/sight.yaml)
        if arm == "real":  # wave / nod / bow by voice, rehearsed in the latest look and played by the real player
            t.attach_gestures(skill_set)
        return t

    # -- ready plans: a rehearsed pick waiting for every item while idle (roplay.runtime.g2.ready_plans) -------------------
    def start_ready(self, relook_s: Optional[float] = None) -> Optional[str]:
        """Start the background loop (once). Returns why it can't run, or None. Needs skills that rehearse (the real
        arm's RehearsedSkills) and eyes that can name a phrase on a frame they already took (TwinEyes today)."""
        if self.ready is not None:
            return None
        why = None
        if not hasattr(self.skills, "plan_ahead"):
            why = "this arm rehearses nothing (the twin arm moves without rehearsals)"
        elif self.eyes is None or not all(hasattr(self.eyes, a) for a in ("capture", "find_kept", "look_kept")):
            why = ("the eyes can't name a phrase on a frame they already took (eyes_scene.py: one phrase per look; "
                   "the warm worker would need to answer a phrase on its last frame)")
        if why:
            log.warning("[voice] ready   ready plans off: %s", why)
            self.out["ready_plans"] = {"on": False, "why": why}
            return why
        from roplay.runtime.g2.ready_plans import ReadyPlanner

        self.ready = ReadyPlanner(self, relook_s=relook_s)
        hear0 = self.brain.hear

        def hear(text, *a, **kw):  # a turn: the person spoke and the brain decides (no new background work meanwhile)
            r = self.ready
            if r is not None:
                r.enter("a turn")
            try:
                return hear0(text, *a, **kw)
            finally:
                if r is not None:
                    r.exit()

        self.brain.hear = hear
        rb = getattr(self.brain.tb, "readback", None)
        if rb is not None:  # D8 (ROPLAY_READBACK_WHILE_MOVING, off by default): words clear + a ready pick -> say it
            rb.start_while = self.ready.words_clear  # back as the arm starts
        self.ready.start()
        self.out["ready_plans"] = {"on": True}
        log.info("[voice] ready   ready plans on: a look kept fresh and every item rehearsed while idle")
        return None

    def ready_hold(self, why: str = "the person is speaking") -> None:
        """A sign of the person (speech): no new background work for a moment (ready_plans.QUIET_S)."""
        if self.ready is not None:
            self.ready.hold(why)

    def ready_idle(self) -> Optional[str]:
        """Why the background loop must not work now (None: it may): the session ending, the arm out of service,
        something in the hand, the arm moving, a system PAUSE, no eyes."""
        if self._closed:
            return "the session is ending"
        if self.down:
            return "the arm is out of service"
        if self.brain.tb.world.holding is not None or getattr(self.skills, "held", None) is not None:
            return "holding something"
        if getattr(self.skills, "activity", ""):
            return "the arm is moving"
        if self.reflex.paused_at is not None:
            return "the system is paused"
        if self.eyes is None:
            return "no eyes"
        busy = getattr(getattr(self.robot, "gate", None), "head_busy", None)
        if busy is not None and (why := busy()) is not None:  # (12-11) a look's head still turning back: the
            return f"the head is turning back ({why})"  # plans' start joints (the head's too) wait for it
        return None

    def ready_words(self) -> List[str]:
        """The words items are most likely asked for by, first first: what the order still wants, what the person
        named this session, what the eyes and the object library call things."""
        tb = self.brain.tb
        order = [w for w in (tb._missing() if tb.world.order.items else []) if w != CLEAR_WORD]
        return list(dict.fromkeys([str(w) for w in order + self.heard_words + self.seen_words if w]))

    def preflight(self) -> Dict[str, Any]:
        """The motion preflight (roplay.motion.preflight.report, B3/S6: gripper calibration nulls / estimates, the
        command range vs max_width_m, the timing backend, the grip log) at the real session's start: each warning
        logged loudly ("[voice] preflight WARNING: ...": the console's log view flags it) and kept in the session
        record (out["preflight"]); the console's Starting list gets a `preflight` step (run.py)."""
        try:
            from roplay.motion.preflight import report

            pf = report(self.robot.profile, quiet=True)
            out = {"warnings": list(pf.get("warnings") or []), "timing_backend": pf.get("timing_backend")}
        except Exception as e:  # noqa: BLE001 -- a check that can't run is itself a warning, never a crash
            out = {"warnings": [f"the motion preflight could not run ({type(e).__name__}: {e})"], "timing_backend": None}
        try:  # the action library (configs/library/actions): read and validated at runtime; its grasp rules that no
            # code enforces are listed (audit VO-41: config and planner must not drift silently)
            from roplay.library import load_actions

            acts = load_actions()
            loose = [f"{name}: {r.rule[:70]}" for name, a in acts.items() for r in (a.grasp_rules or [])
                     if r.value and not r.enforced_in_code]
            out["library"] = {"actions": sorted(acts), "rules_not_enforced": loose}
            if loose:
                log.info("[voice] preflight library: %d grasp rule(s) with values are documentation only (not "
                         "enforced in code): %s", len(loose), "; ".join(loose))
        except Exception as e:  # noqa: BLE001
            out["warnings"].append(f"the action library didn't load ({type(e).__name__}: {e})")
        for w in out["warnings"]:
            log.warning("[voice] preflight WARNING: %s", w)
        if not out["warnings"]:
            log.info("[voice] preflight ok: no calibration or timing warnings")
        self.out["preflight"] = out
        return out

    def _use_eyes(self, eyes) -> None:
        """Turn the eyes on after building (TwinEyes needs the session to read the twin's table)."""
        self.eyes = eyes
        self.out["eyes"] = type(eyes).__name__
        self.brain.tb.open_menu = True
        from roplay.orchestrator.table_job import use_eyes

        use_eyes(self.brain)  # the brain's table is a past look's: a named thing is ordered and looked for, not denied
        # the menu is open and empty until a look: the object library's everyday names are what the person will
        # most likely say first ("put the can in the bin"; VO-09: nothing was boosted at the start)
        for w in library_words():
            if w not in self.seen_words:
                self.seen_words.append(w)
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
        r = self.ready
        if r is not None:
            r.enter(f"tool {name}")
            if name not in STILL_TOOLS:  # the arm may move: no background rehearsal beside it
                r.cancel(f"{name} may move the arm")
        self._tools_in = getattr(self, "_tools_in", 0) + 1  # (getattr: sessions built without __init__ in tests)
        try:
            rc = self._on_motion(self._call_guarded, name, args)
            if name == "order":  # a read-back may wait now: the pick rehearses while it is said and answered
                self._rehearse_early("the order was read back")
            return rc
        finally:
            self._tools_in -= 1
            if r is not None:
                r.exit()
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
        if (why := self._one_mover(name, args)) is not None:  # a gesture and a pick never move the robot together
            r = Receipt(tool=name, args=dict(args or {}), status="refused", say=why, data={"why": "one mover"})
            self.brain.tb.log.append(r)
            return r
        rb = getattr(self.brain.tb, "readback", None)
        if rb is not None and (why := rb.block(name, self.brain.role.words.get("who", "person"))):
            # no yes to the read-back yet: no look, no motion
            r = Receipt(tool=name, args=dict(args or {}), status="refused", say=why)
            self.brain.tb.log.append(r)
            return r
        if name in ("fetch", "pick") and not str((args or {}).get("item", "") or "").strip():
            # (12-11 profiling #24) no item named: ask, never a full look for "the " (8-24 s on the Thor)
            r = Receipt(tool=name, args=dict(args or {}), status="refused",
                        say=f"Not started: no item was named. Ask the {self.brain.role.words.get('who', 'person')} "
                            f"which one. Nothing moved.")
            self.brain.tb.log.append(r)
            return r
        if self.real and name in FRESH_TOOLS and (why := self._gate_ok()):
            return self._refuse_gate(name, args, why)  # before the look and the rehearsal: neither opens it
        if self.eyes is not None and name in ("fetch", "pick", "look"):
            return getattr(self, f"_eyes_{name}")(dict(args or {}))
        if self.real and name in FRESH_TOOLS and (why := self._stale()):
            return self._refuse_stale(name, args, why)
        return self._guarded(name, args)

    def _refuse_gate(self, name: str, args, why: str):
        """A reach into the table asked for while the motion gate is closed (no START yet, a STOP): said at
        once. It used to look, rehearse (a minute), be refused at the last check, look and rehearse again,
        and count as a failed pick of the item."""
        from roplay.storage.schemas import Receipt

        self.out.setdefault("gate_refusals", []).append({"tool": name, "why": why, "t": round(time.time() - self.t0, 1)})
        log.warning("[voice] arm     %s refused: %s", name, why)
        who = self.brain.role.words.get("who", "person")
        r = Receipt(tool=name, args=dict(args or {}), status="refused",
                    say=f"Not started: {why}. Nothing moved. Tell the {who} that; don't try again until it's done.")
        self.brain.tb.log.append(r)
        return r

    # -- gestures beside the table job (roplay.voice.table_gestures) ----------------------------------
    def attach_gestures(self, skill_set=None, player=None, registry_dir=None, cfg=None) -> Dict[str, Any]:
        """The real gesture player for `act` (wave / nod / bow by voice): roplay.voice.table_gestures.attach."""
        from roplay.voice import table_gestures

        return table_gestures.attach(self, skill_set=skill_set, player=player, registry_dir=registry_dir, cfg=cfg)

    def gesture_scene(self):
        """The space a gesture is rehearsed in: the session's latest real look -- the look the last pick adopted
        (`_adopt` sets self.meas), else the measured table the session opened on (the console's capture). Never a
        made-up empty table: the brain's own empty menu (open menu) is not this."""
        return self.meas

    def gesture_busy(self) -> bool:
        """Must a gesture's pre-rehearsal (a twin run in the background) wait: a tool running (a pick rehearses on
        the same CPU), the arm or a gesture moving, a look in flight, the session ending or the arm out of service."""
        return bool(self._closed or self.down or getattr(self, "_tools_in", 0) or getattr(self.skills, "activity", "")
                    or self._eyes_lock.locked() or self.early_running())

    def _one_mover(self, name: str, args) -> Optional[str]:
        """One mover (with the gesture player attached): why `name` may not start now, else None.
        - a gesture is playing (the skills' activity "gesture:<name>", set by RealGestures for as long as it moves):
          nothing else that moves or looks starts -- only order / say / recall, which move nothing;
        - `act` while anything else moves (the skills' activity: a pick's stage) is refused (RealGestures would
          play a head gesture beside a pick; the table session never does), and with something in the hand only a
          gesture that moves no arm or torso plays (a wave would swing the held item).
        Turns are one at a time and every tool runs on the one motion thread (`_on_motion`), so this is the second
        line: it holds for a call from any other thread too."""
        if getattr(self, "gestures", None) is None:
            return None
        act = str(getattr(self.skills, "activity", "") or "")
        if act.startswith("gesture:") and name not in ("order", "say", "recall"):
            return (f"Not started: a gesture is playing ({act.split(':', 1)[1]}); one thing moves at a time. "
                    f"Nothing else moved.")
        if name != "act":
            return None
        clip = str((args or {}).get("clip", "") or "")
        if act:
            return f"Not now: the arm is busy ({act}); one thing moves at a time. Nothing moved."
        held = self.brain.tb.world.holding or getattr(getattr(self.skills, "held", None), "item", None)
        parts = set((self.gestures.gestures or {}).get(clip, ()))
        if held and parts - {"head"}:
            return (f"Not now: I'm holding {held} -- a {clip} would swing it. Finish with it first. Nothing moved.")
        return None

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
            kinds = {c.__name__ for c in type(e).__mro__}
            if SCENE_REFUSED in kinds:  # a look the arm won't adopt: nothing moved, the arm stays in service
                return self._scene_refused(name, args, str(e))
            log.exception("[voice] arm     %s raised", name)
            return self._arm_error(name, args, f"{type(e).__name__}: {e}", kinds)
        err = str((getattr(r, "data", None) or {}).get("error") or "")
        kind = err.split(":")[0].strip()
        if err and kind == SCENE_REFUSED and getattr(r, "status", "") == "failed":
            return self._scene_refused(name, args, err.split(":", 1)[-1].strip(), logged=True)
        if err and getattr(r, "status", "") == "failed" and (kind in OPERATOR_STOPS or
                                                             (self.real and getattr(r, "stage", None) == "error")):
            return self._arm_error(name, args, err, {kind}, said=r.say)
        if getattr(r, "status", "") == "done":
            self.tube_trips = 0  # a finished tool between two trips: they aren't "in a row"
        return r

    def _arm_error(self, name: str, args, why: str, kinds: set, said: str = ""):
        """An operator stop, a refusal or a software error on the arm: out of service (real), the way
        home only when nothing says not to and it rehearsed cleanly. The receipt the brain gets."""
        from roplay.storage.schemas import Receipt

        came_back = bool(said)  # (a receipt that came back was logged by the toolbox already)
        if CONTACT_TRIP in kinds or (CONTACT_TRIP in why.split(":")[0]):
            import re

            m = re.search(r"tripped at (\w+)", why)
            self.down = "it bumped something; a staff member clears it and resets"
            self.out.update(why=why, held_for_operator=True,
                            contact_trip={"phase": m.group(1) if m else None, "why": why[:300]})
            log.error("[voice] arm     the vendor's contact detection stopped %s (%s): holding for the operator; "
                      "vendor_safety clear, then RESET", name, why)
            said = BUMPED_SAY
        elif self.real and TUBE_TRIP in why and self.tube_trips < TUBE_TRIPS_RECOVER:
            self.tube_trips += 1
            self.out.setdefault("tube_trips", []).append({"tool": name, "why": why[:300], "t": round(time.time() - self.t0, 1)})
            log.error("[voice] arm     left the rehearsed path in %s (%s): the way home, rehearsed first", name, why)
            back, block = self._recover_home(why, set())
            if back:
                said = ("I stopped: my arm drifted from the path I had checked, so I went back to my start pose. "
                        "I can look again and try once more.")
            else:
                self.down = "my arm left its checked path and couldn't get home on its own"
                self.out.update(held_for_operator=True, no_recover=block)
        elif STALE_JOINTS in kinds:  # the joint readings froze mid-move: the gate latched STOP (B4, S7)
            self.down = "my joint readings stopped updating, so I stopped for safety"
            self.out.update(why=why, held_for_operator=True)
            log.error("[voice] arm     stale joint readings (%s): holding for the operator", why)
        elif kinds & set(OPERATOR_STOPS):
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
                self._recover_home(why, kinds)
        else:  # the twin: say it failed, keep going
            log.warning("[voice] arm     twin error in %s: %s", name, why)
        r = Receipt(tool=name, args=dict(args or {}), status="failed", stage="error", data={"error": why[:300]},
                    say=(said or f"{name} failed ({why.split(':')[0]}).") + (
                        f" The arm is out of service ({self.down}): don't try again; tell the "
                        f"{self.brain.role.words.get('who', 'person')} a staff member has to reset you."
                        if self.down else ""))
        if not came_back:  # (a receipt that came back was logged by the toolbox already)
            self.brain.tb.log.append(r)
        return r

    def _hear_scene(self, res) -> None:
        """S10 (audit VO-09): every label the look gave its items, and the person's word for the chosen one, is
        a word the ears should know: missing ones are added (and logged) and `on_words` gets the new list."""
        from roplay.orchestrator.tools import strip_articles

        words = list(getattr(res, "labels", None) or [])
        try:
            for it in (_scene_items(res.scene) if res.scene else []):
                words += [str(it.kind)] + [str(a) for a in (it.aka or [])]
        except Exception:  # noqa: BLE001 -- words are a bonus, never a reason to fail a look
            log.debug("no labels from %s", res.scene, exc_info=True)
        def clean(ws):
            out = []
            for w in ws:
                w = strip_articles(" ".join(str(w).replace("_", " ").split()).strip().lower())
                if w and w not in out and w not in ("obj", "object", "item", "thing", "unknown") \
                        and len(w.split()) <= 3:
                    out.append(w)
            return out

        now = clean(words)  # this look's own names (the person's word for the chosen one is not one of them)
        if now:
            self.scene_names = now
        new = [w for w in clean(now + ([self._looked_word()] if self._looked_word() else []))
               if w not in self.seen_words]
        self.seen_words += new
        if not new:
            return
        log.info("[voice] vocab   the eyes see %s: added to the ears' words (S10)", ", ".join(new))
        if self.on_words is not None:
            try:
                self.on_words(list(self.seen_words))
            except Exception:  # noqa: BLE001
                log.exception("[voice] vocab   update failed")

    def _looked_word(self) -> Optional[str]:
        from roplay.orchestrator.tools import strip_articles

        w = self._want or ""
        return strip_articles(w) if w and w != CLEAR_WORD else None

    def item_words(self) -> List[str]:
        """What the job is about, for the barge-in's item words (speech naming one stops a running job): what
        the eyes saw this session and the order's words."""
        o = self.brain.tb.world.order
        return list(dict.fromkeys(self.seen_words + [str(x) for x in (o.items or []) if x != CLEAR_WORD]
                                  + [str(k) for k in (self.brain.tb.menu or {}) if k != CLEAR_WORD]))

    def _scene_refused(self, name: str, args, why: str, logged: bool = False):
        """The arm refused a look as its scene (RealG2.check_scene / SceneRejected, S4): the mirror keeps the
        last good look, nothing moved, and the arm stays in service -- the brain is told the reason to say,
        and decides (ask the person to move the item, or the robot; look again)."""
        from roplay.storage.schemas import Receipt

        who = self.brain.role.words.get("who", "person")
        self.out.setdefault("scene_refusals", []).append({"t": round(time.time() - self.t0, 1), "tool": name,
                                                          "why": why})
        log.warning("[voice] arm     look refused as the scene (the arm stays in service): %s", why)
        r = Receipt(tool=name, args={k: str(v) for k, v in dict(args or {}).items()}, status="failed", stage="look",
                    data={"error": f"{SCENE_REFUSED}: {why}"[:300], "scene_refused": why},
                    say=(f"Not started: {why}. Nothing moved and the arm is fine. Tell the {who} what's wrong in a few "
                         f"words; ask them to move the item (or me) if that would help, then look again."))
        if not logged:
            self.brain.tb.log.append(r)
        return r

    def _need_bin(self) -> bool:
        """Does this job put things in a bin (a look with no bin can't be the arm's scene)?"""
        return str(getattr(self.brain.role, "deliver", "") or "") == "bin"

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
        """RehearsedSkills' stages, said short ("ready": a ready plan is used, nothing to practise)."""
        if self.ready is not None and what in ("rehearsing", "moving"):  # the session's own work needs the CPU
            self.ready.cancel(f"the session is {what}")
        self._say({"rehearsing": "Practising it first.", "moving": "Here goes."}.get(what, ""))

    def twin_table(self):
        """The twin's table now (TabletopMeas): the items standing on it where they stand (TwinEyes)."""
        items = []
        h = self.meas.table.height
        held = getattr(getattr(self.skills, "held", None), "item", None)
        in_bin = getattr(self.skills, "in_bin", None)
        for it in self.meas.items:
            try:
                p = self.robot.d.body(it.name).xpos
            except KeyError:
                continue
            # resting on the table upright or on its side (VO-21: a can that tipped over has its centre a radius
            # up, not half its height -- the drop-retry's "fell on the table" path must be seen in the twin)
            half = [it.dims[0], it.dims[1] / 2] if it.shape == "cylinder" else [d / 2 for d in it.dims[:3]]
            z = float(p[2]) - h
            if it.name == held or not min(half) - TWIN_ON_TABLE_TOL_M <= z <= max(half) + TWIN_ON_TABLE_TOL_M:
                continue  # in the hand, in the bin, on the floor: not on the table
            try:
                if callable(in_bin) and in_bin(it.name):
                    continue
            except Exception:  # noqa: BLE001
                pass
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
        t0 = time.time()
        try:
            f = self.capture() if self.capture is not None else None
            if f is not None:
                self.capture_secs = (self.capture_secs + [time.time() - t0])[-40:]
            return f
        except Exception:  # noqa: BLE001 -- a frame that can't be taken leaves the drop unchecked, never a crash
            log.exception("[voice] check   frame capture failed")
            return None

    def frame_wait_s(self, unmeasured: float = FRAME_WAIT_MAX_S) -> float:
        """How long to wait for the frame before the pick: FRAME_WAIT_X x this session's p95 capture time, within
        [FRAME_WAIT_MIN_S, FRAME_WAIT_MAX_S] (audit VO-23: a hung capture froze the robot 30 s per move and per
        drop check); `unmeasured` until MEASURED_MIN captures are in."""
        if len(self.capture_secs) < MEASURED_MIN:
            return unmeasured
        return min(max(FRAME_WAIT_X * float(p95(self.capture_secs)), FRAME_WAIT_MIN_S), FRAME_WAIT_MAX_S)

    def _wait_before(self, b, unmeasured: float = FRAME_WAIT_MAX_S) -> None:
        """Wait for the frame before the pick (derived wait); past it, go on without it: the drop is then
        'unchecked', and the reason says why."""
        w = self.frame_wait_s(unmeasured)
        if not b["done"].wait(w):
            self.frame_why = f"the camera took over {w:.0f} s for the frame before the pick"
            log.warning("[voice] check   no frame before the pick after %.0f s: going on, the drop stays unchecked", w)
            self.out.setdefault("slow_frames", []).append({"t": round(time.time() - self.t0, 1), "waited_s": round(w, 1)})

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
            self._wait_before(b, FRAME_WAIT_FIRST_S)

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
            watch = self._early_watch()  # ($ROPLAY_EARLY_LOOK, default off: the next look once the arm is out of view)
            try:
                r = discard(obj, *a, **k)
            finally:
                if watch is not None:
                    self.robot.view_watch = None
                    watch.close()
                    self.out.setdefault("early_look_watch", []).append(watch.summary())
            if r.status == "done" or (r.status == "failed" and r.stage == "release"):  # let go over the bin
                checked = self._checked(obj, r, spot, arm, ext)
                rec = (checked.data or {}).get("check", {})
                observe = getattr(sk, "observe_bin_drop", None)
                if callable(observe) and checked.ok and rec.get("where") == "bin":
                    x_mm, y_mm = rec.get("bin_x_mm"), rec.get("bin_y_mm")
                    if x_mm is not None and y_mm is not None:
                        observe(obj, (x_mm / 1000, y_mm / 1000))
                return checked
            return r

        sk.pick, sk.discard, sk.place = pick_, discard_, place_
        sk._check_wrapped = True
        self._prebuild_drop_check()

    def _prebuild_drop_check(self) -> None:
        """Build the DropCheck now, in the background (the first drop then doesn't wait for it). Best effort: the
        check builds it itself if this didn't (_drop_checker)."""
        if self._dc is not None or self._dc_thread is not None or self.capture is None:
            return

        def run():
            try:
                from roplay.perception.drop_check import DropCheck

                dc = DropCheck(self.robot.profile)
                if self._dc is None:
                    self._dc = dc
            except Exception:  # noqa: BLE001 -- built again at the first drop
                log.debug("drop check not prebuilt", exc_info=True)

        self._dc_thread = threading.Thread(target=run, daemon=True, name="dropcheck-build")
        self._dc_thread.start()

    def _drop_checker(self):
        """The DropCheck: the one built in the background (waited for), else built here."""
        th = self._dc_thread
        if self._dc is None and th is not None:
            th.join(60.0)
        if self._dc is None:
            from roplay.perception.drop_check import DropCheck

            self._dc = DropCheck(self.robot.profile)
        return self._dc

    def _grab_after(self):
        """The frame after the drop, bounded as the frame before the pick is (frame_wait_s; 12-11 profiling #20: up to
        3 x 60 s on a frozen capture, serial before "it's in" and the next item). With `capture_async` (a capture
        subprocess) it runs in a thread and past the wait the drop stays unchecked, said why; the twin's own camera
        renders right here (a GL context must stay in its thread)."""
        if not self.capture_async:
            return self._grab()
        b: Dict[str, Any] = {"frame": None, "done": threading.Event()}

        def run():
            try:
                b["frame"] = self._grab()
            finally:
                b["done"].set()

        threading.Thread(target=run, daemon=True, name="after-frame").start()
        w = self.frame_wait_s()
        if not b["done"].wait(w):
            self.frame_why = f"the camera took over {w:.0f} s for the frame after the drop"
            log.warning("[voice] check   no frame after the drop after %.0f s: the drop stays unchecked", w)
            self.out.setdefault("slow_frames", []).append({"t": round(time.time() - self.t0, 1), "waited_s": round(w, 1),
                                                           "after": True})
            return None
        return b["frame"]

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
            self._wait_before(b)
        before = b["frame"] if b is not None else None
        after = self._grab_after()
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
                self._drop_checker()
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
        from roplay.orchestrator.tools import ARTICLES

        w = word.strip()
        if w.lower() == CLEAR_WORD:  # clearing the table: any thing the hand could hold
            return CLEAR_PHRASE
        return w if w.lower().startswith(ARTICLES) else f"the {w}"  # (one article list: tools.ARTICLES, VO-16)

    def _look_for(self, word: str):
        """Look at the table for `word`. Returns None when the item was found and the look adopted,
        else the receipt to hand back (several could be it / nothing / the eyes failed: nothing moves)."""
        from roplay.runtime.g2.eyes_look import where_words
        from roplay.storage.schemas import Receipt

        who = self.brain.role.words.get("who", "person")
        clear = word == CLEAR_WORD
        phrase = self._phrase(word)
        self._paused_since_look = False  # a pause from here on makes this look suspect
        self._look_valid = False
        if word not in (CLEAR_WORD,):
            self.heard_words = [word] + [w for w in self.heard_words if w != word][:20]
        if hasattr(self.skills, "ready_plan"):
            self.skills.ready_plan = None  # (only a plan claimed by this look step may serve the pick after it)
        plan, early = None, {}
        if self.ready is not None and not clear:  # a ready look and a pick rehearsed on it, if still valid
            res, plan, early_r = self.ready.claim(word)
            early["ready"] = early_r
            if res is not None:
                with self._pre_lock:
                    self._pre = None  # (an early look for it is not needed)
        else:
            res = None
        pre_used = None
        ahead = None
        if res is None:
            self._say("Let me take a look.")
            ahead = self._next_ahead_start(word)  # (default off) the pick rehearsed on the last look while this one runs
            res, early_p = self._claim_prelook(word)
            early.update(early_p)
            if res is not None:
                pre_used = self._claimed_pre
        if res is None:
            res = self._eyes_look_now(phrase)
        rec = {"t": round(time.time() - self.t0, 1), "word": word, **res.to_dict(), **early}
        self.looks.append(rec)
        self.out["looks"] = self.looks
        if clear and res.kind in ("chosen", "ambiguous"):
            self._clear_pick(res, rec)  # any thing will do: the nearest
        self._hear_scene(res)  # S10: the words for what the eyes saw go to the ears (STT boost, barge items)
        self.scene_refused = None
        if res.kind == "chosen":
            self._closer_look(res, phrase, rec)
            why = self._adopt(res, word)
            if why is None:
                rec["adopted"] = True
                if plan is None and pre_used is not None:  # the pick rehearsed on this very look during the read-back
                    plan = self._claim_early(pre_used, word, res, rec)
                if plan is None and ahead is not None:  # rehearsed on the last look while this one ran
                    plan = self._next_ahead_claim(ahead, word, res, rec)
                elif ahead is not None:
                    ahead["stop"][0] = True
                self._ahead_prev = (res.chosen, getattr(self.skills, "look_meas", None), getattr(self.eyes, "kept", None))
                if plan is not None:  # the pick checks every input against the plan before it uses it
                    self.skills.ready_plan = plan
                log.info("[voice] eyes    %r is %s (%s): the session's table now%s", word, res.chosen, res.scene,
                         " (a ready look: its pick was rehearsed ahead)" if plan is not None else "")
                return None
            if ahead is not None:
                ahead["stop"][0] = True
            if self.scene_refused:  # the arm's check refused the look (S4): said as it is, the arm stays in service
                rec.update(kind="refused", why=why)
                r = self._scene_refused("look", {"place": "table", "for": word}, why, logged=True)
                return r.model_copy(update={"data": dict(r.data, look="refused", scene=res.scene, hits=res.hits)})
            res.kind, res.why = "error", why
            rec.update(kind="error", why=why)
        if ahead is not None:  # (no look to use it on: called off)
            ahead["stop"][0] = True
        eyes_say = getattr(res, "say", None)  # the eyes' own self-checks (S1-S3): what to tell the person
        if getattr(res, "no_table", False):
            say = (f"Not started: {eyes_say or 'I cannot see the table'} -- my eyes found no table in front of me. "
                   f"Tell the {who} in a few words; ask them whether I'm facing the table. Nothing moved.")
            log.warning("[voice] eyes    NO TABLE for %r: %s", word, eyes_say)
            return Receipt(tool="look", args={"place": "table", "for": word}, status="failed", stage="look", say=say,
                           data={"look": "no_table", "scene": None, "hits": [], "checks": res.checks})
        if res.kind == "ambiguous":
            oids = [h.get("oid") for h in res.hits if h.get("oid")]
            ww = [w for w in where_words(res.scene, oids) if w]
            how = f" ({', '.join(ww)})" if ww else ""
            say = (f"Not started: I can see {len(oids)} things that could be {phrase!r}{how}. Ask the {who} which one "
                   f"they mean -- never guess -- then fetch again with their words. Nothing moved.")
        elif res.kind == "none" and not clear and _far_hit(res.hits):
            cm = max(1, round(100 * float(_far_hit(res.hits).get("past_m") or 0.0)))
            say = (f"I looked: I can see {phrase!r} on the table, but it is about {cm} cm too far for me to reach. "
                   f"Tell the {who} and ask them to move it closer. Nothing moved.")
        elif res.kind == "none" and clear:
            self._clear_done()
            say = f"I looked: the table is clear, nothing left on it I can pick up. Tell the {who}. Nothing moved."
        elif res.kind == "none":
            say = f"I looked: I can't see {phrase!r} on the table. Tell the {who}. Nothing moved."
        else:
            say = (f"Not started: looking at the table failed ({res.why}). Tell the {who} you can't see the table "
                   f"right now. Nothing moved.")
        if eyes_say and res.kind in ("none", "ambiguous"):  # e.g. S1: things on the table left out by its outline
            say += f" My eyes also say: {eyes_say}"
        log.warning("[voice] eyes    %s for %r: %s%s", res.kind, word, res.why, f" (eyes: {eyes_say})" if eyes_say else "")
        return Receipt(tool="look", args={"place": "table", "for": word}, status="failed", stage="look", say=say,
                       data={"look": res.kind, "scene": res.scene, "hits": res.hits,
                             **({"checks": res.checks} if getattr(res, "checks", None) else {})})

    def _closer_look(self, res, phrase: str, rec: Dict[str, Any]) -> None:
        """The real arm, before adopting a look: when the chosen item's position spread is more than the grip can
        take, a second look at it (roplay.runtime.g2.closer_look: more depth frames, the head at the item with
        $ROPLAY_CLOSER_AIM=1); the item's refit goes into the look (`res.scene` becomes the merged scene beside the
        first). Bounded and timed; a short line is said when it runs past a look's usual time. The twin arm plans on
        the twin's own items (not the look's spreads): nothing to do there."""
        from roplay.runtime.g2 import closer_look as cl

        if not (self.real and cl.ENABLED and res.scene and res.chosen):
            return
        sk = self.skills
        gp = getattr(sk, "gp", None)
        model, profile = getattr(gp, "m", None), getattr(sk, "P", None)
        if model is None or profile is None:
            return
        arm = ((getattr(gp, "arms", None) or getattr(sk, "arms", None)) or ["right"])[0]
        look_s = float(p95(self.look_secs)) if len(self.look_secs) >= MEASURED_MIN else float(res.secs or 0) or 10.0
        with self._eyes_lock:
            try:
                rep = cl.take(self.eyes, res.scene, res.chosen, phrase, model, profile, arm=arm, look_s=look_s,
                              aim_ok=cl.AIM_REAL, say=self._say)
            except Exception as e:  # noqa: BLE001 -- the first look stands
                log.exception("[voice] eyes    closer look failed")
                rep = {"took": False, "why": f"{type(e).__name__}: {e}", "scene": res.scene}
        keep = {k: rep.get(k) for k in ("took", "why", "secs", "budget_s", "aim", "merge", "closer_scene", "need")}
        rec["closer"] = keep
        if rep.get("took"):
            self.out.setdefault("closer_looks", []).append({"t": round(time.time() - self.t0, 1), "item": res.chosen,
                                                            **keep})
        if rep.get("scene") and rep["scene"] != res.scene:
            rec["first_scene"] = res.scene
            res.scene = rep["scene"]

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

    def look_expect_s(self) -> Optional[float]:
        """How long a look should take at most, from this session's looks (SLOW_LOOK_X x p95), or None."""
        if len(self.look_secs) < MEASURED_MIN:
            return None
        return SLOW_LOOK_X * float(p95(self.look_secs))

    def _slow_look(self, phrase: str, expect: float, speak: bool) -> None:
        log.warning("[voice] eyes    slow: the look for %r is past %.0f s (%.0fx this session's p95)", phrase, expect,
                    SLOW_LOOK_X)
        self.out.setdefault("slow_looks", []).append({"t": round(time.time() - self.t0, 1), "phrase": phrase,
                                                      "past_s": round(expect, 1)})
        if speak:
            self._say(SLOW_LOOK_LINE)

    def _eyes_look_now(self, phrase: str, speak: bool = True, settle: bool = True):
        """One look by the eyes now (after the robot's last motion record, real), one at a time. A look past
        twice this session's usual says so once ("Still looking."; `speak` False: logged only -- the prelook).
        `settle` False: not waiting for the motion record to age (the early look P6: the arm is out of view and
        freshlook judges the frame by the motion gate's view-clear window)."""
        if self.ready is not None:
            self.ready.cancel("a look for the person")
        with self._eyes_lock:
            if self.real and settle:
                self._settle()
            t0 = time.time()
            expect = self.look_expect_s()
            slow = threading.Timer(expect, self._slow_look, (phrase, expect, speak)) if expect else None
            if slow is not None:
                slow.daemon = True
                slow.start()
            try:
                res = self.eyes.look(phrase)
                if getattr(res, "kind", "error") != "error" and getattr(res, "secs", 0):
                    self.look_secs = (self.look_secs + [float(res.secs)])[-40:]
                return res
            except Exception as e:  # noqa: BLE001 -- the eyes failing is a receipt, not a crash
                from roplay.runtime.g2.eyes_look import LookResult

                log.exception("[voice] eyes    look failed")
                return LookResult("error", phrase, why=f"{type(e).__name__}: {e}", secs=time.time() - t0)
            finally:
                if slow is not None:
                    slow.cancel()

    @staticmethod
    def _same_item(a: str, b: str) -> bool:
        from roplay.orchestrator.tools import strip_articles

        return bool(a) and strip_articles(a) == strip_articles(b)

    def readback_seen(self, words: List[str], cands: List[str]) -> Dict[str, Any]:
        """The read-back's look (roplay.orchestrator.readback.Seen per word): is each ordered word on the table,
        and if not, which nearest-sounding word in `cands` is. Eyes that can look for several words in one look
        (`find_words`: TwinEyes) answer all of them; otherwise the early look for the first item answers its
        word when it is back (the eyes on the Thor look for one phrase per look: a look per word would hold the
        eyes for seconds each, in front of the first pick). Never moves anything."""
        from roplay.orchestrator.readback import Seen, similar

        if self.eyes is None or self._closed:
            return {}
        fw = getattr(self.eyes, "find_words", None)
        if fw is None:
            pre = self._pre
            # (12-11 profiling #23) the early look takes 8-24 s on the Thor: 3 s here meant "did you mean the cup?"
            # never fired there. This runs in the read-back's check thread, so it waits for the look (the eyes' own
            # bound); how long the yes waits for it is ReadBack.seen_wait (readback_wait_s)
            cap = float(getattr(self.eyes, "timeout_s", 150.0)) + LOOK_GRACE_S
            if pre is None or not pre["done"].wait(cap) or pre["res"] is None:
                return {}
            w = next((x for x in words if self._same_item(pre["word"], x)), None)
            if w is None or pre["res"].kind == "error":
                return {}
            return {w: Seen(pre["res"].kind in ("chosen", "ambiguous"))}
        if self.brain.tb.world.holding is not None or getattr(self.skills, "activity", ""):
            return {}  # (a look now would be of a moving arm's table)
        from roplay.orchestrator.tools import CLEAR_WORD

        ws = [w for w in words if w != CLEAR_WORD]
        if not ws:
            return {}
        near = {w: similar(w, cands)[:6] for w in ws}
        phrases = list(dict.fromkeys([self._phrase(w) for w in ws] + [self._phrase(c) for v in near.values() for c in v]))
        with self._eyes_lock:
            hits = fw(phrases)  # phrase -> [oid, ...]
        ordered = {o for w in ws for o in hits.get(self._phrase(w), [])}
        out: Dict[str, Any] = {}
        for w in ws:
            if hits.get(self._phrase(w)):
                out[w] = Seen(True)
                continue
            sug = next((c for c in near[w] if hits.get(self._phrase(c)) and not set(hits[self._phrase(c)]) & ordered), None)
            out[w] = Seen(False, sug)
        self.out.setdefault("readback_looks", []).append(
            {"t": round(time.time() - self.t0, 1), "words": ws, "seen": {w: [v.seen, v.suggest] for w, v in out.items()}})
        return out

    def readback_wait_s(self) -> float:
        """How long the read-back's yes waits for its look of the ordered words (ReadBack.seen_wait; 12-11 profiling
        #23): while the early look the check reads is still running, until it should be back (2x this session's p95
        look time, else the eyes' own bound) -- the fetch's look step would wait for that same look anyway, so motion
        starts no later; else SEEN_WAIT_MIN_S (3 s, as before)."""
        pre = self._pre
        if pre is None or pre["done"].is_set() or getattr(self.eyes, "find_words", None) is not None:
            return SEEN_WAIT_MIN_S
        expect = self.look_expect_s()
        cap = float(getattr(self.eyes, "timeout_s", 150.0)) + LOOK_GRACE_S
        left = (expect if expect is not None else cap) - (time.time() - pre["t0"])
        return float(min(cap, max(SEEN_WAIT_MIN_S, left)))

    def prelook(self, word: str) -> bool:
        """Start the look for `word` now, in the background, while the person's turn is still being
        confirmed (BrainVoice: the brain's prefetched decision goes for this item). The fetch's look step
        uses it if it is still fresh (`_claim_prelook`; the rule: module doc), else looks again. Nothing
        is said or moved. False: not started (no eyes, the arm busy or out of service, a pause, holding
        something, a look already running or fresh for it)."""
        word = (word or "").strip()
        self.ready_hold("the person is naming an item")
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
            pre["res"] = self._eyes_look_now(self._phrase(pre["word"]), speak=False)
            r = pre["res"]
            log.info("[voice] eyes    early look for %r: %s in %.1f s", pre["word"], r.kind, r.secs)
        finally:
            pre["done"].set()
        self._rehearse_early("the early look is back")

    # -- the next look once the arm has left the head camera's view (P6, $ROPLAY_EARLY_LOOK; early_look.py) -------
    def _early_next_word(self) -> Optional[str]:
        """The order's next item after the one being dropped now (the queue's own choice), or None."""
        from roplay.orchestrator.tools import PICK_CAP

        tb = self.brain.tb
        if not self.queue or tb.world.order.served:
            return None
        now = tb._menu_word(self._want or "") or self._want
        return next((m for m in tb._missing() if m != now and tb.failed_picks.get(m, 0) < PICK_CAP
                     and m not in self._skip), None)

    def _early_watch(self):
        """A ViewWatch on the real arm for this drop (None: off, no next item, no look views, no robot model)."""
        from roplay.runtime.g2 import early_look

        if not early_look.enabled() or not self.real or self.eyes is None or self._closed or self.down:
            return None
        word = self._early_next_word()
        model, gate = getattr(self.robot, "m", None), getattr(self.robot, "gate", None)
        views = early_look.views_of(self.meas)
        if word is None or word == CLEAR_WORD or model is None or gate is None or not views \
                or not hasattr(self.robot, "view_watch"):
            return None
        sk = self.skills
        names = list(sk.P.joints)
        joints = dict(zip(names, self.robot.joint_positions(names), strict=True))

        def active() -> bool:  # the drop's rise and retreat, the hand empty
            act = str(getattr(sk, "activity", "") or "")
            return getattr(sk, "held", None) is None and act.split(":")[:2] in (["discard", "rise"], ["discard", "retreat"])

        w = early_look.ViewWatch(model, views, joints, gate, active, lambda: self._early_look_start(word),
                                 log=lambda m: log.warning("[voice] eyes    %s", m),
                                 lag_ticks=early_look.lag_ticks_for(sk.P))
        self.robot.view_watch = w
        return w

    def _early_look_start(self, word: str) -> bool:
        """The arm just left the head camera's view on its way back (ViewWatch, on the motion thread): the look for
        the order's next item starts now, in the background, as a prelook the look step claims (`_claim_prelook`:
        the same rules, freshlook by the view-clear window). Never blocks the tick."""
        with self._pre_lock:
            if self._pre is not None or self._eyes_lock.locked() or self._closed:
                return False
            pre = {"word": word, "t0": time.time(), "moves": self._moves, "paused": False, "res": None,
                   "done": threading.Event(), "p6": True}
            self._pre = pre
        self.out.setdefault("early_look_p6", []).append({"t": round(time.time() - self.t0, 1), "word": word})
        log.info("[voice] eyes    the arm is out of the camera's view: the look for %r starts now", word)

        def run():
            try:
                pre["res"] = self._eyes_look_now(self._phrase(word), speak=False, settle=False)
            finally:
                pre["done"].set()

        threading.Thread(target=run, daemon=True, name="prelook").start()
        return True

    def _claim_prelook(self, word: str):
        """(LookResult, record fields) of the early look, if the look step may use it for `word` now --
        the freshness rule (module doc) -- else (None, record fields): look again."""
        with self._pre_lock:
            pre, self._pre = self._pre, None
        self._claimed_pre = None
        if pre is None:
            return None, {}
        age = time.time() - pre["t0"]  # the frame was captured after the look began: at most this old
        why = ("it was for another item" if not self._same_item(pre["word"], word) else
               "something moved since it began" if pre["moves"] != self._moves else
               "the system was paused since it began" if pre["paused"] else
               f"it began {age:.1f} s ago (over {PRELOOK_MAX_AGE_S:.0f} s)" if age > PRELOOK_MAX_AGE_S else None)
        rec: Dict[str, Any] = {"early": {"for": pre["word"], "age_at_claim_s": round(age, 2)}}
        if why is None:
            # still looking: its result comes sooner than a new look's would (and it holds the eyes anyway). Past
            # twice this session's usual look the person hears "Still looking." (VO-14: before, up to 160 s of
            # silence); the eyes' own timeout (+ LOOK_GRACE_S) is the cap
            cap = float(getattr(self.eyes, "timeout_s", 150.0)) + LOOK_GRACE_S
            expect = self.look_expect_s()
            t_w = time.time()
            if expect is not None and expect - age < cap and not pre["done"].wait(max(0.0, expect - age)):
                self._slow_look(pre["word"], expect, speak=True)
            if not pre["done"].wait(max(0.0, cap - (time.time() - t_w))):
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
        self._claimed_pre = pre
        rec["early"]["waited_s"] = round(time.time() - pre["t0"] - age, 2)
        self.out.setdefault("early_looks", []).append(dict(rec["early"], t=round(time.time() - self.t0, 1)))
        log.info("[voice] eyes    using the early look for %r (began %.1f s before the look step, waited %.1f s)",
                 pre["word"], age, rec["early"]["waited_s"])
        return pre["res"], rec

    # -- the next item rehearsed while its own look runs (NEXT_AHEAD_ENV; cycle time 12-21) ------------------------
    def _next_ahead_start(self, word: str) -> Optional[Dict[str, Any]]:
        """Start the twin rehearsal of `word`'s pick on the last adopted look, in the background, while the fresh look
        for it runs: that look's item named by `word` (exactly one, by its kind; the item that look was taken for --
        picked since -- left out), from the robot's joints now, the bin as the session has it now. Twin only: nothing
        moves or is said. The look step claims it (`_next_ahead_claim`) and the pick uses it only through
        ready_plans.mismatch against the fresh look; otherwise the pick rehearses as before. None: not started."""
        prev = self._ahead_prev
        sk = self.skills
        if not next_ahead_on() or prev is None or not hasattr(sk, "plan_ahead") or getattr(self, "ready", None) is not None \
                or word == CLEAR_WORD or self.down or self.brain.tb.world.holding is not None or getattr(sk, "activity", ""):
            return None
        prev_oid, look, kept = (tuple(prev) + (None,))[:3]
        if look is None or not hasattr(look, "items"):
            return None
        find = getattr(self.eyes, "find_kept", None)
        if find is not None and kept is not None:  # the eyes name the words on the last look's own frame (TwinEyes)
            try:
                with self._eyes_lock:
                    oids = set(find([self._phrase(word)], kept).get(self._phrase(word)) or [])
            except Exception:  # noqa: BLE001 -- ahead work is a bonus
                log.exception("[voice] arm     next-ahead: naming the words on the last look failed")
                return None
            cands = [it for it in look.items if it.name != prev_oid and it.name in oids]
        else:  # (eyes that name one phrase per look: by the kind the look gave each thing)
            cands = [it for it in look.items if it.name != prev_oid
                     and self._same_item(word, str(it.kind).replace("_", " "))]
        if len(cands) != 1:
            log.info("[voice] arm     no next-ahead rehearsal for %r: %d things it could be on the last look",
                     word, len(cands))
            return None
        from roplay.perception.eyes.physics import named_as

        oid = cands[0].name
        items = [named_as(it, self._phrase(word)) if it.name == oid else it for it in look.items if it.name != prev_oid]
        meas = look.model_copy(update={"items": items})
        ap = {"word": word, "oid": oid, "meas": meas, "moves": self._moves, "t0": time.time(), "done": threading.Event(),
              "plan": None, "error": None, "secs": None, "stop": [False]}

        def run():
            from roplay.runtime.g2.ready_plans import (MOVED_TOL_M, ReadyCancelled, ReadyPlan, _item_half,
                                                       fingerprint, path_geoms, run_cancellable)
            from roplay.sim.rehearse import memo_on

            t0 = time.perf_counter()
            try:
                if hasattr(sk, "head_settled"):
                    sk.head_settled()
                names = list(sk.P.joints)
                joints = dict(zip(names, self.robot.joint_positions(names), strict=True))
                tb = self.brain.tb
                w = tb._menu_word(word) or word
                rest = list(tb._missing()) if tb.world.order.items else []
                if w in rest:
                    rest.remove(w)
                fp = fingerprint(sk)
                inp, result = run_cancellable(
                    lambda: sk.plan_ahead(meas, oid, joints, memo={} if memo_on() else None, ready=bool(rest)), ap["stop"])
                # the path and what counts as near it, as the ready-plan loop works them out (ReadyPlanner._plan)
                out = result[0] or {}
                path, step = path_geoms(out.get("traj"), getattr(self.robot, "m", None)) if out.get("ok") else (None, 0.0)
                it = next(i for i in meas.items if i.name == oid)
                gap = float((out.get("gap") or {}).get("gap_m") or 0.0)
                ap["plan"] = ReadyPlan(word=word, phrase=self._phrase(word), oid=oid, look_id="next_ahead",
                                       look_t=ap["t0"], scene_path="", meas=meas, inputs=inp, result=result, fp=fp,
                                       rehearse_s=time.perf_counter() - t0, path=path,
                                       near_m=gap + _item_half(it) + MOVED_TOL_M + step)
            except ReadyCancelled:
                ap["error"] = "called off"
            except Exception as e:  # noqa: BLE001 -- ahead work is a bonus: the pick rehearses as before
                log.exception("[voice] arm     next-ahead rehearsal failed")
                ap["error"] = f"{type(e).__name__}: {e}"[:200]
            finally:
                ap["secs"] = round(time.perf_counter() - t0, 2)
                ap["done"].set()

        log.info("[voice] arm     next-ahead rehearsal of %r (%s) on the last look, while its look runs", word, oid)
        threading.Thread(target=run, daemon=True, name="next-ahead").start()
        return ap

    @staticmethod
    def _same_thing(ap: Dict[str, Any], res) -> Optional[str]:
        """Why the thing the fresh look `res` chose is not the one the next-ahead rehearsal was for (None: it is): the
        eyes renumber the things in every look, so by where it stands -- within the eyes' measured repeat
        (ready_plans.MOVED_TOL_M) of the rehearsed one. The pick's ready-plan check then holds every input to it."""
        from roplay.runtime.g2.ready_plans import MOVED_TOL_M
        from roplay.sim.tabletop import load

        try:
            now = next(i for i in load(res.scene).items if i.name == res.chosen)
        except Exception:  # noqa: BLE001 -- no scene / not an item of it: not the same thing as far as we know
            return f"this look chose {res.chosen}, not an item of its scene"
        was = next(i for i in ap["meas"].items if i.name == ap["oid"])
        d = math.hypot(now.x - was.x, now.y - was.y)
        if d > MOVED_TOL_M:
            return f"it was for {ap['oid']}, this look chose {res.chosen} {d * 1e3:.1f} mm from it"
        return None

    def _next_ahead_claim(self, ap: Dict[str, Any], word: str, res, rec: Dict[str, Any]):
        """The look step, the fresh look just adopted: the next-ahead rehearsal as plans for the pick ([ReadyPlan]) when
        it was for the item this look chose and nothing moved since it began (still running: waited for, as an early
        rehearsal is), else None and it is called off. The pick then holds it to ready_plans.mismatch."""
        why = ("it was for another item" if not self._same_item(ap["word"], word) else
               self._same_thing(ap, res) or ("something moved since it began" if ap["moves"] != self._moves else None))
        t_w = time.time()
        if why is None and not ap["done"].is_set():
            t_end = t_w + EARLY_WAIT_S
            while not ap["done"].wait(0.05) and time.time() < t_end:
                if self._closed or self.brain.cancel.is_set():
                    break
            why = ("the session is ending" if self._closed else "the person spoke" if self.brain.cancel.is_set() else
                   "it did not finish" if not ap["done"].is_set() else None)
        plan = ap["plan"]
        if why is None and plan is None:
            why = f"it failed ({ap['error'] or 'no result'})"
        if why is None and not plan.ok:
            why = "its rehearsal didn't pass (rehearsing it again)"
        if why is not None:
            ap["stop"][0] = True  # (called off if still running: the pick's own rehearsal needs the CPU)
        out = {"t": round(time.time() - self.t0, 1), "word": word, "item": ap["oid"], "handed": why is None,
               "began_s_before": round(t_w - ap["t0"], 2), "waited_s": round(time.time() - t_w, 2),
               "rehearse_s": round(plan.rehearse_s, 2) if plan is not None else None}
        if why is not None:
            out["why_not"] = why
        rec["next_ahead"] = out
        self.out.setdefault("next_ahead", []).append(out)
        log.info("[voice] arm     next-ahead rehearsal of %r %s", word,
                 "handed to the pick: it checks every input" if why is None else f"not used: {why}")
        return [plan] if why is None else None

    # -- the pick rehearsed while the read-back is said and answered (module doc) -----------------------------------
    def early_running(self) -> bool:
        """An early rehearsal is running now (the twin, in the background)."""
        ep = getattr(self, "_early", None)
        return ep is not None and not ep["done"].is_set()

    def _rehearse_early(self, trigger: str) -> bool:
        """Start the twin rehearsal of the pick on the early look, in the background, when the look is back (chosen:
        one thing named), a read-back waits whose first item is the look's, and nothing moved, holds or pauses. Called
        when the early look is back, when an order was written (its read-back asked) and when an early rehearsal
        ends (a newer read-back may want one). Nothing is said or moved. True: started."""
        if not early_rehearse_on() or not hasattr(self.skills, "plan_ahead") or getattr(self, "ready", None) is not None:
            return False  # (ready plans on: the background loop rehearses every item already)
        rb = getattr(self.brain.tb, "readback", None)
        p = getattr(rb, "pending", None)
        if p is not None:  # the read-back waits for its answer
            ask_n, items, asked = p.n, list(p.items), p.asked
        elif rb is not None and rb.confirmed_n is not None and rb.confirmed:
            # already said yes to, but the look came back after the yes (a look slower than the read-back and its
            # answer: the Thor's): the pick's look step hasn't claimed it yet -- the rehearsal still starts sooner
            ask_n, items, asked = rb.confirmed_n, list(rb.confirmed), "order"
        else:
            return False
        with self._pre_lock:
            pre = self._pre
        if pre is None or not pre["done"].is_set():
            return False
        res = pre["res"]
        if res is None or res.kind != "chosen" or not res.chosen or not res.scene:
            return False
        why = ("the read-back asks about an unseen word" if asked != "order" else
               "the read-back's first item isn't the early look's" if not (items and self._same_item(items[0], pre["word"])) else
               "the session is ending" if self._closed else
               "the arm is out of service" if self.down else
               "holding something" if self.brain.tb.world.holding is not None else
               "the arm is moving" if getattr(self.skills, "activity", "") else
               "the system is paused" if self.reflex.paused_at is not None or pre["paused"] else
               "something moved since the early look" if pre["moves"] != self._moves else None)
        with self._early_lock:
            cur = self._early
            if why is None and cur is not None and cur["pre"] is pre and cur["ask_n"] == ask_n:
                return False  # (one for this look and this read-back already)
            if why is None and cur is not None and not cur["done"].is_set():
                why = "one is running (the next starts when it ends)"
            if why is not None:
                log.info("[voice] arm     no early rehearsal for %r (%s): %s", pre["word"], trigger, why)
                return False
            ep = {"pre": pre, "word": pre["word"], "oid": res.chosen, "res": res, "scene": res.scene,
                  "moves": self._moves, "ask_n": ask_n, "items": items, "paused": False, "t0": time.time(),
                  "done": threading.Event(), "plan": None, "error": None, "secs": None}
            pre["early"] = ep
            self._early = ep
        log.info("[voice] arm     early rehearsal of %r (%s) on the early look, while the read-back waits (%s)",
                 pre["word"], res.chosen, trigger)
        threading.Thread(target=self._run_early, args=(ep,), daemon=True, name="early-rehearsal").start()
        return True

    def _run_early(self, ep: Dict[str, Any]) -> None:
        """The early rehearsal (twin only): the very rehearsal the pick would run on the early look from the joints now
        (RehearsedSkills.plan_ahead), kept as a plan (ready_plans.ReadyPlan) for the look step to claim."""
        from roplay.runtime.g2.ready_plans import ReadyPlan, fingerprint
        from roplay.sim.rehearse import memo_on
        from roplay.sim.tabletop import load

        t0 = time.perf_counter()
        try:
            sk, res = self.skills, ep["res"]
            if self.real:
                from roplay.runtime.g2.freshlook import check_look

                v = check_look(res.scene)
                if not v["ok"]:
                    ep["error"] = f"the look isn't fresh: {v['why']}"
                    return
            meas = load(res.scene)
            if not any(i.name == ep["oid"] for i in meas.items):
                ep["error"] = f"{ep['oid']} isn't an item of the look"
                return
            if hasattr(sk, "head_settled"):
                sk.head_settled()  # (the look's head turning back: the joints the pick would start from come after it)
            names = list(sk.P.joints)
            joints = dict(zip(names, self.robot.joint_positions(names), strict=True))
            tb = self.brain.tb
            word = tb._menu_word(ep["word"]) or ep["word"]
            rest = list(tb._missing()) if tb.world.order.items else []
            if word in rest:
                rest.remove(word)  # (as the fetch sets then_ready: more of the order after this one)
            fp = fingerprint(sk)
            t1 = time.perf_counter()
            inp, result = sk.plan_ahead(meas, ep["oid"], joints, memo={} if memo_on() else None, ready=bool(rest))
            secs = time.perf_counter() - t1
            ep["plan"] = ReadyPlan(word=ep["word"], phrase=self._phrase(ep["word"]), oid=ep["oid"],
                                   look_id=os.path.basename(os.path.dirname(res.scene)), look_t=ep["pre"]["t0"],
                                   scene_path=res.scene, meas=meas, inputs=inp, result=result, fp=fp, rehearse_s=secs)
            log.info("[voice] arm     early rehearsal of %r (%s): %s in %.1f s", ep["word"], ep["oid"],
                     "passed" if ep["plan"].ok else f"refused ({str((result[0] or {}).get('why'))[:120]})", secs)
        except Exception as e:  # noqa: BLE001 -- early work is a bonus: the pick rehearses as before
            log.exception("[voice] arm     early rehearsal failed")
            ep["error"] = f"{type(e).__name__}: {e}"[:200]
        finally:
            ep["secs"] = round(time.perf_counter() - t0, 2)
            ep["done"].set()
        self._rehearse_early("the last early rehearsal ended")  # (a newer read-back may want one)

    def _early_why_not(self, ep: Dict[str, Any], word: str, res) -> Optional[str]:
        """Why the early rehearsal `ep` may not serve the pick of `word` on the look `res` just adopted (None: it may;
        the pick then checks every input against it, ready_plans.mismatch)."""
        rb = getattr(self.brain.tb, "readback", None)
        return ("it was for another item" if not self._same_item(ep["word"], word) else
                "it was made on another look" if ep["res"] is not res else
                "the look changed after it (a closer look)" if res.scene != ep["scene"] else
                f"it was for {ep['oid']}" if res.chosen != ep["oid"] else
                "something moved since it began" if ep["moves"] != self._moves else
                "the system was paused since it began" if ep["paused"] else
                "no read-back" if rb is None else
                "the yes wasn't to the read-back it was made for (a no, a correction or a new order since)"
                if rb.confirmed_n != ep["ask_n"] else
                "the order's words changed" if list(rb.confirmed) != ep["items"] else None)

    def _claim_early(self, pre: Dict[str, Any], word: str, res, rec: Dict[str, Any]):
        """The look step, the early look just adopted: the early rehearsal made on it, as plans for the pick
        ([ReadyPlan]), if it may serve this pick (`_early_why_not`; still running: waited for), else None (the pick
        rehearses as before). Judged once."""
        ep = pre.get("early")
        if ep is None:
            return None
        with self._early_lock:
            if self._early is ep:
                self._early = None
        why = self._early_why_not(ep, word, res)
        t_w = time.time()
        if why is None and not ep["done"].is_set():  # still rehearsing this very pick: sooner than a new one
            self._say("Practising it first.")
            t_end = t_w + EARLY_WAIT_S
            while not ep["done"].wait(0.05) and time.time() < t_end:
                if self._closed or self.brain.cancel.is_set():
                    break
            why = ("the session is ending" if self._closed else
                   "the person spoke" if self.brain.cancel.is_set() else
                   "it did not finish" if not ep["done"].is_set() else self._early_why_not(ep, word, res))
        plan = ep["plan"]
        if why is None and plan is None:
            why = f"it failed ({ep['error'] or 'no result'})"
        if why is None and not plan.ok:
            why = "its rehearsal didn't pass (rehearsing it again)"
        out = {"t": round(time.time() - self.t0, 1), "word": word, "item": ep["oid"], "used": why is None,
               "began_s_before": round(t_w - ep["t0"], 2), "waited_s": round(time.time() - t_w, 2),
               "rehearse_s": round(plan.rehearse_s, 2) if plan is not None else None}
        if why is not None:
            out["why_not"] = why
        rec["early_rehearsal"] = out
        self.out.setdefault("early_rehearsals", []).append(out)
        log.info("[voice] arm     early rehearsal of %r %s", word,
                 f"handed to the pick (began {out['began_s_before']:.1f} s before the look step, waited "
                 f"{out['waited_s']:.1f} s): it checks every input" if why is None else f"not used: {why}")
        return [plan] if why is None else None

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
            scene = to_scene(binned(meas) if binned is not None else meas)
            refused = self._set_scene(scene, res.scene)
            if refused:
                return refused
            sk = self.skills
            gp = sk.gp
            from roplay.motion.stance import GrabPlanner

            sk.gp = GrabPlanner(sk.P, self.robot.m, allow_base=gp.allow_base, allow_torso=gp.allow_torso, arms=gp.arms)
            sk.gp.prior = getattr(gp, "prior", None)
            sk.gp.stop_obstacles = getattr(gp, "stop_obstacles", None)  # (the base's obstacle stop, as before the look)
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

    def _set_scene(self, scene, scene_path: str) -> Optional[str]:
        """The real arm's mirror around a look -- after RealG2.check_scene (S4, audit RT-50) says it may be: the
        look's frame time and whether this job needs a bin go with it. A refusal leaves the arm in service and
        the mirror on its last good look; returns the speakable reason (self.scene_refused set), else None."""
        self.scene_refused = None
        check = getattr(self.robot, "check_scene", None)
        if not callable(check):  # (a robot without the check: the mirror as before)
            self.robot.set_scene(scene)
            return None
        from roplay.runtime.g2.freshlook import capture_time

        taken_at, need_bin = capture_time(scene_path), self._need_bin()
        try:
            rep = check(scene, taken_at=taken_at, need_bin=need_bin)
        except Exception as e:  # noqa: BLE001 -- a check that can't run refuses (fail closed), the arm stays up
            rep = {"ok": False, "why": f"I couldn't check the look ({type(e).__name__})", "problems": [str(e)]}
        self.out.setdefault("scene_checks", []).append({
            "t": round(time.time() - self.t0, 1), "scene": scene_path, "ok": bool(rep.get("ok")),
            "why": rep.get("why"), "problems": rep.get("problems"), "warnings": rep.get("warnings"),
            "bin_absent": rep.get("bin_absent")})
        for w in rep.get("warnings") or ():
            log.warning("[voice] arm     scene check warning: %s", w)
        why = None if rep.get("ok") else str(rep.get("why") or "the look didn't pass the arm's checks")
        if why is None:
            try:
                self.robot.set_scene(scene, taken_at=taken_at, need_bin=need_bin)
            except Exception as e:  # noqa: BLE001 -- SceneRejected (set_scene checks again): a refusal, not a crash
                if SCENE_REFUSED not in {c.__name__ for c in type(e).__mro__}:
                    raise
                why = str(e) or "the look didn't pass the arm's checks"
        if why is not None:
            self.scene_refused = why
            log.warning("[voice] arm     look not adopted (the arm stays in service): %s", why)
        return why

    def _settle(self, max_s: float = SETTLE_MAX_S) -> None:
        """Before a look: the robot's last motion record (its margin and a gripper's 'until' are in it already:
        motion_gate.last_motion_time) is in the past, so the frame the eyes grab counts as after it (freshlook:
        `lm >= look time` is stale). At most `max_s`; past it the look goes ahead and freshlook judges it --
        logged, not silent (audit VO-15 / RT-59)."""
        try:
            from roplay.runtime.g2 import motion_gate

            t_end = time.time() + max_s
            while (lm := motion_gate.last_motion_time()) is not None and lm + SETTLE_POLL_S >= time.time() < t_end \
                    and not self._closed:
                time.sleep(SETTLE_POLL_S)
            if lm is not None and lm + SETTLE_POLL_S >= time.time():
                log.warning("[voice] eyes    the robot's motion record is still fresh after %.0f s: looking anyway "
                            "(freshlook decides)", max_s)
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
        skipped: List[Tuple[str, str]] = []  # (the item's words, why it didn't go in) -- skipped, the queue went on
        r = self._fetch_one(args)
        if not self.queue:
            return r
        why_stop = None
        for _ in range(QUEUE_MAX - 1):
            if r.status == "done":
                done.append(self._said_word(args))
            elif self._skippable(r):
                # robot policy (not the persona's): the fetch already looked again and tried once more
                # (tools._pick_again); that item is skipped -- said plainly -- and the order goes on
                skipped.append((self._said_word(args), r.say))
                self._skip.add(tb._menu_word(str(args.get("item", ""))) or str(args.get("item", "")))
            else:
                break
            nxt = self._next_queued()
            if nxt is None:
                break
            why_stop = self._queue_stop()
            if why_stop:
                break
            if r.status == "done":
                self._say(f"{done[-1][0].upper()}{done[-1][1:]} is in.")  # one line per item that went in
            else:
                self._say(f"I couldn't get {skipped[-1][0]}; going on with the next one.")
            self._quiet = True
            args = {"item": nxt}
            try:
                r = self._fetch_one(args)
            finally:
                self._quiet = False
        else:
            if r.status == "done":
                done.append(self._said_word(args))
        self._skip.clear()
        if len(done) + len(skipped) <= 1 and not why_stop:
            return r  # one item (in, or not): its own receipt says how it went
        self.out.setdefault("queues", []).append({"t": round(time.time() - self.t0, 1), "done": done,
                                                  "skipped": [w for w, _ in skipped], "last": r.status,
                                                  "stopped": why_stop,
                                                  "stopped_by": getattr(self.brain.cancel, "why", None)
                                                  if why_stop == "the person spoke" else None})
        went = f"In the bin, each one checked: {', '.join(done)}." if done else ""
        missed = " ".join(f"Couldn't get {w}: {why}" for w, why in skipped)
        if why_stop:
            say = f"{went} {missed} Stopped before the next item ({why_stop}); still to do: {tb.todo()}."
        elif r.status == "done" or (skipped and r.say == skipped[-1][1]):
            say = f"{went} {missed}"
        else:
            say = f"{went} {missed} Then: {r.say}"
        status = r.status if not skipped or r.status != "done" else "failed"  # (not all of it went in: not "done")
        return r.model_copy(update={"say": " ".join(say.split()), "status": status,
                                    "data": dict(r.data or {}, queue_done=done, queue_skipped=[w for w, _ in skipped],
                                                 queue_stopped=why_stop)})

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
                self.not_now, self._not_now_gate = None, False
                r = self._guarded("fetch", args)
                if not (self.not_now and r.status == "failed"):
                    break
                word = tb._menu_word(self._want or "")
                if word and tb.failed_picks.get(word):  # it didn't try (either time): not a failed pick
                    tb.failed_picks[word] -= 1
                    if not tb.failed_picks[word]:
                        del tb.failed_picks[word]
                if attempt or self._not_now_gate or self._closed:  # (a closed gate: another look doesn't open it)
                    break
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
            self._wait_before(b)
        gate = None if self._closed else self._gate_ok()
        why = "the session is ending" if self._closed else gate or self._look_ok()
        if why:
            self.not_now, self._not_now_gate = why, gate is not None
            log.warning("[voice] arm     not moving after the rehearsal: %s", why)
        return why

    def _gate_ok(self) -> Optional[str]:
        """Why the real arm may not move now as far as the motion gate goes (None: open). A system PAUSE
        is waited out by the caller; anything else (no START yet, a STOP, a lost heartbeat) is a no."""
        gate = getattr(self.robot, "gate", None) if self.real else None
        st = gate.state() if gate is not None else None
        if st is None or st[0] == "pause":
            return None
        if st[0] == "start":
            return "the robot is waiting for START: the operator presses START on the console"
        return f"motion is stopped ({st[1]}): the operator has to RESET on the console, then START"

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

    def _recover_home(self, why: str, kinds: set) -> Tuple[bool, Optional[str]]:
        """After an error the arm may come back from on its own: the way home rehearsed in a twin of the robot as it
        is now, then run (retreat up, then home). (home, why not): not when `_no_recover` says so (an item in the
        hand, the robot not healthy, a refusal) or the way home didn't rehearse cleanly (then held for the operator)."""
        if hasattr(self.robot, "set_tube"):
            self.robot.set_tube(None)
        if (block := self._no_recover(kinds, why)):
            self.out.update(held_for_operator=True, no_recover=block)
            log.error("[voice] arm     error (%s): not moving on its own (%s)", why, block)
            return False, block
        from roplay.runtime.g2.pick_place import rehearse_recover_now
        from roplay.sim.rehearse import recover

        names = list(self.robot.profile.joints)
        now_scene = self.skills._scene_now() if hasattr(self.skills, "_scene_now") else self.meas
        rr = rehearse_recover_now(now_scene, dict(zip(names, self.robot.joint_positions(names), strict=True)),
                                  self.home, arms=list(getattr(self.skills, "arm_names", ["right"])))
        self.out["recover_rehearsal"] = rr
        if not rr.get("ok"):
            block = f"the way home didn't rehearse: {rr.get('why')}"
            self.out.update(held_for_operator=True, no_recover=block)
            log.error("[voice] arm     error (%s): the way home didn't rehearse cleanly; holding", why)
            return False, block
        log.error("[voice] arm     error (%s): retreating up, then home (rehearsed)", why)
        recover(self.robot, self.skills, self.home, self.out)
        return True, None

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
            names = self._arm_joints()
            return max((abs(v - self.home[j]) for j, v in zip(names, self.robot.joint_positions(names))), default=0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def _arm_joints(self) -> List[str]:
        """The arm joints of the session's start pose, by the robot profile's arms (VO-28: not by a name
        pattern); the old '_arm_' pattern only when the profile has no arms."""
        home = self.home or {}
        try:
            arms = [j for a in self.robot.profile.arms.values() for j in a.joints]
        except Exception:  # noqa: BLE001
            arms = []
        return [j for j in arms if j in home] or [j for j in home if "_arm_" in j]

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
        ready = getattr(self, "ready", None)  # (a session built without __init__, as the tests do: no ready plans)
        if ready is not None:  # the background loop first: nothing of it may run beside the way home
            ready.stop()
            self.out["ready_plans"] = dict(self.out.get("ready_plans") or {}, **ready.summary())
        pre = getattr(self, "gesture_pre", None)
        if pre is not None:  # no gesture rehearsal after the session (roplay.voice.table_gestures)
            pre.stop()
            self.out["gestures_prerehearsed"] = pre.done
        rg = getattr(self, "gestures", None)
        if rg is not None and isinstance(getattr(rg, "log", None), list):
            self.out["gesture_requests"] = rg.log
        if getattr(self, "sight", None) is not None:
            self.sight.stop()  # no sight turn after the session (roplay.voice.sight_live)
        eyes = getattr(self, "eyes", None)
        if eyes is not None and hasattr(eyes, "cancel"):
            eyes.cancel()  # a look in flight ends now: nothing may start after the session
        self.reflex.trip("the session is over")
        from roplay.voice.brain_link import set_cancel

        set_cancel(self.brain.cancel, "the session is over")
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
               "closed": self._closed, "models": getattr(self, "models", None),
               "readback": list(getattr(getattr(getattr(self.brain, "tb", None), "readback", None), "log", None) or [])}
        if getattr(self, "ready", None) is not None:
            try:
                rec["ready_plans"] = self.ready.summary()
            except Exception as e:  # noqa: BLE001 -- a record, never a reason to fail
                rec["ready_plans"] = {"error": f"{type(e).__name__}: {e}"}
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
        from roplay.runtime.g2.pick_log import write_pick_log

        try:
            scene = meas.model_dump()
        except Exception:  # noqa: BLE001
            scene = None
        reh = {k: rec.get(k) for k in ("ok", "why", "hits", "summary", "grip", "drop", "violations", "arms", "torso", "timing",
                                       "search", "grip_geom")}
        clr = out.get("clearance")
        if isinstance(clr, dict):
            reh["clearance"] = {"violations": list(clr.get("violations") or [])[:20]}
        if "keepout" in out:
            reh["keepout"] = out["keepout"]
        if out.get("traj"):
            reh["traj"] = out["traj"]
        sf = self.scene_path
        log = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "a4_pick", "item": item, "label": self.labels.get(item),
               "session": self._log_path.name if self._log_path is not None else None,
               "scene_file": str(Path(sf).resolve()) if sf else None, "scene": scene, "rehearsal": reh, "real": None}
        p = write_pick_log(DATA / "a4" / "picks", log)
        self._pick = (item, p, log)

    def pick_real(self, tool: str, item: str, r) -> None:
        """After the real pick / drop that followed a rehearsal (RehearsedSkills.on_real): its outcome into that pick's
        log (`real`: ok, verdict, why, stage; the drop under real.drop)."""
        cur = getattr(self, "_pick", None)
        if cur is None or cur[0] != item:
            return
        from roplay.runtime.g2.pick_log import write_pick_record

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
        write_pick_record(p, log)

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


def library_words() -> List[str]:
    """Each object library category's first name ("can", "cup", "cube", ...): the words a person most likely uses
    for things on a table before any look named them."""
    try:
        from roplay.library import load_objects

        return [c.names[0].lower() for c in load_objects().categories.values() if c.names]
    except Exception:  # noqa: BLE001 -- words are a bonus
        log.debug("no object library words", exc_info=True)
        return []


def _scene_items(path: str):
    from roplay.sim.tabletop import load

    return load(path).items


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
