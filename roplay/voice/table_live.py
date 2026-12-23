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
import math  # noqa: F401
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# the next item of an order rehearsed while its own fresh look runs (`_next_ahead_start`; cycle-time cut P3, 12-21): on
# the last adopted look (the item just binned left out, the one the person names given the physics the eyes give a
# named item, the bin as the session has it now), from the arm at rest. Used only through the ready-plan rule
# (ready_plans.mismatch against the fresh look's inputs, with its bookkeeping tolerances), else the pick rehearses as
# before. Default off ($ROPLAY_NEXT_AHEAD=1: on): docs/research/cycle_time_1221.md "Cuts, 12-21"
from roplay.runtime.g2.ready_plans import NEXT_AHEAD_ENV, next_ahead_on  # noqa: F401

# The table job is split into modules beside this one (no behaviour change): table_common (constants, small helpers),
# table_reflex (StampedEvent, LiveReflex) and TableLive's methods as mixins in table_ready, table_guard, table_looks,
# table_drop, table_early, table_fetch. Every name this module had is still importable from it (the noqa: F401 lines).
# What reads DATA, PRELOOK_MAX_AGE_S or FRAME_WAIT_MIN_S stays in this file: tests set them on this module.
from roplay.voice.table_common import FRAME_WAIT_MAX_S, FRAME_WAIT_MIN_S, FRAME_WAIT_X, LOOK_GRACE_S, MEASURED_MIN
from roplay.voice.table_common import TWIN_TRUTH, library_words, p95
from roplay.voice.table_common import BUMPED_SAY, CLEAR_PHRASE, CLEAR_WORD, CONTACT_TRIP, EARLY_ENV  # noqa: F401
from roplay.voice.table_common import EARLY_WAIT_S, FRAME_WAIT_FIRST_S, FRESH_TOOLS, NO_RECOVER  # noqa: F401
from roplay.voice.table_common import OPERATOR_STOPS, QUEUE_MAX, SCENE_REFUSED, SEEN_WAIT_MIN_S  # noqa: F401
from roplay.voice.table_common import SETTLE_MAX_S, SETTLE_POLL_S, SLOW_LOOK_LINE, SLOW_LOOK_X  # noqa: F401
from roplay.voice.table_common import STAGE_LINES, STALE_JOINTS, STALE_S, STILL_TOOLS, TUBE_TRIP  # noqa: F401
from roplay.voice.table_common import TUBE_TRIPS_RECOVER, TWIN_ON_TABLE_TOL_M, _far_hit, _scene_items  # noqa: F401
from roplay.voice.table_common import early_rehearse_on  # noqa: F401
from roplay.voice.table_drop import DropCheckMixin, real_frame
from roplay.voice.table_early import EarlyMixin
from roplay.voice.table_fetch import FetchMixin
from roplay.voice.table_guard import GuardMixin
from roplay.voice.table_looks import LooksMixin
from roplay.voice.table_ready import ReadyMixin
from roplay.voice.table_reflex import LiveReflex, StampedEvent

log = logging.getLogger("roplay.voice")

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
# a look started early for the item the person is naming (prelook) is used by the fetch's look step only if
# it began at most this long before (module doc: the freshness rule)
# (12-11 profiling #18, user: fix): 6 s dropped it on most orders with the read-back on (said and answered first), and
# a dropped one still running was waited out and then a second full look taken (8-24 s on the Thor). 30 s keeps it
# well inside the profile's look-age limit (120 s), which freshlook still checks at the claim and before the arm moves
PRELOOK_MAX_AGE_S = float(os.environ.get("ROPLAY_PRELOOK_MAX_AGE_S", "30"))
# the torso may lean / turn in a pick (rehearsed like every move, RealG2 streams it): OFF until the robot-day torso
# check (docs/robot_day_runbook.md step 6) has passed; ROPLAY_TORSO=1 turns it on for a session
TORSO = os.environ.get("ROPLAY_TORSO", "0") == "1"
# every new order is read back and needs the person's yes before anything moves (roplay.orchestrator.readback)
READBACK = os.environ.get("ROPLAY_READBACK", "1") != "0"


class TableLive(ReadyMixin, GuardMixin, LooksMixin, DropCheckMixin, EarlyMixin, FetchMixin):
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

    def frame_wait_s(self, unmeasured: float = FRAME_WAIT_MAX_S) -> float:
        """How long to wait for the frame before the pick: FRAME_WAIT_X x this session's p95 capture time, within
        [FRAME_WAIT_MIN_S, FRAME_WAIT_MAX_S] (audit VO-23: a hung capture froze the robot 30 s per move and per
        drop check); `unmeasured` until MEASURED_MIN captures are in."""
        if len(self.capture_secs) < MEASURED_MIN:
            return unmeasured
        return min(max(FRAME_WAIT_X * float(p95(self.capture_secs)), FRAME_WAIT_MIN_S), FRAME_WAIT_MAX_S)

    def _checked(self, obj, r, spot, arm, ext):
        """The drop's receipt as the check says (module doc): done only when it was seen in the bin."""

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
