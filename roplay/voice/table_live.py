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
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("roplay.voice")

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
STALE_S = 0.5  # a trip not taken by a moving robot within this is old news (nothing was moving)
OPERATOR_STOPS = ("MotionStopped", "MotionOwned", "SafetyViolation")  # by name: their modules need the GDK
# the robot refused, or a person must look before anything moves: no automatic way home either
NO_RECOVER = OPERATOR_STOPS + ("HalRefused", "OutOfRange")
FRESH_TOOLS = ("fetch", "pick")  # tools that reach into the table: on the real arm each needs a fresh look


class StampedEvent(threading.Event):
    """threading.Event that remembers when it was set (the brain's cancel): a cancel set while the
    system was paused is the pause's, not the person's. Setting it again while it is set keeps the
    first stamp: the pause's own cut (`set()` once more) must not turn a cancel the person made
    before it into the system's, which RESUME then clears."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.clock = clock
        self.set_at: Optional[float] = None

    def set(self) -> None:
        if not self.is_set():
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
        reflex.moving = lambda: bool(getattr(skills, "activity", ""))
        reflex.on_trip = brain.cancel.set  # the person is talking: their words come next, no new decision
        if not isinstance(brain.cancel, StampedEvent):  # (before BrainVoice: it reads brain.cancel each time)
            old, brain.cancel = brain.cancel, StampedEvent(reflex.clock)
            if old.is_set():
                brain.cancel.set()
            reflex.on_trip = brain.cancel.set
        cancel = brain.cancel
        reflex.cancelled = lambda: cancel.is_set() and not reflex.system_cancel(cancel.set_at)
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
        self._not_now_gate = False  # ... and whether that was the motion gate (looking again doesn't help)
        self._in_call = 0  # tools in flight (a tool may call another)
        if eyes is not None:
            self._use_eyes(eyes)
        self._idle()  # (RealG2 took the robot as it was built: a session waiting for its first words doesn't keep it)

    def on_system(self, what: str) -> None:
        """The system state changed (system_state.follow): "pause" opens a window in which the brain's
        cancel is the pause's; "resume" closes it and lifts that cancel, so the move held on the gate
        carries on (and the brain's turn with it). A cancel the person made before the pause stays."""
        c = self.brain.cancel
        if what == "pause":
            self.reflex.paused_at = self.reflex.clock()
            self._paused_since_look = True  # the table may be touched while paused: the look is suspect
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

            sk = RehearsedSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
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
        # with the eyes the menu is open: what's on the table is whatever the person names (the look decides)
        brain = table_brain(meas if eyes is None or arm == "twin" else meas.model_copy(update={"items": []}),
                            persona, sk, decider, Ears())
        robot.reflex = reflex
        log.info("[voice] arm     %s, table %s: %s%s", arm, scene_path,
                 ", ".join(it.kind.replace("_", " ") for it in meas.items) or "nothing on it",
                 f"; eyes {eyes if isinstance(eyes, str) else type(eyes).__name__}" if eyes is not None else "")
        t = cls(brain, sk, robot, reflex, meas, arm == "real", home, scene_path)
        if eyes is not None:
            from roplay.runtime.g2.eyes_look import make_eyes

            t._use_eyes(make_eyes(eyes, world=t.twin_table) if isinstance(eyes, str) else eyes)
        return t

    def _use_eyes(self, eyes) -> None:
        """Turn the eyes on after building (TwinEyes needs the session to read the twin's table)."""
        self.eyes = eyes
        self.out["eyes"] = type(eyes).__name__
        self.brain.tb.open_menu = True
        self._wrap_labels()
        if hasattr(self.skills, "before_real"):
            self.skills.before_real = self._before_real
        if hasattr(self.skills, "on_stage"):
            self.skills.on_stage = self._stage

    # -- the guard -------------------------------------------------------------------------------
    def call(self, name: str, args=None):
        self._in_call += 1
        try:
            return self._tool(name, args)
        finally:
            self._in_call -= 1
            if not self._in_call:
                self._idle()

    def _idle(self) -> None:
        """No tool in flight: the arm is still, so the one-mover lock goes back (RealG2 takes it again at
        its next command, or is refused). Held from Go live on, as it was, the console's RESET -- home.py,
        another process -- was refused the robot for as long as the session lived unless a move had just
        been stopped: 'arms home (RESET), then END SESSION' ended in a latched STOP."""
        if not self.real or self._closed:
            return
        release = getattr(self.robot, "release", None)
        if callable(release):
            try:
                release()
            except Exception:  # noqa: BLE001 -- giving the lock back must never fail a tool
                log.exception("[voice] arm     could not give the robot back between tools")

    def _tool(self, name: str, args=None):
        from roplay.storage.schemas import Receipt

        if self.down and name != "say":
            r = Receipt(tool=name, args=dict(args or {}), status="refused",
                        say=f"The arm is out of service ({self.down}). Don't try again: tell the "
                            f"{self.brain.role.words.get('who', 'person')} a staff member has to reset you.")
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
        """A reach into the table asked for while the motion gate is closed (no START yet, a STOP): said
        at once. It used to look, rehearse (a minute), be refused at the last check, look and rehearse
        again, and count as a failed pick of the item; without the eyes the arm's first command met the
        gate and the session took its arm out of service."""
        from roplay.storage.schemas import Receipt

        self.out.setdefault("gate_refusals", []).append({"tool": name, "why": why, "t": round(time.time() - self.t0, 1)})
        log.warning("[voice] arm     %s refused: %s", name, why)
        who = self.brain.role.words.get("who", "person")
        r = Receipt(tool=name, args=dict(args or {}), status="refused",
                    say=f"Not started: {why}. Nothing moved. Tell the {who} that; don't try again until it's done.")
        self.brain.tb.log.append(r)
        return r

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
        return w if w.lower().startswith(("the ", "a ", "an ", "that ", "this ", "my ")) else f"the {w}"

    def _look_for(self, word: str):
        """Look at the table for `word`. Returns None when the item was found and the look adopted,
        else the receipt to hand back (several could be it / nothing / the eyes failed: nothing moves)."""
        from roplay.runtime.g2.eyes_look import where_words
        from roplay.storage.schemas import Receipt

        who = self.brain.role.words.get("who", "person")
        phrase = self._phrase(word)
        self._say("Let me take a look.")
        self._paused_since_look = False  # a pause from here on makes this look suspect
        self._look_valid = False
        if self.real:
            self._settle()
        t0 = time.time()
        try:
            res = self.eyes.look(phrase)
        except Exception as e:  # noqa: BLE001 -- the eyes failing is a receipt, not a crash
            from roplay.runtime.g2.eyes_look import LookResult

            log.exception("[voice] eyes    look failed")
            res = LookResult("error", phrase, why=f"{type(e).__name__}: {e}", secs=time.time() - t0)
        rec = {"t": round(time.time() - self.t0, 1), "word": word, **res.to_dict()}
        self.looks.append(rec)
        self.out["looks"] = self.looks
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
        elif res.kind == "none":
            say = f"I looked: I can't see {phrase!r} on the table. Tell the {who}. Nothing moved."
        else:
            say = (f"Not started: looking at the table failed ({res.why}). Tell the {who} you can't see the table "
                   f"right now. Nothing moved.")
        log.warning("[voice] eyes    %s for %r: %s", res.kind, word, res.why)
        return Receipt(tool="look", args={"place": "table", "for": word}, status="failed", stage="look", say=say,
                       data={"look": res.kind, "scene": res.scene, "hits": res.hits})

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
            self.robot.set_scene(to_scene(meas))  # fail-safe physics for the eyes' items, as pick_place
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
        """`fetch`: the look happens in its look step (after the job's own checks, so a fetch the job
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
        if self.real and r.status == "done":  # nothing looked into the bin: say so
            word = tb._menu_word(str(args.get("item", ""))) or str(args.get("item", ""))
            r.say = (f"The {word} should be in the bin (done, unchecked: I can't see into the bin, so say you "
                     f"think it's in).")
            r.data = dict(r.data or {}, verdict="done (unchecked)", checked=False)
        return r

    def _before_real(self) -> Optional[str]:
        """Right before the real arm moves (after the rehearsal passed): why not (None: go). A PAUSE
        is waited out first (the gate holds the arm anyway); a look from before it is suspect."""
        while self.reflex.paused_at is not None and not self._closed:
            time.sleep(0.05)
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
            try:
                from roplay.sim.rehearse import _home

                _home(self.robot, self.skills, self.home, self.out)
            except Exception as e:  # noqa: BLE001
                self.out["home_error"] = f"{type(e).__name__}: {e}"
                log.exception("[voice] arm     home failed")
        if self.real:
            try:
                self.out["safety"] = self.robot.receipt()
            except Exception:  # noqa: BLE001
                pass
        log.info("[voice] arm     session over: home %s, %d holds%s", self.out.get("home_ok"), len(self.reflex.held),
                 f", {self.down}" if self.down else "")
        self._save()  # again, with how the way home went
        return self.out

    def _save(self) -> None:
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
               "rehearsals": getattr(self.skills, "rehearsals", None)}
        try:
            d = DATA / "a4"
            d.mkdir(parents=True, exist_ok=True)
            if self._log_path is None:  # one file per session, however many times it is written
                self._log_path = d / f"{time.strftime('%Y%m%d_%H%M%S')}_live_{'real' if self.real else 'twin'}.json"
            p = self._log_path
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1, default=str))
            tmp.replace(p)
            log.info("[voice] arm     log %s", p)
        except OSError as e:
            log.warning("[voice] arm     log not saved: %s", e)


_GDK_KEEP: list = []  # the GDK context of this process (see _real_robot)


def _real_robot(scene):
    """RealG2 on the Thor, in this process. The voice loop itself uses the HAL, not the GDK, so this
    is the process's one GDK init (never released: GDK 4.1.5 can abort in gdk_release)."""
    here = str(Path(__file__).resolve().parents[1] / "runtime" / "g2")
    if here not in sys.path:
        sys.path.insert(0, here)
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    cm = gdk()
    g = cm.__enter__()
    _GDK_KEEP.append(cm)  # held for the process's life: a dropped context manager is collected at once and its
    # `finally` runs gdk_release (robot day 12-05: "GDK is not initialized" -> GetMotionControlStatus failed)
    robot = RealG2(g.Robot(), scene)
    if (st := robot.gate.state()) is not None:  # fine to open: Go live comes before START (the console's
        # RESET leaves the gate waiting at the start pose); each real move checks it (_before_real)
        log.info("[voice] arm     the motion gate is closed (%s: %s): START on the console before a pick", *st)
    return robot


def _save_home(home: dict) -> None:
    """The start pose, for `pick_place ... --recover` after an operator stop."""
    try:
        from roplay.runtime.g2.pick_place import HOME_FILE

        HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
        HOME_FILE.write_text(json.dumps(home))
    except OSError:
        pass
