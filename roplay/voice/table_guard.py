"""TableLive's guard: every tool call goes through `call` -- the one mover, the motion gate, the fresh-look rule, the
arm's errors as receipts, the way home after one -- and the gestures beside the table job.

Moved here from roplay/voice/table_live.py as it was (a mixin of TableLive: the state is set in TableLive.__init__).
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

from roplay.voice.table_common import BUMPED_SAY, CONTACT_TRIP, FRESH_TOOLS, NO_RECOVER, OPERATOR_STOPS, SCENE_REFUSED
from roplay.voice.table_common import STALE_JOINTS, STILL_TOOLS, TUBE_TRIP, TUBE_TRIPS_RECOVER, log


class GuardMixin:
    """TableLive's guard. (TableLive's methods, moved as they were.)"""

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
