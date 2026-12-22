"""TableLive's ready plans: a rehearsed pick waiting for every item while the session is idle, and the preflight.

Moved here from roplay/voice/table_live.py as it was (a mixin of TableLive: the state is set in TableLive.__init__).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from roplay.voice.table_common import CLEAR_WORD, log


class ReadyMixin:
    """TableLive's ready plans. (TableLive's methods, moved as they were.)"""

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
