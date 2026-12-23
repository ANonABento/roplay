"""TableLive's work ahead of time: the early look once the arm has left the camera's view, the next item rehearsed
while its own look runs, and the pick rehearsed while the read-back is said and answered.

Moved here from roplay/voice/table_live.py as it was (a mixin of TableLive: the state is set in TableLive.__init__).
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, Optional

from roplay.runtime.g2.ready_plans import next_ahead_on
from roplay.voice.table_common import CLEAR_WORD, EARLY_WAIT_S, early_rehearse_on, log


class EarlyMixin:
    """TableLive's work ahead of time. (TableLive's methods, moved as they were.)"""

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
