"""TableLive's eyes: a fresh look per pick -- the words heard from a look, the progress lines, the twin's table, the
look itself (closer look, clear-the-table order, slow-look line), the read-back's look, and adopting a look as the
scene.

Moved here from roplay/voice/table_live.py as it was (a mixin of TableLive: the state is set in TableLive.__init__).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional

from roplay.voice.table_common import CLEAR_PHRASE, CLEAR_WORD, LOOK_GRACE_S, MEASURED_MIN, SCENE_REFUSED
from roplay.voice.table_common import SEEN_WAIT_MIN_S, SETTLE_MAX_S, SETTLE_POLL_S, SLOW_LOOK_LINE, SLOW_LOOK_X
from roplay.voice.table_common import STAGE_LINES, TWIN_ON_TABLE_TOL_M, _far_hit, _scene_items, log, p95


class LooksMixin:
    """TableLive's eyes. (TableLive's methods, moved as they were.)"""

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
