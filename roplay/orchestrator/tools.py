"""The tools the decider calls, and the receipts it gets back.

The LLM never moves joints or picks coordinates: it names places, items and styles from short
lists built from the current state. Bad names are refused with a receipt that lists the
valid ones, and nothing moves. The work is done by a `Skills` backend (the twin's
`SimSkills` now, the real robot's later), which returns receipts; the world state is updated
from those receipts only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from roplay.orchestrator.world import WorldState
from roplay.storage.schemas import PerceivedObject, Receipt

CANCEL = {"", "none", "nothing", "cancel", "cancelled"}
ARTICLES = ("the ", "a ", "an ", "that ", "this ", "those ", "these ", "my ", "some ")


def is_clear(w: str) -> bool:
    """Does the person mean everything on the table ("clear the table", "all of it")?"""
    w = " ".join(w.strip().lower().strip(".!?,;:'\"").split())
    return w in CLEAR_WORDS or strip_articles(w) in CLEAR_WORDS


def strip_articles(w: str) -> str:
    """'The white cube.' -> 'white cube' (an open menu's word for what the person named)."""
    w = " ".join(w.strip().lower().strip(".!?,;:'\"").split())
    while True:
        for a in ARTICLES:
            if w.startswith(a):
                w = w[len(a):]
                break
        else:
            return w
PICK_RETRIES = 1  # after a failed pick: a fresh look and this many more tries (robot policy, not the persona's; _pick_again)
PICK_CAP = 4  # failed picks of the same item before the harness stops further tries (the decider tells the customer)
# where a drop check that failed saw the item (roplay.perception.drop_check): back on the table, so fetch looks
# again and picks it again, once ("spot": the hand never took it; "table": it missed the bin)
RETRY_WHERE = ("spot", "table")
# "clear the table": an open menu's order word for whatever is on the table (each fresh look takes one thing)
CLEAR_WORD = "everything"
CLEAR_WORDS = {"everything", "all", "all of it", "it all", "the table", "the whole table", "everything on the table",
               "all the things", "all the items", "all the stuff", "all things", "all items", "whatever is on the table",
               "everything on it", "all of them", "clear the table"}
PLACE_STYLES = {"neat": "quick_place", "firm": "firm_drop_on_tray"}
HANDOVER_STYLES = {"slide": "slide_tray_forward", "assertive": "slide_tray_forward_assertive"}
TRAY = "tray"
# pure decoration: a body clip changes nothing the decider needs to read back. Played alongside the
# spoken line; never the reason for another decide round (12-08: say + act -> a second, filler answer)
COSMETIC_TOOLS = frozenset({"act"})
PERSONA_ARGS = ("place_style", "handover_style")  # filled from the persona; not shown to the decider


def dest_words(deliver: str) -> str:
    """'on the tray' / 'in the bin' / 'at the shelf' -- where a job puts asked-for items."""
    return {"tray": "on the tray", "bin": "in the bin"}.get(deliver, f"at the {deliver}")


class Skills(Protocol):
    """What a backend must do for the tools. Each returns a receipt; `look` also the objects."""

    def go_to(self, place: str) -> Receipt: ...

    def look(self, place: str) -> Tuple[Receipt, List[PerceivedObject]]: ...

    def pick(self, obj: PerceivedObject) -> Receipt: ...

    def place(self, obj: PerceivedObject, where: str, skill_id: str) -> Receipt: ...

    def discard(self, obj: PerceivedObject) -> Receipt: ...

    def hand_over(self, skill_id: str) -> Receipt: ...

    def say(self, text: str) -> Receipt: ...

    def act(self, clip: str) -> Receipt: ...

    # optional: do(name) -> Receipt runs one of the job's own actions (role.actions)

    def now(self) -> float: ...

    def wait(self, dt: float) -> None: ...


@dataclass(frozen=True)
class Arg:
    name: str
    kind: str  # place / item / place_style / handover_style / text / clip / where
    desc: str


@dataclass(frozen=True)
class ToolSpec:
    name: str
    desc: str
    args: Tuple[Arg, ...] = ()


TOOLS: Tuple[ToolSpec, ...] = (
    ToolSpec("look", "Look at a place and update what you know is there (fetch already looks; use this to recover).",
             (Arg("place", "place", "where to look"),)),
    ToolSpec("go_to", "Drive to a place and dock at it ({drivers} already drive; use this to recover).",
             (Arg("place", "place", "where to go"),)),
    ToolSpec("pick", "Pick up an item (by id, or a word for it). fetch already picks; use this to recover.",
             (Arg("item", "item", "item id or word"),)),
    ToolSpec("place", "Put the item in your hand down (drives to the {to} if needed).", (
        Arg("item", "item", "the item in your hand"), Arg("where", "where", "{where}"),
        Arg("style", "place_style", "neat = set down; firm = short controlled drop"))),
    ToolSpec("discard", "Throw the item in your hand in the bin.", (Arg("item", "item", "the item in your hand"),)),
    ToolSpec("hand_over", "Slide the tray to the {who} (drives to the {tray_at} if needed).", (Arg("style", "handover_style", "slide or assertive"),)),
    ToolSpec("recall", "Where did you last see an item?", (Arg("item", "item", "item id or word"),)),
    ToolSpec("order", "Write down what the {who} wants now (replaces the {request}; once a {request} is {done}, "
                      "the next one lists only the new items; items='none' cancels it).",
             (Arg("items", "menu_list", "{items} words, comma separated"),)),
    ToolSpec("fetch", "Routine: get an item from its station {onto} ({steps}).",
             (Arg("item", "menu", "a {items} word"),)),
    ToolSpec("say", "Say something to the {who}.", (Arg("text", "text", "what to say"),)),
    ToolSpec("act", "Play a body-language clip.", (Arg("clip", "clip", "clip name"),)),
)


class ToolBox:
    def __init__(self, world: WorldState, skills: Skills, clips: Sequence[str] = (),
                 on_receipt: Optional[Callable[[Receipt], None]] = None,
                 menu: Optional[Mapping[str, str]] = None, stock: Optional[Mapping[str, str]] = None,
                 job=None, tray_at: str = "counter"):
        """menu: word -> item label (what can be asked for); stock: item label -> the station it's
        kept at (from the venue) -- what the fetch routine needs to know where to go. job: the role
        (a scenario's job:), for where asked-for items go and what finishes a request (default: the
        tray, then hand_over); tray_at: the station with the tray (from the venue)."""
        self.world, self.skills = world, skills
        self.clips = list(clips)
        self.menu = {k.lower(): v for k, v in ((job.menu if job is not None and menu is None else menu) or {}).items()}
        self.stock = dict(stock or {})
        self.deliver = getattr(job, "deliver", TRAY)
        self.finish = getattr(job, "finish", "hand_over")
        self.words = {"request": "order", "items": "menu", "who": "customer", **(getattr(job, "words", None) or {})}
        self.tray_at = tray_at
        self.delivered: List[str] = []  # ids delivered for this request when it isn't the tray (the bin, a shelf)
        self.failed_picks: Dict[str, int] = {}  # menu word -> failed picks in a row (the retry cap)
        fill = {"to": f"tray at the {tray_at}" if self.deliver == TRAY else "place",
                "where": "tray, or a place", "tray_at": tray_at, "request": self.words["request"],
                "items": self.words["items"], "onto": self._onto(), "who": self.words["who"],
                "done": "handed over" if self.finish == "hand_over" else "done",
                "drivers": "fetch, place and hand_over" if self.finish == "hand_over" else "fetch and place",
                "steps": "go, look, pick, come back, place" if self.deliver != "bin" else "go, look, pick, bin it"}
        self.specs: Dict[str, ToolSpec] = {
            t.name: ToolSpec(t.name, t.desc.format(**fill),
                             tuple(Arg(a.name, a.kind, a.desc.format(**fill)) for a in t.args))
            for t in TOOLS if not (t.name == "hand_over" and self.finish != "hand_over")}
        self.actions = {k: v for k, v in (getattr(job, "actions", None) or {}).items() if k not in self.specs}
        self.specs.update({k: ToolSpec(k, v) for k, v in self.actions.items()})
        self.log: List[Receipt] = []
        self.on_receipt = on_receipt
        # an open menu (the live table job with the eyes): whatever the person names is a word the
        # decider may order and fetch; the eyes decide at fetch time whether it's on the table
        self.open_menu = False
        # the order read-back (roplay.orchestrator.readback.ReadBack; the table job's): None = off. While it waits
        # for the person's yes, tools that reach into the table are refused
        self.readback = None

    # --- for the LLM -------------------------------------------------------------
    def choices(self, kind: str) -> Optional[List[str]]:
        w, now = self.world, self.skills.now()
        if kind == "place":
            return list(w.places)
        if kind == "where":
            return ([TRAY] if self.tray_at in w.places else []) + list(w.places)
        if kind == "item":
            return [oid for oid, _, _ in w.known(now)] + ([w.holding] if w.holding else [])
        if kind == "place_style":
            return list(PLACE_STYLES)
        if kind == "handover_style":
            return list(HANDOVER_STYLES)
        if kind == "clip":
            return self.clips or None
        if kind == "menu":
            return None if self.open_menu else (list(self.menu) or None)
        return None

    def schemas(self, exclude: Sequence[str] = ("say",)) -> List[dict]:
        """Function-calling schemas (OpenAI / llama.cpp style). Places, styles and clips are
        enums; items stay free text (a word like "fries" is allowed and resolved). `say` is left
        out by default: the decider speaks in its reply text, so speech and action come from one
        call and can't disagree (a 4B model given a say tool looped on it)."""
        out = []
        for t in self.specs.values():
            if t.name in exclude:
                continue
            props, req = {}, []
            for a in t.args:
                if a.kind in PERSONA_ARGS:  # the persona chooses these, not the LLM
                    continue
                p = {"type": "string", "description": a.desc}
                if self.open_menu and a.kind in ("menu", "menu_list"):
                    p["description"] = ("what the {who} called it, in their words (e.g. 'white cube')" if a.kind == "menu"
                                        else "what the {who} named, in their words, comma separated "
                                             f"('{CLEAR_WORD}' when they want the table cleared)"
                                        ).format(who=self.words["who"])
                ch = self.choices(a.kind)
                if ch and a.kind not in ("item",):
                    p["enum"] = ch
                props[a.name] = p
                req.append(a.name)
            out.append({"type": "function", "function": {"name": t.name, "description": t.desc, "parameters": {
                "type": "object", "properties": props, "required": req}}})
        return out

    # --- calls ---------------------------------------------------------------------
    def call(self, name: str, args: Optional[Mapping[str, str]] = None) -> Receipt:
        args = {k: str(v) for k, v in (args or {}).items()}
        t0 = self.skills.now()
        try:
            r = self._call(name, args)
        except Exception as e:  # noqa: BLE001 -- the last line of defence: a tool never crashes the brain
            from roplay.robot.interface import Interrupted
            from roplay.robot.safety import SafetyViolation

            if isinstance(e, (SafetyViolation, Interrupted)):
                raise  # a safety stop / reflex hold: "stop", handled above us
            import logging
            import traceback

            logging.getLogger("roplay.tools").error("tool %s(%s) raised %s: %s\n%s", name, args, type(e).__name__, e,
                                                    traceback.format_exc())
            held = getattr(getattr(self.skills, "held", None), "item", None)
            r = Receipt(tool=name, args=dict(args), status="failed", stage="error",
                        say=f"Something went wrong in {name} ({type(e).__name__}: {e}); "
                            f"{'still holding ' + held if held else 'hand empty'}, holding still.",
                        data={"error": f"{type(e).__name__}: {e}"[:300], "holding": held})
        if "at" in r.data:  # where the robot really is (discard drives to the bin; a stop leaves it between)
            self.world.at = r.data["at"]
        if "holding" in r.data:  # what's really in the hand after a stop
            self.world.holding = r.data["holding"]
        r.args = r.args or args
        r.t_start = r.t_start or t0
        r.t_end = r.t_end or self.skills.now()
        last = next((x for x in reversed(self.log) if x.tool == r.tool), None)
        if r.status == "failed" and last is not None and last.status == "failed" and last.args == r.args \
                and last.say.split(" (")[0] == r.say.split(" (")[0]:
            r = r.model_copy(update={"say": r.say + " Same as last time: repeating it won't help -- try something "
                                                   f"else or tell the {self.words['who']}."})
        self.log.append(r)
        if self.on_receipt:
            self.on_receipt(r)
        return r

    def _refuse(self, name: str, args, say: str) -> Receipt:
        return Receipt(tool=name, args=dict(args), status="refused", say=say)

    def _call(self, name: str, args: Dict[str, str]) -> Receipt:
        w, now = self.world, self.skills.now()
        if self.readback is not None and (why := self.readback.block(name, self.words["who"])):
            return self._refuse(name, args, why)
        spec = self.specs.get(name)
        if spec is None:
            return self._refuse(name, args, f"No tool {name!r}. Tools: {', '.join(self.specs)}.")
        for a in spec.args:
            if a.name not in args and a.kind not in PERSONA_ARGS:
                return self._refuse(name, args, f"{name} needs {a.name!r}.")
            ch = self.choices(a.kind)
            if a.name in args and ch is not None and a.kind not in ("item", "menu") and args[a.name] not in ch:
                return self._refuse(name, args, f"No {a.kind.replace('_', ' ')} {args[a.name]!r}. Choose: {', '.join(ch)}.")

        if name in self.actions:
            if not hasattr(self.skills, "do"):
                return self._refuse(name, args, f"Can't {name.replace('_', ' ')} yet (no skill for it). "
                                                f"Tell the {self.words['who']}.")
            return self.skills.do(name)
        if name == "order":
            return self._order(args["items"])
        if name == "fetch":
            self.learn(args["item"])
            word = self._menu_word(args["item"])
            if word is None:
                return self._refuse(name, args, self._not_listed(args["item"]))
            o = w.order
            if not o.items:  # fetched before writing it down: write it down
                o.items, o.served = [word], False
            elif o.served:
                req, who = self.words["request"], self.words["who"]
                return self._refuse(name, args, f"That {req} was {'handed over' if self.finish == 'hand_over' else 'done'}. "
                                                f"If the {who} wants something new, call order first.")
            elif self.failed_picks.get(word, 0) >= PICK_CAP:
                return self._refuse(name, args, self._gave_up(word))
            elif word not in o.items:
                req, who = self.words["request"], self.words["who"]
                return self._refuse(name, args, f"{word} isn't in the {req} ({', '.join(o.items)}). If the {who} "
                                                f"wants it, call order with the full {req} first.")
            return self._fetch(args["item"])
        if name == "look":
            r, objs = self.skills.look(args["place"])
            if r.ok:
                w.see(objs, self.skills.now(), args["place"])
            return r
        if name == "go_to":
            r = self.skills.go_to(args["place"])
            if r.ok:
                w.at = args["place"]
            return r
        if name == "recall":
            o, why = w.resolve(args["item"], now)
            if o is None and why.startswith("no "):
                return Receipt(tool=name, status="done", say=f"Never saw {args['item']}.")
            if o is None:
                return Receipt(tool=name, status="done", say=why[0].upper() + why[1:] + ".")
            return Receipt(tool=name, status="done",
                           say=f"{o.object_id} last seen at {o.station} ({w.confidence(o.object_id, now):.1f}).")
        if name == "say":
            return self.skills.say(args["text"])
        if name == "act":
            return self.skills.act(args["clip"])
        if name == "hand_over":
            if w.holding:
                return self._refuse(name, args, f"Still holding {w.holding}: place or discard it first.")
            if w.at != self.tray_at:  # the tray stays at its station: drive there first
                r = self.call("go_to", {"place": self.tray_at})
                if not r.ok:
                    return r
            style = args.get("style") or next((k for k, v in HANDOVER_STYLES.items()
                                               if k == w.persona.body.handover_style), "slide")
            r = self.skills.hand_over(HANDOVER_STYLES[style])
            if r.ok:  # the order is the customer's now
                w.order.served = True
                for oid in w.on_tray:
                    w.forget(oid)
                w.on_tray.clear()
            return r

        # item tools
        if name == "pick":
            if w.holding:
                return self._refuse(name, args, f"Already holding {w.holding}: place or discard it first.")
            o, why = w.resolve(args["item"], now)
            if o is None:
                return self._refuse(name, args, why[0].upper() + why[1:] + ".")
            if o.station and w.at != o.station:
                return self._refuse(name, args, f"{o.object_id} is at {o.station}; you're at {w.at or 'home'}: go_to {o.station} first.")
            word = self._word_of(o.object_id)
            if word and self.failed_picks.get(word, 0) >= PICK_CAP:
                return self._refuse(name, args, self._gave_up(word))
            r = self.skills.pick(o)
            r.args = {"item": o.object_id}
            if r.ok:
                w.holding = o.object_id
                self.failed_picks.pop(word, None)
            elif word and r.status == "failed":
                self.failed_picks[word] = self.failed_picks.get(word, 0) + 1
            return r
        # place / discard: must be the item in hand
        if not w.holding:
            return self._refuse(name, args, "Your hand is empty.")
        item, o = args["item"], w.objects[w.holding]
        named = w.resolve(item, now)[0] if item != w.holding else o
        if named is not None and named.object_id != w.holding and named.label != o.label:
            return self._refuse(name, args, f"You're holding {w.holding}, not {item}.")
        if name == "discard":
            r = self.skills.discard(o)
            if r.ok:
                w.memory.record_discard(o.object_id)
                w.forget(o.object_id)
                w.holding = None
                if self.deliver == "bin":
                    self._delivered(o)
            elif r.stage == "check":  # let go, and the drop check saw it land elsewhere: a fresh look finds it
                w.forget(o.object_id)
                w.holding = None
            return r
        where = args["where"]
        style = args.get("style") or w.persona.body.place_style
        at = self.tray_at if where == TRAY else where
        if w.at != at:  # carry it there first
            r = self.call("go_to", {"place": at})
            if not r.ok:
                return r
        r = self.skills.place(o, where, PLACE_STYLES[style])
        r.args = {"item": o.object_id, "where": where, "style": style}
        if r.ok:
            w.holding = None
            if where == TRAY:
                w.on_tray.append(o.object_id)
            else:
                w.memory.record_stash(o.object_id)
                w.objects[o.object_id] = o.model_copy(update={"station": where})
                if where == self.deliver:
                    w.put_away.append(o.object_id)
                    self._delivered(o)
        return r

    def _delivered(self, o: PerceivedObject) -> None:
        """An asked-for item reached the job's destination (not the tray): once all have, and the
        job has no hand-over, the request is done."""
        self.delivered.append(o.label)
        if self.finish != "hand_over" and not self._missing():
            self.world.order.served = True
            if self.readback is not None:  # done: the next order is read back again, even the same words
                self.readback.cleared()

    # --- order + routines ---------------------------------------------------------------
    def learn(self, w: str) -> Optional[str]:
        """An open menu takes what the person named as a new word (its own label, kept where the job's
        things are); a closed menu learns nothing. Returns the word, or None."""
        if not self.open_menu:
            return None
        if is_clear(w):  # "clear the table": the order is whatever is on it
            w = CLEAR_WORD
        w = strip_articles(w)
        if not w or w in CANCEL:
            return None
        if self._menu_word(w) is None:
            self.menu[w] = w
            self.stock.setdefault(w, self.tray_at)
        return self._menu_word(w)

    def _menu_word(self, w: str) -> Optional[str]:
        if self.open_menu and CLEAR_WORD in self.menu and is_clear(w):
            return CLEAR_WORD
        w = strip_articles(w) if self.open_menu else w.strip().lower()
        for cand in (w, w[:-1] if w.endswith("s") else w, w + "s"):
            if cand in self.menu:
                return cand
        return None

    def _order(self, items: str) -> Receipt:
        w = self.world
        if items.strip().lower().strip(".!") in CANCEL:  # the customer called it off
            if w.order.items:  # (audit VO-33: logged with what it called off -- who said it is in the voice log)
                import logging

                logging.getLogger("roplay.tools").warning("order called off (%r): was %s, delivered %s", items,
                                                          ", ".join(w.order.items), ", ".join(self.delivered) or "none")
                w.order.changes.append(f"{', '.join(w.order.items)} -> nothing")
                w.memory.record_interruption()
            w.order.items, w.order.served = [], False
            self.delivered = []
            self.failed_picks = {}
            if self.readback is not None:
                self.readback.cleared()
            return Receipt(tool="order", status="done", say=f"{self.words['request'].capitalize()} cancelled."
                           + (f" You still hold {w.holding}." if w.holding else ""))
        words = [x for x in (t.strip() for t in items.replace(" and ", ",").split(",")) if x]
        for x in words:
            self.learn(x)
        got = [self._menu_word(x) for x in words]
        bad = [x for x, g in zip(words, got) if g is None]
        new = [g for g in got if g]
        if not new:
            return self._refuse("order", {"items": items}, self._not_listed(', '.join(bad) or items))
        notes = []
        if bad:  # write down what can be served; the decider tells the customer about the rest
            notes.append(f"Not on the {self.words['items']}, left out: {', '.join(bad)} (tell the {self.words['who']}).")
        if w.order.served and self.finish != "hand_over" and not (Counter(w.order.items) - Counter(new)):
            # no hand-over closes these jobs: "oh, and the jeans too" right after the towel went in
            # re-lists the towel -- an addition to the same request, not a second towel
            w.order.served = False
        if w.order.served:  # the last request was finished: did the decider repeat it by mistake?
            again = [g for g in new if g in w.order.items]
            if again:
                done = "handed over" if self.finish == "hand_over" else "done"
                notes.append(f"{', '.join(again)} {'was' if len(again) == 1 else 'were'} already {done}: if the "
                             f"{self.words['who']} didn't ask for {'it' if len(again) == 1 else 'them'} again, "
                             f"call order with only the new items.")
        if w.order.items and new != w.order.items:
            w.order.changes.append(f"{', '.join(w.order.items)} -> {', '.join(new)}")
            w.memory.record_interruption()
        if w.order.served:  # a new request after the last one was done
            self.delivered = []
        w.order.items = new
        w.order.served = False
        data = {}
        rb = self.readback
        if rb is not None:
            left = self._missing()
            if rb.needed(left) and rb.may_start(left) is None:  # D8 (flag, off by default): said as the arm starts
                data["readback_while"] = rb.announce(left)
                notes.append(f"Said back to the {self.words['who']} as you start: {data['readback_while']!r}. Fetch "
                             f"now; if they say no or correct it, the arm stops and their words come next.")
            elif rb.needed(left):  # say it back; nothing that moves runs before the person's yes
                data["readback"] = rb.ask(left)
                notes.append(f"Read back to the {self.words['who']}: {data['readback']!r}. Wait for their answer "
                             f"(nothing moves before their yes).")
            elif rb.pending is not None and not left:
                rb.cleared()
        return Receipt(tool="order", status="done",
                       say=" ".join([f"{self.words['request'].capitalize()}: {', '.join(new)}."] + notes), data=data)

    def write_order(self, items: Sequence[str]) -> Receipt:
        """The read-back's own edits (the person said yes to a swapped word, or no to the whole order): the
        order written down without another read-back. [] cancels it."""
        rb, self.readback = self.readback, None
        try:
            r = self._order(", ".join(items) if items else "nothing")
        finally:
            self.readback = rb
        self.log.append(r)
        return r

    def _word_of(self, oid_or_label: str) -> Optional[str]:
        w = self.world
        label = w.objects[oid_or_label].label if oid_or_label in w.objects else oid_or_label
        return self._menu_word(next((k for k, v in self.menu.items() if v == label), "") or "")

    def _missing(self) -> List[str]:
        """Asked-for words not yet where the job puts them (on the tray, in the bin, ...)."""
        have = [self._word_of(i) for i in self.world.on_tray] if self.deliver == TRAY else \
            [self._word_of(lab) for lab in self.delivered]
        missing = list(self.world.order.items)
        for h in have:
            if h in missing:
                missing.remove(h)
        return missing

    def todo(self) -> str:
        """What's left of the request, from the world state (the harness keeps track so the decider
        doesn't have to): the item in hand, what still needs fetching, or the hand-over. How to deal
        with an item that's no longer wanted stays the decider's (the persona's) call."""
        w, req = self.world, self.words["request"]
        o = w.order
        if not o.items:
            return f"take the {req}" if not w.holding else f"you hold {w.holding}; nothing is ordered"
        if o.served and not w.holding:
            done = "handed over" if self.finish == "hand_over" else "done"
            return f"nothing ({req} {done}; a new {req} lists only what the {self.words['who']} asks for next)"
        missing = self._missing()
        stuck = [m for m in missing if self.failed_picks.get(m, 0) >= PICK_CAP]
        if stuck and not w.holding:
            return f"tell the {self.words['who']} you can't get {', '.join(stuck)} right now"
        if w.holding:
            if self._word_of(w.holding) in missing:
                return f"discard {w.holding} (into the bin)" if self.deliver == "bin" else \
                    f"place {w.holding} {dest_words(self.deliver)}"
            return f"you hold {w.holding}, which is not (or no longer) in the {req}: deal with it"
        if missing:
            return f"fetch {missing[0]}" + (f" (then {', '.join(missing[1:])})" if missing[1:] else "")
        if self.finish == "hand_over":
            return "hand_over (everything ordered is on the tray)"
        return f"nothing ({req} done)"

    def _gave_up(self, word: str) -> str:
        return (f"Gave up on {word} after {PICK_CAP} failed picks. Tell the {self.words['who']} you can't get it "
                f"right now (they can change the {self.words['request']}).")

    def _not_listed(self, what: str) -> str:
        it = self.words["items"]
        return f"Not on the {it}: {what}. {it.capitalize()}: {', '.join(self.menu)}."

    def _onto(self) -> str:
        return {"tray": "onto the tray", "bin": "into the bin"}.get(self.deliver, f"to the {self.deliver}")

    def _pick_again(self, r: Receipt, label: str, station: str, step) -> Receipt:
        """Robot policy, whatever the persona (it only words the news): a failed pick gets a fresh look and ONE
        more try. A pick refused before anything moved ("plan": no clean grip, the rehearsal said no) is tried
        again only when the skills have something the first try didn't (`skills.widen(label)`: grip families
        not rehearsed yet, the other arm); the same choices on a fresh look of the same table would be refused
        again (robot day 12-05: ~50 s re-looks in a loop, nothing said). A pick that only took the waiting arm
        back to its start pose (nothing tried from there) doesn't use up the retry. Never with something in
        the hand, after a stop, or once the try cap (PICK_CAP) is reached. Returns the last pick's receipt."""
        w = self.world
        retries, back = PICK_RETRIES, 1
        while r.status == "failed" and w.holding is None:
            word = self._word_of(label) or label
            if self.failed_picks.get(word, 0) >= PICK_CAP:
                break
            if back and (r.data or {}).get("back_to_start"):
                back -= 1
            elif retries and (r.stage != "plan" or (getattr(self.skills, "widen", None) is not None
                                                     and self.skills.widen(label))):
                retries -= 1
            else:
                break
            lk = step("look", {"place": station})
            if not lk.ok:
                break
            r = step("pick", {"item": label})
        return r

    def _fetch(self, item: str) -> Receipt:
        """go_to -> look -> pick (one retry) -> take it where the job puts things (the tray, the bin), in the
        persona's style. Runs without the LLM; any failure comes back as an Unsure receipt with
        the step that failed, for the LLM to decide what next."""
        w, steps = self.world, []
        word = self._menu_word(item)
        label = self.menu.get(word, item) if word else item
        if w.holding:
            return self._refuse("fetch", {"item": item}, f"Already holding {w.holding}: place or discard it first.")
        known, _ = w.resolve(label, self.skills.now())
        station = known.station if known is not None else self.stock.get(label)
        if station is None:
            return self._refuse("fetch", {"item": item}, f"Don't know where {item} is kept.")

        def step(name, args):
            r = self.call(name, args)
            steps.append(f"{name}: {r.status}")
            return r

        def unsure(r: Receipt) -> Receipt:
            if r.status == "stopped":  # the customer cut in: hand back at once, nothing to retry
                return Receipt(tool="fetch", args={"item": item}, status="stopped", stage=r.tool,
                               say=f"fetch {item} stopped at {r.tool}: {r.say}", data={"steps": steps})
            return Receipt(tool="fetch", args={"item": item}, status="failed", stage=r.tool,
                           say=f"Unsure: fetch {item} stopped at {r.tool}: {r.say}", data={"steps": steps})

        if w.at != station:
            r = step("go_to", {"place": station})
            if not r.ok:
                return unsure(r)
        p = w.persona.behaviour
        if not (p.takes_shortcuts and known is not None):  # the Slacker trusts its memory
            r = step("look", {"place": station})
            if not r.ok:
                return unsure(r)
        if hasattr(self.skills, "then_ready"):  # more of the request after this one: the arm waits by the table
            rest = list(self._missing())
            if word in rest:
                rest.remove(word)
            self.skills.then_ready = bool(rest)
        r = step("pick", {"item": label})
        tried = {r.args.get("item")}
        while r.status == "failed" and r.stage == "plan":  # can't reach that one: try the next one seen
            o = next((ob for oid, ob, c in w.known(self.skills.now()) if ob.label == label and oid not in tried
                      and ob.station == station and c >= w.persona.memory.forget_threshold), None)
            if o is None:
                break
            tried.add(o.object_id)
            r = step("pick", {"item": o.object_id})
        r = self._pick_again(r, label, station, step)
        if not r.ok:
            return unsure(r)
        held = w.holding
        if self.deliver == "bin":  # the job is throwing things away: discard drives to the bin
            r = step("discard", {"item": held})
            where = (r.data or {}).get("where")
            if r.status == "failed" and r.stage == "check" and where in RETRY_WHERE:
                # the drop check saw it back on the table (missed the bin, or the hand never took it): a fresh
                # look and one more go, as the Rookie does after a miss -- once
                r = step("look", {"place": station})
                if not r.ok:
                    return unsure(r)
                r = step("pick", {"item": label})
                if not r.ok:
                    return unsure(r)
                held = w.holding
                r = step("discard", {"item": held})
        else:
            r = step("go_to", {"place": self.tray_at if self.deliver == TRAY else self.deliver})
            if not r.ok:
                return unsure(r)
            r = step("place", {"item": held, "where": self.deliver})
        if not r.ok:
            return unsure(r)
        d = r.data or {}
        checked = {k: d[k] for k in ("checked", "check", "verdict", "truth") if k in d}
        return Receipt(tool="fetch", args={"item": item}, status="done",
                       say=f"{held} {dest_words(self.deliver)}" + (" (checked: seen there)." if d.get("checked") is True else
                                                                   " (should be: off the table and out of the hand, "
                                                                   "not seen in it)." if d.get("checked") == "partly" else
                                                                   f" ({d['truth']})." if d.get("truth") else "."),
                       data={"steps": steps, **checked})
