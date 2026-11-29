"""The tools the decider calls, and the receipts it gets back.

The LLM never moves joints or picks coordinates: it names places, items and styles from short
lists built from the current state. Bad names are refused with a receipt that lists the
valid ones, and nothing moves. The work is done by a `Skills` backend (the twin's
`SimSkills` now, the real robot's later), which returns receipts; the world state is updated
from those receipts only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from roplay.orchestrator.world import WorldState
from roplay.storage.schemas import PerceivedObject, Receipt

CANCEL = {"", "none", "nothing", "cancel", "cancelled"}
PLACE_STYLES = {"neat": "quick_place", "firm": "firm_drop_on_tray"}
HANDOVER_STYLES = {"slide": "slide_tray_forward", "assertive": "slide_tray_forward_assertive"}
TRAY = "tray"
PERSONA_ARGS = ("place_style", "handover_style")  # filled from the persona; not shown to the decider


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
    ToolSpec("go_to", "Drive to a place and dock at it (fetch, place and hand_over already drive; use this to recover).",
             (Arg("place", "place", "where to go"),)),
    ToolSpec("pick", "Pick up an item (by id, or a word for it). fetch already picks; use this to recover.",
             (Arg("item", "item", "item id or word"),)),
    ToolSpec("place", "Put the item in your hand down (drives to the tray at the counter if needed).", (
        Arg("item", "item", "the item in your hand"), Arg("where", "where", "tray, or a place"),
        Arg("style", "place_style", "neat = set down; firm = short controlled drop"))),
    ToolSpec("discard", "Throw the item in your hand in the bin.", (Arg("item", "item", "the item in your hand"),)),
    ToolSpec("hand_over", "Slide the tray to the customer (drives to the counter if needed).", (Arg("style", "handover_style", "slide or assertive"),)),
    ToolSpec("recall", "Where did you last see an item?", (Arg("item", "item", "item id or word"),)),
    ToolSpec("order", "Write down what the customer wants now (replaces the order; items='none' cancels it).",
             (Arg("items", "menu_list", "menu words, comma separated"),)),
    ToolSpec("fetch", "Routine: get an item from its station onto the tray (go, look, pick, come back, place).",
             (Arg("item", "menu", "a menu word"),)),
    ToolSpec("say", "Say something to the customer.", (Arg("text", "text", "what to say"),)),
    ToolSpec("act", "Play a body-language clip.", (Arg("clip", "clip", "clip name"),)),
)


class ToolBox:
    def __init__(self, world: WorldState, skills: Skills, clips: Sequence[str] = (),
                 on_receipt: Optional[Callable[[Receipt], None]] = None,
                 menu: Optional[Mapping[str, str]] = None, stock: Optional[Mapping[str, str]] = None):
        """menu: menu word -> item label (the role's menu); stock: item label -> the station it's
        kept at (from the venue) -- what the fetch routine needs to know where to go."""
        self.world, self.skills = world, skills
        self.clips = list(clips)
        self.menu = {k.lower(): v for k, v in (menu or {}).items()}
        self.stock = dict(stock or {})
        self.specs: Dict[str, ToolSpec] = {t.name: t for t in TOOLS}
        self.log: List[Receipt] = []
        self.on_receipt = on_receipt

    # --- for the LLM -------------------------------------------------------------
    def choices(self, kind: str) -> Optional[List[str]]:
        w, now = self.world, self.skills.now()
        if kind == "place":
            return list(w.places)
        if kind == "where":
            return [TRAY] + list(w.places)
        if kind == "item":
            return [oid for oid, _, _ in w.known(now)] + ([w.holding] if w.holding else [])
        if kind == "place_style":
            return list(PLACE_STYLES)
        if kind == "handover_style":
            return list(HANDOVER_STYLES)
        if kind == "clip":
            return self.clips or None
        if kind == "menu":
            return list(self.menu) or None
        return None

    def schemas(self, exclude: Sequence[str] = ("say",)) -> List[dict]:
        """Function-calling schemas (OpenAI / llama.cpp style). Places, styles and clips are
        enums; items stay free text (a word like "fries" is allowed and resolved). `say` is left
        out by default: the decider speaks in its reply text, so speech and action come from one
        call and can't disagree (a 4B model given a say tool looped on it)."""
        out = []
        for t in TOOLS:
            if t.name in exclude:
                continue
            props, req = {}, []
            for a in t.args:
                if a.kind in PERSONA_ARGS:  # the persona chooses these, not the LLM
                    continue
                p = {"type": "string", "description": a.desc}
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
        r = self._call(name, args)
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
                                                   "else or tell the customer."})
        self.log.append(r)
        if self.on_receipt:
            self.on_receipt(r)
        return r

    def _refuse(self, name: str, args, say: str) -> Receipt:
        return Receipt(tool=name, args=dict(args), status="refused", say=say)

    def _call(self, name: str, args: Dict[str, str]) -> Receipt:
        w, now = self.world, self.skills.now()
        spec = self.specs.get(name)
        if spec is None:
            return self._refuse(name, args, f"No tool {name!r}. Tools: {', '.join(self.specs)}.")
        for a in spec.args:
            if a.name not in args and a.kind not in PERSONA_ARGS:
                return self._refuse(name, args, f"{name} needs {a.name!r}.")
            ch = self.choices(a.kind)
            if a.name in args and ch is not None and a.kind not in ("item", "menu") and args[a.name] not in ch:
                return self._refuse(name, args, f"No {a.kind.replace('_', ' ')} {args[a.name]!r}. Choose: {', '.join(ch)}.")

        if name == "order":
            return self._order(args["items"])
        if name == "fetch":
            word = self._menu_word(args["item"])
            if word is None:
                return self._refuse(name, args, f"Not on the menu: {args['item']}. Menu: {', '.join(self.menu)}.")
            o = w.order
            if not o.items:  # fetched before writing it down: write it down
                o.items, o.served = [word], False
            elif o.served:
                return self._refuse(name, args, "That order was handed over. If the customer wants something new, "
                                                "call order first.")
            elif word not in o.items:
                return self._refuse(name, args, f"{word} isn't in the order ({', '.join(o.items)}). If the customer "
                                                "wants it, call order with the full order first.")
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
            if w.at != "counter":  # the tray is always at the counter: drive there first
                r = self.call("go_to", {"place": "counter"})
                if not r.ok:
                    return r
            style = args.get("style") or next((k for k, v in HANDOVER_STYLES.items()
                                               if v == w.persona.execution.preferred_handover_skill), "slide")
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
            r = self.skills.pick(o)
            r.args = {"item": o.object_id}
            if r.ok:
                w.holding = o.object_id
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
            return r
        where = args["where"]
        style = args.get("style") or ("firm" if w.persona.execution.preferred_place_skill == PLACE_STYLES["firm"] else "neat")
        at = "counter" if where == TRAY else where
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
        return r

    # --- order + routines ---------------------------------------------------------------
    def _menu_word(self, w: str) -> Optional[str]:
        w = w.strip().lower()
        for cand in (w, w[:-1] if w.endswith("s") else w, w + "s"):
            if cand in self.menu:
                return cand
        return None

    def _order(self, items: str) -> Receipt:
        w = self.world
        if items.strip().lower().strip(".!") in CANCEL:  # the customer called it off
            if w.order.items:
                w.order.changes.append(f"{', '.join(w.order.items)} -> nothing")
                w.memory.record_interruption()
            w.order.items, w.order.served = [], False
            return Receipt(tool="order", status="done", say="Order cancelled."
                           + (f" You still hold {w.holding}." if w.holding else ""))
        words = [x for x in (t.strip() for t in items.replace(" and ", ",").split(",")) if x]
        got = [self._menu_word(x) for x in words]
        bad = [x for x, g in zip(words, got) if g is None]
        if bad or not got:
            return self._refuse("order", {"items": items}, f"Not on the menu: {', '.join(bad) or items}. "
                                                         f"Menu: {', '.join(self.menu)}.")
        new = [g for g in got if g]
        if w.order.items and new != w.order.items:
            w.order.changes.append(f"{', '.join(w.order.items)} -> {', '.join(new)}")
            w.memory.record_interruption()
        w.order.items = new
        w.order.served = False
        return Receipt(tool="order", status="done", say=f"Order: {', '.join(new)}.")

    def todo(self) -> str:
        """What's left of the order, from the world state (the harness keeps track so the decider
        doesn't have to): the item in hand, what still needs fetching, or the hand-over. How to deal
        with an item that's no longer wanted stays the decider's (the persona's) call."""
        w = self.world
        o = w.order
        if not o.items:
            return "take the order" if not w.holding else f"you hold {w.holding}; nothing is ordered"
        if o.served and not w.holding:
            return "nothing (order handed over)"
        word = lambda oid: self._menu_word(next((k for k, v in self.menu.items()
                                                 if oid in w.objects and w.objects[oid].label == v), "") or "")
        have = [word(i) for i in w.on_tray]
        missing = list(o.items)
        for h in have:
            if h in missing:
                missing.remove(h)
        if w.holding:
            hw = word(w.holding)
            if hw in missing:
                return f"place {w.holding} on the tray"
            return f"you hold {w.holding}, which is not (or no longer) in the order: deal with it"
        if missing:
            return f"fetch {missing[0]}" + (f" (then {', '.join(missing[1:])})" if missing[1:] else "")
        return "hand_over (everything ordered is on the tray)"

    def _fetch(self, item: str) -> Receipt:
        """go_to -> look -> pick (one retry) -> go_to counter -> place on the tray, in the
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
        p = w.persona.orchestrator
        if not (p.takes_shortcuts and known is not None):  # the Slacker trusts its memory
            r = step("look", {"place": station})
            if not r.ok:
                return unsure(r)
        r = step("pick", {"item": label})
        tried = {r.args.get("item")}
        while r.status == "failed" and r.stage == "plan":  # can't reach that one: try the next one seen
            o = next((ob for oid, ob, c in w.known(self.skills.now()) if ob.label == label and oid not in tried
                      and ob.station == station and c >= w.persona.memory.forget_threshold), None)
            if o is None:
                break
            tried.add(o.object_id)
            r = step("pick", {"item": o.object_id})
        if r.status == "failed" and p.double_checks:  # the Rookie looks again and retries
            step("look", {"place": station})
            r = step("pick", {"item": label})
        if not r.ok:
            return unsure(r)
        held = w.holding
        r = step("go_to", {"place": "counter"})
        if not r.ok:
            return unsure(r)
        r = step("place", {"item": held, "where": TRAY})
        if not r.ok:
            return unsure(r)
        return Receipt(tool="fetch", args={"item": item}, status="done", say=f"{held} on the tray.",
                       data={"steps": steps})
