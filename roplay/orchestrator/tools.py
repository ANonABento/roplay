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

PLACE_STYLES = {"neat": "quick_place", "firm": "firm_drop_on_tray"}
HANDOVER_STYLES = {"slide": "slide_tray_forward", "assertive": "slide_tray_forward_assertive"}
TRAY = "tray"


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
    ToolSpec("look", "Look at a place and update what you know is there.", (Arg("place", "place", "where to look"),)),
    ToolSpec("go_to", "Drive to a place and dock at it.", (Arg("place", "place", "where to go"),)),
    ToolSpec("pick", "Pick up an item (by id, or a word for it).", (Arg("item", "item", "item id or word"),)),
    ToolSpec("place", "Put the item in your hand down.", (
        Arg("item", "item", "the item in your hand"), Arg("where", "where", "tray, or a place"),
        Arg("style", "place_style", "neat = set down; firm = short controlled drop"))),
    ToolSpec("discard", "Throw the item in your hand in the bin.", (Arg("item", "item", "the item in your hand"),)),
    ToolSpec("hand_over", "Slide the tray to the customer.", (Arg("style", "handover_style", "slide or assertive"),)),
    ToolSpec("recall", "Where did you last see an item?", (Arg("item", "item", "item id or word"),)),
    ToolSpec("say", "Say something to the customer.", (Arg("text", "text", "what to say"),)),
    ToolSpec("act", "Play a body-language clip.", (Arg("clip", "clip", "clip name"),)),
)


class ToolBox:
    def __init__(self, world: WorldState, skills: Skills, clips: Sequence[str] = (),
                 on_receipt: Optional[Callable[[Receipt], None]] = None):
        self.world, self.skills = world, skills
        self.clips = list(clips)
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
        return None

    def schemas(self) -> List[dict]:
        """Function-calling schemas (OpenAI / llama.cpp style). Places, styles and clips are
        enums; items stay free text (a word like "fries" is allowed and resolved)."""
        out = []
        for t in TOOLS:
            props, req = {}, []
            for a in t.args:
                p = {"type": "string", "description": a.desc}
                ch = self.choices(a.kind)
                if ch and a.kind not in ("item",):
                    p["enum"] = ch
                props[a.name] = p
                if not (t.name == "place" and a.name == "style"):  # persona default
                    req.append(a.name)
            out.append({"type": "function", "function": {"name": t.name, "description": t.desc, "parameters": {
                "type": "object", "properties": props, "required": req}}})
        return out

    # --- calls ---------------------------------------------------------------------
    def call(self, name: str, args: Optional[Mapping[str, str]] = None) -> Receipt:
        args = {k: str(v) for k, v in (args or {}).items()}
        t0 = self.skills.now()
        r = self._call(name, args)
        if "at" in r.data and r.data["at"]:  # a skill that drove somewhere on its own (discard -> trash)
            self.world.at = r.data["at"]
        r.args = r.args or args
        r.t_start = r.t_start or t0
        r.t_end = r.t_end or self.skills.now()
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
            if a.name not in args and not (name == "place" and a.name == "style"):
                return self._refuse(name, args, f"{name} needs {a.name!r}.")
            ch = self.choices(a.kind)
            if a.name in args and ch is not None and a.kind not in ("item",) and args[a.name] not in ch:
                return self._refuse(name, args, f"No {a.kind.replace('_', ' ')} {args[a.name]!r}. Choose: {', '.join(ch)}.")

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
            if w.at != "counter":
                return self._refuse(name, args, "The tray is at the counter: go_to counter first.")
            r = self.skills.hand_over(HANDOVER_STYLES[args["style"]])
            if r.ok:  # the order is the customer's now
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
        item = args["item"]
        if item != w.holding and w.resolve(item, now)[0] is not None and w.resolve(item, now)[0].object_id != w.holding:
            return self._refuse(name, args, f"You're holding {w.holding}, not {item}.")
        o = w.objects[w.holding]
        if name == "discard":
            r = self.skills.discard(o)
            if r.ok:
                w.memory.record_discard(o.object_id)
                w.forget(o.object_id)
                w.holding = None
            return r
        where = args["where"]
        style = args.get("style") or ("firm" if w.persona.execution.preferred_place_skill == PLACE_STYLES["firm"] else "neat")
        if (where == TRAY and w.at != "counter") or (where != TRAY and w.at != where):
            at = "counter" if where == TRAY else where
            return self._refuse(name, args, f"{where} is at {at}; you're at {w.at or 'home'}: go_to {at} first.")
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
