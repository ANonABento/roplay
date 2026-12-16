"""Voice end to end in the twin session (nav4): what a person says -> the brain's reply as a model writes it (each
dialect: the server's tool_calls, Gemma 4's native call, Qwen's <tool_call>, a call written on a line) -> the voice's own
parse (DecisionStream / dialects) -> the nav tool -> the twin base -> what the robot says (the receipt, then the
job's end off the turn). Stop words go the voice loop's way (`is_stop` -> BrainVoice.stop_heard; other words while a
job runs -> its barge-in rule).

The twin: the social session's brain (`nav_stop_bench.nav_brain`'s), the booth venue's kinematic base
(`nav_lane.twin_driver`) with a scripted walker (follow) and people standing in the way (blocked), a Finder on the
same base with a scripted head look (items on the booth's stations; a look sees what is within LOOK_REACH and the
camera's half view), and pass_me's pick as a stand-in for demo 2's fetch / hand_over (the social twin lane has no
arm table: the stand-in picks only an item the base stands by). The brain's *choice* of tool is scripted here
(`SCRIPT`: the call a model should make for each line); a live model takes its place with --url (an
OpenAI-compatible server, e.g. the Thor's Edge-LLM), graded the same way.

    python -m roplay.social.nav_voice_twin [--dialect all|tool_calls|gemma|qwen|line] [--url URL --model M] [--out F]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from roplay.orchestrator.decider import Decision, DecisionStream, _names
from roplay.storage.schemas import Receipt

SPEEDUP = 20.0  # twin wall clock (a 2 m drive at 0.3 m/s in ~0.3 s; a stop word still lands mid-drive)
JOB_WAIT_S = 30.0  # s wall: a job's end is waited for at most this long
STOP_AFTER_S = 0.15  # s wall after a go_to starts before the scripted stop word (mid-drive at SPEEDUP)
LOOK_REACH = 2.2  # m: the twin's look sees an item this far (find.NEAR_M's twin detector range, 2.2-3.5 m: the low end)
HALF_FOV = math.radians(92.0 / 2)  # rad: the head colour camera (twin_drive.HALF_FOV)
PICK_REACH = 1.0  # m: the pick stand-in picks an item this near the base (a table's dock spot to its far edge)
ITEM_AHEAD = 0.5  # m: items stand this far ahead of their station's stand spot (on its table)
DIALECTS = ("tool_calls", "gemma", "qwen", "line")
PARSER = {"tool_calls": "auto", "gemma": "gemma4", "qwen": "qwen", "line": "auto"}  # the model's own dialect

# The items on the booth (station -> items) and the scripted people.
ITEMS = {"shelf": ["soda can"], "drinks": ["mug"]}


@dataclass
class Line:
    """One utterance: what is said, the call a model should make (None: no tool; "stop": the stop word path), the
    words the robot must say (regexes over the receipt + the end line), and what the twin does meanwhile."""
    said: str
    tool: Optional[str]
    args: Dict[str, str] = field(default_factory=dict)
    reply: str = ""  # the model's own words before the call
    expect: Sequence[str] = ()
    setup: Optional[str] = None  # walker_stops / walker_vanishes / blocker / clear
    canon: Dict[str, str] = field(default_factory=dict)  # the args as the schema's enum has them: what a model
    #   writing the call into its text must use (the speech rule drops a written call off the enum; the server's
    #   structured calls and Gemma's native ones reach the toolbox, which resolves the words people use)
    text_dropped: bool = False  # a call written into the text with this off-enum place is dropped by the speech rule
    #   (dialects.valid_args): no tool, nothing said -- graded as that, a finding for the dialects (nav4 report)
    then_stop: Optional[str] = None  # a stop word said STOP_AFTER_S after this line (mid-job)


SHELF, BURGERS, TRASH, DRINKS = ({"place": n} for n in ("shelf", "burgers", "trash", "drinks"))
SCRIPT: List[Line] = [
    Line("Go to the drink shelf.", "go_to", {"place": "the drink shelf"}, "Sure.",
         [r"On my way to the shelf\.", r"I'm at the shelf\."], canon=SHELF),
    Line("Come back.", "come_back", {}, "Coming.", [r"Coming back\.", r"I'm back\."]),
    Line("Can you head over to the burger station?", "go_to", {"place": "burger station"}, "",
         [r"On my way to the burgers\.", r"I'm at the burgers\."], canon=BURGERS),
    Line("Remember this as the grill corner.", "remember_place", {"name": "grill corner"}, "",
         [r"Got it: this is the grill corner\."]),
    Line("Take me to the fries.", "go_to", {"place": "fries"}, "", [r"On my way to the fries\.", r"I'm at the fries\."]),
    Line("Now go to the grill corner.", "go_to", {"place": "grill corner"}, "",
         [r"On my way to the grill corner\.", r"I'm at the grill corner\."]),
    Line("Go to the moon.", "go_to", {"place": "the moon"}, "",
         [r"I don't know a place called '?moon'?\. I know: .*grill corner"], text_dropped=True),
    Line("Follow me.", "follow", {}, "", [r"Following you\."], setup="walker_stops", then_stop="Stop."),
    Line("Follow me, please.", "follow", {}, "", [r"Following you\.", r"I lost you, so I'll wait here\."],
         setup="walker_vanishes"),
    Line("Come back.", "come_back", {}, "", [r"Coming back\.", r"I'm back\."]),
    Line("Go to the trash.", "go_to", {"place": "trash"}, "",
         [r"On my way to the trash\.", r"I stopped on the way to the trash: .*person"], setup="blocker"),
    Line("Go to the bin.", "go_to", {"place": "bin"}, "", [r"On my way to the trash\.", r"I'm at the trash\."],
         setup="clear", canon=TRASH),
    Line("Head to the drinks table.", "go_to", {"place": "drinks table"}, "", [r"On my way to the drinks\."],
         then_stop="Wait.", canon=DRINKS),
    Line("Find the soda can.", "find", {"object": "soda can", "where": "anywhere"}, "",
         [r"Let me look for the soda can\.", r"The soda can is at the shelf\."]),
    Line("Where's the ketchup?", "find", {"object": "ketchup", "where": "anywhere"}, "Let me check.",
         [r"Let me look for the ketchup\.", r"I couldn't find the ketchup"]),
    Line("Find my mug, it's on the drinks table.", "find", {"object": "mug", "where": "drinks table"}, "",
         [r"Let me look for the mug\.", r"The mug is at the drinks\."], canon={"where": "drinks"}),
    Line("Pass me the soda can.", "pass_me", {"object": "soda can"}, "",
         [r"Let me get the soda can\.", r"Here's the soda can\."]),
    Line("Could you bring me the unicorn?", "pass_me", {"object": "unicorn"}, "",
         [r"Let me get the unicorn\.", r"I couldn't find the unicorn"]),
    Line("Remember this spot as the window.", "remember_place", {"name": "window"}, "",
         [r"Got it: this is the window\."]),
    Line("Go to the counter.", "go_to", {"place": "counter"}, "", [r"I'm at the counter\."]),
    Line("Go back to the window.", "go_to", {"place": "window"}, "",
         [r"On my way to the window\.", r"I'm at the window\."]),
    Line("Follow me.", "follow", {}, "", [r"Following you\."], setup="walker_stops", then_stop="Stop following me."),
    Line("Come back here.", "come_back", {}, "", [r"Coming back\.", r"I'm back\."]),
    Line("Thanks, that's all.", None, {}, "You're welcome!", [r"You're welcome!"]),
]


# --- the model's reply in a dialect ---------------------------------------------------------------------------------
def raw_reply(line: Line, dialect: str, i: int = 0) -> dict:
    """The assistant message a model of `dialect` writes for this line (OpenAI shape)."""
    from roplay.models.dialect_check import _gemma_call, _line_call, _qwen_call

    if line.tool in (None, "stop"):
        return {"role": "assistant", "content": line.reply}
    if dialect == "tool_calls":
        return {"role": "assistant", "content": line.reply,
                "tool_calls": [{"id": f"call_{i}", "type": "function",
                                "function": {"name": line.tool, "arguments": json.dumps(line.args)}}]}
    call = {"gemma": _gemma_call, "qwen": _qwen_call}.get(dialect)
    text = call(line.tool, line.args) if call else _line_call(line.tool, {**line.args, **line.canon}, i)
    return {"role": "assistant", "content": (line.reply + "\n" if line.reply else "") + text}


RECEIPT = re.compile(r"^\[(\w+)\]\s*(.*?)(?:\n\[state\].*)?$", re.S)


class DialectDecider:
    """The scripted model: the person's line -> SCRIPT's call written in `dialect`, parsed the voice's own way
    (DecisionStream with the model's dialect, as OpenAIDecider streams a server's reply); a tool's result -> the
    receipt's words relayed as they are (an honest model)."""

    def __init__(self, dialect: str, script: Sequence[Line] = SCRIPT):
        self.kind, self.dialect = dialect, PARSER[dialect]
        self.by_said = {ln.said: ln for ln in script}
        self.i = 0
        self.offered: List[List[str]] = []  # the tool names in each person turn's request

    def _msg(self, messages: List[dict]) -> dict:
        last = messages[-1]
        if last.get("role") == "tool":
            m = RECEIPT.match(str(last.get("content") or ""))
            return {"role": "assistant", "content": m.group(2).strip() if m else ""}
        text = last["content"] if isinstance(last["content"], str) else last["content"][-1]["text"]
        said = text.split(": ", 1)[-1] if ": " in text and text.split(": ", 1)[0].istitle() else text
        line = self.by_said.get(said) or next((ln for s, ln in self.by_said.items() if s in text), None)
        self.i += 1
        return raw_reply(line, self.kind, self.i) if line else {"role": "assistant", "content": ""}

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        from roplay.models.dialects import dialect

        return dialect(self.dialect).parse_message(self._msg(messages), _names(tools))

    def stream(self, messages: List[dict], tools: List[dict], max_sentences: int = 3, soft_chars: int = 160):
        if messages[-1].get("role") != "tool":
            self.offered.append(sorted(_names(tools)))  # what a live model would have been offered on this turn
        msg = self._msg(messages)
        calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        pieces = [content[k:k + 7] for k in range(0, len(content), 7)] or [""]  # streamed in 7-char chunks
        chunks = [{"choices": [{"delta": {"content": p}}]} for p in pieces]
        if calls:
            chunks.append({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": calls[0]["id"], "function": calls[0]["function"]}]}}]})
        return DecisionStream(iter(chunks), max_sentences, soft_chars, tool_names=_names(tools), dialect=self.dialect)


# --- the twin world: walkers, blockers, the look, the pick -----------------------------------------------------------
class TwinWorld:
    def __init__(self, driver, places, venue):
        self.d, self.places, self.venue = driver, places, venue
        self.items: Dict[str, Tuple[float, float, float]] = {}
        for st, names in ITEMS.items():
            s = venue.stations[st].stand
            for n in names:
                self.items[n] = (s.x + ITEM_AHEAD * math.cos(s.yaw), s.y + ITEM_AHEAD * math.sin(s.yaw), 0.9)
        self.looks = 0

    # people
    def walker_stops(self) -> None:
        from roplay.runtime.navigation.twin_drive import Walker

        x, y, th = self.d.base.pose
        ahead = lambda m: (x + m * math.cos(th), y + m * math.sin(th))  # noqa: E731
        self.d.walker = Walker([ahead(1.5), ahead(2.5)], speed=1.0, start_s=0.5)
        self.d.people = None

    def walker_vanishes(self) -> None:
        self.walker_stops()
        self.d.walker.hidden = [(0.6, 1e9)]

    def blocker(self) -> None:
        """Someone standing on the way to the trash for good (the vendor's guard holds, then gives up)."""
        from roplay.sim.robot import plan_path

        s = self.venue.stations["trash"].stand
        a = self.d.base.pose
        mid = ((a[0] + s.x) / 2.0, (a[1] + s.y) / 2.0)
        try:
            path = plan_path(self.venue, (a[0], a[1]), (s.x, s.y))
            mid = tuple(path[len(path) // 2][:2]) if path is not None and len(path) else mid
        except Exception:  # noqa: BLE001 -- the straight line's middle
            pass
        self.d.people = lambda t, p=mid: [p]

    def clear(self) -> None:
        self.d.people = None

    # the head look (find)
    def look(self, yaw: float, pitch: float):
        import numpy as np

        from roplay.runtime.navigation.landmarks import Sighting

        self.looks += 1
        x, y, th = self.d.base.pose
        out = []
        for n, (ix, iy, iz) in self.items.items():
            rng = math.hypot(ix - x, iy - y)
            bearing = math.atan2(iy - y, ix - x) - th - yaw
            if rng <= LOOK_REACH and abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= HALF_FOV:
                out.append(Sighting(n, np.zeros((1, 2), int), iz, 0.9, time.monotonic(), (x, y), "item", (ix, iy, iz)))
        return out

    def goto(self, pose, cancel) -> str:
        return self.d.go_to(tuple(pose), cancel).status

    def turn(self, yaw, cancel) -> str:
        x, y, _ = self.d.base.pose
        return self.d.go_to((x, y, yaw), cancel).status

    # the pick stand-in (demo 2's fetch / hand_over)
    def pick(self, name: str, args: Dict[str, str]) -> Receipt:
        if name == "fetch":
            it = self.items.get(args.get("item", ""))
            x, y, _ = self.d.base.pose
            if it is None or math.hypot(it[0] - x, it[1] - y) > PICK_REACH:
                return Receipt(tool=name, args=args, status="failed", say="it isn't within reach")
            return Receipt(tool=name, args=args, status="done", say=f"Got the {args['item']}.")
        if name == "hand_over":
            return Receipt(tool=name, args=args, status="done", say="Here you go.")
        return Receipt(tool=name, args=args, status="refused", say=f"no {name}")


def session(dialect: str, decider=None, speedup: float = SPEEDUP):
    """The social brain + nav tools on the booth twin, with the Finder and the pick stand-in."""
    from roplay.runtime.navigation.find import Finder
    from roplay.runtime.navigation.object_memory import ObjectMemory
    from roplay.social import nav_lane
    from roplay.social.nav_stop_bench import nav_brain

    b, tools, d = nav_brain("ceiling", speedup=speedup)
    dec = decider or DialectDecider(dialect)
    b.decider = dec
    venue = d.venue
    w = TwinWorld(d, tools.places, venue)
    tools.finder = Finder(ObjectMemory(), tools.places, w.goto, w.look, lambda: d.base.pose, ask=None, turn=w.turn)
    tools.pick = w.pick
    nav_lane.refresh_specs(b, tools)
    b.tb.offered.update({k: v for k, v in nav_lane.specs_for(tools).items() if k not in b.tb.offered})
    b.tb.specs.update({k: v for k, v in nav_lane.specs_for(tools).items() if k not in b.tb.specs})
    return b, tools, d, w, dec


@dataclass
class Graded:
    said: str
    want_tool: Optional[str]
    got_tool: Optional[str]
    got_args: Dict[str, str]
    spoken: List[str]
    ok_tool: bool
    ok_said: bool
    missing: List[str]
    wall_s: float


def run(dialect: str = "tool_calls", script: Sequence[Line] = SCRIPT, decider=None, speedup: float = SPEEDUP,
        log: Callable[[str], None] = lambda s: None) -> Dict:
    """Say every line in turn in one session; grade each: the right tool (as parsed by the voice) and the robot's
    words (receipt + end line) matching the line's regexes."""
    from roplay.voice import brain_link
    from roplay.voice.brain_link import BrainVoice
    from roplay.voice.loop import is_stop

    b, tools, d, w, dec = session(dialect, decider, speedup)
    spoken: List[str] = []
    lock = threading.Lock()

    def hear(s: str) -> None:
        with lock:
            spoken.append(s.strip())
    brain_link.set_off_turn_speaker(hear)
    bv = BrainVoice(b)
    rows: List[Graded] = []
    try:
        for ln in script:
            if ln.setup:
                getattr(w, ln.setup)()
            t0 = time.monotonic()
            n0 = len(spoken)
            calls0 = len(b.tb.log)
            o0 = len(getattr(dec, "offered", []))
            if is_stop(ln.said):
                bv.stop_heard(ln.said)
            else:
                reply = "".join(bv.stream(ln.said))
                if reply.strip():
                    hear(reply)
            if ln.then_stop:
                time.sleep(STOP_AFTER_S)
                if is_stop(ln.then_stop):
                    bv.stop_heard(ln.then_stop)
                else:
                    r2 = "".join(bv.stream(ln.then_stop))
                    if r2.strip():
                        hear(r2)
            tools.wait(JOB_WAIT_S)
            time.sleep(0.05)  # the end line's off-turn say
            new_calls = [r for r in b.tb.log[calls0:]]
            got = next((r for r in new_calls), None)
            got_tool = got.tool if got is not None else None
            said = spoken[n0:]
            text = " ".join(said)
            dropped = ln.text_dropped and dialect == "line"
            missing = [p for p in ln.expect if not re.search(p, text)] if not dropped else ([text] if text else [])
            ok_tool = got_tool == (None if dropped else ln.tool)
            offered = (getattr(dec, "offered", [])[o0:o0 + 1] or [None])[0]
            if offered is not None and ln.tool and not is_stop(ln.said) and ln.tool not in offered:
                ok_tool = False  # a model wouldn't have been offered it (the scripted call ran anyway)
                missing.append(f"{ln.tool} not offered: {offered}")
            rows.append(Graded(ln.said, ln.tool, got_tool, dict(got.args) if got is not None else {}, said, ok_tool,
                               not missing, missing, round(time.monotonic() - t0, 2)))
            log(f"{'ok ' if ok_tool and not missing else 'BAD'} {ln.said!r} -> {got_tool} {said}")
    finally:
        brain_link.set_off_turn_speaker(None)
        close = getattr(d, "close", None)
        if callable(close):
            close()
    ok = sum(r.ok_tool and r.ok_said for r in rows)
    return {"dialect": dialect, "lines": len(rows), "ok": ok, "tool_ok": sum(r.ok_tool for r in rows),
            "said_ok": sum(r.ok_said for r in rows), "looks": w.looks,
            "rows": [r.__dict__ for r in rows]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dialect", default="all", choices=("all",) + DIALECTS)
    ap.add_argument("--url", default=None, help="a live model instead of the script (OpenAI-compatible chat URL)")
    ap.add_argument("--model", default="local")
    ap.add_argument("--parser", default="auto", help="with --url: the model's dialect (configs/models.yaml)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = []
    if args.url:
        from roplay.orchestrator.decider import OpenAIDecider

        dec = OpenAIDecider(url=args.url, model=args.model, timeout=120.0)
        dec.dialect = args.parser
        out.append(run("live", decider=dec, log=print))
    else:
        for dl in (DIALECTS if args.dialect == "all" else (args.dialect,)):
            out.append(run(dl, log=print))
    print(json.dumps([{k: v for k, v in r.items() if k != "rows"} for r in out], indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    return 0 if all(r["ok"] == r["lines"] for r in out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
