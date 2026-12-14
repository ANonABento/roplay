"""The person who answers the robot's read-back, and a fast dialogue bench for it (no motion, no twin).

`Person` is the realistic bench's simulated person (roplay.orchestrator.realistic_twin --readback) and this
module's. Its assumptions (docs/research/order_readback.md, "the simulated person"):

- Every item word the person says reaches the decider misheard at P_MISHEAR = 12.5 % (live STT menu words
  87.5 %, docs/voice_models.md), as another kind's word (the realistic bench's model) -- in the request AND in
  every correction. A correction can be misheard too.
- The person hears the read-back right (the TTS is clear) and notices a wrong word in it at P_NOTICE (0.9:
  an assumption, not measured; the doc gives 0.7 too). Not noticed -> "Yes." and the wrong order runs.
- A correction names only the wrong word(s) ("No, the cup, not the can.") half the time, the whole order again
  the other half (each word heard afresh: a right word can turn wrong).
- The decider writes the corrected order wrong at P_CALL_WRONG = 2.3 % per call (Gemma bake-off, the fast-food
  job: one word swapped for another kind's).
- "Yes" / "no" are heard right (short, common words; the voice loop dropping a too-short "yes" is a robot-day
  check, not modelled).
- "Did you mean the X?": yes if X is what they meant, else "No, the <word>." (misheard at 12.5 % again).

The dialogue bench runs the real Brain + toolbox + ReadBack (roplay.orchestrator.table_job.table_brain) with a
scripted decider for many orders, and measures how often the confirmed order is the intended one, how many
rounds it takes and how long the talk adds (`talk_seconds`: the voice's measured latencies, stated below).

    python -m roplay.orchestrator.readback_sim --n 4000 --items 3 --out results/readback_sim
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

POOL = ("can", "bottle", "paper cup", "cube", "sock roll")  # the realistic bench's kinds
P_MISHEAR = 0.125
P_CALL_WRONG = 0.023
P_NOTICE = 0.9
P_MISS_ITEM = 1 / 42  # the eyes miss an item on a look (43 labelled real looks)

# --- time per spoken exchange (s): the voice's measured numbers (docs/voice_models.md, 11-30 live turns) ----------
TTS_FIRST_S = 0.25  # Qwen3-TTS 1.7B first audio (an uncached line; the read-back is never cached)
SPEECH_WPS = 2.5  # words per second, robot and person (~150 wpm; lists with pauses are slower: an estimate)
GAP_S = 0.4  # the person's turn-taking gap before answering (typical conversational gap 0.2-0.5 s)
END_OF_TURN_S = 0.52  # board silence 224 ms + STT 140-190 + end-of-turn check / link 110-150 (11-30 live)
DECIDE_S = 0.4  # the decider writing an order (LLM first phrase 250-520 ms, 11-30 live)


def nwords(s: str) -> int:
    return len([w for w in s.replace(",", " ").split() if w.strip(".?!")])


def talk_seconds(dialogue: Sequence[Dict]) -> float:
    """The time the read-back adds to an order: per exchange, the robot's line (first audio + speech), the
    person's gap and answer, the end of their turn; + a decider call when the answer was a correction (the
    decider writes the order again). The first yes is followed by the decider's fetch call, which the order
    without a read-back makes too (no extra)."""
    t = 0.0
    for d in dialogue:
        t += (TTS_FIRST_S + nwords(d["robot"]) / SPEECH_WPS if d["robot"] else 0.0) + GAP_S \
            + nwords(d["person"]) / SPEECH_WPS + END_OF_TURN_S
        if d.get("verdict") in ("other", "again"):
            t += DECIDE_S
    return round(t, 2)


class Person:
    """The person at the table: wants `words` in that order, answers the read-back (module doc)."""

    def __init__(self, words: Sequence[str], rng: np.random.Generator, p_mishear: float = P_MISHEAR,
                 p_notice: float = P_NOTICE, p_call_wrong: float = P_CALL_WRONG, pool: Sequence[str] = POOL):
        self.words, self.rng = list(words), rng
        self.p_mishear, self.p_notice, self.p_call_wrong, self.pool = p_mishear, p_notice, p_call_wrong, list(pool)
        self.correction: Optional[List[str]] = None  # what the decider will write down for the last answer
        self.events: List[Dict] = []
        self.dialogue: List[Dict] = []

    def hear(self, w: str, when: str) -> str:
        """What the STT gives the decider for an item word the person says."""
        if self.rng.random() < self.p_mishear:
            other = [k for k in self.pool if k != w]
            x = other[int(self.rng.integers(len(other)))]
            self.events.append({"kind": "mishear", "said": w, "heard": x, "when": when})
            return x
        return w

    def request(self) -> List[str]:
        """The order the decider writes down from the request."""
        return [self.hear(w, "request") for w in self.words]

    def _decider_writes(self, items: List[str]) -> List[str]:
        if self.rng.random() < self.p_call_wrong and items:
            i = int(self.rng.integers(len(items)))
            other = [k for k in self.pool if k != items[i]]
            bad = other[int(self.rng.integers(len(other)))]
            self.events.append({"kind": "decider_wrong", "meant": items[i], "wrote": bad, "when": "correction"})
            items = items[:i] + [bad] + items[i + 1:]
        return items

    def answer(self, robot_line: str, pending) -> str:
        """The person's answer to what the robot just said (`pending`: the read-back's Pending)."""
        self.correction = None
        items = list(pending.items)
        if pending.asked == "seen":
            if pending.fix:  # "did you mean the X?"
                (w, sug), = pending.fix.items()
                i = items.index(w) if w in items else -1
                meant = self.words[i] if 0 <= i < len(self.words) else None
                if meant == sug:
                    return self._say(robot_line, "Yes.")
                if meant is None:
                    return self._say(robot_line, "Yes.")
                fixed = items[:i] + [self.hear(meant, "correction")] + items[i + 1:]
                self.correction = self._decider_writes(fixed)
                return self._say(robot_line, f"No, the {meant}.")
            # "what should I take instead (of the w)?": the word they meant there (maybe the same: they insist)
            w = pending.about if pending.about in items else next((x for x in items if x not in self.words), items[0])
            i = items.index(w)
            meant = self.words[i] if i < len(self.words) else w
            fixed = items[:i] + [self.hear(meant, "correction")] + items[i + 1:]
            self.correction = self._decider_writes(fixed)
            return self._say(robot_line, f"The {meant}.")
        wrong = [i for i, (a, b) in enumerate(zip(items, self.words)) if a != b] + \
            list(range(min(len(items), len(self.words)), max(len(items), len(self.words))))
        if not wrong:
            return self._say(robot_line, "Yes.")
        if self.rng.random() >= self.p_notice:
            self.events.append({"kind": "not_noticed", "read_back": items})
            return self._say(robot_line, "Yes.")
        if self.rng.random() < 0.5 and len(items) == len(self.words):  # only the wrong one(s)
            fixed = [self.hear(self.words[i], "correction") if i in wrong else items[i] for i in range(len(items))]
            said = "No, " + " and ".join(f"the {self.words[i]}" for i in wrong) + \
                   (f", not the {items[wrong[0]]}." if len(wrong) == 1 else ".")
        else:  # the whole order again
            fixed = [self.hear(w, "correction") for w in self.words]
            said = "No: " + ", ".join(f"the {w}" for w in self.words) + "."
        self.correction = self._decider_writes(fixed)
        return self._say(robot_line, said)

    def _say(self, robot: str, person: str) -> str:
        self.dialogue.append({"robot": robot, "person": person})
        return person


# --- the dialogue bench ----------------------------------------------------------------------------------------
_LIB = None


class _Skills:
    """Just enough for the brain (nothing here moves: the bench stops at the confirmed order)."""
    at = None

    def __init__(self):
        global _LIB
        if _LIB is None:
            from roplay.skills import load_library

            _LIB = load_library()
        self.lib = _LIB
        self.said: List[str] = []

    def now(self):
        return 0.0

    def say(self, text):
        from roplay.storage.schemas import Receipt

        self.said.append(text.strip())
        return Receipt(tool="say", status="done", say="said")


def _table(kinds: Sequence[str]):
    from roplay.sim.tabletop import KINDS, ItemMeas, TabletopMeas, load

    base = load(str(Path(__file__).resolve().parents[2] / "data" / "robot" / "a4" / "demo_table.yaml"))
    items = []
    for i, k in enumerate(kinds):
        shape, dims, mass = KINDS[k]
        items.append(ItemMeas(name=f"{k.replace(' ', '_')}_{i}", kind=k, shape=shape, dims=list(dims), x=0.6,
                              y=-0.2 + 0.1 * i, yaw=0.0, mass=mass))
    return base.model_copy(update={"items": items})


def one_order(rng: np.random.Generator, n_items: int = 3, readback: bool = True, seen: bool = True,
              single: bool = True, persona: str = "rookie", p_notice: float = P_NOTICE, max_answers: int = 8,
              ask_unseen: bool = False) -> Dict:
    """One order through the brain: the request, the read-back rounds, until confirmed (or not). Returns what
    was intended, what was confirmed, the dialogue and its time."""
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.orchestrator.readback import Seen, similar
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.table_job import table_brain

    kinds = [str(k) for k in rng.permutation(POOL)]
    words, clutter = kinds[:n_items], kinds[n_items:n_items + int(rng.integers(1, 3))]
    on_table = words + clutter
    person = Person(words, rng, p_notice=p_notice)
    state = {"first": person.request(), "done": False}

    def decide(msgs):
        tb = ref["tb"]
        if not tb.world.order.items and state["first"] is not None:
            first, state["first"] = state["first"], None
            return Decision("Sure.", "order", {"items": ", ".join(first)})
        if person.correction is not None:
            c, person.correction = person.correction, None
            return Decision("Got it.", "order", {"items": ", ".join(c)})
        return Decision("Okay.")  # (confirmed: the real decider fetches here; this bench stops)

    ref: Dict = {}
    b = table_brain(_table(on_table), persona, _Skills(), ScriptedDecider(decide), Ears(), readback=readback)
    tb = ref["tb"] = b.tb
    tb.open_menu = True  # the live session's open menu (the eyes decide what's there), as the realistic bench
    rb = tb.readback
    if rb is not None:
        rb.single, rb.ask_unseen = single, ask_unseen
        if seen:
            def look(ws, cands):  # the eyes: a word is seen if a kind on the table is it (each item missed at 1/42)
                vis = [k for k in on_table if rng.random() >= P_MISS_ITEM]
                out = {}
                for w in ws:
                    if w in vis:
                        out[w] = Seen(True)
                    else:
                        sug = next((c for c in similar(w, POOL) if c in vis and c not in ws), None)
                        out[w] = Seen(False, sug)
                return out
            rb.seen = look
    request = "Put the " + ", the ".join(words) + " in the bin, please."
    t = b.hear(request)
    n = 0
    while rb is not None and n < max_answers:
        if rb.pending is not None:
            p = rb.pending
            t = b.hear(person.answer(p.said, p))
            person.dialogue[-1]["verdict"] = t.readback
        elif t.readback in ("give_up", "no"):  # "say it again, slowly": the whole request again (heard afresh)
            state["first"] = [person.hear(w, "again") for w in words]
            person.dialogue.append({"robot": "", "person": request, "verdict": "again"})
            t = b.hear(request)
        else:
            break
        n += 1
    confirmed = list(tb.world.order.items) if (rb is None or rb.pending is None) else []
    return {"words": words, "on_table": on_table, "confirmed": confirmed, "right": confirmed == words,
            "wrong_items": len([c for c in confirmed if c not in words]),
            "rounds": sum(1 for e in (rb.log if rb else []) if e["what"] == "read back"),
            "dialogue": person.dialogue, "talk_s": talk_seconds(person.dialogue), "events": person.events,
            "said": [x for x in tb.skills.said]}


def bench(n: int, n_items: int, seed: int = 0, **kw) -> Dict:
    rng = np.random.default_rng(seed)
    res = [one_order(rng, n_items, **kw) for _ in range(n)]
    right = sum(r["right"] for r in res)
    words_right = sum(sum(1 for a, b in zip(r["confirmed"], r["words"]) if a == b) for r in res)
    talk = np.array([r["talk_s"] for r in res])
    return {"n": n, "items": n_items, **kw, "order_right": right / n, "words_right": words_right / (n * n_items),
            "wrong_item_orders": sum(1 for r in res if r["wrong_items"]) / n,
            "unconfirmed": sum(1 for r in res if not r["confirmed"]) / n,
            "rounds_mean": float(np.mean([r["rounds"] for r in res])),
            "rounds_max": int(max(r["rounds"] for r in res)),
            "talk_s_median": float(np.median(talk)), "talk_s_mean": float(np.mean(talk)),
            "talk_s_p90": float(np.percentile(talk, 90)), "examples": res[:0]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    for items in (1, 3):
        for cfg in ({"readback": False}, {"readback": True, "seen": False}, {"readback": True, "seen": True},
                    {"readback": True, "seen": True, "ask_unseen": True},
                    {"readback": True, "seen": False, "p_notice": 0.7}, {"readback": True, "seen": True, "p_notice": 0.7}):
            r = bench(a.n, items, **cfg)
            rows.append(r)
            print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "summary.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
