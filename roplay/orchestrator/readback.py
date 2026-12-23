"""Order read-back: before anything moves, the robot says back what it understood and waits for a yes.

Demo 1 (voice pick-and-place into a bin). The STT gets ~1 item word in 8 wrong (live menu words 87.5 %,
docs/voice_models.md); on the realistic twin bench every misheard word cost the order's "three in a row"
(docs/research/demo1_realistic_bench.md). A person hears the mistake in a one-line read-back and fixes it.

The flow (docs/research/order_readback.md):

    person   "Put the bottle, the cube and the cup in the bin."
    decider  order(items="bottle, cube, cap")            <- one word misheard
    robot    "Bottle, then cube, then cap, okay?"         <- the harness says it; the turn ends; nothing moves
    person   "No, the cup."                               -> the decider: order(items="bottle, cube, cup")
    robot    "Bottle, then cube, then cup, okay?"
    person   "Yes."                                       -> confirmed: the decider fetches (the queue runs)

- **No motion without a yes.** While a read-back waits, every tool that acts on an order (fetch, pick, discard)
  is refused by the toolbox -- whatever the decider calls. Only the person's yes (`classify`: words, not the
  LLM) confirms. (`place` stays allowed: putting the item in the hand back where it was, when the person changed
  their mind mid-lift, undoes the old order; it reaches for nothing new.)
- **The harness speaks the read-back**, from the order the decider wrote down (no second LLM call, the same
  words every time), in the persona's phrasing (`line`). One short sentence.
- **Answers** (`ReadBack.answer`): yes -> confirmed (the decider goes on); a plain no -> the order is dropped and
  the robot asks what they want; anything else (a correction, a new list) -> the decider, which writes the order
  again -> a new read-back; nothing heard / only noises -> asked once more. After `MAX_ROUNDS` read-backs without
  a yes the order is dropped ("one at a time"). A yes more than `EXPIRE_S` after the read-back gets the read-back
  again, not motion -- unless it names the read-back's items itself ("Yes, the cube.").
- **What the eyes see** (`seen`, optional): checked in the background while the read-back is said and answered.
  At the yes, a word that matches nothing on the table gets "I don't see a cap. Did you mean the cup?" (the
  nearest-sounding word the eyes do see) instead of motion; yes to that swaps the word and confirms. A word the
  person names again after that question is taken as said (the fetch's own look still checks it).
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger("roplay.voice")

# a yes this long after the read-back is no yes to it: read it back again (the table, or their mind, may have changed)
EXPIRE_S = float(os.environ.get("ROPLAY_READBACK_EXPIRE_S", "30"))
MAX_ROUNDS = 3  # read-backs of one order corrected each time, then: dropped, "say it again, slowly" (a new order)
# Safety review 12-10 D8 (not decided: "moved to step 2, pre-planning"): read back WHILE starting -- the robot says the
# order as the arm begins, and a "no" or a correction holds the arm through the barge-in hook (A16), instead of waiting
# for a yes. Only when the session says the words are clear (`start_while`: every ordered word names exactly one
# thing on the table, the first one's pick rehearsed and ready); else the read-back asks first, as today.
# $ROPLAY_READBACK_WHILE_MOVING=1 turns it on; OFF by default until the user decides D8.
WHILE_MOVING = os.environ.get("ROPLAY_READBACK_WHILE_MOVING", "0").strip().lower() in ("1", "on", "true", "yes")
WHILE_LINE = "Okay: {items}."  # said as the arm starts (no question: a no or a correction stops it)
SEEN_WAIT_S = 3.0  # at the yes, wait at most this long for the background look of the ordered words
UNCLEAR_MAX = 1  # nothing usable heard: ask again this many times, then wait quietly
# tools that act on an order: refused while a read-back waits for its yes. Not `place`: setting the item in the
# hand back down where it was is undoing the old order (a change of mind mid-lift), not acting on the new one
MOTION_TOOLS = ("fetch", "pick", "discard", "hand_over")

YES_CORE = {"yes", "yeah", "yep", "yup", "yea", "ya", "ok", "okay", "sure", "right", "correct", "exactly",
            "perfect", "alright", "absolutely", "affirmative", "uhhuh", "mhm", "mmhmm", "fine", "good", "great",
            "cool", "aye", "indeed", "go"}
# words that may come with a yes and change nothing ("yes please, go ahead", "that's right, thanks")
YES_FILL = {"please", "ahead", "do", "it", "that", "that's", "thats", "is", "its", "it's", "all", "sounds", "of",
            "course", "thank", "thanks", "you", "just", "so", "let's", "lets", "true", "very", "and", "then",
            "the", "a", "an", "them", "those", "in", "bin", "into", "put", "sir", "mate", "robot", "now", "start",
            "one", "yes's", "totally", "definitely", "certainly", "spot", "on", "got", "me", "for", "go's"}
NO_CORE = {"no", "nope", "nah", "wrong", "incorrect", "negative"}
NO_FILL = {"that's", "thats", "it's", "its", "is", "not", "right", "sorry", "please", "that", "all", "at",
           "quite", "actually", "um", "uh", "oh", "hmm"}
FILLERS = {"uh", "um", "er", "erm", "hmm", "mm", "mmm", "ah", "oh", "huh", "eh", "hm"}

# words a person might use for things on a table: the candidates for "did you mean ...?" (plus the session's
# own menu words). Generic, not per item; the eyes decide which of them are on the table now.
TABLE_WORDS = ("can", "cup", "paper cup", "mug", "bottle", "water bottle", "cube", "block", "box", "ball",
               "sock", "sock roll", "towel", "cloth", "sponge", "spoon", "fork", "plate", "bowl", "pen", "marker",
               "book", "phone", "toy", "apple", "banana", "orange", "lemon", "carrot", "cap", "lid", "tape",
               "glove", "hat", "shoe", "napkin", "bag", "jar", "tin", "glass")

# how each persona reads the order back ({items}: "bottle, then cube, then cup"); `lines.readback` in a
# persona file overrides. All end in a question: the person's turn.
PERSONA_LINES = {
    "rookie": "So that's {items}, right?",
    "hothead": "{Items}. Yes?",
    "burnout": "{Items}... okay?",
    "synthetic": "Confirm: {items}.",
    "default": "{Items}, okay?",
}
UNCLEAR_LINE = "Sorry, was that a yes? {Items}?"
NO_LINE = "Okay, nothing yet. What should go in the bin?"
GIVE_UP_LINE = "Sorry, I keep mishearing. Could you say it again, slowly?"
EXPIRED_LINE = "Just to check: {items}, okay?"
UNSEEN_SUGGEST = "I don't see {a} {word} on the table. Did you mean the {suggest}?"
UNSEEN_ASK = "I don't see {a} {word} on the table. What should I take instead?"


def tokens(text: str) -> List[str]:
    t = (text or "").lower().replace("-", "").replace("’", "'")
    return re.findall(r"[a-z']+", t)


def classify(text: str, items: Sequence[str] = ()) -> str:
    """The person's answer to a read-back: "yes", "no" (a plain no: nothing else said), "unclear" (nothing,
    or only noises) or "other" (a correction, a new list, a question: the decider's). A yes may repeat the
    read-back's own items ("yes, the bottle and the cube"); any other word makes it "other" ("yes, but the cup")."""
    w = [x for x in tokens(text) if x not in FILLERS]
    if not w:
        return "unclear"
    item_words = {x for it in items for x in tokens(it)}
    if any(x in NO_CORE for x in w):
        return "no" if all(x in NO_CORE or x in NO_FILL for x in w) else "other"
    if any(x in YES_CORE for x in w) and all(x in YES_CORE or x in YES_FILL or x in item_words for x in w):
        return "yes"
    return "other"


def names_all(text: str, items: Sequence[str]) -> bool:
    """Do these words name every item of the read-back ("Yes, the cube." to "The cube, okay?")?"""
    w = set(tokens(text))
    return bool(items) and all(set(tokens(it)) <= w for it in items)


def spoken_list(items: Sequence[str]) -> str:
    """'bottle, then cube, then cup': the order the robot will fetch them in."""
    from roplay.orchestrator.tools import CLEAR_WORD

    words = ["everything on the table" if i == CLEAR_WORD else i for i in items]
    if len(words) <= 1:
        return ("the " + words[0] if words[0] != "everything on the table" else words[0]) if words else "nothing"
    return ", then ".join(words)


def line(items: Sequence[str], persona=None) -> str:
    """The read-back, one short sentence in the persona's way."""
    pid = getattr(persona, "persona_id", None) or "default"
    lines = getattr(getattr(persona, "character", None), "lines", None) or {}
    own = [x for x in (lines.get("readback") or ()) if x and "{items}" in x.replace("{Items}", "{items}")]
    tpl = own[0] if own else PERSONA_LINES.get(pid, PERSONA_LINES["default"])
    s = spoken_list(items)
    return tpl.format(items=s, Items=s[:1].upper() + s[1:])


SIMILAR_MIN = 0.45  # below this a word is no likely mishearing of another ("cap" / "sock roll"): not suggested


def similar(word: str, cands: Sequence[str], min_score: float = SIMILAR_MIN) -> List[str]:
    """Candidates that could be a mishearing of `word`, most alike first: difflib on the letters, or the sound
    (roplay.voice.hear_items.similar: "ken" ~ "can"), whichever is closer, + 0.2 for a shared last word ("paper cup"
    / "cup"). Only those scoring `min_score` or more."""
    from roplay.voice.hear_items import similar as sounds

    def score(c: str) -> float:
        r = max(difflib.SequenceMatcher(None, word.lower(), c.lower()).ratio(), sounds(word, c))
        return r + (0.2 if word.lower().split()[-1:] == c.lower().split()[-1:] else 0.0)
    return sorted((c for c in cands if c.lower() != word.lower() and score(c) >= min_score), key=score, reverse=True)


@dataclass
class Seen:
    """What a look says about one ordered word: seen (True / False; None = no look of it) and, when not seen,
    the nearest-sounding word the look does see (or None)."""
    seen: Optional[bool]
    suggest: Optional[str] = None


@dataclass
class Pending:
    items: List[str]
    said: str
    t: float
    rounds: int = 1
    unclear: int = 0
    asked: str = "order"  # "order" (the read-back) or "seen" (did you mean ...?)
    fix: Dict[str, str] = field(default_factory=dict)  # "seen": the word -> the suggestion asked about
    about: str = ""  # "seen": the ordered word asked about
    check: Optional[threading.Thread] = None
    seen: Dict[str, Seen] = field(default_factory=dict)
    check_s: Optional[float] = None
    said_out: bool = True  # False: the person cut in before the read-back was said (ReadBack.unsaid)
    n: int = 0  # which read-back of the session this is (ReadBack.asks when it was asked)


@dataclass
class Verdict:
    kind: str  # yes | fix | no | unclear | other | expired | unsaid | unseen | give_up
    say: str = ""  # the harness says this and the turn ends ("" = the decider carries on)


class ReadBack:
    """One table job's read-back (the toolbox holds it as `tb.readback`; None = off).

    seen(words, candidates) -> {word: Seen} -- the eyes on the ordered words (TableLive.seen_words); None = no
    check. single: read back a one-item order too (the default: measured, docs/research/order_readback.md)."""

    def __init__(self, persona=None, clock: Callable[[], float] = time.monotonic,
                 seen: Optional[Callable[[List[str], List[str]], Dict[str, Seen]]] = None,
                 vocab: Sequence[str] = TABLE_WORDS, single: bool = True, expire_s: float = EXPIRE_S,
                 max_rounds: int = MAX_ROUNDS, ask_unseen: bool = False):
        self.persona, self.clock, self.seen, self.vocab = persona, clock, seen, list(vocab)
        self.single, self.expire_s, self.max_rounds = single, expire_s, max_rounds
        # ask "I don't see a X: what instead?" also when nothing seen sounds like X (off: measured, mostly false
        # alarms -- the eyes missing a real item -- docs/research/order_readback.md)
        self.ask_unseen = ask_unseen
        self.pending: Optional[Pending] = None
        # D8 (WHILE_MOVING): start_while(items) -> why the arm may NOT start while the order is said back (None: it
        # may). Set by the live session (TableLive, with ready plans); None: always ask first
        self.while_moving = WHILE_MOVING
        self.start_while: Optional[Callable[[List[str]], Optional[str]]] = None
        # () -> s the yes waits for the look of the ordered words (the session sizes it from its looks: 12-11 profiling
        # #23); None: SEEN_WAIT_S
        self.seen_wait: Optional[Callable[[], float]] = None
        self.confirmed: List[str] = []  # the last order the person said yes to (what's left of it)
        # read-backs asked so far (each one's Pending.n), and which one the confirmed order was said yes to: work done
        # early for one read-back (TableLive's early rehearsal) is used only if the person said yes to that very one
        self.asks = 0
        self.confirmed_n: Optional[int] = None
        self.vouched: set = set()  # words the person named again after "I don't see": not asked about again
        self.log: List[Dict[str, Any]] = []  # every read-back, answer and verdict (the session record)
        self._t0 = clock()

    # --- the toolbox's side -----------------------------------------------------------------------------
    def needed(self, items: Sequence[str]) -> bool:
        """Read this order back? Not when it's what the person already said yes to (the decider writing the
        same order down again), nor (single=False) a one-item order."""
        from collections import Counter

        if not items:
            return False
        if self.pending is None and self.confirmed and not (Counter(items) - Counter(self.confirmed)):
            return False  # nothing in it the person hasn't said yes to (the same order again, or less of it)
        return self.single or len(items) > 1

    def may_start(self, items: Sequence[str]) -> Optional[str]:
        """D8: why this order must be read back and answered before the arm starts (None: say it while starting).
        Off ($ROPLAY_READBACK_WHILE_MOVING unset), no session check, or the check says the words aren't clear: ask."""
        if not self.while_moving:
            return "read-back while moving is off (D8 undecided)"
        if self.start_while is None:
            return "no check of the words against the table"
        try:
            return self.start_while(list(items))
        except Exception as e:  # noqa: BLE001 -- a check that fails: ask first, as today
            return f"the check failed ({type(e).__name__})"

    def announce(self, items: Sequence[str]) -> str:
        """D8: the order is said back as the arm starts (no question; nothing waits): confirmed now. The line."""
        items = list(items)
        self.pending = None
        said = WHILE_LINE.format(items=spoken_list(items))
        self.asks += 1
        self._event("read back while starting", said=said, items=items)
        self._confirm(items, self.asks)
        return said

    def ask(self, items: Sequence[str], again: bool = False) -> str:
        """The order was written down: say it back (returns the line), wait for the answer. The look of the
        words starts now, in the background."""
        items = list(items)
        rounds = (self.pending.rounds + (0 if again else 1)) if self.pending is not None else 1
        said = line(items, self.persona) if not again else EXPIRED_LINE.format(items=spoken_list(items))
        self.asks += 1
        self.pending = p = Pending(items, said, self.clock(), rounds=rounds, n=self.asks)
        self.confirmed, self.confirmed_n = [], None
        self._event("read back", said=said, items=items, round=rounds)
        if self.seen is not None:
            todo = [w for w in items if w not in self.vouched]
            if todo:
                p.check = threading.Thread(target=self._check, args=(p, todo), daemon=True, name="readback-seen")
                p.check.start()
        return said

    def _check(self, p: Pending, words: List[str]) -> None:
        t0 = time.time()
        try:
            cands = [c for c in dict.fromkeys(self.vocab) if c not in words]
            p.seen = dict(self.seen(words, cands) or {})
        except Exception as e:  # noqa: BLE001 -- a check that fails is no check: the fetch's look still looks
            p.seen = {}
            self._event("seen check failed", why=f"{type(e).__name__}: {e}")
        p.check_s = round(time.time() - t0, 2)

    def unsaid(self) -> None:
        """The read-back was written but never said (the person cut in first: the brain's cancel). What they said
        is no answer to it: a yes gets the read-back said, not motion; a no or a correction works as ever."""
        if self.pending is not None:
            self.pending.said_out = False
            self._event("read back not said (cut in first)")

    def block(self, tool: str, who: str = "person") -> Optional[str]:
        """Why `tool` may not run now (None: it may): a read-back waits for its yes."""
        if self.pending is None or tool not in MOTION_TOOLS:
            return None
        return (f"Not started: the order ({', '.join(self.pending.items)}) was read back and the {who} hasn't "
                f"said yes yet. Wait for their answer; nothing moved.")

    def state_line(self, who: str = "person") -> str:
        """For the decider's state block while a read-back waits."""
        p = self.pending
        if p is None:
            return ""
        if p.asked == "seen":
            return (f"Asked the {who}: {p.said!r} (order not confirmed; nothing moves before their yes). If they "
                    f"name something else, call order with the whole corrected list.")
        return (f"Read back to the {who}: {p.said!r} (order not confirmed; nothing moves before their yes). If "
                f"they correct it, call order with the whole corrected list.")

    def cleared(self) -> None:
        """The order was cancelled or finished: nothing waits."""
        self.pending = None
        self.confirmed, self.confirmed_n = [], None

    # --- the person's answer --------------------------------------------------------------------------------
    def stale_yes(self, text: str) -> bool:
        """A yes too long after the read-back to be sure it answers it (EXPIRE_S): it gets the read-back again. Not
        one that names the read-back's items itself: "Yes, the cube." says what it confirms (12-15: it came 35 s
        after "The cube, okay?" and got "Just to check: the cube, okay?" -- the same question twice)."""
        p = self.pending
        return p is not None and self.clock() - p.t > self.expire_s and not names_all(text, p.items)

    def answer(self, text: str, tb) -> Verdict:
        """The person spoke while a read-back waits. Returns what to do; for yes / fix the order is confirmed."""
        p = self.pending
        assert p is not None
        kind = classify(text, p.items + list(p.fix.values()))
        age = self.clock() - p.t
        self._event("heard", text=text, kind=kind, age_s=round(age, 2), asked=p.asked)
        if kind == "yes" and not p.said_out:  # a yes to a read-back they never heard: say it now
            return self._verdict("unsaid", self.ask(p.items, again=True))
        if kind == "yes" and self.stale_yes(text):
            return self._verdict("expired", self.ask(p.items, again=True))
        if kind == "yes" and p.asked == "seen":  # "did you mean the cup?" -> yes: swap the word(s), confirmed
            new = [p.fix.get(w, w) for w in p.items]
            self.pending = None
            tb.write_order(new)  # (no new read-back: they just said yes to the swap)
            self._confirm(new, p.n)
            return self._verdict("fix")
        if kind == "yes":
            unseen = self._unseen(p)
            if unseen:
                w, sug = unseen[0]
                p.asked, p.fix, p.about, p.t = "seen", ({w: sug} if sug else {}), w, self.clock()
                self.vouched.add(w)  # asked once: if they name it again, it's taken as said
                a = "an" if w[:1].lower() in "aeiou" else "a"
                p.said = (UNSEEN_SUGGEST.format(a=a, word=w, suggest=sug) if sug else UNSEEN_ASK.format(a=a, word=w))
                return self._verdict("unseen", p.said)
            self.pending = None
            self._confirm(p.items, p.n)
            return self._verdict("yes")
        if kind == "no" and p.asked == "seen" and p.fix:  # "did you mean the cup?" -> no
            w = next(iter(p.fix))
            p.fix = {}
            p.said = f"Okay. What should I take instead of the {w}?"
            return self._verdict("no", p.said)
        if kind == "no":
            self.pending = None
            tb.write_order([])  # dropped: nothing to do until they say what
            return self._verdict("no", NO_LINE)
        if kind == "unclear":
            p.unclear += 1
            if p.unclear <= UNCLEAR_MAX:
                return self._verdict("unclear", UNCLEAR_LINE.format(Items=spoken_list(p.items)[:1].upper()
                                                                     + spoken_list(p.items)[1:]))
            return self._verdict("unclear", "")  # (asked twice: wait for real words; the decider may answer)
        if p.rounds >= self.max_rounds:  # corrected after the last read-back allowed: start over, slowly
            self.pending = None
            tb.write_order([])
            return self._verdict("give_up", GIVE_UP_LINE)  # (their next words are a new order: read back again)
        return self._verdict("other")  # the decider: a correction writes the order again (a new read-back)

    def _unseen(self, p: Pending) -> List[Tuple[str, Optional[str]]]:
        if p.check is not None:
            wait = SEEN_WAIT_S
            if self.seen_wait is not None:
                try:
                    wait = max(SEEN_WAIT_S, float(self.seen_wait()))
                except Exception:  # noqa: BLE001 -- the old wait
                    wait = SEEN_WAIT_S
            p.check.join(wait)
            if p.check.is_alive():
                self._event("seen check not back in time", wait_s=round(wait, 1))
                return []
        out = []
        for w in p.items:
            s = p.seen.get(w)
            if s is None or s.seen is not False or w in self.vouched:
                continue
            sug = s.suggest if s.suggest not in p.items else None
            if sug is None and not self.ask_unseen:
                # nothing seen that it could be a mishearing of: more likely the eyes missed it (an item in 42 per
                # look) than a word that's wrong -- the fetch's own look decides, as without the read-back
                self._event("not seen, no likely mishearing: the fetch's look decides", word=w)
                continue
            out.append((w, sug))
        return out

    def _confirm(self, items: List[str], n: Optional[int] = None) -> None:
        self.confirmed, self.confirmed_n = list(items), n
        self._event("confirmed", items=list(items))

    def _verdict(self, kind: str, say: str = "") -> Verdict:
        self._event("verdict", kind=kind, say=say)
        return Verdict(kind, say)

    def _event(self, what: str, **kw) -> None:
        self.log.append({"t": round(self.clock() - self._t0, 2), "what": what, **kw})
        log.info("[voice] readback %s %s", what, " ".join(f"{k}={v!r}" for k, v in kw.items() if v not in ("", None)))
