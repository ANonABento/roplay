"""Sort what a person says while the robot moves: stop, change of order, or chat -- on the first words, before the
brain (prototype, 2026-12-10).

The live brain today: any speech holds the arm (the reflex, DETECT_S after onset) and the brain gets the words when
the line is over and must call the tool again, even for small talk (roplay.orchestrator.reflex, brain.py). Here the
words heard so far (a streaming recogniser's partial transcript) are sorted as they come:

    stop     halt now (the reflex's hard hold); the brain gets the words, as today
    change   the person wants something else: what happens to the current task is the persona's
             (roplay.orchestrator.next.interrupts, configs/social/interrupts.yaml)
    chat     small talk: the arm carries on; the line is answered beside the task
    unsure   not enough words yet (`pause` says whether the arm should stay slowed: a hesitation, "wait ...")

The words are data (configs/social/sorter.yaml). A verdict is provisional until the line is over: a chat verdict
that turns into a stop or a change later in the line is acted on then (`Verdict.final`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import yaml

RULES = Path(__file__).resolve().parents[3] / "configs" / "social" / "sorter.yaml"
STOP, CHANGE, CHAT, UNSURE = "stop", "change", "chat", "unsure"
KINDS = (STOP, CHANGE, CHAT)


def words_of(text: str) -> List[str]:
    """Lower-case words, punctuation dropped (apostrophes kept: "don't", "i'd")."""
    return re.sub(r"[^a-z0-9' ]", " ", (text or "").lower()).split()


def _phrases(items: Iterable[str]) -> Tuple[Tuple[str, ...], ...]:
    return tuple(tuple(words_of(x)) for x in items if words_of(x))


@dataclass(frozen=True)
class SortRules:
    stop: Tuple[Tuple[str, ...], ...]
    change: Tuple[Tuple[str, ...], ...]
    hesitate: Tuple[Tuple[str, ...], ...]
    chat_openers: Tuple[Tuple[str, ...], ...]
    stop_window: int
    chat_after_words: int


def load_rules(path: Path | str = RULES) -> SortRules:
    d = yaml.safe_load(Path(path).read_text())
    return SortRules(_phrases(d["stop"]), _phrases(d["change"]), _phrases(d["hesitate"]), _phrases(d["chat_openers"]),
                     int(d["stop_window"]), int(d["chat_after_words"]))


def _find(words: Sequence[str], phrases, within: Optional[int] = None) -> Optional[Tuple[int, str]]:
    """(index, phrase) of the first phrase in words[:within] (whole words), or None."""
    n = len(words) if within is None else min(within, len(words))
    for i in range(n):
        for p in phrases:
            if tuple(words[i:i + len(p)]) == p and i + len(p) <= len(words):
                return i, " ".join(p)
    return None


def _skip_hesitation(words: Sequence[str], rules: SortRules) -> int:
    """How many leading words are hesitation ("wait, um, ...")."""
    i = 0
    while True:
        hit = next((p for p in rules.hesitate if tuple(words[i:i + len(p)]) == p), None)
        if hit is None:
            return i
        i += len(hit)


@dataclass(frozen=True)
class Verdict:
    kind: str  # stop / change / chat / unsure
    words: int  # how many words it was made on
    final: bool  # the line is over: this verdict stands
    cue: str = ""  # the phrase that decided it ("" for chat by default)
    pause: bool = False  # unsure: keep the arm slowed (a hesitation was heard)

    @property
    def halts(self) -> bool:
        return self.kind == STOP


def sort(text_or_words, final: bool = False, menu: Sequence[str] = (), rules: Optional[SortRules] = None) -> Verdict:
    """The verdict on the words heard so far (module doc). `menu`: the item words the job knows ("can", "sock roll"):
    naming one outside a small-talk opener is a change ("the can!"). `final`: the line is over."""
    rules = rules or load_rules()
    words = words_of(text_or_words) if isinstance(text_or_words, str) else [w.lower() for w in text_or_words]
    n = len(words)
    if not words:
        return Verdict(UNSURE, 0, final)
    lead = _skip_hesitation(words, rules)
    hit = _find(words[lead:], rules.stop, rules.stop_window)
    if hit is not None:
        return Verdict(STOP, n, final, hit[1])
    hit = _find(words, rules.change)
    if hit is not None:
        return Verdict(CHANGE, n, final, hit[1])
    body = words[lead:]
    opener = _find(body, rules.chat_openers, 1)
    named = _find(body, _phrases(menu)) if menu else None
    if named is not None and opener is None:  # "the can!", "sock, please"
        return Verdict(CHANGE, n, final, named[1])
    if final:
        return Verdict(CHAT, n, True)
    if opener is not None and len(body) >= rules.chat_after_words:
        return Verdict(CHAT, n, False, opener[1])
    return Verdict(UNSURE, n, False, pause=lead > 0)


def first_decisive(words: Sequence[str], menu: Sequence[str] = (), rules: Optional[SortRules] = None) -> Verdict:
    """The first verdict that is not `unsure` as the words come one at a time (the line's last word = final)."""
    rules = rules or load_rules()
    for k in range(1, len(words) + 1):
        v = sort(words[:k], final=k == len(words), menu=menu, rules=rules)
        if v.kind != UNSURE:
            return v
    return sort(words, final=True, menu=menu, rules=rules)
