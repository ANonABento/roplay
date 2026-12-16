"""Hear an item's name as the table's: a misheard name that sounds like a thing the eyes see (or the object
library names) is taken as that thing, before the brain reads the turn.

The streaming STT is already boosted with the scene's words (roplay.voice.vocab "scene" layer), but short names
still come out as other words: robot 12-15, the same audio on Nemotron with and without the boost (Mac replay):
"The can." -> "The canon." / "The Ken", "the yellow ball" -> "The yellow bing." A stronger boost fixed "Ken" and
made "bing" "bin" (and alpha 2 broke whole turns on 11-30), so the fix is after the STT, where the scene is known:

    hear = ItemEars(names=lambda: ["can", "cup", "yellow perforated ball"], known=lambda: vocab.words())
    hear("The canon.")         -> "The can."
    hear("The yellow bing.")   -> "The yellow ball."   (the only yellow thing on the table)
    hear("How do you say goat") -> unchanged

Only the head word of a noun phrase is ever changed, and only when it is no word the job knows: a phrase after a
determiner ("the", "a", "that", ...) or a whole turn of at most three words (an answer to "which one?"). Two ways
to match: by the phrase's other words naming exactly one thing of the latest look ("yellow" -> the yellow ball;
robot 12-05 "the white tube" for the white cube), else by sound (letters + a coarse phonetic key, `similar`). Pure Python on a few
words: ~0.1 ms a turn.
"""

from __future__ import annotations

import difflib
import logging
import re
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from roplay.voice.recheck import COMMON

log = logging.getLogger("roplay.voice")

DETERMINERS = {"the", "a", "an", "that", "this", "those", "these", "my", "your", "some", "another", "other"}
# where a noun phrase ends: a preposition or a joining word ("the can in the bin", "the cup and the ball")
ENDS = {"in", "into", "on", "onto", "to", "from", "with", "and", "or", "but", "next", "first", "please", "then",
        "for", "at", "by", "of", "off", "over", "under", "near", "behind", "inside", "out", "up", "down", "now", "too",
        "again", "here", "there", "instead", "as", "so", "if", "is", "are", "was", "it"}
FILLERS = {"uh", "um", "er", "erm", "hmm", "mm", "oh", "ah", "like"}
# everyday words that follow "the" at a table and are no item ("the left one", "the other side"): never re-heard
TABLE_TALK = set("""left right middle center centre side front back top bottom end edge corner one ones first second
third last next other same rest robot bot arm arms hand hands gripper finger fingers head eyes face table bin box floor
tray counter room camera menu way time thing things stuff item items object objects everything something nothing
anything all both each every red orange yellow green blue purple pink white black grey gray brown silver gold dark
light big small little large tiny tall short long round square empty full open closed new old clean dirty wet dry
person people man woman guy kid one's yes no okay ok sorry hello hi thanks thank bye goodbye name idea
wave bow nod dance shrug""".split())
_WORD = re.compile(r"[A-Za-z']+")
SOUND_MIN = 0.78  # `similar` at least this for a sound match (12-15 set: canon~can 0.88, ken~can 0.83; left~lid 0.55)
MARGIN = 0.04  # ... and this much above the next different name, else it is a guess between two


def phonetic(word: str) -> str:
    """A coarse sound key: voiced and unvoiced pairs merged (b/p, d/t, g/k, v/f, z/s), soft c as s, every run of
    vowels one "A" (which vowel is what an STT gets wrong most), h dropped, repeats collapsed.
    "ken" / "can" -> "KAN"; "canon" -> "KANAN"; "bing" / "ping" -> "PANK"."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for a, b in (("ph", "f"), ("ck", "k"), ("qu", "kw"), ("wh", "w"), ("dg", "j"), ("tch", "ch"), ("x", "ks")):
        w = w.replace(a, b)
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = w.translate(str.maketrans("cqbdgvzm", "kkptkfsn"))  # (and m/n: "cam" for "can", synthetic set)
    w = w[0] + w[1:].replace("h", "") if w else w
    w = re.sub(r"[aeiouy]+", "A", w).upper()
    out = w[:1]
    for ch in w[1:]:
        if ch != out[-1]:
            out += ch
    return out


def similar(heard: str, name: str) -> float:
    """How much `heard` sounds like `name` (0..1): the sound keys' match ratio, weighted 3:1 over the letters'. A
    heard word that starts with the whole name ("canon" for "can") counts as at least 0.85: the STT added a
    syllable."""
    h, n = heard.lower(), name.lower()
    if h == n:
        return 1.0
    r = 0.25 * difflib.SequenceMatcher(None, h, n).ratio() + \
        0.75 * difflib.SequenceMatcher(None, phonetic(h), phonetic(n)).ratio()
    if len(n) >= 3 and h.startswith(n) and len(h) <= len(n) + 3:
        r = max(r, 0.85)
    if len(h) >= 3 and n.startswith(h) and 2 * len(h) >= len(n):  # the end was cut off: "app" for "apple"
        r = max(r, 0.8)
    return r


def _sing(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


class ItemEars:
    """``names()``: what things on the table are called (the eyes' labels and the object library's names; a label
    may be several words: "yellow perforated ball"). ``scene()``: the latest look's labels only (the attribute
    match: "the yellow thing" means the yellow one there now), default `names`. ``known()``: phrases the job knows
    (the vocab's words: "bin", "stop", gesture names): a word in them is never re-heard."""

    def __init__(self, names: Callable[[], Iterable[str]], known: Callable[[], Iterable[str]] = lambda: (),
                 scene: Optional[Callable[[], Iterable[str]]] = None):
        self.names, self.known, self.scene = names, known, scene or names

    def __call__(self, text: str) -> str:
        try:
            out, why = self.hear(text)
        except Exception:  # noqa: BLE001 -- a correction is a bonus, never a reason to lose the turn
            log.exception("[voice] heard   item check failed on %r", text)
            return text
        if out != text:
            log.info("[voice] heard   %r -> %r (%s)", text, out, why)
        return out

    def hear(self, text: str) -> Tuple[str, str]:
        """(text with misheard item names replaced, why); (text, "") when nothing changed."""
        names = _phrases(self.names())
        if not text or not names:
            return text, ""
        scene = _phrases(self.scene())
        known = {_sing(w) for p in _phrases(self.known()) for w in p} | {w for p in names for w in p}
        toks = [(m.start(), m.end(), m.group(0).lower()) for m in _WORD.finditer(text)]
        words = [t[2] for t in toks]
        changes, whys = [], []
        for span in _noun_phrases(words):
            head = span[-1]
            w = words[head]
            if _sing(w) in known or w in COMMON or w in TABLE_TALK or w in DETERMINERS or len(w) < 2:
                continue
            mods = [words[i] for i in span[:-1]]
            # the phrase's own words naming one seen thing beat a sound-alike ("white tube": the white cube, not tape)
            got = _by_attribute(mods, scene, known) or _by_sound(w, names)
            if got is not None:
                new, why = got
                changes.append((toks[head][0], toks[head][1], new))
                whys.append(f"{w}~{new} {why}")
        if not changes:
            return text, ""
        out = text
        for a, b, new in reversed(changes):
            out = out[:a] + new + out[b:]
        return out, "; ".join(whys)


def _phrases(xs: Iterable[str]) -> List[Tuple[str, ...]]:
    out, seen = [], set()
    for x in xs or ():
        p = tuple(w.lower() for w in _WORD.findall(str(x).replace("_", " ")))
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _noun_phrases(words: Sequence[str]) -> List[List[int]]:
    """Index spans of the noun phrases an item name may end: after each determiner, up to 3 words before an ENDS word
    (or the turn's end); and a whole turn of at most 3 words (fillers aside), with or without a determiner."""
    spans = []
    content = [i for i, w in enumerate(words) if w not in FILLERS]
    for i, w in enumerate(words):
        if w in DETERMINERS:
            span = []
            for j in range(i + 1, min(len(words), i + 4)):
                if words[j] in ENDS or words[j] in DETERMINERS:
                    break
                span.append(j)
            if span:
                spans.append(span)
    if 0 < len(content) <= 3:
        span = [i for i in content if words[i] not in DETERMINERS]
        if span and not any(s[-1] == span[-1] for s in spans):
            spans.append(span)
    return spans


def _by_sound(w: str, names: Sequence[Tuple[str, ...]]) -> Optional[Tuple[str, str]]:
    heads = {}
    for p in names:
        heads[p[-1]] = max(heads.get(p[-1], 0.0), similar(w, p[-1]))
    ranked = sorted(heads.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] < SOUND_MIN:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < MARGIN:
        return None  # sounds as much like two things: leave it to the brain to ask
    return ranked[0][0], f"sounds like it, {ranked[0][1]:.2f}"


def _by_attribute(mods: Sequence[str], scene: Sequence[Tuple[str, ...]],
                  known: set) -> Optional[Tuple[str, str]]:
    """The phrase's other words ("yellow") are words of exactly one thing the latest look saw: that thing's name."""
    cues = [m for m in mods if m not in FILLERS and m not in DETERMINERS and len(m) > 2 and m not in COMMON]
    if not cues:
        return None
    hits = {p for p in scene if len(p) > 1 and all(c in p[:-1] for c in cues)}
    if len({p[-1] for p in hits}) != 1:
        return None
    return next(iter(hits))[-1], f"the only {' '.join(cues)} thing seen"
