"""The person's word for a thing -> the word the detector looks for (nav5, dogfood 12-15: "find the cup" with only a
mug in the house looked for 112 s for a word no look ever asks the detector for, then said it couldn't find a cup).

    words = ItemWords(lambda: rig.words)           # what the looks ask the detector for (detect.LANDMARKS + ITEM_WORDS)
    words.resolve("cup")    -> Match("cup", "mug", LIKE, "a cup looks like a mug")
    words.resolve("coke")   -> Match("coke", "soda can", NAMED, ...)    # the object library names both
    words.resolve("ball")   -> Match("ball", "tennis ball", NAMED, ...) # a tennis ball is a ball
    words.resolve("mugs")   -> Match("mugs", "mug", SAME, ...)
    words.resolve("kettle") -> Match("kettle", None, UNKNOWN, ...)      # say so; never a blind search

No hand list of pairs: the links come from what the stack already has.
1. **SAME**: the detector's own word, its plural, or a phrase whose head noun it is ("the red mug", "coffee mug").
2. **NAMED**: the object library (configs/library/objects/categories.yaml) has one category naming both ("coke" and
   "soda can": category `can`; "notebook" and "book"), or the detector's word is a kind of the person's (its head
   noun: "ball" -> "tennis ball").
3. **SOUNDS**: a word the library doesn't know that sounds like one detector word (the voice stack's own measure,
   voice/hear_items.similar, with its threshold and margin: "mog" -> "mug"; an STT slip the boost didn't catch).
4. **LIKE**: the library's categories of the two words look alike (same primitive, every nominal size within
   LIKE_DIMS, the parts (affordances) overlapping LIKE_PARTS): "cup" (`paper_cup`) ~ "mug". Said as such ("I haven't
   seen a cup, but I saw a mug ..."): never reported as the person's thing.
5. **UNKNOWN**: none of these. find says it can't look for that (the detector would never be asked for it).

Pure Python over a few dozen names: ~0.05 ms a word after the library's one-off load (~80 ms on the Mac, done when the
ItemWords is made, never on a turn).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from roplay.runtime.navigation.places import normalise

log = logging.getLogger("roplay.nav")

SAME, NAMED, SOUNDS, LIKE, UNKNOWN = "same", "named", "sounds", "like", "unknown"
# look-alike categories: every nominal dimension within this ratio (smaller / larger) and the parts' Jaccard overlap at
# least LIKE_PARTS. Library 12-15, every category pair: paper_cup ~ mug 0.95 / 0.80 is the only pair over both; the next
# ones (can ~ paper_cup 0.78 / 0.60, cube ~ burger_box 0.71 / 0.67, can ~ mug 0.78 / 0.50) are different things
LIKE_DIMS = 0.80
LIKE_PARTS = 0.70


@dataclass
class Match:
    word: str  # the person's word (tidied)
    target: Optional[str]  # the detector word to look for (None: UNKNOWN)
    how: str  # SAME / NAMED / SOUNDS / LIKE / UNKNOWN
    why: str = ""  # for the log

    @property
    def exact(self) -> bool:
        """The target is the person's thing (said as theirs when found); LIKE is only something like it."""
        return self.how in (SAME, NAMED, SOUNDS)


def _cats_by_name(lib) -> Dict[str, FrozenSet[str]]:
    out: Dict[str, set] = {}
    for key, c in lib.categories.items():
        for n in c.names:
            out.setdefault(normalise(n), set()).add(key)
    return {k: frozenset(v) for k, v in out.items()}


def _phrase_cats(phrase: str, by_name: Dict[str, FrozenSet[str]]) -> FrozenSet[str]:
    """The categories a phrase names: the whole phrase, else its longest ending that is a name ("red coffee mug" ->
    "coffee mug"; the eyes match names as phrases in a label the same way)."""
    words = phrase.split()
    for i in range(len(words)):
        got = by_name.get(" ".join(words[i:]))
        if got:
            return got
    return frozenset()


def look_alike(a, b) -> Tuple[float, float]:
    """Two library categories' (size ratio, parts overlap); (0, 0) when their shapes differ or a size is missing."""
    ga, gb = a.geometry, b.geometry
    if ga.primitive is None or ga.primitive != gb.primitive or not ga.nominal_dims or not gb.nominal_dims:
        return 0.0, 0.0
    ratio = min(min(x, y) / max(x, y) for x, y in zip(ga.nominal_dims, gb.nominal_dims))
    pa, pb = set(a.affordances), set(b.affordances)
    return ratio, (len(pa & pb) / len(pa | pb) if pa | pb else 0.0)


class ItemWords:
    """`vocab()`: the words the looks ask the detector for (read at each resolve: a session may change them)."""

    def __init__(self, vocab: Callable[[], Iterable[str]], library=None):
        from roplay.voice import hear_items  # noqa: F401 -- imported here, once: never on a turn (~20 ms)

        if library is None:
            from roplay.library import load_objects

            library = load_objects()
        self.vocab = vocab
        self.lib = library
        self.by_name = _cats_by_name(library)
        keys = list(library.categories)
        self.alike: Dict[str, FrozenSet[str]] = {k: frozenset(
            o for o in keys if o != k and _alike(look_alike(library.categories[k], library.categories[o])))
            for k in keys}

    def known(self) -> Dict[str, str]:
        """The detector's words, matched form -> as the looks label them ("tennis ball": normalise would say "tenni")."""
        return {normalise(v): " ".join(str(v).lower().split()) for v in self.vocab() if normalise(v)}

    def resolve(self, word: str) -> Match:
        m = self._resolve(normalise(word))
        if m.target is not None:
            said = self.known().get(m.target, m.target)
            m.why, m.target = m.why.replace(repr(m.target), repr(said)), said
        return m

    def _resolve(self, w: str) -> Match:
        det = list(self.known())
        if not w:
            return Match(w, None, UNKNOWN, "no word")
        # 1. the detector's own word, or a phrase whose head noun it is
        for d in sorted(det, key=len, reverse=True):
            if w == d or w.endswith(" " + d):
                return Match(w, d, SAME, f"{d!r} is the detector's word")
        mine = _phrase_cats(w, self.by_name)
        det_cats = {d: _phrase_cats(d, self.by_name) for d in det}
        # 2. one library category names both; or the detector's word is a kind of the person's ("tennis ball": a ball)
        named = [d for d in det if mine & det_cats[d]]
        kinds = [d for d in det if d.endswith(" " + w)]
        for got, why in ((named, "the object library names both"), (kinds, f"a kind of {w}")):
            if len(got) == 1:
                return Match(w, got[0], NAMED, why)
            if got:  # several ("drink": soda can and a bottle, were both looked for): the one the library lists first
                order = list(self.lib.categories)
                best = min(got, key=lambda d: min((order.index(c) for c in det_cats[d]), default=len(order)))
                return Match(w, best, NAMED, f"{why} (of {', '.join(got)})")
        # 3. a word the library doesn't know that sounds like one detector word (an STT slip)
        if not mine:
            from roplay.voice.hear_items import MARGIN, SOUND_MIN, similar

            ranked = sorted(((similar(w, d), d) for d in det), reverse=True)
            if ranked and ranked[0][0] >= SOUND_MIN and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= MARGIN):
                return Match(w, ranked[0][1], SOUNDS, f"sounds like {ranked[0][1]!r} ({ranked[0][0]:.2f})")
        # 4. look-alike categories
        near = {c for m in mine for c in self.alike.get(m, ())}
        like = [d for d in det if det_cats[d] & near]
        if like:
            return Match(w, like[0], LIKE, f"a {w} looks like a {like[0]} (object library sizes and parts)")
        return Match(w, None, UNKNOWN, "the library knows it but no look asks for it" if mine else "no word for it")


def _alike(rp: Tuple[float, float]) -> bool:
    return rp[0] >= LIKE_DIMS and rp[1] >= LIKE_PARTS


def a_or_an(word: str) -> str:
    return f"{'an' if word[:1] in 'aeiou' else 'a'} {word}"


def say_list(words: Sequence[str], joint: str = "or") -> str:
    words = [a_or_an(w) for w in words]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + f" {joint} " + words[-1]


__all__ = ["LIKE", "LIKE_DIMS", "LIKE_PARTS", "Match", "NAMED", "SAME", "SOUNDS", "UNKNOWN", "ItemWords", "a_or_an",
           "look_alike", "say_list"]
