"""When to re-check a finished turn with a second, slower STT (Whisper + a word prompt).

The streaming model (Nemotron, boosted with the role's hotwords) is fast and right on most
turns; what is left: turns said over the robot (echo residue), turns it returns empty ("No."),
and words that look like a hotword but aren't ("code" for Coke). Re-checking every turn would add
~250 ms to every reply, so only those are re-checked. On 28 labelled G2 turns (Mac): boosted
Nemotron 25% WER / 96% menu words; Whisper + prompt on every turn 21% / 92%.
"""

from __future__ import annotations

import difflib
import re
from typing import Iterable, Optional

_WORD = re.compile(r"[a-z']+")
# everyday words that happen to look like a menu word ("can"~"cola", "tell"~"tea", "want"~"wait")
COMMON = set("""a about all also am an and any are as at be been but by can could did do does for from get
give got had has have he her here hi him his how i i'd i'll i'm if in is it it's just know let let's like
make me more my no not now of off on one only or our out please so some that that's the them then there
these they this those three to too two up us want was way we well what what's when where which who why will
with would yes you your tell take need much many cool call come came thanks thank okay ok sure""".split())


# a turn whose transcript ends on one of these was cut short: Nemotron drops the last word now
# and then ("Hey, can I get a" for "...a Coke?"; live G2 11-30, Whisper on the same audio had it)
DANGLING = set("""a an the to of for about with and or but some my your our uh um""".split())
# what Whisper says over noise / echo when nobody spoke (and so never over real streamed words);
# live 11-30, on the 24 turns Nemotron heard nothing in: "Thank you." x5, "I hear you", "Oh", "."
HALLUCINATIONS = {"thank you", "thanks", "thank you very much", "thanks for watching",
                  "thank you for watching", "yeah thank you", "you", "bye", "i hear you",
                  "ladies and gentlemen", "oh", "uh", "um", "hmm",
                  # robot 12-12: 0.67 s of the robot's own voice tail -> "and I'll see you next time." (a goodbye + bow)
                  "see you next time", "i'll see you next time", "and i'll see you next time"}
# The most words a person says in a second. Conversational English runs about 2.5-3 words/s and fast speech about 5;
# a re-check of near-silence that reads faster than this was made up (robot 12-12: 6 words in 0.67 s of echo, 9/s).
MAX_WORDS_PER_S = 6.0
# Too FEW words for the speech: Nemotron dropped some. On the 12-12 set (60 turns, 1 m + 2 m, speech = audio less
# the end-of-turn silence) right turns of 2+ words ran 2.5-5.2 words/s ("Can you dance" 3.75), the dropped ones
# under it: "Can you" for "Can you bow?" 2.50, "What the human." for "Put the cube in the bin." 1.95, "Yes,
# please." 1.84-2.08 is the only right line below. Off by default (`reason(slow_wps=...)`): it fixed 1 word in
# 60 turns for 5 more re-checks (~240 ms each); at 2 m Whisper missed the same lines.
MIN_WORDS_PER_S = 2.6
# A one-word turn has no speaking rate: "No." / "Stop." / "Wait." ran 1.6-2.0 words/s and were right.
SLOW_MIN_WORDS = 2
# quantities look like common words but change an order ("Make that too." vs "two"): never a function-only change
NUMBERS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
FUNCTION = COMMON - NUMBERS
SLOW = "slow"


def filler(text: str) -> bool:
    """Nothing but a phrase Whisper makes up over noise (or no words at all)."""
    letters = [c for c in text if c.isalpha()]
    if letters and sum(not c.isascii() for c in letters) > len(letters) / 2:
        return True  # another script: Whisper's "Субтитры создавал ..." credit over an English "Uh."
    w = words(text)
    return not w or " ".join(w) in HALLUCINATIONS


def too_fast(text: str, audio_s: Optional[float]) -> bool:
    """More words than anyone says in `audio_s` seconds (MAX_WORDS_PER_S): text made up over a short noise."""
    return bool(audio_s) and len(words(text)) > MAX_WORDS_PER_S * float(audio_s)


def keep_streamed(streamed: str, final: str, stop=None, audio_s: Optional[float] = None,
                  why: Optional[str] = None) -> bool:
    """Keep the streaming text over the re-check: a stop word Nemotron heard ("Stop." became
    "Thank you." live, and the robot said "You're welcome") or a Whisper filler phrase. Also when
    Nemotron heard nothing and Whisper only made up a filler (live 04:07: '' -> "Thank you.", and
    the robot answered it) or more words than the audio could hold (`too_fast`): the turn stays empty
    and is dropped. A stop only Whisper heard is always taken (a false stop is the safe mistake).
    ``why``: the turn's `reason`; a re-check for dropped words (SLOW) may only add words."""
    if not words(streamed):
        return filler(final) or too_fast(final, audio_s)
    if stop is not None and stop(streamed) != stop(final):
        return stop(streamed)
    if len(words(final)) > 2 * len(words(streamed)) + 3:
        return True  # Whisper reciting its prompt over a pause: "I want uh" -> "...a little, a few, a bigger, no fries."
    if why == SLOW and not extends(streamed, final):
        return True  # 12-12 2 m: "What the human." -> "I like that, a human, a bit" (a guess, not the gap filled)
    return filler(final) or respelled(streamed, final) or function_only(streamed, final)


def extends(streamed: str, final: str) -> bool:
    """`final` has every streamed word, in order, and more: it filled a gap ("Can you" -> "Can you bow?")."""
    s, f = words(streamed), iter(words(final))
    return len(words(final)) > len(s) and all(w in f for w in s)


def respelled(streamed: str, final: str) -> bool:
    """The same letters, split differently ("never mind" / "nevermind"): nothing to gain, the streamed spelling stays."""
    return "".join(words(streamed)) == "".join(words(final))


def function_only(streamed: str, final: str) -> bool:
    """Whisper changed only function words: its prompt pulls those ("am I holding up" -> "are they holding out",
    "What color" -> "and what color", 12-12 at 1 m; 2 lines broken, none fixed). Content words decide a re-check."""
    s, f = words(streamed), words(final)
    ops = difflib.SequenceMatcher(None, s, f, autojunk=False).get_opcodes()
    changed = [w for op, i1, i2, j1, j2 in ops if op != "equal" for w in s[i1:i2] + f[j1:j2]]
    return bool(changed) and all(w in FUNCTION for w in changed)


def speech_seconds(audio_s: float, silence_ms: float = 0.0) -> float:
    """A turn's speech: its audio less the silence waited before the end was called."""
    return max(0.0, audio_s - silence_ms / 1e3)


def words(text: str) -> list:
    return _WORD.findall(text.lower())


def hot_tokens(hotwords: Iterable[str]) -> set:
    return {w for h in hotwords for w in words(h) if len(w) >= 4}


def known_tokens(phrases: Iterable[str]) -> set:
    """Every word of `phrases` (any length): words heard right as they are (`near_miss` `known`)."""
    return {w for h in phrases for w in words(h)}


def near_miss(text: str, hot: set, ratio: float = 0.55, known: Iterable[str] = ()) -> Optional[str]:
    """A word that looks like a hot word but isn't one ("code"/"cop" ~ "coke", "colour" ~ "cola"):
    '<word>~<hot word>'. Common words and `known` words (a gesture's name: roplay.voice.vocab.BOOST_ONLY) are never
    near misses ("thinking" ~ "thanks" sent a right "thinking" to a re-check that made it "dinking", robot 12-12)."""
    known = set(known)
    for w in words(text):
        if w in hot or w in known or len(w) < 3 or w in COMMON:
            continue
        scored = [(difflib.SequenceMatcher(None, w, h).ratio(), h) for h in sorted(hot) if w[0] == h[0]]
        best = max(scored, key=lambda s: s[0], default=(0.0, ""))  # closest; ties -> alphabetical
        if best[0] >= ratio:
            return f"{w}~{best[1]}"
    return None


def slow(text: str, speech_s: Optional[float], min_wps: float = MIN_WORDS_PER_S) -> Optional[float]:
    """Words per second of speech when under ``min_wps`` (too few words for the audio: some were dropped), else None."""
    n = len(words(text))
    if not speech_s or n < SLOW_MIN_WORDS:
        return None
    wps = n / speech_s
    return wps if wps < min_wps else None


def reason(text: str, hot: set, barge: bool = False, short_words: int = 0,
           speech_s: Optional[float] = None, slow_wps: float = 0.0, known: Iterable[str] = ()) -> Optional[str]:
    """Why this turn should be re-checked, or None. ``short_words``: also re-check turns of at most
    this many words -- off by default: on 28 labelled turns, with Nemotron boosted, re-checking
    the short ones fixed 3 and broke 2 ("Coca-Cola" -> "Coke-Cola", "Two." -> "That's two.").
    ``barge`` (said over the robot) is no longer a reason on its own: live 11-30, 11 such re-checks
    fixed nothing (punctuation only), broke 3 ("Okay." -> "for here.", "Bye." -> "back up.",
    "Uh." -> Russian subtitles credit) and took 0.6-1.5 s each while the TTS shared the GPU.
    ``slow_wps`` (0 = off; MIN_WORDS_PER_S is the measured floor) with ``speech_s``: also re-check a
    turn with fewer words per second of speech than that (`slow`); returns SLOW, which
    `keep_streamed` reads. ``known``: words never taken for a near miss (`near_miss`)."""
    w = words(text)
    if not w:
        # Nemotron dropped "No." and "Make that two." entirely -- but over the robot, nothing heard
        # means nothing said: live 11-30 both such barge-ins were clips at the noise floor and
        # Whisper made up "One order." / "I'm gonna ask you for", cancelling a good reply (in the
        # other 12 barge-ins that day, all real, Nemotron heard words)
        return None if barge else "nothing heard"
    if len(w) <= short_words:
        return "short"
    if w[-1] in DANGLING:  # with or without a full stop ("Tell me a bit more about.")
        return f"cut off after {w[-1]!r}"
    m = near_miss(text, hot, known=known)
    if m:
        return f"near miss {m}"
    if slow_wps and not barge and slow(text, speech_s, slow_wps) is not None:
        return SLOW
    return None
