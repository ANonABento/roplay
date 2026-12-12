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


def keep_streamed(streamed: str, final: str, stop=None, audio_s: Optional[float] = None) -> bool:
    """Keep the streaming text over the re-check: a stop word Nemotron heard ("Stop." became
    "Thank you." live, and the robot said "You're welcome") or a Whisper filler phrase. Also when
    Nemotron heard nothing and Whisper only made up a filler (live 04:07: '' -> "Thank you.", and
    the robot answered it) or more words than the audio could hold (`too_fast`): the turn stays empty
    and is dropped."""
    if not words(streamed):
        return filler(final) or too_fast(final, audio_s)
    if stop is not None and stop(streamed) and not stop(final):
        return True
    if len(words(final)) > 2 * len(words(streamed)) + 3:
        return True  # Whisper reciting its prompt over a pause: "I want uh" -> "...a little, a few, a bigger, no fries."
    return filler(final)


def words(text: str) -> list:
    return _WORD.findall(text.lower())


def hot_tokens(hotwords: Iterable[str]) -> set:
    return {w for h in hotwords for w in words(h) if len(w) >= 4}


def near_miss(text: str, hot: set, ratio: float = 0.55) -> Optional[str]:
    """A word that looks like a hot word but isn't one ("code"/"cop" ~ "coke", "colour" ~ "cola"):
    '<word>~<hot word>'. Common words are never near misses."""
    for w in words(text):
        if w in hot or len(w) < 3 or w in COMMON:
            continue
        scored = [(difflib.SequenceMatcher(None, w, h).ratio(), h) for h in sorted(hot) if w[0] == h[0]]
        best = max(scored, key=lambda s: s[0], default=(0.0, ""))  # closest; ties -> alphabetical
        if best[0] >= ratio:
            return f"{w}~{best[1]}"
    return None


def reason(text: str, hot: set, barge: bool = False, short_words: int = 0) -> Optional[str]:
    """Why this turn should be re-checked, or None. ``short_words``: also re-check turns of at most
    this many words -- off by default: on 28 labelled turns, with Nemotron boosted, re-checking
    the short ones fixed 3 and broke 2 ("Coca-Cola" -> "Coke-Cola", "Two." -> "That's two.").
    ``barge`` (said over the robot) is no longer a reason on its own: live 11-30, 11 such re-checks
    fixed nothing (punctuation only), broke 3 ("Okay." -> "for here.", "Bye." -> "back up.",
    "Uh." -> Russian subtitles credit) and took 0.6-1.5 s each while the TTS shared the GPU."""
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
    m = near_miss(text, hot)
    return f"near miss {m}" if m else None
