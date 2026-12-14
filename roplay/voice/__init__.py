"""Voice stack: speech-to-text, text-to-speech and the listen -> respond -> speak loop.

Robot-agnostic. Backends are picked by name and wrapped with a fallback:

    stt = make_stt("nemotron", fallback="parakeet")
    tts = make_tts("kokoro")  # or make_tts("qwen3", fallback="kokoro")

Robot-specific audio in/out lives with the robot runtime (``roplay.runtime.g2.voice`` for the
G2). Heavy ML imports happen inside each backend, so this package imports on any machine.
"""

from roplay.voice.registry import STT_BACKENDS, TTS_BACKENDS, make_stt, make_tts
from roplay.voice.types import Audio, Transcript, Utterance
from roplay.voice.voices import VoiceSpec, load_voices

__all__ = [
    "Audio",
    "STT_BACKENDS",
    "TTS_BACKENDS",
    "Transcript",
    "Utterance",
    "VoiceSpec",
    "load_voices",
    "make_stt",
    "make_tts",
]
