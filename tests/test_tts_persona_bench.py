"""The persona TTS bench's text and scoring helpers (scripts/voice/tts_persona_bench.py); no models."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "voice"))

import tts_persona_bench as B  # noqa: E402


def test_lines_go_through_the_robots_text_steps():
    assert B.robot_text("*sighs* Let me see what we have.") == ["sighs Let me see what we have."]
    assert B.robot_text("Hola, buenas tardes. ¿Qué le puedo servir hoy?") == ["Hola, buenas tardes.", "Qué le puedo servir hoy?"]
    assert B.words("¡Órale, mi hombre!") == ["orale", "mi", "hombre"] and B.words("Mmm-hmm.") == ["mmm", "hmm"]
    lines = B.load_lines(None, ["sounds", "accent"])
    assert set(lines) == {"sounds", "accent"} and all("lang" not in x for x in lines["accent"])
    spell = {x.get("spelling") for x in lines["sounds"]}
    assert {"Hmm", "Hmmm…", "Mmm-hmm", "Ay", "*sighs*", "(sighs)", "Haaah…", "Pfff", "Jaja", "Ha ha", "Uh…", "Eh?"} <= spell


def test_word_match_and_sound_verdicts():
    assert B.in_order(["a", "b", "c"], ["a", "x", "c", "b"]) == 2
    assert B.split_spec("design:1000@spanish") == ("design", "1000", "spanish") and B.engine_name("design:1000@spanish") == "design_1000_es"
    assert B.engine_name("clone:/x/mateo_2.wav") == "clone_mateo_2" and B.engine_name("kokoro-en:em_alex") == "kokoro-en_em_alex"
    sigh = {"text": "(sighs) Let me see what we have.", "carrier": B.CARRIER, "sound": "sigh"}
    assert B.sound_verdict(sigh, "Sighs. Let me see what we have.", 2.0, 1.2, False).startswith("read out")
    assert B.sound_verdict(sigh, "Let me see what we have.", 1.25, 1.2, False) == "silent / skipped"
    assert B.sound_verdict(sigh, "Ah, let me see what we have.", 1.9, 1.2, False) == "sound: ah"
    assert B.sound_verdict({"text": "Pfff.", "sound": "pff"}, "P F F.", 0.9, None, False).startswith("spelled out")
    assert B.sound_verdict({"text": "Hmm.", "sound": "hmm"}, "", 0.6, None, False) == "sound: (no words heard)"
    assert B.sound_verdict({"text": "Hmm.", "sound": "hmm"}, "Hmm.", 4.5, None, True).startswith("odd")
    assert B.sound_verdict({"text": "*sighs*", "sound": "sigh"}, "Size.", 0.7, None, False).startswith("read out")
    assert B.sound_verdict({"text": "Jaja.", "sound": "laugh"}, "Zha Zha!", 0.8, None, False) == "odd: heard 'zha zha'"
    assert B.sound_verdict({"text": "Jaja.", "sound": "laugh"}, "Ha ha ha ha.", 0.8, None, False) == "sound: ha ha ha ha"
    assert B.sound_verdict({"text": "Ay.", "sound": "ay"}, "I...", 0.5, None, False) == "sound: i"


def test_real_speaker_clips_carry_their_transcript_and_pitch_fit_bands(tmp_path):
    wav = tmp_path / "spk_1.wav"
    wav.write_bytes(b"")
    assert B.clip_text(str(wav), "default") == "default" and B.clip_provenance(str(wav)) is None
    (tmp_path / "spk_1.txt").write_text("Yes yes, it's fine.\n")
    (tmp_path / "spk_1.provenance.json").write_text('{"licence": "CC0 1.0"}')
    assert B.clip_text(str(wav), "default") == "Yes yes, it's fine." and B.clip_provenance(str(wav))["licence"] == "CC0 1.0"
    assert B.pitch_fit(140) == 1.0 and B.pitch_fit(90) == 0.0 and B.pitch_fit(250) == 0.0 and 0 < B.pitch_fit(110) < 1
    assert B.pitch_fit(None) is None


def test_measure_finds_voiced_time_and_gaps():
    sr = B.RATE
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    x = np.concatenate([tone, np.zeros(sr, np.float32), tone])
    m = B.measure(x, sr)
    assert abs(m["voiced_s"] - 2.0) < 0.05 and abs(m["gap_s"] - 1.0) < 0.05
