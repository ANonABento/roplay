"""The TTS sidecar's per-piece audio cap (live 11-30: 9 % of pieces were cut mid-word at it)."""

import numpy as np

from roplay.voice.backends import tts_sidecar as ts
from roplay.voice.types import Audio

CREAMY = "Thats our most popular one—big, creamy,"


def test_cap_leaves_room_for_slow_speech():
    # cut live at exactly the old cap (int(12 * (0.5 + 0.08 n)) frames at the codec's real 12.5 fps)
    for text, cut_s in [(CREAMY, 3.44), ("What can I get you today?", 2.40), ("One order of fifty tacos", 2.32),
                        ("We have classic cheese, bacon, or the spicy pepper jack.", 4.72)]:
        old = int(12 * max(2.0, 0.5 + 0.08 * len(text)))
        assert round(cut_s * ts.FPS) == old  # what happened: the old cap, in 12.5 Hz frames
        assert ts.max_frames(text) / ts.FPS > 1.5 * cut_s  # now well past where it was cut
    n = len(CREAMY)
    assert ts.max_frames(CREAMY) / ts.FPS > 0.5 + 0.11 * n + 0.6  # slowest live rate + a dash pause
    assert ts.max_frames("Sure!") / ts.FPS == 2.0  # a run-on of static is still stopped
    assert ts.capped(ts.max_frames(CREAMY) / ts.FPS, CREAMY) and not ts.capped(3.44, CREAMY)


def test_capped_audio_is_not_learned_and_old_cache_is_not_replayed(tmp_path):
    t = ts.SidecarTTS(sock=str(tmp_path / "none.sock"), cache_dir=str(tmp_path))
    t._refs["burnout"] = b"ref"
    cut = Audio(np.zeros(int(ts.max_frames(CREAMY) / ts.FPS * 24000), np.float32), 24000)
    t._learn("burnout", CREAMY, [cut])
    assert t.learned == 0 and t._phrase("burnout", CREAMY) is None
    old = t._key_file("burnout", ts.phrase_key(CREAMY), "phrases")  # where the old cap's audio was kept
    import os
    os.makedirs(os.path.dirname(old), exist_ok=True)
    np.save(old, np.zeros(82560, np.float32))
    assert t._phrase("burnout", CREAMY) is None  # clipped audio from before isn't played again
    ok = Audio(np.zeros(24000 * 3, np.float32), 24000)
    t._learn("burnout", CREAMY, [ok])
    assert t.learned == 1 and len(t._phrase("burnout", CREAMY).samples) == 24000 * 3
