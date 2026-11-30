"""Qwen3-TTS sidecar: a separate process that speaks over a unix socket, so the voice loop never
imports it. It runs in its own venv (transformers 5.15 + faster-qwen3-tts + qwentts.cpp built for
the Thor's sm_110, see ``bench/setup_qwentts.sh``) next to the live one (transformers 4.57 for NeMo),
and a crash or restart here only drops the voice loop to its Kokoro fallback.

    bash roplay/runtime/g2/voice/tts_sidecar.sh start|stop|status

Protocol, one request per connection (client: ``roplay.voice.backends.tts_sidecar``):
  -> one JSON line: {"text", "language", "chunk", and one of: "clone" (a persona voice locked
     by ``roplay.voice.voice_lock``: the 1.7B or 0.6B Base (``voice_lock.tts_size``) + its reference), "design"
     (+ "quant") for a voice description on the 1.7B VoiceDesign model, or "speaker" (+
     "instruct") for a built-in voice on the 0.6B CustomVoice model}
  <- one JSON line {"ok": true, "sr": 24000} once the first audio is ready (or {"ok": false, "error"}),
     then frames: little-endian uint32 byte count + float32 mono PCM; a zero count ends the reply.
The client closing the socket (barge-in) stops generation at the next chunk.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import struct
import time

import numpy as np

SOCK = os.environ.get("ROPLAY_TTS_SOCK", "/tmp/roplay-tts.sock")
GGUF = os.environ.get("ROPLAY_TTS_GGUF", "/data/roplay/bench/gguf")
REFS_ENV = os.environ.get("ROPLAY_VOICE_REFS") or None  # else the size's refs (voice_lock.REFS_BY_SIZE)
# comma list of mode:quant to load at start ("clone:<persona>" warms the clone model with that voice).
# Every persona has a locked voice, so only the clone model is loaded; VoiceDesign (~3 GB of GPU memory)
# loads on first use if an unlocked persona asks for it (11-30).
WARM = os.environ.get("ROPLAY_TTS_WARM", "clone:rookie")
TALKER = {"design": "qwen-talker-1.7b-voicedesign-{q}.gguf", "custom": "qwen-talker-0.6b-customvoice-{q}.gguf",
          "clone": "qwen-talker-{size}-base-{q}.gguf"}
QUANTS = ("Q8_0", "Q4_K_M")
log = logging.getLogger("roplay.tts")


class Models:
    """One loaded model per (mode, quant), loaded on first use and kept."""

    def __init__(self):
        self.m = {}
        self.refs: dict = {}  # locked voice name -> reference

    def clone(self, name: str):
        """(qwentts.cpp model, reference) for a locked voice; qwentts.cpp directly, since the
        reference is precomputed (speaker embedding + codes + transcript)."""
        if ("clone", "Q8_0") not in self.m:
            from qwentts_cpp import QwenTTS

            t0 = time.perf_counter()
            from roplay.voice.voice_lock import tts_size

            self.size = tts_size()
            self.m[("clone", "Q8_0")] = QwenTTS(os.path.join(GGUF, TALKER["clone"].format(size=self.size, q="Q8_0")),
                                                os.path.join(GGUF, "qwen-tokenizer-12hz-Q8_0.gguf"))
            log.info("[tts] loaded clone %s Q8_0 in %.1f s", self.size, time.perf_counter() - t0)
        m = self.m[("clone", "Q8_0")]
        if name not in self.refs:
            from qwentts_cpp import load_rvq_codes, load_speaker_embedding

            from roplay.voice.voice_lock import ref_paths

            from roplay.voice.voice_lock import REFS_BY_SIZE

            spk, rvq, txt = ref_paths(name, REFS_ENV or REFS_BY_SIZE[self.size])  # this model's size
            with open(txt) as f:
                self.refs[name] = dict(ref_spk_emb=load_speaker_embedding(spk),
                                       ref_codes=load_rvq_codes(rvq, m.num_codebooks()), ref_text=f.read().strip())
        return m, self.refs[name]

    def get(self, mode: str, quant: str):
        if mode == "custom" or quant not in QUANTS:
            quant = "Q8_0"  # the only 0.6B CustomVoice file we keep
        key = (mode, quant)
        if key not in self.m:
            from faster_qwen3_tts import FasterQwen3TTS

            t0 = time.perf_counter()
            codec = f"qwen-tokenizer-12hz-{'Q4_K_M' if quant == 'Q4_K_M' else 'Q8_0'}.gguf"
            self.m[key] = FasterQwen3TTS.from_pretrained(
                "unused", backend="ggml",
                gguf_talker_path=os.path.join(GGUF, TALKER[mode].format(q=quant)),
                gguf_codec_path=os.path.join(GGUF, codec))
            log.info("[tts] loaded %s %s in %.1f s", mode, quant, time.perf_counter() - t0)
        return self.m[key]

    def stream(self, req: dict):
        if req.get("clone"):
            m, ref = self.clone(req["clone"])
            first = int(req.get("chunk", 4))
            for pcm, sr in m.stream(text=req["text"], lang=(req.get("language") or "English").lower(),
                                    max_new_tokens=max_frames(req["text"]),
                                    first_chunk_frames=first if first in (1, 2, 4, 8) else 4, **ref):
                yield np.asarray(pcm, dtype=np.float32).reshape(-1), int(sr)
            return
        mode = "design" if req.get("design") else "custom"
        m = self.get(mode, req.get("quant") or "Q8_0")
        kw = dict(text=req["text"], language=req.get("language") or "English", chunk_size=int(req.get("chunk", 4)),
                  max_new_tokens=max_frames(req["text"]))
        if mode == "design":
            gen = m.generate_voice_design_streaming(instruct=req["design"], **kw)
        else:
            gen = m.generate_custom_voice_streaming(speaker=req.get("speaker") or "ryan",
                                                    instruct=req.get("instruct") or None, **kw)
        for chunk, sr, _ in gen:
            yield np.asarray(chunk, dtype=np.float32).reshape(-1), int(sr)


FPS = 12  # codec frames per second of audio


def max_frames(text: str) -> int:
    """Cap a piece's audio at ~2x its expected length (spoken here at ~0.04 s per character).
    Sampling can miss the end-of-speech token and run on as noise: 6 s of static after a 1.4 s
    "Our menu has cheeseburgers," was seen live."""
    return int(FPS * max(2.0, 0.5 + 0.08 * len(text)))


def _send_json(conn, obj) -> None:
    conn.sendall(json.dumps(obj).encode() + b"\n")


def handle(conn: socket.socket, models: Models) -> None:
    f = conn.makefile("rb")
    line = f.readline()
    if not line:
        return
    req = json.loads(line)
    t0 = time.perf_counter()
    first, n, sr = None, 0, 24000
    gen = models.stream(req)
    try:
        for chunk, sr in gen:
            if first is None:
                first = time.perf_counter() - t0
                _send_json(conn, {"ok": True, "sr": sr})
            b = chunk.tobytes()
            conn.sendall(struct.pack("<I", len(b)) + b)
            n += len(chunk)
        if first is None:
            _send_json(conn, {"ok": True, "sr": sr})
        conn.sendall(struct.pack("<I", 0))
        total = time.perf_counter() - t0
        if n / sr >= max_frames(req["text"]) / FPS - 0.1:
            log.warning("[tts] hit the length cap (%.2f s): the model ran on  %r", n / sr, req["text"][:60])
        mode = "clone" if req.get("clone") else "design" if req.get("design") else "custom"
        log.info("[tts] %-6s first %4.0f ms  RTF %.2f  %.2f s audio  %r", mode,
                 1e3 * (first or total), total / max(n / sr, 1e-6), n / sr, req["text"][:60])
    except (BrokenPipeError, ConnectionResetError):
        gen.close()  # the voice loop hung up (barge-in): stop generating
        log.info("[tts] cancelled after %.2f s audio  %r", n / sr, req["text"][:60])
    except Exception as ex:  # noqa: BLE001 -- a bad request must not kill the sidecar
        log.exception("[tts] request failed")
        if first is None:  # after the header the client just sees the connection end
            _send_json(conn, {"ok": False, "error": repr(ex)})


def main() -> None:
    path = os.environ.get("ROPLAY_LOG_FILE")  # size-capped (10 MB x 3) when run as a service
    if path:
        from logging.handlers import RotatingFileHandler

        handlers = [RotatingFileHandler(path, maxBytes=10 << 20, backupCount=2)]
    else:
        handlers = [logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
    models = Models()
    for item in filter(None, WARM.split(",")):  # load + warm: the first generation is ~1 s slower
        mode, quant = item.split(":")
        req = {"text": "Warming up.", "quant": quant, **({"design": "A calm voice."} if mode == "design" else {}),
               **({"clone": quant} if mode == "clone" else {})}  # clone:<persona> warms that voice
        for _ in models.stream(req):
            pass
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK)
    os.chmod(SOCK, 0o660)
    srv.listen(4)
    log.info("[tts] ready on %s", SOCK)
    while True:  # one reply at a time: the voice loop speaks one piece at a time anyway
        conn, _ = srv.accept()
        with conn:
            try:
                handle(conn, models)
            except OSError:  # client gone before we could answer
                pass
            except Exception:  # noqa: BLE001 -- e.g. a malformed request line; keep serving
                log.exception("[tts] bad request")


if __name__ == "__main__":
    main()
