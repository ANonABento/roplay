"""Patch TensorRT-Edge-LLM's streaming so a character split across tokens doesn't kill the reply.

Robot 12-12 17:10:57: Gemma streamed 'I think you me' and the stream died with
`Streaming tool request failed: 'utf-8' codec can't decode byte 0xc3 in position 4: unexpected end of data`
(the "é" of "Olé", whose two bytes came in two tokens). The voice said "I think you me" and stopped.

The cause is in tensorrt_edgellm 0.12.0 `server/runtime/engine.py`. Each streamed chunk's text comes from the native
side as one UTF-8 string per chunk, and turning it into a Python str raises when the chunk ends part-way
through a character. The fix keeps one incremental UTF-8 decoder per stream:
- a chunk that doesn't decode gives its raw bytes (`UnicodeDecodeError.object`) to the decoder, which holds
  the unfinished character until the next chunk completes it;
- a chunk that does decode goes through the same decoder, so any bytes it was holding come out first.

Idempotent: it does nothing once the marker is in. Back up first; `--check` only reports. Run it after every
tensorrt_edgellm upgrade (on the Thor: the Edge-LLM venv at /data/roplay/edgellm/venv), then restart the server.

    python scripts/edgellm_utf8_patch.py [--engine PATH] [--check]
"""

from __future__ import annotations

import argparse
import glob
import shutil
import sys
from pathlib import Path

MARKER = "# --- roplay patch: streamed UTF-8 (scripts/edgellm_utf8_patch.py) ---"
DEFAULT_GLOB = "/data/roplay/edgellm/venv/lib/python3*/site-packages/tensorrt_edgellm/server/runtime/engine.py"

# (anchor that must occur exactly once, line added after it): one decoder per stream, made where each loop starts
DECODER_AT = (
    ("        text_done = text_channel is None\n", "        _roplay_utf8 = _roplay_decoder()\n"),  # the audio+text stream
    ("            saw_finished = False\n", "            _roplay_utf8 = _roplay_decoder()\n"),  # the text stream
)
TEXT_FROM = "text=chunk.text,"
TEXT_TO = "text=_roplay_chunk_text(chunk, _roplay_utf8),"
TEXT_SITES = 2  # tensorrt_edgellm 0.12.0: the two streaming loops

HELPERS = f'''

{MARKER}
import codecs as _roplay_codecs


def _roplay_decoder():
    """One per stream: holds the bytes of a character not yet complete ("replace": never raises)."""
    return _roplay_codecs.getincrementaldecoder("utf-8")("replace")


def _roplay_chunk_text(chunk, dec):
    """A chunk's text through the stream's decoder; a chunk that ends mid-character gives its raw bytes."""
    try:
        raw = chunk.text.encode("utf-8")
    except UnicodeDecodeError as e:
        raw = bytes(e.object)
    return dec.decode(raw, final=bool(chunk.finished))
'''


def patch(src: str) -> str:
    """The patched source (ValueError if the file isn't the version this patch was written for)."""
    if MARKER in src:
        return src
    if src.count(TEXT_FROM) != TEXT_SITES:
        raise ValueError(f"expected {TEXT_SITES} x {TEXT_FROM!r}, found {src.count(TEXT_FROM)}: another version")
    for anchor, line in DECODER_AT:
        if src.count(anchor) != 1:
            raise ValueError(f"anchor {anchor.strip()!r} found {src.count(anchor)} times: another version")
        src = src.replace(anchor, anchor + line)
    return src.replace(TEXT_FROM, TEXT_TO) + HELPERS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default=None, help=f"engine.py to patch (default: {DEFAULT_GLOB})")
    ap.add_argument("--check", action="store_true", help="only report whether it is patched")
    a = ap.parse_args(argv)
    paths = [a.engine] if a.engine else sorted(glob.glob(DEFAULT_GLOB))
    if not paths:
        print(f"no engine.py at {DEFAULT_GLOB}", file=sys.stderr)
        return 2
    path = Path(paths[0])
    src = path.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"patched already: {path}")
        return 0
    if a.check:
        print(f"NOT patched: {path}")
        return 1
    new = patch(src)
    backup = path.with_name(path.name + ".orig_roplay")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(new, encoding="utf-8")
    compile(new, str(path), "exec")
    print(f"patched: {path} (backup {backup})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
