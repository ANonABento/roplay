"""scripts/edgellm_utf8_patch.py: a character split across streamed chunks comes out whole (robot 12-12, "Olé")."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "edgellm_utf8_patch", Path(__file__).resolve().parents[1] / "scripts" / "edgellm_utf8_patch.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)

ENGINE = '''import threading

def stream_a(text_channel, chunk):
    def _iterate():
        text_done = text_channel is None
        yield dict(text=chunk.text, x=1)

def stream_b(channel, chunk):
    if True:
        if True:
            saw_finished = False
            yield dict(text=chunk.text, x=2)
'''


class Chunk:
    """A native chunk: `.text` raises as nanobind does when the bytes end part-way through a character."""

    def __init__(self, raw: bytes, finished: bool = False):
        self.raw, self.finished = raw, finished

    @property
    def text(self):
        return self.raw.decode("utf-8")


def helpers():
    ns: dict = {}
    exec(P.patch(ENGINE), ns)  # noqa: S102 -- the patched test module
    return ns


def test_split_character_comes_out_whole():
    ns = helpers()
    dec = ns["_roplay_decoder"]()
    word = "I think you mean Olé!".encode()
    cut = word.index("é".encode()) + 1  # the 0xc3 ends the first chunk, as on the robot
    parts = [Chunk(word[:cut]), Chunk(word[cut:], finished=True)]
    assert "".join(ns["_roplay_chunk_text"](c, dec) for c in parts) == "I think you mean Olé!"


def test_plain_chunks_unchanged():
    ns = helpers()
    dec = ns["_roplay_decoder"]()
    assert [ns["_roplay_chunk_text"](Chunk(b), dec) for b in (b"Hi ", "Órale".encode(), b"!")] == ["Hi ", "Órale", "!"]


def test_idempotent_and_both_sites():
    once = P.patch(ENGINE)
    assert P.patch(once) == once
    assert once.count(P.TEXT_TO) == 2 and once.count("_roplay_utf8 = _roplay_decoder()") == 2


def test_other_version_refused():
    with pytest.raises(ValueError):
        P.patch(ENGINE.replace("saw_finished = False", "done = False"))
