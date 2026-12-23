"""roplay.runtime.g2.swallowed: one log line for a caught-and-carried-on failure, rate-limited, never raising."""

import logging

from roplay.runtime.g2 import swallowed as SW


class _BadStr(Exception):
    def __str__(self):
        raise RuntimeError("no text")


def test_one_line_per_kind_within_the_window_and_every_time_when_asked(caplog, monkeypatch):
    monkeypatch.setattr(SW, "_LAST", {})
    with caplog.at_level(logging.WARNING, logger="roplay.nav"):
        for _ in range(5):
            SW.swallowed("t: read", ValueError("x"), logger="roplay.nav")
        SW.swallowed("t: read", OSError("y"), logger="roplay.nav")  # another kind of failure: its own line
        for _ in range(2):
            SW.swallowed("t: stop", ValueError("z"), logger="roplay.nav", every_s=0, error=True)
    lines = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert lines == [(logging.WARNING, "t: read failed (carried on): ValueError: x"),
                     (logging.WARNING, "t: read failed (carried on): OSError: y"),
                     (logging.ERROR, "t: stop failed (carried on): ValueError: z"),
                     (logging.ERROR, "t: stop failed (carried on): ValueError: z")]


def test_it_logs_again_after_the_window(caplog, monkeypatch):
    monkeypatch.setattr(SW, "_LAST", {})
    now = [100.0]
    monkeypatch.setattr(SW.time, "monotonic", lambda: now[0])
    with caplog.at_level(logging.WARNING, logger="roplay.voice"):
        SW.swallowed("t: tick", KeyError("a"))
        now[0] += SW.EVERY_S - 1
        SW.swallowed("t: tick", KeyError("a"))
        now[0] += 2
        SW.swallowed("t: tick", KeyError("a"))
    assert len(caplog.records) == 2


def test_an_exception_that_cannot_be_printed_does_not_get_out(monkeypatch):
    monkeypatch.setattr(SW, "_LAST", {})
    monkeypatch.setattr(logging, "raiseExceptions", False)  # (the handler's own report of it: not on stderr here)
    h = logging.StreamHandler()
    log = logging.getLogger("roplay.voice")
    log.addHandler(h)
    try:
        SW.swallowed("t: odd", _BadStr(), every_s=0)
    finally:
        log.removeHandler(h)
