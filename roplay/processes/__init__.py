"""Processes: things that run on after the call that started them (docs/research/processes_design_1216.md).

M0 (this package today) is observe only: `observe_session(session)` builds the session's ProcessManager and wraps
what already runs (the glance, the gesture runner, the idle breath, nav jobs, the rally's points, a senses lane)
with thin adapters, so the manager sees each start, status and end and logs them (`[voice] process ...`). Nothing
reaches the brain, nothing is enforced, nothing new is offered: the session behaves exactly as without it.

Off switch: $ROPLAY_PROCESSES=0 (default on: the hooks are a deque append each, measured in
tests/test_processes_m0.py; the writer thread runs at nice 10 and reads only).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from roplay.processes.manager import ProcessManager, current  # noqa: F401
from roplay.processes.process import CONTROL, WATCH, Budget, Event, Process  # noqa: F401

log = logging.getLogger("roplay.voice")
ENV = "ROPLAY_PROCESSES"
OFF = ("0", "off", "false", "no")


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in OFF


def observe_session(session, name: str = "", **kw) -> Optional[ProcessManager]:
    """The manager for this live session (SocialLive, TableLive, RallyLive: duck-typed), with an adapter on each
    running thing it has; `session.close` also closes the manager (after the session's own close). None when off.
    Any failure here is logged and the session goes on without the manager (it never stops a session starting)."""
    if not enabled():
        return None
    from roplay.processes import adapters as A

    try:
        m = ProcessManager(name or type(session).__name__, **kw)
    except Exception:  # noqa: BLE001
        log.exception("[voice] process manager not started")
        return None
    seen = []

    def wrap(what: str, fn, *a) -> None:
        try:
            fn(m, *a)
            seen.append(what)
        except Exception:  # noqa: BLE001 -- that thing simply runs unobserved
            log.exception("[voice] process %s not observed", what)

    sight = getattr(session, "sight", None)
    if sight is not None and hasattr(sight, "lane"):
        wrap("glance", A.observe_sight, sight)
    runner = getattr(getattr(session, "brain", None), "runner", None)
    if runner is not None and hasattr(runner, "play"):
        wrap("gesture", A.observe_gestures, runner)
    idle = getattr(session, "idle", None)
    if idle is not None and hasattr(idle, "breaths"):
        wrap("idle", A.observe_idle, idle)
    nav = getattr(session, "nav", None)
    if nav is not None and hasattr(nav, "_start"):
        wrap("nav", A.observe_nav, nav)
    rally = getattr(session, "rally", None)
    if rally is not None and hasattr(rally, "play_point") and hasattr(getattr(session, "brain", None), "tb"):
        wrap("rally", A.observe_rally, session)
    senses = getattr(session, "senses", None)
    if senses is not None and hasattr(senses, "step"):
        wrap("senses", A.observe_senses, senses)
    close = getattr(session, "close", None)
    if callable(close):
        def closed(*a, **k):
            try:
                return close(*a, **k)
            finally:
                try:
                    m.close()
                except Exception:  # noqa: BLE001
                    log.exception("[voice] process manager close failed")
        session.close = closed
    session.processes = m
    log.info("[voice] process manager on (observe only, $%s=0 turns it off): %s", ENV, ", ".join(seen) or "nothing")
    return m
