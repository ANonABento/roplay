"""One log line for a failure that is caught and carried on from (an `except ...: pass` that could hide a real problem).

    try:
        robot.end_servo()
    except Exception as sw:  # noqa: BLE001
        swallowed("gesture: end_servo", sw)

Only ever called from an except block: nothing is added to the path that works. It changes no control flow and does
not raise (the standard library's logging catches its own formatting and handler errors; the text is formatted there).

Rate limit: the same `what` failing with the same exception type is logged once per `every_s` seconds (default 30), so
a read that fails on every tick of a servo / frame / poll loop costs one line, not one per tick. `every_s=0`: every
time (a one-off event that must never be dropped, as a STOP that could not be latched).

Standard library only, so it loads anywhere the package does. The tools in this directory that run flat on the Thor
(`from g2common import ...`) do not import it: they log the same way inline.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, Tuple

EVERY_S = 30.0
_LAST: Dict[Tuple[str, str, str], float] = {}  # (logger, what, exception type) -> monotonic time of its last line


def swallowed(what: str, exc: BaseException, logger: str = "roplay.voice", every_s: float = EVERY_S,
              error: bool = False) -> None:
    """Log `what` failed with `exc` on `logger` (see the module doc). `what`: a constant few words. `error`: at ERROR
    (a failure that leaves the robot less safe than the code meant), else WARNING."""
    kind = type(exc).__name__
    if every_s > 0:
        key = (logger, what, kind)
        now = time.monotonic()
        last = _LAST.get(key)
        if last is not None and now - last < every_s:
            return
        _LAST[key] = now
    logging.getLogger(logger).log(logging.ERROR if error else logging.WARNING, "%s failed (carried on): %s: %s", what, kind, exc)
