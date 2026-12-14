"""One WebSocket's sends, never held up by its own slow link.

aiohttp's send_str / send_bytes write the frame at once but then wait for the socket to drain once more than
64 KB is queued, without a timeout. One frozen page (a laptop asleep, a dead tunnel with TCP still up) made every
broadcast wait on it for minutes: the gate, health and arm loops, and the driving page's own handlers (its
pause / resume / stop broadcast), so that page's heartbeats sat unread and the dead-man tripped (12-11 audit).

    box = Outbox(ws, drop=lambda why: ...)    # one per client
    await box.send(text)                      # at most SEND_WAIT_S here; then this client catches up on its own
    await box.send(frame, droppable=True)     # a video frame: skipped while the client is behind

A send that finishes within SEND_WAIT_S (the usual case: nothing to drain) is done in place, in order. One that
doesn't keeps going in a task of its own; meanwhile this client's next messages wait in its backlog (in order) and
droppable ones are skipped. A backlog past MAX_BACKLOG bytes, or a send that fails, drops the client (`drop(why)`:
the caller forgets it and closes it). Nothing here waits on another client.
"""

from __future__ import annotations

import asyncio
import collections
from typing import Callable, Deque, Optional, Union

SEND_WAIT_S = 0.05  # s a send may hold its caller (a healthy socket takes one loop turn)
MAX_BACKLOG = 4 << 20  # bytes behind before the client is dropped (the gate's 10 Hz lines: many minutes' worth)


class Outbox:
    def __init__(self, ws, drop: Optional[Callable[[str], None]] = None, wait_s: float = SEND_WAIT_S,
                 max_backlog: int = MAX_BACKLOG) -> None:
        self.ws, self.drop_cb, self.wait_s, self.max_backlog = ws, drop, wait_s, max_backlog
        self.backlog: Deque[Union[str, bytes]] = collections.deque()
        self.size = 0
        self.task: Optional[asyncio.Task] = None  # the catch-up while behind
        self.dropped = False
        self.skipped = 0

    @property
    def behind(self) -> bool:
        return self.task is not None

    def _raw(self, data: Union[str, bytes]):
        return self.ws.send_str(data) if isinstance(data, str) else self.ws.send_bytes(data)

    async def send(self, data: Union[str, bytes], droppable: bool = False) -> bool:
        """Send `data`; False: not sent (dropped client, or skipped while behind)."""
        if self.dropped:
            return False
        if self.task is not None:  # behind: in order after what is waiting, or skipped
            if droppable:
                self.skipped += 1
                return False
            self.backlog.append(data)
            self.size += len(data)
            if self.size > self.max_backlog:
                self._drop(f"{self.size >> 10} KB behind")
            return False
        t = asyncio.ensure_future(self._raw(data))
        try:
            await asyncio.wait_for(asyncio.shield(t), self.wait_s)
            return True
        except asyncio.TimeoutError:
            if not self.dropped:
                self.task = asyncio.ensure_future(self._catch_up(t))
            return True
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 -- a client that went away
            self._drop(f"send failed ({type(e).__name__})")
            return False

    async def _catch_up(self, first: "asyncio.Future") -> None:
        try:
            await first
            while self.backlog and not self.dropped:
                data = self.backlog.popleft()
                self.size -= len(data)
                await self._raw(data)
        except asyncio.CancelledError:
            pass
        except Exception as e:  # noqa: BLE001
            self._drop(f"send failed ({type(e).__name__})")
        finally:
            self.task = None

    def _drop(self, why: str) -> None:
        if self.dropped:
            return
        self.dropped = True
        self.backlog.clear()
        self.size = 0
        t, self.task = self.task, None
        if t is not None and t is not asyncio.current_task():
            t.cancel()
        if self.drop_cb is not None:
            self.drop_cb(why)

    def close(self) -> None:
        """The client is gone: stop catching up (no callback)."""
        self.dropped = True
        self.backlog.clear()
        t, self.task = self.task, None
        if t is not None and t is not asyncio.current_task():
            t.cancel()
