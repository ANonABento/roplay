"""The Process interface (docs/research/processes_design_1216.md section 3.1).

A process is something that runs on after the call that started it returned: a watch (reads only: the glance, a
pose watcher) or a control (moves body parts: a nav job, a gesture, the idle breath, a rally point).

    class Process(Protocol):
        name, kind, parts, budget
        start(args) -> Receipt      "started" at once, or "refused" with why (nothing moved)
        stop(reason) -> None        idempotent; returns within stop_ms
        status() -> str             one line, <= 80 chars
        events() -> list[Event]     drained by the manager; Event(t, text, wake, data)
        outcome                     None while running; the one Receipt at the end

M0 (observe only): today's running things are wrapped by thin adapters (roplay.processes.adapters) that report to
the manager; the manager never starts or stops them itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Protocol, runtime_checkable

WATCH, CONTROL = "watch", "control"
Kind = Literal["watch", "control"]
STATUS_MAX = 80  # a status line's length (the state block's lines, M1)
STOP_MS = 50.0  # a process's stop returns within this, unless it says otherwise


@dataclass(frozen=True)
class Budget:
    """What a process declares it uses (section 3.7). M0 only logs it; admission waits for Thor numbers."""
    cpu_cores: float = 0.0
    gpu_share: float = 0.0
    rate_hz: float = 0.0
    gpu_mem_gb: float = 0.0
    note: str = ""  # where the numbers come from ("estimate", "Mac", "Thor")

    def line(self) -> str:
        bits = [f"{k} {v:g}" for k, v in (("cpu", self.cpu_cores), ("gpu", self.gpu_share), ("hz", self.rate_hz),
                                          ("gpu_gb", self.gpu_mem_gb)) if v]
        return ", ".join(bits) + (f" ({self.note})" if self.note else "") if bits else "none declared"


@dataclass
class Event:
    t: float  # monotonic
    text: str
    wake: bool = False  # would wake the brain (M3); M0 only records it
    data: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Process(Protocol):
    name: str
    kind: str
    parts: FrozenSet[str]
    budget: Budget
    outcome: Optional[Any]

    def start(self, args: Dict[str, Any]) -> Any: ...

    def stop(self, reason: str) -> None: ...

    def status(self) -> str: ...

    def events(self) -> List[Event]: ...


def clip_line(s: str, n: int = STATUS_MAX) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."
