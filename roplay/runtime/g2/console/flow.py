"""The console's one session state (pure: no I/O; server.py drives it and the page shows it).

    Off --[Start session]--> Starting --(every step ok)--> Ready --[Go]--> Live --[END SESSION]--> Ended
                                 |  (a step fails)                              (the voice loop dies)
                                 +--> Error (names the step and its error) <-----------+
    Ended / Error --[Start session]--> Starting ...

Starting runs its steps in order and shows each with a tick or its error: the brain's LLM answers,
the arms are driven to the start pose (RESET), the voice process is started (muted), and the voice
process reports its own steps as it loads (the arm -- the robot's GDK or the twin --, the eyes, the
speech models and brain); its "ready" line ends Starting. Any failure is Error, naming the step and
its error; the console tears down what it started (the voice process). STOP while Starting ends it
the same way (Ended: stopped by the operator).

Retry from the failed step (plan M5, GitHub's "re-run failed jobs"): Error --[Retry]--> Starting again with the same
picks, attempt n+1. A step the console ran itself whose result still holds is KEPT (shown ok, marked kept, with why):
today that is RESET when the gate stayed at START with nothing moving since (GO checks the pose again before the gate
opens, so a kept RESET never skips a check). The voice process's steps always run again (Error tore the process down).
The failed attempts are kept beside the new one (the last KEEP_ATTEMPTS).

Ready: everything loaded, the voice muted (it hears but never answers, says nothing), the motion gate
closed at START. Go opens the gate (START's own check: the arms at the start pose), unmutes the voice
and it greets: Live. PAUSE / RESUME / STOP / RESET / END SESSION in Live are the gate's, unchanged.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Optional

OFF, STARTING, READY, LIVE, ENDED, ERROR = "off", "starting", "ready", "live", "ended", "error"

LABELS = {
    "llm": "Brain LLM reachable",
    "reset": "Arms at the start pose (RESET)",
    "voice": "Voice process started",
    "arm": "Robot connection (GDK)",
    "eyes": "Eyes available",
    "models": "Speech models and brain loaded",
}
VOICE_STEPS = ("arm", "eyes", "models")  # reported by the voice process itself (run.py step())
KEEP_ATTEMPTS = 3  # failed attempts shown beside a retry (the page's "attempt 2 of ..." list)
KEEPABLE = ("reset",)  # steps a retry may keep (the console's own, with a result that can still hold)


class Flow:
    """The state, the steps (each pending / running / ok / fail with its detail) and why it ended."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.state = OFF
        self.steps: List[Dict[str, Any]] = []
        self.error: Optional[Dict[str, Any]] = None  # {step, label, why} in Error
        self.ended: Optional[str] = None  # why it ended (Ended / Error)
        self.since = clock()
        self.aborted: Optional[str] = None  # STOP / END SESSION while Starting
        self.attempt = 0  # this start's attempt number (1 on a fresh start, +1 on each retry)
        self.attempts: List[Dict[str, Any]] = []  # the failed attempts before this one (retry), oldest first

    def begin(self, ids: Iterable[str], labels: Optional[Dict[str, str]] = None, kept: Optional[Dict[str, str]] = None,
              retry: bool = False) -> None:
        """Starting: the steps `ids`, all pending, except `kept` ({step: why}, a retry only: shown ok and marked)."""
        labels = {**LABELS, **(labels or {})}
        if retry and self.state == ERROR:
            self.attempts = (self.attempts + [{"attempt": self.attempt, "at": self.since, "error": self.error,
                                               "steps": [dict(s) for s in self.steps]}])[-KEEP_ATTEMPTS:]
            self.attempt += 1
        else:
            self.attempts, self.attempt = [], 1
        self.state, self.error, self.ended, self.aborted = STARTING, None, None, None
        self.since = self.clock()
        self.steps = [{"id": i, "label": labels.get(i, i), "state": "pending", "detail": "", "at": None} for i in ids]
        for s in self.steps:
            if retry and s["id"] in (kept or {}):
                s.update(state="ok", detail=(kept or {})[s["id"]], at=self.since, kept=True)

    def keepable(self, sid: str) -> bool:
        """May a retry keep step `sid`: in Error, it is one of KEEPABLE, it finished ok and came before the failure."""
        if self.state != ERROR or sid not in KEEPABLE or self.error is None:
            return False
        ids = [s["id"] for s in self.steps]
        s = self.step(sid)
        return s is not None and s["state"] == "ok" and self.error["step"] in ids and \
            ids.index(sid) < ids.index(self.error["step"])

    def step(self, sid: str) -> Optional[Dict[str, Any]]:
        return next((s for s in self.steps if s["id"] == sid), None)

    def has(self, sid: str) -> bool:
        return self.step(sid) is not None

    def run(self, sid: str, detail: str = "") -> None:
        s = self.step(sid)
        if s is not None and self.state == STARTING:
            s.update(state="running", detail=detail, at=self.clock())

    def ok(self, sid: str, detail: str = "") -> None:
        s = self.step(sid)
        if s is not None and self.state == STARTING:
            s.update(state="ok", detail=detail or s["detail"], at=self.clock())

    def fail(self, sid: str, why: str) -> None:
        """A step failed: Error, naming it. (Only while Starting; the first failure is the one shown.)"""
        if self.state != STARTING:
            return
        s = self.step(sid)
        if s is None:  # (not one of this session's steps: the voice said something unexpected)
            s = {"id": sid, "label": LABELS.get(sid, sid), "state": "pending", "detail": "", "at": None}
            self.steps.append(s)
        s.update(state="fail", detail=why, at=self.clock())
        self.state, self.error = ERROR, {"step": sid, "label": s["label"], "why": why}
        self.ended = f"{s['label']}: {why}"

    def current(self) -> Optional[str]:
        """The step being worked on (running, else the first pending one), or None."""
        s = next((s for s in self.steps if s["state"] == "running"), None) or \
            next((s for s in self.steps if s["state"] == "pending"), None)
        return s["id"] if s else None

    def all_ok(self) -> bool:
        return bool(self.steps) and all(s["state"] == "ok" for s in self.steps)

    def ready(self) -> None:
        if self.state == STARTING:
            self.state = READY

    def go(self) -> None:
        if self.state == READY:
            self.state = LIVE

    def adopt(self) -> None:
        """A voice loop started some other way (live.sh by hand): Live, no steps."""
        self.state, self.steps, self.error, self.ended = LIVE, [], None, None

    def end(self, why: str, error: bool = False) -> None:
        """Ended (or Error) once the session is gone."""
        if error:
            sid = self.current() or "voice"
            self.state = ERROR
            self.error = self.error or {"step": sid, "label": LABELS.get(sid, sid), "why": why}
        elif self.state != ERROR:
            self.state = ENDED
        self.ended = self.ended if self.state == ERROR and self.ended else why

    def msg(self) -> Dict[str, Any]:
        return {"state": self.state, "steps": [dict(s) for s in self.steps], "error": self.error,
                "ended_why": self.ended, "state_since": self.since, "attempt": self.attempt,
                "attempts": [dict(a) for a in self.attempts],
                "retry_from": self.error["step"] if self.state == ERROR and self.error else None}
