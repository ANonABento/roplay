"""A fake voice process for the console on a desk (no robot, no voice stack): Start session's whole path, for the UI
check of every flow state (plan console_redesign_1213 M5).

    python -m roplay.runtime.g2.console.server --fake-feed --fake-voice --log $W/live.log --data $W/data --port 8823

With it, the console's `live.sh start` writes the voice process's own start-up lines into the console's log, as the
real one does (`[voice] step <id> ok|fail: ...`, then `[voice] ready ...`), STEP_S apart; `stop` / `end` stop it. The
health poll sees it as the running voice process, the brain's LLM answers, and home.py's check / go answer "at the
start pose" (nothing moves: there is no robot). Everything else is the real console: flow.py, the gate, the events.

    $ROPLAY_FAKE_VOICE_FAIL=<step>[:<attempts>]   the voice fails at <step> (arm / eyes / models) on its first
                                                 <attempts> starts (default 1): Error, then a retry that passes

With Robot -> Settings -> Navigation on (the console's session_env says ROPLAY_NAV=1) and a twin arm, the fake voice
runs the real twin nav lane for the session: NavTools on the twin's kinematic base on session.yaml's venue, with the
console link (roplay.runtime.navigation.nav_link: status, inbox, taught places, the gate's stop), exactly as
roplay.social.nav_lane.attach wires it in a voice process (M10). $ROPLAY_FAKE_NAV_SPEEDUP runs its clock faster.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

FAIL_ENV = "ROPLAY_FAKE_VOICE_FAIL"
SPEEDUP_ENV = "ROPLAY_FAKE_NAV_SPEEDUP"
STEP_S = 0.6  # between two start-up lines (the real ones take seconds; the UI check wants to see each)
STEPS = ("arm", "eyes", "models")
DETAIL = {"arm": "twin arm up (fake voice)", "eyes": "EyesProcess (fake)", "models": "stt / tts / brain loaded (fake)"}


def parse_fail(spec: Optional[str]) -> Tuple[Optional[str], int]:
    """'arm:2' -> ('arm', 2); 'arm' -> ('arm', 1); '' -> (None, 0)."""
    if not spec:
        return None, 0
    step, _, n = spec.partition(":")
    return step.strip() or None, int(n) if n.strip().isdigit() else 1


class FakeVoice:
    def __init__(self, log_path: str, fail: Optional[str] = None, console: Any = None):
        self.log_path = log_path
        self.console = console
        self.argv: list = []
        self.nav: Any = None  # the twin nav lane's link (nav_link.Lane) while a session with nav runs
        self.fail_at, self.fails_left = parse_fail(fail)
        self.running = False
        self.starts = 0
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def line(self, msg: str) -> None:
        t = time.time()
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f",{int(t * 1000) % 1000:03d}"
        with open(self.log_path, "a") as f:
            f.write(f"{stamp} {msg}\n")

    def _run(self, steps) -> None:
        for sid in steps:
            if self._stop.wait(STEP_S):
                return
            if sid == self.fail_at and self.fails_left > 0:
                self.fails_left -= 1
                self.line(f"[voice] step    {sid} fail: RuntimeError: {sid} did not come up (fake voice, ${FAIL_ENV})")
                self.running = False
                return
            self.line(f"[voice] step    {sid} ok: {DETAIL.get(sid, 'ok')}")
        self._nav_start()
        if not self._stop.wait(STEP_S):
            self.line("[voice] system  MUTED (waiting for Go on the console): listening, not answering")
            self.line(f"[voice] ready   listening, {STEP_S * (len(steps) + 1):.1f} s after start (fake voice)")

    def live_sh(self, *args: str) -> Tuple[int, str]:
        what = args[0] if args else ""
        if what in ("start", "reuse"):
            if what == "reuse":
                return 1, "nothing parked (fake voice)"
            self.stop()
            self.starts += 1
            self._stop = threading.Event()
            self.running = True
            argv = list(args[1:])
            self.argv = argv
            steps = [s for s in STEPS if s != "eyes" or "--eyes" in argv]
            steps = steps if "--arm" in argv else ["models"]
            self._t = threading.Thread(target=self._run, args=(steps,), name="fake_voice", daemon=True)
            self._t.start()
            return 0, f"started pid {4000 + self.starts} (fake voice)"
        if what in ("stop", "end"):
            self.stop()
            return 0, "stopped (fake voice)"
        return 0, "ok (fake voice)"

    def stop(self) -> None:
        self._stop.set()
        self.running = False
        if self.nav is not None:
            self.nav.tools.stop("session ended")
            self.nav.close()
            self.nav = None

    def _nav_start(self) -> None:
        """The twin nav lane, as nav_lane.attach wires it with the console link (module doc)."""
        env = self.console.session_env() if self.console is not None else {}
        if env.get("ROPLAY_NAV") != "1" or "real" in self.argv:
            return
        from roplay.runtime.g2 import motion_gate
        from roplay.runtime.g2.console import navdesk
        from roplay.runtime.navigation import nav_link
        from roplay.runtime.navigation.nav_tools import NavTools
        from roplay.social import nav_lane

        cfg = {"nav": dict(navdesk.nav_cfg(), speedup=float(os.environ.get(SPEEDUP_ENV) or 1.0))}
        driver, venue = nav_lane.twin_driver(cfg)
        places = nav_lane.venue_places(venue, cfg["nav"].get("place_aliases"))
        nav_link.load_taught(places, env.get(nav_link.PLACES_ENV))
        tools = NavTools(places, driver, on_done=lambda said: self.line(f"[voice] nav     said aside: {said!r}"))
        self.nav = nav_link.Lane(tools, places.map_id, nav_link.status_path(), nav_link.inbox_path(),
                                 gate=motion_gate.state).start()
        self.line(f"[voice] social  nav: go_to / follow / remember_place offered; places: {', '.join(places.names())}")


def install(console: Any, log_path: str, fail: Optional[str] = None) -> FakeVoice:
    """The console's voice process, brain check and home.py, faked (module doc)."""
    fv = FakeVoice(log_path, fail if fail is not None else os.environ.get(FAIL_ENV), console)
    poll = console.health.poll

    def fake_poll(*a, **k) -> Dict[str, Any]:
        r = poll(*a, **k)
        r["procs"] = {**(r.get("procs") or {}), "voice": fv.running, "tts": True}
        return r

    console.health.poll = fake_poll
    console.health.procs = lambda: {"voice": fv.running}
    console.live_sh = fv.live_sh
    console.llm_check = lambda url: None
    console.run_home = lambda what, pose, timeout=300.0: (True, f"at the start pose '{pose}' (fake: nothing moves)")
    console.run_home_result = lambda what, pose, timeout=300.0: {"ok": True, "rc": 0, "why": f"at the start pose '{pose}' (fake)"}
    console.voice_parked = lambda: None
    return fv
