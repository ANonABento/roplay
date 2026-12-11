"""Ping pong live: a person talks, the robot plays -- the voice loop drives the rally's brain
(roplay.rally.toolbox: play_point / play_rally / rest / say / act), like demo 1's TableLive.

- **Stop words, not chatter.** During a point only stop words hold the arm ("nice shot!" doesn't):
  `RallyVoice` hands every partial and final transcript to the rally's stop-word reflex the moment
  it's heard (a point's tool call is still running then; the brain answers after). The voice loop's
  barge-in "hold" (any real word) is *not* wired to the arm here (`reflex.trip` only logs).
- **Safety first.** The rally's own gate, clearance watch, person stop and the robot's motion gate
  (console START / PAUSE / STOP) are unchanged. An operator stop or a safety violation puts the arm
  out of service for the session: every later tool but `say` is refused.
- **Twin only for now.** arm="twin": the rally twin at the robot's own speed cap (0.3 rad/s: the zone
  game; `play_rally` is refused, as on the robot). arm="real" refuses to start until robot day has
  cleared it (docs/research/ping_pong_robot_day.md, stages 1-3): the paddle mount measured, the stereo
  lens read, the table calibrated, the person watch checked on the real arm.
- **The end.** `close()` holds any point in flight, waits for the brain, rests the paddle, logs the
  session to $ROPLAY_DATA/ping_pong/<time>_live_twin.json.

    live = RallyLive.open(persona, decider, arm="twin")
    respond = live.voice                       # a BrainVoice
    ...
    live.close(respond)
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from roplay.voice.brain_link import BrainVoice

log = logging.getLogger("roplay.voice")
DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
OPERATOR_STOPS = ("MotionStopped", "SafetyViolation")
REAL_NOT_CLEARED = ("ping pong on the real arm starts after robot day clears it (stages 1-3 of "
                    "docs/research/ping_pong_robot_day.md: paddle mount measured, stereo lens read, table "
                    "calibrated, person watch checked on the real arm); use arm: twin")


class RallyVoice(BrainVoice):
    """BrainVoice whose transcripts (partial and final) reach the rally's stop-word reflex at once."""

    def __init__(self, brain, rally, join_s: float = 30.0):
        super().__init__(brain, join_s)
        self.rally = rally

    def _hear(self, text: str) -> None:
        if text and self.rally.reflex.heard(text):
            log.info("[voice] arm     stop word: %r", text)

    def prepare(self, partial: str) -> None:
        self._hear(partial)
        super().prepare(partial)

    def stream(self, text: str, stop=None) -> Iterator[str]:  # (BrainVoice.stream_stops: the loop passes stop=)
        self._hear(text)
        yield from super().stream(text, stop)


class _NoHold:
    """run.py wires the barge-in "hold" to `reflex.trip`: during a rally any word must not stop the arm."""

    held: list = []

    def trip(self, why: str = "the person started talking") -> None:
        log.debug("[voice] arm     (rally: speech doesn't hold the arm; stop words do) %s", why)


class RallyLive:
    def __init__(self, brain, rally, twin=None, real: bool = False):
        self.brain, self.rally, self.twin, self.real = brain, rally, twin, real
        self.voice = RallyVoice(brain, rally)
        self.reflex = _NoHold()
        self.down: Optional[str] = None
        self.out: Dict[str, Any] = {}
        self.t0 = time.time()
        self._closed = False
        tb = brain.tb
        self._call = tb.call
        tb.call = self.call

    @classmethod
    def open(cls, persona, decider, arm: str = "twin", seed: int = 0) -> "RallyLive":
        from roplay.rally.toolbox import rally_brain

        if arm == "real":
            raise RuntimeError(REAL_NOT_CLEARED)
        if arm != "twin":
            raise ValueError(f"arm is twin or real, not {arm!r}")
        from roplay.rally.twin import RallyTwin

        tw = RallyTwin(seed=seed)  # the robot's own cap (0.3 rad/s): the zone game; rallies refused
        brain = rally_brain(tw.rally, persona, decider)
        log.info("[voice] arm     ping pong, twin (robot speed cap: zone game only)")
        return cls(brain, tw.rally, twin=tw)

    def call(self, name: str, args=None):
        from roplay.storage.schemas import Receipt

        if self.down and name != "say":
            r = Receipt(tool=name, args=dict(args or {}), status="refused",
                        say=f"The arm is out of service ({self.down}). Don't try again: tell the player a "
                            f"staff member has to reset you.")
            self.brain.tb.log.append(r)
            return r
        try:
            return self._call(name, args)
        except Exception as e:  # noqa: BLE001 -- the arm's errors become a receipt; the loop keeps talking
            why = f"{type(e).__name__}: {e}"
            if type(e).__name__ in OPERATOR_STOPS or self.real:
                self.down = "stopped by the operator or a safety check" if type(e).__name__ in OPERATOR_STOPS \
                    else "a software error"
                self.out.update(why=why, held_for_operator=True)
                log.warning("[voice] arm     %s (%s): holding for the operator", self.down, why)
            else:
                log.exception("[voice] arm     twin error in %s", name)
            r = Receipt(tool=name, args=dict(args or {}), status="failed",
                        say=f"{name} failed ({type(e).__name__})." + (f" The arm is out of service ({self.down})."
                                                                   if self.down else ""))
            self.brain.tb.log.append(r)
            return r

    def close(self, respond=None, join_s: float = 20.0) -> Dict[str, Any]:
        """Hold a point in flight (a stop word), wait for the brain's turn, rest the paddle, log."""
        if self._closed:
            return self.out
        self._closed = True
        self.rally.reflex.heard("stop")
        self.brain.cancel.set()
        worker = getattr(respond, "_worker", None)
        if worker is not None and worker.is_alive():
            worker.join(join_s)
        if not self.down:
            self.rally.reflex(0.0)  # consume the session-end stop: the rest move mustn't be held by it
            try:
                r = self._call("rest", {})
                self.out["rest"] = r.status
            except Exception as e:  # noqa: BLE001
                self.out["rest_error"] = f"{type(e).__name__}: {e}"
        self.out["points"] = self.rally.points
        self._save()
        return self.out

    def _save(self) -> None:
        turns = [{"heard": t.heard, "steps": [{"say": s.decision.say, "tool": s.decision.tool, "args": s.decision.args,
                                                **({"status": s.receipt.status, "result": s.receipt.say}
                                                   if s.receipt else {})} for s in t.steps]}
                 for t in self.brain.turns]
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)), "live": True, "real": self.real,
               "persona": self.brain.persona.persona_id, "turns": turns, "out": self.out,
               "stop_words_ignored": list(self.rally.reflex.ignored)[-50:], "wall_s": round(time.time() - self.t0, 1),
               "models": getattr(self, "models", None)}  # the voice process's (run.py session_models)
        try:
            d = DATA / "ping_pong"
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{time.strftime('%Y%m%d_%H%M%S')}_live_{'real' if self.real else 'twin'}.json"
            p.write_text(json.dumps(rec, indent=1, default=str))
            log.info("[voice] arm     log %s", p)
        except OSError as e:
            log.warning("[voice] arm     log not saved: %s", e)
