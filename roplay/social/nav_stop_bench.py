"""N1's bar in the twin session (docs/research/navigation_plan_1212.md §9): "go to the shelf" ... "stop" -> the base
brakes < 0.35 s after the stop word.

One run: the social brain with the nav tools on the twin's kinematic base (real time), the real BrainVoice. "go to the
shelf" (a scripted decision: go_to(place=shelf)) starts the drive off the turn; while it drives, a chatty line is
answered and the drive goes on; then "Stop." arrives as the voice loop hands a stop phrase over
(`BrainVoice.stop_heard`, loop.py) -> the barge-in's job is the drive (`SocialBrain.gesture_job`) -> `stop_gesture` ->
`NavTools.stop` -> the drive loop's tick wakes on the cancel and brakes. Measured: transcript -> the brake tick (wall
clock), the speed then, the twin's braking time and roll. "Stop." is said once the base is at its top speed (the most to brake). The stop word's own share before its transcript (the ASR's
end of word) is ASR_STOP_S: plan §6's budget, not measured here (no audio in the twin).

    python -m roplay.social.nav_stop_bench --runs 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Dict

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.reflex import Ears

STOP_BAR_S = 0.35  # s, N1's pass bar: the stop word -> stopped (plan §9)
ASR_STOP_S = 0.30  # s, the ASR's end of word on the voice's stop path (plan §6 latency budget; ESTIMATE, robot-day)
GO_LINE, CHAT_LINE, STOP_LINE = "go to the shelf", "how are you today?", "Stop."
PLACE = "shelf"
WAIT_S = 30.0  # s, longest a run waits for the drive to end (a home -> shelf trip is 9 s at 0.3 m/s)
AT_SPEED = 0.95  # "stop" is said once the base reaches this share of its top speed (the worst case: the most to brake)
POLL_S = 0.01  # s, how often the bench reads the base's speed while waiting for that


def _decide(msgs):
    last = msgs[-1]
    if last.get("role") == "tool":
        return Decision("")
    text = last["content"] if isinstance(last["content"], str) else ""
    if "go to" in text:
        return Decision("On it.", "go_to", {"place": PLACE}, calls=[("go_to", {"place": PLACE})])
    return Decision("Fine, thanks.")


def nav_brain(speed: str, cfg: Dict = None, speedup: float = 1.0):
    """The social brain (no gestures) with the nav tools on the twin's base at `speed`."""
    from roplay.social import nav_lane
    from roplay.social.session_live import social_brain
    from roplay.social.speech_sight import load_session_config
    from roplay.social.speech_sight_bench import StubSkills

    cfg = cfg or load_session_config()
    cfg = {**cfg, "nav": {**cfg["nav"], "default": True, "speed": speed, "speedup": speedup}}
    b = social_brain("default", StubSkills(), ScriptedDecider(_decide), Ears(), cfg)
    driver, venue = nav_lane.twin_driver(cfg)
    tools = nav_lane.NavTools(nav_lane.venue_places(venue, cfg["nav"]["place_aliases"]), driver, on_done=b.say_aside)
    nav_lane.wire(b, tools, cfg)
    return b, tools, driver


def drive_then_stop(speed: str = "ceiling", chat_first: bool = True) -> Dict:
    """One run: go, (chat,) wait until the base is at speed, "Stop."."""
    from roplay.voice.brain_link import BrainVoice

    b, tools, driver = nav_brain(speed)
    bv = BrainVoice(b)
    said = "".join(bv.stream(GO_LINE))
    kept = None
    if chat_first:  # while it turns toward the shelf
        reply = "".join(bv.stream(CHAT_LINE))
        kept = tools.job() == f"go_to:{PLACE}" and "Fine" in reply
    t_end = time.monotonic() + WAIT_S
    while abs(driver.base.v) < AT_SPEED * driver.base.lim.vx and tools.job() and time.monotonic() < t_end:
        time.sleep(POLL_S)
    running = tools.job()
    t_word = time.monotonic()
    bv.stop_heard(STOP_LINE)
    res = tools.wait(WAIT_S)
    seen = driver.stops[-1] if driver.stops else None
    out = {"speed": speed, "said": said, "job_at_stop": running, "chat_kept_driving": kept,
           "stopped": getattr(res, "status", None) == "stopped" and tools.job() is None,
           "transcript_to_brake_s": (seen["seen"] - t_word) if seen else None,
           "v_at_stop": seen["v"] if seen else None, "brake_s": seen["brake_s"] if seen else None,
           "roll_m": getattr(res, "brake_m", None)}
    if seen:
        out["word_to_brake_s"] = ASR_STOP_S + out["transcript_to_brake_s"]
        out["word_to_standstill_s"] = out["word_to_brake_s"] + seen["brake_s"]
    return out


def bench(runs: int, speeds=("ceiling", "vendor")) -> Dict:
    out = {}
    for sp in speeds:
        rs = [drive_then_stop(sp, chat_first=(i == 0)) for i in range(runs)]
        lat = [r["transcript_to_brake_s"] for r in rs if r["transcript_to_brake_s"] is not None]
        out[sp] = {"runs": runs, "stopped": sum(r["stopped"] for r in rs), "chat_kept_driving": rs[0]["chat_kept_driving"],
                   "transcript_to_brake_ms": {"median": 1e3 * statistics.median(lat), "max": 1e3 * max(lat)},
                   "word_to_brake_s_max": ASR_STOP_S + max(lat),
                   "v_at_stop": statistics.median(r["v_at_stop"] for r in rs),
                   "brake_s": statistics.median(r["brake_s"] for r in rs),
                   "roll_m": statistics.median(r["roll_m"] for r in rs),
                   "word_to_standstill_s": statistics.median(r["word_to_standstill_s"] for r in rs),
                   "pass": all(r["stopped"] for r in rs) and ASR_STOP_S + max(lat) < STOP_BAR_S}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    r = bench(a.runs)
    print(json.dumps(r, indent=1))
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))
    return 0 if all(v["pass"] for v in r.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
