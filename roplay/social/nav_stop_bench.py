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
    python -m roplay.social.nav_stop_bench --runs 10 --driver fake   # 12-14: the robot's driver (real_nav) on the
                                                                     # fake vendor GDK: transcript -> cancel_task sent

With `--driver fake` the drive is `real_nav.RealNavDriver` (normal_navi under the gate) on `fake_vendor`: the stop ends
in the vendor's cancel_task, timed on the fake's clock (real time), and the base brakes as the fake vendor does. The
fake's normal_navi drives at the vendor's 0.7 m/s whatever the speed setting (it has no speed input), so one run set.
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


def nav_brain(speed: str, cfg: Dict = None, speedup: float = 1.0, driver: str = "twin"):
    """The social brain (no gestures) with the nav tools on the twin's base at `speed` (`driver` "fake": real_nav on
    the fake vendor GDK)."""
    from roplay.social import nav_lane
    from roplay.social.session_live import social_brain
    from roplay.social.speech_sight import load_session_config
    from roplay.social.speech_sight_bench import StubSkills

    cfg = cfg or load_session_config()
    cfg = {**cfg, "nav": {**cfg["nav"], "default": True, "speed": speed, "speedup": speedup}}
    b = social_brain("default", StubSkills(), ScriptedDecider(_decide), Ears(), cfg)
    twin, venue = nav_lane.twin_driver(cfg)
    d = nav_lane.fake_robot_driver(cfg, venue) if driver == "fake" else twin
    tools = nav_lane.NavTools(nav_lane.venue_places(venue, cfg["nav"]["place_aliases"]), d, on_done=b.say_aside)
    nav_lane.wire(b, tools, cfg)
    return b, tools, d


def drive_then_stop(speed: str = "ceiling", chat_first: bool = True, driver_kind: str = "twin") -> Dict:
    """One run: go, (chat,) wait until the base is at speed, "Stop."."""
    from roplay.voice.brain_link import BrainVoice

    if driver_kind == "fake":
        return _fake_run(speed, chat_first)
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


def _fake_run(speed: str, chat_first: bool) -> Dict:
    """drive_then_stop on real_nav + the fake vendor: transcript -> cancel_task sent, on the fake's clock."""
    from roplay.runtime.navigation.base_limits import VENDOR_BRAKE, VENDOR_VX
    from roplay.voice.brain_link import BrainVoice

    b, tools, driver = nav_brain(speed, driver="fake")
    w = driver.world
    try:
        bv = BrainVoice(b)
        said = "".join(bv.stream(GO_LINE))
        kept = None
        if chat_first:
            reply = "".join(bv.stream(CHAT_LINE))
            kept = tools.job() == f"go_to:{PLACE}" and "Fine" in reply
        t_end = time.monotonic() + WAIT_S
        while abs(w.vx) < AT_SPEED * VENDOR_VX and tools.job() and time.monotonic() < t_end:
            time.sleep(POLL_S)
        running, v = tools.job(), abs(w.vx)
        t_word = time.perf_counter()
        bv.stop_heard(STOP_LINE)
        res = tools.wait(WAIT_S)
        cancel = next((t for t, n in list(w.call_wall) if n == "cancel_task" and t >= t_word), None)
        out = {"speed": speed, "driver": "fake", "said": said, "job_at_stop": running, "chat_kept_driving": kept,
               "stopped": getattr(res, "status", None) == "stopped" and tools.job() is None,
               "transcript_to_brake_s": (cancel - t_word) if cancel is not None else None, "v_at_stop": v,
               "brake_s": v / VENDOR_BRAKE, "roll_m": getattr(res, "brake_m", None)}
        if cancel is not None:
            out["word_to_brake_s"] = ASR_STOP_S + out["transcript_to_brake_s"]
            out["word_to_standstill_s"] = out["word_to_brake_s"] + out["brake_s"]
        return out
    finally:
        driver.close()


def bench(runs: int, speeds=("ceiling", "vendor"), driver_kind: str = "twin") -> Dict:
    out = {}
    if driver_kind == "fake":
        speeds = speeds[:1]  # (the fake's normal_navi drives at the vendor's speed whatever the setting)
    for sp in speeds:
        rs = [drive_then_stop(sp, chat_first=(i == 0), driver_kind=driver_kind) for i in range(runs)]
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
    ap.add_argument("--driver", default="twin", choices=("twin", "fake"),
                    help="twin: the kinematic base; fake: real_nav on the fake vendor GDK (12-14)")
    a = ap.parse_args(argv)
    r = bench(a.runs, driver_kind=a.driver)
    print(json.dumps(r, indent=1))
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))
    return 0 if all(v["pass"] for v in r.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
