"""Speech while the arm picks, in the twin: today's hold vs sorting the words (rules or the decider), measured.

One run = the demo-1 table (data/robot/a4/demo_table.yaml), "Put the can in the bin, please.", and one line said as
the reach starts (or the lift). Per run: when the arm came to rest after the line's onset and how far the hand went
meanwhile, when the line was sorted, what the arm did, the task's end time against the same run with nothing said,
how many picks ran (a re-plan is a second pick) and decider calls, where the can and the sock ended.

    python -m roplay.orchestrator.next.interrupt_bench --out results/social/interrupt_bench_1210.json

Uses the sweep lock (~/roplay_data/factory/sweep.lock) and one process.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.orchestrator.next.gold import GoldDecider
from roplay.orchestrator.next.interrupts import MODES
from roplay.orchestrator.next.live_session import live_table_session, said
from roplay.orchestrator.reflex import DETECT_S

ORDER = "Put the can in the bin, please."
LINES = {"chat": "How was the weather today?", "chat_wait": "Wait, how heavy is that can?", "stop": "Stop!",
         "change": "Wait, I want the sock instead."}
MENU, ALIASES = ("can", "sock roll"), {"sock": "sock roll"}
REST_RAD_S = 0.05  # an arm is at rest under this joint speed, every joint (SimRobot.settle_time's own)
FAST_RAMP_S = 0.2  # s: a faster slow-down than the profile's (0.6 s), to measure the trade
SETTLE_AFTER_S = 1.0  # s of twin time kept running after the session ends
LOCK = Path.home() / "roplay_data" / "factory" / "sweep.lock"


class Probe:
    """Every control tick: the right arm's top joint speed and the hand's position (a step_watch, read-only)."""

    def __init__(self, robot, arm: str = "right"):
        self.r = robot
        joints = robot.profile.arms[arm].joints
        self.dofs = [robot.m.jnt_dofadr[robot.m.joint(j).id] for j in joints]
        self.hand = robot.m.jnt_bodyid[robot.m.joint(joints[-1]).id]
        self.dt = 1.0 / robot.profile.control.joint_servo_rate_hz
        self.rows: List[Tuple[float, float, np.ndarray]] = []
        self._next = 0.0

    def __call__(self) -> None:
        t = float(self.r.d.time)
        if t + 1e-9 < self._next:
            return
        self._next = t + self.dt
        self.rows.append((t, float(np.abs(self.r.d.qvel[self.dofs]).max()), self.r.d.xpos[self.hand].copy()))

    def rest_after(self, t0: float) -> Tuple[Optional[float], Optional[float]]:
        """(first time after t0 the arm is at rest, hand travel from t0 to then in m)."""
        p0 = next((p for t, _, p in self.rows if t >= t0), None)
        for t, v, p in self.rows:
            if t >= t0 and v < REST_RAD_S:
                return t, float(np.linalg.norm(p - p0))
        return None, None


def where(robot, body: str, table_h: float, bin_xy, bin_half) -> str:
    p = robot.d.body(body).xpos
    if abs(p[0] - bin_xy[0]) < bin_half[0] and abs(p[1] - bin_xy[1]) < bin_half[1] and p[2] < table_h + 0.2:
        return "bin"
    return "table" if p[2] > table_h - 0.05 else "floor"


def run_one(mode: str, line_key: Optional[str], persona: str = "hothead", trigger=None,
            ramp_s: Optional[float] = None) -> Dict:
    """`trigger`: when the line starts: twin seconds, or an activity prefix ("pick:lift"). `ramp_s`: the time warp's
    ramp (None: from the profile, `soft_pause.ramp_from_profile`)."""
    from roplay.orchestrator.table_bench import SCENE
    from roplay.sim.tabletop import load

    meas = load(SCENE)
    script = [(0.0, ORDER)] + ([(trigger, LINES[line_key])] if line_key else [])
    dec = GoldDecider(MENU, aliases=ALIASES)
    t_wall = time.time()
    s = live_table_session(meas, persona, script, dec, mode=mode)
    if ramp_s is not None:
        s.warp.ramp_s = float(ramp_s)
    probe = Probe(s.robot)
    s.robot.step_watch = probe
    s.run(timeout=400)
    s.skills.wait(SETTLE_AFTER_S)  # (a session that ends on a hold: the arm's rest is still recorded)
    wall = time.time() - t_wall
    log = s.brain.tb.log
    onset = next((ln.onset for ln in s.customer.ears.lines if ln.text != ORDER), None)
    out: Dict = {"mode": mode, "line": line_key, "persona": persona, "trigger": trigger, "wall_s": round(wall, 1),
                 "ramp_s": round(s.warp.ramp_s, 3),
                 "end_s": round(max((r.t_end or 0) for r in log), 2) if log else None,
                 "picks": sum(1 for r in log if r.tool == "pick"), "decider_calls": dec.calls,
                 "receipts": [f"{r.tool}:{r.status}" for r in log],
                 "said": said(s.robot), "lane": [e.__dict__ for e in s.lane.events],
                 "warp_extra_s": round(s.warp.paused_s, 2)}
    b = meas.bin
    pick = next((r for r in log if r.tool == "pick"), None)
    if pick is not None:  # the pick's fastest moment (top arm joint speed)
        inside = [(t, v) for t, v, _ in probe.rows if pick.t_start <= t <= pick.t_end]
        if inside:
            t_pk, v_pk = max(inside, key=lambda x: x[1])
            out["peak"] = {"t": round(t_pk, 3), "rad_s": round(v_pk, 3)}
    out["can"] = where(s.robot, "can_0", meas.table.height, (b.x, b.y), (b.size[0] / 2, b.size[1] / 2))
    out["sock"] = where(s.robot, "sock_roll_0", meas.table.height, (b.x, b.y), (b.size[0] / 2, b.size[1] / 2))
    if onset is not None:
        out["onset_s"] = round(onset, 3)
        halted = next((e for e in s.lane.events if e.what == "halt"), None)
        verdict = next((e for e in s.lane.events if e.what == "verdict"), None)
        out["verdict_after_s"] = round(verdict.t - onset, 3) if verdict else None
        out["halt_after_s"] = round(halted.t - onset, 3) if halted else None
        t_rest, travel = probe.rest_after(onset + DETECT_S)
        out["rest_after_s"] = round(t_rest - onset, 3) if t_rest is not None else None
        out["hand_travel_mm"] = round(travel * 1e3, 1) if travel is not None else None
        # the time the arm was slowed or stopped for this line (soft pause: the warp's extra time; a hold: until
        # the next motion started, from the receipts)
        stopped = next((r for r in log if r.status == "stopped"), None)
        if stopped is not None:
            nxt = next((r for r in log if (r.t_start or 0) > stopped.t_end and r.tool in ("pick", "place", "discard")), None)
            out["stopped_until_next_motion_s"] = round((nxt.t_start - stopped.t_end), 2) if nxt else None
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--lines", default=",".join(LINES))
    a = ap.parse_args(argv)
    os.environ.setdefault("ROPLAY_FAILURE_LOG", "0")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(LOCK)  # one sweep at a time: fails if another holds it
    try:
        rows = [run_one("pause_rules", None)]
        onset = round(rows[0]["peak"]["t"] - DETECT_S, 3)  # the voice is detected at the pick's fastest moment
        print(json.dumps({k: rows[0][k] for k in ("mode", "line", "end_s", "picks", "peak")}), flush=True)
        for mode in a.modes.split(","):
            for key in a.lines.split(","):
                rows.append(run_one(mode, key, trigger=onset))
                print(json.dumps({k: rows[-1].get(k) for k in ("mode", "line", "end_s", "picks", "verdict_after_s",
                                                               "rest_after_s", "hand_travel_mm", "can", "sock")}), flush=True)
        for key in ("chat", "stop", "change"):  # a faster ramp: the arm at rest sooner, a harder slow-down
            rows.append(run_one("pause_rules", key, trigger=onset, ramp_s=FAST_RAMP_S))
            print(json.dumps({k: rows[-1].get(k) for k in ("mode", "ramp_s", "line", "end_s", "rest_after_s",
                                                           "hand_travel_mm")}), flush=True)
        for persona in ("hothead", "rookie"):  # a change while the can is in the hand: the persona's row
            rows.append(run_one("pause_rules", "change", persona=persona, trigger="pick:lift"))
            print(json.dumps({k: rows[-1].get(k) for k in ("persona", "trigger", "end_s", "receipts", "can", "sock")}),
                  flush=True)
    finally:
        os.rmdir(LOCK)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
