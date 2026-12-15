"""Speed-cap study (twin model only): blade speed envelope at each joint-speed cap, and the share of
incoming balls the arm could return at each cap (roplay.rally.cap_analysis). No robot.

    .venv/bin/python scripts/rally_cap_study.py --n 40 --out out/ping_pong/cap_study.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

# kind -> (speed range m/s, spin kind, |spin| rad/s). "slow_feed": the slowest balls that still reach
# the robot's end after one bounce (drag: below ~4.5 m/s a flat ball can't cross the table)
KINDS = {
    "slow_feed": ((4.2, 5.0), None, (0, 0)),
    "gentle": ((5.0, 6.5), None, (0, 0)),
    "topspin_drive": ((5.5, 6.5), "top", (90, 180)),
    "backspin_push": ((4.5, 6.0), "back", (60, 140)),
    "sidespin": ((5.0, 6.5), "side", (60, 140)),
    "fast_drive": ((7.0, 9.0), "top", (60, 120)),
}
CAPS = (0.3, 0.45, 0.5, 0.6, 0.75, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="shots per kind")
    ap.add_argument("--spread", type=float, default=0.30, help="person's target y spread (m) about the middle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--commit", type=float, default=0.27)
    ap.add_argument("--dm", default=None, help="DeepMind ball-state file (rallies.json, CC-BY 4.0): add its human hits")
    ap.add_argument("--dm-n", type=int, default=150)
    ap.add_argument("--only-dm", action="store_true", help="skip the synthetic shot kinds")
    ap.add_argument("--ready", default=None, help="JSON with a ready pose ({'q': ...}; e.g. the P2 pose): react from there")
    ap.add_argument("--out", default="out/ping_pong/cap_study.json")
    a = ap.parse_args()

    import roplay.rally.rally_play as rp
    from roplay.rally.cap_analysis import CapStudy, summarize
    from roplay.rally.routine import READY_X
    from roplay.rally.sim_launcher import aim
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    t0 = time.time()
    tw = RallyTwin(seed=a.seed, stand_name="rally_stand", vel_override=3.6)
    if a.ready:  # the same check rally_eval applies to --ready: gate with the swing margin + position rules
        from roplay.rally.swing import FAST_MARGIN
        from roplay.robot.safety import position_violations

        q_r = {k: float(v) for k, v in json.loads(Path(a.ready).read_text())["q"].items()}
        if position_violations(tw.rally.kin.profile, q_r) or not tw.rally.gate.pose(q_r, FAST_MARGIN).ok:
            raise SystemExit(f"--ready {a.ready}: refused by the gate / position rules")
        tw.rally._q_rally_ready = q_r
    q_ready = rp.ready_pose(tw.rally)
    lib = SwingLibrary.build_or_load(tw.rally, q_ready)
    st = CapStudy(tw.rally, lib, q_ready, commit_s=a.commit)
    rng = np.random.default_rng(a.seed)
    mid = float(tw.rally.zones["middle"][1])

    # envelope: the ready pose, and a sample of library contact poses (all faces, the whole window)
    cells = np.argwhere(lib.ok)
    pick = cells[rng.choice(len(cells), size=min(300, len(cells)), replace=False)]
    qs = [dict(zip(lib.names, lib.Q[tuple(c)])) for c in pick]
    env_ready = st.envelope([q_ready], CAPS)
    env_window = st.envelope(qs, CAPS)

    verdicts = []
    for kind, (speeds, spin_kind, mags) in ({} if a.only_dm else KINDS).items():
        made = 0
        for _ in range(a.n * 4):
            if made >= a.n:
                break
            t = np.array([READY_X + rng.uniform(0.0, 0.25), mid + rng.uniform(-a.spread, a.spread), 0.30])
            s = aim(t, rng, speeds, spin_kind=spin_kind, spin_mag=rng.uniform(*mags), kind=kind)
            if s is None:
                continue
            verdicts.append(st.verdict(s, kind))
            made += 1
    if a.dm:
        from roplay.rally.shot_data import load_dm_shots

        verdicts += [st.verdict(s, "dm_human") for s in load_dm_shots(a.dm, limit=a.dm_n, seed=a.seed)]
    summ = summarize(verdicts, CAPS)
    rows = [v.__dict__ for v in verdicts]
    out = {"args": vars(a), "caps": CAPS, "ball_params": st.prm.__dict__,
           "envelope_ready": env_ready, "envelope_window": env_window, "summary": summ,
           "balls": rows, "wall_s": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=lambda x: None if x != x else str(x)))
    print(json.dumps({"envelope_ready": env_ready, "envelope_window": env_window}, indent=None))
    for g, s in summ.items():
        print(g, "n", s["n"], "reach", s["reachable"], "dead-block", s["dead_block"], "median cap", s["median_cap_react"],
              "push", s["median_push_ms"])
        print("   react ", s["react"])
        print("   preset", s["preset"])
    print("wall", out["wall_s"], "s")


if __name__ == "__main__":
    main()
