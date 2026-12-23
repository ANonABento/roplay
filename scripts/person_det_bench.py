"""Identity switches of follow's tracker with and without appearance re-id, on emulated detections
(roplay.runtime.navigation.person_det_emul: the 12-22 measured detector + OSNet x0.25 rates). Pure numpy, seconds.

Scenarios (robot still at the origin, 10 Hz head frames, the head's misses as emulated):
  cross    -- ours walks away along +x, another person walks toward the robot 0.3 m to the side; as they pass, ours is
              hidden behind them for 0.5 s
  swap     -- the two walk side by side 0.5 m apart and swap sides (ours crosses behind the other, hidden 0.4 s)
  stranger -- ours walks out of view; 1 s later a stranger stands where ours was last seen

A switch: the track ends nearer the other person than ours (stranger: the track took the stranger at all).

    PYTHONPATH=. .venv/bin/python scripts/person_det_bench.py [--seeds 200] [--out results/nav_simbench/sim2-person/id_switch.json]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402

from roplay.runtime.navigation import person_det_emul as emu  # noqa: E402
from roplay.runtime.navigation.person_reid import ReidGate  # noqa: E402
from roplay.runtime.navigation.person_tracker import PersonTracker  # noqa: E402


def _paths(kind):
    if kind == "cross":
        return (lambda t: (2.0 + 0.8 * t, 0.0)), (lambda t: (5.0 - 0.8 * t, 0.3)), (14, 19), None
    if kind == "swap":
        def ours(t):
            return (2.0 + 0.6 * t, 0.25 - 0.5 * min(1.0, max(0.0, (t - 1.5) / 1.0)))

        def other(t):
            return (2.0 + 0.6 * t, -0.25 + 0.5 * min(1.0, max(0.0, (t - 1.5) / 1.0)))
        return ours, other, (17, 21), None
    # stranger: ours leaves the view at t = 1.5 s, the stranger appears at their last spot from t = 2.5 s
    return (lambda t: (2.5, 0.6 * t)), (lambda t: (2.5, 0.9)), (15, 99), 25


def run(kind: str, reid: bool, seed: int) -> bool:
    rng = np.random.default_rng(seed)
    st = emu.EmuState()
    ours, other, hidden, other_from = _paths(kind)
    tr = PersonTracker(use_lidar=False)
    if reid:
        tr.reid = ReidGate()
    p0 = [ours(0.0)] + ([other(0.0)] if other_from is None else [])
    e0 = [emu.person_embedding(0, rng, state=st)] + ([emu.person_embedding(1, rng, state=st)] if other_from is None
                                                    else [])
    tr.start(0.0, p0, ours(0.0), embs=e0 if reid else None)
    took_stranger = False
    for k in range(1, 40):
        t = 0.1 * k
        truth = []
        if not hidden[0] <= k <= hidden[1]:
            truth.append(emu.SimPerson(0, ours(t), math.hypot(*ours(t))))
        if other_from is None or k >= other_from:
            truth.append(emu.SimPerson(1, other(t), math.hypot(*other(t))))
        dets = emu.emulate(truth, rng, state=st)
        out = tr.update(t, (0.0, 0.0, 0.0), [d.xy for d in dets], (), embs=[d.emb for d in dets] if reid else None)
        if other_from is not None and k >= other_from and out.seen and tr.last_det is not None and \
                math.dist(tr.last_det, other(t)) < 0.3:
            took_stranger = True
    if other_from is not None:
        return took_stranger
    end = (tr.track.x, tr.track.y)
    return math.dist(end, other(3.9)) < math.dist(end, ours(3.9))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default="results/nav_simbench/sim2-person/id_switch.json")
    a = ap.parse_args()
    res = {}
    for kind in ("cross", "swap", "stranger"):
        for reid in (False, True):
            n = sum(run(kind, reid, s) for s in range(a.seeds))
            res[f"{kind}/{'reid' if reid else 'motion'}"] = round(n / a.seeds, 3)
            print(kind, "reid" if reid else "motion", "switch rate", res[f"{kind}/{'reid' if reid else 'motion'}"])
    out = {"switch_rate": res, "seeds": a.seeds, "rates": "person_det_emul.MEASURED (12-22)",
           "note": "emulated detections; re-id sims fitted to the measured OSNet x0.25 same/different distributions"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
