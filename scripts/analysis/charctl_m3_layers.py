"""Character controller M3: each (head clip x hold pose) pair of character.yaml `layers`, pre-checked in the twin as a
session's pre-rehearsal does (RealGestures._chained with check_layers -> precheck_layers -> rehearse_in_twin), at each
speed class a session uses, in the open scene and at the demo table, from the rest pose the M1 tests use.

    python scripts/analysis/charctl_m3_layers.py --out results/charctl/m3_layers.json

Each row: the pair's verdict and why, the share of the head clip that fits the head's safe range over the hold, the
layer's planned seconds, its rehearsal's contacts and clearance violations (the twin's ClearanceGate: 8 mm robot to
itself -- the hand to the head -- 20 mm to the world), and the play path's cost with and without the layers (ms; no
rehearsal there).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CLASSES = ("vendor_limits", "envelope", "near")  # gesture_player.class_for_use: the vendor's limits, operator, near
SCENES = (("open", None), ("demo", REPO / "data/robot/a4/demo_table.yaml"))  # M0/M1's scenes


REPEATS = 5  # the play path's cost: the median of this many runs (one run is noisy)


def _ms(fn) -> float:
    import statistics

    out = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def main() -> int:
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import worlds as W
    from roplay.sim.tabletop import load
    from tests.test_charctl_m1 import _twin_rg

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/charctl/m3_layers.json"))
    a = ap.parse_args()
    rows = []
    for scene, path in SCENES:
        meas = W.table_meas("open", 0) if path is None else load(str(path))
        for klass in CLASSES:
            rg, rest = _twin_rg(C.load_config())
            for name in (rg.char.get("layers") or {}):
                ph = rg.phased(name)
                t0 = time.perf_counter()
                res, plan, bad = rg._chained(name, ph, meas, rest, klass, check_layers=True)
                pre_s = time.perf_counter() - t0
                play_ms = _ms(lambda: rg._chained(name, ph, meas, rest, klass))  # the play's path: cached only
                layers = rg.char.pop("layers")
                base_ms = _ms(lambda: rg._chained(name, ph, meas, rest, klass))  # the same without M3's layers
                rg.char["layers"] = layers
                checks = res.get("layers") or {c: {"ok": False, "why": "the held gesture itself is refused here"}
                                                for c in rg.char["layers"][name]}
                for clip, v in checks.items():
                    rows.append({"scene": scene, "class": klass, "hold": name, "head": clip,
                                 "held_gesture_ok": not bad, "why_held_refused": bad[0] if bad else None,
                                 "ok": bool(v.get("ok")) and plan is not None and clip in plan.layers,
                                 "why": v.get("why"), "share": v.get("share"), "layer_s": v.get("s"),
                                 "contacts": v.get("contacts"), "clearance_violations": v.get("clearance_violations"),
                                 "min_gap_mm": v.get("min_gap_mm"),
                                 "precheck_s": round(pre_s, 2), "play_path_ms": round(play_ms, 1),
                                 "play_path_ms_without_layers": round(base_ms, 1)})
                    print(json.dumps(rows[-1]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
