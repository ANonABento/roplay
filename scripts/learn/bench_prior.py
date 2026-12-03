"""grasp_bench with and without a learned grip ranking, on the same seeds and the same code.

    python scripts/learn/bench_prior.py --rank none  --seeds 0-9 --out off.json
    python scripts/learn/bench_prior.py --rank prior --seeds 0-9 --out prior.json
    python scripts/learn/bench_prior.py --rank scorer --scorer roplay/learn/data/grip_scorer.json ...

Until the planner has the agreed hook (GrabPlanner.prior / plan(kind=...)), this installs it at
run time in each worker process, without editing the planner's files:
- `none`: nothing patched (the stock bench);
- `prior` / `scorer` (the hook as agreed with the A3 arm session): the planner's passes stay as
  they are (shallow-first, then the full set); in each, the stance chooser is asked for 3x as
  many candidates, re-sorted by reach score x weight(grip, item kind) and cut back; weight from
  `roplay.learn.grip_prior.GripPrior` (AgiBot teleop tilts) or `roplay.learn.grip_scorer`
  (P(hold) from twin + AgiBot grips). `*_flat`: also drop the shallow-first pass, one pass over
  the shallow "deep" grips + the full set, so the data alone orders them. Nothing is dropped: reach, clearance, IK and the grip log
  still decide what can run.
Every pick's candidate list is logged (`--cands`) so the scorer can be trained on what the
planner offered, not only on what it ran.
"""
import argparse
import contextvars
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("ROPLAY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

_kind = contextvars.ContextVar("kind", default=None)
_item = contextvars.ContextVar("item", default=None)


def kind_of(item_name: str) -> str:
    return re.sub(r"_\d+$", "", item_name or "").replace("_", " ")


def install(rank: str, scorer_path: str = "", cands_log: str = ""):
    from roplay.motion import stance

    weight = None
    flat = rank.endswith("_flat")
    rank = rank.replace("_flat", "")
    if rank == "prior":
        from roplay.learn.grip_prior import GripPrior

        prior = GripPrior.load()
        weight = prior.weight
    elif rank == "scorer":
        from roplay.learn.grip_scorer import GripScorer

        sc = GripScorer.load(scorer_path)
        weight = sc.weight_for_option
    def _item_geo():
        """height / width / centre (base frame) of the item being planned, from plan()'s arguments
        (0 for skill-driven picks: the scorer then uses the kind's nominal size)."""
        ctx = _item.get()
        if not ctx:
            return {}
        a = ctx[1]
        import math

        import numpy as np

        try:
            cw, h, wd, bp = np.asarray(a[0], float), float(a[1]), float(a[2]), a[4]
            x, y, yaw = bp
            c, s_ = math.cos(yaw), math.sin(yaw)
            cb = [c * (cw[0] - x) + s_ * (cw[1] - y), -s_ * (cw[0] - x) + c * (cw[1] - y)]
        except Exception:  # noqa: BLE001
            return {}
        return {"height": h or None, "width": wd or None, "center_base": cb}

    GP, SC = stance.GrabPlanner, stance.StanceChooser
    orig_plan, orig_choose, orig_pick_options = GP.plan, SC.choose, stance.pick_options

    def plan(self, qpos, item, *a, **k):
        t1, t2 = _kind.set(kind_of(item)), _item.set((item, a, k))
        try:
            if weight is None or not flat:
                return orig_plan(self, qpos, item, *a, **k)
            saved = stance.SHALLOW_TILTS
            stance.SHALLOW_TILTS = ()  # no separate shallow pass ...
            try:
                return orig_plan(self, qpos, item, *a, **k)
            finally:
                stance.SHALLOW_TILTS = saved
        finally:
            _kind.reset(t1)
            _item.reset(t2)

    def pick_options(*a, **k):
        # ... the shallow "deep" grips join the full set instead (only for the default call)
        if weight is None or not flat or "tilts_deg" in k:
            return orig_pick_options(*a, **k)
        return orig_pick_options(*a, **k) + \
            orig_pick_options(*a, **k, tilts_deg=(0.0, 10.0), top_down=False, deeper=stance.SHAPE_GRIP_DEEPER)

    def choose(self, options, *a, top: int = 1, **k):
        kind = _kind.get()
        if weight is None or kind is None or top <= 1:
            res = orig_choose(self, options, *a, top=top, **k)
        else:
            res = orig_choose(self, options, *a, top=3 * top, **k)
            if not isinstance(res, list):
                res = [res]
            w = {i: weight(o.name, kind, **_item_geo()) if rank == "scorer" else weight(o.name, kind)
                 for i, o in enumerate(options)}
            res = sorted(res, key=lambda s: -(max(s.score, 0.0) * w.get(s.option, 1.0)))[:top]
        if cands_log and kind is not None:
            ctx = _item.get()
            rows = res if isinstance(res, list) else [res]
            with open(cands_log, "a") as f:
                f.write(json.dumps({"item": ctx[0] if ctx else None, "kind": kind,
                                    "cands": [{"grip": options[s.option].name, "score": round(float(s.score), 3)} for s in rows]}) + "\n")
        return res

    GP.plan, SC.choose, stance.pick_options = plan, choose, pick_options


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", choices=("none", "prior", "prior_flat", "scorer", "scorer_flat"), default="none")
    ap.add_argument("--scorer", default="")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cands", default="", help="append every candidate list here (jsonl)")
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    from roplay.sim import grasp_bench

    # grasp_bench.main builds its own pool; give its workers the patch via the pool initializer
    orig_pool = grasp_bench.ProcessPoolExecutor
    grasp_bench.ProcessPoolExecutor = lambda n: ProcessPoolExecutor(n, initializer=install, initargs=(a.rank, a.scorer, a.cands))
    try:
        return grasp_bench.main(["--seeds", a.seeds, "--jobs", str(a.jobs), "--out", a.out])
    finally:
        grasp_bench.ProcessPoolExecutor = orig_pool


if __name__ == "__main__":
    raise SystemExit(main())
