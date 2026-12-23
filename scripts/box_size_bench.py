"""Which burger-box sizes can the G2 pick at the burgers station? (B0: what to buy.)

For each width x height (cm), a few seeds of the demo booth with every burger box that size
(+-2 %, as if measured), the robot at the burgers stand: look, pick each box in turn (the first that
works counts), lift. Prints a table of picks held per size.

    .venv/bin/python scripts/box_size_bench.py --widths 7,8,9,9.5,10 --heights 5,6,7,8 --seeds 0-2 --jobs 8
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def one(args):
    w, h, seed = args
    import yaml

    f = Path(tempfile.mkdtemp()) / "props.yaml"
    f.write_text(yaml.safe_dump({"size_dr": {"measured": 0.02}, "props": {
        "burger_box": {"source": "measured", "dims": [w / 100, w / 100, h / 100], "mass_kg": 0.2}}}))
    os.environ["ROPLAY_PROPS"] = str(f)
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills

    r = SimRobot(seed, "demo_booth", start="burgers")
    sk = SimSkills(r)
    sk.at = "burgers"
    _, objs = sk.look("burgers")
    boxes = [o for o in objs if o.label == "burger box"]
    tries = []
    for o in boxes:
        rc = sk.pick(o)
        tries.append(f"{o.object_id}: {rc.status} {rc.say[:120]}")
        if rc.ok:
            return {"w": w, "h": h, "seed": seed, "ok": True, "tries": tries}
    return {"w": w, "h": h, "seed": seed, "ok": False, "tries": tries or ["no box placed"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="7,8,9,9.5,10")
    ap.add_argument("--heights", default="5,6,7,8")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default="out/grade/box_size_bench.json")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    ws = [float(x) for x in a.widths.split(",")]
    hs = [float(x) for x in a.heights.split(",")]
    jobs = [(w, h, s) for w in ws for h in hs for s in seeds]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, jobs))
    print("picks held / seeds, burger box width (rows) x height (cols), cm")
    print("        " + "".join(f"{h:>7.1f}" for h in hs))
    for w in ws:
        row = [r for r in res if r["w"] == w]
        print(f"{w:6.1f}  " + "".join(f"{sum(r['ok'] for r in row if r['h'] == h):>5d}/{len(seeds)}" for h in hs))
    for r in res:
        if not r["ok"]:
            print(f"  {r['w']} x {r['h']} seed {r['seed']}: {r['tries'][-1]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
