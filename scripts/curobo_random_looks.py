"""Random tabletops for the cuRobo bench (scripts/curobo_5090_bench.py export --looks-file ...): each one a
recorded look (data/robot/a1) with its items, bin and seen obstacles moved within the ranges the recorded
looks span, so the bench sees scenes like the robot's, not a generator's.

    python scripts/curobo_random_looks.py --n 50 --seed 0 --out out/curobo_rand   # -> scenes/*.yaml + looks.json

Per scene (seeded): a base look (the 12-05 cube looks with their start joints / views, or a live look from
the snapshot pose); the target item moved by up to +-6 cm in x and +-8 cm in y, the other items +-4 cm, the
bin +-5 cm, the seen obstacle boxes +-5 cm, box items' yaw +-0.3 rad; positions clipped to the recorded
looks' range (items) and to the table; overlaps resolved as the rehearsal does (tabletop.resolve_overlaps).
The arm is the base look's. Unseen space is the base look's views' (moved items change what was seen only
as the rehearsal's KeepOut computes it from the views)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
A1 = ROOT / "data" / "robot" / "a1"

# (scene file, item, joints: None = the scene's first view, "snap" = the snapshot pose, else a json file, arm)
BASES = [("cube_1205/scene.yaml", "obj_4", None, "right"),
         ("cube_1205/scene.yaml", "obj_4", "snap", "right"),
         ("cube_right_1641/scene.yaml", "obj_2", "cube_right_1641/start_joints.json", "right"),
         ("cube_left_1305/scene_mirror_1446.yaml", "obj_4", "cube_left_1305/start_joints.json", "left")]


def bases():
    out = list(BASES)
    for d in sorted(A1.glob("live*/scene.yaml")):
        it = (yaml.safe_load(d.read_text()).get("items") or [{}])[0].get("name")
        if it:
            out.append((str(d.relative_to(A1)), it, "snap", "right"))
    return out


def ranges():
    """The recorded looks' item x / y and bin x / y spans."""
    ix, iy, bx, by = [], [], [], []
    for f in A1.glob("*/scene*.yaml"):
        s = yaml.safe_load(f.read_text())
        for it in s.get("items") or []:
            ix.append(it["x"])
            iy.append(it["y"])
        if s.get("bin"):
            bx.append(s["bin"]["x"])
            by.append(s["bin"]["y"])
    return {"item_x": (min(ix), max(ix)), "item_y": (min(iy), max(iy)), "bin_x": (min(bx), max(bx)),
            "bin_y": (min(by), max(by))}


def make(seed: int, B, R):
    from roplay.sim.tabletop import load, resolve_overlaps

    rng = np.random.default_rng(seed)
    sf, item, jf, arm = B[int(rng.integers(len(B)))]
    meas = load(A1 / sf)
    t = meas.table
    m = meas.model_copy(deep=True)
    for it in m.items:
        big = it.name == item
        it.x = float(np.clip(it.x + rng.uniform(-1, 1) * (0.06 if big else 0.04), *R["item_x"]))
        it.y = float(np.clip(it.y + rng.uniform(-1, 1) * (0.08 if big else 0.04), *R["item_y"]))
        it.x = float(np.clip(it.x, t.near_x + 0.05, t.near_x + t.depth - 0.05))
        if it.shape == "box":
            it.yaw = float(it.yaw + rng.uniform(-0.3, 0.3))
    if m.bin is not None:
        m.bin.x = float(np.clip(m.bin.x + rng.uniform(-0.05, 0.05), *R["bin_x"]))
        m.bin.y = float(np.clip(m.bin.y + rng.uniform(-0.05, 0.05), *R["bin_y"]))
    for ob in m.obstacles or []:
        ob.x = float(ob.x + rng.uniform(-0.05, 0.05))
        ob.y = float(ob.y + rng.uniform(-0.05, 0.05))
    m, notes = resolve_overlaps(m)
    return m, {"base": sf, "item": item, "joints": jf, "arm": arm, "overlaps": notes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "out" / "curobo_rand"))
    ap.add_argument("--live", action="store_true",
                    help="no randomising: the recorded live*/scene.yaml looks as they are (first item, snapshot "
                         "pose, right arm, as tests/test_a1.py runs live4) -> <out>/looks.json")
    a = ap.parse_args()
    out = Path(a.out)
    if a.live:
        out.mkdir(parents=True, exist_ok=True)
        looks = {f"{Path(sf).parent.name}/{arm}": {"scene": str((A1 / sf).resolve()), "item": it, "joints": jf,
                                                    "arm": arm, "base": sf}
                 for sf, it, jf, arm in bases() if sf.startswith("live")}
        (out / "looks.json").write_text(json.dumps({"looks": looks}, indent=1))
        print(f"{len(looks)} live looks -> {out}: {sorted(looks)}")
        return
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    B, R = bases(), ranges()
    looks = {}
    for i in range(a.n):
        m, info = make(a.seed + i, B, R)
        f = out / "scenes" / f"rand_{a.seed + i:03d}.yaml"
        f.write_text(f"# random tabletop {a.seed + i} from {info['base']} (scripts/curobo_random_looks.py)\n"
                     + yaml.safe_dump(m.model_dump(mode="json", exclude_none=True), sort_keys=False))
        looks[f"rand_{a.seed + i:03d}/{info['arm']}"] = {"scene": str(f.resolve()), **info}
    (out / "looks.json").write_text(json.dumps({"ranges": R, "looks": looks}, indent=1))
    print(f"{len(looks)} scenes -> {out} (ranges {R})")


if __name__ == "__main__":
    main()
