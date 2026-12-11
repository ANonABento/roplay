"""Make a twin item from an object mesh: convex collision parts (CoACD) + a small asset file.

    python scripts/vid2sim/build_mesh_item.py ~/Workspace/Dae/third_party/ycb/025_mug/google_16k/nontextured.stl \
        --name ycb_mug --out configs/items --source "YCB 025_mug (google_16k)" --licence "CC BY 4.0"

MuJoCo collides a mesh as its convex hull, so a mug (hollow, with a handle) is split into convex
parts. The parts are written in the item's frame: origin at the centre of its bounding box, z up
(the mesh is assumed to stand upright as given), metres. `roplay/sim/mesh_items.py` loads them.
Needs `coacd` and `trimesh` (run where they are installed; the output is plain .obj + .yaml). The work is
roplay.factory.assets.body's (convex_parts, write_asset), which the factory's shape step uses too.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from roplay.factory.assets.body import COACD_MAX_PARTS, COACD_THRESHOLD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="configs/items")
    ap.add_argument("--source", default="")
    ap.add_argument("--licence", default="")
    ap.add_argument("--threshold", type=float, default=COACD_THRESHOLD, help="CoACD concavity threshold (smaller = more parts)")
    ap.add_argument("--max-parts", type=int, default=COACD_MAX_PARTS)
    ap.add_argument("--mass", type=float, default=0.3)
    a = ap.parse_args()
    import trimesh

    from roplay.factory.assets.body import convex_parts, write_asset

    m = trimesh.load(a.mesh, force="mesh")
    out = Path(a.out) / a.name
    info = write_asset(convex_parts(m, a.threshold, a.max_parts), out,
                       {"source": a.source, "licence": a.licence, "mesh": Path(a.mesh).name, "mass_kg": a.mass})
    print(out, info)


if __name__ == "__main__":
    main()
