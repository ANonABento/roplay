"""Make a twin item from an object mesh: convex collision parts (CoACD) + a small asset file.

    python scripts/vid2sim/build_mesh_item.py ~/Workspace/Dae/third_party/ycb/025_mug/google_16k/nontextured.stl \
        --name ycb_mug --out configs/items --source "YCB 025_mug (google_16k)" --licence "CC BY 4.0"

MuJoCo collides a mesh as its convex hull, so a mug (hollow, with a handle) is split into convex
parts. The parts are written in the item's frame: origin at the centre of its bounding box, z up
(the mesh is assumed to stand upright as given), metres. `roplay/sim/mesh_items.py` loads them.
Needs `coacd` and `trimesh` (run where they are installed; the output is plain .obj + .yaml).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="configs/items")
    ap.add_argument("--source", default="")
    ap.add_argument("--licence", default="")
    ap.add_argument("--threshold", type=float, default=0.03, help="CoACD concavity threshold (smaller = more parts)")
    ap.add_argument("--max-parts", type=int, default=24)
    ap.add_argument("--mass", type=float, default=0.3)
    a = ap.parse_args()
    import coacd
    import trimesh
    import yaml

    m = trimesh.load(a.mesh, force="mesh")
    lo, hi = m.bounds
    centre = (lo + hi) / 2
    m.apply_translation(-centre)
    parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=a.threshold, max_convex_hull=a.max_parts)
    out = Path(a.out) / a.name
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for old in (out / "parts").glob("*.obj"):
        old.unlink()
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(np.asarray(v), np.asarray(f)).export(out / "parts" / f"part_{i:02d}.obj")
    info = {"source": a.source, "licence": a.licence, "mesh": Path(a.mesh).name,
            "size_m": [round(float(x), 4) for x in (hi - lo)], "parts": len(parts), "mass_kg": a.mass,
            "frame": "origin at the bounding box centre, z up, metres"}
    (out / "item.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    print(out, info)


if __name__ == "__main__":
    main()
