"""Items with a real shape in the twin (a mug with its handle, a bottle): convex parts from a mesh.

An item with `shape: "mesh"` names an asset in `configs/items/<asset>/` (`item.yaml` + `parts/*.obj`,
made by `scripts/vid2sim/build_mesh_item.py`), or gives the absolute path of such a folder anywhere (a factory
job's own bodies, `roplay/factory/assets/body.py`). Its `dims` are the bounding box (full x, y, z), so
everything that treats items as boxes of their extents (placement, perception's extents, tray
packing) keeps working; only the collision shape is the real one. The item's frame: origin at the
bounding box centre, z up, like a box item's body.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np

ITEMS_DIR = Path(__file__).resolve().parents[2] / "configs" / "items"


@lru_cache(maxsize=None)
def asset(name: str) -> Dict:
    """The asset's info (item.yaml) and its convex parts' vertices / faces (in the item frame, metres)."""
    import yaml

    d = Path(name) if Path(name).is_absolute() else ITEMS_DIR / name
    info = yaml.safe_load((d / "item.yaml").read_text())
    parts: List = []
    if info.get("articulated"):                      # built from its own description (roplay/sim/articulated.py)
        return {"info": info, "parts": parts}
    for p in sorted((d / "parts").glob("*.obj")):
        v, f = [], []
        for line in p.read_text().splitlines():
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
        parts.append((np.array(v), np.array(f, int)))
    if not parts:
        raise FileNotFoundError(f"no convex parts in {d / 'parts'}")
    return {"info": info, "parts": parts}


def size(name: str) -> List[float]:
    """Bounding box (full x, y, z), m: the `dims` of an Item using this asset."""
    return [float(x) for x in asset(name)["info"]["size_m"]]


def add_mesh_item(spec, body, it, item_geom, mujoco) -> None:
    """Add `it`'s convex parts to `body` (one mesh geom each, mass split by volume) via the scene's
    own geom helper (`item_geom(body, name, type, size, item, mass, pos)`, so friction / contact
    settings match every other item). The meshes are scaled to it.dims if those differ from the asset."""
    a = asset(it.mesh)
    if a["info"].get("articulated") == "clamshell":
        from roplay.sim.articulated import add_clamshell

        add_clamshell(spec, body, it, a["info"], item_geom, mujoco)
        return
    scale = np.asarray(it.dims, float) / np.asarray(a["info"]["size_m"], float)
    vols = []
    for v, _ in a["parts"]:
        ext = np.ptp(v * scale, axis=0)
        vols.append(max(float(np.prod(ext)), 1e-9))
    w = np.array(vols) / sum(vols)
    for k, (v, f) in enumerate(a["parts"]):
        mname = f"{it.name}_part{k}"
        mesh = spec.add_mesh()
        mesh.name = mname
        mesh.uservert = (v * scale).ravel().tolist()
        mesh.userface = f.ravel().tolist()
        g = item_geom(body, f"{it.name}_geom{k}", mujoco.mjtGeom.mjGEOM_MESH, [0, 0, 0], it, float(it.mass * w[k]))
        g.meshname = mname
