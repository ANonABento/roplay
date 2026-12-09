"""A twin body for an item: what the sim build puts on its tables, and how a mesh becomes one.

A `Body` is a primitive the twin has (`box`, `cylinder`) or a `mesh`: convex parts in an asset folder
(`item.yaml` + `parts/*.obj`, the format of `configs/items/`, read by `roplay.sim.mesh_items`). MuJoCo collides a
mesh as its convex hull, so anything hollow or with a handle is split into convex parts first (CoACD, the same
tool and settings as `scripts/vid2sim/build_mesh_item.py`, which now calls this module).

A body's `dims` are what `roplay.sim.tabletop.ItemMeas` takes: cylinder radius, height; box / mesh the bounding
box (full x, y, z). The planner sees a mesh item as that bounding box (roplay.sim.skills.perceive); only the twin's
contacts know the parts.

Where bodies come from (which provider, in what order) is `roplay.factory.assets.shapes`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# CoACD's concavity threshold and part limit: the values the repo's one hand-checked mesh item (configs/items/
# ycb_mug: 24 parts, handle and hollow kept) was made with
COACD_THRESHOLD = 0.03
COACD_MAX_PARTS = 24
# an item over this many times longer than it is across lies on its side: roplay.factory.sim_build's rule for a
# measured rod (the twin's bottle, 3.1 across, stands; a marker at 9 fell over when built upright)
SLENDER_RATIO = 4.0
FRAME_NOTE = "origin at the bounding box centre, z up, metres"
UP_AXES = {"x": 0, "y": 1, "z": 2}
UP_REST = "rest"
AS_GIVEN_SUFFIX = "__as_given"  # a cached asset of a mesh that was not laid down (cached_mesh_body, lay_slender off)


@dataclass
class Body:
    """One item's body for the twin, with who proposed it and how sure that provider is."""

    shape: str  # "box" | "cylinder" | "mesh"
    dims: List[float]
    provider: str = "primitive"
    confidence: float = 1.0  # the provider's own 0-1; the shape step compares it with that provider's bar
    mesh: Optional[str] = None  # shape "mesh": the asset folder (absolute path) or a configs/items name
    detail: Dict[str, Any] = field(default_factory=dict)

    def sorted_dims(self) -> List[float]:
        """The bounding box, sides largest first, m."""
        d = [float(x) for x in self.dims]
        return sorted([2 * d[0], 2 * d[0], d[1]] if self.shape == "cylinder" else d[:3], reverse=True)

    def kind_entry(self, item: str, source: str) -> Dict[str, Any]:
        """The scene recipe's `measured_kinds` entry (roplay.factory.tables.scene_kinds reads shape, dims, mesh)."""
        out = {"shape": self.shape, "dims": [round(float(x), 4) for x in self.dims], "item": item, "from": source,
               "provider": self.provider, "confidence": round(float(self.confidence), 3)}
        if self.mesh:
            out["mesh"] = self.mesh
        return out

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --- meshes -----------------------------------------------------------------------------------------------------
def load_mesh(path: str | Path, up: str = "z", scale: float = 1.0):
    """A mesh file as one trimesh in metres with z up. `up`: the file's up axis (HOT3D's models are y-up, YCB's
    z-up), or UP_REST for a mesh whose up is not known (a generator's): it is put down the way it most likely
    comes to rest (`at_rest`). `scale`: file units -> metres."""
    import trimesh

    m = trimesh.load(str(path), force="mesh", process=True)
    if scale != 1.0:
        m.apply_scale(scale)
    if up == UP_REST:
        return at_rest(m)
    if up not in UP_AXES:
        raise ValueError(f"up axis {up!r}: {' | '.join([*UP_AXES, UP_REST])}")
    if up == "y":  # y -> z, z -> -y (a turn about x)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    elif up == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0]))
    return m


def at_rest(mesh):
    """The mesh in its most likely resting pose on a flat surface, z up (trimesh's stable poses of its convex
    hull, the likeliest one: for a box that is lying on its largest face, the primitive's own convention)."""
    import trimesh

    hull = mesh.convex_hull
    poses, _ = trimesh.poses.compute_stable_poses(hull, center_mass=hull.center_mass, n_samples=1)
    out = mesh.copy()
    if len(poses):
        out.apply_transform(poses[0])
    return out


def laid_down(mesh, slender_ratio: float = SLENDER_RATIO):
    """(mesh, lying): the mesh as it would rest. One standing taller than `slender_ratio` x its mean width is laid
    down: its long axis along x and the narrower of its other two sides up (a remote lies on its face, as the sim
    build's lying box does); anything else stays as given."""
    ext = np.ptp(np.asarray(mesh.vertices), axis=0)
    if ext[2] <= slender_ratio * (ext[0] + ext[1]) / 2:
        return mesh, False
    wide, narrow = (0, 1) if ext[0] >= ext[1] else (1, 0)
    R = np.zeros((4, 4))
    R[0, 2] = R[1, wide] = R[2, narrow] = R[3, 3] = 1.0  # new x = old z, new y = the wider side, new z = the narrower
    if np.linalg.det(R[:3, :3]) < 0:
        R[1, wide] = -1.0  # (a turn, not a mirror image)
    out = mesh.copy()
    out.apply_transform(R)
    return out, True


def squared_up(mesh):
    """The mesh turned about the vertical so that the tightest rectangle round its footprint lies along x and y,
    the longer side along x. The planner takes a mesh item as its bounding box (roplay.sim.skills.perceive): a
    banana lying at an angle in its file would otherwise be a box as wide as it is long."""
    import trimesh

    T, _ = trimesh.bounds.oriented_bounds_2D(np.asarray(mesh.vertices)[:, :2])
    R = np.eye(4)
    R[:2, :2] = T[:2, :2]
    out = mesh.copy()
    out.apply_transform(R)
    ext = np.ptp(np.asarray(out.vertices), axis=0)
    if ext[1] > ext[0]:
        out.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
    return out


def convex_parts(mesh, threshold: float = COACD_THRESHOLD, max_parts: int = COACD_MAX_PARTS) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The mesh as convex parts [(vertices, faces)] (CoACD; deterministic: its seed is fixed)."""
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)),
                            threshold=threshold, max_convex_hull=max_parts, seed=0)
    return [(np.asarray(v, float), np.asarray(f, int)) for v, f in parts]


def write_asset(parts: Sequence[Tuple[np.ndarray, np.ndarray]], out_dir: str | Path, info: Optional[Dict[str, Any]] = None
                ) -> Dict[str, Any]:
    """Write convex parts as a mesh-item asset folder (item.yaml + parts/part_NN.obj), in the item frame: the
    parts are moved so the origin is their common bounding box's centre. Returns the item.yaml content."""
    import trimesh
    import yaml

    allv = np.concatenate([v for v, _ in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    centre = (lo + hi) / 2
    out = Path(out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for old in (out / "parts").glob("*.obj"):
        old.unlink()
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(np.asarray(v) - centre, np.asarray(f), process=False).export(out / "parts" / f"part_{i:02d}.obj")
    meta = {**(info or {}), "size_m": [round(float(x), 4) for x in (hi - lo)], "parts": len(parts), "frame": FRAME_NOTE}
    (out / "item.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    return meta


def mesh_body(mesh, out_dir: str | Path, *, provider: str, confidence: float = 1.0, info: Optional[Dict[str, Any]] = None,
              threshold: float = COACD_THRESHOLD, max_parts: int = COACD_MAX_PARTS, lay_slender: bool = True) -> Body:
    """A mesh (metres, z up, as it stands) as a twin body: laid on its side if slender, squared up with its
    footprint, split into convex parts, written to `out_dir`."""
    lying = False
    if lay_slender:
        mesh, lying = laid_down(mesh)
    mesh = squared_up(mesh)
    parts = convex_parts(mesh, threshold, max_parts)
    meta = write_asset(parts, out_dir, {**(info or {}), "lying": lying})
    return Body("mesh", list(meta["size_m"]), provider, confidence, str(Path(out_dir).resolve()),
                {"parts": meta["parts"], "lying": lying, **(info or {})})


def asset_key(path: str | Path) -> str:
    """A folder name for a mesh file's parts: its last three path parts without the extension
    ("ycb/040_large_marker/google_16k/nontextured.stl" -> "040_large_marker__google_16k__nontextured")."""
    p = Path(path)
    return "__".join([*p.parts[-3:-1], p.stem])


def cached_mesh_body(path: str | Path, cache_dir: str | Path, *, up: str = "z", scale: float = 1.0, provider: str,
                     confidence: float = 1.0, info: Optional[Dict[str, Any]] = None, lay_slender: bool = True) -> Body:
    """`mesh_body` of a mesh file, decomposed once: the parts are kept under `cache_dir`/<asset_key> and read back
    the next time (CoACD takes minutes on a 10k-vertex mesh). `lay_slender` off: the mesh as the file stands it.
    The body's `dims` are the mesh's own size; a body of another size is this one with other `dims` (roplay.sim.mesh_items scales the parts per axis)."""
    import yaml

    out = Path(cache_dir).expanduser() / (asset_key(path) + ("" if lay_slender else AS_GIVEN_SUFFIX))
    if (out / "item.yaml").is_file() and any((out / "parts").glob("*.obj")):
        meta = yaml.safe_load((out / "item.yaml").read_text())
        return Body("mesh", list(meta["size_m"]), provider, confidence, str(out.resolve()),
                    {"parts": meta["parts"], "lying": bool(meta.get("lying")), **(info or {})})
    return mesh_body(load_mesh(path, up, scale), out, provider=provider, confidence=confidence,
                     info={"mesh": str(path), **(info or {})}, lay_slender=lay_slender)


__all__ = ["Body", "UP_REST", "at_rest", "asset_key", "cached_mesh_body", "COACD_THRESHOLD", "COACD_MAX_PARTS", "SLENDER_RATIO", "load_mesh", "laid_down", "squared_up",
           "convex_parts", "write_asset", "mesh_body"]
