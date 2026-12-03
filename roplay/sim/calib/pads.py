"""Finger pad collision from the vendor's CAD mesh.

The vendor's collision mesh for the OmniPicker fingertip (convex/<side>_link4.STL, one 79-vertex
hull) bulges out behind the tip: in the twin the gap between the pads is narrowest ~20 mm from the
tip and widens on both sides, a pocket that traps whatever is squeezed. The CAD (visual) mesh is
narrowest deep in the hand and opens toward the tip (10 deg at 75 mm, as the real fingers splay), so
a squeezed item is pushed out of the hand -- what the robot does. This splits the CAD mesh into
convex parts (CoACD) that follow its faces; the result is cached next to the twin's meshes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

MESH_SUB = Path("meshes") / "gripper" / "omnipicker"
LINKS = ("inner_link4", "outer_link4")


def _load_obj(path: Path):
    import trimesh

    m = trimesh.load(path, force="mesh", process=True)
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def _write_obj(path: Path, v: np.ndarray, f: np.ndarray) -> None:
    lines = [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in f]
    path.write_text("\n".join(lines) + "\n")


def pad_parts(twin_dir: Path, threshold: float = 0.02, max_parts: int = 16) -> Dict[str, List[Path]]:
    """{link: [convex part .obj, ...]} for both fingertip links, made once (CoACD, ~1 min)."""
    out: Dict[str, List[Path]] = {}
    sub = twin_dir / MESH_SUB / f"coacd_{threshold:g}"
    for link in LINKS:
        done = sorted(sub.glob(f"{link}_*.obj"))
        if done:
            out[link] = done
            continue
        import coacd

        sub.mkdir(parents=True, exist_ok=True)
        v, f = _load_obj(twin_dir / MESH_SUB / f"{link}.obj")
        parts = coacd.run_coacd(coacd.Mesh(v, f), threshold=threshold, max_convex_hull=max_parts,
                                preprocess_mode="auto", seed=0)
        out[link] = []
        for k, (pv, pf) in enumerate(parts):
            p = sub / f"{link}_{k:02d}.obj"
            _write_obj(p, np.asarray(pv), np.asarray(pf))
            out[link].append(p)
    return out
