"""The shape step of the asset stage: which body a measured item gets in the twin.

The size comes first (the clip estimator, the item memory's size of record); this step turns a size into a `Body`
(roplay.factory.assets.body). It is a list of providers tried in an order the job gives; each returns a body with
its own confidence, or None, and the first one over its bar is used. What was tried is kept with the result.

    primitive   a box or a cylinder of the measured size (what the sim build did before this step existed);
                always answers
    mesh_file   a mesh somebody (or a generator: TRELLIS, SAM 3D Objects; or a library lookup) put in a folder for
                this item, with its own confidence; scaled to the measured size. The slot meshes plug into

A new source of shapes is one class with `name`, `min_confidence` and `propose(query)`, added to `PROVIDERS`
(a library matcher would be one: not built, see docs/research/asset_bench.md "Shapes" for why).

Job options (`stage_options.sim_build.assets.shape`):

    {"order": ["mesh_file", "primitive"],        # default DEFAULT_ORDER
     "mesh_file": {"dir": "~/roplay_data/generated_meshes/JOB", "min_confidence": 0.5, "max_stretch": 1.5}}

Judged by the pick gate on the body, not by looks: scripts/factory/asset_shape_gate.py; results in
docs/research/asset_bench.md ("Shapes").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from roplay.factory.assets.body import SLENDER_RATIO, UP_REST, Body, cached_mesh_body

DEFAULT_ORDER = ("primitive",)  # what a job gets when it says nothing: the measured bodies as before
MESH_SUFFIXES = (".glb", ".obj", ".stl", ".ply")
# a provider that names no bar of its own is believed from here up (its confidence is its own 0-1 scale)
MIN_CONFIDENCE = 0.5
# a mesh whose sides must be scaled more unevenly than this to take the measured size is not used: a size from
# video is good to about 20 % a side (roplay.storage.item_memory.SIZE_SOURCES "video"), so two sides can be off
# against each other by 1.2 / 0.8; beyond that it is the mesh's proportions that are wrong
MAX_STRETCH = 1.5
PARTS_DIR = "_parts"  # under a mesh folder: each mesh's convex parts, made once


@dataclass
class ShapeQuery:
    """What a provider is told about the item."""

    item: str  # the words: the task's item, i.e. the phrase the segmenter was asked for
    dims_m: Sequence[float]  # the size of record, sides largest first
    hidden_side: str = "box"  # the clip estimate's: "cylinder" when nearly every good frame said round
    out_dir: Optional[Path] = None  # where a provider may write (a mesh's parts when it has no cache of its own)
    estimate: Optional[Mapping[str, Any]] = None  # ClipEstimate.as_dict(): both primitives, residuals, class votes
    clip: Optional[str] = None  # the clip folder the size came from (frames, masks, points), for providers that look
    clip_item: Optional[str] = None  # the item's name in that clip

    def words(self) -> str:
        return " ".join(self.item.lower().replace("_", " ").replace("-", " ").split())


class ShapeProvider(Protocol):
    name: str
    min_confidence: float

    def propose(self, query: ShapeQuery) -> Optional[Body]: ...


def dims_on_axes(size_m: Sequence[float], dims_sorted: Sequence[float]) -> List[float]:
    """Measured sides (sorted, largest first) given to a mesh's axes by rank: its longest axis gets the largest
    measured side (which side is which is not known otherwise). The mesh item is scaled per axis to these."""
    order = sorted(range(3), key=lambda i: -float(size_m[i]))
    out = [0.0, 0.0, 0.0]
    for rank, axis in enumerate(order):
        out[axis] = round(float(dims_sorted[rank]), 4)
    return out


def stretch(size_m: Sequence[float], dims: Sequence[float]) -> float:
    """How unevenly a mesh must be scaled to take `dims` on its axes: the largest per-axis scale over the smallest
    (1 = the same proportions)."""
    s = [float(d) / max(float(z), 1e-9) for d, z in zip(dims, size_m)]
    return max(s) / max(min(s), 1e-9)


# --- providers --------------------------------------------------------------------------------------------------
class PrimitiveShape:
    """A box or a cylinder of the measured size. A cylinder (radius, height) when the estimate used the cylinder's
    hidden half and the item is not a rod (SLENDER_RATIO): the two closest dimensions are its diameter. Otherwise
    a box lying on its largest face (x, y, z with z the smallest): which way up it stood is not estimated."""

    name = "primitive"
    min_confidence = 0.0  # the fallback: it always answers and is always taken

    def __init__(self, options: Optional[Mapping[str, Any]] = None):
        self.options = dict(options or {})

    def propose(self, query: ShapeQuery) -> Body:
        a, b, c = (float(x) for x in query.dims_m)
        side = query.hidden_side
        if side == "cylinder" and a > SLENDER_RATIO * (b + c) / 2:
            side = "box"  # a rod (a marker): the twin's cylinders stand upright, and an upright rod falls over
        if side == "cylinder":
            if abs(b - c) <= abs(a - b):  # tall: diameter = the two smaller
                return Body("cylinder", [round((b + c) / 4, 4), round(a, 4)], self.name, 1.0, detail={"hidden_side": side})
            return Body("cylinder", [round((a + b) / 4, 4), round(c, 4)], self.name, 1.0, detail={"hidden_side": side})  # a disc
        return Body("box", [round(a, 4), round(b, 4), round(c, 4)], self.name, 1.0, detail={"hidden_side": side})


class MeshFile:
    """A mesh file for this item in a folder: `<dir>/<item words joined by _>.<glb|obj|stl|ply>`, with an optional
    `<same name>.json` {"confidence": 0-1, "up": "z" | "y" | "x", "source": "..."} written by whatever made it.
    A generated mesh has no real size, so it is scaled to the measured one; with no "up" it is put down the way
    it most likely comes to rest (body.at_rest: which way up the item stood is not estimated). No file: None."""

    name = "mesh_file"

    def __init__(self, options: Optional[Mapping[str, Any]] = None):
        o = dict(options or {})
        self.dir = Path(str(o["dir"])).expanduser() if o.get("dir") else None
        self.min_confidence = float(o.get("min_confidence", MIN_CONFIDENCE))
        self.default_confidence = float(o.get("confidence", MIN_CONFIDENCE))  # a file with no sidecar: just believed
        self.max_stretch = float(o.get("max_stretch", MAX_STRETCH))

    def find(self, query: ShapeQuery) -> Optional[Path]:
        if self.dir is None:
            return None
        stem = query.words().replace(" ", "_")
        return next((self.dir / f"{stem}{s}" for s in MESH_SUFFIXES if (self.dir / f"{stem}{s}").is_file()), None)

    def propose(self, query: ShapeQuery) -> Optional[Body]:
        path = self.find(query)
        if path is None:
            return None
        side = path.with_suffix(".json")
        meta = json.loads(side.read_text()) if side.is_file() else {}
        body = cached_mesh_body(path, self.dir / PARTS_DIR, up=str(meta.get("up", UP_REST)), provider=self.name,
                                confidence=float(meta.get("confidence", self.default_confidence)),
                                info={"source": str(meta.get("source", path.name))})
        size = list(body.dims)
        body.dims = dims_on_axes(size, query.dims_m)
        uneven = stretch(size, body.dims)
        body.detail.update({"mesh_size_m": size, "stretch": round(uneven, 3)})
        if uneven > self.max_stretch:  # its proportions contradict the measurement: not believed
            body.detail["declined"] = f"stretch {uneven:.2f} over {self.max_stretch:g}"
            body.confidence = 0.0
        return body


PROVIDERS = {"primitive": PrimitiveShape, "mesh_file": MeshFile}


def provider(name: str, options: Optional[Mapping[str, Any]] = None) -> ShapeProvider:
    if name not in PROVIDERS:
        raise ValueError(f"shape provider {name!r}: {' | '.join(PROVIDERS)}")
    return PROVIDERS[name](options)


@dataclass
class ShapeChoice:
    body: Body
    tried: List[Dict[str, Any]] = field(default_factory=list)  # every provider asked, in order, and what it said


def choose_body(query: ShapeQuery, options: Optional[Mapping[str, Any]] = None) -> ShapeChoice:
    """The item's body: the first provider in the job's order whose proposal is over its bar; the primitive when
    none is (it is asked last whether or not the order names it). A provider that fails is recorded, not fatal."""
    o = dict(options or {})
    order: Tuple[str, ...] = tuple(o.get("order") or DEFAULT_ORDER)
    tried: List[Dict[str, Any]] = []
    for name in [*[n for n in order if n != PrimitiveShape.name], PrimitiveShape.name]:  # (always ends with it)
        try:
            p = provider(name, o.get(name))
            body = p.propose(query)
        except Exception as e:  # noqa: BLE001 -- a missing library or a broken mesh file must not stop the job
            tried.append({"provider": name, "error": f"{type(e).__name__}: {e}"[:200]})
            continue
        if body is None:
            tried.append({"provider": name, "body": None})
            continue
        took = body.confidence + 1e-9 >= p.min_confidence
        tried.append({"provider": name, "confidence": round(float(body.confidence), 3), "bar": p.min_confidence,
                      "taken": took, "shape": body.shape, "detail": body.detail})
        if took:
            return ShapeChoice(body, tried)
    raise RuntimeError("no shape provider answered (the primitive always should)")


# --- what a generator on another machine is sent -------------------------------------------------------------
CROP_MARGIN = 0.15  # of the item's larger side, around it: scripts/factory/asset_bench.py's own margin for the generator


def masked_crop(rgb, mask, margin: float = CROP_MARGIN):
    """An RGBA square around the item's mask with the item centred: colour only under the mask, everything else
    zero in every channel (black, transparent), so nothing but the item is in the picture."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    side = int(max(ys.max() - ys.min(), xs.max() - xs.min())) + 1
    half = int(round(side * (0.5 + margin)))
    cy, cx = int(ys.min() + ys.max()) // 2, int(xs.min() + xs.max()) // 2
    out = np.zeros((2 * half, 2 * half, 4), np.uint8)
    y0, y1, x0, x1 = max(0, cy - half), min(mask.shape[0], cy + half), max(0, cx - half), min(mask.shape[1], cx + half)
    m = np.asarray(mask[y0:y1, x0:x1], bool)
    patch = np.dstack([np.asarray(rgb)[y0:y1, x0:x1] * m[..., None], m.astype(np.uint8) * 255])
    oy, ox = y0 - (cy - half), x0 - (cx - half)
    out[oy:oy + patch.shape[0], ox:ox + patch.shape[1]] = patch
    return out


__all__ = ["DEFAULT_ORDER", "CROP_MARGIN", "MAX_STRETCH", "masked_crop", "MIN_CONFIDENCE", "PROVIDERS", "ShapeQuery", "ShapeProvider", "ShapeChoice", "PrimitiveShape",
           "MeshFile", "dims_on_axes", "stretch", "provider", "choose_body"]
