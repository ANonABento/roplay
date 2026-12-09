"""Where the clip estimator's inputs come from: a mask source (frames, item masks, hand masks) and a depth model
(metric points per frame), behind two small interfaces so neither MoGe nor a benchmark adapter is wired in.

    masks = ClipFolder("path/to/clip")          # the on-disk clip format below
    depth = make_depth("moge2")                 # or "stored" (points already in the folder) or "truth" (datasets)
    obs = observations(masks, depth, "soup can")  # -> [FrameObservation] for roplay.factory.assets.clip

The clip folder (the one format every source writes; `scripts/factory/asset_bench.py export-clip` writes it from a
benchmark run, a Ray-Ban pass would write it from its own frames and its segmenter's masks):

    clip.json                 {"source": ..., "frames": ["<frame id>", ...], "items": {"<item in words>": "<key>"},
                               "truth_dims_m": {"<item>": [a, b, c]} (datasets only), "camera_height_m": optional}
    <frame id>/rgb.jpg        the frame, upright
    <frame id>/mask_<key>.png the item's mask in that frame (absent = not seen)
    <frame id>/hand.png       hand pixels (absent = no hand detector ran: the frame can never count as hand-free)
    <frame id>/frame.json     {"K": [fx, fy, cx, cy]} when the camera is calibrated (optional)
    <frame id>/points.npy     H x W x 3 float32 metric points, if a depth model already ran ("stored")
    <frame id>/depth_render.npy  truth depth (datasets only; "truth")

Nothing here sends anything anywhere: MoGe-2 runs locally (CUDA, or MPS / CPU on a Mac).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from roplay.factory.assets.clip import FrameObservation
from roplay.factory.assets.shape import depth_to_points

MOGE2_WEIGHTS = "Ruicheng/moge-2-vitl-normal"  # MoGe-2 ViT-L, metric scale (MIT): the model the benchmark measured


@dataclass(frozen=True)
class ClipFrame:
    frame_id: str
    folder: Path
    K: tuple[float, float, float, float] | None  # fx, fy, cx, cy when calibrated

    def rgb(self) -> np.ndarray:
        import cv2

        img = cv2.imread(str(self.folder / "rgb.jpg"))
        if img is None:
            raise FileNotFoundError(self.folder / "rgb.jpg")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class MaskSource(Protocol):
    """Frames of a clip and, per frame and item, the item's mask, the other items' masks and the hand mask."""

    def frames(self) -> list[ClipFrame]: ...

    def items(self) -> list[str]: ...

    def masks(self, frame: ClipFrame, item: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None: ...


class DepthModel(Protocol):
    """Metric camera-frame points (H x W x 3, nan = none) for a frame."""

    name: str

    def points(self, frame: ClipFrame) -> np.ndarray: ...


def _words(name: str) -> str:
    return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())


class ClipFolder:
    """The clip folder format (module doc) as a MaskSource."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder).expanduser()
        meta = self.folder / "clip.json"
        if not meta.is_file():
            raise FileNotFoundError(f"{meta}: not a clip folder (no clip.json)")
        self.meta = json.loads(meta.read_text())
        self._keys = {_words(k): str(v) for k, v in self.meta.get("items", {}).items()}

    def frames(self) -> list[ClipFrame]:
        out = []
        for fid in self.meta.get("frames", []):
            d = self.folder / fid
            fj = d / "frame.json"
            K = tuple(json.loads(fj.read_text())["K"]) if fj.is_file() and "K" in json.loads(fj.read_text()) else None
            out.append(ClipFrame(fid, d, K))
        return out

    def items(self) -> list[str]:
        return list(self._keys)

    def key(self, item: str) -> str | None:
        """The clip's mask key for an item in words: the same words, else the one item with the same last word."""
        w = _words(item)
        if w in self._keys:
            return self._keys[w]
        hits = [k for name, k in self._keys.items() if name.split()[-1:] == w.split()[-1:]]
        return hits[0] if len(hits) == 1 else None

    def truth_dims_m(self, item: str) -> list[float] | None:
        t = {_words(k): v for k, v in (self.meta.get("truth_dims_m") or {}).items()}
        w = _words(item)
        if w in t:
            return list(t[w])
        key = self.key(item)
        back = [name for name, k in self._keys.items() if k == key]
        return list(t[back[0]]) if key and back and back[0] in t else None

    def masks(self, frame: ClipFrame, item: str):
        import cv2

        key = self.key(item)
        if key is None:
            return None
        path = frame.folder / f"mask_{key}.png"
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
        if m is None or not (m > 0).any():
            return None
        others = np.zeros(m.shape, dtype=bool)
        for p in frame.folder.glob("mask_*.png"):
            if p.name != f"mask_{key}.png":
                o = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if o is not None and o.shape == m.shape:
                    others |= o > 0
        h = cv2.imread(str(frame.folder / "hand.png"), cv2.IMREAD_GRAYSCALE) if (frame.folder / "hand.png").is_file() else None
        return m > 0, others, (None if h is None else h > 0)


class StoredPoints:
    """A depth model that already ran: `points.npy` in each frame folder."""

    name = "stored"

    def points(self, frame: ClipFrame) -> np.ndarray:
        p = frame.folder / "points.npy"
        if not p.is_file():
            raise FileNotFoundError(f"{p}: no stored points for this frame (run a depth model, or use depth 'moge2')")
        return np.load(p)


class TruthDepth:
    """Dataset clips only: the truth depth ray-cast from the labelled meshes (items only, no table)."""

    name = "truth"

    def points(self, frame: ClipFrame) -> np.ndarray:
        if frame.K is None:
            raise ValueError(f"{frame.frame_id}: truth depth needs the camera's K")
        return depth_to_points(np.load(frame.folder / "depth_render.npy"), frame.K)


class MoGe2:
    """MoGe-2 on this machine. device: "cuda" | "mps" | "cpu" (default: the best there is; ROPLAY_ASSET_DEPTH_DEVICE
    overrides). Half precision only on CUDA. With a calibrated frame the field of view is given to the model.
    Weights come from the local Hugging Face cache; set HF_HUB_OFFLINE=1 once they are cached so that loading does
    not wait on the network (docs/research/asset_bench.md, "Running on the Mac")."""

    name = "moge2"

    def __init__(self, device: str | None = None, weights: str = MOGE2_WEIGHTS):
        self.device = device or os.environ.get("ROPLAY_ASSET_DEPTH_DEVICE")
        self.weights = weights
        self._model = None

    def _load(self):
        import torch
        from moge.model.v2 import MoGeModel

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self._model = MoGeModel.from_pretrained(self.weights).to(self.device).eval()

    def points(self, frame: ClipFrame) -> np.ndarray:
        import torch

        if self._model is None:
            self._load()
        rgb = frame.rgb()
        img = torch.tensor(rgb / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        kw = {} if frame.K is None else {"fov_x": float(np.degrees(2 * np.arctan(rgb.shape[1] / 2 / frame.K[0])))}
        out = self._model.infer(img, use_fp16=(self.device == "cuda"), **kw)
        pts = out["points"].float().cpu().numpy()
        pts[~out["mask"].cpu().numpy()] = np.nan
        return pts.astype(np.float32)


DEPTH_MODELS = {"stored": StoredPoints, "truth": TruthDepth, "moge2": MoGe2}


def make_depth(name: str) -> DepthModel:
    if name not in DEPTH_MODELS:
        raise ValueError(f"depth model {name!r}: {' | '.join(DEPTH_MODELS)}")
    return DEPTH_MODELS[name]()


def observations(masks: MaskSource, depth: DepthModel, item: str, cache: dict | None = None) -> list[FrameObservation]:
    """One FrameObservation per frame in which the item has a mask. cache: frame id -> points, shared between the
    items of a clip so the depth model runs once per frame."""
    out = []
    for fr in masks.frames():
        m = masks.masks(fr, item)
        if m is None:
            continue
        if cache is not None and fr.frame_id in cache:
            pts = cache[fr.frame_id]
        else:
            pts = depth.points(fr)
            if cache is not None:
                cache[fr.frame_id] = pts
        out.append(FrameObservation(fr.frame_id, pts, m[0], m[1], m[2]))
    return out


def write_points(folder: str | Path, depth: DepthModel, force: bool = False) -> list[float]:
    """Run a depth model over a clip folder and store `points.npy` per frame (then depth "stored" reads them). The
    depth model can live in another Python environment than the factory's: run this there. Returns seconds per
    frame."""
    import time

    times = []
    for fr in ClipFolder(folder).frames():
        out = fr.folder / "points.npy"
        if out.is_file() and not force:
            continue
        t0 = time.time()
        np.save(out, depth.points(fr).astype(np.float32))
        times.append(time.time() - t0)
    return times


def main() -> None:
    """python -m roplay.factory.assets.provider CLIP_FOLDER [--depth moge2] [--device mps] [--force]"""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("clip")
    ap.add_argument("--depth", default="moge2", choices=sorted(DEPTH_MODELS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    depth = MoGe2(a.device) if a.depth == "moge2" else make_depth(a.depth)
    t = write_points(a.clip, depth, a.force)
    print(f"{len(t)} frames; " + (f"first {t[0]:.1f} s (with model load), then median {float(np.median(t[1:] or t)):.2f} s per frame"
                                  if t else "all had points already"))


if __name__ == "__main__":
    main()
