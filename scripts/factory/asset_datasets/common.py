"""What every dataset adapter of the asset benchmark shares: the on-disk sample format and a ray-cast render of
the ground-truth scene (for the truth depth, and to tell what hides an item).

    <out>/frames/<dataset>/<frame_id>/rgb.jpg            upright pinhole colour image
                                      frame.json         {"K": [fx, fy, cx, cy], "dataset": ..., "source": ...}
                                      depth_render.npy   float32 metres, ray-cast from the truth meshes + poses (0 = none)
                                      depth_sensor.npy   float32 metres, the dataset's depth camera, if it has one
                                      mask_<obj>.png     the item's visible (modal) mask
    <out>/samples_<dataset>.jsonl                        one row per (frame, item): see `sample_row`
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MIN_MASK_PX = 800  # under ~28 x 28 px an item has too few depth points for a 5-parameter fit plus a box
MIN_VISIBLE_FRACTION = 0.4  # less than 40 % of the item seen: kept out, a different problem (completion)
BORDER_PX = 4  # an item whose full outline comes this close to the image edge is cut off: skipped
MAX_SAMPLES_PER_OBJECT = 16  # keeps the set balanced across items (some are in far more clips than others)
MAX_DEPTH_M = 1.5  # items farther than this are out of arm's reach and under ~30 px
# clips (several frames of one item): bad frames are kept on purpose, so that frame selection has something to reject
CLIP_MIN_MASK_PX = 300  # below this nothing can be fitted at all
CLIP_MIN_VISIBLE_FRACTION = 0.2  # a sliver of the item is not an observation of it


def render_ids(meshes_cam: dict[str, "trimesh.Trimesh"], K, width: int, height: int):  # noqa: F821
    """Ray-cast camera-frame meshes into a pinhole image. Returns (depth z in metres with 0 = nothing hit,
    id image with -1 = nothing and i = the i-th key of meshes_cam)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    for m in meshes_cam.values():
        scene.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, dtype=np.float32)),
                            o3d.core.Tensor(np.asarray(m.faces, dtype=np.uint32)))
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    rays = np.zeros((height, width, 6), dtype=np.float32)
    rays[..., 3], rays[..., 4], rays[..., 5] = (u - cx) / fx, (v - cy) / fy, 1.0  # direction with z = 1: t is depth
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    t = hit["t_hit"].numpy()
    ids = hit["geometry_ids"].numpy().astype(np.int64)
    ok = np.isfinite(t)
    return np.where(ok, t, 0.0).astype(np.float32), np.where(ok, ids, -1)


def frame_items(meshes_cam: dict[str, "trimesh.Trimesh"], dataset_modal: dict[str, np.ndarray], K, width: int,  # noqa: F821
                height: int):
    """For one frame: the truth depth render and, per item, its final mask and what hides it.

    dataset_modal: the dataset's own visible mask per item (it knows about hands; the render knows only items).
    Returns (depth_render, {key: {"mask", "visible_fraction", "hidden_by_items", "hidden_by_other", "mask_px",
    "cut_off", "depth_m"}}). hidden_by_other is what the dataset's mask removes beyond other items: hands, mostly.
    """
    depth, ids = render_ids(meshes_cam, K, width, height)
    out = {}
    for i, (key, mesh) in enumerate(meshes_cam.items()):
        if (mesh.vertices[:, 2] <= 0.05).any():  # partly behind the camera
            continue
        alone = render_ids({key: mesh}, K, width, height)[0] > 0
        n_alone = int(alone.sum())
        if n_alone == 0:
            continue
        ys, xs = np.nonzero(alone)
        cut_off = bool(ys.min() < BORDER_PX or xs.min() < BORDER_PX or ys.max() >= height - BORDER_PX or xs.max() >= width - BORDER_PX)
        uv = np.asarray(mesh.vertices) @ np.diag([K[0], K[1], 1.0])
        uv = uv[:, :2] / uv[:, 2:] + np.array([K[2], K[3]])
        cut_off |= bool((uv.min(axis=0) < BORDER_PX).any() or uv[:, 0].max() >= width - BORDER_PX or uv[:, 1].max() >= height - BORDER_PX)
        seen_among_items = ids == i
        mask = seen_among_items & dataset_modal.get(key, np.zeros_like(alone))
        out[key] = {"mask": mask, "mask_px": int(mask.sum()), "visible_fraction": float(mask.sum() / n_alone),
                    "hidden_by_items": float(1.0 - seen_among_items.sum() / n_alone),
                    "hidden_by_other": float((seen_among_items.sum() - mask.sum()) / n_alone), "cut_off": cut_off,
                    "depth_m": float(np.median(depth[seen_among_items])) if seen_among_items.any() else float("nan")}
    return depth, out


def usable(item: dict) -> bool:
    return (not item["cut_off"] and item["mask_px"] >= MIN_MASK_PX and item["visible_fraction"] >= MIN_VISIBLE_FRACTION
            and item["depth_m"] <= MAX_DEPTH_M)


def usable_in_clip(item: dict) -> bool:
    """The loose rule for clip frames: cut-off, occluded and small views stay in (the estimator must cope)."""
    return (item["mask_px"] >= CLIP_MIN_MASK_PX and item["visible_fraction"] >= CLIP_MIN_VISIBLE_FRACTION
            and item["depth_m"] <= MAX_DEPTH_M)


def write_frame(frame_dir: Path, rgb: np.ndarray, K, dataset: str, source: str, depth_render: np.ndarray,
                depth_sensor: np.ndarray | None = None) -> None:
    import cv2

    frame_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(frame_dir / "rgb.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    np.save(frame_dir / "depth_render.npy", depth_render.astype(np.float32))
    if depth_sensor is not None:
        np.save(frame_dir / "depth_sensor.npy", depth_sensor.astype(np.float32))
    (frame_dir / "frame.json").write_text(json.dumps({"K": [float(k) for k in K], "dataset": dataset, "source": source}))


def write_mask(frame_dir: Path, obj: str, mask: np.ndarray) -> None:
    import cv2

    cv2.imwrite(str(frame_dir / f"mask_{obj}.png"), mask.astype(np.uint8) * 255)


def sample_row(dataset: str, frame_id: str, obj: str, name: str, mesh_path: str, T_cam_from_obj: np.ndarray,
               item: dict, moving: bool, others: list[str]) -> dict:
    return {"sample": f"{dataset}__{frame_id}__{obj}", "dataset": dataset, "frame": frame_id, "obj": obj, "name": name,
            "mesh": mesh_path, "T_cam_from_obj": np.asarray(T_cam_from_obj).round(6).tolist(), "moving": bool(moving),
            "others": others, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in item.items() if k != "mask"}}


def load_mesh_m(path: str) -> "trimesh.Trimesh":  # noqa: F821
    """A truth mesh in metres (BOP-style models in millimetres are scaled down)."""
    import trimesh

    m = trimesh.load(path, force="mesh", process=False)
    if np.ptp(np.asarray(m.vertices), axis=0).max() > 5.0:  # nothing hand-held is 5 m long: the file is in mm
        m.apply_scale(0.001)
    return m
