"""Item-asset benchmark: our estimate of an item's size and shape from one egocentric frame, against the truth
mesh of an open dataset.

Stages (each resumable; all outputs under --out):

    prep     dataset adapter -> frames (upright pinhole RGB, truth depth, masks) + samples_<dataset>.jsonl
    zoom     per sample, a virtual camera turned to look straight at the item and zoomed so the item fills
             ZOOM_FILL of a ZOOM_SIZE image (a pure rotation + focal change of the frame: no new information,
             but the depth model then sees the item at the size it sees objects in its training images)
    depth    MoGe-2 metric point map per frame and per zoomed view (GPU): with the camera's known field of view,
             and (frames only) with its own guess
    crops    RGBA crops of a few samples per item, for the image-to-3D generator
             (the generator itself runs apart: scripts/factory/asset_gen_guarded.sh; meshes land in <out>/trellis/<sample>/)
    score    every method on every sample -> rows.jsonl (one row per sample x method)
    summary  the tables (markdown) from rows.jsonl
    observe  (clip runs: `prep --clips`) every frame of every clip through roplay.factory.assets.clip.observe_frame
             -> obs.jsonl: the frame's fit and quality numbers, plus what the scale-anchor study needs (truth depth
             scale, plane distances, the hand as a ruler). scripts/factory/asset_clip_score.py turns obs.jsonl
             into one estimate per clip and item and scores it.

Methods (rows.jsonl "method"):
    moge_plane       MoGe-2 points (known field of view) + support plane from the ring around the mask + primitive fit
    moge_noplane     the same without the support plane
    moge_loosemask   moge_plane with the mask grown by MASK_LOOSE_PX (a sloppier segmenter)
    mogefree_plane   MoGe-2 guessing the field of view itself
    mogezoom_plane / mogezoom_noplane   MoGe-2 on the zoomed view of the item (known field of view)
    render_noplane   the same fit on depth ray-cast from the truth mesh at the truth pose: no depth error at all,
                     so what is left is the fit and what one view cannot see
    sensor_plane / sensor_noplane   the same fit on the dataset's depth camera, where it has one
    trellis_moge     the generated mesh, scaled to moge_plane's dimensions
    trellis_oracle   the generated mesh, scaled to the truth's dimensions (the generator's shape error alone)

    python scripts/factory/asset_bench.py prep hot3d --root ~/roplay_agents/factory/datasets/hot3d --out OUT
    python scripts/factory/asset_bench.py zoom --out OUT
    python scripts/factory/asset_bench.py depth --out OUT
    python scripts/factory/asset_bench.py crops --out OUT
    python scripts/factory/asset_bench.py score --out OUT --workers 8
    python scripts/factory/asset_bench.py summary --out OUT
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

MOGE_MODEL = "Ruicheng/moge-2-vitl-normal"  # MoGe-2 ViT-L, metric scale (MIT); same weights as on the Mac
TRELLIS_PER_OBJECT = 4  # samples per item sent to the generator (~12 s each on the 5090)
CROP_MARGIN = 0.15  # margin around the mask's box in a crop, as a share of its larger side
WITHIN_MM = (5.0, 10.0)  # "within 5 mm": a pinch that still closes on the item; "within 10 mm": collision-grade
ZOOM_SIZE = 644  # the zoomed view, px (46 x 14: a whole number of the depth model's 14 px patches)
ZOOM_FILL = 0.4  # the item's larger side as a share of the zoomed view: the rest is context (table, hand)
MASK_LOOSE_PX = 3  # a prompt-based segmenter's outline is typically within 1-3 px; this is its bad end
SCALE_MIN_PX = 50  # pixels needed under the mask for the depth-scale ratio (median of MoGe z / truth z)
VISIBLE_BINS = ((0.4, 0.7), (0.7, 0.9), (0.9, 1.01))  # visible share of the item: heavy / some / no occlusion
MASK_PX_BINS = ((0, 2500), (2500, 10000), (10000, 10**9))  # item size in the image: under 50 px across, 50-100, over 100
HAND_HIDDEN_MIN = 0.15  # more than 15 % of the item hidden by something that is not another item = a hand is on it
#                         (the datasets' own masks are a few px tighter than the render: up to ~10 % on a small item)

_truth_cache: dict[str, dict] = {}


# --- stages ----------------------------------------------------------------------------------------------------
def stage_prep(a) -> None:
    out = Path(a.out)
    if a.dataset == "hot3d_ref":
        from asset_datasets import hot3d

        rows = hot3d.prep_onboarding(Path(a.root).expanduser(), out, a.max_clips)
        (out / f"samples_{a.dataset}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{len(rows)} samples, {len({r['obj'] for r in rows})} items, {len({r['frame'] for r in rows})} frames")
        return
    if a.dataset == "hot3d":
        from asset_datasets import hot3d as adapter
    elif a.dataset == "dexycb":
        from asset_datasets import dexycb as adapter
    else:
        raise SystemExit(f"no adapter for {a.dataset}")
    rows = (adapter.prep_clips if a.clips else adapter.prep)(Path(a.root).expanduser(), out, a.max_clips)
    (out / f"samples_{a.dataset}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} samples, {len({r['obj'] for r in rows})} items, {len({r['frame'] for r in rows})} frames")


def frame_dirs(out: Path) -> list[Path]:
    return sorted(p.parent for p in (out / "frames").glob("*/*/frame.json"))


def stage_depth(a) -> None:
    import cv2
    import torch
    from moge.model.v2 import MoGeModel

    device = a.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device == "cpu":
        torch.set_num_threads(a.cpu_threads)
    model = MoGeModel.from_pretrained(MOGE_MODEL).to(device).eval()
    times = []
    out = Path(a.out)
    views = [(d, ("moge",) if a.known_fov_only else ("moge", "mogefree")) for d in frame_dirs(out)] + [(p.parent, ("moge",)) for p in sorted((out / "zoom").glob("*/frame.json"))]
    for d, tags in views:
        if all((d / f"{t}_points.npy").exists() for t in tags):
            continue
        K = json.loads((d / "frame.json").read_text())["K"]
        rgb = cv2.cvtColor(cv2.imread(str(d / "rgb.jpg")), cv2.COLOR_BGR2RGB)
        img = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
        fov_x = float(np.degrees(2 * np.arctan(rgb.shape[1] / 2 / K[0])))
        meta = {"fov_x_true_deg": fov_x}
        for tag in tags:
            t0 = time.time()
            o = model.infer(img, use_fp16=(device == "cuda"), **({"fov_x": fov_x} if tag == "moge" else {}))
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
            pts = o["points"].float().cpu().numpy()
            pts[~o["mask"].cpu().numpy()] = np.nan
            np.save(d / f"{tag}_points.npy", pts.astype(np.float32))
            fx_n = float(o["intrinsics"][0, 0])  # focal over image width
            meta[f"{tag}_fov_x_deg"] = float(np.degrees(2 * np.arctan(0.5 / fx_n)))
        (d / "moge.json").write_text(json.dumps(meta))
    if times:
        print(f"MoGe-2 on {device}: {len(times)} runs, median {np.median(times):.3f} s each")


def load_samples(out: Path) -> list[dict]:
    rows = []
    for p in sorted(out.glob("samples_*.jsonl")):
        rows += [json.loads(line) for line in p.read_text().splitlines()]
    return rows


def frame_dir(out: Path, s: dict) -> Path:
    return out / "frames" / s["dataset"] / s["frame"]


def read_mask(d: Path, obj: str) -> np.ndarray:
    import cv2

    return cv2.imread(str(d / f"mask_{obj}.png"), cv2.IMREAD_GRAYSCALE) > 0


def trellis_subset(samples: list[dict]) -> list[dict]:
    """TRELLIS_PER_OBJECT samples per (dataset, item), spread evenly over that item's samples."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for s in samples:
        by[(s["dataset"], s["obj"])].append(s)
    pick = []
    for group in by.values():
        group.sort(key=lambda s: s["sample"])
        idx = np.unique(np.linspace(0, len(group) - 1, min(TRELLIS_PER_OBJECT, len(group))).round().astype(int))
        pick += [group[i] for i in idx]
    return pick


def look_at_rotation(ray: np.ndarray) -> np.ndarray:
    """The smallest rotation R (new_from_old) that brings `ray` onto the optical axis (+z)."""
    d = ray / np.linalg.norm(ray)
    axis = np.cross(d, [0.0, 0.0, 1.0])
    sin, cos = np.linalg.norm(axis), d[2]
    if sin < 1e-9:
        return np.eye(3)
    k = axis / sin
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin * Kx + (1 - cos) * Kx @ Kx


def stage_zoom(a) -> None:
    import cv2

    out = Path(a.out)
    n = 0
    for s in load_samples(out):
        zdir = out / "zoom" / s["sample"]
        if (zdir / "frame.json").exists():
            continue
        d = frame_dir(out, s)
        fx, fy, cx, cy = json.loads((d / "frame.json").read_text())["K"]
        mask = read_mask(d, s["obj"])
        ys, xs = np.nonzero(mask)
        rays = np.c_[(xs - cx) / fx, (ys - cy) / fy, np.ones(len(xs))]
        corner = lambda u, v: np.array([(u - cx) / fx, (v - cy) / fy, 1.0])  # noqa: E731
        R = look_at_rotation(corner((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))
        r = rays @ R.T
        half = np.abs(r[:, :2] / r[:, 2:]).max()  # the item's half-extent in the turned camera, at unit depth
        fz = ZOOM_FILL * ZOOM_SIZE / (2 * half)
        cz = (ZOOM_SIZE - 1) / 2
        Kc = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        Kz = np.array([[fz, 0, cz], [0, fz, cz], [0, 0, 1.0]])
        H = Kz @ R @ np.linalg.inv(Kc)
        size = (ZOOM_SIZE, ZOOM_SIZE)
        rgb = cv2.imread(str(d / "rgb.jpg"))
        exclude = np.zeros_like(mask)
        for o in s["others"]:
            if (d / f"mask_{o}.png").exists():
                exclude |= read_mask(d, o)
        zdir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(zdir / "rgb.jpg"), cv2.warpPerspective(rgb, H, size, flags=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(zdir / "mask.png"), cv2.warpPerspective(mask.astype(np.uint8) * 255, H, size, flags=cv2.INTER_NEAREST))
        cv2.imwrite(str(zdir / "exclude.png"), cv2.warpPerspective(exclude.astype(np.uint8) * 255, H, size, flags=cv2.INTER_NEAREST))
        (zdir / "frame.json").write_text(json.dumps({"K": [fz, fz, cz, cz], "R_zoom_from_cam": R.tolist(), "magnification": fz / fx}))
        n += 1
    print(f"{n} zoomed views -> {out / 'zoom'}")


def stage_crops(a) -> None:
    import cv2

    out = Path(a.out)
    cdir = out / "crops"
    cdir.mkdir(exist_ok=True)
    n = 0
    for s in trellis_subset(load_samples(out)):
        d = frame_dir(out, s)
        rgb = cv2.imread(str(d / "rgb.jpg"))
        mask = read_mask(d, s["obj"])
        ys, xs = np.nonzero(mask)
        side = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        half = int(round(side * (0.5 + CROP_MARGIN)))
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        y0, y1, x0, x1 = max(0, cy - half), min(mask.shape[0], cy + half), max(0, cx - half), min(mask.shape[1], cx + half)
        rgba = np.dstack([rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.uint8) * 255])
        cv2.imwrite(str(cdir / f"{s['sample']}.png"), rgba)
        n += 1
    print(f"{n} crops -> {cdir}")


# --- scoring ---------------------------------------------------------------------------------------------------
def truth_of(mesh_path: str) -> dict:
    from asset_datasets.common import load_mesh_m
    from roplay.factory.assets import metrics as M

    if mesh_path not in _truth_cache:
        mesh = load_mesh_m(mesh_path)
        est = M.truth_estimate(mesh)
        _truth_cache[mesh_path] = {"mesh": mesh, "dims": M.truth_dims_m(mesh), "class": est.shape_class,
                                   "rel_cyl": est.rel_residual_cylinder, "rel_box": est.rel_residual_box,
                                   "pts": M.sample_surface(mesh), **M.truth_solidity(mesh)}
    return _truth_cache[mesh_path]


def base_row(s: dict, method: str, truth: dict) -> dict:
    keep = ("sample", "dataset", "frame", "obj", "name", "moving", "mask_px", "visible_fraction", "hidden_by_items",
            "hidden_by_other", "depth_m")
    return {**{k: s[k] for k in keep}, "method": method, "truth_class": truth["class"],
            "truth_dims_mm": [round(x * 1000, 1) for x in truth["dims"]], "truth_hull_over_box": round(truth["hull_over_box"], 3)}


def primitive_row(s: dict, method: str, truth: dict, points_map: np.ndarray, mask: np.ndarray, use_plane: bool,
                  exclude: np.ndarray | None, T_view_from_obj: np.ndarray | None = None) -> dict:
    from roplay.factory.assets import metrics as M
    from roplay.factory.assets import shape as S

    row = base_row(s, method, truth)
    t0 = time.time()
    try:
        est = S.estimate_from_frame(points_map, mask, use_plane=use_plane, exclude=exclude)
    except ValueError as e:
        return {**row, "error": str(e)}
    row["fit_s"] = round(time.time() - t0, 3)
    prim = M.primitive_mesh(est.primitive)
    prim_pts = M.sample_surface(prim)
    T = np.array(s["T_cam_from_obj"]) if T_view_from_obj is None else T_view_from_obj
    truth_cam = truth["pts"] @ T[:3, :3].T + T[:3, 3]
    sd = M.surface_distance(prim_pts, truth["pts"])
    row.update({"est_class": est.shape_class, "dims_mm": [round(x * 1000, 1) for x in est.dims_m],
                "err_mm": [round(x, 2) for x in M.dimension_errors_mm(est.dims_m, truth["dims"])],
                "rel_cyl": round(est.rel_residual_cylinder, 4), "rel_box": round(est.rel_residual_box, 4),
                "resting": est.resting, "chamfer_mm": round(sd.chamfer_mm, 2), "f_tight": round(sd.fscore_tight, 3),
                "f_loose": round(sd.fscore_loose, 3),
                "chamfer_inplace_mm": round(M.surface_distance(prim_pts, truth_cam, align=False).chamfer_mm, 2),
                "hull_volume_ratio": round(float(prim.convex_hull.volume / truth["mesh"].convex_hull.volume), 3)})
    return row


def trellis_rows(s: dict, truth: dict, mesh_path: Path, moge_dims_m) -> list[dict]:
    import trimesh

    from roplay.factory.assets import metrics as M

    gen = trimesh.load(mesh_path, force="mesh", process=False)
    gen = trimesh.Trimesh(vertices=np.asarray(gen.vertices), faces=np.asarray(gen.faces), process=True)
    try:
        gen_class = M.truth_estimate(gen).shape_class
    except ValueError:
        gen_class = None
    pieces = len(gen.split(only_watertight=False))
    rows = []
    for method, dims in (("trellis_moge", moge_dims_m), ("trellis_oracle", truth["dims"])):
        if dims is None:
            continue
        scaled, scale = M.scale_to_dims(gen, dims)
        sd = M.surface_distance(M.sample_surface(scaled), truth["pts"])
        d = M.truth_dims_m(scaled)
        rows.append({**base_row(s, method, truth), "est_class": gen_class, "dims_mm": [round(x * 1000, 1) for x in d],
                     "err_mm": [round(x, 2) for x in M.dimension_errors_mm(d, truth["dims"])],
                     "chamfer_mm": round(sd.chamfer_mm, 2), "f_tight": round(sd.fscore_tight, 3), "f_loose": round(sd.fscore_loose, 3),
                     "hull_volume_ratio": round(M.volume_ratios(scaled, truth["mesh"])["hull_volume_ratio"], 3),
                     "pieces": pieces, "watertight": bool(gen.is_watertight)})
    return rows


def score_sample(args) -> list[dict]:
    out, s = args
    from roplay.factory.assets import shape as S

    out = Path(out)
    d = frame_dir(out, s)
    K = json.loads((d / "frame.json").read_text())["K"]
    mask = read_mask(d, s["obj"])
    exclude = np.zeros_like(mask)
    for o in s["others"]:
        if (d / f"mask_{o}.png").exists():
            exclude |= read_mask(d, o)
    truth = truth_of(s["mesh"])
    rows = []
    render = np.load(d / "depth_render.npy")
    z_true = np.where(mask & (render > 0), render, np.nan)
    moge_dims = None
    for tag in ("moge", "mogefree"):
        p = d / f"{tag}_points.npy"
        if not p.exists():
            continue
        pm = np.load(p)
        ratio = pm[..., 2] / z_true
        ok = np.isfinite(ratio)
        scale = float(np.median(ratio[ok])) if ok.sum() >= SCALE_MIN_PX else None
        # relief: how much of the item's true depth range under the mask the model reproduces (1 = all of it)
        relief = None
        if ok.sum() >= SCALE_MIN_PX:
            zt, zm = z_true[ok], pm[..., 2][ok] / scale
            relief = float(np.polyfit(zt - zt.mean(), zm - zm.mean(), 1)[0])
        for use_plane in ((True, False) if tag == "moge" else (True,)):
            r = primitive_row(s, f"{tag}_{'plane' if use_plane else 'noplane'}", truth, pm, mask, use_plane, exclude)
            r["depth_scale"] = None if scale is None else round(scale, 4)
            r["depth_relief"] = None if relief is None else round(relief, 3)
            rows.append(r)
            if tag == "moge" and use_plane and "dims_mm" in r:
                moge_dims = [x / 1000 for x in r["dims_mm"]]
        if tag == "moge":
            from scipy import ndimage

            loose = ndimage.binary_dilation(mask, iterations=MASK_LOOSE_PX)
            rows.append(primitive_row(s, "moge_loosemask", truth, pm, loose, True, exclude & ~loose))
    zdir = out / "zoom" / s["sample"]
    if (zdir / "moge_points.npy").exists():
        import cv2

        zj = json.loads((zdir / "frame.json").read_text())
        pm = np.load(zdir / "moge_points.npy")
        zmask = cv2.imread(str(zdir / "mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        zexcl = cv2.imread(str(zdir / "exclude.png"), cv2.IMREAD_GRAYSCALE) > 0
        Tz = np.eye(4)
        Tz[:3, :3] = np.array(zj["R_zoom_from_cam"])
        # scale: median distance from the camera under the mask, MoGe (zoomed view) over truth (the frame's render)
        rng_m = np.linalg.norm(pm[zmask], axis=1)
        rng_t = np.linalg.norm(S.depth_to_points(render, K)[mask & (render > 0)], axis=1)
        scale = float(np.nanmedian(rng_m) / np.median(rng_t)) if np.isfinite(rng_m).sum() >= SCALE_MIN_PX and len(rng_t) >= SCALE_MIN_PX else None
        for use_plane in (True, False):
            r = primitive_row(s, f"mogezoom_{'plane' if use_plane else 'noplane'}", truth, pm, zmask, use_plane, zexcl,
                              Tz @ np.array(s["T_cam_from_obj"]))
            r["depth_scale"] = None if scale is None else round(scale, 4)
            r["magnification"] = round(zj["magnification"], 2)
            rows.append(r)
    rows.append(primitive_row(s, "render_noplane", truth, S.depth_to_points(render, K), mask & (render > 0), False, None))
    if (d / "depth_sensor.npy").exists():
        sensor = np.load(d / "depth_sensor.npy")
        pm = S.depth_to_points(sensor, K)
        for use_plane in (True, False):
            rows.append(primitive_row(s, f"sensor_{'plane' if use_plane else 'noplane'}", truth, pm, mask, use_plane, exclude))
    gen = out / "trellis" / s["sample"] / f"{s['sample']}.obj"
    if gen.exists():
        try:
            rows += trellis_rows(s, truth, gen, moge_dims)
        except Exception as e:  # a broken generated mesh is a result, not a crash
            rows.append({**base_row(s, "trellis_moge", truth), "error": f"{type(e).__name__}: {e}"[:200]})
    return rows


def score_generated(args) -> list[dict]:
    """Only the generated-mesh rows of one sample (its moge_plane dimensions come from the rows already there)."""
    out, s, moge_dims = args
    gen = Path(out) / "trellis" / s["sample"] / f"{s['sample']}.obj"
    truth = truth_of(s["mesh"])
    try:
        return trellis_rows(s, truth, gen, moge_dims)
    except Exception as e:  # a broken generated mesh is a result, not a crash
        return [{**base_row(s, "trellis_moge", truth), "error": f"{type(e).__name__}: {e}"[:200]}]


def stage_score_generated(out: Path, workers: int) -> None:
    """Redo just the trellis_* rows (after more meshes were generated), keeping every other row as it is."""
    from multiprocessing import Pool

    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    keep = [r for r in rows if not r["method"].startswith("trellis_")]
    dims = {r["sample"]: [x / 1000 for x in r["dims_mm"]] for r in keep if r["method"] == "moge_plane" and "dims_mm" in r}
    jobs = [(str(out), s, dims.get(s["sample"])) for s in load_samples(out)
            if (out / "trellis" / s["sample"] / f"{s['sample']}.obj").exists()]
    with Pool(workers) as pool:
        new = [r for rs in pool.imap_unordered(score_generated, jobs, chunksize=2) for r in rs]
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep + new))
    print(f"{len(jobs)} generated meshes scored; {len(keep)} other rows kept")


def stage_score(a) -> None:
    from multiprocessing import Pool

    out = Path(a.out)
    if a.generated_only:
        return stage_score_generated(out, max(1, a.workers))
    samples = load_samples(out)
    if a.limit:
        samples = samples[:: max(1, len(samples) // a.limit)]
    t0 = time.time()
    jobs = [(str(out), s) for s in samples]
    with (out / "rows.jsonl").open("w") as f:
        if a.workers > 1:
            with Pool(a.workers) as pool:
                for i, rows in enumerate(pool.imap_unordered(score_sample, jobs, chunksize=2)):
                    f.write("".join(json.dumps(r) + "\n" for r in rows))
                    if i % 50 == 0:
                        print(i, "/", len(jobs), flush=True)
        else:
            for job in jobs:
                f.write("".join(json.dumps(r) + "\n" for r in score_sample(job)))
    print(f"scored {len(jobs)} samples in {time.time() - t0:.0f} s")


# --- clip runs: one row per frame and item -----------------------------------------------------------------------
PALM_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 17))  # MANO joints: wrist to the four finger bases, and across the
#                                                           knuckles: the pairs of a hand that do not flex
JOINT_SEEN_M = 0.03  # a labelled joint counts as seen if the depth camera's depth at its pixel is within 3 cm of it
#                      (joints sit ~1 cm under the skin; farther off, something is in front of it)


def observe_sample(args) -> dict:
    out, s = args
    import cv2

    from roplay.factory.assets import clip as CL
    from roplay.factory.assets import shape as S

    out = Path(out)
    d = frame_dir(out, s)
    K = json.loads((d / "frame.json").read_text())["K"]
    mask = read_mask(d, s["obj"])
    others = np.zeros_like(mask)
    for o in s["others"]:
        if (d / f"mask_{o}.png").exists():
            others |= read_mask(d, o)
    hand = cv2.imread(str(d / "hand.png"), cv2.IMREAD_GRAYSCALE) > 0 if (d / "hand.png").exists() else None
    truth = truth_of(s["mesh"])
    pm = np.load(d / "moge_points.npy")
    render = np.load(d / "depth_render.npy")
    row = {k: s[k] for k in ("sample", "dataset", "clip", "frame", "frame_index", "obj", "name", "mesh", "moving", "mask_px",
                             "visible_fraction", "hidden_by_items", "hidden_by_other", "cut_off", "depth_m")}
    row.update({"truth_class": truth["class"], "truth_dims_mm": [round(x * 1000, 1) for x in truth["dims"]],
                "fit": CL.observe_frame(CL.FrameObservation(s["frame"], pm, mask, others, hand)).__dict__})
    rmask = mask & (render > 0)
    row["fit_render"] = CL.observe_frame(CL.FrameObservation(s["frame"], S.depth_to_points(render, K), rmask, None, hand)).__dict__
    ratio = pm[..., 2][rmask] / render[rmask]
    ratio = ratio[np.isfinite(ratio)]
    row["depth_scale"] = round(float(np.median(ratio)), 4) if len(ratio) >= SCALE_MIN_PX else None
    T = np.array(s["T_cam_from_obj"])
    row["T_cam_from_obj"] = s["T_cam_from_obj"]
    if "T_world_from_cam" in s:  # the item's box in the world, for the table plane; the pose, for the camera-pose anchor
        Tw = np.array(s["T_world_from_cam"]) @ T
        v = np.asarray(truth["mesh"].vertices) @ Tw[:3, :3].T + Tw[:3, 3]
        row["world_min"], row["world_max"] = v.min(axis=0).round(4).tolist(), v.max(axis=0).round(4).tolist()
        row["T_world_from_cam"] = s["T_world_from_cam"]
    if (d / "depth_sensor.npy").exists():
        sensor = np.load(d / "depth_sensor.npy")
        plane = S.fit_support_plane(S.depth_to_points(sensor, K), mask, others)
        row["plane_true_m"] = None if plane is None else round(float(plane.d), 4)
        if s.get("hand"):
            j3, j2 = np.array(s["hand"]["joint_3d"]), np.array(s["hand"]["joint_2d"])
            px = np.round(j2).astype(int)
            inside = (px[:, 0] >= 0) & (px[:, 0] < mask.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < mask.shape[0])
            seen = np.zeros(len(j3), dtype=bool)
            seen[inside] = np.abs(sensor[px[inside, 1], px[inside, 0]] - j3[inside, 2]) < JOINT_SEEN_M
            pairs = [p for p in PALM_PAIRS if seen[p[0]] and seen[p[1]]]
            from asset_clip_score import hand_scale

            a = hand_scale(pm, j2, pairs, [float(np.linalg.norm(j3[p[0]] - j3[p[1]])) for p in pairs]) if pairs else None
            zs = [pm[px[j, 1], px[j, 0], 2] / j3[j, 2] for j in (0, 5, 9, 13, 17) if seen[j] and np.isfinite(pm[px[j, 1], px[j, 0], 2])]
            row["hand"] = {"scale": None if a is None else round(a.scale, 4), "pairs": len(pairs),
                           "depth_ratio": round(float(np.median(zs)), 4) if zs else None,
                           "palm_m": [round(float(np.linalg.norm(j3[p[0]] - j3[p[1]])), 4) for p in PALM_PAIRS],
                           "to_item_m": round(float(np.linalg.norm(j3[9] - T[:3, 3])), 3)}
    return row


def stage_observe(a) -> None:
    from multiprocessing import Pool

    out = Path(a.out)
    path = out / "obs.jsonl"
    done = {json.loads(line)["sample"] for line in path.read_text().splitlines()} if path.exists() else set()
    samples = [s for s in load_samples(out) if "clip" in s and s["sample"] not in done]  # resumable: rows already there stay
    t0 = time.time()
    with path.open("a") as f, Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(observe_sample, [(str(out), s) for s in samples], chunksize=4)):
            f.write(json.dumps(row) + "\n")
            if i % 500 == 0:
                print(i, "/", len(samples), flush=True)
    print(f"observed {len(samples)} frame-items in {time.time() - t0:.0f} s")


def stage_export_clip(a) -> None:
    """One clip of a clip run as a clip folder (roplay/factory/assets/provider.py): what a factory job takes as its
    evidence clip. Truth sizes go into clip.json so the job's result can be compared against them."""
    import shutil

    out, to = Path(a.out), Path(a.to).expanduser()
    samples = [s for s in load_samples(out) if s.get("clip") == a.clip]
    if not samples:
        raise SystemExit(f"no samples of clip {a.clip!r} in {out}")
    names = dict(n.split("=", 1) for n in (a.name or []))
    obs = {}
    if (out / "obs.jsonl").exists():
        obs = {r["sample"]: r for r in map(json.loads, (out / "obs.jsonl").read_text().splitlines()) if r.get("clip") == a.clip}
    to.mkdir(parents=True, exist_ok=True)
    items, truth, heights, frames = {}, {}, [], []
    for s in sorted(samples, key=lambda s: s["frame_index"]):
        words = names.get(s["obj"], " ".join(s["name"].replace("_", " ").split()))
        items[words] = s["obj"]
        o = obs.get(s["sample"])
        if o:
            truth[words] = [x / 1000 for x in o["truth_dims_mm"]]
            if o.get("plane_true_m"):
                heights.append(o["plane_true_m"])
        if s["frame"] in frames:
            continue
        frames.append(s["frame"])
        src, dst = frame_dir(out, s), to / s["frame"]
        dst.mkdir(exist_ok=True)
        for f in list(src.glob("mask_*.png")) + [src / "rgb.jpg", src / "hand.png", src / "frame.json", src / "depth_render.npy"]:
            if f.exists():
                shutil.copy2(f, dst / f.name)
        if (src / "moge_points.npy").exists():
            shutil.copy2(src / "moge_points.npy", dst / "points.npy")
    meta = {"source": f"{samples[0]['dataset']}:{a.clip}", "frames": frames, "items": items, "truth_dims_m": truth,
            "points": "MoGe-2 ViT-L, field of view given" if (to / frames[0] / "points.npy").exists() else None}
    if heights:  # a fixed camera with a depth sensor: its true height above the table, for the plane-height anchor
        meta["camera_height_m"] = round(float(np.median(heights)), 4)
    (to / "clip.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(frames)} frames, items: {', '.join(items)} -> {to}")


# --- summary ---------------------------------------------------------------------------------------------------
def _stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if "err_mm" in r]
    if not ok:
        return {"n": 0}
    err = np.array([r["err_mm"] for r in ok])
    worst = err.max(axis=1)
    ch = np.array([r["chamfer_mm"] for r in ok])
    out = {"n": len(ok), "items": len({(r["dataset"], r["obj"]) for r in ok}), "failed": len(rows) - len(ok),
           "err_med": float(np.median(err)), "err_p90": float(np.percentile(err, 90)),
           "worst_med": float(np.median(worst)), "worst_p90": float(np.percentile(worst, 90)),
           "class_agree": float(np.mean([r["est_class"] == r["truth_class"] for r in ok])),
           "chamfer_med": float(np.median(ch)), "chamfer_p90": float(np.percentile(ch, 90)),
           "f_tight_med": float(np.median([r["f_tight"] for r in ok])), "f_loose_med": float(np.median([r["f_loose"] for r in ok])),
           "hull_ratio_med": float(np.median([r["hull_volume_ratio"] for r in ok]))}
    for w in WITHIN_MM:
        out[f"dims_within_{w:g}"] = float((err < w).mean())
        out[f"all3_within_{w:g}"] = float((worst < w).mean())
    return out


def _per_item(rows: list[dict]) -> str:
    """One estimate per item: the median of each sorted dimension over the item's samples, and the majority class
    (what a system gets by looking at an item in several frames instead of one)."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if "err_mm" in r:
            by[r["obj"]].append(r)
    if not by:
        return ""
    err, agree = [], []
    for rs in by.values():
        dims = np.median(np.array([r["dims_mm"] for r in rs]), axis=0)
        err.append(np.abs(dims - np.array(rs[0]["truth_dims_mm"])))
        classes = [r["est_class"] for r in rs]
        agree.append(max(set(classes), key=classes.count) == rs[0]["truth_class"])
    err = np.array(err)
    worst = err.max(axis=1)
    return (f"Per item (median of its samples' dimensions, majority class; {len(by)} items): dim err median {np.median(err):.1f} mm, "
            f"P90 {np.percentile(err, 90):.1f} mm; dims within 5 / 10 mm {np.mean(err < 5):.0%} / {np.mean(err < 10):.0%}; items with all 3 dims "
            f"within 5 / 10 mm {int((worst < 5).sum())} / {int((worst < 10).sum())} of {len(by)}; class agrees {int(sum(agree))} of {len(by)}.")


HEAD = ("| group | n (items) | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 dims within 5 / 10 mm "
        "| class agrees | Chamfer median / P90 mm | F@5 / F@10 mm median | hull volume est / truth |\n|---|---|---|---|---|---|---|---|---|---|")


def _line(label: str, st: dict) -> str:
    if st["n"] == 0:
        return f"| {label} | 0 | | | | | | | | |"
    return (f"| {label} | {st['n']} ({st['items']}) | {st['err_med']:.1f} / {st['err_p90']:.1f} | {st['worst_med']:.1f} / {st['worst_p90']:.1f} "
            f"| {st['dims_within_5']:.0%} / {st['dims_within_10']:.0%} | {st['all3_within_5']:.0%} / {st['all3_within_10']:.0%} "
            f"| {st['class_agree']:.0%} | {st['chamfer_med']:.1f} / {st['chamfer_p90']:.1f} | {st['f_tight_med']:.2f} / {st['f_loose_med']:.2f} "
            f"| {st['hull_ratio_med']:.2f} |")


def stage_summary(a) -> None:
    out = Path(a.out)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    methods = sorted({r["method"] for r in rows})
    datasets = sorted({r["dataset"] for r in rows})
    L: list[str] = []
    for ds in datasets:
        dr = [r for r in rows if r["dataset"] == ds]
        samples = {r["sample"] for r in dr}
        L.append(f"\n## {ds}: {len(samples)} samples, {len({r['obj'] for r in dr})} items, {len({r['frame'] for r in dr})} frames\n")
        objs = {}
        for r in dr:
            objs[r["obj"]] = (r["name"], r["truth_class"], r["truth_dims_mm"], r["truth_hull_over_box"])
        L.append("Truth items (class from the same cylinder / box fit run on the whole truth mesh):\n")
        L.append("| item | truth class | truth box mm | hull / box volume | samples |\n|---|---|---|---|---|")
        for k, (name, cls, dims, hob) in sorted(objs.items(), key=lambda kv: (kv[1][1], kv[1][0])):
            L.append(f"| {name} | {cls} | {' x '.join(f'{d:.0f}' for d in dims)} | {hob:.2f} | {len({r['sample'] for r in dr if r['obj'] == k})} |")
        for m in methods:
            mr = [r for r in dr if r["method"] == m]
            if not mr:
                continue
            L.append(f"\n### {ds} / {m}\n\n{HEAD}")
            L.append(_line("all", _stats(mr)))
            for cls in ("round", "boxy", "irregular"):
                L.append(_line(cls, _stats([r for r in mr if r["truth_class"] == cls])))
            for lo, hi in VISIBLE_BINS:
                L.append(_line(f"visible {lo:.0%}-{min(hi, 1):.0%}", _stats([r for r in mr if lo <= r["visible_fraction"] < hi])))
            for lo, hi in MASK_PX_BINS:
                L.append(_line(f"mask {lo}-{hi} px" if hi < 10**9 else f"mask over {lo} px", _stats([r for r in mr if lo <= r["mask_px"] < hi])))
            L.append(_line("hand on it", _stats([r for r in mr if r["hidden_by_other"] > HAND_HIDDEN_MIN])))
            L.append(_line("no hand on it", _stats([r for r in mr if r["hidden_by_other"] <= HAND_HIDDEN_MIN])))
            L.append(_line("moving", _stats([r for r in mr if r["moving"]])))
            if any("resting" in r for r in mr):
                L.append(_line("fit used the support plane", _stats([r for r in mr if r.get("resting")])))
                L.append(_line("fit had no support plane", _stats([r for r in mr if "resting" in r and not r["resting"]])))
            L.append("\n" + _per_item(mr))
        # depth scale and the scale-corrected error
        for m in ("moge_plane", "mogefree_plane", "mogezoom_plane"):
            mr = [r for r in dr if r["method"] == m and r.get("depth_scale") and "err_mm" in r]
            if not mr:
                continue
            sc = np.array([r["depth_scale"] for r in mr])
            rel = np.array([r.get("depth_relief") or np.nan for r in mr])
            fixed = np.abs(np.array([r["dims_mm"] for r in mr]) / sc[:, None] - np.array([r["truth_dims_mm"] for r in mr]))
            raw = np.array([r["err_mm"] for r in mr])
            L.append(f"\n### {ds} / {m}: depth scale\n")
            L.append(f"- MoGe z / truth z under the mask (n = {len(sc)}): median {np.median(sc):.3f}, P10 {np.percentile(sc, 10):.3f}, "
                     f"P90 {np.percentile(sc, 90):.3f}; within 5 % of 1: {np.mean(np.abs(sc - 1) < 0.05):.0%}, within 10 %: {np.mean(np.abs(sc - 1) < 0.10):.0%}")
            if np.isfinite(rel).any():
                L.append(f"- depth relief kept (slope of MoGe z on truth z under the mask, after the scale): median {np.nanmedian(rel):.2f}, "
                         f"P10 {np.nanpercentile(rel, 10):.2f}, P90 {np.nanpercentile(rel, 90):.2f}")
            L.append(f"- dimension error as is: median {np.median(raw):.1f} mm, P90 {np.percentile(raw, 90):.1f} mm; with each sample's dimensions "
                     f"divided by its depth scale (scale error removed): median {np.median(fixed):.1f} mm, P90 {np.percentile(fixed, 90):.1f} mm; "
                     f"within 5 / 10 mm: {np.mean(fixed < 5):.0%} / {np.mean(fixed < 10):.0%}")
        fit = [r["fit_s"] for r in dr if "fit_s" in r]
        if fit:
            L.append(f"\nFit time per item and method: median {np.median(fit):.2f} s, P90 {np.percentile(fit, 90):.2f} s (one core).")
        gen = [r for r in dr if r["method"] == "trellis_oracle" and "pieces" in r]
        if gen:
            L.append(f"Generated meshes: {len(gen)}; watertight {sum(r['watertight'] for r in gen)}; pieces median {np.median([r['pieces'] for r in gen]):.0f}, "
                     f"max {max(r['pieces'] for r in gen)}.")
    text = "\n".join(L) + "\n"
    (out / "summary.md").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prep")
    p.add_argument("dataset", choices=["hot3d", "dexycb", "hot3d_ref"])
    p.add_argument("--root", required=True)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--clips", action="store_true", help="several frames per clip and item (for the per-clip estimate), bad frames included")
    p = sub.add_parser("export-clip")
    p.add_argument("--clip", required=True)
    p.add_argument("--to", required=True)
    p.add_argument("--name", action="append", help="OBJ=words: what a task calls the item (default: the dataset's name)")
    for name in ("zoom", "depth", "crops", "score", "summary", "observe"):
        p2 = sub.add_parser(name)
        if name == "depth":
            p2.add_argument("--device", default=None, help="cuda | mps | cpu (default: the best there is)")
            p2.add_argument("--cpu-threads", type=int, default=8, help="threads when on cpu (a shared machine)")
            p2.add_argument("--known-fov-only", action="store_true", help="skip the run where MoGe guesses the field of view")
        if name == "observe":
            p2.add_argument("--workers", type=int, default=4)
        if name == "score":
            p2.add_argument("--workers", type=int, default=1)
            p2.add_argument("--limit", type=int, default=0, help="score about this many samples (a quick check)")
            p2.add_argument("--generated-only", action="store_true", help="redo only the trellis_* rows; keep the rest of rows.jsonl")
    for sp in sub.choices.values():
        sp.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prep": stage_prep, "export-clip": stage_export_clip, "observe": stage_observe, "zoom": stage_zoom, "depth": stage_depth, "crops": stage_crops, "score": stage_score, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
