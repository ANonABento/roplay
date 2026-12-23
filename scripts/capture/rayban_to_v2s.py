"""Ray-Ban Meta take (capture/rayban_recorder phone app) -> a Vid2Sim take: frames, per-frame
times and, from a calibration file, the camera's intrinsics and its pose on the head. No hands, no
depth, no camera pose in the world: the glasses stream gives none, so the monocular path (ViPE /
MoGe-2 for pose and depth, SAM 3D Body for hands, scale from the item's size) fills them in later.
Same take layout as quest_to_v2s.py, with NaN where a value is unknown.

    python scripts/capture/rayban_to_v2s.py /path/to/take_dir --out out/takes/rb_mug_001 [--glasses kj01]

Calibration (scripts/capture/calib_rayban.py, capture/calib/rayban_gen2_<glasses>.json): --calib
PATH, else the file for --glasses (or take.json "glasses"), else the only Ray-Ban calibration in
capture/calib/. With one, frames/ are undistorted to a pinhole (same focal lengths, centred
principal point) and cameras.npz K is that pinhole's, with dist zeros; the raw model is kept as
K_raw / dist_raw / dist_model (--no-undistort keeps the raw frames and writes the raw K + dist).
video.mp4 is always the raw stream. Without one: K is NaN and take.json "intrinsics" status is
"none" (and qa "calibration" says so): nothing downstream may assume a K.

The phone app writes, per take (see capture/README.md):
    take.json    labels (item, task, operator), stream settings, device info
    video.hevc   the glasses' own HEVC stream, Annex-B, exactly as received (no re-encode)
    frames.csv   frame_index, pts_us (glasses encoder), arrival_elapsed_ns (phone
                 SystemClock.elapsedRealtimeNanos), arrival_wall_ms, width, height, keyframe, bytes
    motion.csv   glasses IMU (DAT Motion, experimental) if enabled: timestamp_ns, source, ax..qw
    phone_imu.csv  the phone's own IMU if enabled: timestamp_ns, sensor, x, y, z
    events.csv   take start / stop / marks / stream state changes

Time in the take: phone elapsedRealtime ns. Frame times are the encoder's pts placed on that
clock with the least-delayed frame (min of arrival - pts): Bluetooth delivery jitter is removed,
a constant transport delay (unknown, tens of ms) is not.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quest_to_v2s import FORMAT, ffmpeg, read_csv, video_size, write_frames  # noqa: E402
import calib_rayban  # noqa: E402

# DAT 1.1 stream sizes (portrait); the glasses' 12 MP / 3K sensor isn't reachable over the stream
QUALITY_SIZE = {"HIGH": (720, 1280), "MEDIUM": (504, 896), "LOW": (360, 640)}


def mux(video_hevc: Path, out_mp4: Path, fps: float, codec: str = "hevc") -> None:
    """Annex-B elementary stream -> MP4 without re-encoding (constant frame rate at `fps`; the true
    per-frame times are in cameras.npz)."""
    r = subprocess.run([ffmpeg(), "-v", "error", "-y", "-fflags", "+genpts", "-r", f"{fps:g}", "-f", codec, "-i", str(video_hevc),
                        "-c", "copy", "-tag:v", "hvc1" if codec == "hevc" else "avc1", str(out_mp4)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg could not mux {video_hevc}: {r.stderr[-400:]}")


def frame_times(fr: Dict[str, np.ndarray]) -> np.ndarray:
    pts = fr["pts_us"] * 1e3
    arr = fr["arrival_elapsed_ns"]
    ok = np.isfinite(pts) & np.isfinite(arr)
    if ok.sum() >= 2 and np.all(np.diff(pts[ok]) > 0):
        return pts + float(np.min(arr[ok] - pts[ok]))
    return arr


def find_calibration(calib: Optional[str], glasses: Optional[str], calib_dir: Path) -> Tuple[Optional[Path], str]:
    """(calibration file or None, why). calib: a path, "none", or None (look it up)."""
    if calib is not None:
        if str(calib).lower() == "none":
            return None, "disabled (--calib none)"
        p = Path(calib)
        return (p, "--calib") if p.exists() else (None, f"--calib {p} does not exist")
    if glasses:
        p = Path(calib_dir) / f"rayban_gen2_{calib_rayban.slug(glasses)}.json"
        return (p, f"glasses {glasses}") if p.exists() else (None, f"no calibration for glasses {glasses!r} ({p.name})")
    files = sorted(Path(calib_dir).glob("rayban_gen2_*.json"))
    if len(files) == 1:
        return files[0], "the only Ray-Ban calibration in " + str(calib_dir)
    if not files:
        return None, f"no Ray-Ban calibration in {calib_dir} (run scripts/capture/calib_rayban.py)"
    return None, f"{len(files)} calibrations in {calib_dir}: pass --glasses or --calib"


def apply_calibration(path: Path, W: int, H: int, frames_dir: Optional[Path], undistort: bool) -> Dict:
    """Load + fit the calibration to this take's frame size, undistort frames/ in place if asked.
    Returns the take.json "intrinsics" block plus the arrays for cameras.npz under "_npz"."""
    cal = calib_rayban.load_calib(path)
    fitted = calib_rayban.scale_calib(cal, (W, H))
    if fitted is None:
        raise ValueError(f"calibration {path.name} is {cal['image_size']}, the take is {W}x{H} (other aspect)")
    K_raw = np.asarray(fitted["K"], float)
    D_raw = np.asarray(fitted["dist"], float)
    model = fitted["model"]
    distorted = calib_rayban.max_distortion_px(model, K_raw, D_raw, (W, H)) > 0.5
    undistorted = False
    if undistort and distorted and frames_dir is not None and any(frames_dir.glob("*.jpg")):
        import cv2

        mx, my, K_eff = calib_rayban.undistort_maps(fitted, (W, H))
        for f in sorted(frames_dir.glob("*.jpg")):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            cv2.imwrite(str(f), cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        undistorted = True
        K, D, eff_model = K_eff, np.zeros(5), "pinhole"
    else:  # raw frames (or none written): the raw model
        K, D, eff_model = K_raw, D_raw, model
    head = fitted.get("head") or calib_rayban.prior_head()
    T_head_cam = np.asarray(head["T_head_cam"], float)
    block = {
        "status": "calibrated", "file": str(path), "glasses": cal.get("glasses"), "calibrated": cal.get("created"),
        "model": eff_model, "K": np.round(K, 4).tolist(), "dist": np.round(D, 8).tolist(), "undistorted": undistorted,
        "raw": {"model": model, "K": np.round(K_raw, 4).tolist(), "dist": np.round(D_raw, 8).tolist(),
                "dist_names": calib_rayban.DIST_NAMES[model]},
        "rms_px": cal.get("rms_px"), "fov_deg_raw": cal.get("fov_deg"), "scaled_from": fitted.get("scaled_from"),
        "head": {k: v for k, v in head.items() if k != "takes"},
        "_npz": {"K": K, "dist": D, "dist_model": eff_model, "K_raw": K_raw, "dist_raw": D_raw,
                 "dist_model_raw": model, "T_head_cam": T_head_cam},
    }
    if fitted.get("scaled_from"):
        block["note"] = (f"K scaled from a {fitted['scaled_from'][0]}x{fitted['scaled_from'][1]} calibration: assumes the "
                         "smaller DAT stream is the same crop, scaled (unverified); calibrate at this quality to be sure")
    return block


def convert_rayban(take_dir: Path, out: Path, frames: bool = True, label: Optional[Dict[str, str]] = None,
                   calib: Optional[str] = None, glasses: Optional[str] = None, undistort: bool = True,
                   calib_dir: Path = calib_rayban.CALIB_DIR) -> Dict:
    take_dir, out = Path(take_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((take_dir / "take.json").read_text())
    fr = read_csv(take_dir / "frames.csv")
    n = len(fr["frame_index"])
    t_ns = frame_times(fr)
    fps_nom = float(meta.get("fps") or 30)
    fps = float((n - 1) / ((t_ns[-1] - t_ns[0]) / 1e9)) if n > 1 else fps_nom
    codec = meta.get("codec", "hevc")
    src = take_dir / ("video.hevc" if codec == "hevc" else "video.h264")
    mux(src, out / "video.mp4", fps_nom, codec)
    W, H = video_size(out / "video.mp4")
    # frames from the elementary stream itself: every frame, display order (the mp4 is for viewing)
    nfr = write_frames(src, out / "frames") if frames else 0
    qa = {"frames": n, "fps_measured": round(fps, 2),
          "arrival_jitter_ms_p95": round(float(np.percentile(np.abs(np.diff(fr["arrival_elapsed_ns"]) / 1e6 - 1e3 / fps_nom), 95)), 1)
          if n > 2 else None,
          "dropped_frames_est": int(max(0, round((t_ns[-1] - t_ns[0]) / 1e9 * fps_nom) + 1 - n)) if n > 1 else 0}
    if frames and nfr != n:
        qa["frames_vs_csv"] = f"video has {nfr} frames, csv {n}"
    # intrinsics + camera-on-head from the calibration file, or a loudly flagged "none"
    cpath, why = find_calibration(calib, glasses or meta.get("glasses"), calib_dir)
    intr = {"status": "none", "why": why,
            "warning": "NO CAMERA CALIBRATION: K is NaN, frames are raw. Calibrate: scripts/capture/calib_rayban.py"}
    if cpath is not None:
        try:
            intr = apply_calibration(cpath, W, H, (out / "frames") if frames else None, undistort)
            intr["found_by"] = why
        except (ValueError, KeyError, OSError) as e:
            intr = {"status": "none", "why": f"{cpath}: {e}", "warning": intr["warning"]}
    qa["calibration"] = (f"ok: {Path(intr['file']).name} ({intr['model']}, undistorted={intr['undistorted']})"
                         if intr["status"] == "calibrated" else f"NONE: {intr['why']}")
    nan44 = np.full((n, 4, 4), np.nan)
    npz = intr.pop("_npz", None)
    cams = dict(t_ns=t_ns, T_world_cam=nan44, width=W, height=H, frame_index=fr["frame_index"].astype(int))
    if npz is not None:
        cams.update(K=np.repeat(npz["K"][None], n, 0), dist=npz["dist"], dist_model=npz["dist_model"],
                    K_raw=npz["K_raw"], dist_raw=npz["dist_raw"], dist_model_raw=npz["dist_model_raw"],
                    T_head_cam=npz["T_head_cam"])
    else:
        cams.update(K=np.full((n, 3, 3), np.nan), dist=np.full(5, np.nan), dist_model="none",
                    T_head_cam=np.full((4, 4), np.nan))
    np.savez_compressed(out / "cameras.npz", **cams)
    imu = {}
    for name in ("motion", "phone_imu"):
        p = take_dir / f"{name}.csv"
        if p.exists():
            c = read_csv(p)
            imu.update({f"{name}_{k}": v for k, v in c.items() if v.dtype != object})
    if imu:
        np.savez_compressed(out / "imu.npz", **imu)
    for extra in ("events.csv",):
        if (take_dir / extra).exists():
            (out / extra).write_bytes((take_dir / extra).read_bytes())
    lab = {k: meta[k] for k in ("item", "task", "operator", "take_id", "notes") if meta.get(k)}
    take = {
        "format": FORMAT, "source": "rayban_meta_gen2", "session": take_dir.name,
        "label": {**lab, **(label or {})}, "camera": "glasses", "width": W, "height": H, "n_frames": n,
        "fps": round(fps, 3), "has": {"frames": bool(nfr), "hands": False, "depth": False, "imu": bool(imu)},
        "depth_mode": "none", "video_uri": f"rayban://{take_dir.name}/video.hevc",
        "intrinsics": intr,
        "stream": {"quality": meta.get("video_quality"), "nominal_size": QUALITY_SIZE.get(meta.get("video_quality", "")),
                   "fps": fps_nom, "codec": codec},
        "conventions": {"time": "phone SystemClock.elapsedRealtimeNanos (ns)",
                        "camera": ("OpenCV (x right, y down, z forward); K / dist for frames/ "
                                   + ("(undistorted pinhole)" if intr.get("undistorted") else "(raw stream)")
                                   if intr["status"] == "calibrated" else "intrinsics unknown: NaN in cameras.npz")
                        + "; T_world_cam unknown (NaN); T_head_cam: camera -> head (eyes midpoint, x right, y down, z gaze)",
                        "video_mp4": "raw stream (not undistorted)"},
        "device": meta.get("device"), "recorder": meta.get("recorder"), "qa": qa,
    }
    (out / "take.json").write_text(json.dumps(take, indent=1, default=float))
    return take


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", help="one take directory pulled off the phone")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-frames", action="store_true")
    ap.add_argument("--item", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--calib", default=None, help="calibration json, or 'none' (default: look it up, see above)")
    ap.add_argument("--glasses", default=None, help="which glasses recorded it (-> capture/calib/rayban_gen2_<name>.json)")
    ap.add_argument("--no-undistort", action="store_true", help="keep raw frames; cameras.npz gets the raw K + dist")
    a = ap.parse_args()
    lab = {k: v for k, v in (("item", a.item), ("task", a.task)) if v}
    take = convert_rayban(Path(a.take), Path(a.out), frames=not a.no_frames, label=lab, calib=a.calib,
                          glasses=a.glasses, undistort=not a.no_undistort)
    print(json.dumps({k: take[k] for k in ("label", "n_frames", "fps", "has", "qa")}, indent=1, default=float))
    if take["intrinsics"]["status"] != "calibrated":
        print(f"WARNING: {take['intrinsics']['warning']} ({take['intrinsics']['why']})", file=sys.stderr)


if __name__ == "__main__":
    main()
