"""Ray-Ban Meta take (capture/rayban_recorder phone app) -> a Vid2Sim take: frames and per-frame
times only. No hands, no depth, no camera pose or intrinsics: the glasses stream gives none, so the
monocular path (ViPE / MoGe-2 for pose and depth, SAM 3D Body for hands, scale from the item's
size) fills them in later. Same take layout as quest_to_v2s.py, with NaN where a value is unknown.

    python scripts/capture/rayban_to_v2s.py /path/to/take_dir --out out/takes/rb_mug_001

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
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quest_to_v2s import FORMAT, ffmpeg, read_csv, video_size, write_frames  # noqa: E402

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


def convert_rayban(take_dir: Path, out: Path, frames: bool = True, label: Optional[Dict[str, str]] = None) -> Dict:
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
    nan44 = np.full((n, 4, 4), np.nan)
    np.savez_compressed(out / "cameras.npz", t_ns=t_ns, K=np.full((n, 3, 3), np.nan), T_world_cam=nan44,
                        width=W, height=H, frame_index=fr["frame_index"].astype(int))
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
        "intrinsics": None,  # unknown: estimate (e.g. ViPE / a checkerboard session at this stream setting)
        "stream": {"quality": meta.get("video_quality"), "nominal_size": QUALITY_SIZE.get(meta.get("video_quality", "")),
                   "fps": fps_nom, "codec": codec},
        "conventions": {"time": "phone SystemClock.elapsedRealtimeNanos (ns)",
                        "camera": "unknown pose / intrinsics: NaN in cameras.npz"},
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
    a = ap.parse_args()
    lab = {k: v for k, v in (("item", a.item), ("task", a.task)) if v}
    take = convert_rayban(Path(a.take), Path(a.out), frames=not a.no_frames, label=lab)
    print(json.dumps({k: take[k] for k in ("label", "n_frames", "fps", "has", "qa")}, indent=1, default=float))


if __name__ == "__main__":
    main()
