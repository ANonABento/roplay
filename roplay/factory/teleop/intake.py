"""Raw teleop recordings -> checked episodes in the factory's episode format (roplay_episodes/1).

`examine` runs every check of validate.py on one recording and, when it passes, builds the episode's arrays on
the training clock; `ingest` does that for a folder of recordings and writes the accepted ones with the same
`EpisodeWriter` the twin teacher uses. From there on nothing is teleop-specific: the existing converter
(episodes/lerobot21.py) makes the LeRobot v2.1 dataset RLDX-1.1 trains on, and the gate reads the same frames.

How a recording is put on the training clock (frame k at `window start + k / fps`):
    observation.state      measured joints, linear between the two readings around the frame time; 21-d by G2Adapter
    observation.commanded  the commanded joint path at the frame time (linear between commands, as the twin
                           recorder reads it); grippers: the command in force (the last one sent, held)
    action[k]              = observation.commanded[k + 1], the twin episodes' contract (recorder.py)
    images                 each camera's frame nearest the frame time, fitted to the dataset's size (recorder.fit_image)
Episodes the operator marked "not done" are kept with ok = False (the converter trains on ok episodes only);
rejected recordings are not written, and the report says why.

`seed` in an episode's meta is the recording's layout id: the converter holds out whole seeds, so whole scene
arrangements stay out of training (`holdout_seeds`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.episodes.adapter import ARM_SLICE, DIM, GRIP_SLICE, GRIPPERS, WAIST_SLICE, G2Adapter
from roplay.factory.episodes.recorder import COLOR_CAMS, camera_sizes, fit_image
from roplay.factory.teleop import validate as V
from roplay.factory.teleop.recording import Recording, find_recordings

TABLES = "teleop"  # the `tables` value of a teleop episode (twin episodes: a kind of table)
SOURCE = "teleop"
ENERGY_WIDTH = 64  # px: frames are shrunk to this width (grey) to measure how much the image changes
DEFAULT_IMAGE_SIZE = (192, 320)  # the converter's and RLDX-1.1's size (lerobot21.DEFAULT_IMAGE_SIZE)


def camera_keys(cameras: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """robot camera -> dataset key, for the colour cameras the dataset has (recorder.COLOR_CAMS)."""
    out = {cam: key for key, (cam, _) in COLOR_CAMS.items()}
    return out if cameras is None else {c: out[c] for c in cameras}


def frame_times(window: Tuple[float, float], fps: float) -> np.ndarray:
    """The training clock inside the motion window: window start + k / fps."""
    n = int(np.floor((window[1] - window[0]) * fps + 1e-9)) + 1
    return window[0] + np.arange(n) / fps


def scan_camera(rec: Recording, cam: str, picks: np.ndarray, out_hw: Tuple[int, int], fit: str) -> Tuple[np.ndarray, np.ndarray]:
    """One pass over a camera's video: (energy (F,), frames (K, h, w, 3)). energy[i] = mean absolute change of
    frame i from frame i - 1 in grey levels, on a small copy; frames = the frames `picks` names (indices, in
    order, repeats allowed), each fitted to out_hw as it is decoded (a full-size episode is never held)."""
    import cv2

    picks = np.asarray(picks, int)
    energy: List[float] = []
    kept: Dict[int, np.ndarray] = {}
    want = set(int(i) for i in picks)
    prev = None
    for i, frame in rec.frames(cam):
        h, w = frame.shape[:2]
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (ENERGY_WIDTH, max(1, round(ENERGY_WIDTH * h / w))),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        energy.append(0.0 if prev is None else float(np.abs(small - prev).mean()))
        prev = small
        if i in want:
            kept[i] = fit_image(frame, out_hw, fit)
    missing = [int(i) for i in picks if int(i) not in kept]
    if missing:
        frames = np.zeros((0, *out_hw, 3), np.uint8)
    else:
        frames = np.stack([kept[int(i)] for i in picks]) if len(picks) else np.zeros((0, *out_hw, 3), np.uint8)
    return np.asarray(energy, np.float64), frames


def _interp(t: np.ndarray, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(at, t, x[:, j]) for j in range(x.shape[1])], axis=1)


def _hold(t: np.ndarray, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The value in force at each time: the last sample at or before it (the first sample before any)."""
    return x[np.clip(np.searchsorted(t, at, side="right") - 1, 0, len(t) - 1)]


def to_vectors(ad: G2Adapter, names: Sequence[str], joints: np.ndarray, gripper_names: Sequence[str],
               grippers: np.ndarray) -> np.ndarray:
    """(K, J) joint values by the robot's names + (K, G) gripper values in the robot's units -> (K, 21) G2 vectors
    (G2Adapter's layout and gripper mapping, for whole arrays)."""
    col = {n: i for i, n in enumerate(names)}
    gcol = {n: i for i, n in enumerate(gripper_names)}
    out = np.empty((len(joints), DIM), np.float32)
    out[:, ARM_SLICE] = joints[:, [col[n] for n in ad.arm_joints]]
    out[:, WAIST_SLICE] = joints[:, [col[n] for n in ad.waist_joints]]
    for k, g in enumerate(GRIPPERS):
        s = ad.grippers[g]
        out[:, GRIP_SLICE.start + k] = np.clip((grippers[:, gcol[g]] - s.open_command)
                                               / (s.closed_command - s.open_command), 0.0, 1.0)
    return out


def examine(rec: Recording, profile, limits: V.IntakeLimits, image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
            image_fit: str = "squash", build: bool = True) -> Tuple[V.Report, Optional[Dict[str, Any]]]:
    """Check one recording (validate.py) and, if it passes and `build`, return its arrays on the training clock
    (EpisodeRecorder.arrays()'s keys). The report always comes back, with every problem found."""
    rep = V.Report(rec.name)
    V.check_meta(rec, limits, profile, rep)
    ad = G2Adapter(profile)
    missing = [n for n in ad.joints if n not in rec.names] + [g for g in GRIPPERS if g not in rec.gripper_names]
    if missing:
        rep.problem("joints", f"the recording lacks {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''} "
                              f"(needed: both arms, the waist, both grippers)")
    if rec.position.ndim != 2:
        rep.problem("joints", f"position has shape {rec.position.shape}, expected (samples, joints)")
        return rep, None
    if not V.usable_clock(rec.t, "joints", rep):
        return rep, None  # (nothing after this can be measured)
    window = V.motion_window(rec, limits, rep)
    rep.window = window
    V.check_stream_timing(rec.t, rec.meta.joints.rate_hz, limits, "joints", rep, window)
    V.check_joint_stream(rec, limits, profile, rep, window)
    V.check_command_lag(rec, limits, rep)
    if window is None or missing:
        return rep, None
    tk = frame_times(window, limits.fps)
    cams = camera_keys([c for c in limits.cameras if c in rec.videos])
    images: Dict[str, np.ndarray] = {}
    energies: Dict[str, np.ndarray] = {}
    for cam, key in cams.items():
        ct = rec.camera_t[cam]
        nominal = rec.meta.cameras[cam].rate_hz if cam in rec.meta.cameras else limits.fps
        if not V.usable_clock(ct, cam, rep):
            continue
        V.check_stream_timing(ct, nominal, limits, cam, rep, window)
        right = np.clip(np.searchsorted(ct, tk), 1, len(ct) - 1)
        picks = np.where(np.abs(ct[right] - tk) < np.abs(ct[right - 1] - tk), right, right - 1)
        skew = float(np.abs(ct[picks] - tk).max())
        rep.measures[f"{cam}_max_frame_skew_s"] = round(skew, 4)
        if skew > limits.max_gap_periods / limits.fps:  # (a stream that starts late or ends early shows up here)
            rep.problem(f"{cam} sync", f"a frame is used {skew * 1e3:.0f} ms from its time (allowed "
                                       f"{limits.max_gap_periods / limits.fps * 1e3:.0f} ms): the stream does not "
                                       f"cover the motion")
        energy, frames = scan_camera(rec, cam, picks, tuple(image_size), image_fit)
        energies[cam] = energy
        V.check_camera(rec, cam, energy, limits, rep, profile)
        if len(frames) == len(tk):
            images[key] = frames
    V.check_frozen_cameras(rec, energies, limits, rep, window)
    # on the training clock
    state = to_vectors(ad, rec.names, _interp(rec.t, rec.position, tk), rec.gripper_names,
                       _interp(rec.t, rec.gripper_position, tk))
    cmd = to_vectors(ad, rec.names, _interp(rec.t, rec.command, tk), rec.gripper_names,
                     _hold(rec.t, rec.gripper_command, tk))
    action = np.concatenate([cmd[1:], cmd[-1:]], 0)
    joints = np.r_[np.arange(DIM)[ARM_SLICE], np.arange(DIM)[WAIST_SLICE]]
    step = float(np.abs(np.diff(action[:, joints], axis=0)).max() * limits.fps) if len(action) > 1 else 0.0
    rep.measures.update(frames=int(len(tk)), top_action_speed_rad_s=round(step, 3))
    if step > limits.max_joint_vel_rad_s * (1 + limits.speed_tol):
        rep.problem("speed", f"an action step of {step:.2f} rad/s at {limits.fps:g} Hz (cap "
                             f"{limits.max_joint_vel_rad_s:g} rad/s + {100 * limits.speed_tol:.0f} %)")
    if not rep.ok or not build:
        return rep, None
    T = len(tk)
    heads = list(profile.groups.get("head", []))
    head = (_interp(rec.t, rec.position[:, [rec.names.index(n) for n in heads]], tk)
            if heads and all(n in rec.names for n in heads) else np.full((T, len(heads) or 3), np.nan))
    arrays: Dict[str, Any] = {
        "timestamp": (np.arange(T) / limits.fps).astype(np.float32), "frame_index": np.arange(T, dtype=np.int64),
        "observation.state": state, "observation.commanded": cmd, "action": action,
        "observation.head_joints": head.astype(np.float32),
        "observation.gripper_effort": np.full((T, len(GRIPPERS)), np.nan, np.float32),  # (not in a raw recording)
        "privileged.item_pose": np.full((T, 7), np.nan, np.float32),  # (sim truth only)
        "stage_index": np.zeros(T, np.int16), "stage_names": [""], **images}
    return rep, arrays


def episode_meta(rec: Recording, rep: V.Report, fps: float) -> Dict[str, Any]:
    """The episodes.jsonl line of an accepted recording (the keys the converter, the gate and the views read)."""
    m = rec.meta
    extra = m.model_extra or {}
    ok = bool(m.operator_ok)
    return {"task": m.task, "item": str(extra.get("item", "")), "kind": str(extra.get("kind", "")),
            "seed": int(m.layout), "tables": TABLES, "ok": ok, "label": "ok" if ok else "operator: not done",
            "receipt": None, "fps": fps, "duration_s": float(rep.measures.get("kept_s", 0.0)), "cameras": True,
            "depth": False, "source": SOURCE, "recording": rec.name, "device": m.device,
            "intake": {"measures": rep.measures, "warnings": rep.warnings, "window": list(rep.window or ())}}


def ingest(recordings: Sequence[str | Path | Recording], out: str | Path, profile, limits: V.IntakeLimits, *,
           image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE, image_fit: str = "squash", fresh: bool = True,
           config: Optional[Mapping[str, Any]] = None, progress=None) -> Dict[str, Any]:
    """Check every recording and write the accepted ones to the episode dataset at `out`. Returns the report:
    per recording its verdict, problems, warnings and measures, and the totals (`summary`)."""
    from roplay.factory.episodes.dataset import EpisodeWriter

    camera_sizes(image_size)  # (refuses a bad size before any work)
    cfg = {"source": SOURCE, "cameras": True, "depth": False, "image_size": list(image_size), "image_fit": image_fit,
           "limits": limits.model_dump(mode="json"), **dict(config or {})}
    shadows = {r.meta.model_extra.get("shadows") if isinstance(r, Recording) else _meta_field(r, "shadows")
               for r in recordings}
    if len(shadows) == 1 and isinstance(next(iter(shadows)), bool):
        cfg["shadows"] = next(iter(shadows))  # (twin recordings: the render setting a twin gate must match)
    w = EpisodeWriter(out, limits.fps, cfg, fresh=fresh)
    rows: List[Dict[str, Any]] = []
    for ref in recordings:
        try:
            rec = ref if isinstance(ref, Recording) else Recording.open(ref)
        except (OSError, ValueError, KeyError) as e:
            rows.append({"name": Path(str(ref)).name, "ok": False, "warnings": [], "measures": {}, "window": None,
                         "problems": [{"check": "read", "why": f"{type(e).__name__}: {e}"[:300]}]})
            if progress is not None:
                progress(rows[-1])
            continue
        rep, arrays = examine(rec, profile, limits, image_size, image_fit)
        row = rep.as_dict()
        if arrays is not None:
            line = w.add(arrays, episode_meta(rec, rep, limits.fps))
            row["episode_index"] = line["episode_index"]
        rows.append(row)
        if progress is not None:
            progress(row)
    return {"dataset": str(out), "recordings": rows, **summary(rows, w.episodes)}


def _meta_field(folder: str | Path, key: str) -> Any:
    import json

    from roplay.factory.teleop.recording import META

    try:
        return json.loads((Path(folder) / META).read_text()).get(key)
    except (OSError, ValueError):
        return None


def summary(rows: Sequence[Mapping[str, Any]], episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Totals of an intake: how many recordings were accepted, how many of those the operator marked done, the
    layouts they cover, and the rejections counted by check."""
    rejected: Dict[str, int] = {}
    for r in rows:
        if not r["ok"]:
            for check in sorted({p["check"] for p in r["problems"]}):
                rejected[check] = rejected.get(check, 0) + 1
    good = [e for e in episodes if e.get("ok")]
    return {"given": len(rows), "accepted": len(episodes), "rejected": sum(not r["ok"] for r in rows),
            "rejected_by_check": rejected, "ok": len(good), "not_done": len(episodes) - len(good),
            "layouts": sorted({int(e["seed"]) for e in good}), "frames": sum(int(e["length"]) for e in episodes),
            "seconds": round(sum(float(e.get("duration_s", 0.0)) for e in good), 1),
            "warnings": sum(len(r["warnings"]) for r in rows)}


def ingest_folder(root: str | Path, out: str | Path, profile, limits: V.IntakeLimits, **kw: Any) -> Dict[str, Any]:
    """`ingest` on every recording found under `root` (recording.find_recordings)."""
    return ingest(find_recordings(root), out, profile, limits, **kw)
