"""The ball tracker's per-pair pixel work on the GPU (pp7, 12-16): StereoTracker's colour path with the decode and the
colour rule moved off the CPU.

Thor, 12-16 (pp7_common): the CPU path's 1920x1536 pair decode alone is p50 21.7 / p90 28.2 ms (29 ms CPU) and the
tracker's p90 31-37 ms at ~0.75 core; torchvision's nvJPEG decode of the pair is p50 2.3 / p90 3.4 ms at 1.3 ms CPU.
Per pair, on one high-priority CUDA stream (the GPU is shared with voice and Edge-LLM: small kernels, one wait):

1. both JPEGs decoded at once, full size (torchvision.io.decode_jpeg(list, device="cuda"); nvJPEG has no DCT-scaled
   decode), then 2x2-averaged to the CPU path's 1/scale grid (cv2's IMREAD_REDUCED_COLOR_2 is libjpeg's scaled IDCT:
   close to a box average, not equal: a few grey levels at edges; scripts/ball_replay_eval.py --gpu measures the
   effect on detections);
2. the colour rule (stereo._hue_mask_np, integer maths: the same thresholds) as one fused elementwise kernel when
   torch's jiterator (NVRTC) works, else plain torch ops: left view strict; right view strict, plus the looser
   tracked-ball rule inside the right window when there is a track (StereoTracker._locate_colour's masks);
3. the set pixels compacted (nonzero_static: no host sync) into one pinned buffer, copied back with a single
   blocking-event wait (the CPU sleeps instead of spinning while the GPU works).

The CPU then labels only those pixels (stereo.blobs_in_points: the same blobs as blobs_in_mask, bit for bit) and the
pairing / gates / track rules run unchanged. Selected by StereoTracker(gpu=None): on when CUDA is there, the colour
rule is "ball", detector None, lazy_right and not refine; ROPLAY_TRACK_GPU=0 forces the CPU path. A frame the GPU
can't do (a bad JPEG, an error) goes through the CPU path; GPU_MAX_ERRORS in a row turn the GPU path off.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from roplay.rally import stereo as S

ENV = "ROPLAY_TRACK_GPU"  # "0": the CPU path; unset / "1": the GPU path when CUDA is there
ENV_SPIN = "ROPLAY_TRACK_GPU_SPIN"  # "1": keep the driver's default (spinning) GPU waits (blocking_sync)
# set pixels copied back per pair. 154420 serve run (every 10th pair, CPU path): left strict p99 2.1k / max 5.8k, right
# strict p99 2.6k / max 7.1k, the right window's loose pixels are a part of the right view's ~7-13k: 4x the worst
# seen; a pair over it is copied back whole (counted in GpuColour.overflows)
MAX_POINTS = 1 << 15
GPU_MAX_ERRORS = 5
STRICT, NEAR = 1, 2  # the code bits: the strict rule (both views), the loose one (right window only)


def wanted() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "no", "off", "cpu")


def available() -> bool:
    try:
        import torch
        import torchvision.io  # noqa: F401

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 -- no torch / torchvision / CUDA: the CPU path
        return False


@dataclass
class ColourPoints:
    """One pair's set pixels (sorted raster indices in the 1/scale image of `shape`): left strict, right strict, right
    loose inside `near_roi` (None: no window asked)."""
    shape: Tuple[int, int]
    left: np.ndarray
    right: np.ndarray
    near: np.ndarray
    near_roi: Optional[Tuple[int, int, int, int]]


def _rule_src(name: str, val_min: int, sat_min: int, hue) -> str:
    """One rule of stereo._hue_mask_np as a C expression over int r, g, b."""
    return (f"bool {name} = (r > {val_min}) && (g <= r) && (gb >= 0) && (rb * 100 > {sat_min} * r) && "
            f"(gb * 100 >= {hue[0]} * rb) && (gb * 100 <= {hue[1]} * rb);")


CODE_SRC = ("template <typename T> T ball_code(T r_, T g_, T b_) {{ int r = r_, g = g_, b = b_; int rb = r - b, gb = g - b; "
            "{strict} {near} return T((strict ? {s} : 0) | (near ? {n} : 0)); }}").format(
    strict=_rule_src("strict", S.BALL_VAL_MIN, S.BALL_SAT_MIN, S.BALL_HUE),
    near=_rule_src("near", S.TRACK_VAL_MIN, S.TRACK_SAT_MIN, S.TRACK_HUE), s=STRICT, n=NEAR)


def _code_torch(r, g, b):
    """ball_code in plain torch ops (no NVRTC; also the reference the fused kernel is checked against)."""
    import torch

    rb, gb = r - b, g - b
    base = (g <= r) & (gb >= 0)

    def rule(val_min, sat_min, hue):
        return base & (r > val_min) & (rb * 100 > sat_min * r) & (gb * 100 >= hue[0] * rb) & (gb * 100 <= hue[1] * rb)

    return (rule(S.BALL_VAL_MIN, S.BALL_SAT_MIN, S.BALL_HUE).to(torch.int16) * STRICT
            | rule(S.TRACK_VAL_MIN, S.TRACK_SAT_MIN, S.TRACK_HUE).to(torch.int16) * NEAR)


CU_CTX_SCHED_BLOCKING_SYNC = 0x4  # cuda.h: a host thread waiting on the GPU sleeps on an OS primitive


def blocking_sync(device_index: int = 0) -> bool:
    """Make every host wait on this process's GPU context sleep instead of spin (the driver's primary-context flag;
    the default spins while there are fewer active contexts than cores, i.e. on the Thor: a waiting thread burns a
    core for as long as the GPU is busy -- under GPU contention, ms per pair). Covers the waits inside torchvision's
    nvJPEG decode too, which our own blocking event can't. Process-wide: the tracker runs in its own process
    (sense_procs.TrackerProc). False if the driver refused (then the default scheduling stays)."""
    import ctypes

    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError:
        try:
            cu = ctypes.CDLL("nvcuda.dll")
        except OSError:
            return False
    dev = ctypes.c_int()
    if cu.cuInit(0) != 0 or cu.cuDeviceGet(ctypes.byref(dev), device_index) != 0:
        return False
    return cu.cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_BLOCKING_SYNC) == 0


class GpuColour:
    """decode + 1/scale + colour codes + compaction for one stereo pair on the GPU (module doc)."""

    def __init__(self, scale: int = 2, device: str = "cuda", max_points: int = MAX_POINTS, priority: int = -1,
                 sleep_waits: Optional[bool] = None):
        import torch
        from torchvision.io import decode_jpeg

        if sleep_waits is None:
            sleep_waits = os.environ.get(ENV_SPIN, "0") != "1"
        self.sleep_waits = bool(sleep_waits) and torch.device(device).type == "cuda" and \
            blocking_sync(torch.device(device).index or 0)

        torch.set_num_threads(1)  # nothing of ours runs on torch's CPU pool: don't let it spin up cores
        self.torch, self._decode = torch, decode_jpeg
        self.scale, self.device, self.cap = scale, torch.device(device), max_points
        cuda = self.device.type == "cuda"
        # high priority: the GPU is shared with voice / Edge-LLM (their kernels yield to ours between blocks)
        self.stream = torch.cuda.Stream(self.device, priority=priority) if cuda else None
        self.done = torch.cuda.Event(blocking=True) if cuda else None  # synchronize() sleeps, doesn't spin
        self.host = torch.empty(max_points + 1, dtype=torch.int32, pin_memory=cuda)
        self._static = hasattr(torch, "nonzero_static")
        self.fused = False
        self._code = _code_torch
        if cuda:
            try:
                from torch.cuda import jiterator

                fn = jiterator._create_jit_fn(CODE_SRC)
                x = torch.randint(0, 256, (3, 4096), dtype=torch.int16, device=self.device)
                if torch.equal(fn(x[0], x[1], x[2]), _code_torch(x[0], x[1], x[2])):
                    self._code, self.fused = fn, True
            except Exception:  # noqa: BLE001 -- no NVRTC: plain ops (more launches, same codes)
                pass
        self.frames = self.overflows = self.errors = 0

    def warm(self, size: Tuple[int, int]) -> None:
        """First-use costs (nvJPEG handles and buffers at this (w, h), the allocator's blocks) paid now, not on the
        first served ball: two pairs of a synthetic JPEG of the camera's size."""
        from torchvision.io import encode_jpeg

        torch = self.torch
        w, h = int(size[0]), int(size[1])
        img = (torch.arange(3 * h * w, dtype=torch.int32).reshape(3, h, w) % 251).to(torch.uint8)
        j = bytes(encode_jpeg(img, quality=90).numpy())
        for roi in (None, lambda shape: (0, 0, min(64, shape[1]), min(64, shape[0]))):
            self.frame(j, j, roi)
        self.frames = 0

    def _codes(self, jpegs: Sequence[bytes], near_roi_fn):
        """Launch the pair's work on the stream; -> (shape, near_roi, n set pixels (device), encoded pixels (device))."""
        torch, s = self.torch, self.scale
        data = [torch.frombuffer(bytearray(j), dtype=torch.uint8) for j in jpegs]
        imgs = self._decode(data, device=self.device)
        H, W = imgs[0].shape[-2:]
        if any(im.shape != imgs[0].shape for im in imgs) or imgs[0].shape[0] != 3:
            raise ValueError(f"pair shapes {[tuple(im.shape) for im in imgs]}")
        h, w = H // s, W // s
        x = torch.stack(imgs)[:, :, :h * s, :w * s]
        if s > 1:  # box average to the 1/s grid, rounded (the CPU path's DCT-scaled decode)
            x = x.reshape(2, 3, h, s, w, s).sum(dim=(3, 5), dtype=torch.int16).add_(s * s // 2).div_(s * s, rounding_mode="floor")
        else:
            x = x.to(torch.int16)
        code = self._code(x[:, 0], x[:, 1], x[:, 2])  # (2, h, w)
        roi = near_roi_fn((h, w)) if near_roi_fn is not None else None
        keep = code & STRICT  # both views strict; the loose bit only in the right window
        if roi is not None:
            u0, v0, u1, v1 = roi
            keep[1, v0:v1, u0:u1] = code[1, v0:v1, u0:u1]
        flat = keep.view(-1)
        n = torch.count_nonzero(flat)
        if self._static:
            idx = torch.nonzero_static(flat, size=self.cap, fill_value=-1).squeeze(1)
        else:  # older torch: a host sync here (short: the work above is queued ahead of it)
            idx = torch.nonzero(flat).squeeze(1)[:self.cap]
        enc = torch.where(idx >= 0, idx * 4 + flat[idx.clamp_min(0)], -1).to(torch.int32)
        return (h, w), roi, n, enc

    def frame(self, left: bytes, right: bytes,
              near_roi_fn: Optional[Callable[[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]] = None) -> ColourPoints:
        torch = self.torch
        ctx = torch.cuda.stream(self.stream) if self.stream is not None else _Null()
        with ctx:
            shape, roi, n, enc = self._codes((left, right), near_roi_fn)
            out = self.host
            out[0:1].copy_(n.view(1).to(torch.int32), non_blocking=True)
            out[1:1 + len(enc)].copy_(enc, non_blocking=True)
            if self.done is not None:
                self.done.record(self.stream)
                self.done.synchronize()
            cnt = int(out[0])
            if cnt > self.cap:  # more set pixels than the buffer: this pair's whole list (one extra sync)
                self.overflows += 1
                _, _, _, enc = self._codes_all(left, right, near_roi_fn)
                e = enc.cpu().numpy()
            else:
                e = out[1:1 + cnt].numpy().copy()
        self.frames += 1
        hw = shape[0] * shape[1]
        flat, bits = e >> 2, e & 3
        right = flat >= hw
        return ColourPoints(shape=shape, left=flat[~right].astype(np.int64),
                            right=(flat[right & (bits & STRICT > 0)] - hw).astype(np.int64),
                            near=(flat[right & (bits & NEAR > 0)] - hw).astype(np.int64), near_roi=roi)

    def _codes_all(self, left, right, near_roi_fn):
        cap, static = self.cap, self._static
        self.cap, self._static = 1 << 62, False
        try:
            return self._codes((left, right), near_roi_fn)
        finally:
            self.cap, self._static = cap, static

    def memory_mb(self) -> dict:
        t = self.torch
        if self.device.type != "cuda":
            return {}
        return {"allocated": round(t.cuda.memory_allocated(self.device) / 2 ** 20, 1),
                "reserved": round(t.cuda.memory_reserved(self.device) / 2 ** 20, 1),
                "peak": round(t.cuda.max_memory_allocated(self.device) / 2 ** 20, 1)}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class CpuPoints:
    """GpuColour's output from the CPU path's own pixels (cv2 decode at 1/scale + stereo's colour rules): the reference
    that isolates the GPU path's two halves -- StereoTracker(gpu=CpuPoints(scale)) must give the CPU path's sightings
    exactly (the labelling and track logic), so any GPU difference is the decode (tests, ball_replay_eval --path points)."""

    fused, sleep_waits, overflows, errors = False, False, 0, 0

    def __init__(self, scale: int = 2):
        self.scale, self.frames = scale, 0

    def frame(self, left, right, near_roi_fn=None) -> ColourPoints:
        L, R = S.decode(left, self.scale), S.decode(right, self.scale)
        h, w = L.shape[:2]
        roi = near_roi_fn((h, w)) if near_roi_fn is not None else None
        near = np.zeros(0, np.int64)
        if roi is not None:
            u0, v0, u1, v1 = roi
            m = np.zeros((h, w), bool)
            m[v0:v1, u0:u1] = S.orange_mask_near(R[v0:v1, u0:u1])
            near = np.flatnonzero(m)
        self.frames += 1
        return ColourPoints((h, w), np.flatnonzero(S.orange_mask(L)), np.flatnonzero(S.orange_mask(R)), near, roi)

    def memory_mb(self) -> dict:
        return {}


def make(scale: int, force=None, warm_size: Optional[Tuple[int, int]] = None):
    """The GPU colour pass, or None (CPU path): force True / False, or None = ROPLAY_TRACK_GPU and CUDA decide; an
    object with GpuColour's frame() is used as it is (CpuPoints). warm_size: the camera's (w, h), warmed up now."""
    if force is not None and not isinstance(force, bool):
        return force
    if force is False or (force is None and not wanted()):
        return None
    if not available():
        if force:
            raise RuntimeError("StereoTracker(gpu=True): no CUDA torch / torchvision")
        return None
    g = GpuColour(scale)
    if warm_size is not None:
        g.warm(warm_size)
    return g
