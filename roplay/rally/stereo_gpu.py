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
MOV = 4  # (pp-detect3, d2) the left view's loose pixels that moved (stereo.StereoTracker._loose_moving's rule)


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
    loose inside `near_roi` (None: no window asked). With the detect2 pass (pp-detect3, GpuColour(d2=True)): `near` is
    the right view's loose pixels over the whole view (the search's epipolar bands take them too), `loose` the left
    view's loose pixels whose green level changed by >= stereo.LOOSE_DIFF since the frame before (None: no frame
    before), `n_loose` how many there were (over stereo.LOOSE_MAX_PX: none copied back -- no motion cue)."""
    shape: Tuple[int, int]
    left: np.ndarray
    right: np.ndarray
    near: np.ndarray
    near_roi: Optional[Tuple[int, int, int, int]]
    loose: Optional[np.ndarray] = None
    n_loose: int = 0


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
                 sleep_waits: Optional[bool] = None, d2: bool = False, verifier=None):
        """d2 (pp-detect3): the detect2 search's extra pixels too (ColourPoints.loose / the right view's whole loose
        mask) and the decoded left views kept on the GPU (this pair's and the one before) for `verify` -- the learned
        candidate check (roplay.rally.ball_verify; `verifier`: its BallVerifier, whose weights run here in torch)."""
        import torch
        from torchvision.io import decode_jpeg

        self.d2 = bool(d2)
        self.shift = 3 if self.d2 else 2  # bits per set pixel's code in the copied-back list
        self._prev_left = None  # (3, h, w) int16 on the device: the frame before's decoded left view
        self._cur_left = None
        self._verify_prev = None
        self.tv = TorchVerifier(verifier, device) if verifier is not None else None
        self.verify_ms: list = []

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
        self.host = torch.empty(max_points + 2, dtype=torch.int32, pin_memory=cuda)  # header (1, d2: 2) + the codes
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
        if self.tv is not None:  # (the verifier's kernels and buffers too, at a few batch sizes)
            for k in (1, 3, 12):
                self.verify([S.Blob(100.0 + 10 * i, 100.0, 4.0, 1.0) for i in range(k)], self.scale)
            self.verify_ms = []
        self._prev_left = self._cur_left = self._verify_prev = None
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
        n_mov = None
        if self.d2:
            # the right view's loose bit everywhere (the search's bands use it); the left view's loose pixels whose
            # green level moved since the frame before (MOV); the decoded left kept for verify
            keep = code.clone()
            keep[0] &= STRICT
            prev = self._prev_left
            if prev is not None and prev.shape == x[0].shape:
                mov = ((code[0] & NEAR) > 0) & ((x[0, 1] - prev[1]).abs() >= S.LOOSE_DIFF)
                n_mov = torch.count_nonzero(mov)
                keep[0] |= mov.to(keep.dtype) * MOV
            self._verify_prev, self._cur_left = prev, x[0]
            self._prev_left = x[0]
        else:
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
        enc = torch.where(idx >= 0, idx * (1 << self.shift) + flat[idx.clamp_min(0)], -1).to(torch.int32)
        self._n_mov = n_mov
        return (h, w), roi, n, enc

    def verify(self, blobs, scale: int) -> np.ndarray:
        """P(ball) per candidate (stereo.Blob, full-res px) of this pair's left view: the learned check
        (ball_verify.BallVerifier's net) on windows of this pair's and the frame before's decoded left views, batched,
        on the GPU (one copy back)."""
        if not blobs:
            return np.zeros(0)
        import time

        t0 = time.perf_counter()
        torch = self.torch
        ctx = torch.cuda.stream(self.stream) if self.stream is not None else _Null()
        with ctx:
            cur = self._cur_left
            prev = self._verify_prev if self._verify_prev is not None and self._verify_prev.shape == cur.shape else cur
            uv = np.array([(b.u, b.v) for b in blobs], float)
            p = self.tv.scores(cur, prev, uv, scale)
        self.verify_ms.append((time.perf_counter() - t0) * 1e3)
        return p

    def frame(self, left: bytes, right: bytes,
              near_roi_fn: Optional[Callable[[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]] = None) -> ColourPoints:
        torch = self.torch
        ctx = torch.cuda.stream(self.stream) if self.stream is not None else _Null()
        with ctx:
            shape, roi, n, enc = self._codes((left, right), near_roi_fn)
            out = self.host
            o = 2 if self.d2 else 1  # header: the count (+ the moved loose pixels' count)
            out[0:1].copy_(n.view(1).to(torch.int32), non_blocking=True)
            if self.d2:
                out[1:2].copy_((self._n_mov if self._n_mov is not None else torch.zeros((), dtype=torch.int64,
                                device=self.device) - 1).view(1).to(torch.int32), non_blocking=True)
            out[o:o + len(enc)].copy_(enc, non_blocking=True)
            if self.done is not None:
                self.done.record(self.stream)
                self.done.synchronize()
            cnt = int(out[0])
            n_mov = int(out[1]) if self.d2 else -1
            if cnt > self.cap:  # more set pixels than the buffer: this pair's whole list (one extra sync)
                self.overflows += 1
                e = self._all_codes(left, right, near_roi_fn)
            else:
                e = out[o:o + cnt].numpy().copy()
        self.frames += 1
        hw = shape[0] * shape[1]
        flat, bits = e >> self.shift, e & ((1 << self.shift) - 1)
        right = flat >= hw
        pts = ColourPoints(shape=shape, left=flat[~right & (bits & STRICT > 0)].astype(np.int64),
                           right=(flat[right & (bits & STRICT > 0)] - hw).astype(np.int64),
                           near=(flat[right & (bits & NEAR > 0)] - hw).astype(np.int64), near_roi=roi)
        if self.d2 and n_mov >= 0:
            pts.n_loose = n_mov
            pts.loose = flat[~right & (bits & MOV > 0)].astype(np.int64) if n_mov <= S.LOOSE_MAX_PX else np.zeros(0, np.int64)
        return pts

    def _all_codes(self, left, right, near_roi_fn) -> np.ndarray:
        """An overflowing pair's whole list. d2: the codes again from the kept frames (the decoded left views must not
        advance twice)."""
        if not self.d2:
            _, _, _, enc = self._codes_all(left, right, near_roi_fn)
            return enc.cpu().numpy()
        keep_prev, keep_vp, keep_cur = self._prev_left, self._verify_prev, self._cur_left
        self._prev_left = keep_vp
        try:
            _, _, _, enc = self._codes_all(left, right, near_roi_fn)
            return enc.cpu().numpy()
        finally:
            self._prev_left, self._verify_prev, self._cur_left = keep_prev, keep_vp, keep_cur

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


class TorchVerifier:
    """ball_verify.BallVerifier's net (its .npz weights, BatchNorm folded) in torch on the device: every candidate's
    window cut from the decoded frames already on the GPU (no copy of the frame to the host), one batched forward, one
    copy back. Same windows and maths as BallVerifier.forward (tests/test_rally_stereo_gpu.py checks the two on the
    CPU device)."""

    def __init__(self, verifier, device):
        import torch

        from roplay.rally.ball_verify import _conv_names

        self.torch, self.device = torch, torch.device(device)
        self.size, self.arch, self.thresh = verifier.size, verifier.arch, verifier.thresh
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.device)  # noqa: E731
        self.convs = [(t(verifier.w[f"{n}.w"]), t(verifier.w[f"{n}.b"]), pool) for n, pool in _conv_names(self.arch)]
        self.fc = [t(verifier.w[k]) for k in ("head.1.weight", "head.1.bias", "head.3.weight", "head.3.bias")]
        self.off = torch.arange(self.size, device=self.device) - self.size // 2

    def patches(self, cur, prev, uv_full: np.ndarray, scale: int):
        """(N, 6, P, P) float in [0, 1]: ball_verify.patches' windows (edge-clamped) from (3, h, w) int16 frames."""
        torch = self.torch
        h, w = cur.shape[-2:]
        c = np.rint((uv_full + 0.5) / scale - 0.5).astype(np.int64)  # (N, 2) decoded px (u, v)
        cu = torch.as_tensor(c[:, 0], device=self.device)
        cv = torch.as_tensor(c[:, 1], device=self.device)
        xs = (cu[:, None] + self.off[None]).clamp_(0, w - 1)  # (N, P)
        ys = (cv[:, None] + self.off[None]).clamp_(0, h - 1)
        both = torch.stack([cur, prev])  # (2, 3, h, w)
        p = both[:, :, ys[:, :, None], xs[:, None, :]]  # (2, 3, N, P, P)
        return p.permute(2, 0, 1, 3, 4).reshape(len(c), 6, self.size, self.size).float().div_(255.0)

    def forward(self, x):
        F = self.torch.nn.functional
        cur, prev = x[:, :3], x[:, 3:]
        y = self.torch.cat([cur - 0.5, prev - 0.5, (cur - prev) * 2.0], 1)
        for w, b, pool in self.convs:
            if pool:
                y = F.max_pool2d(y, 2)
            y = F.relu(F.conv2d(y, w, b, padding=1))
        y = y.mean(dim=(2, 3))
        y = F.relu(y @ self.fc[0].T + self.fc[1])
        return (y @ self.fc[2].T + self.fc[3])[:, 0]

    def scores(self, cur, prev, uv_full: np.ndarray, scale: int) -> np.ndarray:
        with self.torch.no_grad():
            return self.torch.sigmoid(self.forward(self.patches(cur, prev, uv_full, scale))).cpu().numpy().astype(float)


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

    def __init__(self, scale: int = 2, d2: bool = False, verifier=None):
        self.scale, self.frames = scale, 0
        self.d2, self.verifier = bool(d2), verifier
        self._prev = self._cur = self._vprev = None
        self.verify_ms: list = []

    def frame(self, left, right, near_roi_fn=None) -> ColourPoints:
        L, R = S.decode(left, self.scale), S.decode(right, self.scale)
        h, w = L.shape[:2]
        roi = near_roi_fn((h, w)) if near_roi_fn is not None else None
        near = np.zeros(0, np.int64)
        self.frames += 1
        if self.d2:  # GpuColour(d2=True)'s lists (ColourPoints doc)
            L = np.ascontiguousarray(L)
            prev = self._prev if self._prev is not None and self._prev.shape == L.shape else None
            strict, mov = S.masks_strict_loose(L, prev, S.LOOSE_DIFF)
            self._vprev, self._cur, self._prev = self._prev, L, L
            pts = ColourPoints((h, w), np.flatnonzero(strict), np.flatnonzero(S.orange_mask(R)),
                               np.flatnonzero(S.orange_mask_near(R)), roi)
            if prev is not None:
                fl = np.flatnonzero(mov)
                pts.n_loose = len(fl)
                pts.loose = fl if len(fl) <= S.LOOSE_MAX_PX else np.zeros(0, np.int64)
            return pts
        if roi is not None:
            u0, v0, u1, v1 = roi
            m = np.zeros((h, w), bool)
            m[v0:v1, u0:u1] = S.orange_mask_near(R[v0:v1, u0:u1])
            near = np.flatnonzero(m)
        return ColourPoints((h, w), np.flatnonzero(S.orange_mask(L)), np.flatnonzero(S.orange_mask(R)), near, roi)

    def verify(self, blobs, scale: int) -> np.ndarray:
        """GpuColour.verify on the CPU: the BallVerifier on this pair's and the frame before's decoded left views."""
        return self.verifier.scores(self._cur, self._vprev, blobs, scale)

    def memory_mb(self) -> dict:
        return {}


def make(scale: int, force=None, warm_size: Optional[Tuple[int, int]] = None, d2: bool = False, verifier=None):
    """The GPU colour pass, or None (CPU path): force True / False, or None = ROPLAY_TRACK_GPU and CUDA decide; an
    object with GpuColour's frame() is used as it is (CpuPoints). warm_size: the camera's (w, h), warmed up now.
    d2 / verifier (pp-detect3): the detect2 pass (GpuColour's doc)."""
    if force is not None and not isinstance(force, bool):
        return force
    if force is False or (force is None and not wanted()):
        return None
    if not available():
        if force:
            raise RuntimeError("StereoTracker(gpu=True): no CUDA torch / torchvision")
        return None
    g = GpuColour(scale, d2=d2, verifier=verifier)
    if warm_size is not None:
        g.warm(warm_size)
    return g
