"""Console v3's compact encodings: what the Thor sends so the laptop can draw everything itself.

Two containers, both plain zlib (deflate) so a browser inflates them with its own DecompressionStream:

RZ16 -- a 16-bit depth image (Z16, mm), lossless:
    b"RZ16" <u8 version=1> <u8 filter> <u16 w> <u16 h> <u32 raw bytes> + zlib(payload)
    filter 0: the image's bytes as they are; 1: byte planes (every low byte, then every high byte). On real
    head depth, planes + zlib level 1 is 2.3-3.2x smaller than raw at the same speed as raw zlib (measured on the
    Mac over items_1130: 320x200 128 KB -> ~53 KB in 1.2 ms; 640x400 500 KB -> ~158 KB in 3.9 ms).

RL8 -- an 8-bit label image (0 = nothing, k = the k-th object of the legend):
    b"RL8\\0" <u8 version=1> <u8 0> <u16 w> <u16 h> <u32 raw bytes> + zlib(labels)
    One byte a pixel, each pixel the object whose mask has it (the smallest object wins where masks overlap:
    an item on top of the bin stays the item). A 640x400 look's masks: ~3-8 KB.

No maths beyond a copy and zlib: the unprojection, the colouring and every drawing happen on the laptop.
"""

from __future__ import annotations

import re
import struct
import zlib
from typing import Dict, List, Tuple

import numpy as np

HDR = struct.Struct("<4sBBHHI")
RZ16, RL8 = b"RZ16", b"RL8\0"


def rz16(depth: np.ndarray, level: int = 1, planes: bool = True) -> bytes:
    """A Z16 image (H x W, uint16 mm) as an RZ16 container."""
    d = np.ascontiguousarray(depth, dtype="<u2")
    h, w = d.shape
    raw = d.view(np.uint8).reshape(-1, 2).T.tobytes() if planes else d.tobytes()
    return HDR.pack(RZ16, 1, 1 if planes else 0, w, h, len(raw)) + zlib.compress(raw, level)


def unrz16(buf: bytes) -> np.ndarray:
    magic, ver, filt, w, h, n = HDR.unpack_from(buf)
    if magic != RZ16 or ver != 1:
        raise ValueError("not an RZ16 container")
    raw = zlib.decompress(buf[HDR.size:])
    if len(raw) != n or n != w * h * 2:
        raise ValueError("RZ16: wrong size")
    a = np.frombuffer(raw, np.uint8)
    if filt == 1:
        a = a.reshape(2, -1).T.copy()
    return a.view("<u2").reshape(h, w)


def rl8(labels: np.ndarray, level: int = 6) -> bytes:
    lab = np.ascontiguousarray(labels, dtype=np.uint8)
    h, w = lab.shape
    return HDR.pack(RL8, 1, 0, w, h, w * h) + zlib.compress(lab.tobytes(), level)


def unrl8(buf: bytes) -> np.ndarray:
    magic, ver, _, w, h, n = HDR.unpack_from(buf)
    if magic != RL8 or ver != 1:
        raise ValueError("not an RL8 container")
    raw = zlib.decompress(buf[HDR.size:])
    if len(raw) != n or n != w * h:
        raise ValueError("RL8: wrong size")
    return np.frombuffer(raw, np.uint8).reshape(h, w)


def _oid_key(k: str) -> Tuple[int, str]:
    m = re.sub(r"\D", "", k)
    return (int(m) if m else 1 << 30, k)


def label_image(masks: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """Per-object bool masks -> (uint8 label image, legend [{i, oid, px}]): label i is legend entry i (1-based).
    Larger masks are painted first so a smaller one on top of them (an item in the bin) keeps its pixels.
    At most 255 objects (more are left out of the image, listed with i = 0)."""
    if not masks:
        return np.zeros((1, 1), np.uint8), []
    shape = next(iter(masks.values())).shape
    lab = np.zeros(shape, np.uint8)
    names = sorted(masks, key=_oid_key)
    legend = [{"i": k + 1 if k < 255 else 0, "oid": n, "px": int(masks[n].sum())} for k, n in enumerate(names)]
    for e in sorted(legend, key=lambda e: -int(e["px"])):
        if e["i"]:
            lab[masks[str(e["oid"])]] = int(e["i"])
    return lab, legend


def masks_from_npz(path: str) -> Dict[str, np.ndarray]:
    """masks.npz (eyes/record.py: each object's mask np.packbits'd, `_shape` the image size)."""
    z = np.load(path)
    shape = tuple(int(v) for v in z["_shape"])
    n = shape[0] * shape[1]
    return {k: np.unpackbits(z[k])[:n].reshape(shape).astype(bool) for k in z.files if not k.startswith("_")}
