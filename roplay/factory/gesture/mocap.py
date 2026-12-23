"""Mocap as a pose source: Acclaim ASF/AMC (the CMU Graphics Lab Motion Capture Database's own format).

An .asf is the skeleton (bones: direction, length, a local axis, which rotations move), an .amc one motion on it
(per frame: the root's position and rotation, each bone's joint angles). Forward kinematics here gives every
bone's end in metres, z up, and from them the keypoints of roplay.factory.gesture.track:

    shoulders / elbows / wrists   the ends of the clavicle / humerus / wrist bones
    hips / knees / ankles         the ends of the hipjoint / femur / tibia bones
    index and pinky knuckles      the end of the hand bone, set to either side of it toward / away from the thumb bone
    nose and ears                 set on the head bone's own axes at its middle

The hand and head points are *constructed* from a bone's orientation (mocap has the orientation, a pose model has
the points): they carry the hand's direction, the palm's side and the head's turn, not finger or face shape.

The CMU database (mocap.cs.cmu.edu) says of its data: "This dataset of motions is free for all uses" and "The
motion capture data may be copied, modified, or redistributed without permission" (CMU_LICENCE; read 2026-12-09).
An AMC holds no frame rate: CMU captured at 120 Hz and its index lists some subjects at 60, so the rate is the
caller's to give (`fps`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from roplay.factory.gesture.track import PoseTrack, file_stamp

CMU_LICENCE = ("CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu): \"free for all uses\"; \"may be copied, "
               "modified, or redistributed without permission\"")
CMU_FPS = 120.0  # the lab's capture rate (its index lists the rate per subject; some are 60)
INCH_M = 0.0254  # ASF lengths are inches divided by the file's `length` unit (CMU FAQ: x (1 / 0.45) x 2.54 / 100)
# metres from the head bone's middle to the constructed nose / ears, and from the hand bone's end to the constructed
# knuckles. They set directions only (the head's facing, the palm's side): any positive size gives the same angles
HEAD_NOSE_M, HEAD_EAR_M, KNUCKLE_M = 0.09, 0.075, 0.04
# the skeleton's rest pose in the file's own axes: y up, facing +z, its left along +x (CMU's convention)
FILE_UP, FILE_FWD, FILE_LEFT = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
# keypoint -> the bone whose END it is (per side: "l" / "r" prefixed)
# (CMU's "radius" bone is the forearm up to where it twists and "wrist" the rest of it: the wrist joint is the END of
# the "wrist" bone, where the hand bone starts)
END_OF = {"hip": "hipjoint", "knee": "femur", "ank": "tibia", "sho": "clavicle", "elb": "humerus", "wri": "wrist"}
HAND_BONE, THUMB_BONE, HEAD_BONE = "hand", "thumb", "head"


@dataclass
class Bone:
    name: str
    direction: np.ndarray  # unit, in the file's axes at the rest pose
    length: float
    axis: np.ndarray  # degrees, the bone's local frame (rotations about x, then y, then z)
    dof: Tuple[str, ...] = ()
    parent: Optional[str] = None


@dataclass
class Skeleton:
    bones: Dict[str, Bone]
    order: List[str]  # parents before children
    root_order: Tuple[str, ...]  # the root's channels in an AMC line (TX TY TZ RX RY RZ)
    length_unit: float = 1.0
    degrees: bool = True
    children: Dict[str, List[str]] = field(default_factory=dict)


def _rot(angles_xyz, degrees: bool = True):
    """Rotations about x, then y, then z (fixed axes), from (..., 3) angles: a scipy Rotation."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", np.asarray(angles_xyz, float), degrees=degrees)


def parse_asf(path: str | Path) -> Skeleton:
    lines = [ln.strip() for ln in Path(path).read_text(errors="replace").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    bones: Dict[str, Bone] = {}
    section, cur, _in_limits = "", None, False
    length_unit, degrees = 1.0, True
    root_order: Tuple[str, ...] = ("TX", "TY", "TZ", "RX", "RY", "RZ")
    hierarchy: Dict[str, List[str]] = {}
    for ln in lines:
        if ln.startswith(":"):
            section, cur = ln[1:].split()[0].lower(), None
            continue
        w = ln.split()
        if section == "units":
            if w[0] == "length":
                length_unit = float(w[1])
            elif w[0] == "angle":
                degrees = w[1].lower().startswith("deg")
        elif section == "root":
            if w[0] == "order":
                root_order = tuple(x.upper() for x in w[1:])
        elif section == "bonedata":
            if w[0] == "begin":
                cur, _in_limits = {"dof": ()}, False
            elif w[0] == "end" and cur is not None:
                bones[cur["name"]] = Bone(cur["name"], np.asarray(cur["direction"], float), float(cur["length"]),
                                          np.asarray(cur["axis"], float), tuple(cur["dof"]))
                cur = None
            elif cur is not None:
                if w[0] == "name":
                    cur["name"] = w[1]
                elif w[0] == "direction":
                    cur["direction"] = [float(x) for x in w[1:4]]
                elif w[0] == "length":
                    cur["length"] = w[1]
                elif w[0] == "axis":
                    cur["axis"] = [float(x) for x in w[1:4]]
                    if len(w) > 4 and w[4].upper() != "XYZ":
                        raise ValueError(f"{path}: bone {cur.get('name')}: axis order {w[4]} (only XYZ is read)")
                elif w[0] == "dof":
                    cur["dof"] = tuple(x.lower() for x in w[1:])
        elif section == "hierarchy":
            if w[0] not in ("begin", "end"):
                hierarchy[w[0]] = w[1:]
    order: List[str] = []
    stack = list(reversed(hierarchy.get("root", [])))
    for c in hierarchy.get("root", []):
        bones[c].parent = None
    while stack:
        b = stack.pop()
        order.append(b)
        for c in reversed(hierarchy.get(b, [])):
            bones[c].parent = b
            stack.append(c)
    if not order:
        raise ValueError(f"{path}: no bone hierarchy")
    return Skeleton(bones, order, root_order, length_unit, degrees, hierarchy)


def parse_amc(path: str | Path, skel: Skeleton) -> Dict[str, np.ndarray]:
    """bone (and "root") -> (T, channels) as written."""
    out: Dict[str, List[List[float]]] = {}
    known = set(skel.bones) | {"root"}
    for ln in Path(path).read_text(errors="replace").splitlines():
        w = ln.split()
        if not w or w[0] not in known:
            continue  # comments, the :FLAGS and the frame numbers
        out.setdefault(w[0], []).append([float(x) for x in w[1:]])
    n = {len(v) for v in out.values()}
    if not out or len(n) != 1:
        raise ValueError(f"{path}: {'no frames' if not out else f'bones with different frame counts {sorted(n)}'}")
    return {k: np.asarray(v, float) for k, v in out.items()}


def forward(skel: Skeleton, motion: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Every bone's end ((T, 3), the file's axes and units) and its rotation from the rest pose (scipy Rotations
    of length T): `ends["root"]` is the root's position."""
    root = motion["root"]
    T = len(root)
    ch = {c: root[:, i] for i, c in enumerate(skel.root_order)}
    ends = {"root": np.stack([ch["TX"], ch["TY"], ch["TZ"]], 1)}
    rots = {"root": _rot(np.stack([ch["RX"], ch["RY"], ch["RZ"]], 1), skel.degrees)}
    for name in skel.order:
        b = skel.bones[name]
        parent = b.parent or "root"
        ang = np.zeros((T, 3))
        if name in motion:
            for i, d in enumerate(b.dof):
                if d in ("rx", "ry", "rz"):
                    ang[:, "xyz".index(d[1])] = motion[name][:, i]
        C = _rot(b.axis, True)
        local = C * _rot(ang, skel.degrees) * C.inv()
        rots[name] = rots[parent] * local
        ends[name] = ends[parent] + rots[name].apply(b.direction) * b.length
    return ends, rots


def _z_up(v: np.ndarray) -> np.ndarray:
    """The file's axes (y up, facing +z, left +x) -> x forward, y left, z up."""
    v = np.asarray(v, float)
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def keypoints(skel: Skeleton, motion: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The track keypoints (module doc), metres, z up."""
    ends, rots = forward(skel, motion)
    k = INCH_M / skel.length_unit
    out: Dict[str, np.ndarray] = {}
    for s in ("l", "r"):
        for key, bone in END_OF.items():
            if s + bone in ends:
                out[f"{s}_{key}"] = _z_up(ends[s + bone]) * k
        hand, thumb = s + HAND_BONE, s + THUMB_BONE
        if hand in ends and thumb in rots:
            d = rots[hand].apply(skel.bones[hand].direction)
            t = rots[thumb].apply(skel.bones[thumb].direction)
            side = t - np.sum(t * d, 1, keepdims=True) * d  # toward the thumb, across the hand
            norm = np.linalg.norm(side, axis=1, keepdims=True)
            side = np.where(norm > 1e-6, side / np.maximum(norm, 1e-6), np.nan)
            mid = _z_up(ends[hand]) * k
            out[f"{s}_index"] = mid + _z_up(side) * KNUCKLE_M
            out[f"{s}_pinky"] = mid - _z_up(side) * KNUCKLE_M
    if HEAD_BONE in ends:
        b = skel.bones[HEAD_BONE]
        base = ends[b.parent or "root"]
        centre = _z_up(0.5 * (base + ends[HEAD_BONE])) * k
        R = rots[HEAD_BONE]
        out["nose"] = centre + _z_up(R.apply(FILE_FWD)) * HEAD_NOSE_M
        out["l_ear"] = centre + _z_up(R.apply(FILE_LEFT)) * HEAD_EAR_M
        out["r_ear"] = centre - _z_up(R.apply(FILE_LEFT)) * HEAD_EAR_M
    return out


class AsfAmcSource:
    """One ASF/AMC motion as a pose track (module doc)."""

    def __init__(self, asf: str | Path, amc: str | Path, fps: float = CMU_FPS, licence: Optional[str] = None,
                 label: Optional[str] = None):
        self.asf, self.amc = Path(asf).expanduser(), Path(amc).expanduser()
        self.fps, self.licence, self.label = float(fps), licence or CMU_LICENCE, label

    def read(self) -> PoseTrack:
        skel = parse_asf(self.asf)
        motion = parse_amc(self.amc, skel)
        what = f"mocap {self.amc.stem}" + (f", {self.label}" if self.label else "")
        return PoseTrack(self.fps, keypoints(skel, motion), what, self.licence,
                         {"kind": "asf_amc", "asf": self.asf.name, "amc": self.amc.name,
                          "depth": "measured (optical mocap)", "fingers": False})

    def describe(self) -> Dict[str, Any]:
        return {"kind": "asf_amc", "asf": file_stamp(self.asf), "amc": file_stamp(self.amc), "fps": self.fps}
