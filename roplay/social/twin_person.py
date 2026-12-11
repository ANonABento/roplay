"""A synthetic person in the twin: CMU mocap clips (walk, wave, bow) played one after the other on a capsule body
that stands across the table from the robot, so the head camera sees someone and the watcher runs on the twin's
own images (the loop is closed: nobody hands the watcher keypoints).

The body is roplay.rally.human's capsule body (`body_segments`, COCO keypoints in, one capsule per bone), built
as visual-only mocap bodies (no contact: the person is never in the robot's physics), plus a face (two eyes, a
nose, a mouth) so a face-led person detector has something to find. The clips come in through the gesture route's
own mocap reader (roplay.factory.gesture.mocap: ASF/AMC forward kinematics, metres, z up).

Placement: each clip is turned about z so the person faces `face_yaw` at the clip's first frame and moved so the
hip centre is on the spot. A walk is turned so its direction of travel is the facing and moved so it ENDS on the
spot. Between two clips the pose is cross-faded over BLEND_S (the feet may slide: a twin prop, not a person model).

CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu): "free for all uses" (roplay.factory.gesture.mocap).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally.human import J, JOINTS, _quat_z_to, body_segments

CMU_DIR = Path(os.environ.get("ROPLAY_GESTURE_DATA", Path.home() / "roplay_data" / "gestures")) / "cmu"
BLEND_S = 0.6  # s: cross-fade between two clips
PREFIX = "person_"
PARK = (30.0, -30.0, -5.0)  # where an unused body waits (far outside the venue, under the floor)
# colours of the capsule body (skin, shirt, trousers) and of the face's features
SKIN, SHIRT, TROUSERS, FEATURE = (0.80, 0.62, 0.50), (0.15, 0.45, 0.30), (0.12, 0.12, 0.16), (0.08, 0.06, 0.05)
# the face, from the head sphere's centre along (forward, left, up), metres, and each feature's radius
FACE = {"eye_l": ((0.085, 0.035, 0.025), 0.014), "eye_r": ((0.085, -0.035, 0.025), 0.014),
        "nose": ((0.098, 0.0, -0.005), 0.016), "mouth": ((0.085, 0.0, -0.045), 0.012)}
HEAD_R = 0.1  # body_segments' head sphere radius


@dataclass(frozen=True)
class ClipRef:
    """One CMU trial: subject's skeleton, trial, capture rate, an optional cut (s)."""
    subject: str
    trial: str
    fps: float = 120.0
    start_s: float = 0.0
    end_s: Optional[float] = None
    label: str = ""


# the trials used (labels: the database's own trial names; the walk was found by its root travel: 3.6 m in 3.7 s)
CLIPS: Dict[str, ClipRef] = {
    "walk": ClipRef("138", "138_11", label="CMU 138_11 (subject 138), a straight walk"),
    "wave": ClipRef("111", "111_37", label="CMU 111_37, Wave"),
    "bow": ClipRef("111", "111_02", label="CMU 111_02, Bow"),
}


def load_clip(ref: ClipRef, directory: Path = CMU_DIR) -> Tuple[np.ndarray, float]:
    """(frames (T, len(JOINTS), 3) metres z up in roplay.rally.human's joint order, fps). The middle knuckle (not in
    the mocap keypoints) is put between the index and the pinky; the eyes stay NaN (the face is drawn separately)."""
    from roplay.factory.gesture.mocap import AsfAmcSource

    tr = AsfAmcSource(directory / f"{ref.subject}.asf", directory / f"{ref.trial}.amc", fps=ref.fps).read()
    T = len(tr)
    out = np.full((T, len(JOINTS), 3), np.nan)
    for name, v in tr.joints.items():
        if name in J:
            out[:, J[name]] = v
    for s in ("l", "r"):
        if f"{s}_index" in tr.joints and f"{s}_pinky" in tr.joints:
            out[:, J[f"{s}_middle"]] = 0.5 * (tr.joints[f"{s}_index"] + tr.joints[f"{s}_pinky"])
    a = int(round(ref.start_s * ref.fps))
    b = T if ref.end_s is None else int(round(ref.end_s * ref.fps))
    return out[a:b], ref.fps


def _hip_centre(frame: np.ndarray) -> np.ndarray:
    return 0.5 * (frame[J["l_hip"]] + frame[J["r_hip"]])


def facing_yaw(frame: np.ndarray) -> float:
    """The yaw the person faces (z up): forward is the hips' left-to-right line turned a quarter to the left."""
    left = frame[J["l_hip"]] - frame[J["r_hip"]] + frame[J["l_sho"]] - frame[J["r_sho"]]
    return float(np.arctan2(-left[0], left[1]))


def _turn(frames: np.ndarray, yaw: float, about: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (frames - about) @ R.T + about


def place(frames: np.ndarray, spot: Tuple[float, float], face_yaw: float, walk: bool = False) -> np.ndarray:
    """The clip turned and moved into the world (module doc); feet on the floor (z = 0 at the lowest ankle, less
    a sole's thickness)."""
    first = frames[0]
    if walk:
        d = _hip_centre(frames[-1]) - _hip_centre(frames[0])
        yaw_now = float(np.arctan2(d[1], d[0]))
    else:
        yaw_now = facing_yaw(first)
    out = _turn(frames, face_yaw - yaw_now, _hip_centre(first))
    anchor = _hip_centre(out[-1] if walk else out[0])
    out[..., 0] += spot[0] - anchor[0]
    out[..., 1] += spot[1] - anchor[1]
    ank = np.nanmin(out[:, [J["l_ank"], J["r_ank"]], 2])
    out[..., 2] += SOLE_M - ank
    return out


SOLE_M = 0.06  # m: the ankle point's height over the floor when standing


@dataclass
class Segment:
    name: str
    t0: float  # scene time the clip starts
    frames: np.ndarray  # placed (T, J, 3)
    fps: float

    @property
    def t1(self) -> float:
        return self.t0 + (len(self.frames) - 1) / self.fps

    def at(self, t: float) -> np.ndarray:
        x = float(np.clip((t - self.t0) * self.fps, 0.0, len(self.frames) - 1))
        i = min(int(x), len(self.frames) - 2)
        a = x - i
        return (1 - a) * self.frames[i] + a * self.frames[i + 1]


@dataclass
class Choreography:
    """What the person does over scene time: segments in order; before the first, nobody is there (`absent_before`
    True) or the first frame; after a segment, its last frame is held until the next starts (cross-faded)."""
    segments: List[Segment] = field(default_factory=list)
    absent_before: bool = True

    def add(self, name: str, t0: float, frames: np.ndarray, fps: float) -> Segment:
        s = Segment(name, t0, frames, fps)
        self.segments.append(s)
        self.segments.sort(key=lambda x: x.t0)
        return s

    def doing(self, t: float) -> str:
        """The clip playing at t ('' between clips or before the first)."""
        return next((s.name for s in self.segments if s.t0 <= t <= s.t1), "")

    def at(self, t: float) -> Optional[np.ndarray]:
        if not self.segments or (self.absent_before and t < self.segments[0].t0):
            return None
        k = max([i for i, s in enumerate(self.segments) if s.t0 <= t] or [0])
        cur = self.segments[k].at(t)
        if k > 0:
            prev = self.segments[k - 1]
            w = (t - self.segments[k].t0) / BLEND_S
            if 0.0 <= w < 1.0:  # fade from where the last clip left off
                return (1 - w) * prev.at(prev.t1) + w * cur
        return cur


class TwinPerson:
    """The capsule person as visual-only mocap bodies in a twin model (module doc). `add_to(spec)` before compiling
    (a SimRobot's `scene_extras`), then `pose(m, d, t)` each frame."""

    def __init__(self, choreo: Choreography, prefix: str = PREFIX):
        self.choreo, self.prefix = choreo, prefix
        ref = next((s.frames[0] for s in choreo.segments), None)
        if ref is None:
            raise ValueError("a person needs at least one clip")
        self.segs = body_segments(ref, racket=False, skin=SKIN, shirt=SHIRT, shorts=TROUSERS)
        self.names = [s[0] for s in self.segs]

    def add_to(self, spec) -> None:
        import mujoco

        kinds = {"capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
                 "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}

        def body(name: str, kind: str, size, rgba) -> None:
            b = spec.worldbody.add_body()
            b.name, b.mocap, b.pos = self.prefix + name, True, list(PARK)
            g = b.add_geom()
            g.name, g.type, g.size, g.rgba = self.prefix + name, kinds[kind], list(size), [*rgba, 1.0]
            g.contype, g.conaffinity = 0, 0  # seen, never touched

        for name, kind, a, b, r, c in self.segs:
            half = max(0.5 * float(np.linalg.norm(b - a)), 1e-3)
            body(name, kind, [r, 0, 0] if kind == "sphere" else [r, half, 0], c)
        for name, (_, r) in FACE.items():
            body(name, "sphere", [r, 0, 0], FEATURE)

    def _head_frame(self, joints: np.ndarray):
        P = {n: joints[J[n]] for n in ("nose", "l_ear", "r_ear")}
        if not all(np.all(np.isfinite(v)) for v in P.values()):
            return None
        c = 0.5 * (P["l_ear"] + P["r_ear"])
        fwd = P["nose"] - c
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        left = P["l_ear"] - P["r_ear"]
        left -= fwd * float(left @ fwd)
        left /= max(np.linalg.norm(left), 1e-9)
        return c, fwd, left, np.cross(fwd, left)

    def pose(self, m, d, t: float) -> Optional[np.ndarray]:
        """Put the body where the choreography has it at scene time t (parked when nobody is there). Returns the
        joints used (None: absent). Call mj_forward (or step) before rendering."""
        joints = self.choreo.at(t)
        segs = {} if joints is None else {s[0]: s for s in body_segments(joints, racket=False)}
        for name in self.names:
            mid = m.body_mocapid[m.body(self.prefix + name).id]
            s = segs.get(name)
            if s is None:
                d.mocap_pos[mid] = PARK
                continue
            _, kind, a, b, _, _ = s
            d.mocap_pos[mid] = (a + b) / 2
            d.mocap_quat[mid] = [1, 0, 0, 0] if kind == "sphere" else _quat_z_to(b - a)
        head = None if joints is None else self._head_frame(joints)
        for name, (off, _) in FACE.items():
            mid = m.body_mocapid[m.body(self.prefix + name).id]
            if head is None:
                d.mocap_pos[mid] = PARK
                continue
            c, fwd, left, up = head
            d.mocap_pos[mid] = c + fwd * off[0] + left * off[1] + up * off[2]
        return joints


def greeting_choreography(spot: Tuple[float, float], face_yaw: float, script: Sequence[Tuple[str, float]],
                          clips: Optional[Dict[str, ClipRef]] = None) -> Choreography:
    """A choreography from (clip name, start time) pairs; a "walk" ends on `spot`, every other clip starts there."""
    clips = clips or CLIPS
    ch = Choreography()
    for name, t0 in script:
        frames, fps = load_clip(clips[name])
        ch.add(name, t0, place(frames, spot, face_yaw, walk=(name == "walk")), fps)
    return ch
