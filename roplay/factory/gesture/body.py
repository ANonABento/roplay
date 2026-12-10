"""What a person does, said relative to their own body: the part of a pose track that carries a gesture's meaning.

From a PoseTrack (keypoints in any z-up frame) this makes a `BodyMotion`, all of it relative to the person:

    torso   the chest's rotation from where it was at rest (lean forward / sideways, turn), in the person's
            heading frame (x: the way they faced at rest, y: their left, z: up)
    head    the head's rotation relative to the chest, from where it was at rest (turn, nod, tilt)
    arms    per side, in the chest's frame with the shoulder at the origin: the wrist and the elbow (metres), the
            hand's direction (wrist -> knuckles) and the palm's normal where the source has knuckles
    uses    which of those parts move enough to be part of the gesture (the rest are left alone on the robot)
    lost    what the track shows that no retarget to a robot without legs / shoulder blades / fingers keeps:
            steps, knee bends, shoulder lift

"Rest" is the frame where the person stands most at rest (`rest_frame`: the arms nearest to hanging at the sides
and the body stillest; a clip may start or end mid-gesture). Torso and head are kept as *changes from rest* (a
person's resting slouch is not the robot's). Arms are kept as where they are (a hand above the head is above the
head), each with a weight that says how much of the gesture the arm is in: 0 while it hangs at the side (a
person's hanging arm is not the robot's resting arm: there the robot keeps its own), 1 once the hand is well away.

The track is smoothed (zero-phase low pass at SMOOTH_HZ: above a gesture's rhythm, below marker / pose-model
jitter) and resampled to KEY_HZ before anything is measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from roplay.factory.gesture.track import ARM_POINTS, HEAD_POINTS, LEG_POINTS, SIDES, PoseTrack

# The key frames a gesture is retargeted at: optical mocap's own rate. A fast hand turns an arm joint 5-10 rad/s on
# the source's clock; at 30 key frames a second that is 0.2-0.3 rad between two solved poses, and the straight
# joint move between them swept the hand through the table (measured, 12-09). At 120 it is under 0.1
KEY_HZ = 120.0
# Hz: the low pass. A hand gesture's rhythm tops out near 3 Hz (a fast wave). What is left above the cut is paid for
# in time: a 0.01 rad ripple at 6 Hz is 14 rad/s^2, and under the profile's acceleration limit that alone slows the
# whole gesture five-fold (measured 12-09 with the cut at 6 Hz: the acceleration limit, not the speed cap, set the
# time scale of a wave and of a nod). So the cut sits just above the rhythm
SMOOTH_HZ = 4.0
SMOOTH_ORDER = 4
MAX_GAP_S = 0.5  # a keypoint lost for longer than this is not interpolated over: the frames stay unseen
# A part belongs to the gesture when it moves more than a still person's sway shows in it. From the "standing
# still" clips of the same mocap set (CMU 111_28, 113_21: wrist sway under 3 % of the arm, head / chest under 3 deg)
# with a margin of about three
ARM_USE_FRAC = 0.10  # of the arm's length: the wrist's largest excursion from rest (shoulder frame)
HEAD_USE_DEG = 8.0
TORSO_USE_DEG = 8.0
# trimming: the gesture is from the first to the last moment anything moves faster than this share of the clip's
# peak keypoint speed (relative to the hips), with a pad either side so it starts and ends at rest
# How far the hand must be from hanging straight down at the side before the robot's arm is fully the person's pose
# (`gesture_weight`): REST_BLEND_SHARE of the gesture's own largest such distance, so the robot goes from its neutral
# arm into the gesture over most of the time the person takes to raise the hand (not in the first few cm of it), and
# never less than REST_BLEND_FRAC of the arm's length (about half a forearm: nearer than that the hand is still "at
# the side", and a small stir of a hanging hand does not swing the robot's arm over to it)
REST_BLEND_SHARE = 0.85
REST_BLEND_FRAC = 0.30
ARM_SEEN_SHARE = 0.9  # an arm is read when its three points are seen in at least this share of the frames
# The hand's bend at rest is taken out (`straighten_at_rest`) only where the arm hangs there: its gesture weight at the
# rest frame at most this (about a third of the way from hanging to fully in the gesture: the clips of the 12-09 set
# rest at 0.01-0.16, the wave's right arm 0.11, the nod's arms 0.25-0.26, look_around's left 0.32)
HAND_REST_MAX_WEIGHT = 0.3
TRIM_SPEED_FRAC = 0.10
TRIM_PAD_S = 0.4
MIN_FRAMES = 8  # (the jerk measure's and the filter's minimum)


@dataclass
class ArmMotion:
    wrist: np.ndarray  # (T, 3) m, chest frame, shoulder at the origin
    elbow: np.ndarray  # (T, 3)
    hand_dir: Optional[np.ndarray]  # (T, 3) unit, wrist -> knuckles; None: the source has no hand points
    palm: Optional[np.ndarray]  # (T, 3) unit, out of the palm; None likewise
    upper_m: float  # shoulder -> elbow
    fore_m: float  # elbow -> wrist
    excursion: float  # the wrist's largest distance from where it was at rest, as a share of the arm's length
    # (T,) 0..1: how much of the gesture the arm is in at each frame. 0 while the arm hangs at the side (a person's
    # hanging arm is not the robot's resting arm: there the robot keeps its own neutral arm), 1 once the hand is
    # far enough from hanging (`gesture_weight`)
    weight: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # the hand's bend from the forearm line where the arm hangs at rest, taken out of hand_dir / palm
    # (`straighten_at_rest`); None: not taken out (no hand points, or the arm does not hang at rest)
    rest_bend_deg: Optional[float] = None

    @property
    def length_m(self) -> float:
        return self.upper_m + self.fore_m


@dataclass
class BodyMotion:
    fps: float
    torso: np.ndarray  # (T, 3, 3) the chest's rotation from rest, heading frame
    head: Optional[np.ndarray]  # (T, 3, 3) the head's rotation relative to the chest, from rest; None: no head points
    arms: Dict[str, ArmMotion]  # "l" / "r" (a side the source does not show is absent)
    uses: List[str]  # of "torso", "head", "l_arm", "r_arm"
    ranges: Dict[str, float]  # how far each part moves: torso_deg, head_deg, l_arm_frac, r_arm_frac
    lost: Dict[str, Any] = field(default_factory=dict)  # legs / shoulders / fingers: what a retarget cannot keep
    source: str = ""

    def __len__(self) -> int:
        return len(self.torso)

    @property
    def duration_s(self) -> float:
        return max(0, len(self) - 1) / self.fps

    def t(self) -> np.ndarray:
        return np.arange(len(self)) / self.fps


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _frame(fwd_hint: np.ndarray, left_hint: np.ndarray, up: Optional[np.ndarray] = None) -> np.ndarray:
    """Right-handed frames (..., 3, 3) with columns forward, left, up. Given `up`: left is `left_hint` made square
    to it. Else: forward is `fwd_hint` made square to left."""
    if up is not None:
        up = _unit(up)
        left = _unit(left_hint - np.sum(left_hint * up, -1, keepdims=True) * up)
        fwd = np.cross(left, up)
    else:
        left = _unit(left_hint)
        fwd = _unit(fwd_hint - np.sum(fwd_hint * left, -1, keepdims=True) * left)
        up = np.cross(fwd, left)
    return np.stack([fwd, left, up], -1)


def angle_deg(R: np.ndarray) -> np.ndarray:
    """The rotation angle of each (..., 3, 3) rotation, degrees."""
    c = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def fill_gaps(x: np.ndarray, fps: float, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """(T, 3) with short runs of NaN (a lost keypoint) bridged in straight lines; longer ones stay NaN."""
    x = np.array(x, float)
    ok = np.isfinite(x).all(axis=1)
    if ok.all() or not ok.any():
        return x
    idx = np.arange(len(x))
    good = idx[ok]
    filled = np.stack([np.interp(idx, good, x[ok, k]) for k in range(x.shape[1])], 1)
    gap = np.zeros(len(x))  # the length of the unseen run each frame is in
    start = None
    for i in range(len(x) + 1):
        if i < len(x) and not ok[i]:
            start = i if start is None else start
        elif start is not None:
            gap[start:i] = i - start
            start = None
    keep = ok | (gap <= max_gap_s * fps)
    filled[~keep] = np.nan
    return filled


def smooth(track: PoseTrack, cutoff_hz: float = SMOOTH_HZ, key_hz: float = KEY_HZ) -> PoseTrack:
    """The track low-passed (zero phase, so nothing is delayed) and resampled to key_hz."""
    from scipy.signal import butter, sosfiltfilt

    n = len(track)
    if n < MIN_FRAMES:
        raise ValueError(f"a track of {n} frames is too short (at least {MIN_FRAMES})")
    sos = butter(SMOOTH_ORDER, cutoff_hz, fs=track.fps, output="sos") if cutoff_hz < track.fps / 2 else None
    t_in = np.arange(n) / track.fps
    t_out = np.arange(int(np.floor(t_in[-1] * key_hz + 1e-9)) + 1) / key_hz
    out: Dict[str, np.ndarray] = {}
    for k, v in track.joints.items():
        v = fill_gaps(v, track.fps)
        ok = np.isfinite(v).all(axis=1)
        if not ok.any():
            continue
        w = v.copy()
        if not ok.all():  # the filter needs numbers everywhere: hold the ends of what was seen, then put NaN back
            idx = np.arange(n)
            w = np.stack([np.interp(idx, idx[ok], v[ok, c]) for c in range(3)], 1)
        if sos is not None and n > 3 * (SMOOTH_ORDER + 1) * 2:
            w = sosfiltfilt(sos, w, axis=0)
        r = np.stack([np.interp(t_out, t_in, w[:, c]) for c in range(3)], 1)
        seen = np.interp(t_out, t_in, ok.astype(float)) > 0.5
        r[~seen] = np.nan
        out[k] = r
    return track.with_joints(out, fps=key_hz, smoothed_hz=cutoff_hz)


def _rel_speed(track: PoseTrack) -> np.ndarray:
    """(T,) the fastest of the upper body's keypoints relative to the hips, m/s."""
    j = track.joints
    hip = 0.5 * (j["l_hip"] + j["r_hip"])
    names = [n for n in ("l_wri", "r_wri", "l_elb", "r_elb", "l_sho", "r_sho", "nose") if track.has(n)]
    v = [np.linalg.norm(np.gradient(fill_gaps(j[n] - hip, track.fps, np.inf), 1.0 / track.fps, axis=0), axis=1) for n in names]
    v = [np.nan_to_num(x) for x in v]
    return np.max(v, axis=0)


def active_span(track: PoseTrack, frac: float = TRIM_SPEED_FRAC, pad_s: float = TRIM_PAD_S) -> Tuple[float, float]:
    """(start_s, end_s) of the part where the upper body moves (module constants), padded; the whole track when
    nothing stands out."""
    sp = _rel_speed(track)
    peak = float(sp.max()) if len(sp) else 0.0
    if peak <= 0:
        return 0.0, track.duration_s
    on = np.flatnonzero(sp > frac * peak)
    a = max(0.0, on[0] / track.fps - pad_s)
    b = min(track.duration_s, on[-1] / track.fps + pad_s)
    return round(a, 3), round(b, 3)


def _chest(track: PoseTrack) -> np.ndarray:
    """(T, 3, 3) world <- chest: up along the spine (hips' middle -> shoulders' middle), left along the shoulders."""
    j = track.joints
    hip, sho = 0.5 * (j["l_hip"] + j["r_hip"]), 0.5 * (j["l_sho"] + j["r_sho"])
    return _frame(np.zeros((len(track), 3)), j["l_sho"] - j["r_sho"], sho - hip)


def _arm_in_chest(track: PoseTrack, chest: np.ndarray, s: str) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """(wrist, elbow) relative to the shoulder in the chest frame, and the upper-arm / forearm lengths."""
    j = track.joints
    wrist = np.einsum("tji,tj->ti", chest, j[f"{s}_wri"] - j[f"{s}_sho"])
    elbow = np.einsum("tji,tj->ti", chest, j[f"{s}_elb"] - j[f"{s}_sho"])
    return (wrist, elbow, float(np.nanmedian(np.linalg.norm(elbow, axis=1))),
            float(np.nanmedian(np.linalg.norm(wrist - elbow, axis=1))))


def from_hanging(wrist: np.ndarray, length_m: float) -> np.ndarray:
    """(T,) how far the wrist is from where it hangs (straight below the shoulder at the arm's length), as a share
    of the arm's length."""
    return np.linalg.norm(wrist - np.array([0.0, 0.0, -length_m]), axis=1) / max(length_m, 1e-6)


def arms_seen(track: PoseTrack) -> List[str]:
    """The sides whose shoulder, elbow and wrist the track shows (in at least ARM_SEEN_SHARE of its frames)."""
    out = []
    for s in SIDES:
        names = [f"{s}_{k}" for k in ARM_POINTS]
        if all(n in track.joints for n in names) and \
                float(np.mean(np.all([np.isfinite(track.joints[n]).all(axis=1) for n in names], axis=0))) >= ARM_SEEN_SHARE:
            out.append(s)
    return out


def rest_frame(track: PoseTrack) -> int:
    """The frame where the person stands most at rest: the arms nearest to hanging and the upper body slowest
    (each as a share of its largest value over the clip, added)."""
    chest = _chest(track)
    away = np.zeros(len(track))
    for s in arms_seen(track):
        wrist, _, upper, fore = _arm_in_chest(track, chest, s)
        away += np.nan_to_num(from_hanging(wrist, upper + fore), nan=2.0)
    speed = _rel_speed(track)
    cost = away / max(float(away.max()), 1e-9) + speed / max(float(speed.max()), 1e-9)
    return int(np.argmin(cost))


def body_motion(track: PoseTrack, rest: Optional[int] = None) -> BodyMotion:
    """The BodyMotion of a (smoothed) track (module doc). `rest`: the frame the person stands at rest in
    (default: `rest_frame`)."""
    if miss := track.missing():
        raise ValueError(f"the track has no {', '.join(miss)}: no chest frame without them")
    j = {k: v for k, v in track.joints.items()}
    rest = rest_frame(track) if rest is None else int(rest)
    hip = 0.5 * (j["l_hip"] + j["r_hip"])
    up_w = np.array([0.0, 0.0, 1.0])
    H = _frame(np.zeros(3), j["l_hip"][rest] - j["r_hip"][rest], up_w)  # the heading at rest
    chest = _chest(track)  # world <- chest
    chest_h = np.einsum("ji,tjk->tik", H, chest)  # heading <- chest
    torso = np.einsum("tij,kj->tik", chest_h, chest_h[rest])  # chest(t) chest(rest)^T

    head = None
    if all(track.has(n) for n in HEAD_POINTS):
        ears = 0.5 * (j["l_ear"] + j["r_ear"])
        hw = _frame(j["nose"] - ears, j["l_ear"] - j["r_ear"])  # world <- head
        rel = np.einsum("tji,tjk->tik", chest, hw)  # chest <- head
        head = np.einsum("tij,kj->tik", rel, rel[rest])

    arms: Dict[str, ArmMotion] = {}
    reach: Dict[str, float] = {}  # per arm: the furthest the hand gets from hanging at the side
    for s in arms_seen(track):
        to_chest = lambda v: np.einsum("tji,tj->ti", chest, v)  # noqa: E731
        wrist, elbow, upper, fore = _arm_in_chest(track, chest, s)
        for x in (wrist, elbow):  # (the few frames a point was lost in: held from the nearest seen one)
            bad = ~np.isfinite(x).all(axis=1)
            if bad.any():
                idx = np.arange(len(x))
                x[bad] = np.stack([np.interp(idx[bad], idx[~bad], x[~bad, c]) for c in range(3)], 1)
        hand_dir = palm = None
        if track.has(f"{s}_index", f"{s}_pinky"):
            a, b = j[f"{s}_index"] - j[f"{s}_wri"], j[f"{s}_pinky"] - j[f"{s}_wri"]
            hand_dir = _unit(to_chest(0.5 * (a + b)))
            n = np.cross(a, b) * (1.0 if s == "r" else -1.0)  # out of the palm, either hand
            palm = _unit(to_chest(n))
        away = np.linalg.norm(wrist - wrist[rest], axis=1) / max(upper + fore, 1e-6)
        hang = from_hanging(wrist, upper + fore)
        reach[s] = float(np.nanmax(hang))
        weight = gesture_weight(hang)
        bend = None
        if hand_dir is not None:
            hand_dir, palm, bend = straighten_at_rest(hand_dir, palm, wrist - elbow, rest, float(weight[rest]))
        arms[s] = ArmMotion(wrist, elbow, hand_dir, palm, upper, fore, float(np.nanmax(away)), weight, bend)

    ranges = {"torso_deg": float(np.nanmax(angle_deg(torso))),
              "head_deg": float(np.nanmax(angle_deg(head))) if head is not None else 0.0,
              **{f"{s}_arm_frac": arms[s].excursion for s in arms},
              **{f"{s}_arm_from_hanging": reach[s] for s in arms}}
    torso_seen = not track.meta.get("torso_unseen")  # (a source that inferred the hips did not measure the lean)
    uses = [p for p, on in (("torso", torso_seen and ranges["torso_deg"] > TORSO_USE_DEG),
                            ("head", ranges["head_deg"] > HEAD_USE_DEG),
                            # (an arm that moves, and whose hand leaves the side: one that only swings where it
                            # hangs goes with the body, it is not the gesture's)
                            *((f"{s}_arm", arms[s].excursion > ARM_USE_FRAC and reach[s] > REST_BLEND_FRAC)
                              for s in arms)) if on]
    return BodyMotion(track.fps, torso, head, arms, uses, {k: round(v, 3) for k, v in ranges.items()},
                      {**_lost(track, chest, hip, rest), "rest_s": round(rest / track.fps, 2)}, track.source)


def straighten_at_rest(hand_dir: np.ndarray, palm: Optional[np.ndarray], forearm: np.ndarray, rest: int,
                       rest_weight: float) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]:
    """(hand_dir, palm, the bend taken out in deg or None): the hand kept as a change from the person's relaxed hand,
    as the torso and the head are kept as changes from rest. Where the arm hangs at rest (its gesture weight there at
    most HAND_REST_MAX_WEIGHT), the rotation that lays the hand's direction along the forearm at that frame, taken in
    the hand's own frame (direction, palm), is applied to every frame: a relaxed hand becomes a straight one, as the
    robot's gripper is straight on its forearm. Where the source shows no palm or the arm is not hanging at rest,
    nothing is changed.

    Why: the CMU skeletons' hands hang 22-40 deg off their forearm line at rest (nine clips, seven subjects,
    measured 12-10), and the robot copied that bend into every hand pose (the wave's gripper 45 deg off its forearm)."""
    from scipy.spatial.transform import Rotation

    if palm is None or rest_weight > HAND_REST_MAX_WEIGHT:
        return hand_dir, palm, None
    h0, p0, f0 = hand_dir[rest], palm[rest], _unit(forearm[rest])
    if not (np.isfinite(h0).all() and np.isfinite(p0).all() and np.isfinite(f0).all()):
        return hand_dir, palm, None

    def frames(h: np.ndarray, p: np.ndarray) -> np.ndarray:  # (..., 3, 3) columns: direction, palm x direction, palm
        h = _unit(h)
        p = _unit(p - np.sum(p * h, -1, keepdims=True) * h)
        return np.stack([h, np.cross(p, h), p], -1)

    axis = np.cross(h0, f0)
    s, c = float(np.linalg.norm(axis)), float(np.dot(h0, f0))
    if s < 1e-9:
        return hand_dir, palm, 0.0
    R_b = Rotation.from_rotvec(axis / s * np.arctan2(s, c)).as_matrix()
    H0 = frames(h0, p0)
    C = H0.T @ R_b @ H0  # the same turn in the hand's own frame
    H = frames(hand_dir, palm) @ C
    return H[..., 0], H[..., 2], round(float(np.degrees(np.arctan2(s, c))), 1)


def smoothstep(x) -> np.ndarray:
    """0 below 0, 1 above 1, the smooth cubic ramp between."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def gesture_weight(away: np.ndarray) -> np.ndarray:
    """(T,) 0..1 from the hand's distance from hanging (shares of the arm's length): ArmMotion.weight."""
    away = np.nan_to_num(np.asarray(away, float))
    full = max(REST_BLEND_FRAC, REST_BLEND_SHARE * float(away.max())) if len(away) else REST_BLEND_FRAC
    return smoothstep(away / full)


def hold_ends(motion: BodyMotion, hold_s: float) -> Tuple[BodyMotion, np.ndarray]:
    """`motion` with its first and its last frame held for hold_s at either end, and the envelope over the result:
    0 at the very ends, 1 over the original frames, a smooth ramp across each hold. The robot goes from its own
    neutral pose into the person's first pose during the first hold and back out during the last, whatever pose
    the track starts and ends in."""
    n = max(1, int(round(hold_s * motion.fps)))
    T = len(motion)

    def pad(x: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if x is None:
            return None
        return np.concatenate([np.repeat(x[:1], n, axis=0), x, np.repeat(x[-1:], n, axis=0)], axis=0)

    arms = {s: ArmMotion(pad(a.wrist), pad(a.elbow), pad(a.hand_dir), pad(a.palm), a.upper_m, a.fore_m, a.excursion,
                         pad(a.weight), a.rest_bend_deg) for s, a in motion.arms.items()}
    ramp = smoothstep(np.arange(n) / n)
    env = np.concatenate([ramp, np.ones(T), ramp[::-1]])
    return (BodyMotion(motion.fps, pad(motion.torso), pad(motion.head), arms, list(motion.uses), dict(motion.ranges),
                       dict(motion.lost), motion.source), env)


def _lost(track: PoseTrack, chest: np.ndarray, hip: np.ndarray, rest: int) -> Dict[str, Any]:
    """What the track shows that a robot without legs, shoulder blades and fingers cannot keep, measured."""
    j = track.joints
    out: Dict[str, Any] = {}
    out["steps_m"] = round(float(np.nanmax(np.linalg.norm((hip - hip[rest])[:, :2], axis=1))), 3)
    out["hips_drop_m"] = round(float(np.nanmax(hip[rest, 2] - hip[:, 2])), 3)
    if all(track.has(n) for n in LEG_POINTS):
        flex = []
        for s in SIDES:
            a, b = j[f"{s}_hip"] - j[f"{s}_knee"], j[f"{s}_ank"] - j[f"{s}_knee"]
            cos = np.sum(_unit(a) * _unit(b), axis=1)
            flex.append(180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1))))
        out["knee_bend_deg"] = round(float(np.nanmax(np.max(flex, axis=0) - np.max(flex, axis=0)[rest])), 1)
    # shoulder lift (a shrug): each shoulder along the chest's up axis, from rest
    mid = 0.5 * (j["l_sho"] + j["r_sho"])
    spine = np.linalg.norm(mid - hip, axis=1)
    out["shoulder_lift_m"] = round(float(np.nanmax(spine) - spine[rest]), 3)
    out["fingers"] = ("the source has no finger shape" if not track.meta.get("fingers")
                      else "the source's finger shape is not retargeted")
    return out
