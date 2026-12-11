"""When to glance: one rule (user decision 2026-12-10, second round).

    Glance when something changed within R metres of the robot since the last glance, at most once per gap;
    otherwise no glance. Conversation first and the cooldown after a reaction stay.

    head colour + depth (registered: the same pixel grid) -> NearView on a small grid (grey, metres, own body)
    -> NearChangeGate: against the last glance's newest view, the share of the view that is NEAR (a depth reading
       under R in either frame), CHANGED (grey AND depth moved, configs/social/glance_policy.yaml `near.signal`) and
       NOT THE ROBOT (its model at the frame's joints: `OwnBodyMask`)
    -> NearScheduler: busy (listening / deciding / speaking / looking / just after / own arms moving / a glance
       running) -> cooldown -> gap -> "nothing changed nearby" or a glance now

No pose model and no event rules: what the change is (a wave, a bow, someone arriving or leaving) is the brain's to
read from the frames. Invalid depth (0) is handled explicitly: a pixel with no reading in either frame is not near;
gaining or losing a reading counts as a depth change; pixels that lost their reading AND changed colour over a
share of the view (`near.invalid.rise_share`) mean something came closer than the camera reads: a near change.
Every number: configs/social/glance_policy.yaml `near` (with its sources).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.social.glance import GlancePolicy, Slot

REPO = Path(__file__).resolve().parents[2]
ROBOT_PROFILE = REPO / "configs" / "robots" / "agibot_g2_omnipicker.yaml"
SIGNALS = ("both", "color", "depth", "either")
DISTANCES = ("range", "z")

# the scheduler's reasons (the console's Sight view shows them as they are)
NEAR_CHANGE = "near change"
NOTHING_NEARBY = "nothing changed nearby"
COOLDOWN = "cooldown"
NO_DEPTH = "no depth frame"
BUSY = "busy: "
QUIET = BUSY + "quiet gap after the conversation"
ARMS = BUSY + "own arms moving"
RUNNING = BUSY + "a glance is running"


# --- the numbers ------------------------------------------------------------------------------------------------------
def camera_spec(camera: str = "head_color", profile: Path = ROBOT_PROFILE) -> Tuple[Tuple[float, ...], Tuple[int, int]]:
    """(fx, fy, cx, cy), (width, height) of a camera in the robot profile (read as data, no model load)."""
    c = yaml.safe_load(profile.read_text())["cameras"][camera]
    return tuple(float(x) for x in c["intrinsics"]), (int(c["size"][0]), int(c["size"][1]))


def geometric_min_share(part_m: Sequence[float], radius_m: float, intrinsics: Sequence[float],
                        size: Tuple[int, int]) -> float:
    """The share of the view a part (w x h metres) covers at radius_m, counted at its old place and its new one: the
    smallest change worth a glance (glance_policy.yaml near.min_share)."""
    fx, fy = float(intrinsics[0]), float(intrinsics[1])
    px = (fx * part_m[0] / radius_m) * (fy * part_m[1] / radius_m)
    return 2.0 * px / float(size[0] * size[1])


@lru_cache(maxsize=8)
def ray_lengths(h: int, w: int, camera: str = "head_color") -> np.ndarray:
    """Per pixel of an h x w image of `camera` (its profile intrinsics, scaled to this size): the length of the
    pixel's ray with z = 1. The depth image's z times this = the distance from the camera (pinhole; the head colour
    lens's distortion, k1 -0.03, moves it under 2 % at the corners: ignored)."""
    (fx, fy, cx, cy), (W, H) = camera_spec(camera)
    sx, sy = w / W, h / H
    u = (np.arange(w, dtype=np.float32) + 0.5) / sx - 0.5
    v = (np.arange(h, dtype=np.float32) + 0.5) / sy - 0.5
    x, y = (u - cx) / fx, (v - cy) / fy
    return np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2).astype(np.float32)


def distance_m(z: np.ndarray, cfg: "NearConfig") -> np.ndarray:
    """What R is compared with (glance_policy.yaml near.distance): "range" = metres from the camera along the
    pixel's ray (z x the ray's length: a pitched-down head camera reads an upright person's z SHORTER than their
    distance -- the twin's passer-by at 3 m read 2.3-2.5 m in z); "z" = the depth image's own value."""
    if cfg.distance == "z":
        return z
    return z * ray_lengths(z.shape[0], z.shape[1], cfg.camera)


@dataclass(frozen=True)
class NearConfig:
    radius_m: float
    grid_px: int
    signal: str
    pixel_delta: float
    min_share: float
    sigma_at_1m_m: float
    k: float
    rel: float
    min_delta_m: float
    rise_share: float
    own_body: bool
    distance: str = "range"
    camera: str = "head_color"

    @classmethod
    def from_policy(cls, near: Mapping, **over) -> "NearConfig":
        """From glance_policy.yaml `near` (min_share null: from geometry at radius_m, after any override of radius_m);
        `over`: fields to replace (the benches' sweeps)."""
        n, dn, inv = dict(near), dict(near.get("depth_noise") or {}), dict(near.get("invalid") or {})
        radius = float(over.pop("radius_m", n["radius_m"]))
        share = over.pop("min_share", n.get("min_share"))
        if share is None:
            intr, size = camera_spec(n.get("camera", "head_color"))
            share = geometric_min_share(n["part_m"], radius, intr, size)
        cfg = cls(radius_m=radius, grid_px=int(n["grid_px"]), signal=str(n["signal"]),
                  pixel_delta=float(n["pixel_delta"]), min_share=float(share),
                  sigma_at_1m_m=float(dn["sigma_at_1m_m"]), k=float(dn["k"]), rel=float(dn.get("rel", 0.0)),
                  min_delta_m=float(dn["min_delta_m"]), rise_share=float(inv["rise_share"]),
                  own_body=bool(n.get("own_body", False)), distance=str(n.get("distance", "range")),
                  camera=str(n.get("camera", "head_color")))
        cfg = replace(cfg, **over)
        if cfg.signal not in SIGNALS:
            raise ValueError(f"near.signal {cfg.signal!r}: one of {SIGNALS}")
        if cfg.distance not in DISTANCES:
            raise ValueError(f"near.distance {cfg.distance!r}: one of {DISTANCES}")
        return cfg


# --- one view -------------------------------------------------------------------------------------------------------------
@dataclass
class DepthFrame:
    """A head depth frame as a depth source gives it: metres on the colour camera's grid (0 = no reading); the raw
    image and the joints at that frame when the own-body mask is to run (OwnBodyMask)."""

    t: float
    z: np.ndarray
    raw: Optional[np.ndarray] = None
    joints: Optional[Mapping[str, float]] = None


@dataclass
class NearView:
    """One frame on the gate's grid: grey (uint8), z (metres, float32; 0 = no reading; None = no depth frame at all),
    own (bool: the robot's own body; None = not known)."""

    t: float
    grey: np.ndarray
    z: Optional[np.ndarray]
    own: Optional[np.ndarray] = None


def grid_shape(h: int, w: int, grid_px: int) -> Tuple[int, int]:
    k = grid_px / max(h, w)
    return max(1, round(h * k)), max(1, round(w * k))


def make_view(t: float, rgb: np.ndarray, depth_m: Optional[np.ndarray], grid_px: int,
              own: Optional[np.ndarray] = None) -> NearView:
    """A frame (RGB or grey; depth in metres on the same pixel grid, registered) on the gate's grid: grey by area
    averaging, depth and the own-body mask by nearest neighbour (depth is never blended across an edge)."""
    import cv2

    gh, gw = grid_shape(rgb.shape[0], rgb.shape[1], grid_px)
    small = cv2.resize(np.ascontiguousarray(rgb), (gw, gh), interpolation=cv2.INTER_AREA)
    grey = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    z = None
    if depth_m is not None:
        z = cv2.resize(np.ascontiguousarray(depth_m, dtype=np.float32), (gw, gh), interpolation=cv2.INTER_NEAREST)
        z[~np.isfinite(z) | (z < 0)] = 0.0
    m = None
    if own is not None:
        m = own if own.shape == (gh, gw) else cv2.resize(own.astype(np.uint8), (gw, gh),
                                                         interpolation=cv2.INTER_AREA) > 0
    return NearView(float(t), grey, z, m)


# --- the change test --------------------------------------------------------------------------------------------------------
@dataclass
class NearCheck:
    changed: bool
    share: float  # near, changed and not the robot, of the whole view (the strip's most)
    near: float  # the share of the view within R now (newest frame)
    lost: float  # lost a reading and changed colour, of the view
    why: str = ""


def depth_threshold(z: np.ndarray, cfg: NearConfig) -> np.ndarray:
    """The depth change a pixel at z needs to count (glance_policy.yaml near.depth_noise)."""
    noise = cfg.k * np.sqrt(2.0) * cfg.sigma_at_1m_m * z * z
    return np.maximum(cfg.min_delta_m, np.maximum(noise, cfg.rel * z))


def compare(ref: NearView, cur: NearView, cfg: NearConfig) -> NearCheck:
    """One frame against the reference (module doc). Both need depth on the same grid."""
    if ref.z is None or cur.z is None or ref.z.shape != cur.z.shape or ref.grey.shape != cur.grey.shape:
        raise ValueError("compare needs two views with depth on the same grid")
    vr, vc = ref.z > 0, cur.z > 0
    near = (vr & (ref.z < cfg.radius_m)) | (vc & (cur.z < cfg.radius_m))
    grey = np.abs(cur.grey.astype(np.int16) - ref.grey.astype(np.int16)) > cfg.pixel_delta
    both_valid = vr & vc
    dz = np.zeros(ref.z.shape, bool)
    zz = np.maximum(ref.z, cur.z)
    dz[both_valid] = np.abs(cur.z - ref.z)[both_valid] > depth_threshold(zz[both_valid], cfg)
    depth = dz | (vr ^ vc)  # gained or lost a reading
    sig = {"both": grey & depth, "color": grey, "depth": depth, "either": grey | depth}[cfg.signal]
    keep = near & sig
    own = None if ref.own is None and cur.own is None else (
        (ref.own if ref.own is not None else False) | (cur.own if cur.own is not None else False))
    if own is not None:
        keep &= ~own
    lost = vr & ~vc & grey
    if own is not None:
        lost &= ~own
    n = float(keep.size)
    share, lost_share = float(keep.sum()) / n, float(lost.sum()) / n
    near_now = near_share(cur, cfg)
    changed = share >= cfg.min_share or lost_share >= cfg.rise_share
    why = ("near" if share >= cfg.min_share else "too close to read") if changed else ""
    return NearCheck(changed, share, near_now, lost_share, why)


def near_share(view: NearView, cfg: NearConfig) -> float:
    """The share of the view with a depth reading under R."""
    if view.z is None:
        return 0.0
    return float(((view.z > 0) & (view.z < cfg.radius_m)).mean())


class NearChangeGate:
    """Did anything change nearby since the last glance? The strip's views against the reference (the last glance's
    newest view). No reference yet: the first view becomes it (nothing changed: a person already standing still is
    not news). After the robot's own arms moved (`rebase`), the next view becomes the reference."""

    def __init__(self, cfg: NearConfig):
        self.cfg = cfg
        self.ref: Optional[NearView] = None
        self._rebase = False

    def check(self, views: Sequence[NearView]) -> NearCheck:
        views = [v for v in views if v.z is not None]
        if not views:
            return NearCheck(False, 0.0, 0.0, 0.0, NO_DEPTH)
        if self.ref is None or self._rebase or self.ref.z.shape != views[-1].z.shape:
            self.ref, self._rebase = views[-1], False
            return NearCheck(False, 0.0, near_share(views[-1], self.cfg), 0.0, "reference")
        checks = [compare(self.ref, v, self.cfg) for v in views]
        best = max(checks, key=lambda c: (c.changed, c.share, c.lost))
        best.near = checks[-1].near
        return best

    def glanced(self, view: Optional[NearView]) -> None:
        if view is not None and view.z is not None:
            self.ref = view

    def rebase(self) -> None:
        self._rebase = True


# --- the scheduler ---------------------------------------------------------------------------------------------------------
class NearScheduler:
    """When to glance (module doc), shared by the live sight lane, the twin and the clip bench. `step` is called at
    the frame rate; it returns None while the gap since the last glance has not passed (nothing to decide), else a
    Slot: go ("near change"), or skipped with the reason ("busy: ...", "cooldown", "nothing changed nearby",
    "no depth frame"). The caller says when the glance it started is over (`done`, with the strip's newest view: the
    next reference) and whether it led to a line or a gesture (`acted`)."""

    def __init__(self, policy: GlancePolicy, cfg: Optional[NearConfig] = None):
        self.p = policy
        self.cfg = cfg or NearConfig.from_policy(policy.near)
        self.gate = NearChangeGate(self.cfg)
        self.in_flight = 0
        self.last_glance: Optional[float] = None
        self.last_busy: Optional[float] = None
        self.last_act: Optional[float] = None

    def step(self, now: float, views: Callable[[], Sequence[NearView]], states: Sequence[str] = (),
             arms_moving: bool = False) -> Optional[Slot]:
        p = self.p
        if p.blind_when_arms_move and arms_moving:
            self.gate.rebase()  # whatever the robot's own motion changed is not the person's
        busy = [s for s in states if s in p.skip_when]
        why = ""
        if busy:
            self.last_busy = now
            why = BUSY + busy[0]
        elif self.last_busy is not None and now - self.last_busy < p.quiet_after_s:
            why = QUIET
        elif p.blind_when_arms_move and arms_moving:
            why = ARMS
        elif self.in_flight >= p.max_in_flight:
            why = RUNNING
        elif self.last_act is not None and now - self.last_act < p.cooldown_s:
            why = COOLDOWN
        if why:
            return Slot(now, False, why)
        if self.last_glance is not None and now - self.last_glance < p.gap_s - 1e-9:
            return None
        c = self.gate.check(views())
        if c.why == NO_DEPTH:
            return Slot(now, False, NO_DEPTH)
        if not c.changed:
            return Slot(now, False, NOTHING_NEARBY, change=c.share, near=c.near)
        self.last_glance = now
        self.in_flight += 1
        return Slot(now, True, NEAR_CHANGE if c.why == "near" else f"{NEAR_CHANGE}: {c.why}", change=c.share,
                    near=c.near)

    def done(self, view: Optional[NearView] = None) -> None:
        """The glance started by the last go-slot is over; `view`: its strip's newest view (the next reference)."""
        self.in_flight = max(0, self.in_flight - 1)
        self.gate.glanced(view)

    def acted(self, now: float) -> None:
        """The glance just over led to a line or a gesture: none for cooldown_s (glance_policy.yaml)."""
        self.last_act = now

    def busy(self, now: float) -> None:
        """The conversation had the GPU at `now` (a turn that just ended): the quiet gap starts from here."""
        self.last_busy = now


# --- the robot's own body -----------------------------------------------------------------------------------------------------
class OwnBodyMask:
    """The robot's own pixels in a head depth frame: the frame's near points (under max_range, every `stride`-th
    pixel) in 3-D, tested against the robot model at the frame's joints by the eyes' self filter
    (roplay.perception.eyes.self_filter, as the in-hand and drop checks use it on the robot), grown back to full
    resolution. Built lazily (the robot-only model and its voxel sets take seconds, once)."""

    def __init__(self, max_range_m: float, profile: str = "agibot_g2_omnipicker", camera: str = "head_depth",
                 stride: int = 4):
        self.max_range, self.profile_name, self.camera, self.stride = float(max_range_m), profile, camera, int(stride)
        self._built = False

    def _build(self) -> None:
        import mujoco

        from roplay.embodiment.profile import load_profile
        from roplay.perception.camera import CameraGeometry
        from roplay.perception.eyes.self_filter import SelfFilter
        from roplay.perception.lidar import base_link_height
        from roplay.sim.g2_model import load_model

        self.P = load_profile(self.profile_name)
        self.m = load_model().compile()
        self.d = mujoco.MjData(self.m)
        self.geo = CameraGeometry(self.P, self.m)
        self.hb = base_link_height(self.m, self.P)
        self.sf = SelfFilter.for_model(self.m)
        self._built = True

    def __call__(self, depth_raw: np.ndarray, joints: Mapping[str, float]) -> np.ndarray:
        """depth_raw: the head depth image as delivered (uint16, the profile's scale); joints: at that frame.
        Returns a bool mask on the same pixel grid."""
        import cv2

        from roplay.perception.camera import depth_reading

        if not self._built:
            self._build()
        rd = depth_reading(self.P, self.geo, self.camera, joints)
        pts, uv = rd.points(depth_raw, stride=self.stride, max_range=self.max_range)
        out = np.zeros(depth_raw.shape[:2], np.uint8)
        if len(pts):
            robot = self.sf.mask(pts + [0.0, 0.0, self.hb], joints)
            u, v = uv[robot].T
            out[v, u] = 1
            out = cv2.dilate(out, np.ones((2 * self.stride + 1,) * 2, np.uint8))
        return out > 0
