"""Take the paddle from a person's hand: offer pose, close on confirm, self-check, hold check (12-15).

Replaces the manual mount's tape check (`play_rally_robot.py paddle`, stage 1a). The stage that drives it is
`play_rally_robot.py take`; this module holds the pieces that don't need the robot:

    offer_pose(kin, ...)            the rally arm's offer: the blade at chest height, out on the rally arm's side,
                                    the hand open to the sleeve's width + OPEN_MARGIN_M
    close_sleeve(hand)              walk in slowly, then close past contact (-0.07 rad: full effort, robot 12-15)
    width_verdict(angle, effort)    first gate: stopped by something + full effort (+ the seated angle once measured)
    PoseEstimator(kin)              second gate: the paddle's pose in the hand from one wrist colour frame
                                    (silhouette fit, numpy + OpenCV only: no GL on the Thor)
    pose_verdict(delta)             the estimate vs the model (paddle_mount_deg, paddle_out_m), in plain words
    WristRender(kin)                twin only: the rally arm's wrist camera rendered with the paddle moved
    SleeveHand(...)                 twin only: a gripper fitted to that reading, driven through ParallelGripper's own
                                    ramp / settle code (roplay.embodiment.end_effector)

Every side comes from the profile's `rally: arm:` (the right arm today); nothing here names a side.

Frames: "delta" is the paddle's offset from the model's mount, about the gripper's TCP, in the paddle's mounted tool
axes (PaddleKin's site: x = face normal, y = across the blade, z = along the handle toward the blade's tip):
    out_m      along the handle (+ = further out of the hand than the model)
    twist_deg  about the handle (grip A instead of grip B = 90)
    tilt_deg   about the across axis (the handle angled in the fingers)
    flap_deg   about the face normal (the blade turned in its own plane)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally import mount as mnt

# --- the offer -------------------------------------------------------------------------------------------------
# The blade centre relative to the rally arm's shoulder joint (base frame: x forward, y left, z up), the side sign
# taken from the arm: out = away from the body's middle. Twin (12-15, rally_stand, the G2 model): the shoulder joint sits
# 1.34 m up in the base frame; 0.25 m under it puts the blade at ~1.09 m (a standing adult's chest: ~1.1-1.3 m), 0.30 m
# forward and 0.30 m out keeps the paddle clear of the torso (the IK's 1 cm body gap) and of the table (the rally
# gate's 12 cm: it's ~0.37 m over the table top at the end line), ~0.49 m from the shoulder, inside the arm's reach
# (the IK solves it with no limit or body-gap problem). tests/test_rally_handover.py: it solves; the twin take: the
# rally gate passes it and the guarded route reaches it from the travel tuck.
OFFER_FWD_M = 0.30
OFFER_OUT_M = 0.30
OFFER_DOWN_M = 0.25
# The blade faces the person (normal out to the side, toward where they stand), handle down into the hand: the
# person holds the blade's top and pushes the sleeve down until the fingertips seat (as a paddle is held upright)
OFFER_NORMAL_OUT = 1.0  # face normal = this x the out direction (a unit vector)
OPEN_MARGIN_M = 0.015  # open to the sleeve's widest section + this (ParallelGripper.PRESHAPE_M: item + 15 mm)

# --- the sleeve and the close ------------------------------------------------------------------------------------
# The robot (12-15, robot 1, grip B, the printed sleeve ~32 mm across its flat panels, pushed into the hand to its
# stop: the user's setup rule):
#   - a close to -0.147 rad (gripper.py close-log --width 0.032: just past contact) settled at -0.143 with effort ~22.4,
#     then relaxed to ~7 and the paddle wiggled by hand;
#   - a close to -0.07 rad (well past contact) holds at the drive's full effort, ~22.4, steady at idle.
# So the take closes to CLOSE_TARGET_RAD and the gate's first test is the effort. The 150 mm/rad map reads ~21 mm for a
# 32 mm sleeve (the pads squash ~10 mm: docs/research/grip_trials_1214.md): the gate never uses a modelled width.
SLEEVE_PANEL_W_M = 0.032
CLOSE_TARGET_RAD = -0.07
HELD_EFFORT = 22.4  # the drive's full effort on the sleeve (= the spec's squeeze_effort; vendor teleop 12-14 too)
EFFORT_MIN_SHARE = 0.8  # a hold reads at least this share of HELD_EFFORT (12-15: ~7 = it wiggled; teleop 12-14: 6-9 slipped)
# The fingers stopped by something: settled at least this much more open than the command (an empty hand reaches it).
# 3 mm of reading at 150 mm/rad, twice ParallelGripper.CONTACT_LAG_M
BLOCKED_MIN_RAD = 0.003 / 0.150
# The settled angle on a seated sleeve AT CLOSE_TARGET_RAD is NOT measured yet (-0.143 was at the -0.147 close, a weaker
# squeeze). Until it is (runbook T1 logs `angle_rad`; pass `take --held-angle A` or set this), the angle is reported,
# and only "blocked + full effort" is gated. The twin assumes TWIN_HELD_ANGLE_RAD
HELD_ANGLE_RAD: Optional[float] = None
TWIN_HELD_ANGLE_RAD = -0.143
# with a reference: within 1.5 mm of reading (ParallelGripper.CONTACT_LAG_M, the drive's contact resolution)
ANGLE_TOL_RAD = 0.0015 / 0.150
# what the open fingers must pass: the panels' widest section (part.md: the wedge's back end is 4.4 mm wider than the
# fingertip line) and the open margin
OPEN_MARGIN_M = 0.015  # ParallelGripper.PRESHAPE_M: item + 15 mm
# The sleeve's sections relative to the seated fingertip line (part.md geometry; the twin's SleeveHand and the gate's
# reasons): a sleeve too far out grips further up the 5 deg wedge; a fingertip on a pocket wall (2.5 mm tall); grip A's
# T faces (28.4 vs 27.4 mm at the tips); the bare handle (25 vs 27.4)
SLEEVE_WEDGE_DEG = 5.0
POCKET_WALL_M = 0.0025
GRIP_A_EXTRA_M = 0.0284 - 0.0274
BARE_HANDLE_M = 0.025 - 0.0274
SLEEVE_BACK_EXTRA_M = 0.0318 - 0.0274

# --- the camera gate (the bars) -------------------------------------------------------------------------------
POS_BAR_M = 0.010  # the tape check's 1 cm (stage 1a), along the handle (the only position the hand leaves free)
# ... which the wrist camera can't hold in grip B: it looks along the handle at the blade edge-on, so moving the paddle
# out of the hand barely changes what it sees (twin 12-15: 1 / 2 cm out read as 6-9 mm, whatever the fit's weights;
# take_paddle_twin.py). The camera's along-handle number is reported, not gated (CAMERA_GATES_OUT); the width gate's
# wedge (1 cm out = +1.75 mm of grip) and the fallback tape check carry it
CAMERA_GATES_OUT = False
ANGLE_BAR_DEG = 5.0  # the fingertips' V free play (grip_slip.V_DEG): past it the handle isn't where the grip model
#                      holds it. The camera can hold it for the tilt (twin p90 3.5 deg with a mount error), not the rest:
TILT_BAR_DEG = 8.0  # robot 12-15: a grip the user measured good (head-depth fit: 11.1 cm out, face 3 deg off grip B,
#                     1.2 cm sideways) reads tilt 4.7 deg on the wrist frame (the fit has no sideways term: an offset
#                     shows as tilt); + the twin's p90 error 3.5 deg. ANGLE_BAR_DEG's 5 would fail that grip. The
#                     edge-on view reads tilt at about HALF its size (twin: 15 deg -> 7.5, 25 -> 13, -15 -> +5), so this
#                     catches a tilt of ~20-25 deg or more, not the grip model's 5: the twist is the camera's real check
TWIST_BAR_DEG = 20.0  # twin 12-15 (take_paddle_twin.py, 40 frames, 1 mm / 0.5 deg camera mount error): twist error
#                       median 0.9, p90 ~12 deg; grip A sits at 90. So this catches grip A and a badly cocked insert,
#                       not a few degrees (the sleeve's flats seat the twist: grip_slip's seated axis)
GRIP_A_FROM_DEG = 60.0  # twisted past this = the fingers on the handle's edges
CAMERA_GATES_FLAP = False  # the flap in the blade's plane: twin p90 9-14 deg, repeat sigma 5 deg (an edge-on sheet)
# --- the hold check -------------------------------------------------------------------------------------------
WIGGLE_RAD = 0.10  # each of the last two wrist joints out and back by this (inside the 0.3 rad/s cap: the glide)
WIGGLE_CYCLES = 2
HOLD_ANGLE_BAR_DEG = 3.0  # twist / tilt after the wiggle vs before. Twin repeat (same paddle, fresh noise): tilt
#                           3 sigma 1.0 deg; the bar sits over it, and over a pocket's 0.5 deg backlash and the seat's 1.5
#                           deg compliance (grip_slip), which a firm grip may show

DELTA_KEYS = ("out_m", "twist_deg", "tilt_deg", "flap_deg")


def side_of(cfg) -> str:
    return "r" if cfg.arm == "right" else "l"


def wrist_camera(cfg) -> str:
    return f"{cfg.arm}_wrist_color"


# --- the offer pose ---------------------------------------------------------------------------------------------
def shoulder_base(kin) -> np.ndarray:
    ik = kin.ik
    ik.cfg.update(kin.q0_full)
    sh = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()
    return ik._base().inverse().apply(sh)


def offer_target(kin) -> Tuple[np.ndarray, np.ndarray]:
    """(blade centre, face normal) of the offer, base frame."""
    out = np.array([0.0, -1.0 if kin.cfg.arm == "right" else 1.0, 0.0])
    sh = shoulder_base(kin)
    p = sh + np.array([OFFER_FWD_M, 0.0, -OFFER_DOWN_M]) + OFFER_OUT_M * out
    return p, OFFER_NORMAL_OUT * out


def offer_pose(kin, seed: Dict[str, float]):
    """(ok, arm joints, problems) for the offer (PaddleKin.solve: the IK's limits and body gap with the paddle on)."""
    p, n = offer_target(kin)
    ok, q, pe, ae, problems = kin.solve(p, n, seed)
    return ok, q, problems


def open_width() -> float:
    return SLEEVE_PANEL_W_M + SLEEVE_BACK_EXTRA_M + OPEN_MARGIN_M


def close_width() -> float:
    """The close command as a width (CLOSE_TARGET_RAD by the 150 mm/rad map)."""
    from roplay.runtime.g2.g2math import gripper_width_for_angle

    return gripper_width_for_angle(CLOSE_TARGET_RAD)


# --- the width gate ---------------------------------------------------------------------------------------------
def section_extra(case: str) -> Optional[float]:
    """What the fingertips close on, relative to a seated sleeve (m; None = nothing), per insertion case."""
    wedge = 2 * math.tan(math.radians(SLEEVE_WEDGE_DEG))
    return {"seated": 0.0, "out_1cm": wedge * 0.010, "out_2cm": wedge * 0.020, "not_seated": POCKET_WALL_M,
            "grip_a": GRIP_A_EXTRA_M, "bare": BARE_HANDLE_M, "empty": None}[case]


def close_sleeve(hand) -> Tuple[float, float]:
    """Walk the fingers in slowly (ParallelGripper's 1 mm / 40 ms ramp: no snap at a person's fingers) to RAMP_TO_M,
    just wider than the sleeve, then command CLOSE_TARGET_RAD (past contact: the drive holds at full effort). Returns
    the settled (angle rad, effort). The OmniPicker has no force or speed command: the effort is the drive's own."""
    hand._grasp_target = None
    hand._ramp_to(RAMP_TO_M)
    hand._send_width(close_width())
    hand._settled_width()
    st = hand.robot.end_effector_state(hand.name)
    return float(st.position[0]), float(st.effort[0]) if st.effort else 0.0


RAMP_TO_M = SLEEVE_PANEL_W_M + 0.003  # the slow walk ends 3 mm outside the sleeve's panels; then the close command


@dataclass
class Verdict:
    ok: bool
    say: str
    detail: dict = field(default_factory=dict)


def width_verdict(angle: Optional[float], effort: Optional[float], held_angle: Optional[float] = None,
                  tol: float = ANGLE_TOL_RAD) -> Verdict:
    """The first gate: the fingers stopped by something (settled short of the command) and squeezing at full effort;
    with a measured seated angle (held_angle, else HELD_ANGLE_RAD), the angle within tol of it too."""
    ref = held_angle if held_angle is not None else HELD_ANGLE_RAD
    d = {"angle_rad": None if angle is None else round(angle, 4), "effort": None if effort is None else round(effort, 2),
         "close_target_rad": CLOSE_TARGET_RAD, "held_angle_rad": ref, "tol_rad": round(tol, 4),
         "effort_min": round(EFFORT_MIN_SHARE * HELD_EFFORT, 1)}
    if angle is None or effort is None or angle > CLOSE_TARGET_RAD - BLOCKED_MIN_RAD:
        return Verdict(False, "My fingers closed on nothing: the paddle isn't in my hand.", d)
    if effort < EFFORT_MIN_SHARE * HELD_EFFORT:
        return Verdict(False, f"My grip is weak (effort {effort:.0f}, a firm hold reads ~{HELD_EFFORT:.0f}): the paddle "
                       "would wiggle.", d)
    if ref is None:
        return Verdict(True, f"I'm holding something firmly (angle {angle:+.3f} rad: not checked against a seated "
                       "sleeve yet).", d)
    off = angle - ref  # + = more closed (0 = closed)
    d["off_rad"] = round(off, 4)
    mm = abs(off) * 150.0  # (mm of reading by the 150 mm/rad map: the words only)
    if off > tol:
        return Verdict(False, f"My fingers closed {mm:.0f} mm further than on a seated sleeve: is the sleeve on the "
                       "handle, and is the handle between my fingertips?", d)
    if off < -tol:
        return Verdict(False, f"My fingers stopped {mm:.0f} mm wider than on a seated sleeve: push the sleeve into my "
                       "hand to its stop, fingertips in the pockets.", d)
    return Verdict(True, "My grip on the sleeve feels right.", d)


# --- the paddle's pose from the wrist camera ---------------------------------------------------------------------
def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _box_corners(size_half: np.ndarray) -> np.ndarray:
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return s * size_half


def _quat_mat(q) -> np.ndarray:
    import mujoco

    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


# blade colour on the image (HSV, OpenCV ranges: H 0-180). The twin's blade is red (0.8, 0.1, 0.1); a real paddle's
# rubber is red on one face and black on the other and the camera sees mostly its edge: SET FROM THE FIRST ROBOT
# FRAME (the take saves the frame and the mask overlay; `--blade-hsv` overrides)
BLADE_HSV = ((0, 90, 60), (10, 255, 255), (170, 90, 60), (180, 255, 255))  # two red bands (hue wraps). Robot frame
# 12-15 (grip B, edge-on, room light): the red face reads S 114-245, V 131-178, H 0-8 / 170-179; S >= 90 keeps the
# thin far edge (S 114) and leaves the white print / grey background out (S < 50)
BLADE_RECALL_WEIGHT = 0.3  # the fit's cost: 1 - Tversky(model, seen) with model-not-seen pixels weighted this much
# (seen-not-model pixels weigh 1). Robot frame 12-15: only the rubber face reads red; the blade's wooden throat near
# the handle and its shaded edge don't, so the seen blade is a part of the model's -- plain IoU then pushed the model
# 11.6 cm out to shrink it onto the red part
EST_SCALE = 0.5  # fit on a half-size image: 640 x 528 (enough for mm at ~10-25 cm; 4x fewer pixels)
FIT_STARTS_TWIST = (0.0, 90.0, -90.0, 180.0)  # starts about the handle: the fit must find grip A, not lock to B
FIT_MAX_EVALS = 220


class PoseEstimator:
    """The paddle's pose in the hand from one wrist colour image: the blade's pixels (colour) against the model's
    silhouette (the paddle's boxes projected through the wrist camera's lens), fitted over the delta. The gripper
    (fingers, flange: rigid with the camera, always in front of the blade) is masked out of both. The handle and the
    sleeve hide the blade where they are in front of it, in the model too."""

    def __init__(self, kin, finger_mask: Optional[np.ndarray] = None, blade_hsv=BLADE_HSV, scale: float = EST_SCALE):
        import mujoco

        self.kin, self.cfg = kin, kin.cfg
        if not kin.paddle_geoms:
            raise ValueError("the pose check needs the paddle's boxes (rally: paddle_model: body)")
        m = kin.m
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        cam = kin.profile.cameras[wrist_camera(self.cfg)]
        self.size = tuple(int(x) for x in cam.size)
        self.K, self.dist = tuple(cam.intrinsics), tuple(cam.distortion or ())
        cid = m.camera(wrist_camera(self.cfg)).id
        gb = m.body(f"gripper_{side_of(self.cfg)}_base_link").id
        R_gb, p_gb = d.xmat[gb].reshape(3, 3), d.xpos[gb]
        R_c = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo camera -> OpenCV (z forward)
        self.R_cam = R_gb.T @ R_c  # camera axes in the gripper base frame
        self.p_cam = R_gb.T @ (d.cam_xpos[cid] - p_gb)
        tool = kin.profile.arms[self.cfg.arm].end_effector
        st = m.site(f"{tool}_tcp").id
        self.tcp = R_gb.T @ (d.site_xpos[st] - p_gb)
        ps = m.site("paddle").id
        self.R_site = R_gb.T @ d.site_xmat[ps].reshape(3, 3)  # the mounted tool axes (x normal, y across, z handle)
        self.parts = []
        for name in kin.paddle_geoms:
            g = m.geom(name).id
            half = m.geom_size[g].copy()
            if name.endswith("_blade"):  # what reads blade-coloured: the rubber face, a sheet (not the 12 mm box's edge)
                half[2] = min(half[2], RUBBER_SHEET_M / 2)
            self.parts.append((name.split("_", 1)[1], m.geom_pos[g].copy(), _quat_mat(m.geom_quat[g]), _box_corners(half)))
        self.scale = scale
        self.wh = (int(round(self.size[0] * scale)), int(round(self.size[1] * scale)))
        self.finger = None if finger_mask is None else self._small(finger_mask)
        self.blade_hsv = blade_hsv
        self.roi = self._roi()

    def _roi(self) -> np.ndarray:
        """Where the blade can be at all: the model's blade over ROI_OUT_M along the handle and every ROI_TWISTS twist,
        grown by ROI_GROW_PX. Blade-coloured pixels elsewhere (a red shirt behind the hand) are not the blade."""
        import cv2

        w, h = self.wh
        roi = np.zeros((h, w), np.uint8)
        for out in ROI_OUT_M:
            for tw in ROI_TWISTS:
                mm = self.model_mask({"out_m": out, "twist_deg": tw}, occlude=False)
                if mm is not None:
                    roi |= mm
        k = 2 * ROI_GROW_PX + 1
        return cv2.dilate(roi, np.ones((k, k), np.uint8)) > 0

    # geometry
    def parts_at(self, delta: Dict[str, float]) -> List[Tuple[str, np.ndarray]]:
        """Every paddle box's corners (gripper base frame) with the paddle moved by delta about the TCP."""
        x, y, z = self.R_site[:, 0], self.R_site[:, 1], self.R_site[:, 2]
        Rd = _rot(z, delta.get("twist_deg", 0.0)) @ _rot(y, delta.get("tilt_deg", 0.0)) @ _rot(x, delta.get("flap_deg", 0.0))
        shift = delta.get("out_m", 0.0) * z
        out = []
        for name, pos, R, c in self.parts:
            pts = (c @ R.T) + pos
            out.append((name, (pts - self.tcp) @ Rd.T + self.tcp + shift))
        return out

    def project(self, pts_gb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        from roplay.perception.camera import distort

        c = (pts_gb - self.p_cam) @ self.R_cam
        z = c[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = distort(c[:, :2] / z[:, None], self.dist)
        fx, fy, cx, cy = self.K
        return np.stack([fx * xy[:, 0] + cx, fy * xy[:, 1] + cy], 1) * self.scale, z

    def model_mask(self, delta: Dict[str, float], occlude: bool = True) -> Optional[np.ndarray]:
        import cv2

        w, h = self.wh
        blade = np.zeros((h, w), np.uint8)
        occ = np.zeros((h, w), np.uint8)
        for name, pts in self.parts_at(delta):
            uv, z = self.project(pts)
            if np.any(z <= 0.01):
                return None  # part of the paddle behind the lens: not a pose the hand can hold
            hull = cv2.convexHull(np.round(uv * 4).astype(np.int32))
            cv2.fillConvexPoly(blade if name == "blade" else occ, hull, 1, lineType=cv2.LINE_8, shift=2)
        if not occlude:
            return blade
        blade[occ > 0] = 0  # the handle / sleeve in front of the blade (they sit between it and the camera)
        if self.finger is not None:
            blade[self.finger] = 0
        return blade

    # the image
    def _small(self, img: np.ndarray) -> np.ndarray:
        import cv2

        interp = cv2.INTER_NEAREST if img.dtype == bool or img.ndim == 2 else cv2.INTER_AREA
        out = cv2.resize(img.astype(np.uint8) if img.dtype == bool else img, self.wh, interpolation=interp)
        return out.astype(bool) if img.dtype == bool else out

    def blade_mask(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        hsv = cv2.cvtColor(self._small(rgb), cv2.COLOR_RGB2HSV)
        lo1, hi1, lo2, hi2 = (np.array(x, np.uint8) for x in self.blade_hsv)
        m = (cv2.inRange(hsv, lo1, hi1) | cv2.inRange(hsv, lo2, hi2)) > 0
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        if self.finger is not None:
            m &= ~self.finger
        return m & self.roi

    # the fit
    def _cost(self, v: np.ndarray, obs: np.ndarray, n_obs: int) -> float:
        mm = self.model_mask(dict(zip(DELTA_KEYS, (v[0] * 1e-3, v[1], v[2], v[3]))))
        if mm is None:
            return 2.0
        mb = mm.astype(bool)
        inter = int(np.count_nonzero(mb & obs))
        miss_model = int(np.count_nonzero(mb)) - inter  # the model's blade where no blade colour is seen
        return 1.0 - inter / max(inter + (n_obs - inter) + BLADE_RECALL_WEIGHT * miss_model, 1)

    def estimate(self, rgb: np.ndarray) -> dict:
        """{delta, iou, blade_px, ms} from one frame. delta None when the blade isn't seen (too few pixels)."""
        import time

        from scipy.optimize import minimize

        t0 = time.perf_counter()
        obs = self.blade_mask(rgb)
        n_obs = int(np.count_nonzero(obs))
        res = {"blade_px": n_obs, "delta": None, "iou": 0.0}
        if n_obs < MIN_BLADE_PX:
            res["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
            return res
        best = None
        for tw in FIT_STARTS_TWIST:  # coarse: the start nearest the image
            v0 = np.array([0.0, tw, 0.0, 0.0])
            c = self._cost(v0, obs, n_obs)
            if best is None or c < best[0]:
                best = (c, v0)
        # units: mm and degrees (alike in size near the answer: 1 mm ~ 1 deg of blade motion at ~10 cm)
        r = minimize(self._cost, best[1], args=(obs, n_obs), method="Nelder-Mead",
                     options={"maxfev": FIT_MAX_EVALS, "xatol": 0.1, "fatol": 1e-4,
                              "initial_simplex": best[1] + np.vstack([np.zeros(4), np.diag([6.0, 6.0, 6.0, 6.0])])})
        v = r.x
        tw = (v[1] + 90.0) % 180.0 - 90.0  # the blade is symmetric about the handle: twist 0 and 180 look alike
        res.update(delta={"out_m": round(float(v[0]) * 1e-3, 4), "twist_deg": round(float(tw), 2),
                          "tilt_deg": round(float(v[2]), 2), "flap_deg": round(float(v[3]), 2)},
                   iou=round(1.0 - float(r.fun), 3), evals=int(r.nfev),
                   ms=round((time.perf_counter() - t0) * 1e3, 1))
        return res

    def overlay(self, rgb: np.ndarray, delta: Optional[Dict[str, float]]) -> np.ndarray:
        """The image (half size) with the blade pixels in green and the fitted model's outline in blue: saved by the
        take so a person can see what the check saw."""
        import cv2

        img = self._small(rgb).copy()
        img[self.blade_mask(rgb)] = (0.5 * img[self.blade_mask(rgb)] + [0, 127, 0]).astype(np.uint8)
        for dl, col in (({}, (255, 255, 0)), (delta, (0, 0, 255))):
            if dl is None:
                continue
            mm = self.model_mask(dl)
            if mm is not None:
                cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, col, 1)
        return img


RUBBER_SHEET_M = 0.002  # the blade as the camera's colour sees it: the rubber face, ~2 mm (the edge is wood / black)
ROI_OUT_M = (-0.03, 0.0, 0.03)  # the region of interest spans the paddle this far in / out of the hand (3x the bar)
ROI_TWISTS = tuple(range(0, 360, 30))  # every twist about the handle (grip A, back to front)
ROI_GROW_PX = 25  # grown by this (half-size px: ~1.5 cm at the blade): tilts / flaps up to ~10 deg stay inside
MIN_BLADE_PX = 150  # on the half-size image: fewer blade pixels = the blade isn't seen (twin: ~2-6k when held)


def _fold(tw: float) -> float:
    return (tw + 90.0) % 180.0 - 90.0


def pose_verdict(est: dict, twist_bar: float = TWIST_BAR_DEG, tilt_bar: float = TILT_BAR_DEG) -> Verdict:
    """The second gate, in plain words: the estimated paddle vs the model. Gated: the twist about the handle (grip A is
    90 off) and the tilt in the fingers, the two the camera reads well (twin study); the along-handle position and the
    flap in the blade's plane are reported (CAMERA_GATES_OUT, CAMERA_GATES_FLAP)."""
    dl = est.get("delta")
    if dl is None:
        return Verdict(False, "My wrist camera can't see the paddle's blade: I can't check the grip.", {"est": est})
    d = {"est": est, "bars": {"twist_deg": twist_bar, "tilt_deg": tilt_bar}}
    tw, ti = abs(_fold(dl["twist_deg"])), abs(dl["tilt_deg"])
    if tw > GRIP_A_FROM_DEG:
        return Verdict(False, f"The paddle is turned {tw:.0f} degrees in my hand: my fingers are on the handle's edges "
                       "(grip A), not on its flat faces (grip B).", d)
    if tw > twist_bar:
        return Verdict(False, f"The paddle is {tw:.0f} degrees twisted about the handle.", d)
    if ti > tilt_bar:
        return Verdict(False, f"The paddle is {ti:.0f} degrees tilted in my fingers.", d)
    if CAMERA_GATES_OUT and abs(dl["out_m"]) > POS_BAR_M:
        return Verdict(False, f"The paddle is {abs(dl['out_m']) * 100:.1f} cm off along the handle.", d)
    if CAMERA_GATES_FLAP and abs(dl["flap_deg"]) > ANGLE_BAR_DEG:
        return Verdict(False, f"The paddle is {abs(dl['flap_deg']):.0f} degrees turned in its own plane.", d)
    return Verdict(True, f"The paddle sits square in my hand (twist {tw:.0f}, tilt {ti:.0f} degrees).", d)


def hold_verdict(before: dict, after: dict, angle_bar: float = HOLD_ANGLE_BAR_DEG) -> Verdict:
    """The hold check: the paddle's twist and tilt after the wiggle vs before it (the camera's steady numbers)."""
    a, b = before.get("delta"), after.get("delta")
    if a is None or b is None:
        return Verdict(False, "I lost sight of the blade during the hold check.", {"before": before, "after": after})
    dtw = abs(_fold(b["twist_deg"] - a["twist_deg"]))
    dti = abs(b["tilt_deg"] - a["tilt_deg"])
    d = {"twist_moved_deg": round(dtw, 2), "tilt_moved_deg": round(dti, 2), "bar_deg": angle_bar,
         "out_moved_m (not gated)": round(abs(b["out_m"] - a["out_m"]), 4)}
    if max(dtw, dti) > angle_bar:
        return Verdict(False, f"The paddle turned {max(dtw, dti):.0f} degrees in my hand when I wiggled it: the grip "
                       "isn't firm.", d)
    return Verdict(True, "The paddle stayed put when I wiggled it.", d)


def wiggle_path(q: Dict[str, float], joints: Sequence[str], profile=None, amp: float = WIGGLE_RAD,
                cycles: int = WIGGLE_CYCLES) -> List[Dict[str, float]]:
    """Joint waypoints: each of `joints` out by +a, -a and back, `cycles` times (Rally.glide plays them at the cap, the
    person check every tick). With the profile, a joint's a is cut to its room inside the safe range (less
    WIGGLE_LIMIT_MARGIN_RAD), and the whole wiggle halved until every pose passes the position rules (the wrist sum
    rule too); a joint left under WIGGLE_MIN_RAD sits still. [] if nothing can wiggle."""
    amps = {j: amp for j in joints}
    if profile is not None:
        from roplay.robot.safety import position_violations

        for j in joints:
            lo, hi = profile.safe_range(j)
            amps[j] = min(amp, hi - q[j] - WIGGLE_LIMIT_MARGIN_RAD, q[j] - lo - WIGGLE_LIMIT_MARGIN_RAD)
        for _ in range(WIGGLE_HALVINGS + 1):
            amps = {j: a for j, a in amps.items() if a >= WIGGLE_MIN_RAD}
            if all(not position_violations(profile, {**q, **{j: q[j] + s * a for j, a in amps.items()}})
                   for s in (1.0, -1.0)):
                break
            amps = {j: a / 2 for j, a in amps.items()}
        else:
            return []
    if not amps:
        return []
    path = []
    for _ in range(cycles):
        for s in (1.0, -1.0):
            path.append({**q, **{j: q[j] + s * a for j, a in amps.items()}})
    path.append(dict(q))
    return path


WIGGLE_LIMIT_MARGIN_RAD = 0.02  # a wiggling joint keeps this inside its safe range
WIGGLE_MIN_RAD = 0.03  # less than this and the joint sits still (the paddle's load barely changes)
WIGGLE_HALVINGS = 3


def wiggle_joints(kin) -> List[str]:
    """The last two wrist joints of the rally arm (the hand turns; the paddle swings little)."""
    return list(kin.joints[-2:])


# --- twin only: the wrist camera and a sleeve-gripping hand ------------------------------------------------------
class WristRender:
    """The rally arm's wrist colour camera in the twin (the paddle IK's model: the G2 meshes, the paddle's boxes),
    through the profile's lens, with the paddle moved by a delta (the true grip) and the camera mount off by a
    calibration error. The camera's own housing mesh is hidden (the lens sits inside it)."""

    BLADE_RGBA = (0.80, 0.10, 0.10, 1.0)
    HANDLE_RGBA = (0.85, 0.72, 0.50, 1.0)  # wood
    SLEEVE_RGBA = (0.15, 0.15, 0.15, 1.0)  # black TPU
    HIDE_GROUP = 5

    def __init__(self, profile, cfg, body_q: Optional[Dict[str, float]] = None):
        import mujoco

        from roplay.rally.paddle import PaddleKin
        from roplay.sim import gl
        from roplay.sim.sensors import _lens_map

        bx, by, _ = cfg.paddle_blade_box_m  # the blade rendered as its red rubber face (a sheet): a real blade's edge
        cfg = cfg.model_copy(update={"paddle_blade_box_m": (bx, by, RUBBER_SHEET_M)})  # isn't red (robot frame 12-15)
        self.kin = PaddleKin(profile, cfg, body_q)  # a private copy: its model is changed for rendering
        m = self.kin.m
        self.cam = wrist_camera(cfg)
        cid = m.camera(self.cam).id
        spec = profile.cameras[self.cam]
        self.lens = _lens_map(m, spec, cid)
        W, H = (int(x) for x in m.cam_resolution[cid])
        m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
        self.ren = gl.renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0  # collision hulls
        self.opt.geomgroup[self.HIDE_GROUP] = 0
        side = side_of(cfg)
        self.finger_bodies = set()
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if "camera_link" in b:
                m.geom_group[g] = self.HIDE_GROUP
            if b.startswith(f"gripper_{side}_") or b in (f"arm_{side}_end_link", f"arm_{side}_link7"):
                self.finger_bodies.add(g)
        self.pg = {n.split("_", 1)[1]: m.geom(n).id for n in self.kin.paddle_geoms}
        for name, g in self.pg.items():
            m.geom_rgba[g] = {"blade": self.BLADE_RGBA, "handle": self.HANDLE_RGBA}.get(name, self.SLEEVE_RGBA)
            m.geom_matid[g] = -1
        self.pos0 = {g: m.geom_pos[g].copy() for g in self.pg.values()}
        self.quat0 = {g: m.geom_quat[g].copy() for g in self.pg.values()}
        self.cam_pos0, self.cam_quat0 = m.cam_pos[cid].copy(), m.cam_quat[cid].copy()
        self.cid = cid
        self.est = PoseEstimator(self.kin)  # its geometry, for the paddle's moved boxes

    def set_paddle(self, delta: Dict[str, float]) -> None:
        import mujoco

        m, e = self.kin.m, self.est
        x, y, z = e.R_site[:, 0], e.R_site[:, 1], e.R_site[:, 2]
        Rd = _rot(z, delta.get("twist_deg", 0.0)) @ _rot(y, delta.get("tilt_deg", 0.0)) @ _rot(x, delta.get("flap_deg", 0.0))
        for g in self.pg.values():
            p = (self.pos0[g] - e.tcp) @ Rd.T + e.tcp + delta.get("out_m", 0.0) * z
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (Rd @ _quat_mat(self.quat0[g])).flatten())
            m.geom_pos[g], m.geom_quat[g] = p, q

    def show_paddle(self, on: bool) -> None:
        """Twin case "empty": the hand closed on nothing (no paddle in the picture)."""
        for g in self.pg.values():
            self.kin.m.geom_group[g] = 0 if on else self.HIDE_GROUP

    def set_mount_error(self, dpos: np.ndarray, drot_deg: np.ndarray) -> None:
        """The camera off its factory mount (the twin's what-if: the calibration's own error)."""
        import mujoco

        m = self.kin.m
        m.cam_pos[self.cid] = self.cam_pos0 + np.asarray(dpos, float)
        q = np.zeros(4)
        ang = float(np.linalg.norm(drot_deg))
        if ang > 0:
            mujoco.mju_axisAngle2Quat(q, np.asarray(drot_deg, float) / ang, math.radians(ang))
        else:
            q = np.array([1.0, 0, 0, 0])
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, self.cam_quat0)
        m.cam_quat[self.cid] = out

    def render(self, q_arm: Dict[str, float], seg: bool = False) -> np.ndarray:
        import mujoco

        d = self.kin.posed(q_arm)
        mujoco.mj_camlight(self.kin.m, d)
        if seg:
            self.ren.enable_segmentation_rendering()
        self.ren.update_scene(d, camera=self.cam, scene_option=self.opt)
        img = self.ren.render()
        if seg:
            self.ren.disable_segmentation_rendering()
            return img
        return self.lens(img)

    def finger_mask(self, q_arm: Dict[str, float]) -> np.ndarray:
        """Pixels where the rally arm's gripper / wrist is in front (rigid with the camera): masked out of the fit."""
        seg = self.render(q_arm, seg=True)
        ids = seg[..., 0].astype(int)
        typ = seg[..., 1]
        import mujoco

        mask = (typ == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ids, list(self.finger_bodies - set(self.pg.values())))
        return self.lens(mask.astype(np.uint8) * 255, nearest=True) > 0


class SleeveHand:
    """Twin stand-in for one gripper (the Robot methods ParallelGripper uses), fitted to the robot's 12-15 reading: with
    a sleeve between the fingers and a command narrower than it, the fingers settle at the seated reading
    (TWIN_HELD_ANGLE_RAD) shifted by the section's difference from a seated sleeve, squeezing at HELD_EFFORT (the pads absorb
    the rest); with nothing, they reach the command at REST_EFFORT. Fingers move at FINGER_SPEED; readings carry
    READING_SIGMA_M. Its own clock (`t`): the take adds it to the robot time."""

    FINGER_SPEED_M_S = 0.10  # ParallelGripper: the OmniPicker moves ~0.1 m/s (0.5 s open -> 45 mm, robot 12-01)
    REST_EFFORT = 0.8  # home.HOLDING_EFFORT: an empty hand rests at 0.2-1.3
    READING_SIGMA_M = 0.0003  # reading noise per sample: ASSUMED (the drive's readback steps; unmeasured)

    def __init__(self, profile, tool: str, extra_m: Optional[float], seed: int = 0, start_width: float = 0.0):
        from roplay.robot.interface import EndEffectorState

        self.profile, self.tool, self.spec = profile, tool, profile.end_effectors[tool]
        self.extra = extra_m
        self.rng = np.random.default_rng(seed)
        self.w = start_width
        self.cmd = start_width
        self.t = 0.0
        self._State = EndEffectorState
        self.commands: List[float] = []

    def _block(self) -> Optional[float]:
        if self.extra is None:
            return None
        return self.spec.width_for_command(TWIN_HELD_ANGLE_RAD) + self.extra

    def _blocked(self) -> bool:
        b = self._block()  # the sleeve is ~10 mm wider than its reading: a command under SLEEVE_PANEL_W_M is blocked
        return b is not None and self.cmd < SLEEVE_PANEL_W_M + self.extra

    def command_end_effector(self, name: str, command: Sequence[float]) -> None:
        self.cmd = self.spec.width_for_command(float(command[0]))
        self.commands.append(self.cmd)

    def wait(self, dt: float) -> None:
        self.t += dt
        step = self.FINGER_SPEED_M_S * dt
        target = self._block() if self._blocked() else self.cmd
        self.w = target if abs(target - self.w) <= step else self.w + math.copysign(step, target - self.w)

    def end_effector_state(self, name: str):
        held = self._blocked() and abs(self.w - self._block()) < 1e-6
        eff = HELD_EFFORT if held else self.REST_EFFORT
        w = self.w + float(self.rng.normal(0.0, self.READING_SIGMA_M))
        return self._State([self.spec.command_for_width(w)], [eff])


# the twin's insertion cases: (what the fingers close on: section_extra's key, the paddle's true delta, paddle seen)
TWIN_CASES = {
    "seated": ("seated", {}, True),
    "grip_a": ("grip_a", {"twist_deg": 90.0}, True),
    "out_1cm": ("out_1cm", {"out_m": 0.010}, True),
    "out_2cm": ("out_2cm", {"out_m": 0.020}, True),
    "not_seated": ("not_seated", {"flap_deg": 2.0}, True),  # a fingertip on a pocket wall: the blade cocks a little
    "bare": ("bare", {}, True),  # no sleeve on the handle
    "empty": ("empty", {}, False),  # nothing in the hand
}
SHOULD_PASS = ("seated",)
