"""How AgiBot World operators grip each kind of item, measured from G2 pick steps (no object poses).

For one pick step (roplay.learn.abw.PickSeg):
1. **Close**: the first frame in the step where the commanded gripper passes half closed. In this
   data 0 = open and -0.91 = closed (the opposite end from our robot's command, which is 0 closed ..
   -0.785 open); the jaws' width is taken as linear, 120 mm open (`width_mm`). Checked on the small
   Coke bottle (about 60 mm): it stalls at -0.45 -> 61 mm.
2. **Stall**: the measured gripper position 0.5-1.0 s after the close (what the item left between
   the jaws) and the opening just before the close. Regrasps = how many times the gripper opened
   again after closing inside the step (a regrasp = the first try didn't take).
3. **Hand at the close**: the measured end pose in the robot base frame, pushed TCP_OFFSET (0.22 m,
   fitted on the data, see below) along the end frame's z axis to the grasp point. The jaws close
   along end y (the wrist camera's image x is end y in every frame: it looks between the fingers). Approach tilt = angle of
   the gripper's pointing axis from straight down (0 = top grasp, 90 = horizontal side grasp).
4. **The item, without a pose label** (`item_at_hand`): head depth at the step's first frame (the
   hand is still away), back-projected into the robot frame with the head camera pose from the state
   vector; the table is the dominant flat height around where the hand will close; the item is the
   connected raised blob nearest to the gripper centre at the close. AgiBot's VLM bbox is only used
   as an agreement check (its boxes are sometimes on the wrong thing). Gives the item's centre, height and footprint (PCA long /
   short side), so the grip is expressed relative to the item: offset of the gripper centre from the
   item centre, grasp height as a fraction of the item's height, the jaw-closing axis against the
   item's long axis.
Everything is a measurement with noise (depth ~1 cm at 1 m); the numbers are distributions over
many operators, not one grasp.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from roplay.learn import abw

CLOSED = -0.91  # the data's fully-closed gripper position
OPEN_MM = 120.0  # jaw opening at 0 (assumed = our OmniPicker's max_width_m)
# end frame -> grasp point along end z. Fitted, not AgiBot's 0.15 (their affordance annotations'
# gripper_offset_m, which lands on the gripper body in the head image): the centres of 26 paper balls
# (compact, grasped in the middle) sit 0.238 m along the axis (IQR 0.229-0.242), bottles 0.218,
# bags 0.250; drawn on the head image, 0.20 is at the fingertips. 0.22 splits the difference.
TCP_OFFSET = 0.22


def width_mm(p: float) -> float:
    return float(OPEN_MM * (1.0 - min(1.0, max(0.0, p / CLOSED))))


def close_frame(cmd: np.ndarray, start: int, end: int) -> Optional[int]:
    seg = cmd[start:end]
    hit = np.nonzero(seg < CLOSED / 2)[0]
    return int(start + hit[0]) if len(hit) else None


def regrasps(meas: np.ndarray, start: int, end: int) -> int:
    """Times the gripper re-opened (past 1/4 closed -> back above 1/8) after closing in the step."""
    n, closed = 0, False
    for p in meas[start:end]:
        if p < CLOSED * 0.5:
            closed = True
        elif closed and p > CLOSED * 0.15:
            n, closed = n + 1, False
    return n


def backproject(depth_mm: np.ndarray, K: np.ndarray, cam_T: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v, u = np.nonzero(mask & (depth_mm > 0))
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z, np.ones_like(z)], 1)
    return (cam_T @ pc.T).T[:, :3]


def project(p: np.ndarray, K: np.ndarray, cam_T: np.ndarray) -> np.ndarray:
    pc = np.linalg.inv(cam_T) @ np.r_[p, 1.0]
    uv = K @ pc[:3]
    return uv[:2] / uv[2]


DEPTH_IN_COLOR = (-0.02, 0.0, 0.02)  # depth camera origin in the head colour frame (m): fitted on 111 frames of task_87262 (the measured gripper vs the depth cloud: median gap 12 mm at 0, 7 mm with this; our robot: 2.4 cm baseline)


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)


def item_at_hand(depth_mm, K, cam_T, tcp, box_px=None, step=2, hands=None, Kc=None) -> Optional[Dict]:
    """The item the hand closes on, from a head depth frame taken before the hand got there.

    The support is the most common height (1 cm bins) under and around the hand (within 0.35 m);
    'raised' pixels stand 8 mm-0.40 m above it with no depth jump > 3 cm to a neighbour; the item is
    the 8-connected raised component that comes closest (< 6 cm, horizontally) to the gripper centre
    at the close. box_px (the annotated 2-D box) is only checked for agreement, not used to cut."""
    from scipy import ndimage

    d = depth_mm[::step, ::step].astype(np.float64) / 1000.0
    Ks = K.copy()
    Ks[:2] /= step
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    z = d
    dx, dy, dz = DEPTH_IN_COLOR
    pc = np.stack([(u - Ks[0, 2]) * z / Ks[0, 0] + dx, (v - Ks[1, 2]) * z / Ks[1, 1] + dy, z + dz, np.ones_like(z)], -1)
    P = pc @ cam_T.T
    valid = d > 0.1
    if hands is not None:  # drop the robot's own grippers and forearms (flange -0.35..+0.20 m along z)
        for Hh in hands:
            valid &= _seg_dist(P[..., :3], Hh[:3, 3] - 0.35 * Hh[:3, 2], Hh[:3, 3] + 0.20 * Hh[:3, 2]) > 0.07
    dxy = np.linalg.norm(P[..., :2] - tcp[:2], axis=-1)
    near = valid & (dxy < 0.35) & (P[..., 2] < tcp[2] + 0.02)
    if near.sum() < 100:
        return None
    zr = P[..., 2][near]
    hist, edges = np.histogram(zr, bins=np.arange(zr.min(), zr.max() + 0.02, 0.01))
    i = int(np.argmax(hist))
    sel = zr[(zr >= edges[i] - 0.01) & (zr <= edges[i + 1] + 0.01)]
    table_z = float(np.median(sel))
    if hist[i] < 50:
        return None
    jump = np.zeros_like(valid)
    jump[:, 1:] |= np.abs(np.diff(d, axis=1)) > 0.03
    jump[1:, :] |= np.abs(np.diff(d, axis=0)) > 0.03
    hz = P[..., 2] - table_z
    raised = valid & (hz > 0.008) & (hz < 0.40) & (dxy < 0.35) & ~jump
    lab, n = ndimage.label(raised, structure=np.ones((3, 3)))
    if n == 0:
        return None
    cand = raised & (dxy < 0.08)
    if not cand.any():
        return None
    ids, counts = np.unique(lab[cand], return_counts=True)
    k = int(ids[np.argmax(counts)])
    m = lab == k
    pts = P[m][:, :3]
    if len(pts) < 10:
        return None
    top = float(np.percentile(pts[:, 2], 95))
    xy = pts[:, :2]
    c = np.median(xy, axis=0)
    ev, evec = np.linalg.eigh(np.cov((xy - c).T)) if len(xy) > 2 else (np.ones(2), np.eye(2))
    major = evec[:, 1]
    proj = (xy - c) @ evec
    ext = np.percentile(proj, 95, axis=0) - np.percentile(proj, 5, axis=0)
    in_box = None
    if box_px is not None:
        pcam = (np.linalg.inv(cam_T) @ np.c_[pts, np.ones(len(pts))].T)[:3]
        kc = Kc if Kc is not None else K
        uu, vv = (kc[0, 0] * pcam[0] / pcam[2] + kc[0, 2]), (kc[1, 1] * pcam[1] / pcam[2] + kc[1, 2])
        in_box = float(np.mean((uu >= box_px[0]) & (uu <= box_px[2]) & (vv >= box_px[1]) & (vv <= box_px[3])))
    return {"centre": [float(c[0]), float(c[1]), float((table_z + top) / 2)], "table_z": table_z,
            "height": top - table_z, "long": float(ext[1]), "short": float(ext[0]),
            "major_axis": [float(major[0]), float(major[1])], "n_px": int(m.sum()),
            "share_in_bbox": in_box, "too_big": bool(ext[1] > 0.35)}


def grip_of(seg: "abw.PickSeg", state: np.ndarray, action: np.ndarray, f: Dict, fa: Dict, K: np.ndarray,
            depth_at=None, Kd: Optional[np.ndarray] = None) -> Optional[Dict]:
    """One pick step -> its grip record. depth_at(frame) -> uint16 HxW head depth (mm) or None.
    K: head colour intrinsics (for the bbox check), Kd: head depth intrinsics (the depth is not
    registered to colour; it sits ~2 cm beside it, DEPTH_IN_COLOR)."""
    if seg.arm not in ("left", "right"):
        return None
    a = 0 if seg.arm == "left" else 1
    cmd = action[:, fa[f"action/{seg.arm}_effector/position"][0]]
    meas = state[:, f[f"state/{seg.arm}_effector/position"][0]]
    end = min(seg.end, len(state))
    tc = close_frame(cmd, seg.start, end)
    if tc is None:
        return {"ok": False, "why": "no close in step"}
    t_open = max(seg.start, tc - 3)
    w0, w1 = int(min(len(state) - 1, tc + 15)), int(min(len(state), tc + 30))
    stall = float(np.median(meas[w0:w1])) if w1 > w0 else float(meas[-1])
    H = abw.hand_poses(state[[tc]], f)[0, a]
    z_axis = H[:3, 2]
    tcp = H[:3, 3] + z_axis * TCP_OFFSET
    tilt = float(np.degrees(np.arccos(np.clip(-z_axis[2], -1, 1))))
    # pre-close motion: where the gripper centre came from in the last 0.5 s
    Hp = abw.hand_poses(state[[max(seg.start, tc - 15)]], f)[0, a]
    move = tcp - (Hp[:3, 3] + Hp[:3, 2] * TCP_OFFSET)
    rec = {"ok": True, "close_frame": tc, "open_mm": width_mm(float(meas[t_open])), "stall_mm": width_mm(stall),
           "stall_raw": stall, "regrasps": regrasps(meas, seg.start, end), "tilt_deg": tilt,
           "tcp": tcp.tolist(), "end_pos": H[:3, 3].tolist(), "end_z": z_axis.tolist(),
           "approach_move_m": move.tolist(),
           "jaw_axis": H[:3, 1].tolist(),  # finger-closing axis = end y
           "jaws_apart_after": width_mm(float(meas[end - 1])) > 3.0}  # thin items (bags) close fully and still hold
    if depth_at is None:
        return rec
    f0 = seg.start
    d = depth_at(f0)
    if d is None:
        return rec
    cam = abw.head_camera(state[[f0]], f)[0]
    box = None
    if seg.bbox and seg.bbox_frame is not None and abs(seg.bbox_frame - f0) < 15:
        box = np.array(seg.bbox) * [d.shape[1], d.shape[0], d.shape[1], d.shape[0]]
    hands = abw.hand_poses(state[[f0]], f)[0]
    it = item_at_hand(d, Kd if Kd is not None else K, cam, tcp, box, hands=hands, Kc=K)
    if not it or it["too_big"]:
        rec["item"] = None
        rec["item_why"] = "too big (merged)" if it else "nothing raised at the hand"
        return rec
    rec["item"] = it
    # where along the gripper's pointing axis the item centre lies (s* = closest approach from the
    # end flange): the data's own estimate of the grasp point, independent of TCP_OFFSET
    rec["axis_s_m"] = float((c_ := np.array(it["centre"]) - H[:3, 3]) @ z_axis)
    rec["axis_miss_mm"] = float(np.linalg.norm(c_ - rec["axis_s_m"] * z_axis) * 1000)
    c = np.array(it["centre"])
    maj = np.array(it["major_axis"] + [0.0])
    mnr = np.array([-maj[1], maj[0], 0.0])
    off = tcp - c
    rec["off_long_mm"] = float(off @ maj * 1000)
    rec["off_short_mm"] = float(off @ mnr * 1000)
    rec["off_xy_mm"] = float(np.linalg.norm(off[:2]) * 1000)
    rec["grasp_height_frac"] = float((tcp[2] - it["table_z"]) / max(0.01, it["height"]))
    rec["tcp_above_top_mm"] = float((tcp[2] - it["table_z"] - it["height"]) * 1000)
    jaw = np.array(rec["jaw_axis"])
    jh = jaw[:2] / max(1e-6, np.linalg.norm(jaw[:2]))
    rec["jaw_vs_long_deg"] = float(np.degrees(np.arccos(abs(float(jh @ maj[:2])))))
    return rec
