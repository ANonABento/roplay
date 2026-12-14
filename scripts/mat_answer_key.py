"""The answer key for a capture on the printed mat (roplay/perception/fiducial_mat.py), from the mat itself: no tape.

    P=.venv/bin/python
    $P scripts/mat_answer_key.py data/robot/capture_1211 --out out/capture_1211/key      # answers.yaml + mat.json + pictures

For every frame the head colour image alone locates each A4 sheet (its ArUco markers, PnP with the profile's head
colour intrinsics and lens); the head camera's pose from the frame's joints + the profile's mounts (the eyes' own
chain, scene.head_cameras) puts the sheets in the robot frame. A frame's view (the head not moved between frames: one
layout's frames + the sweep's straight-ahead look; each side look is its own view) gets one pose per sheet from all of
its frames' markers together (markers reprojecting > OUTLIER_PX off are dropped: wrong ids, a marker half under an
item). The item's centre is its spot's cross (`spots()`), the layout list below says which.

Key (scripts/stage_sweep.py's format):
    origin_m  the mat's centre (mean of the sheet centres) in the robot frame, per view
    at        cm from that origin to the item's cross, along the robot's axes (x ahead, y left): the spot in its
              sheet's pose, so the mat's yaw is in it (reported per view in mat.json)
    layout    the layout, or <layout>/<side view> for a side look (its own origin: the chain at that head yaw)
    items     a pixel on each item: its cross at half the item's height, projected with the same camera
    kinds     what each item is: shape + sizes (cm). Known sizes below; the rest from scripts/item_photo_sizes.py's
              sizes.yaml when given (--sizes)
Extra keys the sweep ignores: at_spot (the label), range_m (camera to the item's centre), view.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUTLIER_PX = 2.5  # a marker whose corners reproject further than this (rms) off its sheet's fit is dropped
SHEET_RMS_MAX = 1.5  # px: a sheet's fit worse than this in one frame is not used (a wrong id, a flipped pose)

# The 12-11 capture (user's list; "lying" = on its side, else standing). L09 was set up wrong: L09b replaces it.
LAYOUTS_1211: Dict[str, Dict[str, str]] = {
    "L01": {"coke can": "C3"},  # listed as C2; every L01 image shows it on C3 (7.5 cm right)
    "L02": {"rubiks cube": "A5"},
    "L03": {"coke can": "A1", "rubiks cube": "B3", "paper cup": "D5", "clear bottle": "C4"},
    "L04": {"flashlight lying": "D2", "yellow ball": "C3", "black sock": "B2", "long screw": "A5"},
    "L05": {"coke can": "D1", "rubiks cube": "D6", "paper cup": "C1", "yellow ball": "C6"},
    "L06": {"coke can": "B2", "rubiks cube": "B3", "paper cup": "A2"},
    "L07": {"clear bottle": "D2", "white ball": "C5", "long screw": "C2", "flashlight standing": "B5"},
    "L08": {"coke can": "A3", "rubiks cube": "C1", "paper cup": "D3", "clear bottle": "B1", "black sock": "D5",
            "yellow ball": "B6"},
    "L09b": {"coke can": "A2", "rubiks cube": "B3", "paper cup": "D5", "clear bottle": "C4"},
    "L10": {"coke can": "A1", "rubiks cube": "A3", "paper cup": "B1", "black sock": "B3"},
}
NOTES_1211 = {"L09b": "replaces L09 (set up wrong); the cube turned 45 deg",
              "L01": "the can was listed on C2; the images show it on C3, keyed there"}

# What each item is. Sizes by spec (cm) where known; measured ones come from --sizes (item_photo_sizes.py).
KINDS: Dict[str, Dict] = {
    "coke can": dict(shape="cylinder", diameter_cm=6.6, height_cm=12.2, how="355 ml can spec: 66 x 122 mm"),
    "rubiks cube": dict(shape="box", side_cm=5.6, how="standard 3x3: 56 mm"),
    "white ball": dict(diameter_cm=4.0, how="ping pong ball: 40 mm"),
    # measured from the phone photos (scripts/item_photo_sizes.py, docs/research/capture_1211.md: +-1 mm method error
    # on the can and cube unless noted)
    "yellow ball": dict(diameter_cm=4.0, how="photo 1910: 39.8 mm (an orange ping pong ball)"),
    "paper cup": dict(shape="cylinder", diameter_cm=9.1, bottom_diameter_cm=6.1, height_cm=11.0,
                      how="photos 1911/1912: lip 90.0 (lying) / 92.4 (standing), 84 just under the lip, base 60.8, "
                          "height 109.6; a frustum: the cylinder's diameter is the lip's"),
    "clear bottle": dict(shape="cylinder", diameter_cm=6.1, height_cm=15.0, shoulder_cm=11.1,
                         how="photos 1918/1919: body 61.2 (lying) / 60.4 (standing), 150 tall with the cap (+-2), "
                             "shoulder at 111, cap ~38"),
    "flashlight standing": dict(shape="cylinder", diameter_cm=3.5, height_cm=12.7,
                                how="photos 1920/1921: head 35.4 (lying) / 36.4 (standing), body 28, 126.8 long (+-2)"),
    "flashlight lying": dict(size_cm=[12.7, 3.5, 3.5], how="photo 1920: 126.8 x 35.4 (head; body 28)"),
    "long screw": dict(size_cm=[6.5, 1.0, 1.0], how="photo 1913: 65 long, head 10.2, thread ~6.7"),
    "black sock": dict(size_cm=[8.4, 5.6, 4.7], how="photos 1914/1915: a soft roll, 84 long, 56 wide lying, "
                                                     "49 x 45 on its end: +-5 mm"),
}
# Half-height (m) for the pixel prompt only, before sizes are measured: a pixel inside the item's mask.
HALF_H = {"coke can": 0.061, "rubiks cube": 0.028, "white ball": 0.02, "yellow ball": 0.02, "paper cup": 0.045,
          "clear bottle": 0.07, "flashlight standing": 0.05, "flashlight lying": 0.015, "long screw": 0.004,
          "black sock": 0.025}
# What someone says -> the item (naming stage); one absent phrase per frame.
PHRASES = {
    "coke can": ["the coke can", "the red can"],
    "rubiks cube": ["the rubik's cube", "the cube"],
    "paper cup": ["the paper cup", "the cup"],
    "clear bottle": ["the water bottle", "the bottle"],
    "yellow ball": ["the yellow ball"],
    "white ball": ["the white ball", "the ping pong ball"],
    "black sock": ["the black socks", "the sock"],
    "long screw": ["the screw"],
    "flashlight lying": ["the flashlight", "the torch"],
    "flashlight standing": ["the flashlight", "the torch"],
}
ABSENT = ["the banana", "the apple", "the scissors", "the mug"]


def _K(cam) -> Tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = cam.intrinsics
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.asarray(cam.distortion or np.zeros(5), float)


def _detect(bgr: np.ndarray) -> Dict[int, np.ndarray]:
    import cv2

    from roplay.perception import fiducial_mat as M

    corners, ids = M.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    return {} if ids is None else {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}


def fit_sheet(obs: List[Tuple[np.ndarray, np.ndarray]], K: np.ndarray, dist: np.ndarray, min_markers: int = 3
              ) -> Optional[Dict]:
    """One sheet's pose (camera <- sheet) from marker observations [(obj 4x3, img 4x2), ...] (several frames of one
    view may be stacked), dropping markers that reproject > OUTLIER_PX off. None if fewer than min_markers stay."""
    import cv2

    keep = list(range(len(obs)))
    while len(keep) >= min_markers:
        O = np.concatenate([obs[i][0] for i in keep])
        Im = np.concatenate([obs[i][1] for i in keep])
        ok, rv, tv = cv2.solvePnP(O, Im, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(O, Im, K, dist, rv, tv)
        err = []
        for i in keep:
            p, _ = cv2.projectPoints(obs[i][0], rv, tv, K, dist)
            err.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - obs[i][1]) ** 2, 1)))))
        worst = int(np.argmax(err))
        if err[worst] > OUTLIER_PX:
            keep.pop(worst)
            continue
        rms = float(np.sqrt(np.mean(np.square(err))))
        if rms > SHEET_RMS_MAX:
            return None
        R = cv2.Rodrigues(rv)[0]
        return dict(R=R, t=tv.reshape(3), rms_px=rms, n=len(keep), dropped=len(obs) - len(keep))
    return None


def sheet_obs(found: Dict[int, np.ndarray], sheet: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    from roplay.perception import fiducial_mat as M

    return [(M.marker_corners(cx, cy), found[mid]) for mid, (cx, cy) in zip(M.marker_ids(sheet), M.marker_centres())
            if mid in found]


def T44(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def mat_frame(sheets_robot: Dict[str, np.ndarray]) -> Dict:
    """The mat in the robot frame from its sheets' poses: centre, plane normal (fit to the sheets' corners), yaw
    (the sheets' printed 'up' = the robot's +x when square), tilt."""
    from roplay.perception import fiducial_mat as M

    pts = []
    for T in sheets_robot.values():
        for cx, cy in M.marker_centres():
            pts.append((T @ np.array([cx, cy, 0, 1.0]))[:3])
    pts = np.array(pts)
    c = pts.mean(0)
    n = np.linalg.svd(pts - c)[2][2]
    n = n if n[2] > 0 else -n
    origin = np.mean([T[:3, 3] for T in sheets_robot.values()], axis=0)
    up = np.mean([T[:3, 1] for T in sheets_robot.values()], axis=0)
    return dict(origin=origin, normal=n, yaw_deg=math.degrees(math.atan2(up[1], up[0])),
                tilt_deg=math.degrees(math.acos(min(1.0, abs(n[2])))),
                plane_rms_mm=float(np.sqrt(np.mean(((pts - c) @ n) ** 2)) * 1e3))


def frames_of(root: Path) -> Dict[str, List[str]]:
    """view -> frame names (paths relative to root without the suffix): a layout's frames + its sweep's 'look' are
    one view; each side look of the sweep is its own."""
    views: Dict[str, List[str]] = {}
    for f in sorted(glob.glob(str(root / "L*_0?.json"))):
        name = Path(f).stem
        views.setdefault(name.rsplit("_", 1)[0], []).append(name)
    for f in sorted(glob.glob(str(root / "L*_sweep" / "*.json"))):
        lay = Path(f).parent.name.replace("_sweep", "")
        v = Path(f).stem
        name = f"{Path(f).parent.name}/{v}"
        views.setdefault(lay if v == "look" else f"{lay}/{v.replace('look_', '')}", []).append(name)
    return views


def fit_mat(found: Dict[int, np.ndarray], model: Dict[str, np.ndarray], K: np.ndarray, dist: np.ndarray,
            guess: Optional[np.ndarray] = None) -> Optional[Dict]:
    """The whole mat as one rigid body (camera <- mat) from every marker seen, its sheets placed by `model`
    (mat <- sheet, from the straight-ahead views). Markers > OUTLIER_PX off are dropped one at a time."""
    import cv2

    from roplay.perception import fiducial_mat as M

    obs = []
    for s, Tm in model.items():
        for mid, (cx, cy) in zip(M.marker_ids(s), M.marker_centres()):
            if mid in found:
                c = M.marker_corners(cx, cy)
                obs.append(((Tm[:3, :3] @ c.T).T + Tm[:3, 3], found[mid], s))
    if len(obs) < 4:
        return None
    if guess is None:  # start from the best-seen sheet's own pose
        best = max(M.SHEETS, key=lambda s: sum(o[2] == s for o in obs))
        f0 = fit_sheet([(o[0], o[1]) for o in obs if o[2] == best], K, dist)
        if f0 is None:
            return None
        guess = T44(f0["R"], f0["t"]) @ np.linalg.inv(model[best])
    rv0, tv0 = cv2.Rodrigues(guess[:3, :3])[0], guess[:3, 3].reshape(3, 1).copy()
    keep = list(range(len(obs)))
    while len(keep) >= 4:
        O = np.concatenate([obs[i][0] for i in keep])
        Im = np.concatenate([obs[i][1] for i in keep])
        ok, rv, tv = cv2.solvePnP(O, Im, K, dist, rv0.copy(), tv0.copy(), useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        err = []
        for i in keep:
            pr, _ = cv2.projectPoints(obs[i][0], rv, tv, K, dist)
            err.append(float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - obs[i][1]) ** 2, 1)))))
        worst = int(np.argmax(err))
        if err[worst] > OUTLIER_PX:
            keep.pop(worst)
            continue
        return dict(T=T44(cv2.Rodrigues(rv)[0], tv.reshape(3)), rms_px=float(np.sqrt(np.mean(np.square(err)))),
                    n=len(keep), dropped=len(obs) - len(keep), sheets="".join(sorted({obs[i][2] for i in keep})))
    return None


def mat_model(sheet_poses: List[Dict[str, np.ndarray]]) -> Tuple[Dict[str, np.ndarray], Dict]:
    """mat <- sheet for each sheet, from the per-sheet poses (robot frame) of many views of the same mat: each sheet's
    mean position and orientation; the mat frame: origin at the mean of the sheet centres, z the plane's normal
    (fitted to the sheets' marker centres), x the sheets' mean printed 'up'."""
    from scipy.spatial.transform import Rotation

    from roplay.perception import fiducial_mat as M

    mean = {}
    spread = {}
    for s in M.SHEETS:
        Ts = [p[s] for p in sheet_poses if s in p]
        t = np.mean([T[:3, 3] for T in Ts], axis=0)
        Rm = Rotation.from_matrix(np.array([T[:3, :3] for T in Ts])).mean().as_matrix()
        mean[s] = T44(Rm, t)
        spread[s] = round(float(np.max([np.linalg.norm(T[:3, 3] - t) for T in Ts])) * 1e3, 2)
    mf = mat_frame(mean)
    z = mf["normal"]
    up = np.mean([T[:3, 1] for T in mean.values()], axis=0)
    x = up - z * (up @ z)
    x /= np.linalg.norm(x)
    Tm = T44(np.c_[x, np.cross(z, x), z], mf["origin"])
    model = {s: np.linalg.inv(Tm) @ T for s, T in mean.items()}
    return model, dict(position_spread_mm=spread, sheets_in_mat={s: np.round(T[:3, 3], 4).tolist() for s, T in model.items()})


def build(root: Path, layouts: Dict[str, Dict[str, str]], sizes: Optional[Dict] = None, profile: str = "agibot_g2_omnipicker"
          ) -> Tuple[Dict, Dict]:
    """(answers.yaml as a dict, mat.json: per view and frame what the mat gave). Pass 1: each sheet on its own per
    straight-ahead view (all its frames' markers together) -> the mat model (sheets relative to each other). Pass 2:
    every view (side looks too) fits the whole mat as one body: origin, yaw and the spots from that."""
    import cv2

    from roplay.perception import fiducial_mat as M
    from roplay.perception.camera import project
    from roplay.perception.eyes.scene import _Robot, load_head_frames
    from roplay.perception.eyes.selfcal import HeadCalib, head_cameras

    R = _Robot.get(profile)
    cc = R.P.cameras["head_color"]
    K, dist = _K(cc)
    calib, src = HeadCalib.for_robot(profile)
    calib = calib or HeadCalib()
    kinds = {k: dict(v) for k, v in KINDS.items()}
    for k, v in (sizes or {}).items():
        if k in kinds:
            kinds[k].update(v)
    spots = M.spots()
    views = {v: n for v, n in frames_of(root).items() if v.split("/")[0] in layouts}
    # pass 1: detections, camera poses, each sheet on its own
    det, per_view = {}, {}
    for view, names in views.items():
        stacked, Tcs, per_frame = {s: [] for s in M.SHEETS}, [], {}
        for name in names:
            fr = load_head_frames(root / name)
            found = _detect(cv2.cvtColor(fr.color, cv2.COLOR_RGB2BGR))
            _, T_c = head_cameras(R, fr.joints, calib)
            det[name] = (found, T_c)
            Tcs.append(T_c)
            pf = dict(markers=len(found), sheets={})
            for s in M.SHEETS:
                obs = sheet_obs(found, s)
                fit = fit_sheet(obs, K, dist) if len(obs) >= 3 else None
                if fit is None:
                    continue
                stacked[s] += obs
                Tw = T_c @ T44(fit["R"], fit["t"])
                pf["sheets"][s] = dict(xyz=np.round(Tw[:3, 3], 4).tolist(), rms_px=round(fit["rms_px"], 2), n=fit["n"],
                                       dropped=fit["dropped"])
            per_frame[name] = pf
        sheets = {}
        for s in M.SHEETS:
            fit = fit_sheet(stacked[s], K, dist, min_markers=4) if len(stacked[s]) >= 4 else None
            if fit is not None:
                sheets[s] = dict(T=Tcs[0] @ T44(fit["R"], fit["t"]), rms_px=fit["rms_px"], n=fit["n"], dropped=fit["dropped"])
        per_view[view] = dict(names=names, T_c=Tcs[0], per_frame=per_frame, sheets=sheets,
                              camera_spread_mm=max(np.linalg.norm(T[:3, 3] - Tcs[0][:3, 3]) for T in Tcs) * 1e3)
    ahead = [v for v in per_view if "/" not in v]
    model, model_info = mat_model([{s: d["T"] for s, d in per_view[v]["sheets"].items()} for v in ahead
                                   if len(per_view[v]["sheets"]) == 4])
    key = dict(frames={}, kinds={})
    matj: Dict = dict(calib=src, model=model_info, views={})
    for view, pv in per_view.items():
        lay = view.split("/")[0]
        names, T_c = pv["names"], pv["T_c"]
        # pass 2: the whole mat per view (all its frames' markers together) and per frame (repeat)
        allf: Dict[int, List] = {}
        frame_fits = {}
        for name in names:
            found = det[name][0]
            f = fit_mat(found, model, K, dist)
            if f is not None:
                frame_fits[name] = f
                pv["per_frame"][name]["mat_origin"] = np.round((T_c @ f["T"])[:3, 3], 4).tolist()
                pv["per_frame"][name]["mat_rms_px"] = round(f["rms_px"], 2)
            for mid, c in found.items():
                allf.setdefault(mid, []).append(c)
        # stack: each marker's corners from every frame (same camera): fit once on the concatenation
        best = None
        for name, f in frame_fits.items():
            if best is None or f["n"] > best[1]["n"]:
                best = (name, f)
        stack_obs = {}
        T_cm = None
        if best is not None:
            # a joint fit over the frames: average each marker's corners over the frames that saw it
            stack_obs = {mid: np.mean(cs, axis=0) for mid, cs in allf.items()}
            fm = fit_mat(stack_obs, model, K, dist, guess=best[1]["T"])
            T_cm = (fm or best[1])["T"]
        if T_cm is None:
            print(f"{view}: the mat was not found")
            continue
        T_rm = T_c @ T_cm
        origin, normal = T_rm[:3, 3], T_rm[:3, 2]
        sheets_robot = {s: T_rm @ Tm for s, Tm in model.items()}
        cam = T_c[:3, 3]
        items, at, at_spot, rng = {}, {}, {}, {}
        for item, spot in layouts[lay].items():
            p = (sheets_robot[spot[0]] @ np.array([*spots[spot], 0.0, 1.0]))[:3]
            mid = p + normal * HALF_H.get(item, 0.03)
            uv = project(mid[None], T_c, cc.intrinsics, cc.distortion)[0][0]
            if not (4 <= uv[0] < 636 and 4 <= uv[1] < 396):
                continue  # out of this view
            items[item] = [int(round(uv[0])), int(round(uv[1]))]
            at[item] = [round(float(p[0] - origin[0]) * 100, 2), round(float(p[1] - origin[1]) * 100, 2)]
            at_spot[item] = spot
            rng[item] = round(float(np.linalg.norm(mid - cam)), 3)
        phrases = []
        for item in items:
            phrases += [dict(say=ph, want=item) for ph in PHRASES.get(item, [])]
        side = "/" in view
        for i, name in enumerate(names):
            ph = phrases + [dict(say=ABSENT[(sum(map(ord, lay)) + i) % len(ABSENT)], want="none")]
            if "coke can" not in items:
                ph.append(dict(say="the can", want="none"))
            key["frames"][name] = dict(items=items, at=at, at_spot=at_spot, range_m=rng, layout=view,
                                       origin_m=[round(float(origin[0]), 4), round(float(origin[1]), 4)],
                                       view="side" if side else "ahead", phrases=ph)
        yaw = math.degrees(math.atan2(T_rm[1, 0], T_rm[0, 0]))
        tilt = math.degrees(math.acos(min(1.0, abs(normal[2]))))
        fo = [np.array(f["mat_origin"]) for f in pv["per_frame"].values() if "mat_origin" in f]
        rep = max((np.linalg.norm(o - origin) for o in fo), default=float("nan")) * 1e3
        matj["views"][view] = dict(
            frames=names, camera_spread_mm=round(pv["camera_spread_mm"], 2),
            origin_m=np.round(origin, 4).tolist(), normal=np.round(normal, 5).tolist(), yaw_deg=round(yaw, 3),
            tilt_deg=round(tilt, 3), downhill_deg=round(math.degrees(math.atan2(normal[1], normal[0])), 1),  # robot frame, 0 = ahead
            frame_origin_max_dev_mm=round(rep, 2), T_robot_mat=np.round(T_rm, 6).tolist(), T_color=np.round(T_c, 6).tolist(),
            sheets_alone={s: dict(xyz=np.round(d["T"][:3, 3], 4).tolist(), rms_px=round(d["rms_px"], 2), markers=d["n"],
                                  dropped=d["dropped"],
                                  off_model_mm=round(float(np.linalg.norm(d["T"][:3, 3] - sheets_robot[s][:3, 3])) * 1e3, 2))
                          for s, d in pv["sheets"].items()},
            per_frame=pv["per_frame"])
        print(f"{view:18s} {len(names)} frames  origin ({origin[0]:.4f}, {origin[1]:+.4f}, {origin[2]:.4f})  yaw {yaw:+.2f}  "
              f"tilt {tilt:.2f} deg  frames within {rep:.1f} mm  sheets off model "
              + " ".join(f"{s}{v['off_model_mm']:.1f}" for s, v in matj["views"][view]["sheets_alone"].items())
              + f"  items {len(items)}")
    matj["model_T"] = {s: np.round(T, 6).tolist() for s, T in model.items()}
    used = {i for f in key["frames"].values() for i in f["items"]}
    key["kinds"] = {k: dict(v) for k, v in kinds.items() if k in used}
    return key, matj


def draw(root: Path, key: Dict, matj: Dict, out: Path) -> None:
    """Per view: its first frame with every cross (small) and the keyed items' crosses (labelled)."""
    import cv2

    from roplay.perception import fiducial_mat as M
    from roplay.perception.camera import project
    from roplay.perception.eyes.scene import _Robot

    cc = _Robot.get().P.cameras["head_color"]
    out.mkdir(parents=True, exist_ok=True)
    for view, v in matj["views"].items():
        name = v["frames"][0]
        img = cv2.imread(str(root / f"{name}_head_color.jpg"))
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        T_c = np.array(v["T_color"])
        k = key["frames"][name]
        for s, Tm in matj["model_T"].items():
            Tw = np.array(v["T_robot_mat"]) @ np.array(Tm)
            for lab, (x, y) in M.spots(s).items():
                p = (Tw @ np.array([x, y, 0, 1.0]))[:3]
                uv = project(p[None], T_c, cc.intrinsics, cc.distortion)[0][0] * 2
                hit = lab in k["at_spot"].values()
                col = (0, 0, 255) if hit else (255, 128, 0)
                u, w = int(uv[0]), int(uv[1])
                cv2.drawMarker(img, (u, w), col, cv2.MARKER_CROSS, 14 if hit else 8, 2 if hit else 1)
                cv2.putText(img, lab, (u + 4, w - 4), 0, 0.4, col, 1)
        for item, (u, w) in k["items"].items():
            cv2.circle(img, (2 * u, 2 * w), 4, (0, 255, 0), -1)
            cv2.putText(img, item, (2 * u + 6, 2 * w + 14), 0, 0.45, (0, 255, 0), 1)
        cv2.imwrite(str(out / f"{view.replace('/', '_')}.jpg"), img)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="the capture folder (capture_view layout, L*_0N + L*_sweep/)")
    ap.add_argument("--out", required=True, help="mat.json + pictures here")
    ap.add_argument("--key", default=None, help="answers.yaml path (default: <root>/answers.yaml)")
    ap.add_argument("--sizes", default=None, help="sizes.yaml from scripts/item_photo_sizes.py (measured kinds)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    sizes = yaml.safe_load(Path(a.sizes).read_text()).get("kinds") if a.sizes else None
    key, matj = build(root, LAYOUTS_1211, sizes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mat.json").write_text(json.dumps(matj, indent=1))
    head = ("# Answer key for the 12-11 capture on the printed mat, generated by scripts/mat_answer_key.py from the mat\n"
            "# detection (head colour, PnP) + the layout list; do not edit by hand. Robot frame: x ahead, y left (m).\n"
            "# at: cm from origin_m to the item's cross; layout: the view (side looks have their own origin).\n"
            + "".join(f"# {k}: {v}\n" for k, v in NOTES_1211.items()))
    kp = Path(a.key) if a.key else root / "answers.yaml"
    class NoAlias(yaml.SafeDumper):  # frames of one view share their dicts: write each out in full
        def ignore_aliases(self, data):
            return True

    kp.write_text(head + yaml.dump(key, Dumper=NoAlias, sort_keys=False, width=140))
    draw(root, key, matj, out / "marked")
    print(f"{kp}  ({len(key['frames'])} frames)\n{out / 'mat.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
