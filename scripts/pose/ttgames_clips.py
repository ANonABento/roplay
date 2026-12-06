"""Per-stroke 3-D motion clips with the ball outcome from OpenTTGames (CC BY-NC-SA 4.0: research only -- every
clip is tagged eval_only and never feeds a trained artifact).

Per video:
1. the camera from the table (union of the table masks -> rough quad -> the table top's boundary lines -> corners
   -> focal search + PnP; roplay.rally.pose3d);
2. strokes from the ball markup: the labelled ball is a set of short segments (-4 / +12 frames around each bounce /
   net-crossing event); a hit is where the ball's image x reverses between two segments, the contact time the
   intersection of the two segments' x(t) lines, the hitter the player at that end; the outcome is the next bounce
   on the other half (image -> table plane), its time (flight time) and the mean horizontal speed;
3. the hitter: person boxes (Faster R-CNN) every frame of [-WIN_BEFORE, +WIN_AFTER] s around contact, the box at
   the hitter's end, RTMW 133 keypoints, lifted to 3-D (pose3d.lift_clip);
4. a Clip in the "hitter at +x" convention (the robot's table frame: the hitter at the far end, +x toward them).

    PYTHONPATH=. python scripts/pose/ttgames_clips.py --videos test_1 test_2 ... --out out/ping_pong/simv2/ttg/clips
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/pingpong/openttgames"
FPS = 120.0
WIN_BEFORE, WIN_AFTER = 0.6, 0.3
LICENCE = "CC BY-NC-SA 4.0 (OpenTTGames, lab.osai.ai): research only"


def calibrate(video: str):
    import cv2

    from roplay.rally.pose3d import _order_quad, camera_from_corners, refine_edges

    fs = sorted(glob.glob(str(DATA / f"markup/{video}/segmentation_masks/*.png")))[::3][:150]
    acc = None
    for f in fs:
        m = cv2.imread(f)[:, :, 2] > 127
        acc = m.astype(np.float32) if acc is None else acc + m
    cap = cv2.VideoCapture(str(DATA / f"raw/{video}.mp4"))
    W, H = int(cap.get(3)), int(cap.get(4))
    big = cv2.resize(((acc / len(fs)) > 0.5).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ap = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 20, True).reshape(-1, 2)
    if len(ap) != 4:
        raise RuntimeError(f"{video}: table quad has {len(ap)} corners")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    _, img = cap.read()
    cor, dg = refine_edges(img, _order_quad(ap))
    cam, d = camera_from_corners(cor, (W, H))
    return cam, {**d, "edges": dg, "corners_px": cor.round(2).tolist()}


def segments(ball: dict):
    fr = sorted(int(k) for k, v in ball.items() if v["x"] >= 0)
    segs, cur = [], [fr[0]]
    for f in fr[1:]:
        if f - cur[-1] <= 2:
            cur.append(f)
        else:
            segs.append(cur)
            cur = [f]
    segs.append(cur)
    out = []
    for s in segs:
        if len(s) < 4:
            continue
        t = np.array(s, float)
        x = np.array([ball[str(f)]["x"] for f in s], float)
        y = np.array([ball[str(f)]["y"] for f in s], float)
        out.append({"f": t, "x": x, "y": y, "vx": float(np.polyfit(t, x, 1)[0])})
    return out


def strokes(video: str, cam):
    """Hits with their outcome (image + table frame, before the hitter-at-+x flip)."""
    mk = DATA / f"markup/{video}"
    ball = json.loads((mk / "ball_markup.json").read_text())
    ev = {int(k): v for k, v in json.loads((mk / "events_markup.json").read_text()).items()}
    u_net = float(cam.project(np.array([0.0, 0.0, 0.0]))[0])
    segs = segments(ball)
    out = []
    for a, b in zip(segs, segs[1:]):
        if a["vx"] * b["vx"] >= 0 or abs(a["vx"]) < 3 or abs(b["vx"]) < 3:
            continue
        gap = b["f"][0] - a["f"][-1]
        if gap > FPS * 1.0:
            continue
        side = 1 if a["vx"] > 0 else -1  # the ball was moving to the image's right: the right player hits
        if (a["x"][-1] - u_net) * side < 0:  # still on the near half: not a hit
            continue
        pa = np.polyfit(a["f"][-8:], a["x"][-8:], 1)
        pb = np.polyfit(b["f"][:8], b["x"][:8], 1)
        t_hit = (pb[1] - pa[1]) / (pa[0] - pb[0])
        if not (a["f"][-1] - 2 <= t_hit <= b["f"][0] + 2):
            continue
        u_hit = float(np.polyval(pa, t_hit))
        va = np.polyfit(a["f"][-6:], a["y"][-6:], 1)  # (a quadratic explodes over long gaps)
        vb = np.polyfit(b["f"][:6], b["y"][:6], 1)
        v_hit = float((np.polyval(va, t_hit) + np.polyval(vb, t_hit)) / 2)
        # the landing: the next bounce on the other half
        land = None
        for f in sorted(ev):
            if f <= t_hit or f > t_hit + FPS * 1.5:
                continue
            if ev[f] == "bounce" and str(f) in ball and ball[str(f)]["x"] >= 0 and (ball[str(f)]["x"] - u_net) * side < 0:
                land = f
                break
        rec = {"video": video, "t_hit_frame": float(t_hit), "side": side, "uv_hit": [u_hit, v_hit],
               "gap_frames": float(gap), "seg_before": [int(a["f"][0]), int(a["f"][-1])], "seg_after": [int(b["f"][0]), int(b["f"][-1])]}
        if land is not None:
            uv = np.array([ball[str(land)]["x"], ball[str(land)]["y"]], float)
            P = cam.on_plane_z(uv, 0.02)
            rec.update({"land_frame": land, "land_uv": uv.tolist(), "land_xy_cam": P[:2].round(4).tolist(),
                        "flight_s": (land - t_hit) / FPS})
        out.append(rec)
    return out


def track_hitter(frames, det, side, W):
    """The hitter's box per frame: the biggest person box on their half (umpire excluded: small, central)."""
    boxes = []
    prev = None
    for img in frames:
        b = det(img)
        cand = []
        for x0, y0, x1, y1, s in b:
            cx = (x0 + x1) / 2
            h = y1 - y0
            if (cx - W / 2) * side < W * 0.05:  # on their side of the image (some margin past the middle)
                continue
            cand.append(((x0, y0, x1, y1), h))
        if not cand:
            boxes.append(prev)
            continue
        if prev is None:
            box = max(cand, key=lambda c: c[1])[0]
        else:
            pc = np.array([(prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2])
            box = min(cand, key=lambda c: np.linalg.norm(np.array([(c[0][0] + c[0][2]) / 2, (c[0][1] + c[0][3]) / 2]) - pc) - 0.2 * c[1])[0]
        boxes.append(box)
        prev = box
    # fill leading gaps
    first = next((b for b in boxes if b is not None), None)
    return [b if b is not None else first for b in boxes]


def main():
    import cv2

    from roplay.rally.human import J, Clip, save_clips
    from roplay.rally.pose2d import PersonDetector, PoseModel
    from roplay.rally.pose3d import lift_clip, wholebody_to_joints

    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=[f"test_{i}" for i in range(1, 8)])
    ap.add_argument("--out", default="out/ping_pong/simv2/ttg/clips")
    ap.add_argument("--max-strokes", type=int, default=0)
    ap.add_argument("--fps-lift", type=float, default=60.0, help="lift at this rate (frames subsampled)")
    a = ap.parse_args()
    det, pm = PersonDetector(), PoseModel()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for video in a.videos:
        t0 = time.time()
        cam, cal = calibrate(video)
        st = strokes(video, cam)
        if a.max_strokes:
            st = st[: a.max_strokes]
        cap = cv2.VideoCapture(str(DATA / f"raw/{video}.mp4"))
        W = int(cap.get(3))
        clips, kps, rows = [], [], []
        step = int(round(FPS / a.fps_lift))
        for s in st:
            f0 = int(round(s["t_hit_frame"] - WIN_BEFORE * FPS))
            f1 = int(round(s["t_hit_frame"] + WIN_AFTER * FPS))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            frames = []
            for f in range(f0, f1 + 1):
                ok, img = cap.read()
                if not ok:
                    break
                if (f - f0) % step == 0:
                    frames.append(img)
            if len(frames) < 10:
                continue
            boxes = track_hitter(frames, det, s["side"], W)
            if boxes[0] is None:
                continue
            kp = np.stack([pm(img, [b])[0] for img, b in zip(frames, boxes)])
            kpj = wholebody_to_joints(kp)
            try:
                X, dg = lift_clip(kpj, cam, a.fps_lift)
            except Exception as e:  # noqa: BLE001
                rows.append({**s, "error": str(e)})
                continue
            # hitter at +x: the right-end player is already at +x; the left one turns 180 deg about z
            flip = np.diag([1.0, 1.0, 1.0]) if s["side"] > 0 else np.diag([-1.0, -1.0, 1.0])
            Xf = X @ flip.T
            k_c = int(round((s["t_hit_frame"] - f0) / step))
            hand_r = np.nanmean(kpj[max(0, k_c - 2):k_c + 3, J["r_wri"], 2])
            hand_l = np.nanmean(kpj[max(0, k_c - 2):k_c + 3, J["l_wri"], 2])
            # the racket hand: the wrist nearer the ball's image position at contact
            uv_hit = np.array(s["uv_hit"])
            dr = np.linalg.norm(kpj[k_c, J["r_wri"], :2] - uv_hit)
            dl = np.linalg.norm(kpj[k_c, J["l_wri"], :2] - uv_hit)
            hand = "r" if dr <= dl else "l"
            outcome = {"contact_err_px": float(min(dr, dl)), "flight_s": s.get("flight_s")}
            if "land_xy_cam" in s:
                lxy = (flip[:2, :2] @ np.array(s["land_xy_cam"])).tolist()
                outcome["land"] = lxy
            c = Clip(Xf, a.fps_lift, k_c, hand, outcome, source=f"openttgames {video} frame {s['t_hit_frame']:.1f}",
                     licence=LICENCE, eval_only=True, meta={"lift": dg, "stroke": s, "flip": bool(s["side"] < 0)})
            clips.append(c)
            kps.append(kpj)
            rows.append({**s, "lift": {k: dg[k] for k in ("reproj_px_med", "reproj_px_p90", "bone_sd_mm")},
                         "contact_err_px": outcome["contact_err_px"], "hand": hand})
        save_clips(str(out / video), clips)
        np.savez_compressed(out / f"{video}_kp2d.npz", **{f"c{i}": k for i, k in enumerate(kps)})
        (out / f"{video}_cam.json").write_text(json.dumps({"camera": cam.to_json(), "calibration": cal}, default=float))
        report[video] = {"strokes_found": len(st), "with_landing": sum("land_frame" in s for s in st), "clips": len(clips),
                         "wall_s": round(time.time() - t0, 1), "focal": cal["f"], "corner_err_px": cal["corner_err_px"]}
        (out / f"{video}_rows.json").write_text(json.dumps(rows, default=float, indent=1))
        print(video, report[video], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
