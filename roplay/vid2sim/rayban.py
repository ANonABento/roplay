"""Ray-Ban clips -> task structure: pick events from hands + item masks, in 2-D (no depth).

The glasses give the *what* (which item, in which order, which hand, where it went, how long each phase
took, which side the hand came from); the gripper's *how* comes from the twin search (docs/research/vid2sim.md,
"Ray-Ban option 1"). Inputs are the per-stage files of scripts/vid2sim/rayban_pass.py:

    frames/<clip>/NNNN.jpg   SDR frames at `fps` (tone-mapped from HLG)
    hands/<clip>.json        MediaPipe hand landmarker per frame: 21 image joints (px), 21 "world" joints
                             (m, hand-centred, camera-aligned), the model's Left/Right label
    objects/<clip>.json      SAM 3 masks per SAM frame: "object" + "grey tub" every frame, item names
                             every ~1 s (run-length coded)
    audio/<clip>.wav         16 kHz mono (impact onsets: an item landing in the tub is a short broadband burst)

How a pick is found (no per-item rules; the same steps for any item):

1. **Camera motion.** Consecutive frames are related by the table plane's homography (LK tracks on
   corners, hands masked out, RANSAC). Chained, it maps every frame onto frame 0's view of the table
   ("table coords"), so a resting item keeps one place there while the head moves. The per-step motion
   is the head-motion proxy; the table's scale vs frame 0 is the "lean" proxy (bigger = head nearer the
   table or pitched down onto it).
2. **Rest spots.** Item detections (SAM 3 "object" and the name prompts; not the tub, not inside the
   tub, not under a hand) are clustered in table coords. A spot seen at rest in >= 2 SAM frames is a
   resting item; its name is the name prompt that overlapped it most.
3. **Pick.** A spot that is in view, not covered by a hand and empty for >= `gone_n` SAM frames, and
   stays empty, had its item taken. It counts only if a hand's fingertips were on the spot just
   before (else: detector flicker). Grasp = first frame of the contact run that ends in the lift;
   lift = the last frame the item was seen at rest (or covered by the hand); the hand = the one whose
   fingertips were nearest.
4. **Release.** After the lift that hand is followed until its fingertips enter the tub (the tub's
   current mask); release = the slowest frame in that visit; confirmed if a new item shows up inside
   the tub there within 1 s. Audio impact onsets near the release are kept as evidence.
5. **Phases.** reach = the hand's last slow point (or first sighting) before the grasp -> grasp;
   grasp -> lift; transport = lift -> release. Approach = the palm's path in table coords over the
   0.5 s before the grasp (0 deg = straight away from the person, +90 = to the right). Palm facing
   and thumb-index aperture come from the hand model's metric "world" joints (rough).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# words a person says for the table's items -> the SAM 3 phrase for it (the transcript only proposes
# prompts; vision decides what was picked)
ITEM_WORDS = {
    "can": "can", "coke": "can", "soda": "can", "tin": "can",
    "cup": "cup", "mug": "cup",
    "cube": "white cube", "block": "white cube", "rubiks": "rubik's cube",
    "sock": "sock", "socks": "sock",
    "bottle": "bottle", "marker": "marker", "pen": "marker",
    "basket": "basket", "mushroom": "toy", "toy": "toy",
}
TUB = "grey tub"
TIPS = (4, 8, 12)  # thumb, index, middle tips: "fingertips on the item"
PALM = (0, 5, 9, 13, 17)


def items_from_words(words: List[Dict], min_p: float = 0.5) -> List[Dict]:
    """Item mentions in a word-timed transcript: [{"item", "t", "word"}] (only confident words)."""
    out = []
    for w in words:
        k = re.sub(r"[^a-z]", "", w["w"].lower())
        if k in ITEM_WORDS and w.get("p", 1.0) >= min_p:
            out.append({"item": ITEM_WORDS[k], "t": w["t0"], "word": w["w"]})
    return out


# --- masks -------------------------------------------------------------------------------------

def rle_decode(rle: Sequence[int], shape: Sequence[int]) -> np.ndarray:
    m = np.zeros(int(shape[0]) * int(shape[1]), bool)
    r = np.asarray(rle, int).reshape(-1, 2)
    for s, n in r:
        m[s:s + n] = True
    return m.reshape(int(shape[0]), int(shape[1]))


def rle_stats(rle: Sequence[int], shape: Sequence[int], down: int = 1) -> Tuple[float, float, int]:
    """Centroid (u, v) in full-frame px and area (mask px) straight from the runs."""
    W = int(shape[1])
    r = np.asarray(rle, int).reshape(-1, 2)
    if not len(r):
        return 0.0, 0.0, 0
    area = int(r[:, 1].sum())
    sv = su = 0.0
    for s, n in r:  # runs never wrap rows in a C-order flat mask? they can: split per row
        while n > 0:
            row, col = divmod(int(s), W)
            k = min(n, W - col)
            sv += row * k
            su += k * (col + (k - 1) / 2)
            s += k
            n -= k
    return su / area * down, sv / area * down, area


# --- camera motion ------------------------------------------------------------------------------

def hand_mask(hands_t: List[Dict], shape: Tuple[int, int], grow: int = 25) -> np.ndarray:
    import cv2

    m = np.zeros(shape, np.uint8)
    for h in hands_t:
        pts = np.asarray(h["uv"], np.float32)
        hull = cv2.convexHull(pts).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 1)
    if grow:
        m = cv2.dilate(m, np.ones((grow * 2 + 1, grow * 2 + 1), np.uint8))
    return m.astype(bool)


def camera_motion(frame_dir: Path, n: int, hands: List[List[Dict]], scale: float = 0.5) -> Dict:
    """Per frame: H_prev (frame i -> frame i-1, full-res px), G (frame i -> frame 0), inliers."""
    import cv2

    Hs, G, inl = [np.eye(3)], [np.eye(3)], [1.0]
    S = np.diag([scale, scale, 1.0])
    prev = None
    for i in range(n):
        im = cv2.imread(str(frame_dir / f"{i + 1:04d}.jpg"), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hm = hand_mask(hands[i], im.shape) if i < len(hands) else np.zeros(im.shape, bool)
        mask = (~cv2.resize(hm.astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)).astype(np.uint8) * 255
        if prev is not None:
            pg, pmask = prev
            p0 = cv2.goodFeaturesToTrack(pg, 600, 0.01, 8, mask=pmask)
            H = None
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(pg, g, p0, None, winSize=(21, 21), maxLevel=3)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    # map current -> previous
                    Hc, m = cv2.findHomography(p1[ok], p0[ok], cv2.RANSAC, 2.0)
                    if Hc is not None:
                        H = np.linalg.inv(S) @ Hc @ S
                        inl.append(float(m.sum()) / max(1, ok.sum()))
            if H is None:
                H = np.eye(3)
                inl.append(0.0)
            Hs.append(H)
            G.append(G[-1] @ H)
        prev = (g, mask)
    return {"H": np.array(Hs), "G": np.array(G), "inliers": np.array(inl)}


def warp(H: np.ndarray, uv) -> np.ndarray:
    p = np.c_[np.atleast_2d(uv), np.ones(len(np.atleast_2d(uv)))] @ H.T
    return p[:, :2] / p[:, 2:3]


def local_scale(H: np.ndarray, uv) -> float:
    """Linear scale of H around a point (sqrt |det J|)."""
    e = 2.0
    p = warp(H, [uv, (uv[0] + e, uv[1]), (uv[0], uv[1] + e)])
    J = np.c_[(p[1] - p[0]) / e, (p[2] - p[0]) / e]
    return float(math.sqrt(abs(np.linalg.det(J))))


def head_motion(cam: Dict, size: Tuple[int, int], fps: float) -> Dict:
    """Head proxies per frame: image-centre speed (frame widths / s, from the step homography),
    in-plane turn (deg / s) and the table's scale vs frame 0 ("lean": > 1 = nearer / pitched onto it)."""
    W, H = size
    c = (W / 2, H / 2)
    speed, turn, lean = [0.0], [0.0], []
    for i, Hp in enumerate(cam["H"]):
        if i:
            q = warp(Hp, [c, (c[0] + 50, c[1])])
            speed.append(float(np.linalg.norm(q[0] - c)) / W * fps)
            a = math.degrees(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))
            turn.append(abs(a) * fps)
        lean.append(1.0 / max(1e-6, local_scale(cam["G"][i], c)))
    return {"speed": np.array(speed), "turn": np.array(turn), "lean": np.array(lean)}


# --- hands --------------------------------------------------------------------------------------

def hand_tracks(frames: List[List[Dict]], width: int) -> Dict[str, List[Optional[Dict]]]:
    """Per frame the "left" / "right" hand (the person's). The model's label is kept unless both hands
    got the same one; then the one further left in the image is the left hand (an egocentric view
    rarely crosses arms)."""
    out = {"left": [], "right": []}
    for hs in frames:
        cur = {"left": None, "right": None}
        labs = [h["mp_label"].lower() for h in hs]
        if len(hs) == 2 and labs[0] == labs[1]:
            hs = sorted(hs, key=lambda h: np.mean([p[0] for p in h["uv"]]))
            cur["left"], cur["right"] = hs[0], hs[1]
        else:
            for h, lab in zip(hs, labs):
                cur[lab if lab in cur else "right"] = h
        for k in out:
            out[k].append(cur[k])
    return out


def tips(h: Dict) -> np.ndarray:
    return np.asarray(h["uv"], float)[list(TIPS)]


def palm(h: Dict) -> np.ndarray:
    return np.asarray(h["uv"], float)[list(PALM)].mean(0)


def palm_facing(h: Dict, side: str) -> Dict:
    """Palm normal from the metric joints (camera axes: x right, y down, z forward). Oriented to point
    out of the palm: a hand seen from its back, palm to the table, has z > 0."""
    w = np.asarray(h["world"], float)
    n = np.cross(w[5] - w[0], w[17] - w[0])
    n /= np.linalg.norm(n) + 1e-12
    if side == "left":
        n = -n
    # roll of the palm away from the view axis (the glasses look down onto the table, so ~0 = palm to
    # the table, a top / front grasp; ~90 = palm turned sideways, a side wrap)
    roll = math.degrees(math.atan2(abs(n[0]), n[2]))
    inward = (n[0] < 0) == (side == "right")  # palm turned toward the body's midline
    kind = "palm to the table (top/front)" if roll < 35 else ("oblique" if roll < 60 else "palm sideways (side wrap)")
    if roll >= 35:
        kind += ", turned " + ("inward" if inward else "outward")
    return {"normal_cam": [round(float(x), 2) for x in n], "roll_deg": round(roll, 0), "kind": kind}


def aperture_cm(h: Dict) -> float:
    w = np.asarray(h["world"], float)
    return round(float(np.linalg.norm(w[4] - w[8])) * 100, 1)


# --- audio --------------------------------------------------------------------------------------

def impacts(wav: Path, hop_s: float = 0.05, rise_db: float = 12.0) -> List[float]:
    """Onset times of short broadband bursts (an item landing in a plastic tub) above the clip's floor."""
    import wave

    if not wav.exists():
        return []
    w = wave.open(str(wav))
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
    hop = int(sr * hop_s)
    fr = x[: len(x) // hop * hop].reshape(-1, hop)
    S = np.abs(np.fft.rfft(fr * np.hanning(hop), axis=1)) ** 2
    f = np.fft.rfftfreq(hop, 1 / sr)
    e = 10 * np.log10(S[:, (f > 200) & (f < 6000)].sum(1) + 1e-12)
    floor = np.percentile(e, 30)
    on, last = [], -1.0
    for i in range(1, len(e)):
        if e[i] - floor > rise_db and e[i] - e[i - 1] > 6 and i * hop_s - last > 0.3:
            on.append(round(i * hop_s, 2))
            last = i * hop_s
    return on


# --- items --------------------------------------------------------------------------------------

def load_dets(obj: Dict) -> List[Dict]:
    """Per SAM frame: the tub mask (best "grey tub", or None) and the item detections (centroid, box,
    area, phrase), duplicates across phrases merged by box IoU (the name wins over "object")."""
    out = []
    for fr in obj["frames"]:
        tub = None
        items = []
        for d in fr["dets"]:
            if d["label"] == TUB:
                if tub is None or d["score"] > tub["score"]:
                    tub = d
                continue
            u, v, a = rle_stats(d["rle"], d["shape"], obj.get("down", 1))
            items.append({"label": d["label"], "score": d["score"], "box": d["box"], "c": (u, v), "area": a,
                          "rle": d["rle"], "shape": d["shape"]})
        tm = _hull_fill(rle_decode(tub["rle"], tub["shape"])) if tub else None  # items in it make holes
        # merge duplicates
        items.sort(key=lambda d: (d["label"] == "object", -d["score"]))
        keep = []
        for d in items:
            dup = next((k for k in keep if _iou(k["box"], d["box"]) > 0.6), None)
            if dup is None:
                d["names"] = {} if d["label"] == "object" else {d["label"]: d["score"]}
                keep.append(d)
            elif d["label"] != "object":
                dup["names"][d["label"]] = max(dup["names"].get(d["label"], 0), d["score"])
        out.append({"i": fr["i"], "t": fr["t"], "tub": tm, "tub_box": tub["box"] if tub else None, "items": keep})
    return out


def _iou(a, b) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    ar = lambda x: max(1, (x[2] - x[0]) * (x[3] - x[1]))  # noqa: E731
    return i / (ar(a) + ar(b) - i)


def in_mask(m: Optional[np.ndarray], uv, grow: int = 0) -> bool:
    if m is None:
        return False
    u, v = int(round(uv[0])), int(round(uv[1]))
    H, W = m.shape
    u0, u1, v0, v1 = max(0, u - grow), min(W, u + grow + 1), max(0, v - grow), min(H, v + grow + 1)
    return u0 < u1 and v0 < v1 and bool(m[v0:v1, u0:u1].any())


def colour_word(img: np.ndarray, mask: np.ndarray) -> str:
    """A colour word for an item's mask (BGR image): its dominant hue if a quarter of it is saturated
    (a red can with white print is red), else white / grey / black."""
    import cv2

    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    px = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[mask].astype(float)
    if len(px) < 20:
        return ""
    sat = px[(px[:, 1] > 90) & (px[:, 2] > 60)]
    if len(sat) > 0.25 * len(px):
        h = float(np.median(sat[:, 0]))
        for lim, name in ((11, "red"), (22, "orange"), (35, "yellow"), (80, "green"), (100, "teal"), (130, "blue"),
                          (160, "purple"), (181, "red")):
            if h < lim:
                return name
    v = float(np.median(px[:, 2]))
    return "black" if v < 70 else ("white" if v > 150 else "grey")


# --- the clip -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class _ClipInputs:
    frames_dir: Path
    audio_path: Path
    fps: float
    frame_count: int
    height: int
    width: int
    hand_frames: List[List[Dict]]
    detections: List[Dict]


def _load_clip_inputs(out: Path, stem: str) -> _ClipInputs:
    import cv2

    frames_dir = out / "frames" / stem
    meta = json.loads((frames_dir / "meta.json").read_text())
    first_frame = cv2.imread(str(frames_dir / "0001.jpg"))
    height, width = first_frame.shape[:2]
    hand_frames = json.loads((out / "hands" / f"{stem}.json").read_text())["frames"]
    objects = json.loads((out / "objects" / f"{stem}.json").read_text())
    return _ClipInputs(frames_dir=frames_dir, audio_path=out / "audio" / f"{stem}.wav",
                       fps=meta["fps"], frame_count=meta["n"], height=height, width=width,
                       hand_frames=hand_frames, detections=load_dets(objects))


def _cluster_rest_spots(clip: _ClipInputs, transforms: np.ndarray,
                        in_tub: Callable[[int, int, np.ndarray], bool], *, want_tub: bool) -> List[Dict]:
    """Cluster unheld detections in table coordinates, on the table or in the tub."""
    spots: List[Dict] = []
    for k, fr in enumerate(clip.detections):
        i = fr["i"]
        for d in fr["items"]:
            bw, bh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
            if bw * bh > 0.2 * clip.width * clip.height or min(bw, bh) < 8:
                continue  # the table itself, a sliver
            if fr["tub_box"] is not None and _iou(fr["tub_box"], d["box"]) > 0.5:
                continue  # the tub found as an "object"
            if in_tub(k, i, d["c"]) != want_tub:
                continue
            if d["held"]:
                continue  # in a hand
            p = warp(transforms[i], d["c"])[0]
            sz = math.sqrt(bw * bh) * local_scale(transforms[i], d["c"])
            best = None
            for s in spots:
                dist = float(np.linalg.norm(s["p"] - p))
                if dist < 0.5 * max(s["size"], sz) and (best is None or dist < best[0]):
                    best = (dist, s)
            if best is None:
                spots.append({"p": p, "size": sz, "obs": [k], "names": dict(d["names"]), "boxes": {k: d["box"]},
                              "pts": [p], "first": (k, d)})
            else:
                s = best[1]
                s["obs"].append(k)
                s["boxes"][k] = d["box"]
                s["pts"].append(p)
                s["p"] = np.median(np.array(s["pts"]), 0)
                for nm, sc in d["names"].items():
                    s["names"][nm] = s["names"].get(nm, 0) + sc
    return [s for s in spots if len(set(s["obs"])) >= 2]


def _spot_states(spot: Dict, clip: _ClipInputs, transforms: np.ndarray, inverse: np.ndarray,
                 in_tub: Callable[[int, int, np.ndarray], bool],
                 hand_cover: Callable[[int, np.ndarray], bool], *, want_tub: bool) -> List[str]:
    """Record whether the spot is here, covered, empty, or out of view in each SAM frame."""
    st = []
    for k, fr in enumerate(clip.detections):
        i = fr["i"]
        uv = warp(inverse[i], spot["p"])[0]
        r = max(12.0, 0.5 * spot["size"] / max(1e-6, local_scale(transforms[i], uv)))
        if not (8 <= uv[0] < clip.width - 8 and 8 <= uv[1] < clip.height - 8):
            st.append("out")
        elif any(np.linalg.norm(np.subtract(d["c"], uv)) < r and in_tub(k, i, d["c"]) == want_tub and not d["held"]
                 for d in fr["items"]):
            st.append("here")
        elif hand_cover(i, uv):
            st.append("covered")
        else:
            st.append("empty")
    return st


def run_clip(out: Path, stem: str, gone_n: int = 3, touch_px: float = 1.0) -> Dict:
    import cv2

    clip = _load_clip_inputs(out, stem)
    fd, fps, n = clip.frames_dir, clip.fps, clip.frame_count
    Hh, Ww = clip.height, clip.width
    hj, dets = clip.hand_frames, clip.detections
    hands = hand_tracks(hj, Ww)
    cam = camera_motion(fd, n, hj)
    head = head_motion(cam, (Ww, Hh), fps)
    G = cam["G"]
    Ginv = np.array([np.linalg.inv(g) for g in G])
    hits = impacts(clip.audio_path)

    def hand_cover(i, uv, grow=20):
        return any(h is not None and _in_hull(h["uv"], uv, grow) for h in (hands["left"][i], hands["right"][i]))

    # the tub's outline in table coords per SAM frame; a frame where SAM 3 missed it (hands and items
    # all over it) borrows the nearest frame's outline
    tub_tab = [None if fr["tub"] is None else warp(G[fr["i"]], _hull_pts(fr["tub"])) for fr in dets]
    have = [k for k, x in enumerate(tub_tab) if x is not None]
    if have:
        tub_tab = [tub_tab[min(have, key=lambda j: abs(j - k))] for k in range(len(dets))]
    sam_i = np.array([fr["i"] for fr in dets])
    # an item in a hand (held still in the air, or being carried) is not at rest: its box is a quarter or
    # more under the hand's outline, or its centre is
    for fr in dets:
        hm = hand_mask(hj[fr["i"]], (Hh, Ww), grow=5) if hj[fr["i"]] else None
        for d in fr["items"]:
            u0, v0, u1, v1 = [int(x) for x in d["box"]]
            d["held"] = hm is not None and (hm[max(0, v0):v1 + 1, max(0, u0):u1 + 1].mean() > 0.25
                                            or hand_cover(fr["i"], d["c"], grow=0))

    def in_tub(k, i, uv, grow=0.0) -> bool:
        """Is image point uv (frame i) inside the tub's outline (SAM frame k's, in table coords)?"""
        if not have:
            return False
        p = warp(G[i], uv)[0]
        return cv2.pointPolygonTest(tub_tab[k].astype(np.float32), (float(p[0]), float(p[1])), True) >= -grow

    def k_at(i) -> int:
        return int(np.argmin(np.abs(sam_i - i)))

    # 2. rest spots in table coords
    spots = _cluster_rest_spots(clip, G, in_tub, want_tub=False)
    tub_spots = _cluster_rest_spots(clip, G, in_tub, want_tub=True)
    for s in tub_spots:
        s["state"] = _spot_states(s, clip, G, Ginv, in_tub, hand_cover, want_tub=True)
        here = [k for k, x in enumerate(s["state"]) if x == "here"]
        # appears: first sighting that holds (seen again in 2 of the next 4 frames it's in view, or the clip ends)
        s["appear"] = None
        for k in here:
            nxt = [x for x in s["state"][k + 1:] if x != "out"][:4]
            if not nxt or sum(x == "here" for x in nxt) >= min(2, len(nxt)):
                s["appear"] = k
                break

    # 3. per spot, per SAM frame: present / covered / empty / out of view
    picks = []
    for sid, s in enumerate(spots):
        state = s["state"] = _spot_states(s, clip, G, Ginv, in_tub, hand_cover, want_tub=False)
        # the item was taken: the spot is empty in >= gone_n frames after the last "here", never back
        here = [k for k, x in enumerate(state) if x == "here"]
        if not here:
            continue
        last = here[-1]
        empties = [k for k in range(last + 1, len(state)) if state[k] == "empty"]
        if len(empties) < min(gone_n, max(1, len(state) - last - 1)) or (last == len(state) - 1):
            continue
        if len(empties) < gone_n and len(state) - last - 1 >= gone_n:
            continue
        # covered frames right after the last sighting belong to the grasp
        k_lift = last
        while k_lift + 1 < len(state) and state[k_lift + 1] == "covered":
            k_lift += 1
        t_lift = dets[k_lift]["t"]
        # the hand whose fingertips were on the spot just before (10 fps hand frames)
        i_last = dets[last]["i"]
        i_gone = dets[empties[0]]["i"]
        best = None
        contact = {"left": [], "right": []}
        for side in ("left", "right"):
            for i in range(max(0, i_last - int(2.0 * fps)), min(n, i_gone + 1)):
                h = hands[side][i]
                if h is None:
                    continue
                uv = warp(Ginv[i], s["p"])[0]
                r = max(15.0, 0.6 * s["size"] / max(1e-6, local_scale(G[i], uv)))
                dmin = float(np.min(np.linalg.norm(tips(h) - uv, axis=1)))
                if dmin < touch_px * r:
                    contact[side].append(i)
                    if best is None or i > best[1] or (i == best[1] and dmin < best[2]):
                        best = (side, i, dmin)
        if best is None:
            s["rejected"] = "no hand on the spot before it emptied"
            continue
        side = best[0]
        run = sorted(contact[side])
        # the contact run ending last: grasp = its first frame
        g0 = run[-1]
        for i in reversed(run[:-1]):
            if g0 - i <= 2:
                g0 = i
            else:
                break
        picks.append({"spot": sid, "hand": side, "i_grasp": g0, "i_lift": max(g0, int(round(t_lift * fps))),
                      "i_gone": i_gone})

    # one item per hand at a time: one hand "taking" two neighbouring spots within 1 s is one item seen as
    # two spots (it slid or the detector split it), not two picks
    picks.sort(key=lambda p: (p["i_lift"], p["i_grasp"]))
    kept = []
    for p in picks:
        if any(q["hand"] == p["hand"] and abs(q["i_lift"] - p["i_lift"]) < 1.0 * fps
               and np.linalg.norm(spots[q["spot"]]["p"] - spots[p["spot"]]["p"]) < 1.5 * spots[q["spot"]]["size"] for q in kept):
            continue
        kept.append(p)
    picks = kept

    # 4. release into the tub
    def stab_palm(side, i):
        h = hands[side][i]
        return None if h is None else warp(G[i], palm(h))[0]

    res = []
    for p in picks:
        side, g0, lift = p["hand"], p["i_grasp"], p["i_lift"]
        nxt = min([q["i_grasp"] for q in picks if q["hand"] == side and q["i_grasp"] > lift] + [n])
        target, i_rel, confirmed, how = "unknown", None, False, ""
        # (a) an item shows up in the tub after the lift, where this hand just was: release = the last
        # frame the hand covered that spot before the item was seen there
        best = None
        for ts in tub_spots:
            if ts["appear"] is None or ts.get("claimed"):
                continue
            ia = dets[ts["appear"]]["i"]
            if not (lift < ia <= nxt + int(1.5 * fps)):
                continue
            near = []
            for i in range(max(lift, ia - int(2.0 * fps)), ia + 1):
                h = hands[side][i]
                if h is None:
                    continue
                uv = warp(Ginv[i], ts["p"])[0]
                r = max(20.0, 0.8 * ts["size"] / max(1e-6, local_scale(G[i], uv)))
                if np.min(np.linalg.norm(tips(h) - uv, axis=1)) < r or _in_hull(h["uv"], uv, 10):
                    near.append(i)
            if near and (best is None or ia < best[0]):
                best = (ia, ts, near[-1])
        if best is not None:
            best[1]["claimed"] = True
            target, i_rel, confirmed, how = "grey tub", best[2], True, "item seen in the tub"
        else:
            # (b) no item seen landing: the hand's slowest frame inside the tub's outline (2-D: a hand
            # held above the tub counts too, so this is the weaker signal)
            visit = []
            for i in range(lift, min(n, nxt + 1)):
                h = hands[side][i]
                if h is not None and (in_tub(k_at(i), i, tips(h).mean(0), 10) or in_tub(k_at(i), i, palm(h), 10)):
                    visit.append(i)
                elif visit and i - visit[-1] > 3:
                    break
            if visit:
                sp = []
                for i in visit:
                    a_, b_ = stab_palm(side, max(0, i - 1)), stab_palm(side, min(n - 1, i + 1))
                    sp.append(np.linalg.norm(b_ - a_) if a_ is not None and b_ is not None else 1e9)
                target, i_rel, how = "grey tub", visit[int(np.argmin(sp))], "hand over the tub (item not seen landing)"
        # reach start: going back from the grasp past the reach's speed peak, the first slow frame (the
        # hand at rest, or turning round after the previous release); else where the hand came into view
        # (the glasses often see the hand only mid-reach: then the reach is a lower bound)
        prev_end = max([q["_i_rel"] or q["_i"]["lift"] for q in res if q["hand"] == side and q["_i"]["lift"] < g0] + [0])
        i0, miss, vs = g0, 0, []
        for i in range(g0, max(prev_end, g0 - int(3 * fps)) - 1, -1):
            if hands[side][i] is None:
                miss += 1
                if miss > 2:
                    break
                continue
            miss, i0 = 0, i
            a, b = stab_palm(side, max(0, i - 1)), stab_palm(side, i)
            vs.append((i, np.linalg.norm(b - a) * fps if a is not None and b is not None and hands[side][i - 1] is not None else np.nan))
        vv = np.array([v for _, v in vs], float)
        reach_seen_from = "view"
        if len(vv) > 3 and np.isfinite(vv).any() and np.nanmax(vv) > 0:
            kp = int(np.nanargmax(vv))
            pk = vv[kp]
            slow = [i for (i, v) in vs[kp + 1:] if v < 0.25 * pk]
            if slow:
                i0, reach_seen_from = slow[0], "rest"
        if i0 == prev_end and prev_end:
            reach_seen_from = "previous release"
        # approach: palm path in table coords, 0.5 s before the grasp
        a0 = max(i0, g0 - int(round(0.5 * fps)))
        P = [stab_palm(side, i) for i in range(a0, g0 + 1)]
        P = [x for x in P if x is not None]
        approach = None
        if len(P) >= 2 and np.linalg.norm(P[-1] - P[0]) > 5:
            d = P[-1] - P[0]
            hd = math.degrees(math.atan2(d[0], -d[1]))
            approach = {"heading_deg": round(hd, 0), "from": _from_words(hd), "path_px": round(float(np.linalg.norm(d)), 0)}
        hg = hands[side][g0]
        pre = [aperture_cm(hands[side][i]) for i in range(i0, g0 + 1) if hands[side][i] is not None]
        s = spots[p["spot"]]
        # a phrase that fires on many of the clip's items ("toy") says little: votes / items it fired on
        spread = {nm: sum(nm in t["names"] for t in spots + tub_spots) for nm in s["names"]}
        name = max(s["names"], key=lambda nm: s["names"][nm] / max(1, spread[nm])) if s["names"] else "object"
        k0, d0 = s["first"]
        col = colour_word(cv2.imread(str(fd / f"{dets[k0]['i'] + 1:04d}.jpg")), rle_decode(d0["rle"], d0["shape"]))
        if any(c in name for c in ("white", "black", "red", "grey", "rubik")):
            col = ""
        t = lambda i: None if i is None else round(i / fps, 2)  # noqa: E731
        rel_t = t(i_rel)
        res.append({
            "item": (col + " " + name).strip() if name != "object" else (col + " item").strip(),
            "name": name, "names_votes": {k: round(v, 2) for k, v in s["names"].items()}, "spot": p["spot"],
            "hand": side, "target": target, "release_confirmed": confirmed, "release_how": how,
            "t_reach": t(i0), "t_grasp": t(g0), "t_lift": t(lift), "t_release": rel_t,
            "reach_s": t(g0 - i0), "reach_from": reach_seen_from, "grasp_s": t(lift - g0), "transport_s": None if i_rel is None else t(i_rel - lift),
            "approach": approach,
            "palm_at_grasp": palm_facing(hg, side) if hg is not None else None,
            "aperture_cm": {"at_grasp": aperture_cm(hg) if hg is not None else None, "max_reach": max(pre) if pre else None},
            "head": {"speed_reach": round(float(np.mean(head["speed"][i0:g0 + 1])), 3),
                     "speed_transport": None if i_rel is None else round(float(np.mean(head["speed"][lift:i_rel + 1])), 3),
                     "lean_at_grasp": round(float(head["lean"][g0]), 2),
                     "lean_at_release": None if i_rel is None else round(float(head["lean"][i_rel]), 2)},
            "audio_impact_near_release": None if rel_t is None else [h for h in hits if -0.3 <= h - rel_t <= 1.0],
            "_i": {"reach": i0, "grasp": g0, "lift": lift, "release": i_rel}, "_i_rel": i_rel,
        })
    res.sort(key=lambda r: r["t_grasp"])
    for k, r in enumerate(res):
        r["order"] = k + 1
    take = {"name": stem, "success": True, "steps": []}
    for r in res:
        take["steps"].append({"action": "pick", "item": r["item"], "target": "", "hand": r["hand"],
                              "start_s": r["t_reach"], "end_s": r["t_lift"]})
        if r["target"] != "unknown":
            take["steps"].append({"action": "place", "item": r["item"], "target": r["target"], "hand": r["hand"],
                                  "start_s": r["t_lift"], "end_s": r["t_release"]})
    take["steps"].sort(key=lambda s: (s["start_s"], s["action"] != "pick"))
    tub_track = [warp(G[f["i"]], _mask_centre(f["tub"]))[0] for f in dets if f["tub"] is not None]
    # both hands busy at once (reach -> release of a left pick overlapping a right one): the parallelism prior
    span = lambda r: (r["t_reach"], r["t_release"] if r["t_release"] is not None else r["t_lift"])  # noqa: E731
    overlap = sum(max(0.0, min(span(a)[1], span(b)[1]) - max(span(a)[0], span(b)[0]))
                  for a in res if a["hand"] == "left" for b in res if b["hand"] == "right")
    return {
        "clip": stem, "fps": fps, "frames": n, "size": [Ww, Hh], "depth_mode": "none (2-D image + table homography)",
        "take": take, "bimanual_overlap_s": round(overlap, 2),
        "picks": [{k: v for k, v in r.items() if k != "_i_rel"} for r in res],
        "spots": [{"id": k, "p": [round(float(x), 1) for x in s["p"]], "size": round(s["size"], 1),
                   "names": {a: round(b, 2) for a, b in s["names"].items()}, "seen": len(set(s["obs"])),
                   "state": "".join({"here": "H", "covered": "c", "empty": ".", "out": " "}[x] for x in s["state"]),
                   "rejected": s.get("rejected", "")} for k, s in enumerate(spots)],
        "camera": {"inlier_median": round(float(np.median(cam["inliers"][1:])), 2),
                   "bad_steps": int((cam["inliers"][1:] < 0.3).sum()),
                   "tub_drift_px": round(float(np.linalg.norm(np.std(np.array(tub_track), 0))), 1) if len(tub_track) > 2 else None,
                   "head_speed_mean": round(float(head["speed"].mean()), 3), "head_speed_p90": round(float(np.percentile(head["speed"], 90)), 3),
                   "lean_range": [round(float(head["lean"].min()), 2), round(float(head["lean"].max()), 2)]},
        "audio_impacts": hits,
    }


def _hull_pts(m: np.ndarray) -> np.ndarray:
    import cv2

    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.convexHull(max(cs, key=cv2.contourArea)).reshape(-1, 2).astype(float)


def _hull_fill(m: np.ndarray) -> np.ndarray:
    """The tub's mask with its holes (items, hands in it) filled: the convex hull of the biggest blob."""
    import cv2

    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return m
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    out = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return out.astype(bool)


def _mask_centre(m):
    v, u = np.nonzero(m)
    return (float(u.mean()), float(v.mean()))


def _in_hull(uv_pts, uv, grow: float) -> bool:
    import cv2

    hull = cv2.convexHull(np.asarray(uv_pts, np.float32))
    return cv2.pointPolygonTest(hull, (float(uv[0]), float(uv[1])), True) >= -grow


def _from_words(hd: float) -> str:
    """Where the hand came from, from its heading in table coords (0 = moving away from the person)."""
    a = (hd + 360) % 360
    if a < 30 or a > 330:
        return "from the near side (straight out)"
    if a < 150:
        return "from the left (moving right)"
    if a <= 210:
        return "from the far side (moving back toward the person)"
    return "from the right (moving left)"


# --- sheets and the summary --------------------------------------------------------------------

def contact_sheet(out: Path, stem: str, res: Dict, path: Path, tw: int = 200) -> None:
    """One row per pick: reach start, grasp, lift, release (the picking hand drawn, the spot ringed)."""
    import cv2

    fd = out / "frames" / stem
    th = int(tw * res["size"][1] / res["size"][0])
    rows = []
    hj = json.loads((out / "hands" / f"{stem}.json").read_text())["frames"]
    hands = hand_tracks(hj, res["size"][0])
    for p in res["picks"]:
        tiles = []
        for name in ("reach", "grasp", "lift", "release"):
            i = p["_i"][name]
            if i is None:
                tiles.append(np.full((th, tw, 3), 40, np.uint8))
                continue
            im = cv2.imread(str(fd / f"{i + 1:04d}.jpg"))
            h = hands[p["hand"]][i]
            if h is not None:
                for u, v in h["uv"]:
                    cv2.circle(im, (int(u), int(v)), 6, (0, 0, 255) if p["hand"] == "left" else (255, 80, 0), -1)
            cv2.putText(im, f"{name} {i / res['fps']:.1f}s", (10, 50), 0, 1.6, (0, 255, 255), 4)
            tiles.append(cv2.resize(im, (tw, th)))
        lab = np.full((th, 260, 3), 255, np.uint8)
        lines = [f"#{p['order']} {p['item']}", f"hand: {p['hand']}", f"to: {p['target']}{' (seen)' if p['release_confirmed'] else ''}",
                 f"reach {p['reach_s']}s grasp {p['grasp_s']}s", f"transport {p['transport_s']}s",
                 (p["approach"] or {}).get("from", "approach: ?")[:30]]
        for k, s in enumerate(lines):
            cv2.putText(lab, s, (6, 30 + 34 * k), 0, 0.62, (0, 0, 0), 2)
        rows.append(np.hstack([lab] + tiles))
    if not rows:
        im = cv2.resize(cv2.imread(str(fd / "0001.jpg")), (tw, th))
        rows = [np.hstack([np.full((th, 260, 3), 255, np.uint8), im])]
        cv2.putText(rows[0], "no picks found", (6, 40), 0, 0.8, (0, 0, 200), 2)
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0)), constant_values=128) for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def score(picks: List[Dict], gt: List[Dict], tol_s: float = 1.0) -> Dict:
    """Detected picks vs hand labels: matched by grasp time only (the most pairs within tol_s, then the
    least total time error; hands and names are not used to match); then is the hand right, is the
    release within tol_s. GT picks without a time can't be matched."""
    from scipy.optimize import linear_sum_assignment

    m = []
    if picks and gt:
        big = 1e3
        C = np.full((len(picks), len(gt)), big)
        for i, p in enumerate(picks):
            for j, g in enumerate(gt):
                if g.get("grasp") is not None and abs(p["t_grasp"] - g["grasp"]) <= tol_s:
                    C[i, j] = abs(p["t_grasp"] - g["grasp"]) - 10.0  # a pair always beats no pair
        r, c = linear_sum_assignment(C)
        m = [(int(i), int(j)) for i, j in zip(r, c) if C[i, j] < big]
    hand_ok = sum(picks[i]["hand"] == gt[j]["hand"] for i, j in m)
    rel = [(picks[i]["t_release"], gt[j].get("release")) for i, j in m]
    rel_ok = sum(a is not None and b is not None and abs(a - b) <= tol_s for a, b in rel)
    return {"true": len(gt), "found": len(m), "missed": len(gt) - len(m), "false": len(picks) - len(m),
            "hand_ok": hand_ok, "release_ok": rel_ok,
            "grasp_err_s": [round(abs(picks[i]["t_grasp"] - gt[j]["grasp"]), 2) for i, j in m],
            "match": [[picks[i]["item"], gt[j]["item"]] for i, j in sorted(m)]}


def summary(out: Path) -> Tuple[str, Dict]:
    from roplay.vid2sim.tasks import Take, merge

    rt = json.loads((out / "runtime.json").read_text()) if (out / "runtime.json").exists() else {}
    gt = json.loads((out / "manual_gt.json").read_text()) if (out / "manual_gt.json").exists() else {}
    rows, takes, allp = [], [], []
    for f in sorted((out / "specs").glob("*.json")):
        r = json.loads(f.read_text())
        t = r["take"]
        for st in t["steps"]:  # merge across clips on the item's noun, not its colour
            st["item"] = st["item"].split()[-1] if st["item"] else st["item"]
        takes.append(Take.from_json(t))
        ps = r["picks"]
        allp += ps
        g = gt.get(r["clip"], {})
        sc = score(ps, g["picks"]) if g else None
        rows.append({
            "clip": r["clip"], "dur_s": round(r["frames"] / r["fps"], 1), "picks": len(ps),
            "to_tub": sum(p["target"] == "grey tub" for p in ps), "seen_in_tub": sum(p["release_confirmed"] for p in ps),
            "order": " > ".join(f"{p['item']} ({p['hand'][0].upper()})" for p in ps),
            "reach_s": _med([p["reach_s"] for p in ps]), "grasp_s": _med([p["grasp_s"] for p in ps]),
            "transport_s": _med([p["transport_s"] for p in ps]),
            "head_p90": r["camera"]["head_speed_p90"], "cam_inliers": r["camera"]["inlier_median"],
            "runtime_s": rt.get(r["clip"], {}), "score": sc, "gt_note": g.get("note", ""),
            "bimanual_overlap_s": r.get("bimanual_overlap_s"),
        })
    model = merge(takes)
    md = ["| clip | s | true picks | found | missed | false | hand right | release +-1 s | found -> tub (item seen there) "
          "| order found (hand) | reach / grasp / transport s (median) | head p90 (widths/s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = {"true": 0, "found": 0, "missed": 0, "false": 0, "hand_ok": 0, "release_ok": 0}
    for x in rows:
        sc = x["score"] or {}
        for k in tot:
            tot[k] += sc.get(k, 0)
        md.append(f"| {x['clip'][-8:]} | {x['dur_s']} | {sc.get('true', '?')} | {sc.get('found', '?')} | {sc.get('missed', '?')} | "
                  f"{sc.get('false', '?')} | {sc.get('hand_ok', '?')} | {sc.get('release_ok', '?')} | {x['to_tub']} ({x['seen_in_tub']}) | "
                  f"{x['order']} | {x['reach_s']} / {x['grasp_s']} / {x['transport_s']} | {x['head_p90']} |")
    md.append(f"| **all** | | **{tot['true']}** | **{tot['found']}** | {tot['missed']} | {tot['false']} | {tot['hand_ok']} | "
              f"{tot['release_ok']} | | | | |")
    rtm = ["", "| clip | decode | stt | hands | sam3 | events | total s |", "|---|---|---|---|---|---|---|"]
    for x in rows:
        r_ = x["runtime_s"]
        rtm.append(f"| {x['clip'][-8:]} | " + " | ".join(str(r_.get(k, "-")) for k in ("decode", "stt", "hands", "objects", "events"))
                   + f" | {round(sum(r_.values()), 1)} |")
    js = {"rows": rows, "total": tot, "priors": priors(allp),
          "merged": {"items_in_every_take": model.items, "invariants": model.invariants,
                     "variants": [v.describe() for v in model.variants]}}
    return "\n".join(md + rtm) + "\n", js


def priors(picks: List[Dict]) -> Dict:
    """Across picks: phase durations (median, 25-75 %), approach headings, palm facing, aperture, which
    hand, lean: the numbers a planner's naturalness score can use as priors."""
    from collections import Counter

    def q(xs):
        xs = [x for x in xs if x is not None]
        return None if not xs else {"n": len(xs), "median": round(float(np.median(xs)), 2),
                                    "p25": round(float(np.percentile(xs, 25)), 2), "p75": round(float(np.percentile(xs, 75)), 2)}

    return {"reach_s": q([p["reach_s"] for p in picks]), "grasp_s": q([p["grasp_s"] for p in picks]),
            "transport_s": q([p["transport_s"] for p in picks]),
            "approach_heading_deg": q([(p["approach"] or {}).get("heading_deg") for p in picks]),
            "approach_from": dict(Counter((p["approach"] or {}).get("from", "?") for p in picks)),
            "palm": dict(Counter((p["palm_at_grasp"] or {}).get("kind", "?") for p in picks)),
            "aperture_at_grasp_cm": q([p["aperture_cm"]["at_grasp"] for p in picks]),
            "aperture_max_reach_cm": q([p["aperture_cm"]["max_reach"] for p in picks]),
            "hand": dict(Counter(p["hand"] for p in picks)),
            "lean_at_grasp": q([p["head"]["lean_at_grasp"] for p in picks])}


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 2) if xs else None
