"""The ball eye's robustness layer (12-06) around the learned net (roplay.rally.ball_net.NetBallDetector),
for the two weak spots the 12-05 evaluation found:

1. **Far range (> ~2.5 m: the far half of the table and the person's end).** At 1/2 decode a 40 mm ball at
   3 m is ~3-4 px across: below what the net learned well. A full-resolution crop of the far region (the
   table-frame box beyond FAR_FROM_HEAD_M from the head, projected into each view) shows it at 2x the
   pixels -- the size the net is good at -- and the net runs on that crop at scale 1. While tracking a far
   ball the window around the prediction is cut from the full-resolution frame too. Default
   (far="fallback"): both only when the 1/2-res pass found no pair (12-06: every whole-frame search with
   the far crop put the R1 eyes p90 at 33 ms vs the 25 ms budget, for no measurable gain at <= 3.5 m on
   the synthetic set).
2. **Still balls** (the net leans on the frame difference). The colour blobs (stereo.find_blobs, orange
   only) are extra candidates: `colour="fallback"` in an extra pairing pass when no pair of the net's
   detections passed the tracker's gates (StereoTracker calls `fallback`), `"always"` added to the net's
   every time. **Off by default**: on whole flights they took strays for a hidden ball (12-06); use them
   where the ball is still (R1 eye holds, static marks: `--detector robust+still`). The tracker's stereo
   pairing, range / size / play-volume gates and prediction gate decide as before -- nothing here
   bypasses them. No fallback runs while a ball is tracked faster than STILL_V_MS.

StereoTracker calls `find_ex(L, R, Lp, Rp, scale, raw, pred, tracker)` when the detector has it: L / R the
frames at 1/scale, raw the frames as they came (JPEG bytes or RGB), pred the predicted ball (left camera
frame) or None. Full-resolution decodes happen only for whole-frame searches and far windows; their cost
is reported by scripts/ball_eye_eval.py latency.

    from roplay.rally.ball_eye import RobustBallDetector
    tr = StereoTracker(rig, T, detector=RobustBallDetector(NetBallDetector()), refine=True)       # in play
    tr = StereoTracker(rig, T, detector=RobustBallDetector(NetBallDetector(), colour="fallback"), refine=True)  # still balls
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

FAR_FROM_HEAD_M = 2.3  # the far crop covers table-frame points at least this far (x) from the head
FAR_BOX = ((-0.0, 2.8), (-1.2, 1.2), (-0.05, 1.1))  # table frame x (added to head x + FAR_FROM_HEAD_M), y, z
FAR_WIN = 256  # full-resolution px: the window around a far prediction
FAR_TRACK_M = 2.5  # a predicted ball this far (camera range) is tracked in a full-resolution window
DEDUP_PX = 6.0  # full-res px: detections closer than this (or their radius) are one
STILL_V_MS = 1.0  # m/s: a track slower than this (a ball held, on a stand, rolling) may use the fallbacks


def _dedup(primary: List, extra: List) -> List:
    """primary + those of extra not within max(DEDUP_PX, r) of a primary one."""
    out = list(primary)
    for b in extra:
        if all(np.hypot(b.u - a.u, b.v - a.v) > max(DEDUP_PX, a.r_px, b.r_px) for a in out):
            out.append(b)
    return out


class RobustBallDetector:
    def __init__(self, net, far="fallback", colour: Optional[str] = None, far_from_head: float = FAR_FROM_HEAD_M,
                 max_colour: int = 3):
        """net: a NetBallDetector. far: full-resolution crops for the far region -- "fallback" (default:
        the far crop only in the tracker's second pass, the far window only when the 1/2-res window found
        nothing; a full-res JPEG decode costs ~20 ms on this laptop's CPU), True / "always" (every
        whole-frame search, and far windows first), or False. colour: None (default), "fallback" (for
        still balls: R1 eye holds, static marks) or "always". 12-06 whole-flight eval: the colour fallback
        took strays for a hidden / absent ball (wrong fixes 1.0% -> 3.2%), so it is off in play."""
        far = "always" if far is True else far
        self.net, self.far, self.colour, self.far_from_head, self.max_colour = net, far, colour, far_from_head, max_colour
        self._prev_raw: Optional[Tuple] = None
        self._full: dict = {}  # id(raw) -> decoded full-res frame (this pair and the one before)
        self._ctx = None  # (raw, prev_raw, tracker) of a whole-frame search: the fallback's far crop
        self._fb_frame, self._fb_left = None, []  # the fallback stages left for this pair
        self._colour_track = False  # the last pair needed the colour stage
        self._fb_off = False  # this pair: a ball tracked in flight -> no fallbacks
        self.stats = {"whole": 0, "far_crop": 0, "far_win": 0, "near_win": 0, "colour_added": 0}

    # the plain hooks (no raw frames): the net as it is, plus colour candidates
    def find(self, L, R, Lp, Rp, scale: int):
        return self._colour(L, R, scale, self.net.find(L, R, Lp, Rp, scale))

    def find_roi(self, L, R, Lp, Rp, scale, ol, orr, size):
        return self.net.find_roi(L, R, Lp, Rp, scale, ol, orr, size)

    # --- the full hook --------------------------------------------------------------------------
    def _decode_full(self, raw):
        from roplay.rally.stereo import decode

        k = id(raw)
        if k not in self._full:
            self._full[k] = decode(raw, 1)
        return self._full[k]

    def find_ex(self, L, R, Lp, Rp, scale: int, raw: Sequence, pred: Optional[np.ndarray], tracker):
        prev_raw, self._prev_raw = self._prev_raw, tuple(raw)
        keep = {id(x) for x in raw} | ({id(x) for x in prev_raw} if prev_raw else set())
        self._full = {k: v for k, v in self._full.items() if k in keep}
        I4 = np.eye(4)
        self._ctx = None
        colour_track, self._colour_track = self._colour_track, False  # (fallback's colour stage sets it again)
        # a ball tracked in flight that the net loses is nearly always hidden (paddle, body, out of view): no
        # fallbacks then -- 12-06 seq: they took strays for it (wrong fixes 1.0% -> 5.8%) and derailed tracks
        last = getattr(tracker, "last", None)
        self._fb_off = bool(pred is not None and last is not None and last[2] is not None
                            and float(np.linalg.norm(last[2])) >= STILL_V_MS)
        if pred is not None:
            # (a track the colour stage kept -- a still ball -- skips the far window's full-res decode)
            far_track = (bool(self.far) and float(np.linalg.norm(pred)) > FAR_TRACK_M and not colour_track
                         and (self.far == "always" or not self._fb_off))
            tries = ["far", "near"] if far_track and self.far == "always" else ["near", "far"] if far_track else ["near"]
            for kind in tries:
                if kind == "far":
                    got = self._far_window(raw, prev_raw, pred, tracker)
                elif tracker.net_win:
                    wl = tracker._win_origin(tracker.rig.left, I4, pred, L.shape)
                    wr = tracker._win_origin(tracker.rig.right, tracker.rig.T_lr, pred, R.shape)
                    got = self.net.find_roi(L, R, Lp, Rp, scale, wl, wr, tracker.net_win) if wl is not None and wr is not None else None
                else:
                    got = None
                if got is not None and got[0] and got[1]:
                    self.stats["far_win" if kind == "far" else "near_win"] += 1
                    return got
        self.stats["whole"] += 1
        bl, br = self.net.find(L, R, Lp, Rp, scale)
        if self.far == "always":
            bl, br = self._add_far(raw, prev_raw, tracker, (bl, br))
        elif self.far:
            self._ctx = (raw, prev_raw, tracker)
        return self._colour(L, R, scale, (bl, br))

    def _add_far(self, raw, prev_raw, tracker, dets):
        fl, fr = self._far_crop(raw, prev_raw, tracker)
        if fl or fr:
            self.stats["far_crop"] += 1
        return _dedup(fl, dets[0]), _dedup(fr, dets[1])  # the full-resolution fix first (it is the sharper one)

    def fallback(self, L, R, scale, dets):
        """StereoTracker's extra passes while no pair of `dets` passed its gates, one stage a call, cheapest
        first: the colour blobs (colour="fallback"; ~1 ms), then -- after a whole-frame search -- the far
        region's full-resolution finds (far="fallback"; a full-res decode). Returns dets with the stage's
        candidates added, or None when there are no stages left."""
        if self._fb_frame is not self._prev_raw:  # a new pair: its stages from the start
            self._fb_frame = self._prev_raw
            self._fb_left = [] if self._fb_off else \
                (["colour"] if self.colour == "fallback" else []) + (["far"] if self.far == "fallback" else [])
        while self._fb_left:
            stage = self._fb_left.pop(0)
            if stage == "colour":
                self.stats["fallback_calls"] = self.stats.get("fallback_calls", 0) + 1
                self._colour_track = True
                return self._colour(L, R, scale, dets, force=True)
            if self._ctx is not None:
                ex = self._add_far(*self._ctx, dets)
                self._ctx = None
                return ex
        return None

    def _colour(self, L, R, scale, dets, force: bool = False):
        if not self.colour or (self.colour == "fallback" and not force):
            return dets
        from roplay.rally.stereo import find_blobs

        bl, br = dets
        out = []
        for img, d in ((L, bl), (R, br)):
            c = sorted(find_blobs(img, scale), key=lambda b: -b.r_px)[: self.max_colour]
            new = _dedup(d, c)
            self.stats["colour_added"] += len(new) - len(d)
            out.append(new)
        return out[0], out[1]

    # --- full-resolution pieces -------------------------------------------------------------------
    def _boxes(self, tracker) -> List[Optional[Tuple[int, int, int, int]]]:
        """Full-res pixel boxes (u0, v0, u1, v1) of the far region in the left / right views (None: not in view)."""
        T = tracker.T_cam_table
        hx = float(T[0, 3])
        (x0, x1), (y0, y1), (z0, z1) = FAR_BOX
        xs = (hx + self.far_from_head + x0, hx + self.far_from_head + x1)
        corners = np.array([[x, y, z, 1.0] for x in xs for y in (y0, y1) for z in (z0, z1)])
        p_left = (np.linalg.inv(T) @ corners.T).T[:, :3]
        out = []
        for cam, Tc in ((tracker.rig.left, np.eye(4)), (tracker.rig.right, tracker.rig.T_lr)):
            pc = (np.linalg.inv(Tc) @ np.c_[p_left, np.ones(len(p_left))].T).T[:, :3]
            pc = pc[pc[:, 2] > 0.3]
            if not len(pc):
                out.append(None)
                continue
            uv = cam.project(pc)
            w, h = cam.size
            u0, v0 = int(max(0, uv[:, 0].min())), int(max(0, uv[:, 1].min()))
            u1, v1 = int(min(w, uv[:, 0].max())), int(min(h, uv[:, 1].max()))
            out.append((u0, v0, u1, v1) if u1 - u0 >= 32 and v1 - v0 >= 32 else None)
        return out

    def _run_crops(self, raw, prev_raw, boxes):
        cur, prev, offs = [], [], []
        for i, b in enumerate(boxes):
            if b is None:
                continue
            u0, v0, u1, v1 = b
            F = self._decode_full(raw[i])
            P = self._decode_full(prev_raw[i]) if prev_raw is not None else None
            cur.append(np.ascontiguousarray(F[v0:v1, u0:u1]))
            prev.append(np.ascontiguousarray(P[v0:v1, u0:u1]) if P is not None and P.shape == F.shape else None)
            offs.append((i, u0, v0))
        if not cur:
            return [], []
        # one batch needs one size: pad every crop to the largest
        H = max(c.shape[0] for c in cur)
        W = max(c.shape[1] for c in cur)
        pad = lambda im: None if im is None else np.pad(im, ((0, H - im.shape[0]), (0, W - im.shape[1]), (0, 0)), mode="edge")
        dets = self.net.detect([pad(c) for c in cur], [pad(p) for p in prev])
        from roplay.rally.stereo import Blob

        res: List[List] = [[], []]
        for (i, u0, v0), d, c in zip(offs, dets, cur):
            res[i] = [Blob(u=x + u0, v=y + v0, r_px=r, elong=1.0) for x, y, r, s in d if x < c.shape[1] and y < c.shape[0]]
        return res[0], res[1]

    def _far_crop(self, raw, prev_raw, tracker):
        return self._run_crops(raw, prev_raw, self._boxes(tracker))

    def _far_window(self, raw, prev_raw, pred, tracker):
        boxes = []
        for cam, Tc in ((tracker.rig.left, np.eye(4)), (tracker.rig.right, tracker.rig.T_lr)):
            p = np.linalg.inv(Tc) @ np.append(pred, 1.0)
            w, h = cam.size
            if p[2] < 0.3:
                return None
            uv = cam.project(p[:3][None])[0]
            n = FAR_WIN
            u0 = int(np.clip(uv[0] - n / 2, 0, w - n))
            v0 = int(np.clip(uv[1] - n / 2, 0, h - n))
            boxes.append((u0, v0, u0 + n, v0 + n))
        return self._run_crops(raw, prev_raw, boxes)
