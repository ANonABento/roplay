"""The pose watcher: what a person does in front of the robot, as events, from 2-D keypoints and rules (no LLM, no
frame leaves the robot).

    PoseFrame (roplay.social.pose_source) ---> one track (the main person) ---> features per frame
        size     torso length / image height (near or far)
        facing   nose between the shoulders
        still    the hips hardly move
        raise    each wrist's height over the hips, in torso lengths (1 = the shoulders), and how far out
        drop     the nose's height under the shoulder midpoint, in torso lengths (a bow takes it down)
    ---> events: approached, waved, bowed, left   (each with a confidence and when its motion began)
    ---> gate: min confidence, a cooldown per kind, a gap between any two (WatchEvent.accepted / why)

Lengths are in the person's own standing torso length (a running median over frames where they stand upright), so
the rules hold at any distance. The numbers are in configs/social/watcher.yaml. Only the main (largest) person is
tracked: several people at once is not handled here.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import yaml

from roplay.social.pose_source import PersonPose, PoseFrame

RULES = Path(__file__).resolve().parents[2] / "configs" / "social" / "watcher.yaml"
APPROACHED, WAVED, BOWED, LEFT = "approached", "waved", "bowed", "left"
UNIT_FRAMES = 10  # frames in the standing-torso running median (recent: a person walking up grows in view)
UPRIGHT_DROP = 0.0  # a frame counts toward the standing torso while the nose is above the shoulders


def load_watch_rules(path: Path | str = RULES) -> Dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Feat:
    t: float
    seen: bool
    conf: float = 0.0
    size: float = np.nan
    facing: bool = False
    hip: Optional[np.ndarray] = None  # px
    unit: float = np.nan  # px, this frame's torso length
    drop: float = np.nan  # torso lengths (standing unit)
    raise_: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)  # side -> (height, out, conf)
    hands_low: Optional[bool] = None  # both seen wrists below the knees (None: not seen)


@dataclass
class WatchEvent:
    t: float  # when it was decided (frame time)
    kind: str
    confidence: float
    began: float  # when the motion began (the drop's start, the hand going up, the person appearing)
    detail: str = ""
    accepted: bool = False
    why: str = ""


class Watcher:
    """Feed it pose frames in time order (`feed`); it returns the events decided on that frame (accepted or not)."""

    def __init__(self, rules: Optional[Dict] = None, min_kp_conf: Optional[float] = None):
        """`min_kp_conf`: the pose source's own keypoint floor, when its confidences are on another scale (RTMPose's
        SimCC peaks are not MediaPipe's visibilities)."""
        self.R = dict(rules or load_watch_rules())
        if min_kp_conf is not None:
            self.R["min_kp_conf"] = float(min_kp_conf)
            self.R["min_person_score"] = float(min_kp_conf)
        self.feats: Deque[Feat] = deque(maxlen=400)
        self.units: Deque[float] = deque(maxlen=UNIT_FRAMES)
        self.events: List[WatchEvent] = []
        self.last_seen: Optional[float] = None
        self.first_seen: Optional[float] = None
        self.was_near = False
        self._wave_from: Optional[float] = None
        self._wave_gap = 0
        self._wave_conf: List[float] = []
        self._bow: Optional[Dict] = None
        self._did_approach = False
        self._last_accept: Dict[str, float] = {}
        self._last_any: Optional[float] = None

    # --- features ----------------------------------------------------------------------------------------------
    def _unit(self) -> float:
        return float(np.median(self.units)) if self.units else np.nan

    def _features(self, pf: PoseFrame) -> Feat:
        R, ok = self.R, self.R["min_kp_conf"]
        p: Optional[PersonPose] = pf.main_person()
        if p is None or p.score < R["min_person_score"] or not (p.seen("l_sho", ok) and p.seen("r_sho", ok)):
            return Feat(pf.t, False)
        ls, rs = p.kp["l_sho"], p.kp["r_sho"]
        sh = 0.5 * (ls + rs)
        width = abs(float(ls[0] - rs[0]))
        hips = p.seen("l_hip", ok) and p.seen("r_hip", ok)
        hip = 0.5 * (p.kp["l_hip"] + p.kp["r_hip"]) if hips else None
        unit_now = float(np.linalg.norm(hip - sh)) if hip is not None else np.nan
        f = Feat(pf.t, True, conf=float(np.mean([p.conf.get(n, 0.0) for n in ("l_sho", "r_sho", "nose")])))
        f.hip, f.unit = (hip if hip is not None else sh), unit_now
        if p.seen("nose", ok):
            m = R["facing"]["margin"] * width
            lo, hi = min(ls[0], rs[0]) - m, max(ls[0], rs[0]) + m
            f.facing = bool(lo <= p.kp["nose"][0] <= hi)
            ref = self._unit() if self.units else unit_now
            if np.isfinite(ref) and ref > 0:
                f.drop = float(p.kp["nose"][1] - sh[1]) / ref
                if np.isfinite(unit_now) and f.drop < UPRIGHT_DROP:
                    self.units.append(unit_now)
        unit = self._unit()
        if np.isfinite(unit) and unit > 0:
            f.size = unit / pf.size[1]
            base_y = hip[1] if hip is not None else sh[1] + unit
            out_dir = {"l": np.sign(ls[0] - rs[0]), "r": np.sign(rs[0] - ls[0])}
            for s in ("l", "r"):
                w = f"{s}_wri"
                if p.seen(w, ok):
                    height = float(base_y - p.kp[w][1]) / unit
                    out = float((p.kp[w][0] - p.kp[f"{s}_sho"][0]) * out_dir[s]) / unit
                    f.raise_[s] = (height, out, p.conf[w])
        knees = [p.kp[k][1] for k in ("l_knee", "r_knee") if p.seen(k, ok)]
        wrists = [p.kp[w][1] for w in ("l_wri", "r_wri") if p.seen(w, ok)]
        if knees and wrists:
            f.hands_low = bool(min(wrists) > min(knees))
        return f

    def _still(self, t: float) -> bool:
        R = self.R["still"]
        pts = [(f.t, f.hip) for f in self.feats if f.seen and f.hip is not None and f.t >= t - R["window_s"]]
        unit = self._unit()
        if len(pts) < 2 or not np.isfinite(unit):
            return False
        (t0, a), (t1, b) = pts[0], pts[-1]
        return bool(t1 > t0 and np.linalg.norm(b - a) / unit / (t1 - t0) <= R["max_speed"])

    # --- the rules -----------------------------------------------------------------------------------------------
    def _approached(self, f: Feat) -> Optional[WatchEvent]:
        R = self.R["approached"]
        if self._did_approach or not f.seen or not np.isfinite(f.size) or f.size < R["near_size"]:
            return None
        past = [x.size for x in self.feats if x.seen and np.isfinite(x.size) and x.t >= f.t - R["grow_window_s"]]
        steady = [x for x in self.feats if x.t >= f.t - R["still_s"]]
        if not past or f.size / min(past) < R["grow"]:
            if not (self.first_seen is not None and f.t - self.first_seen < R["grow_window_s"]):
                return None  # (someone who was already near when first seen also counts once still)
        if not steady or not all(x.seen and x.facing for x in steady) or not self._still(f.t):
            return None
        self._did_approach = True
        return WatchEvent(f.t, APPROACHED, float(np.mean([x.conf for x in steady])), self.first_seen or f.t,
                          f"size {f.size:.2f}")

    def _waved(self, f: Feat) -> Optional[WatchEvent]:
        R = self.R["waved"]
        up = None
        if f.seen and f.facing:
            for s, (h, out, c) in f.raise_.items():
                if h >= R["raised"] and out >= R["out"]:
                    up = (s, c)
        if up is not None and self._still(f.t):
            if self._wave_from is None:
                self._wave_from, self._wave_conf = f.t, []
            self._wave_gap = 0
            self._wave_conf.append(up[1])
            if f.t - self._wave_from >= R["hold_s"]:
                e = WatchEvent(f.t, WAVED, float(np.mean(self._wave_conf)), self._wave_from, f"{up[0]} hand")
                self._wave_from = None
                return e
        elif self._wave_from is not None:
            self._wave_gap += 1
            if self._wave_gap > R["gap_frames"]:
                self._wave_from = None
        return None

    def _bowed(self, f: Feat) -> Optional[WatchEvent]:
        R = self.R["bowed"]
        base_frames = [x.drop for x in self.feats if x.seen and np.isfinite(x.drop) and x.t >= f.t - R["baseline_s"]
                       and x.t < f.t]
        b = self._bow
        if b is None:
            if not f.seen or not np.isfinite(f.drop) or len(base_frames) < 2:
                return None
            base = float(np.median(base_frames))
            if f.drop - base >= 0.5 * R["drop"] and f.facing and self._still(f.t):  # a walker's head bobs
                self._bow = {"base": base, "began": f.t, "deep": f.drop - base, "conf": [f.conf], "low": False,
                             "down": 0, "lost": 0}
            return None
        if f.t - b["began"] > R["max_s"]:
            self._bow = None
            return None
        if not f.seen:
            if R["lost_counts_as_down"]:
                b["lost"] += 1
                if b["lost"] >= R["min_down_frames"]:  # lost for a while after the head began to drop: down
                    b["deep"] = max(b["deep"], R["drop"])
            return None
        if f.hands_low and R["hands_above_knee"]:
            b["low"] = True
        if np.isfinite(f.drop):
            rise = f.drop - b["base"]
            b["down"] += int(rise >= R["drop"])
            if b["down"] >= R["min_down_frames"]:
                b["deep"] = max(b["deep"], rise)
            b["conf"].append(f.conf)
            if b["deep"] >= R["drop"] and rise <= R["back"] * R["drop"]:
                self._bow = None
                if b["low"]:
                    return WatchEvent(f.t, BOWED, 0.0, b["began"], "hands below the knees: a bend, not a bow")
                seen = len(b["conf"]) / (len(b["conf"]) + b["lost"])
                return WatchEvent(f.t, BOWED, float(np.mean(b["conf"])) * (0.5 + 0.5 * seen), b["began"],
                                  f"drop {b['deep']:.2f} torso, {b['down']} frames down, {b['lost']} unseen")
        return None

    def _left(self, f: Feat) -> Optional[WatchEvent]:
        if f.seen:
            if np.isfinite(f.size) and f.size >= 0.7 * self.R["approached"]["near_size"]:
                self.was_near = True
            return None
        if self.was_near and self.last_seen is not None and f.t - self.last_seen >= self.R["left"]["absent_s"]:
            self.was_near, self._did_approach = False, False
            return WatchEvent(f.t, LEFT, 1.0, self.last_seen, f"unseen {f.t - self.last_seen:.1f} s")
        return None

    # --- the gate ------------------------------------------------------------------------------------------------
    def _gate(self, e: WatchEvent) -> WatchEvent:
        if e.confidence < self.R["min_confidence"]:
            e.why = f"confidence {e.confidence:.2f} < {self.R['min_confidence']}"
        elif e.t - self._last_accept.get(e.kind, -1e9) < self.R["cooldown_s"][e.kind]:
            e.why = f"cooldown ({e.kind} {e.t - self._last_accept[e.kind]:.1f} s ago)"
        elif self._last_any is not None and e.t - self._last_any < self.R["global_gap_s"]:
            e.why = "too close to the last response"
        else:
            e.accepted, e.why = True, "ok"
            self._last_accept[e.kind] = self._last_any = e.t
        return e

    def interrupted(self, t: float) -> None:
        """The view was not the person's (the robot's own arm in front of the camera): drop half-seen gestures, and
        do not count the gap as the person gone."""
        self._bow, self._wave_from = None, None
        if self.last_seen is not None:
            self.last_seen = t

    def feed(self, pf: PoseFrame) -> List[WatchEvent]:
        f = self._features(pf)
        out = []
        if f.seen:
            if self.last_seen is None or pf.t - self.last_seen > self.R["lost_s"]:
                self.first_seen = pf.t  # a new track
                self._did_approach = False
            self.last_seen = pf.t
        for rule in (self._approached, self._waved, self._bowed, self._left):
            e = rule(f)
            if e is not None:
                out.append(self._gate(e))
        self.feats.append(f)
        self.events += out
        return out
