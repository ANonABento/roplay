"""Open-vocabulary detection for navigation: masks of named things in one head look (landmarks: tables, ping pong
tables, shelves, counters, bins, doors; items: what people ask for). One interface, two engines:

    det = TwinDetector(sim.labels)                    # the twin: MuJoCo's segmentation render + a detector's errors
    det = Sam3Detector()                              # the robot: SAM 3's open-vocabulary (text) head, the eyes' engine
    hits = det.detect(view, LANDMARKS + ITEM_WORDS)   # [Detection(label, mask, score)]

The robot's engine is the one the eyes already run (`perception/eyes/segment.make_segmenter`: SAM 3, torch on the
Thor): one image encoding per look, then one text prompt per word (`seg.text(enc, word)`). Its cost per look on the
Thor (docs/research 12-05: ~0.8 s encode + ~0.1 s per text prompt, unmeasured warm) sets how often navigation may
look (landmarks.LOOK_EVERY_M) and how many words a look asks (`budget_words`).

`TwinDetector` is not a model: masks are exact (the segmentation render), so what it tests is the plumbing, the
lifting and the merging. A detector's errors are put in on purpose (each a TWIN GUESS until the robot's looks are
graded): a miss rate that grows with range and with a small image footprint, distractors mislabelled as a landmark
(a cabinet called a counter), and stray false items. When a distractor's own word is asked too (naming.py's
ROPLAY_LOOK_NAMING), it is found as itself as well and the two words' scores compete (P_OWN_WORD, P_WRONG_WINS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np

LANDMARKS = ("ping pong table", "table", "shelf", "counter", "bin", "door",  # the landmark words (user 12-15)
             "conveyor belt")  # robot 1's room (user 12-17: a conveyor belt, a table, a shelf); +0.1 s of Thor GPU a look
ITEM_WORDS = ("soda can", "mug", "tennis ball", "remote", "book")  # things people ask for (house_twin.ITEMS)

# --- the twin detector's errors (TWIN GUESS: to be replaced by the robot looks' graded rates) ---------------------------
P_DETECT_NEAR = 0.92  # a thing well in view (big enough, near) is found this often per look
NEAR_M = {"landmark": 4.5, "item": 2.2}  # m: found at P_DETECT_NEAR within this range ...
FAR_M = {"landmark": 7.0, "item": 3.5}  # ... falling to 0 at this range (SAM 3 on a 640 x 400 frame: a can at 3 m is
#                                         ~7 px wide)
MIN_PX = {"landmark": 300, "item": 25}  # px of mask below which nothing is found
MISLABEL = {"cabinet": ("counter", 0.25), "sofa": ("table", 0.10), "armchair": ("bin", 0.05)}  # distractor ->
#   (the landmark word a detector may call it, per look in view): consistent confusions, the hard kind of false one
P_OWN_WORD = 0.8  # a distractor asked by its own word (naming.py's layer 1) is found as itself this x a landmark's rate
P_WRONG_WINS = 0.25  # ... and when its MISLABEL word is said on it too, that one scores higher this often (12-21 real
#                      looks: the cabinet's own word won 2 of 2 over "door", 0.91 vs 0.83; on the conveyor "table" won 1
#                      of 4 looks over "conveyor belt"; a TWIN GUESS between those)
P_STRAY_ITEM = 0.03  # per look: an item word on a random patch of furniture (a stray, inconsistent false item)
SCORE_RANGE = (0.55, 0.95)


@dataclass
class Detection:
    label: str
    mask: np.ndarray  # HxW bool
    score: float
    kind: str = "landmark"  # landmark / item


class Detector(Protocol):
    def detect(self, view, words: Sequence[str]) -> List[Detection]: ...


def kind_of(word: str) -> str:
    return "item" if word in ITEM_WORDS else "landmark"


class TwinDetector:
    """Detections from a HeadView's segmentation (house_twin), with a detector's errors (module doc)."""

    def __init__(self, labels: Sequence[str], seed: int = 0, perfect: bool = False):
        self.labels = list(labels)
        self.rng = np.random.default_rng(seed)
        self.rng_own = np.random.default_rng([seed, 1])  # (a distractor's own word: its own stream, so asking it
        #                                                 leaves every other draw as it was -- paired benches)
        self.perfect = perfect
        self.calls = 0

    def _p(self, kind: str, rng_m: float, px: int) -> float:
        if px < MIN_PX[kind]:
            return 0.0
        if self.perfect:
            return 1.0
        near, far = NEAR_M[kind], FAR_M[kind]
        return P_DETECT_NEAR * float(np.clip((far - rng_m) / (far - near), 0.0, 1.0))

    def detect(self, view, words: Sequence[str]) -> List[Detection]:
        self.calls += 1
        out: List[Detection] = []
        want = set(words)
        for k, name in enumerate(self.labels):
            mask = view.seg == k
            px = int(mask.sum())
            if not px:
                continue
            r = float(np.median(view.depth[mask]))
            word = name[5:] if name.startswith("item:") else name
            if word in want and name in MISLABEL and not self.perfect:
                out += self._distractor(name, mask, r, px, want)  # (only when its own word is asked: naming.py)
            elif word in want:
                kind = kind_of(word)
                if self.rng.random() < self._p(kind, r, px):
                    out.append(Detection(word, mask, float(self.rng.uniform(*SCORE_RANGE)), kind))
            elif name in MISLABEL and not self.perfect:
                said, p = MISLABEL[name]
                if said in want and self.rng.random() < p * self._p("landmark", r, px) / P_DETECT_NEAR:
                    out.append(Detection(said, mask, float(self.rng.uniform(SCORE_RANGE[0], 0.75)), "landmark"))
        items = [w for w in words if kind_of(w) == "item"]
        if items and not self.perfect and self.rng.random() < P_STRAY_ITEM:
            furn = [k for k, n in enumerate(self.labels) if not n.startswith("item:") and (view.seg == k).any()]
            if furn:
                k = int(self.rng.choice(furn))
                ys, xs = np.nonzero(view.seg == k)
                i = int(self.rng.integers(len(ys)))
                mask = np.zeros_like(view.seg, bool)
                mask[max(0, ys[i] - 3):ys[i] + 3, max(0, xs[i] - 3):xs[i] + 3] = True
                mask &= view.seg == k
                out.append(Detection(str(self.rng.choice(items)), mask, float(self.rng.uniform(0.5, 0.65)), "item"))
        return out


    def _distractor(self, name: str, mask: np.ndarray, r: float, px: int, want) -> List[Detection]:
        """A distractor whose own word is asked: itself (P_OWN_WORD), its consistent confusion as before; when both
        are said the confusion out-scores it P_WRONG_WINS of the time."""
        out: List[Detection] = []
        said, p = MISLABEL[name]
        p_lm = self._p("landmark", r, px)
        mis = said in want and self.rng.random() < p * p_lm / P_DETECT_NEAR  # (the confusion: drawn as when not asked)
        s_mis = float(self.rng.uniform(SCORE_RANGE[0], 0.75)) if mis else 0.0
        own = self.rng_own.random() < P_OWN_WORD * p_lm
        s_own = float(self.rng_own.uniform(0.6, SCORE_RANGE[1]))
        if own and mis:
            wrong_wins = self.rng_own.random() < P_WRONG_WINS
            lo, hi = sorted((s_own, s_mis))
            if lo == hi:
                hi = min(1.0, lo + 0.01)
            s_own, s_mis = (lo, hi) if wrong_wins else (hi, lo)
        if own:
            out.append(Detection(name, mask, s_own, "landmark"))
        if mis:
            out.append(Detection(said, mask, s_mis, "landmark"))
        return out


class Sam3Detector:
    """SAM 3's text head on the look's colour image (the robot's engine; the eyes' segmenter). `view.rgb` needed."""

    MIN_SCORE = 0.5  # a mask scored under this is not a detection (segment.py's own threshold for text masks)

    def __init__(self, seg=None):
        if seg is None:
            from roplay.perception.eyes.segment import make_segmenter

            seg = make_segmenter()
        self.seg = seg

    def detect(self, view, words: Sequence[str]) -> List[Detection]:
        if getattr(view, "rgb", None) is None:
            return []
        enc = self.seg.encode(view.rgb)
        out: List[Detection] = []
        for w in words:
            for m in self.seg.text(enc, w) or []:
                score = float(getattr(m, "score", 1.0))
                mask = np.asarray(getattr(m, "mask", m), bool)
                if score >= self.MIN_SCORE and mask.any():
                    out.append(Detection(w, mask, score, kind_of(w)))
        return out


def budget_words(words: Sequence[str], per_word_s: float, encode_s: float, every_s: float, gpu_share: float) -> int:
    """How many words one look may ask so the detector stays inside `gpu_share` of the GPU when a look comes every
    `every_s` seconds (encode once + per_word_s each)."""
    room = gpu_share * every_s - encode_s
    return max(0, min(len(words), int(math.floor(room / per_word_s)))) if per_word_s > 0 else len(words)


__all__ = ["Detection", "Detector", "ITEM_WORDS", "LANDMARKS", "Sam3Detector", "TwinDetector", "budget_words", "kind_of"]
