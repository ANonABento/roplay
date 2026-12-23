"""find(phrase)'s words and helpers: a Hit, the geometry words, the phrase's noun, the segmenter's text head on a zoomed
crop, things named but out of reach (moved from roplay/perception/eyes/objects.py, which still offers every name).
`find` itself stays in objects.py: it promotes and carves new objects, which fit shapes there.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.perception.eyes.objects_common import ObjectView, _contains, _iou
from roplay.perception.eyes.segment import Mask, Segmenter


# --- find(phrase) ---------------------------------------------------------------------------------------
@dataclass
class Hit:
    oid: str
    score: float
    why: str
    far: str = ""  # oid "" only: the words name this thing, on the table but set aside as out of reach (never a pick)
    past_m: float = 0.0  # ... and how far past the arms' reach it lies


SUPERLATIVES = {
    "tallest": lambda o: o.extents[2], "tall": lambda o: o.extents[2],
    "shortest": lambda o: -o.extents[2], "short": lambda o: -o.extents[2],
    "biggest": lambda o: float(np.prod(o.extents)), "big": lambda o: float(np.prod(o.extents)),
    "largest": lambda o: float(np.prod(o.extents)), "large": lambda o: float(np.prod(o.extents)),
    "smallest": lambda o: -float(np.prod(o.extents)), "small": lambda o: -float(np.prod(o.extents)),
    "nearest": lambda o: -o.pose[0], "closest": lambda o: -o.pose[0],
    "farthest": lambda o: o.pose[0], "furthest": lambda o: o.pose[0],
    "leftmost": lambda o: o.pose[1], "left": lambda o: o.pose[1],
    "rightmost": lambda o: -o.pose[1], "right": lambda o: -o.pose[1],
}
GENERIC = {"one", "thing", "item", "object", "it", "that", "this", "stuff"}
RELATIONS = re.compile(r"\b(left of|right of|next to|behind|in front of|beside|near|on top of|under|between)\b")
TIE = 0.15  # two candidates closer than this in score: ask, don't guess


# SAM 3's text head also reads a zoomed crop around the objects (12-13, docs/research/eyes_naming_1213.md). It sees
# the 640 x 400 head image resized to 1008 x 1008, where an item is ~25 px: on the crop (the VLM's crop, grown to the
# frame's shape so nothing is stretched more than the frame) the same model found the toy mushroom in 9 of 16 phrases
# instead of 1, the flashlight 12 of 32 instead of 0, and no more things that aren't there (both keyed sets).
ZOOM_TEXT = True
ZOOM_GAIN = 1.4  # zoom only when the crop's sides are at most 1 / this of the frame's (else the frame is the crop)


LINKS = {"on", "at", "to", "in", "of", "side", "hand", "most"}  # 'the can on the right', 'on the left-hand side': no noun


COMMAND_WORDS = {"pick", "up", "grab", "take", "get", "give", "bring", "fetch", "me", "you", "could", "would"}
#  'pick that up', 'grab the cup', 'bring me the can': the asking, not the thing (SAM 3 was asked for "pick up")


def _words(phrase: str) -> List[str]:
    return [w for w in re.findall(r"[a-z']+", phrase.lower()) if w not in ("the", "a", "an", "please")
            and w not in COMMAND_WORDS]


def _noun(words: List[str]) -> Tuple[Optional[str], str]:
    """(the superlative, the words the segmenter is asked for): 'the item on the right' -> ('right', '')."""
    sup = next((w for w in words if w in SUPERLATIVES), None)
    return sup, " ".join(w for w in words if w != sup and w not in GENERIC and not (sup and w in LINKS))


def _zoom(ov: ObjectView, seg: Segmenter):
    """(encoding, (u0, v0, u1, v1)) of a crop around the look's objects (within reach and out of it) for the text head,
    or None (off, a stand-in segmenter, no objects, or the crop is most of the frame). Made once per look, on the first
    phrase (kept on `ov`): one more image encoding per look."""
    if ov.zoom_tried:
        return ov.zoom
    ov.zoom_tried = True
    if not (ZOOM_TEXT and getattr(seg, "zoom_text", False) and ov.scene is not None):
        return None
    objs = [o for o in ov.objects if o.label != "bin" and o.mask is not None and o.mask.any()]
    objs += [o for o, why in ov.scenery if why == "out of reach" and o.mask is not None and o.mask.any()]
    if not objs:
        return None
    from roplay.perception.eyes.vlm import _crop_box

    color = ov.scene.frames.color
    H, W = color.shape[:2]
    u0, v0, u1, v1 = _crop_box(ov, objs)
    w, h = u1 - u0, v1 - v0
    if w * H > h * W:  # no more stretched than the frame (the model squares both): grow the shorter side
        h = min(H, int(math.ceil(w * H / W)))
    else:
        w = min(W, int(math.ceil(h * W / H)))
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    u0 = int(min(max(round(cu - w / 2), 0), W - w))
    v0 = int(min(max(round(cv - h / 2), 0), H - h))
    if w * ZOOM_GAIN > W or h * ZOOM_GAIN > H:
        return None
    ov.zoom = (seg.encode(np.ascontiguousarray(color[v0:v0 + h, u0:u0 + w])), (u0, v0, u0 + w, v0 + h))
    return ov.zoom


def _text_masks(ov: ObjectView, seg: Segmenter, noun: str) -> List[Mask]:
    """The text head's masks for `noun`, best first: on the whole frame and on the zoomed crop (_zoom), its masks put
    back in the frame. The same thing found in both comes back twice: find keeps the better score per object."""
    out = list(seg.text(ov.enc, noun))
    z = _zoom(ov, seg)
    if z is not None:
        enc, (u0, v0, u1, v1) = z
        H, W = ov.scene.frames.color.shape[:2]
        for m in seg.text(enc, noun):
            big = np.zeros((H, W), bool)
            big[v0:v1, u0:u1] = m.mask
            b = m.box
            out.append(Mask(big, m.score, (b[0] + u0, b[1] + v0, b[2] + u0, b[3] + v0), m.label))
    return sorted(out, key=lambda m: -m.score)


def _far_named(ov: ObjectView, m) -> Optional[Tuple[str, float]]:
    """(oid, score) of the thing set aside as out of reach that text mask `m` lies on (find's overlap rule), or None."""
    best, biou = None, 0.0
    for o, why in getattr(ov, "scenery", None) or []:
        if why != "out of reach" or o.mask is None or o.mask.shape != m.mask.shape:
            continue
        j = max(_iou(o.mask, m.mask), _contains(m.mask, o.mask) * 0.9)
        if j > biou:
            best, biou = o, j
    if best is None or biou <= 0.3:
        return None
    return best.oid, float(m.score * min(1.0, biou / 0.6))


def _vlm_named(ov: ObjectView, vlm, phrase: str, noun: str) -> List[Hit]:
    """The VLM's pick over the numbered image: first among what is within reach; only when that is nothing,
    among the things set aside as out of reach, and a pick there is the "I see it, it's too far" hit (never
    offered as a pick). Two asks, not one image with both: the wider crop made the near items harder to name."""
    from roplay.perception.eyes.vlm import choose

    hits = choose(ov, vlm, phrase)
    if hits:
        return hits
    beyond = [o for o, why in getattr(ov, "scenery", None) or []
              if why == "out of reach" and o.mask is not None and o.mask.any()]
    hits = choose(ov, vlm, phrase, beyond) if beyond else []
    return _far_hits(ov, {h.oid: h.score for h in hits}, noun) if hits else []


def _far_hits(ov: ObjectView, far: Dict[str, float], noun: str) -> List[Hit]:
    """The far hits for the things out of reach the words name ({oid: score}): every one within TIE of the best,
    best first (one thing: one hit, as before; two cans out of reach: both, so the grade / the caller sees a tie)."""
    top = max(far.values())
    return [_far_hit(ov, k, far, noun) for k in sorted(far, key=lambda k: -far[k]) if far[k] >= top - TIE]


def _far_hit(ov: ObjectView, oid: str, far: Dict[str, float], noun: str) -> Hit:
    """The hit for a named thing out of reach: no oid (nothing to pick), `far` = its id, `past_m` = how far past."""
    from roplay.perception.eyes.tidy import reach_gap

    o = next(x for x, _ in ov.scenery if x.oid == oid)
    past = max(0.0, reach_gap(np.asarray(o.pose[:3]), ov.scene.frames.joints))
    return Hit("", 0.0, f"out of reach: '{noun}' {far[oid]:.2f} is {oid}, {past * 100:.0f} cm past the arms' reach",
               far=oid, past_m=round(past, 3))
