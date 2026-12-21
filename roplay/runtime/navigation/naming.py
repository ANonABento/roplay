"""Naming the landmarks a look-around finds (12-21, robot 1's room: 3 of 10 suggestions named right). Behind
ROPLAY_LOOK_NAMING=1; off = the old naming, bit-identical. Detection (finding things) was fine; naming was not: a
short closed word list, each word asked on its own, nothing competing for a region, so the nearest word on the list
won (a fire-extinguisher cabinet became a "door", a dark partition panel a "door", the conveyor also a "table").

Three layers, cheapest first (docs/research/nav_naming_1221.md has the bench and what each one bought):

1. **Vocabulary with competition** (`compete`, per look): a few room distractor words are asked too (DISTRACTORS,
   ~0.07 s of Thor GPU each); masks of different words on the same region compete (one covers the other and they are
   within OVERLAP_RATIO in size): the best score keeps the region. A distractor's region never becomes a suggestion.
2. **Geometry** (`geometry_ok`, per suggestion): class-level sanity that holds in any room, on what the depth lift
   measured: a table / counter / conveyor / ping pong table has a flat top at TOP_Z; a door is at least DOOR_W_MIN
   wide; a bin is small. Only what holds for every member of the class (an open door is judged by nothing behind it). A suggestion its class contradicts is dropped.
   Also: two entries of different labels on one footprint (the conveyor that was also a "table") merge to the
   better-supported label (`merge_labels`).
3. **A second opinion** (`name_suggestions`, once per look-around, per suggestion): the entry's best crop goes to the
   robot's on-board VLM (Edge-LLM, Gemma 4 26B-A4B: takes images, ~0.7-1.1 s a crop on the Thor 12-21) with one
   question: which landmark class is it (or something else), and the short name a person would use ("black wire
   shelf"). "something else" drops the suggestion; another class it relabels it only if that class's geometry holds;
   the natural name goes in the suggestion's `name` (the fixed class label stays for go-to / find).

    cfg = config()                                   # None when ROPLAY_LOOK_NAMING is off
    dets = compete(det.detect(view, words + cfg.distractors))
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

NAMING_ENV = "ROPLAY_LOOK_NAMING"
LAYERS = ("vocab", "geometry", "vlm")
# the distractor words (12-21 real looks: "cabinet" beat "door" on the fire-extinguisher cabinet in both looks that
# saw it, 0.91 vs 0.83 and 0.92 vs 0.80; sofa / armchair: the twin's modelled confusions sofa -> table, armchair -> bin.
# Asked and not helping on the real looks: partition, room divider, curtain, wall (none overlapped the dark panel
# called a door), bench and box (they would steal the conveyor and the bin: bench 0.77-0.82 on the conveyor))
DISTRACTORS = ("cabinet", "sofa", "armchair")
OVERLAP_COVER = 0.8  # two masks compete when the smaller is this much inside the larger ...
OVERLAP_RATIO = 3.0  # ... and the larger is at most this many times the smaller (a wall round a door doesn't compete)

TOP_CLASSES = ("table", "counter", "conveyor belt", "ping pong table")  # a flat top a thing can be put on
TOP_Z = (0.45, 1.15)  # m: the flat top's height (tables 0.7-0.8, desks with their things, counters ~0.9, conveyors
#                       0.7-1.0, ping pong 0.76; a low coffee table is no landmark)
TOP_FLAT_MIN = 0.25  # fraction of the lifted points within TOP_BAND of the top level (12-21 real: the desk 0.4-0.6,
#                      conveyor 0.3-0.5; the partition panel called a door 0.1)
TOP_BAND = 0.05  # m
DOOR_W_MIN = 0.45  # m: a door's footprint is at least this long (a leaf is 0.7-1.0 m; an open doorway's lift is the
#                    room seen through it: wider, never narrower). Not judged (an open doorway's points are whatever is
#                    behind it -- twin 12-21: a 1.2 m doorway's "top" seen at 1.41 m): its depth, its height
BIN_MAX = (1.0, 1.4)  # m: a bin's footprint long side, its height
GEOM_RANGE = 4.0  # m from where it was seen: farther, the depth (sigma ~ r^2: 7 cm at 4 m) can't contradict a class --
#                   the geometry is left unjudged (12-21: the far office desks at ~5 m measured a "top" at 0.44 m)
LABEL_MERGE = 0.5  # two entries of different labels whose footprints share this fraction of the smaller: one thing

VLM_TIMEOUT_S = 4.0  # s per crop (12-21: 0.7-1.1 s on the Thor; the brain shares the server, one request at a time)
VLM_MAX = 12  # crops per look-around at most
VLM_TOTAL_S = 15.0  # s of second opinions per look-around at most (a busy server: the rest keep their old naming)
CROP_SIDE = 384  # px: a crop's longer side
CROP_MARGIN = 0.15  # of the mask box each way


@dataclass
class Naming:
    vocab: bool = True
    geometry: bool = True
    vlm: bool = True
    distractors: Tuple[str, ...] = DISTRACTORS

    def words(self, words: Sequence[str]) -> Tuple[str, ...]:
        """The look's words: the old ones + the distractors (layer 1)."""
        if not self.vocab:
            return tuple(words)
        return tuple(words) + tuple(w for w in self.distractors if w not in words)


def config(env=None) -> Optional[Naming]:
    """ROPLAY_LOOK_NAMING: unset / 0 = off (None); 1 = every layer; or a comma list of layers (vocab,geometry,vlm)."""
    v = (os.environ if env is None else env).get(NAMING_ENV, "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return None
    if v in ("1", "on", "true", "yes", "all"):
        return Naming()
    got = {p.strip() for p in v.split(",") if p.strip()}
    return Naming(vocab="vocab" in got, geometry="geometry" in got, vlm="vlm" in got)


# --- layer 1: competition ---------------------------------------------------------------------------------------------
def compete(dets: Sequence, landmarks: Sequence[str], distractors: Sequence[str] = DISTRACTORS) -> List:
    """Per look: masks of different words on one region compete (module doc), best score wins; the distractors'
    masks are dropped after they have competed. Items never compete (a can on a table is no rival for it)."""
    rivals = [d for d in dets if d.label in landmarks or d.label in distractors]
    order = sorted(range(len(rivals)), key=lambda k: -float(rivals[k].score))
    kept: List[int] = []
    area = [int(np.count_nonzero(d.mask)) for d in rivals]
    lost = set()
    for k in order:
        d = rivals[k]
        beaten = False
        for j in kept:
            o = rivals[j]
            if o.label == d.label or not area[k] or not area[j]:
                continue
            inter = int(np.count_nonzero(np.logical_and(d.mask, o.mask)))
            small, big = min(area[k], area[j]), max(area[k], area[j])
            if inter >= OVERLAP_COVER * small and big <= OVERLAP_RATIO * small:
                beaten = True
                break
        if beaten:
            lost.add(id(d))
        else:
            kept.append(k)
    return [d for d in dets if id(d) not in lost and d.label not in distractors]


# --- the crop the VLM sees ----------------------------------------------------------------------------------------------
def crop_of(rgb: Optional[np.ndarray], mask: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """The mask's box (+ CROP_MARGIN) cut from the look's colour image, longer side CROP_SIDE at most, and its
    quality for picking the best one (bigger, and whole: one cut by the image's edge counts half)."""
    if rgb is None or np.asarray(rgb).shape[:2] != np.asarray(mask).shape[:2]:
        return None, 0.0  # (no picture, or not the mask's: no crop -- never a lost look)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None, 0.0
    H, W = mask.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mx, my = int(CROP_MARGIN * (x1 - x0)) + 4, int(CROP_MARGIN * (y1 - y0)) + 4
    c = np.asarray(rgb)[max(0, y0 - my):min(H, y1 + my), max(0, x0 - mx):min(W, x1 + mx), :3]
    s = CROP_SIDE / max(c.shape[:2])
    if s < 1.0:
        import cv2

        c = cv2.resize(np.ascontiguousarray(c), (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    edge = x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2
    return np.ascontiguousarray(c), float(len(xs)) ** 0.5 * (0.5 if edge else 1.0)


# --- layer 3: geometry --------------------------------------------------------------------------------------------------
def top_level(z: np.ndarray) -> Tuple[float, float]:
    """(the height most points sit at above 0.25 m: a flat top's level, the fraction within TOP_BAND of it)."""
    z = np.asarray(z, float)
    z = z[z > 0.25]
    if len(z) < 10:
        return 0.0, 0.0
    h, edges = np.histogram(z, bins=np.arange(0.25, max(0.35, float(z.max())) + 0.04, 0.04))
    if not len(h):
        return 0.0, 0.0
    k = int(np.argmax(h))
    lvl = float(np.median(z[(z >= edges[k]) & (z < edges[k + 1])])) if h[k] else float(edges[k])
    return lvl, float(np.mean(np.abs(z - lvl) <= TOP_BAND))


def geometry_ok(label: str, depth: float, length: float, zmax: float, top_z: float, flat: float,
                top_seen: bool, range_m: float = 0.0) -> Tuple[bool, str]:
    """Does what was measured fit the class (any room)? (ok, why not). Seen only from beyond GEOM_RANGE: ok."""
    if range_m > GEOM_RANGE:
        return True, ""
    if label in TOP_CLASSES:
        if not (TOP_Z[0] <= top_z <= TOP_Z[1]):
            return False, f"no top at {TOP_Z[0]}-{TOP_Z[1]} m (level {top_z:.2f} m)"
        if flat < TOP_FLAT_MIN:
            return False, f"not flat-topped ({flat:.2f} of points at its level)"
        return True, ""
    if label == "door":
        if length < DOOR_W_MIN:
            return False, f"{length:.2f} m wide: a door is >= {DOOR_W_MIN} m"
        return True, ""
    if label == "bin":
        if length > BIN_MAX[0] or zmax > BIN_MAX[1]:
            return False, f"{length:.2f} m long, {zmax:.2f} m high: too big for a bin"
        return True, ""
    return True, ""


def seen_range(e, centre) -> float:
    """m from the nearest place it was seen from to its centre."""
    lf = getattr(e, "looks_from", None) or []
    return min((math.dist(p, centre) for p in lf), default=0.0)


def merge_labels(entries: Sequence, overlap: float = LABEL_MERGE) -> List:
    """Entries of different labels on one footprint: the better-supported one (more hits, then the higher score)
    stays, the other is dropped (its hits were the same thing called another word). Returns the entries kept."""
    order = sorted(entries, key=lambda e: (-e.hits, -e.score))
    kept: List = []
    for e in order:
        cells = {tuple(c) for c in e.cells().tolist()}
        if not cells:
            kept.append(e)
            continue
        same = False
        for k in kept:
            if k.label == e.label:
                continue
            kc = {tuple(c) for c in k.cells().tolist()}
            if kc and len(cells & kc) >= overlap * min(len(cells), len(kc)):
                same = True
                break
        if not same:
            kept.append(e)
    ids = {id(e) for e in kept}
    return [e for e in entries if id(e) in ids]


# --- layer 2: the second opinion -----------------------------------------------------------------------------------------
PROMPT = ('A crop from a robot\'s head camera in a room. What is the main thing in it? Choose one: {classes}, or '
          '"other" if it is none of these (say what it is). Also give the short name a person would use for it '
          '(2-4 words: colour or material + what it is). Reply with JSON only: {{"class": "...", "name": "..."}}')


def parse_answer(text: str, classes: Sequence[str]) -> Tuple[Optional[str], str]:
    """(class or "none", the natural name) from the VLM's reply; (None, "") when it can't be read."""
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None, ""
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None, ""
    c = str(d.get("class", "")).strip().lower()
    name = re.sub(r"[^a-z0-9 \-']", "", str(d.get("name", "")).strip().lower())[:40].strip()
    if c in classes:
        return c, name
    for k in sorted(classes, key=len, reverse=True):  # "a conveyor belt", "table (desk)"
        if re.search(rf"\b{re.escape(k)}\b", c):
            return k, name
    return "none", name


class ChatNamer:
    """The on-board VLM (Edge-LLM's OpenAI-style endpoint, model "local"): `ask(crop_rgb, classes)` -> (class or
    "none", name, seconds) or (None, "", s) on a failure (timeout, refused: the suggestion keeps its old naming)."""

    def __init__(self, url: Optional[str] = None, model: str = "local", timeout: float = VLM_TIMEOUT_S):
        if url is None:
            url = os.environ.get("ROPLAY_LOOK_NAMING_URL", "")
        if not url:
            try:
                from roplay.models import spec

                url = spec("decider").chat_url
            except Exception:  # noqa: BLE001 -- the robot's default
                url = "http://127.0.0.1:18090/v1/chat/completions"
        url = url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions" if url.endswith("/v1") else "/v1/chat/completions"
        self.url = url
        self.model, self.timeout = model, timeout
        self.log: List[Dict] = []

    def ask(self, crop: np.ndarray, classes: Sequence[str]) -> Tuple[Optional[str], str, float]:
        import urllib.request

        import cv2

        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(np.asarray(crop)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, "", 0.0
        b64 = base64.b64encode(buf.tobytes()).decode()
        prompt = PROMPT.format(classes=", ".join(classes))
        body = {"model": self.model, "max_tokens": 40, "temperature": 0.0,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt}]}]}
        try:
            req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001 -- a lost second opinion, never a lost look-around
            s = time.perf_counter() - t0
            self.log.append({"error": f"{type(e).__name__}: {e}", "s": round(s, 3)})
            return None, "", s
        s = time.perf_counter() - t0
        c, name = parse_answer(text, classes)
        self.log.append({"reply": text[:120], "class": c, "name": name, "s": round(s, 3)})
        return c, name, s


def _same_place(e, label: str, others: Sequence) -> bool:
    """Is entry e's footprint (LABEL_MERGE of the smaller) another suggestion's of `label`? (a relabel's duplicate)"""
    if e is None or not hasattr(e, "cells"):
        return False
    cells = {tuple(c) for c in e.cells().tolist()}
    for o in others:
        if o is None or not hasattr(o, "cells"):
            continue
        oc = {tuple(c) for c in o.cells().tolist()}
        if cells and oc and len(cells & oc) >= LABEL_MERGE * min(len(cells), len(oc)):
            return True
    return False


def name_suggestions(sugg: Sequence, entries: Dict[int, object], namer, classes: Sequence[str],
                     cfg: Optional[Naming] = None, max_n: int = VLM_MAX, budget_s: float = VLM_TOTAL_S,
                     log: Callable[[str], None] = lambda s: None) -> List:
    """Layer 2 over the look-around's suggestions (module doc). `entries`: eid -> Entry (its best crop, its geometry).
    Returns the suggestions kept, relabelled / named."""
    out = []
    spent = 0.0
    for k, s in enumerate(sugg):
        e = entries.get(s.eid)
        crop = getattr(e, "crop", None) if e is not None else None
        if namer is None or crop is None or k >= max_n or spent >= budget_s:
            out.append(s)
            continue
        c, name, secs = namer.ask(crop, classes)
        spent += secs
        s.vlm = {"class": c, "name": name, "s": round(secs, 3)}
        if c is None:  # no answer: as before
            out.append(s)
            continue
        if c == "none":
            log(f"[naming] {s.label} at ({s.x:.2f}, {s.y:.2f}) dropped: the VLM says it is something else ({name})")
            continue
        if c != s.label:
            ok, why = geometry_ok(c, s.depth, s.length, s.zmax, getattr(e, "top_z", 0.0), getattr(e, "flat", 0.0),
                                  getattr(e, "top_seen", False), seen_range(e, (s.x, s.y))) \
                if (cfg is None or cfg.geometry) else (True, "")
            if not ok:
                log(f"[naming] {s.label} at ({s.x:.2f}, {s.y:.2f}) dropped: the VLM says {c}, but {why}")
                continue
            if _same_place(e, c, [entries.get(t.eid) for t in sugg if t is not s and t.label == c]):
                log(f"[naming] {s.label} at ({s.x:.2f}, {s.y:.2f}) dropped: the VLM says {c}, already suggested there")
                continue
            log(f"[naming] {s.label} at ({s.x:.2f}, {s.y:.2f}) relabelled {c} (the VLM)")
            s.label = c
        s.name = name or s.label
        out.append(s)
    return out


__all__ = ["ChatNamer", "DISTRACTORS", "NAMING_ENV", "Naming", "compete", "config", "crop_of", "geometry_ok",
           "merge_labels", "name_suggestions", "parse_answer", "top_level"]
