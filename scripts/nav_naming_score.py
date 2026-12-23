#!/usr/bin/env python
"""Naming bench for the look-around's suggested places (12-21: 3 of 10 named right on robot 1). Scores the naming
layers of roplay/runtime/navigation/naming.py (ROPLAY_LOOK_NAMING) against today's behaviour (the flag off) on

  (a) the real looks: the 12 saved looks of a look-around (raw colour, depth, pose, head joints: save_look), SAM 3's
      text head re-run on the Mac (mlx, cached per word), lifted and merged exactly as on the robot, against a
      hand-made truth file (docs/research/nav_naming_1221_truth.json);
  (b) the twins: a 12-look turn on the spot (the robot's look-around: 30 deg apart, the drive head pitch) at a few
      free spots of robot 1's room twin, the two-room house and generated rooms (simbench_rooms.procedural), with
      TwinDetector's modelled detector errors and, for the VLM layer, a namer that is right as often as the real one
      was on the real crops (--twin-vlm-p).

Metrics per variant: suggestions with the right class, wrong-class ones (incl. a none-thing suggested), true
landmarks missed (required ones), duplicates, true landmarks lost vs off; per look on the real looks: landmark masks
on the wrong thing; look time per look (Mac; the Thor estimated from the per-word cost) and the VLM's time.

    python scripts/nav_naming_score.py --looks ~/roplay/data/robot/nav_1221/20261222_050836_look \
        --vlm cache                       # VLM answers from docs/research/nav_naming_1221_vlm.json (live: --vlm-url)
    python scripts/nav_naming_score.py --twin-only --seeds 0-9

SAM 3 masks are cached (~/.cache/roplay/nav_naming/<run>_sam_mlx.pkl); a word not cached is run (mlx, the eyes venv:
~/.venvs/roplay-eyes/bin/python). The VLM's answers are cached by crop hash in --vlm-cache; `--vlm live --vlm-url
http://127.0.0.1:18091` asks the on-board model through an ssh tunnel and adds to the cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from roplay.runtime.navigation import naming as nm  # noqa: E402
from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, Detection, Sam3Detector, kind_of  # noqa: E402
from roplay.runtime.navigation.landmarks import ON_REQUEST, LandmarkRig, THOR_ENCODE_S, THOR_PER_WORD_S  # noqa: E402

TRUTH = REPO / "docs/research/nav_naming_1221_truth.json"
VLM_CACHE = REPO / "docs/research/nav_naming_1221_vlm.json"
CACHE_DIR = Path.home() / ".cache/roplay/nav_naming"
BASE_WORDS = tuple(LANDMARKS) + tuple(ITEM_WORDS)
VARIANTS = {"off": None, "vocab": "vocab", "geometry": "geometry", "vlm": "vlm", "vocab+geometry": "vocab,geometry",
            "all": "vocab,geometry,vlm"}
LOOK_BAR_S = 2.5  # nav_robot PASS["look_s_p95"]
ROBOT_LOOK_S_1221 = None  # filled from the run's summary.json (the robot's own look times, 12 words)


# --- (a) the real looks --------------------------------------------------------------------------------------------------
def load_looks(d: Path) -> List[Dict]:
    import cv2

    out = []
    for j in sorted((d / "looks").glob("look_*.json")):
        i = int(j.stem.split("_")[1])
        raw = d / "looks" / f"look_{i:02d}_raw.png"
        dep = d / "looks" / f"look_{i:02d}_depth.npz"
        if not raw.exists() or not dep.exists():
            continue
        m = json.loads(j.read_text())
        z = np.load(dep)
        out.append(dict(i=i, rgb=cv2.imread(str(raw))[..., ::-1].copy(), depth=z["depth_m"], joints=m["joints"],
                        base_z=float(m["base_z"]), pose=tuple(m["pose"]), robot_dets=m["detections"]))
    return out


def frame_views(looks: Sequence[Dict]) -> List:
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot
    from roplay.runtime.navigation.robot_eyes import FrameView

    R = _Robot.get()
    vs = []
    for lk in looks:
        rd = depth_reading(R.P, R.geo, "head_depth", lk["joints"])
        v = FrameView(lk["rgb"], lk["depth"], rd, lk["base_z"], lk["joints"])
        v.look_i = lk["i"]
        vs.append(v)
    return vs


def sam_cache(looks: Sequence[Dict], words: Sequence[str], path: Path) -> Dict:
    """{look i: {"enc_s": s, "w": {word: ([(packed mask, shape, score)], s)}}}: missing words run on SAM 3 (mlx)."""
    cache = pickle.loads(path.read_bytes()) if path.exists() else {}
    need = [(lk, [w for w in words if w not in cache.get(lk["i"], {}).get("w", {})]) for lk in looks]
    if any(ws for _, ws in need):
        from roplay.perception.eyes.segment import make_segmenter

        seg = make_segmenter()
        for lk, ws in need:
            if not ws:
                continue
            t0 = time.perf_counter()
            enc = seg.encode(lk["rgb"])
            te = time.perf_counter() - t0
            c = cache.setdefault(lk["i"], {"enc_s": te, "w": {}})
            for w in ws:
                t1 = time.perf_counter()
                ms = seg.text(enc, w)
                c["w"][w] = ([(np.packbits(m.mask), m.mask.shape, float(m.score)) for m in ms], time.perf_counter() - t1)
            print(f"  sam look {lk['i']:02d}: encode {te:.2f} s, {len(ws)} words", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cache))
    return cache


class CachedDetector:
    """Sam3Detector's output from the cache (the same MIN_SCORE): `view.look_i` says which look."""

    def __init__(self, cache: Dict):
        self.cache = cache

    def detect(self, view, words: Sequence[str]) -> List[Detection]:
        c = self.cache[view.look_i]["w"]
        out = []
        for w in words:
            for packed, shape, score in c[w][0]:
                if score >= Sam3Detector.MIN_SCORE:
                    m = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(bool)
                    if m.any():
                        out.append(Detection(w, m, score, kind_of(w)))
        return out


class CachedNamer:
    """The VLM's answers by crop hash (docs/research/nav_naming_1221_vlm.json); `live`: a ChatNamer asked for the
    ones not cached (and added)."""

    def __init__(self, path: Path, live: Optional[nm.ChatNamer] = None):
        self.path, self.live = path, live
        self.d = json.loads(path.read_text()) if path.exists() else {}
        self.log: List[Dict] = []
        self.misses = 0

    def ask(self, crop, classes):
        import cv2

        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(np.asarray(crop)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        key = hashlib.sha1(buf.tobytes()).hexdigest()[:16]
        if key not in self.d and self.live is not None:
            c, name, s = self.live.ask(crop, classes)
            if c is not None:
                self.d[key] = {"class": c, "name": name, "s": round(s, 3), "reply": self.live.log[-1].get("reply", "")}
                self.path.write_text(json.dumps(self.d, indent=1, sort_keys=True))
        got = self.d.get(key)
        if got is None:
            self.misses += 1
            return None, "", 0.0
        self.log.append(dict(got, key=key))
        return got["class"], got["name"], float(got.get("s", 0.0))


def run_real(views, cache: Dict, cfg: Optional[nm.Naming], namer=None):
    """One look-around replayed: the rig as on the robot (words, competition, lift, merge, geometry), then the VLM."""
    from roplay.runtime.navigation.look_around import name_landmarks

    it = iter(views)
    poses = {v.look_i: p for v, p in views}

    def grab(yaw=0.0, pitch=None):
        v = next(it)[0]
        return v, poses[v.look_i]
    rig = LandmarkRig(grab, CachedDetector(cache), None, BASE_WORDS, naming=cfg, mode=ON_REQUEST)
    for _ in views:
        rig.look_now()
    sugg = rig.lmap.suggestions()
    dropped = list(rig.lmap.dropped)
    if cfg is not None and cfg.vlm and namer is not None:
        rig.namer = namer
        before = {id(s): (s.label, s.x, s.y) for s in sugg}
        out = name_landmarks(rig, sugg)
        kept = {id(s) for s in out}
        for s in sugg:
            if id(s) not in kept:
                lab, x, y = before[id(s)]
                dropped.append({"label": lab, "x": round(x, 2), "y": round(y, 2), "why": f"VLM: {s.vlm}"})
        sugg = out
    return rig, sugg, dropped


def match_real(s, objs) -> Optional[Dict]:
    cands = [(math.dist((s.x, s.y), (o["x"], o["y"])) / o["r"], o) for o in objs
             if math.dist((s.x, s.y), (o["x"], o["y"])) <= o["r"]]
    same = [c for c in cands if c[1]["class"] == s.label]
    pick = same or cands
    return min(pick, key=lambda c: c[0])[1] if pick else None


def score_suggestions(sugg, objs, match) -> Dict:
    right, wrong, unc, unexplained = [], [], [], []
    per_truth: Dict[str, int] = {}
    for s in sugg:
        o = match(s, objs)
        row = {"label": s.label, "name": getattr(s, "name", "") or s.label, "x": round(s.x, 2), "y": round(s.y, 2),
               "hits": s.hits, "misses": s.misses}
        if o is None:
            unexplained.append(row)
            continue
        row["truth"] = f"{o['id']} {o['name']}"
        if o["class"] == "uncertain":
            unc.append(row)
        elif o["class"] == s.label:
            right.append(row)
            per_truth[o["id"]] = per_truth.get(o["id"], 0) + 1
        else:
            wrong.append(row)
    req = [o for o in objs if o["status"] == "required" and o["class"] in LANDMARKS]
    missed = [o["id"] for o in req if o["id"] not in per_truth]
    dup = sum(n - 1 for n in per_truth.values())
    return {"n": len(sugg), "right": len(right), "wrong": len(wrong) + len(unexplained), "uncertain": len(unc),
            "missed": missed, "duplicates": dup, "right_rows": right, "wrong_rows": wrong + unexplained,
            "uncertain_rows": unc, "found_ids": sorted(per_truth)}


def box_iou(a, b) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def per_look_masks(views, cache, cfg, truth) -> Dict:
    """Per look: the landmark masks that would be lifted (after competition when on), matched by box to the look's
    truth boxes (IoU >= 0.3): on the right thing / on a wrong one."""
    det = CachedDetector(cache)
    cls = {o["id"]: o["class"] for o in truth["objects"]}
    right = wrong = 0
    rows = []
    for v, _ in views:
        words = cfg.words(BASE_WORDS) if cfg is not None else BASE_WORDS
        dets = det.detect(v, words)
        if cfg is not None and cfg.vocab:
            dets = nm.compete(dets, LANDMARKS, cfg.distractors)
        tb = truth["looks"].get(f"{v.look_i:02d}", [])
        for d in dets:
            if d.kind != "landmark" or d.label not in LANDMARKS:
                continue
            ys, xs = np.nonzero(d.mask)
            b = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            best = max(tb, key=lambda t: box_iou(b, t[1]), default=None)
            if best is None or box_iou(b, best[1]) < 0.3 or cls[best[0]] == "uncertain":
                continue
            ok = cls[best[0]] == d.label
            right += ok
            wrong += not ok
            if not ok:
                rows.append(f"look {v.look_i:02d}: {d.label} {d.score:.2f} on {best[0]}")
    return {"right": right, "wrong": wrong, "wrong_rows": rows}


def timing(cache: Dict, n_words: int, robot_look_s: Optional[float]) -> Dict:
    """Mac: encode + the words' text passes per look (median). Thor: (1) calibrated: the robot's measured 12-word look
    split by the Mac's encode : word ratio; (2) the module's conservative 0.8 + 0.1 s a word."""
    enc = [c["enc_s"] for c in cache.values()]
    per = [t for c in cache.values() for (_, t) in c["w"].values()]
    me, mw = float(np.median(enc)), float(np.median(per))
    rho = mw / me
    out = {"mac_encode_s": round(me, 3), "mac_word_s": round(mw, 3), "mac_look_s": round(me + n_words * mw, 2),
           "thor_conservative_s": round(THOR_ENCODE_S + THOR_PER_WORD_S * n_words, 2)}
    if robot_look_s:
        e = robot_look_s / (1 + len(BASE_WORDS) * rho)
        out.update(thor_encode_s=round(e, 3), thor_word_s=round(rho * e, 3),
                   thor_calibrated_s=round(e + rho * e * n_words, 2))
    return out


# --- (b) the twins -------------------------------------------------------------------------------------------------------
def twin_houses(seeds: Sequence[int]) -> List[Tuple[str, object]]:
    from roplay.runtime.navigation.house_twin import House
    from roplay.runtime.navigation.room1_twin import room1
    from roplay.runtime.navigation.simbench_rooms import procedural

    out = [("room1", room1()), ("two_rooms", House.two_rooms())]
    for s in seeds:
        out.append((f"proc{s}", procedural(s).house))
    return out


def twin_truth(house) -> List[Dict]:
    """Truth rectangles: the landmarks (their label) and the distractor pieces (class none)."""
    out = []
    for lm in house.landmarks:
        c, s = math.cos(lm.yaw), math.sin(lm.yaw)
        hx = abs(c) * lm.depth / 2 + abs(s) * lm.length / 2
        hy = abs(s) * lm.depth / 2 + abs(c) * lm.length / 2
        out.append({"id": f"{lm.label}@{lm.x:.1f},{lm.y:.1f}", "name": lm.label, "class": lm.label, "x": lm.x, "y": lm.y, "hx": hx,
                    "hy": hy, "status": "required"})
    for so in house.solids:
        if so.kind == "distractor":
            out.append({"id": so.name, "name": so.name, "class": "none", "x": so.x, "y": so.y, "hx": so.hx, "hy": so.hy,
                        "status": "required"})
    return out


def match_twin(s, objs, pad: float = 0.3) -> Optional[Dict]:
    cands = []
    for o in objs:
        dx, dy = max(0.0, abs(s.x - o["x"]) - o["hx"]), max(0.0, abs(s.y - o["y"]) - o["hy"])
        d = math.hypot(dx, dy)
        if d <= pad:
            cands.append((d + 0.01 * math.dist((s.x, s.y), (o["x"], o["y"])), o))
    same = [c for c in cands if c[1]["class"] == s.label]
    pick = same or cands
    if pick:
        return min(pick, key=lambda c: c[0])[1]
    return None


class TwinNamer:
    """The VLM in the twin: right (the true class, "none" for a distractor or nothing) with probability p, else it
    agrees with the detector (the harmful error: it lets a wrong one through)."""

    def __init__(self, objs, p: float, seed: int = 0):
        self.objs, self.p = objs, p
        self.rng = np.random.default_rng(seed)
        self.cur = None
        self.log: List[Dict] = []

    def ask(self, crop, classes):
        s = self.cur
        o = match_twin(s, self.objs)
        truth = "none" if o is None else o["class"]
        c = truth if self.rng.random() < self.p else s.label
        self.log.append({"class": c, "truth": truth})
        return c, c if c != "none" else "", 0.0


def run_twin(house, cfg, seed: int, spots: int, vlm_p: float) -> List[Dict]:
    from roplay.runtime.navigation.detect import TwinDetector
    from roplay.runtime.navigation.house_twin import HouseSim
    from roplay.runtime.navigation.room1_twin import ROBOT_HEAD_PITCH

    sim = HouseSim(house, seed=seed)
    objs = twin_truth(house)
    rows = []
    try:
        free, xs, ys = house.floor_free(0.1)
        clear = house.clearance(*np.meshgrid(xs, ys, indexing="ij"))
        ok = np.argwhere(free & (clear > 0.7))
        rng = np.random.default_rng(seed)
        pts = [tuple(house.home[:2])] + [(float(xs[i]), float(ys[j])) for i, j in
                                         ok[rng.choice(len(ok), size=min(spots - 1, len(ok)), replace=False)]]
        for k, (x, y) in enumerate(pts):
            yaw0 = float(rng.uniform(-math.pi, math.pi))
            det = TwinDetector(sim.labels, seed=seed * 100 + k)
            blank = np.zeros((1, 1, 3), np.uint8)
            n = {"i": 0}

            def grab(yaw=0.0, pitch=None):
                p = (x, y, yaw0 + n["i"] * 2 * math.pi / 12)
                n["i"] += 1
                v = sim.look(p, 0.0, ROBOT_HEAD_PITCH)
                v.rgb = blank if blank.shape[:2] == v.depth.shape else np.zeros(v.depth.shape + (3,), np.uint8)
                # (the twin namer reads no pixels, but a crop must exist)
                return v, p
            rig = LandmarkRig(grab, det, None, BASE_WORDS, naming=cfg, mode=ON_REQUEST)
            for _ in range(12):
                rig.look_now()
            sugg = rig.lmap.suggestions()
            if cfg is not None and cfg.vlm:
                namer = TwinNamer(objs, vlm_p, seed * 100 + k)
                kept = []
                for s in sugg:  # (one at a time: the twin namer needs the suggestion itself)
                    namer.cur = s
                    kept += nm.name_suggestions([s], {e.eid: e for e in rig.lmap.entries}, namer, LANDMARKS, cfg)
                sugg = kept
            sc = score_suggestions(sugg, objs, match_twin)
            sc["spot"] = (round(x, 2), round(y, 2))
            sc["dropped"] = list(rig.lmap.dropped)
            rows.append(sc)
    finally:
        sim.close()
    return rows


# --- report ---------------------------------------------------------------------------------------------------------------
def table(rows: Dict[str, Dict], keys: Sequence[str]) -> str:
    head = "| variant | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys)
    lines = [head]
    for v, r in rows.items():
        lines.append(f"| {v} | " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--looks", default=str(REPO / "data/robot/nav_1221/20261222_050836_look"))
    ap.add_argument("--truth", default=str(TRUTH))
    ap.add_argument("--vlm", choices=("cache", "live", "off"), default="cache")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18091/v1/chat/completions")
    ap.add_argument("--vlm-cache", default=str(VLM_CACHE))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--twin-only", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--spots", type=int, default=3)
    ap.add_argument("--twin-vlm-p", type=float, default=None, help="the twin namer's hit rate (default: the real one)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    variants = [v for v in a.variants.split(",") if v]
    res: Dict = {"variants": variants}
    real_p = None
    if not a.twin_only:
        d = Path(a.looks).expanduser()
        truth = json.loads(Path(a.truth).read_text())
        looks = load_looks(d)
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        robot_ms = sorted(summ.get("look_ms") or [])
        robot_look_s = float(np.median(robot_ms)) / 1e3 if robot_ms else None
        all_words = list(BASE_WORDS) + [w for w in nm.DISTRACTORS if w not in BASE_WORDS]
        cache = sam_cache(looks, all_words, CACHE_DIR / f"{d.name}_sam_mlx.pkl")
        views = list(zip(frame_views(looks), [lk["pose"] for lk in looks]))
        live = nm.ChatNamer(a.vlm_url, timeout=10.0) if a.vlm == "live" else None
        namer = CachedNamer(Path(a.vlm_cache), live) if a.vlm != "off" else None
        real: Dict[str, Dict] = {}
        for v in variants:
            cfg = nm.config({nm.NAMING_ENV: VARIANTS[v]}) if VARIANTS[v] else None
            t0 = time.perf_counter()
            rig, sugg, dropped = run_real(views, cache, cfg, namer)
            sc = score_suggestions(sugg, truth["objects"], match_real)
            n_words = len(cfg.words(BASE_WORDS)) if cfg is not None else len(BASE_WORDS)
            sc.update(per_look=per_look_masks(views, cache, cfg, truth), words=n_words,
                      timing=timing(cache, n_words, robot_look_s), dropped=dropped,
                      replay_s=round(time.perf_counter() - t0, 2),
                      suggestions=[{"label": s.label, "name": s.name or s.label, "x": round(s.x, 2), "y": round(s.y, 2),
                                    "depth": round(s.depth, 2), "length": round(s.length, 2), "hits": s.hits,
                                    "misses": s.misses, "zmax": round(s.zmax, 2), "vlm": s.vlm} for s in sugg])
            if cfg is not None and cfg.vlm and namer is not None:
                secs = [r.get("s", 0.0) for r in namer.log[-len(sugg):]] if sugg else []
                sc["vlm_s"] = {"n": len(namer.log), "per_landmark_s": round(float(np.median(secs)), 2) if secs else None,
                               "uncached": namer.misses}
            real[v] = sc
            print(f"[real] {v:15s} right {sc['right']} wrong {sc['wrong']} uncertain {sc['uncertain']} missed "
                  f"{sc['missed']} dup {sc['duplicates']} | per-look masks wrong {sc['per_look']['wrong']} | "
                  f"{n_words} words: Thor ~{sc['timing'].get('thor_calibrated_s')} s (conservative "
                  f"{sc['timing']['thor_conservative_s']} s)", flush=True)
            for r in sc["suggestions"]:
                print(f"         {r['label']:14s} {r['name']!r:28s} ({r['x']:5.2f}, {r['y']:5.2f}) "
                      f"{r['depth']:.2f} x {r['length']:.2f} z {r['zmax']:.2f} {r['hits']}/{r['misses']}")
            for r in dropped:
                print(f"         dropped: {r}")
        base = set(real.get("off", {}).get("found_ids", []))
        for v, sc in real.items():
            sc["lost_vs_off"] = sorted(base - set(sc["found_ids"]))
        res["real"] = real
        res["robot_look_s_median"] = robot_look_s
        # the VLM's hit rate on the real suggestions it saw (for the twin namer)
        if namer is not None and "vlm" in real:
            hits = []
            rig, sugg, _ = run_real(views, cache, nm.Naming(vocab=False, geometry=False, vlm=True), None)
            ents = {e.eid: e for e in rig.lmap.entries}
            for s in sugg:
                e = ents[s.eid]
                if e.crop is None:
                    continue
                o = match_real(s, truth["objects"])
                if o is None or o["class"] == "uncertain":
                    continue
                c, _, _ = namer.ask(e.crop, LANDMARKS)
                if c is None:
                    continue
                hits.append(c == o["class"])
            if hits:
                real_p = sum(hits) / len(hits)
                res["vlm_real_hit_rate"] = {"p": round(real_p, 2), "n": len(hits)}
                print(f"[real] the VLM named {sum(hits)} of {len(hits)} suggestions' classes right")
    if not a.real_only:
        lo, _, hi = a.seeds.partition("-")
        seeds = list(range(int(lo), int(hi or lo) + 1))
        p = a.twin_vlm_p if a.twin_vlm_p is not None else (real_p if real_p is not None else 0.8)
        twin: Dict[str, Dict] = {}
        per_spot: Dict[str, List] = {}
        for hk, (name, house) in enumerate(twin_houses(seeds)):
            for v in variants:
                cfg = nm.config({nm.NAMING_ENV: VARIANTS[v]}) if VARIANTS[v] else None
                rows = run_twin(house, cfg, seed=hk, spots=a.spots, vlm_p=p)
                per_spot.setdefault(v, []).extend((name, r) for r in rows)
        for v, rows in per_spot.items():
            agg = {"spots": len(rows), "right": sum(r["right"] for _, r in rows),
                   "wrong": sum(r["wrong"] for _, r in rows), "missed": sum(len(r["missed"]) for _, r in rows),
                   "duplicates": sum(r["duplicates"] for _, r in rows)}
            if "off" in per_spot:
                lost = 0
                why = []
                for (n0, r0), (n1, r1) in zip(per_spot["off"], rows):
                    gone = set(r0["found_ids"]) - set(r1["found_ids"])
                    lost += len(gone)
                    why += [f"{n1} {r1['spot']}: {g}; dropped {[d['why'] for d in r1.get('dropped', [])]}" for g in gone]
                agg["lost_vs_off"] = lost
                agg["lost_rows"] = why
            agg["wrong_rows"] = [f"{n}: {w['label']} at ({w['x']}, {w['y']}) -> {w.get('truth', 'nothing')}"
                                 for n, r in rows for w in r["wrong_rows"]][:30]
            twin[v] = agg
            print(f"[twin] {v:15s} spots {agg['spots']} right {agg['right']} wrong {agg['wrong']} missed "
                  f"{agg['missed']} dup {agg['duplicates']} lost vs off {agg.get('lost_vs_off')}", flush=True)
        res["twin"] = twin
        res["twin_vlm_p"] = p
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
