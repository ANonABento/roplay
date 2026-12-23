"""The grip library: every rehearsed grip kept, in the item's frame, with how it went (M1 of
docs/research/conveyor_saved_grips_1221.md). Used for RANKING ONLY, behind a default-off flag.

    lib = GripLibrary.load()                          # $ROPLAY_GRIP_LIBRARY_PATH or <data>/grip_library/library.jsonl
    pr = lib.prior_for(item)                          # an ItemMeas / scene Item: its shape class's evidence, bound
    pr.weight("r:side25@+35^20", "can")               # x score in stage 1 (1.0: no evidence), ~1 us

What a record is (one JSON line, `RECORD_VERSION`): one rehearsal try of one grip on one item, from the twin's
dreaming (roplay.learn.dream) -- never typed in by anyone:
- the item's **shape class**, not its name: shape family (round / box / superquadric / mesh), its extents in its own
  frame (round: diameter x height; box: footprint short x long x height), its mass. `kind` is kept for reports and
  the held-out checks only; nothing is keyed by it;
- the grip: its name, its family by geometry (`family`: real_grips.geo_family of the planner's rounded name, plus a
  box's finger span: across the short or the long side), and when it was planned (`grip_geom`, the RehearsedGrip) its
  three waypoints, approach and finger axes **in the item's frame** (base_link rotated by the item's yaw), the
  finger fit and the arm's seed;
- where the item stood from the robot (base_link x, y, z, yaw: the reach cell);
- the outcome: held (the rehearsal passed), slipped, missed, no_reach, refused (the gate / the twin's safety check
  / the plan) with `why`; for a held grip, `draws`: how many of N randomised contact draws (friction, squeeze,
  torsion, mass) it still held through close -> lift -> carry;
- `version`: the contact-model hash (`grip_code_hash`: the files that decide whether fingers hold) and the settings
  the dream ran with. A record whose hash isn't the code's own is stale and left out (re-dream after such a change).

Real outcomes join the same evidence at load: the robot's grip log (roplay.motion.grip_log, source 'robot': kind,
shape, extents, grip, held / missed / slipped) is read next to the library and counted under the same shape class
and family, each real try weighing REAL_W twin tries.

The ranking (`LibraryPrior`): for the item being picked, every library bucket of the same shape family weighs in by
how alike it is (log size ratios, SIGMA_EXT; mass SIGMA_MASS; the item's spot from the robot, SIGMA_POS). Per grip
family the kernel-weighted pass rate (a held try counts its draw robustness, held/N; any failure 0), shrunk toward
the item's pooled rate with PSEUDO_TRIES, over that pooled rate, kept in [W_MIN, W_MAX] -- the same small-data guard
and band as roplay.learn.real_grips. It only reorders stage 1's candidates (grasp_search.first_score); the rehearsal
still runs on every pick and decides.

Switch: $ROPLAY_GRIP_LIBRARY=1 (default OFF: other sessions deploy g2-runtime to the robot unasked).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.learn.real_grips import W_MAX, W_MIN, geo_family

RECORD_VERSION = 1
FAMILY_VERSION = 1  # bump when `family` changes: stored families are worked out again at load
FLAG = "ROPLAY_GRIP_LIBRARY"
PATH_ENV = "ROPLAY_GRIP_LIBRARY_PATH"
ANY_VERSION_ENV = "ROPLAY_GRIP_LIBRARY_ANY_VERSION"  # 1: stale records count too (a bench comparing code states)
EXCLUDE_ENV = "ROPLAY_GRIP_LIBRARY_EXCLUDE_KINDS"  # comma list: records of these kinds left out (held-out checks)
REAL_LOG_ENV = "ROPLAY_GRIP_LIBRARY_REAL"  # 0: the robot's grip log is not joined

PSEUDO_TRIES = 2.0  # (as real_grips) this many tries at the item's pooled rate
REAL_W = 4.0  # one real try counts as this many twin tries
SIGMA_EXT = 0.12  # log size ratio per sigma (12 % bigger / smaller in a dimension: weight e^-0.5)
SIGMA_MASS = 0.5  # log mass ratio per sigma
SIGMA_POS = 0.15  # m between spots (base_link xy) per sigma
POS_FLOOR = 0.35  # the spot term never takes a bucket's weight below this share (a grip's hold is the item's)
W_CUT = 0.05  # buckets weighing less than this are left out
SPAN_RATIO = 1.15  # a box whose footprint's long side is this x its short side: the finger span is part of the family
CELL_M = 0.05  # buckets pool spots in cells this wide (x, y)
RESULTS = ("held", "slipped", "missed", "no_reach", "refused", "stopped")
# the files that decide whether the fingers hold an item in the twin (contact, finger drive, squeeze, the close):
# a change to any of them makes the library stale
GRIP_FILES = ("roplay/sim/g2_model.py", "roplay/motion/squeeze.py", "roplay/motion/grab.py", "roplay/sim/grip_draws.py",
              # grab.py's parts (split 12-22: the code they hold was in grab.py, so it stays in the hash)
              "roplay/motion/grab_approach.py", "roplay/motion/grab_base.py", "roplay/motion/grab_common.py",
              "roplay/motion/grab_lean.py", "roplay/motion/grab_measure.py", "roplay/motion/grab_open.py",
              "roplay/motion/grab_probe.py", "roplay/motion/grab_reach.py")
_REPO = Path(__file__).resolve().parents[2]


def enabled() -> bool:
    return os.environ.get(FLAG, "").strip().lower() in ("1", "on", "true", "yes")


def default_path() -> Path:
    """$ROPLAY_GRIP_LIBRARY_PATH, else $ROPLAY_DATA/grip_library/library.jsonl, else /data/roplay/... when that
    exists (the robot), else ~/roplay_data/grip_library/library.jsonl (this Mac). Never inside the repo."""
    if os.environ.get(PATH_ENV):
        return Path(os.environ[PATH_ENV]).expanduser()
    if os.environ.get("ROPLAY_DATA"):
        return Path(os.environ["ROPLAY_DATA"]).expanduser() / "grip_library" / "library.jsonl"
    if Path("/data/roplay").is_dir():
        return Path("/data/roplay/grip_library/library.jsonl")
    return Path.home() / "roplay_data" / "grip_library" / "library.jsonl"


_HASH: Dict[str, str] = {}


# hashes of the same contact code in another layout: old hash -> the hash it became. Only for a change checked to move
# code without changing it (12-22: grab.py split into grab_*.py, every function AST-identical). An entry ends by
# itself: the next real change gives a hash that is neither side of it.
SAME_CODE = {"83a5995489f4": "bb4d128ca3a4"}


def same_code(record_hash: Optional[str], code_hash: str) -> bool:
    """A record's hash is the code's own, or an older layout of exactly that code (SAME_CODE)."""
    return record_hash == code_hash or (record_hash is not None and SAME_CODE.get(record_hash) == code_hash)


def grip_code_hash(root: Optional[Path] = None) -> str:
    """sha1 (12 hex) of GRIP_FILES' contents: the contact model a record was made with. Cached per process."""
    root = Path(root) if root else _REPO
    k = str(root)
    if k not in _HASH:
        h = hashlib.sha1()
        for f in GRIP_FILES:
            p = root / f
            h.update(f.encode())
            h.update(p.read_bytes() if p.is_file() else b"-")
        _HASH[k] = h.hexdigest()[:12]
    return _HASH[k]


# --- the shape class ---------------------------------------------------------------------------------------------
def shape_family(shape: Optional[str]) -> str:
    s = (shape or "").lower()
    return {"cylinder": "round", "box": "box", "superquadric": "sq", "mesh": "mesh", "sphere": "sq"}.get(s, s or "?")


def extents(shape: Optional[str], dims: Sequence[float]) -> Tuple[float, ...]:
    """The item's size in its own frame, as the class compares it: round (diameter, height); box / others
    (footprint short, footprint long, height). Metres."""
    d = [float(v) for v in dims or ()]
    fam = shape_family(shape)
    if fam == "round" and len(d) >= 2:
        return (2.0 * d[0], d[1])
    if len(d) >= 3:
        a, b = sorted(d[:2])
        return (a, b, d[2])
    return tuple(d)


def class_key(shape: Optional[str], dims: Sequence[float], mass: Optional[float] = None) -> str:
    """A readable key of the shape class: family, extents binned to 5 mm, mass band (log2 of grams, rounded):
    'round:65x120:m8'. For grouping in reports; the ranking compares the numbers (kernel), not the key."""
    e = extents(shape, dims)
    mm = "x".join(str(int(round(v * 1000 / 5.0) * 5)) for v in e)
    mb = f":m{int(round(math.log2(max(1.0, mass * 1000))))}" if mass else ""
    return f"{shape_family(shape)}:{mm}{mb}"


def item_desc(item) -> Dict[str, Any]:
    """{shape, dims, mass, kind, yaw, pos} of an ItemMeas / scene Item / dict."""
    g = (lambda k, d=None: item.get(k, d)) if isinstance(item, Mapping) else (lambda k, d=None: getattr(item, k, d))
    pos = g("pos")
    if pos is None and g("x") is not None:
        pos = (float(g("x")), float(g("y")), None)
    return {"shape": g("shape"), "dims": [float(v) for v in (g("dims") or [])], "mass": g("mass"), "kind": g("kind"),
            "yaw": float(g("yaw") or 0.0), "pos": None if pos is None else [None if v is None else float(v) for v in pos]}


# --- grip family ---------------------------------------------------------------------------------------------------
_FACE = re.compile(r"@f(\d)")


def family(name: str, shape: Optional[str] = None, dims: Sequence[float] = ()) -> str:
    """The grip's family as the library pools it: real_grips.geo_family of the planner's rounded name
    (grasp_search._legacy: what the ranking hook asks with), plus, on a box whose footprint isn't square, which side
    the fingers close across (':S' short, ':L' long; from the face the approach comes through, item frame)."""
    from roplay.motion.grasp_search import _legacy

    n = re.sub(r"^[a-z]:", "", name or "")
    fam = geo_family(_legacy(n)) if n.startswith(("side", "top")) else geo_family(n)
    if shape_family(shape) == "box" and len(dims) >= 2:
        m = _FACE.search(n)
        x, y = float(dims[0]), float(dims[1])
        if m and max(x, y) >= SPAN_RATIO * max(1e-6, min(x, y)):
            span = y if int(m.group(1)) % 2 == 0 else x  # approach along the item's x: the fingers close across y
            fam += ":S" if span <= min(x, y) + 1e-9 else ":L"
    return fam


def to_item_frame(geom: Mapping, item_yaw_base: float, round_item: bool, symmetry: str = "") -> Dict[str, Any]:
    """A RehearsedGrip dict (base_link, relative to the item's centre) in the item's frame: rel waypoints, approach and
    finger turned by -yaw (a round item: yaw 0, it holds under any turn)."""
    yaw = 0.0 if round_item else float(item_yaw_base)
    c, s = math.cos(-yaw), math.sin(-yaw)
    rot = lambda v: [round(c * v[0] - s * v[1], 5), round(s * v[0] + c * v[1], 5), round(float(v[2]), 5)]  # noqa: E731
    out = {k: geom.get(k) for k in ("name", "arm", "width", "open_m", "stall_m", "back_m", "side_m", "width_std", "seed")}
    out["rel"] = [rot(p) for p in geom.get("rel") or []]
    out["approach"] = rot(geom["approach"]) if geom.get("approach") else None
    out["finger"] = rot(geom["finger"]) if geom.get("finger") else None
    out["symmetry"] = "any_yaw" if round_item else symmetry or None
    return out


def make_record(*, item, grip: str, result: str, why: Optional[str] = None, geom: Optional[Mapping] = None,
                base_pose: Sequence[float] = (0.0, 0.0, 0.0), draws: Optional[Mapping] = None,
                source: str = "twin", origin: str = "dream", meta: Optional[Mapping] = None,
                settings: Optional[Mapping] = None, code_hash: Optional[str] = None) -> Dict[str, Any]:
    """One library record (module doc). item: ItemMeas / scene Item / desc dict; base_pose: the robot's (x, y, yaw)
    in the world the item's pose is in."""
    d = item_desc(item)
    if result not in RESULTS:
        raise ValueError(f"result {result!r} not in {RESULTS}")
    bx, by, byaw = (float(v) for v in base_pose)
    pos = d["pos"]
    rel = None
    if pos is not None:
        dx, dy = pos[0] - bx, pos[1] - by
        c, s = math.cos(-byaw), math.sin(-byaw)
        rel = [round(c * dx - s * dy, 4), round(s * dx + c * dy, 4), None if pos[2] is None else round(pos[2], 4)]
    yaw_b = d["yaw"] - byaw
    rnd = shape_family(d["shape"]) == "round"
    rec = {"v": RECORD_VERSION, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source, "origin": origin,
           "kind": d["kind"], "shape": d["shape"], "dims": [round(v, 5) for v in d["dims"]],
           "mass": None if d["mass"] is None else round(float(d["mass"]), 4),
           "class": class_key(d["shape"], d["dims"], d["mass"]),
           "ext": [round(v, 5) for v in extents(d["shape"], d["dims"])],
           "at": rel, "yaw": round(yaw_b, 4), "grip": grip, "family": family(grip, d["shape"], d["dims"]), "fam_v": FAMILY_VERSION,
           "result": result, "why": None if why is None else str(why)[:300],
           "draws": dict(draws) if draws else None,
           "grip_obj": to_item_frame(geom, yaw_b, rnd, _symmetry(d["shape"], d["dims"])) if geom else None,
           "version": {"grip_code": code_hash or grip_code_hash(), **(dict(settings) if settings else {})}}
    if meta:
        rec.update({k: v for k, v in meta.items() if k not in rec})
    return rec


def _symmetry(shape, dims) -> str:
    """The turns about the vertical a grip holds under: a round item any; a box with a square footprint 4, else 2."""
    if shape_family(shape) == "round":
        return "any_yaw"
    if shape_family(shape) == "box" and len(dims) >= 2:
        x, y = float(dims[0]), float(dims[1])
        return "box_4" if max(x, y) < SPAN_RATIO * max(1e-6, min(x, y)) else "box_2"
    return "none"


def score_of(rec: Mapping) -> Optional[float]:
    """A record's pass score: held -> its draw robustness (held / n, 1.0 without draws); any failure 0; None: the
    record says nothing about the grip (stopped)."""
    r = rec.get("result")
    if r == "held":
        dr = rec.get("draws") or {}
        n = int(dr.get("n") or 0)
        return (float(dr.get("held", n)) / n) if n else 1.0
    if r == "stopped":
        return None
    return 0.0


# --- the store -------------------------------------------------------------------------------------------------------
_WRITE = threading.Lock()


def append(records: Iterable[Mapping], path: Optional[Path] = None) -> int:
    """Append records (one line each, one write per record: a killed writer leaves at most one torn last line, which
    the loader skips)."""
    p = Path(path) if path else default_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _WRITE, p.open("a") as f:
        for r in records:
            f.write(json.dumps(r, default=str, separators=(",", ":")) + "\n")
            n += 1
        f.flush()
    return n


def read(path: Optional[Path] = None) -> List[Dict]:
    p = Path(path) if path else default_path()
    out = []
    if not p.is_file():
        return out
    with p.open() as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:  # a torn last line from a killed writer
                continue
    return out


def real_records(path: Optional[Path] = None) -> List[Dict]:
    """The robot's own grip outcomes (grip_log, source 'robot', the fingers closed) as library records (origin
    'real'): same shape class and family, so they join the twin's evidence."""
    from roplay.motion.grip_log import robot_log_path

    p = Path(path) if path else robot_log_path()
    out = []
    try:
        if not p.is_file():
            return out
        lines = p.read_text().splitlines()
    except OSError:
        return out
    for ln in lines:
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("source") != "robot" or r.get("result") not in ("held", "missed", "slipped") or not r.get("grip"):
            continue
        ex = r.get("extents")
        if not ex or len(ex) < 3:
            continue
        shape = r.get("shape")
        # grip_log keeps the perceived object's extents (full x, y, z): back to the scene's dims convention
        dims = [ex[0] / 2.0, ex[2]] if shape_family(shape) == "round" else list(ex[:3])
        out.append({"v": RECORD_VERSION, "source": "robot", "origin": "real", "kind": r.get("kind"), "shape": shape,
                    "dims": dims, "mass": None, "ext": list(extents(shape, dims)), "at": None,
                    "grip": r["grip"], "family": family(r["grip"], shape, dims), "fam_v": FAMILY_VERSION, "result": r["result"],
                    "t": r.get("t"), "version": {"grip_code": "real"}})
    return out


INDEX_SUFFIX = ".index.json"  # the library's buckets, worked out once (a pick reads this, not every record)


def _aggregate(records: Iterable[Mapping], code_hash: str, any_version: bool = False, exclude_kinds: Sequence[str] = ()):
    """(buckets {key: [score sum, weight, real tries]}, counts) of records (GripLibrary's doc)."""
    ex = {k.strip() for k in exclude_kinds if k and k.strip()}
    buckets: Dict[tuple, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    cnt = {"records": 0, "stale": 0, "real": 0}
    seen = set()
    for r in records:
        if r.get("v") != RECORD_VERSION or r.get("kind") in ex:
            continue
        rid = r.get("rid")
        if rid is not None:  # (a dream task a kill cut short ran again: its tries count once)
            if rid in seen:
                continue
            seen.add(rid)
        real = r.get("source") == "robot"
        if not real and not any_version and not same_code((r.get("version") or {}).get("grip_code"), code_hash):
            cnt["stale"] += 1
            continue
        s = score_of(r)
        if s is None or not r.get("ext"):
            continue
        at = r.get("at")
        cell = (None, None) if not at else (round(at[0] / CELL_M), round(at[1] / CELL_M))
        mass = r.get("mass")
        fam = r.get("family") if r.get("fam_v") == FAMILY_VERSION and r.get("family") else \
            family(r.get("grip", ""), r.get("shape"), r.get("dims") or ())
        key = (shape_family(r.get("shape")), tuple(round(float(v), 3) for v in r["ext"]),
               None if not mass else round(float(mass), 3), cell, fam)
        w = REAL_W if real else 1.0
        b = buckets[key]
        b[0] += w * s
        b[1] += w
        b[2] += 1.0 if real else 0.0
        cnt["records"] += 1
        cnt["real"] += int(real)
    return buckets, cnt


def _index_key(p: Path, code_hash: str) -> Dict[str, Any]:
    return {"source": str(p), "stamp": list(_stamp(p) or ()), "grip_code": code_hash, "v": RECORD_VERSION,
            "fam_v": FAMILY_VERSION, "cell_m": CELL_M, "real_w": REAL_W}


def _read_index(p: Path, code_hash: str):
    """(buckets, counts) from <library>.index.json when it is of this library file as it is now and this code; else
    None."""
    ip = Path(str(p) + INDEX_SUFFIX)
    try:
        doc = json.loads(ip.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if doc.get("key") != _index_key(p, code_hash):
        return None
    return ({(k[0], tuple(k[1]), k[2], tuple(k[3]), k[4]): list(v) for k, v in doc["buckets"]}, doc.get("counts") or {})


def write_index(p: Path, code_hash: Optional[str] = None) -> Optional[Path]:
    """The library's buckets next to it (<library>.index.json) for the default view (this code, every kind; the
    robot's log is joined at load). None when it can't be written."""
    p = Path(p)
    code_hash = code_hash or grip_code_hash()
    buckets, cnt = _aggregate(read(p), code_hash)
    ip = Path(str(p) + INDEX_SUFFIX)
    try:
        tmp = Path(str(ip) + ".tmp")
        tmp.write_text(json.dumps({"key": _index_key(p, code_hash), "counts": cnt,
                                   "buckets": [[[k[0], list(k[1]), k[2], list(k[3]), k[4]], v] for k, v in buckets.items()]},
                                  separators=(",", ":")))
        tmp.replace(ip)
        return ip
    except OSError:
        return None


class GripLibrary:
    """The library's evidence, aggregated into buckets (shape family, extents, mass, spot cell, grip family) ->
    (weighted score sum, weight). Real records count REAL_W each and are never stale."""

    def __init__(self, records: Iterable[Mapping] = (), code_hash: Optional[str] = None, any_version: bool = False,
                 exclude_kinds: Sequence[str] = (), buckets: Optional[Mapping[tuple, List[float]]] = None,
                 counts: Optional[Mapping[str, int]] = None):
        self.code_hash = code_hash or grip_code_hash()
        got, cnt = _aggregate(records, self.code_hash, any_version, exclude_kinds)
        if buckets:  # (an index's buckets, the records given added on top: the robot's log)
            for k, v in buckets.items():
                b = got[k]
                for j in range(3):
                    b[j] += v[j]
            for k, v in (counts or {}).items():
                cnt[k] = cnt.get(k, 0) + int(v)
        self.n_records, self.n_stale, self.n_real = cnt["records"], cnt["stale"], cnt["real"]
        self._build(got)

    def _build(self, buckets: Mapping[tuple, List[float]]) -> None:
        keys = list(buckets)
        n = len(keys)
        self.fam_of_shape = np.array([k[0] for k in keys], dtype=object)
        self.ext = np.full((n, 3), np.nan)
        self.ext_len = np.zeros(n, int)
        for i, k in enumerate(keys):
            e = np.log(np.maximum(1e-4, np.asarray(k[1][:3], float)))
            self.ext[i, :len(e)] = e
            self.ext_len[i] = len(e)
        self.mass = np.array([np.nan if k[2] is None else math.log(k[2]) for k in keys], float)
        self.cell = np.array([[np.nan, np.nan] if k[3][0] is None else [k[3][0] * CELL_M, k[3][1] * CELL_M]
                              for k in keys], float).reshape(-1, 2)
        self.family = [k[4] for k in keys]
        if n:
            self.fam_names, self.fam_idx = np.unique(np.array(self.family, dtype=str), return_inverse=True)
        else:
            self.fam_names, self.fam_idx = np.array([], dtype=str), np.zeros(0, int)
        self.sum = np.array([buckets[k][0] for k in keys], float)
        self.n = np.array([buckets[k][1] for k in keys], float)

    def __len__(self) -> int:
        return len(self.family)

    @classmethod
    def load(cls, path: Optional[Path] = None, real_log: Optional[Path] = None, any_version: Optional[bool] = None,
             exclude_kinds: Optional[Sequence[str]] = None) -> "GripLibrary":
        """The library at `path` (default_path()) joined with the robot's grip log (unless $ROPLAY_GRIP_LIBRARY_REAL=0).
        Cached per process by the files' (mtime, size): a pick pays the read once."""
        p = Path(path) if path else default_path()
        if any_version is None:
            any_version = os.environ.get(ANY_VERSION_ENV, "") == "1"
        if exclude_kinds is None:
            exclude_kinds = [k for k in os.environ.get(EXCLUDE_ENV, "").split(",") if k.strip()]
        use_real = os.environ.get(REAL_LOG_ENV, "1") != "0"
        from roplay.motion.grip_log import robot_log_path

        rp = Path(real_log) if real_log else robot_log_path()
        key = (str(p), _stamp(p), str(rp) if use_real else None, _stamp(rp) if use_real else None, bool(any_version),
               tuple(sorted(exclude_kinds)))
        with _CACHE_LOCK:
            hit = _CACHE.get(key)
            if hit is not None:
                return hit
        real = real_records(rp) if use_real else []
        lib = None
        if not any_version and not exclude_kinds and p.is_file():  # the default view: from the index
            code = grip_code_hash()
            got = _read_index(p, code)
            if got is None and write_index(p, code) is not None:
                got = _read_index(p, code)
            if got is not None:
                lib = cls(real, code_hash=code, buckets=got[0], counts=got[1])
        if lib is None:
            lib = cls(read(p) + real, any_version=any_version, exclude_kinds=exclude_kinds)
        with _CACHE_LOCK:
            _CACHE.clear()
            _CACHE[key] = lib
        return lib

    def prior_for(self, item, base_pose: Sequence[float] = (0.0, 0.0, 0.0)) -> Optional["LibraryPrior"]:
        """The ranking for one item (ItemMeas / scene Item / desc dict); None when no bucket is alike enough."""
        d = item_desc(item)
        if not d["dims"] or not len(self):
            return None
        e = np.log(np.maximum(1e-4, np.asarray(extents(d["shape"], d["dims"]), float)))[:3]
        same = (self.fam_of_shape == shape_family(d["shape"])) & (self.ext_len == len(e))
        if not same.any():
            return None
        de = self.ext[:, :len(e)] - e
        w = np.where(same, np.nansum(de ** 2, axis=1), 0.0) / SIGMA_EXT ** 2
        mass = d["mass"]
        if mass:
            dm = (self.mass - math.log(float(mass))) ** 2 / SIGMA_MASS ** 2
            w = w + np.where(np.isnan(dm), 0.0, dm)
        k = np.where(same, np.exp(-0.5 * w), 0.0)
        pos = d["pos"]
        if pos is not None:
            bx, by, byaw = (float(v) for v in base_pose)
            c, s = math.cos(-byaw), math.sin(-byaw)
            dx, dy = pos[0] - bx, pos[1] - by
            at = np.array([c * dx - s * dy, s * dx + c * dy])
            dp = np.sum((self.cell - at) ** 2, axis=1) / SIGMA_POS ** 2
            kp = POS_FLOOR + (1.0 - POS_FLOOR) * np.exp(-0.5 * dp)
            k = k * np.where(np.isnan(kp), POS_FLOOR, kp)
        k[k < W_CUT] = 0.0
        if not k.any():
            return None
        nf = len(self.fam_names)
        S = np.bincount(self.fam_idx, weights=k * self.sum, minlength=nf)
        N = np.bincount(self.fam_idx, weights=k * self.n, minlength=nf)
        live = np.flatnonzero(k > 0)
        fams = np.unique(self.fam_idx[live])
        return LibraryPrior({str(self.fam_names[i]): float(S[i]) for i in fams},
                            {str(self.fam_names[i]): float(N[i]) for i in fams}, d)


_CACHE: Dict[tuple, GripLibrary] = {}
_CACHE_LOCK = threading.Lock()


def _stamp(p: Path) -> Optional[Tuple[float, int]]:
    try:
        st = p.stat()
        return (st.st_mtime, st.st_size)
    except OSError:
        return None


class LibraryPrior:
    """The library's ranking for one item (module doc): weight(option_name) = the grip family's kernel-weighted pass
    rate, shrunk toward the item's pooled rate, over it, in [W_MIN, W_MAX]; 1.0 for a family with no evidence.
    The weights are worked out once per family name (dict lookups at pick time)."""

    def __init__(self, S: Mapping[str, float], N: Mapping[str, float], item: Mapping[str, Any]):
        self.S, self.N, self.item = dict(S), dict(N), dict(item)
        tot_n = sum(self.N.values())
        self.p0 = (sum(self.S.values()) + 1.0) / (tot_n + 2.0)
        self.evidence = tot_n
        self._w: Dict[str, float] = {}
        self._fam: Dict[str, str] = {}

    def family_weight(self, fam: str) -> float:
        n = self.N.get(fam, 0.0)
        if n <= 0:
            return 1.0
        rate = (self.S[fam] + PSEUDO_TRIES * self.p0) / (n + PSEUDO_TRIES)
        return float(min(W_MAX, max(W_MIN, rate / self.p0)))

    def weight(self, option_name: str, kind: str = "", shape: Optional[str] = None) -> float:
        w = self._w.get(option_name)
        if w is None:
            fam = family(option_name, self.item.get("shape"), self.item.get("dims") or ())
            w = self._w[option_name] = self.family_weight(fam)
        return w

    def table(self) -> str:
        rows = [f"{f:18s} {self.S[f]:6.1f}/{self.N[f]:6.1f}  x{self.family_weight(f):.2f}"
                for f in sorted(self.N, key=lambda f: -self.N[f])]
        return "\n".join(rows + [f"(pooled pass rate {self.p0:.2f}, evidence {self.evidence:.1f})"])


def prior_for_scene(meas_or_scene, item: str) -> Optional[LibraryPrior]:
    """The ranking hook's prior for `item` of a TabletopMeas / Scene when the flag is on (else None). Never raises: a
    broken library leaves the ranking as it was."""
    if not enabled():
        return None
    try:
        it = next((i for i in getattr(meas_or_scene, "items", []) if getattr(i, "name", None) == item), None)
        if it is None:
            return None
        st = getattr(meas_or_scene, "robot_start", None)
        bp = (float(st.x), float(st.y), float(st.yaw)) if st is not None else (0.0, 0.0, 0.0)
        return GripLibrary.load().prior_for(it, bp)
    except Exception:  # noqa: BLE001 -- the library never fails a rehearsal
        return None


def summary(lib_path: Optional[Path] = None) -> Dict[str, Any]:
    recs = read(lib_path)
    by: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in recs:
        by[r.get("class", "?")][r.get("result", "?")] += 1
    return {"records": len(recs), "classes": {k: dict(v) for k, v in sorted(by.items())},
            "kinds": dict(sorted(_count(r.get("kind") for r in recs).items())),
            "stale": sum(not same_code((r.get("version") or {}).get("grip_code"), grip_code_hash()) for r in recs)}


def _count(xs) -> Dict[str, int]:
    out: Dict[str, int] = defaultdict(int)
    for x in xs:
        out[str(x)] += 1
    return out


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="The grip library: summary, or the ranking for an item.")
    ap.add_argument("path", nargs="?", default=None)
    ap.add_argument("--item", help="shape:dims,..[:mass] e.g. cylinder:0.033,0.122:0.2")
    a = ap.parse_args(argv)
    p = Path(a.path) if a.path else default_path()
    print(json.dumps(summary(p), indent=1))
    if a.item:
        sh, dims, *m = a.item.split(":")
        pr = GripLibrary.load(p).prior_for({"shape": sh, "dims": [float(v) for v in dims.split(",")],
                                            "mass": float(m[0]) if m else None})
        print(pr.table() if pr else "(no evidence for this item)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["GripLibrary", "LibraryPrior", "make_record", "append", "read", "real_records", "family", "class_key",
           "extents", "enabled", "default_path", "grip_code_hash", "prior_for_scene"]
