"""Item memory: what the robot has learned about each item it has handled (12-08: weigh it the first time,
use it on the retry and next time).

    mem = ItemMemory.default()                  # $ROPLAY_DATA/items/memory.jsonl; None when off / nothing yet
    hit = mem.match(["the red can", "can"], signature("cylinder", [0.033, 0.12], rgba))  # -> (id, why) or None
    mem.physics(hit[0], prior)                  # measured mass with its spread, never surer than measured
    mem.record_pick(names, sig, grip="r:side0@+35", result="held", payload={...}, width={...}, pose=[x, y, z])

Storage: one JSON line per observation (append-only), the item's state a fold over its lines. Chosen over
sqlite because (1) the writer is the robot's voice process and readers are the eyes, the rehearsal and the
console, in different processes and on two machines: an append of one line is atomic on POSIX for lines this
short, needs no lock or schema migration, and the file rsyncs Thor <-> Mac like grips.jsonl does; (2) the
history IS the data (every weighing and grasp with its conditions), so the summary can be recomputed with a
better rule later; (3) the volume is small (a few lines per pick: thousands of lines a year fold in ms).
If it ever grows past that, the fold is the one place to change.

Identity: an item is matched by its NAME (the brain's phrase / the detector's label / the VLM's name,
compared as words: roplay.perception.eyes.physics.words) AND a visual signature that has to agree (shape
family, sorted extents within SIZE_TOL, mean colour within COLOUR_TOL). No embedding model is in the eyes
stack today, so the signature is size + colour; a `crop` histogram can be added to `signature` later
without changing the file. Without any name, only a very close signature matches (SIG_ONLY_*).
Identical-looking items with the same name share one memory (two red cans = "the red can"): what is
learned is about that kind of thing as this robot meets it. A mass that disagrees with itself (a full
can and an empty one under one name) is caught: the spread stays wide (INCONSISTENT_REL).

Fail-safe (`physics`): the measured tier moves the mass to what was weighed, but
- below MIN_TIGHTEN_N consistent weighings its spread never gets narrower than the prior's, and the
  rehearsal's heavy end (mean + std) never gets lighter than the prior's heavy end;
- never narrower than the weighings' own standard error, their scatter, WEIGH_FLOOR_KG or REL_FLOOR x mass;
- only the last KEEP_LAST weighings count (contents change: a drink gets drunk).
Friction stays the prior's unless grasp-force data bounds it (not measured on the robot yet).

Sizes (12-09): an item's size can come from several places; each measurement is remembered with its source, its
uncertainty and when it was taken (`record_size`, one "size" line), and `SIZE_SOURCES` ranks the sources. The
size of record (`ItemRecord.size()`, `size_of_record`) is the best-ranked source's latest measurement. When a new
measurement becomes the size of record, its line says what it replaced and by how much (`replaces`, `delta_mm`).
Older readers ignore "size" lines; `sig` (the look's running-mean extents, used for matching) is unchanged.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SIZE_TOL = 1.35  # worst sorted-extent ratio for the same item (the eyes' fits are off by ~10-20 %)
COLOUR_TOL = 0.25  # mean-colour distance (rgb 0-1, Euclidean) for the same item
SIG_ONLY_SIZE, SIG_ONLY_COLOUR = 1.12, 0.08  # no name at all: this close or no match
MIN_TIGHTEN_N = 3  # weighings before memory may narrow a prior's spread
KEEP_LAST = 10  # weighings that count (the most recent)
WEIGH_FLOOR_KG = 0.010
REL_FLOOR = 0.05
INCONSISTENT_REL = 0.3  # weighings scattered more than this x their mean: don't tighten (two states under one name)
MAX_WEIGH_STD_REL = 1.0  # a weighing less sure than its own mean says nothing: not used for the mass
SHAPE_FAMILY = {"cylinder": "round", "box": "boxy", "superquadric": "boxy", "points": "boxy"}
RESULTS = ("held", "slipped", "missed")
# Where a size can come from, best first (rank 1 wins; the user's ruling of 2026-12-09). One table, read by
# `size_of_record`: a new source is a new row. rel_sigma: the 1-sigma uncertainty as a share of each dimension when
# a measurement comes without its own (docs/research/asset_bench.md has the measurements behind each).
SIZE_SOURCES: Dict[str, Dict[str, Any]] = {
    "robot_depth": {"rank": 1, "rel_sigma": 0.12, "what": "the robot's own depth camera, the clip estimator's fit "
                    "on real depth (depth-camera fit on DexYCB: 68 % of dimensions within 12 %)"},
    "catalogue": {"rank": 2, "rel_sigma": 0.02, "what": "this very item's catalogue entry or known mesh"},
    "video_anchored": {"rank": 3, "rel_sigma": 0.15, "what": "glasses video with a scale anchor (plane height or a "
                       "known item)"},
    "video": {"rank": 4, "rel_sigma": 0.20, "what": "glasses video, the depth model's own scale"},
    "default": {"rank": 5, "rel_sigma": 0.30, "what": "a stand-in: the nominal size of a generic kind (\"can\"), "
                "not a measurement of this item"},
}


def memory_path() -> Optional[Path]:
    """$ROPLAY_ITEM_MEMORY (a path, or 0/off to turn memory off), else $ROPLAY_DATA/items/memory.jsonl."""
    v = os.environ.get("ROPLAY_ITEM_MEMORY")
    if v is not None and v.strip().lower() in ("0", "off", "false", "no"):
        return None
    if v and v.strip():
        return Path(v)
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "items" / "memory.jsonl"


def _words(name: str) -> List[str]:
    from roplay.perception.eyes.physics import words

    return words(name)


def signature(shape: str, dims: Sequence[float], rgba: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """A look's visual signature: shape family, sorted full extents (m), mean colour (rgb 0-1)."""
    d = [float(x) for x in dims]
    ext = sorted([2 * d[0], 2 * d[0], d[1]] if shape == "cylinder" and len(d) >= 2 else d[:3])
    out: Dict[str, Any] = {"shape": SHAPE_FAMILY.get(shape, "boxy"), "ext": [round(x, 4) for x in ext]}
    if rgba is not None and len(rgba) >= 3:
        out["rgb"] = [round(float(c), 3) for c in rgba[:3]]
    return out


def size_of_record(sizes: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The size to use among remembered measurements: the best-ranked source (SIZE_SOURCES), its latest one.
    Measurements of unknown sources are skipped."""
    known = [(SIZE_SOURCES[s["source"]]["rank"], -i, s) for i, s in enumerate(sizes) if s.get("source") in SIZE_SOURCES]
    return min(known, key=lambda k: k[:2])[2] if known else None


def size_entry(dims_m: Sequence[float], source: str, sigma_m: Optional[Sequence[float]] = None,
               detail: Optional[Dict[str, Any]] = None, t: Optional[str] = None) -> Dict[str, Any]:
    """One size measurement as it is remembered: sides sorted largest first (m), 1-sigma per side (the source's
    rel_sigma when none is given), the source, when."""
    if source not in SIZE_SOURCES:
        raise ValueError(f"size source {source!r}: {' | '.join(SIZE_SOURCES)}")
    d = sorted((float(x) for x in dims_m), reverse=True)
    if len(d) != 3 or min(d) <= 0:
        raise ValueError(f"a size is three positive sides in metres, got {list(dims_m)}")
    sg = (sorted((float(x) for x in sigma_m), reverse=True) if sigma_m is not None
          else [SIZE_SOURCES[source]["rel_sigma"] * x for x in d])
    return {"dims_m": [round(x, 4) for x in d], "sigma_m": [round(x, 4) for x in sg], "source": source,
            "t": t or time.strftime("%Y-%m-%d %H:%M:%S"), **({"detail": detail} if detail else {})}


def with_size(sizes: Sequence[Dict[str, Any]], new: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """`sizes` with `new` added, and `new` marked with what it did: if it is now the size of record and there was
    one before, `replaces` (that one's source, size, time) and `delta_mm` (new - old, per sorted side)."""
    before = size_of_record(sizes)
    new = dict(new)
    after = size_of_record(list(sizes) + [new])
    if after is new and before is not None:
        new["replaces"] = {k: before[k] for k in ("source", "dims_m", "t") if k in before}
        new["delta_mm"] = [round((a - b) * 1000, 1) for a, b in zip(new["dims_m"], before["dims_m"])]
    return list(sizes) + [new], new


def sig_distance(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[float, Optional[float], bool]:
    """(worst size ratio, colour distance or None, same shape family)."""
    ea, eb = a.get("ext") or [], b.get("ext") or []
    size = max((max(x / y, y / x) for x, y in zip(ea, eb) if x > 0 and y > 0), default=math.inf) \
        if len(ea) == len(eb) == 3 else math.inf
    col = None
    if a.get("rgb") and b.get("rgb"):
        col = math.dist(a["rgb"], b["rgb"])
    return size, col, a.get("shape") == b.get("shape")


@dataclass
class ItemRecord:
    """One item's memory: the fold of its lines."""
    id: str
    names: Dict[str, int] = field(default_factory=dict)  # name -> times called that
    sig: Dict[str, Any] = field(default_factory=dict)  # running mean of ext / rgb, shape family
    sig_n: int = 0
    weighings: List[Dict[str, Any]] = field(default_factory=list)  # {"mass_kg", "std_kg", "how", "t", ...}
    widths: List[Dict[str, Any]] = field(default_factory=list)  # {"width_m", "planned_m", "grip"}
    outcomes: Dict[str, Dict[str, int]] = field(default_factory=dict)  # grip family -> {held, slipped, missed}
    grasps: List[Dict[str, Any]] = field(default_factory=list)  # each with its conditions
    material: Optional[str] = None
    friction_lo: Optional[float] = None  # bounds from grasp-force data (none on the robot yet)
    friction_hi: Optional[float] = None
    last_seen: Optional[Dict[str, Any]] = None  # {"pose": [x, y, z], "frame", "t", "where"}
    sizes: List[Dict[str, Any]] = field(default_factory=list)  # every size measurement (`size_entry`), oldest first
    created: str = ""

    # -- summaries --
    def words(self) -> set:
        return {w for n in self.names for w in _words(n)}

    def name(self) -> str:
        return max(self.names.items(), key=lambda kv: kv[1])[0] if self.names else self.id

    def usable_weighings(self) -> List[Dict[str, Any]]:
        ws = [w for w in self.weighings if w.get("ok", True) and w.get("mass_kg") is not None
              and w.get("std_kg") is not None and math.isfinite(float(w["std_kg"]))
              and float(w["std_kg"]) <= MAX_WEIGH_STD_REL * max(abs(float(w["mass_kg"])), WEIGH_FLOOR_KG)]
        return ws[-KEEP_LAST:]

    def mass(self) -> Optional[Dict[str, Any]]:
        """{mass_kg, std_kg, n, consistent, se_kg, scatter_kg} from the usable weighings, or None."""
        ws = self.usable_weighings()
        if not ws:
            return None
        m = [float(w["mass_kg"]) for w in ws]
        s = [max(float(w["std_kg"]), WEIGH_FLOOR_KG) for w in ws]
        wts = [1.0 / x ** 2 for x in s]
        mean = sum(a * b for a, b in zip(m, wts)) / sum(wts)
        se = math.sqrt(1.0 / sum(wts))
        n = len(m)
        scatter = math.sqrt(sum((x - sum(m) / n) ** 2 for x in m) / (n - 1)) if n >= 2 else 0.0
        consistent = n < 2 or scatter <= INCONSISTENT_REL * max(abs(mean), WEIGH_FLOOR_KG)
        std = max(se, scatter, WEIGH_FLOOR_KG, REL_FLOOR * abs(mean))
        return {"mass_kg": mean, "std_kg": std, "n": n, "consistent": consistent, "se_kg": se, "scatter_kg": scatter}

    def width(self) -> Optional[Dict[str, Any]]:
        ws = [float(w["width_m"]) for w in self.widths[-KEEP_LAST:] if w.get("width_m") is not None]
        if not ws:
            return None
        mu = sum(ws) / len(ws)
        sd = math.sqrt(sum((x - mu) ** 2 for x in ws) / (len(ws) - 1)) if len(ws) > 1 else None
        return {"width_m": mu, "std_m": sd, "n": len(ws)}

    def size(self) -> Optional[Dict[str, Any]]:
        """The size of record: {"dims_m", "sigma_m", "source", "t", ...} or None when no size was ever recorded."""
        return size_of_record(self.sizes)

    def tally(self) -> Dict[str, int]:
        t = {k: 0 for k in RESULTS}
        for o in self.outcomes.values():
            for k in RESULTS:
                t[k] += int(o.get(k, 0))
        return t

    def summary(self) -> Dict[str, Any]:
        """What the console's item card shows."""
        t = self.tally()
        n = sum(t.values())
        m = self.mass()
        w = self.width()
        return {"id": self.id, "name": self.name(), "names": sorted(self.names, key=lambda k: -self.names[k])[:5],
                "mass_kg": None if m is None else round(m["mass_kg"], 4),
                "mass_std_kg": None if m is None else round(m["std_kg"], 4),
                "weighed_n": 0 if m is None else m["n"], "consistent": None if m is None else m["consistent"],
                "grasps": n, "held": t["held"], "slipped": t["slipped"], "missed": t["missed"],
                "success_rate": None if n == 0 else round(t["held"] / n, 3),
                "width_m": None if w is None else round(w["width_m"], 4),
                "families": {k: dict(v) for k, v in self.outcomes.items()},
                "material": self.material, "last_seen": self.last_seen,
                "size_m": None if self.size() is None else self.size()["dims_m"],
                "size_source": None if self.size() is None else self.size()["source"]}


def _family(grip: str) -> str:
    from roplay.learn.real_grips import geo_family

    return geo_family(grip)


class ItemMemory:
    def __init__(self, path: Optional[Path] = None, lines: Optional[List[Dict]] = None):
        """path None: in memory only (tests, the twin). lines: start from these instead of the file."""
        self.path = Path(path) if path else None
        self.items: Dict[str, ItemRecord] = {}
        self.lines: List[Dict] = []
        src = lines
        if src is None and self.path is not None and self.path.exists():
            src = []
            for ln in self.path.read_text().splitlines():
                try:
                    src.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue  # a torn last line (power cut mid-write): the rest still counts
        for e in src or []:
            self._apply(e)
            self.lines.append(e)

    # -- loading --
    _cache: Dict[str, Tuple[Tuple[float, int], "ItemMemory"]] = {}

    @classmethod
    def default(cls) -> Optional["ItemMemory"]:
        """The robot's memory file ($ROPLAY_DATA/items/memory.jsonl, ROPLAY_ITEM_MEMORY): None when off or
        when there is nothing in it (then every tier below answers exactly as before). Cached by mtime."""
        p = memory_path()
        if p is None:
            return None
        try:
            st = p.stat()
        except OSError:
            return None
        key = (st.st_mtime, st.st_size)
        hit = cls._cache.get(str(p))
        if hit is not None and hit[0] == key:
            mem = hit[1]
        else:
            try:
                mem = cls(p)
            except OSError:
                return None
            cls._cache[str(p)] = (key, mem)
        return mem if mem.items else None

    @classmethod
    def for_writing(cls) -> Optional["ItemMemory"]:
        p = memory_path()
        if p is None:
            return None
        try:
            return cls(p)
        except OSError:
            return None

    # -- the fold --
    def _apply(self, e: Dict) -> None:
        iid = e.get("item")
        if not iid:
            return
        rec = self.items.get(iid)
        if rec is None:
            rec = self.items[iid] = ItemRecord(id=iid, created=str(e.get("t", "")))
        for n in e.get("names") or []:
            if n and str(n).strip():
                rec.names[str(n).strip().lower()] = rec.names.get(str(n).strip().lower(), 0) + 1
        sig = e.get("sig")
        if sig:
            self._merge_sig(rec, sig)
        k = e.get("kind")
        if k == "weighed" and e.get("mass_kg") is not None:
            rec.weighings.append({x: e.get(x) for x in ("mass_kg", "std_kg", "how", "ok", "t", "grip", "chi2")})
        elif k == "grasp":
            fam, res = e.get("family") or _family(e.get("grip", "")), e.get("result")
            if res in RESULTS:
                o = rec.outcomes.setdefault(fam, {r: 0 for r in RESULTS})
                if e.get("phase") == "carry" and res == "slipped" and o.get("held", 0) > 0:
                    o["held"] -= 1  # held at the lift, then fell out on the way: that grasp didn't hold
                o[res] = o.get(res, 0) + 1
                rec.grasps.append({x: e.get(x) for x in ("t", "grip", "result", "phase", "conditions")})
                rec.grasps = rec.grasps[-50:]
        elif k == "width" and e.get("width_m") is not None:
            rec.widths.append({x: e.get(x) for x in ("width_m", "planned_m", "grip", "t")})
        elif k == "size" and e.get("dims_m") and e.get("source") in SIZE_SOURCES:
            rec.sizes.append({x: e[x] for x in ("dims_m", "sigma_m", "source", "t", "detail", "replaces", "delta_mm") if x in e})
        elif k == "friction":
            if e.get("lo") is not None:
                rec.friction_lo = max(rec.friction_lo or 0.0, float(e["lo"]))
            if e.get("hi") is not None:
                rec.friction_hi = min(rec.friction_hi if rec.friction_hi is not None else math.inf, float(e["hi"]))
        if e.get("material"):
            rec.material = str(e["material"])
        if e.get("pose") is not None:
            rec.last_seen = {"pose": e["pose"], "frame": e.get("frame", "robot"), "t": e.get("t"),
                             "ts": e.get("ts"), "where": e.get("where")}

    @staticmethod
    def _merge_sig(rec: ItemRecord, sig: Dict[str, Any]) -> None:
        if not rec.sig:
            rec.sig, rec.sig_n = dict(sig), 1
            return
        n = min(rec.sig_n, 20)  # a running mean that keeps adapting (lighting, fits)
        for key in ("ext", "rgb"):
            if sig.get(key) and rec.sig.get(key) and len(sig[key]) == len(rec.sig[key]):
                rec.sig[key] = [round((a * n + b) / (n + 1), 4) for a, b in zip(rec.sig[key], sig[key])]
            elif sig.get(key) and not rec.sig.get(key):
                rec.sig[key] = list(sig[key])
        rec.sig_n += 1

    def _write(self, e: Dict) -> Dict:
        e = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "ts": round(time.time(), 3), **e}
        self._apply(e)
        self.lines.append(e)
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as f:
                    f.write(json.dumps(e, default=str) + "\n")
            except OSError:
                pass  # memory never stops a pick
        return e

    # -- identity --
    def match(self, names: Sequence[str], sig: Optional[Dict[str, Any]] = None) -> Optional[Tuple[str, str]]:
        """(item id, why) of the remembered item these names + this look are, or None. A name word in common
        and a signature that agrees; with no usable name, only a very close signature (and only one such)."""
        qw = {w for n in names if n for w in _words(n)}
        best = None
        sig_only = []
        for rec in self.items.values():
            size, col, same = (math.inf, None, False) if not (sig and rec.sig) else sig_distance(sig, rec.sig)
            if sig and rec.sig and (not same or size > SIZE_TOL or (col is not None and col > COLOUR_TOL)):
                continue  # looks different: another item
            common = qw & rec.words()
            if common:
                key = (len(common), -size if math.isfinite(size) else -9.0, -(col or 0.0), sum(rec.names.values()))
                if best is None or key > best[0]:
                    best = (key, rec.id, f"{rec.name()!r} by name ({', '.join(sorted(common))})"
                            + (f", size {size:.2f}x" if math.isfinite(size) else "")
                            + (f", colour {col:.2f}" if col is not None else ""))
            elif not qw and sig and rec.sig and size <= SIG_ONLY_SIZE and col is not None and col <= SIG_ONLY_COLOUR:
                sig_only.append(rec.id)
        if best is not None:
            return best[1], best[2]
        if len(sig_only) == 1:
            return sig_only[0], f"{self.items[sig_only[0]].name()!r} by look only"
        return None

    def get(self, item_id: str) -> Optional[ItemRecord]:
        return self.items.get(item_id)

    def _new_id(self, names: Sequence[str]) -> str:
        base = "_".join(next((_words(n) for n in names if n and _words(n)), ["item"]))[:24] or "item"
        return f"{base}_{uuid.uuid4().hex[:6]}"

    def identify(self, names: Sequence[str], sig: Optional[Dict[str, Any]] = None, create: bool = True
                 ) -> Optional[str]:
        hit = self.match(names, sig)
        if hit is not None:
            return hit[0]
        if not create or not any(n and _words(n) for n in names):
            return None  # never a nameless new memory: nothing to find it by later but a look
        return self._new_id(names)

    # -- writing --
    def record_pick(self, names: Sequence[str], sig: Optional[Dict[str, Any]], grip: str, result: str,
                    payload: Optional[Dict[str, Any]] = None, width: Optional[Dict[str, Any]] = None,
                    pose: Optional[Sequence[float]] = None, conditions: Optional[Dict[str, Any]] = None,
                    item_id: Optional[str] = None, material: Optional[str] = None, phase: str = "pick") -> Optional[str]:
        """One real grasp: its outcome per grip family (with conditions), and what it measured. Returns the id."""
        names = [n for n in names if n]
        iid = item_id if item_id and item_id in self.items else self.identify(names, sig)
        if iid is None:
            return None
        base = {"item": iid, "names": names, "sig": sig}
        if material:
            base["material"] = material
        if result in RESULTS:
            self._write({**base, "kind": "grasp", "grip": grip, "family": _family(grip), "result": result,
                         "phase": phase, "conditions": conditions or {}})
            base = {"item": iid}
        if payload is not None and result == "held" and payload.get("mass_kg") is not None:
            self._write({**base, "kind": "weighed", "grip": grip,
                         **{k: payload.get(k) for k in ("mass_kg", "std_kg", "how", "ok", "chi2")}})
            base = {"item": iid}
        if width is not None and result == "held" and width.get("width_m") is not None:
            self._write({**base, "kind": "width", "grip": grip, "width_m": width.get("width_m"),
                         "planned_m": width.get("planned_m")})
            base = {"item": iid}
        if pose is not None:
            self._write({**base, "kind": "seen", "pose": [round(float(x), 4) for x in pose], "where": phase})
        return iid

    def record_weighing(self, item_id: str, payload: Dict[str, Any], grip: str = "") -> bool:
        """A weighing taken after the pick was remembered (grab.weigh_at_rest: at rest, before the drop)."""
        if item_id not in self.items or payload.get("mass_kg") is None:
            return False
        self._write({"item": item_id, "kind": "weighed", "grip": grip,
                     **{k: payload.get(k) for k in ("mass_kg", "std_kg", "how", "ok", "chi2")}})
        return True

    def record_size(self, item_id: str, dims_m: Sequence[float], source: str, sigma_m: Optional[Sequence[float]] = None,
                    detail: Optional[Dict[str, Any]] = None, names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Remember a size measurement of an item (a new item when `names` come with an unknown id). Returns the
        line written; it carries `replaces` / `delta_mm` when this measurement became the size of record."""
        rec = self.items.get(item_id)
        _, new = with_size(rec.sizes if rec else [], size_entry(dims_m, source, sigma_m, detail))
        return self._write({"item": item_id, "kind": "size", **({"names": list(names)} if names else {}), **new})

    def record_seen(self, item_id: str, pose: Sequence[float], where: str = "", frame: str = "robot") -> None:
        if item_id in self.items:
            self._write({"item": item_id, "kind": "seen", "pose": [round(float(x), 4) for x in pose],
                         "frame": frame, "where": where})

    # -- reading --
    def physics(self, item_id: str, prior=None):
        """The measured tier for this item (a roplay.perception.eyes.physics.Physics), or None when it has no
        usable weighing. `prior`: what the tiers below say (for the fail-safe rules in the module doc)."""
        from roplay.perception.eyes.physics import Physics

        rec = self.items.get(item_id)
        if rec is None:
            return None
        m = rec.mass()
        if m is None:
            return None
        mean, std = m["mass_kg"], m["std_kg"]
        tight = m["n"] >= MIN_TIGHTEN_N and m["consistent"]
        note = f"weighed {m['n']}x ({rec.name()!r})"
        if not m["consistent"]:
            note += ", the weighings disagree"
        if prior is not None and not tight:
            std = max(std, float(prior.mass_std))
            heavy = float(prior.mass) + float(prior.mass_std)
            std = max(std, heavy - mean)  # the rehearsal's heavy end never lighter than the prior's
            note += f", spread kept at the {prior.source} prior's until {MIN_TIGHTEN_N} agree"
        fr, fs = (prior.friction, prior.friction_std) if prior is not None else (0.6, 0.25)
        fsrc = prior.source if prior is not None else "default"
        if rec.friction_lo is not None or rec.friction_hi is not None:
            lo = rec.friction_lo if rec.friction_lo is not None else max(0.05, fr - 2 * fs)
            hi = rec.friction_hi if rec.friction_hi is not None else fr + 2 * fs
            if hi > lo:
                fr, fs, fsrc = (lo + hi) / 2, max((hi - lo) / 4, 0.03), "measured"
        return Physics(round(mean, 4), round(std, 4), round(float(fr), 3), round(float(fs), 3), "measured", note,
                       memory_id=rec.id, provenance={"mass": f"measured n={m['n']}", "friction": fsrc,
                                                     "prior": None if prior is None else prior.source})

    def grip_outcomes(self, item_id: str) -> Dict[str, Tuple[int, int]]:
        """grip family -> (held, tries) for this item (tries: held + slipped + missed)."""
        rec = self.items.get(item_id)
        if rec is None:
            return {}
        return {f: (int(o.get("held", 0)), sum(int(o.get(k, 0)) for k in RESULTS)) for f, o in rec.outcomes.items()}

    def object_memory_entry(self, item_id: str):
        """The item's last sighting as navigation's object memory (storage.schemas.ObjectMemoryEntry), or None."""
        from roplay.storage.schemas import ObjectMemoryEntry

        rec = self.items.get(item_id)
        if rec is None or not rec.last_seen or rec.last_seen.get("pose") is None:
            return None
        p = list(rec.last_seen["pose"])[:3] + [0.0] * max(0, 3 - len(rec.last_seen["pose"]))
        return ObjectMemoryEntry(object_id=rec.id, semantic_label=rec.name(), last_known_pose=tuple(p),
                                 last_seen_ts=float(rec.last_seen.get("ts") or 0.0), item_id=rec.id,
                                 frame=str(rec.last_seen.get("frame") or "robot"))


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
