"""Mass and friction (with a spread) for the items the eyes put in the twin, and where they came from.

    phys = item_physics(["red can"], about={}, shape="cylinder", dims=[0.033, 0.12])
    phys.mass, phys.mass_std, phys.friction, phys.friction_std, phys.source   # ..., "catalogue"

Five tiers, first that answers wins (the object library has the numbers: configs/library/objects/,
read through roplay.library):
  measured   the robot has handled this very item before (roplay.storage.item_memory: matched by name +
             look): the mass it weighed, with a spread that never claims more than the weighings show
             (fewer than 3 that agree: never narrower than the tier below, the heavy end never lighter).
             Only when a memory is passed in (`memory`: the eyes pass the robot's; None = as before).
  typical    a standard form with a cited number (configs/library/objects/typical.yaml: "355 ml can",
             "tennis ball"), when it is at least as specific as the catalogue's match (`_typical`)
  catalogue  a name for the item (the detector's label, the person's word when it was the one they
             named, the VLM's name) matches an everyday kind: that kind's mass / friction. Kinds that
             share a word ("cup") are told apart by size; a size far off rejects the match.
  vlm        no kind matched, but the VLM guessed (material_class, estimated_mass_kg, hollow_or_liquid):
             friction from the material table, the mass guess with a wide spread
  default    nothing: mass from the fitted volume (density x volume), friction 0.6, widest spread

The spread is a 1-sigma std; `roplay.sim.tabletop.sample_meas` draws one world from it. A missing or
unreadable config never fails a look: everything falls to the default tier.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PHYSICS_DIR = Path(__file__).resolve().parents[3] / "configs" / "library" / "objects"  # the object library

# Name words that don't change what a thing is (colours, sizes, articles).
_SKIP = {"the", "a", "an", "this", "that", "my", "your", "some", "one", "thing", "object", "item", "please",
         "red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "black", "grey", "gray", "brown",
         "silver", "gold", "golden", "clear", "transparent", "dark", "light", "bright", "cyan", "beige",
         "small", "big", "large", "little", "tiny", "huge", "tall", "short", "long", "round", "square",
         "left", "right", "front", "back", "near", "far", "unknown", "unnamed", "open", "closed", "opened"}
_EMPTY = {"empty", "hollow"}
_FULL = {"full", "filled", "liquid", "unopened"}

DEFAULT_FALLBACK = {"density_kg_m3": 150.0, "mass_min": 0.02, "mass_max": 0.6, "mass_rel_std": 0.8,
                    "friction": 0.6, "friction_std": 0.25}


@dataclass
class Physics:
    mass: float
    mass_std: float
    friction: float
    friction_std: float
    source: str  # "measured" | "typical" | "catalogue" | "vlm" | "default"
    note: str  # what decided it, for the log and scene.yaml ("can via 'the red can'")
    memory_id: Optional[str] = None  # the item's memory (roplay.storage.item_memory), when it has one
    provenance: Optional[Dict[str, Any]] = None  # per quantity, where it came from (when not all from `source`)


def _sing(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")):
        return w[:-1]
    return w


def words(name: str) -> List[str]:
    """A name as matchable words: lower case, singular, colour / size / article words dropped."""
    return [_sing(w) for w in re.findall(r"[a-z]+", str(name or "").lower()) if w not in _SKIP]


@lru_cache(maxsize=4)
def _load(path: str) -> Dict[str, Any]:
    import yaml

    try:
        if Path(path).is_dir():  # the object library (or a what-if copy of it)
            from roplay.library import item_physics_config

            raw = item_physics_config(path)
        else:  # an old-style item_physics.yaml (what-if)
            raw = yaml.safe_load(Path(path).read_text()) or {}
    except Exception as e:  # noqa: BLE001 -- no config (or a broken one): every item takes the default tier
        # (EYE-72: said once per path -- this is cached -- not swallowed)
        import logging

        logging.getLogger(__name__).warning("object library %s not loaded (%s: %s): default physics for every item",
                                            path, type(e).__name__, e)
        raw = {}
    kinds = {}
    for k, e in (raw.get("kinds") or {}).items():
        e = dict(e or {})
        e["_words"] = [tuple(words(w)) for w in e.get("words", [k]) if words(w)]
        kinds[k] = e
    mats = {}
    for m, e in (raw.get("materials") or {}).items():
        e = dict(e or {})
        e["_words"] = {_sing(w) for w in [m, *e.get("words", [])]}
        mats[m] = e
    return dict(catalogue=raw.get("catalogue") or {}, vlm=raw.get("vlm") or {},
                default={**DEFAULT_FALLBACK, **(raw.get("default") or {})}, kinds=kinds, materials=mats)


def load(path: Optional[str | Path] = None) -> Dict[str, Any]:
    return _load(str(path or os.environ.get("ROPLAY_ITEM_PHYSICS") or PHYSICS_DIR))


def _extents(shape: str, dims: Sequence[float]) -> List[float]:
    d = [float(x) for x in dims]
    return sorted([2 * d[0], 2 * d[0], d[1]] if shape == "cylinder" and len(d) >= 2 else d[:3])


def size_misfit(shape: str, dims: Sequence[float], kind: Dict[str, Any]) -> Optional[float]:
    """Worst side ratio (>= 1) between the measured size and the kind's nominal one, sides sorted;
    None when the kind has no nominal size."""
    if not kind.get("dims") or not dims:
        return None
    a = _extents(shape, dims)
    b = _extents(kind.get("shape", shape), kind["dims"])
    if len(a) != 3 or len(b) != 3 or min(a + b) <= 0:
        return None
    return max(max(x / y, y / x) for x, y in zip(a, b))


def match_kind(name: str, shape: str = "", dims: Sequence[float] = (), cfg: Optional[Dict] = None
               ) -> Optional[Tuple[str, Dict[str, Any], str]]:
    """(kind, its entry, why) for a name, or None. The longest matching phrase wins ("paper cup" over
    "cup"); kinds the same phrase fits are told apart by size; a size more than `reject_fit` off is
    not a match."""
    cfg = cfg or load()
    ws = words(name)
    if not ws:
        return None
    reject = float(cfg["catalogue"].get("reject_fit", 3.0))
    best = None
    for k, e in cfg["kinds"].items():
        n = max((len(p) for p in e["_words"] if any(tuple(ws[i:i + len(p)]) == p for i in range(len(ws)))), default=0)
        if not n:
            continue
        fit = size_misfit(shape, dims, e)
        if fit is not None and fit > reject:
            continue
        key = (n, -(fit if fit is not None else 1.6))  # no nominal size: as if a fair fit
        if best is None or key > best[0]:
            best = (key, k, e, fit)
    if best is None:
        return None
    _, k, e, fit = best
    return k, e, f"{k} via {name!r}" + (f" (size {fit:.1f}x off)" if fit is not None and fit > 1.5 else "")


def _fill(name_ws: Sequence[str], about: Dict[str, Any]) -> Optional[str]:
    """'empty' / 'full' from the name, else from the VLM's hollow_or_liquid; None = can't tell."""
    if any(w in _EMPTY for w in name_ws):
        return "empty"
    if any(w in _FULL for w in name_ws):
        return "full"
    hl = str(about.get("hollow_or_liquid", "")).lower()
    if "liquid" in hl or "full" in hl:
        return "full"
    if "hollow" in hl or "empty" in hl:
        return "empty"
    return None


def _catalogue(kind: Dict[str, Any], fill: Optional[str], cfg: Dict) -> Tuple[float, float, float, float]:
    c = cfg["catalogue"]
    rel = float(c.get("mass_rel_std", 0.15))
    m = kind.get("mass_kg", 0.1)
    st = (kind.get("states") or {}).get(fill) if fill else None
    if st is not None:  # the category's own state (can: empty / full)
        mass = float(st[0] if isinstance(st, (list, tuple)) else st)
        std = rel * mass
    elif isinstance(m, (list, tuple)) and len(m) == 2:
        lo, hi = float(m[0]), float(m[1])
        if fill == "empty":
            mass, std = lo, rel * lo
        elif fill == "full":
            mass, std = hi, rel * hi
        else:
            mass, std = (lo + hi) / 2, (hi - lo) / 4
    else:
        mass = float(m[0] if isinstance(m, (list, tuple)) else m)
        std = rel * mass
    if kind.get("mass_std") is not None and st is None:  # the band's own std, when it has one
        std = float(kind["mass_std"])
    return mass, std, float(kind.get("friction", cfg["default"]["friction"])), float(c.get("friction_std", 0.08))


_UNITS = (("mg", 1e-6), ("milligram", 1e-6), ("kg", 1.0), ("kilo", 1.0), ("g", 1e-3), ("gram", 1e-3),
          ("lb", 0.45359), ("pound", 0.45359), ("oz", 0.02835), ("ounce", 0.02835))


def _num(x, unit: str = "kg") -> Optional[float]:
    """A mass out of whatever the VLM wrote (0.35, "0.35", "350 g", "about 0.3 kg", "1,200 g",
    "0,35 kg", "1.2k g"), in `unit` ("kg" or "g": what a bare number is, and what comes back); None
    if none. A range ("300-400 g") gives its middle."""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    t = str(x).lower().replace("\u2009", "").replace("\xa0", " ")
    t = re.sub(r"(?<=\d)[,'](?=\d{3}(?!\d))", "", t)  # thousands: 1,200 / 1'200
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)  # decimal comma: 0,35
    nums = re.findall(r"\d+(?:\.\d+)?|\.\d+", t)
    if not nums:
        return None
    vals = [float(n) for n in nums[:2]]
    v = sum(vals) / 2 if len(vals) == 2 and re.search(r"\d\s*(-|to|–)\s*\d", t) else vals[0]
    tail = t[t.find(nums[0]) + len(nums[0]):]
    f = next((k for u, k in _UNITS if re.match(rf"\s*(?:-\s*[\d.]+\s*|to\s*[\d.]+\s*)?{u}s?\b", tail)), None)
    base = 1.0 if unit == "kg" else 1e-3
    return v if f is None else v * f / base


def material(about: Dict[str, Any], cfg: Optional[Dict] = None) -> Optional[str]:
    cfg = cfg or load()
    said = about.get("material_class") or about.get("material") or ""
    ws = {_sing(w) for w in re.findall(r"[a-z]+", str(said).lower())}
    return next((m for m, e in cfg["materials"].items() if ws & e["_words"]), None)


def volume(shape: str, dims: Sequence[float]) -> float:
    d = [float(x) for x in dims]
    if shape == "cylinder" and len(d) >= 2:
        return math.pi * d[0] ** 2 * d[1]
    return float(abs(d[0] * d[1] * d[2])) if len(d) >= 3 else 0.0


def _vlm(about: Dict[str, Any], shape: str, dims: Sequence[float], cfg: Dict) -> Optional[Physics]:
    """The VLM's guesses, if it made any usable one; None otherwise."""
    if not about:
        return None
    v = cfg["vlm"]
    mat = material(about, cfg)
    mass = _num(about.get("estimated_mass_kg"))
    if mass is None and about.get("mass_g") is not None:  # the older describe() field
        g = _num(about.get("mass_g"), unit="g")
        mass = g / 1000 if g is not None else None
    if mass is not None and not (0 < mass < 100):
        mass = None  # garbled
    if mat is None and mass is None:
        return None
    d = cfg["default"]
    fill = _fill((), about)
    if mass is None:  # a material, no mass: its density x the fitted volume, less for a hollow thing
        dens = float(cfg["materials"][mat].get("density", d["density_kg_m3"]))
        k = float(v.get("hollow_fill", 0.15)) if fill == "empty" else float(v.get("liquid_fill", 0.8)) if fill == "full" else 0.5
        mass = dens * volume(shape, dims) * k
        rel = max(float(v.get("mass_rel_std", 0.5)), 0.7)
    else:
        rel = float(v.get("mass_rel_std", 0.5))
    mass = float(min(max(mass, float(v.get("mass_min", 0.002))), float(v.get("mass_max", 3.0))))
    if mat is not None:
        fr, fs = float(cfg["materials"][mat]["friction"]), float(cfg["catalogue"].get("friction_std", 0.08)) * 1.5
    else:
        fr, fs = float(d["friction"]), float(d["friction_std"])
    note = ", ".join(x for x in (f"material {mat}" if mat else "", f"mass {mass:.3f} kg",
                                 f"{fill}" if fill else "") if x)
    return Physics(round(mass, 4), round(rel * mass, 4), round(fr, 3), round(fs, 3), "vlm", f"VLM: {note}")


def default_physics(shape: str, dims: Sequence[float], cfg: Optional[Dict] = None) -> Physics:
    d = (cfg or load())["default"]
    mass = min(max(float(d["density_kg_m3"]) * volume(shape, dims), float(d["mass_min"])), float(d["mass_max"]))
    return Physics(round(mass, 4), round(float(d["mass_rel_std"]) * mass, 4), round(float(d["friction"]), 3),
                   round(float(d["friction_std"]), 3), "default", "default: density x fitted volume")


def item_physics(names: Sequence[str], about: Optional[Dict[str, Any]] = None, shape: str = "box",
                 dims: Sequence[float] = (), cfg: Optional[Dict] = None, memory=None,
                 sig: Optional[Dict[str, Any]] = None, typical: Optional[bool] = None) -> Physics:
    """Mass / friction with a spread for one item. `names`: what it has been called, most trusted first
    (detector label, the person's phrase if this is the item they named, the VLM's name). `memory`: an
    roplay.storage.item_memory.ItemMemory (None: no measured tier, as before); `sig`: the look's signature
    (item_memory.signature) it matches by. `typical`: the typical tier (default on; env ROPLAY_TYPICAL=0 off)."""
    cfg = cfg or load()
    about = about or {}
    below = _unmeasured(names, about, shape, dims, cfg, typical)
    if memory is None:
        return below
    try:
        hit = memory.match([n for n in names if n], sig)
        if hit is None:
            return below
        ph = memory.physics(hit[0], prior=below)
    except Exception:  # noqa: BLE001 -- a broken memory never fails a look: the tiers below answer
        return below
    if ph is None:  # remembered (grasps, no usable weighing yet): the tier below, linked to its memory
        return Physics(below.mass, below.mass_std, below.friction, below.friction_std, below.source,
                       below.note + f"; remembered as {hit[1]}", memory_id=hit[0], provenance=below.provenance)
    ph.note = f"{ph.note}; matched {hit[1]}"
    return ph


def _unmeasured(names: Sequence[str], about: Dict[str, Any], shape: str, dims: Sequence[float], cfg: Dict,
                typical: Optional[bool]) -> Physics:
    """The tiers below the measured one: typical (when at least as specific) > catalogue > VLM > default."""
    use_typ = typical if typical is not None else os.environ.get("ROPLAY_TYPICAL", "1") != "0"
    for n in names:
        if not n:
            continue
        hit = match_kind(n, shape, dims, cfg)
        typ = _typical(n, shape, dims, about, cfg, hit) if use_typ else None
        if typ is not None:
            return typ
        if hit is not None:
            k, e, why = hit
            # empty / full only from the words (12-15, user): the VLM's hollow_or_liquid is a guess from the outside
            # (a sealed can looks the same full or empty: it called the full can "hollow" -> 15 g, and the payload
            # was bound at 15 g); a guess keeps the whole band (the squeeze sizes for its heavy end)
            m, ms, f, fs = _catalogue(e, _fill(words(n) + re.findall(r"[a-z]+", str(n).lower()), {}), cfg)
            return Physics(round(m, 4), round(ms, 4), round(f, 3), round(fs, 3), "catalogue", why)
    return _vlm(about, shape, dims, cfg) or default_physics(shape, dims, cfg)


# --- the typical tier (configs/library/objects/typical.yaml) ---------------------------------------------
TYPICAL_FILE = PHYSICS_DIR / "typical.yaml"
VOLUME_TOL = 0.05  # a stated volume matches an entry's within this share


@lru_cache(maxsize=4)
def _typical_table(path: str) -> Dict[str, Dict[str, Any]]:
    import yaml

    try:
        raw = (yaml.safe_load(Path(path).read_text()) or {}).get("items") or {}
    except Exception:  # noqa: BLE001 -- no table: no typical tier
        return {}
    out = {}
    for k, e in raw.items():
        e = dict(e or {})
        if not e.get("source") or not e.get("mass_kg"):
            continue  # an entry without its source isn't used
        e["_words"] = [tuple(words(w)) for w in e.get("names", [k]) if words(w)]
        out[k] = e
    return out


def typical_table(path: Optional[str | Path] = None) -> Dict[str, Dict[str, Any]]:
    """The typical table: `path`, else $ROPLAY_TYPICAL_FILE, else typical.yaml in the object library the
    other tiers read (ROPLAY_ITEM_PHYSICS: a what-if copy brings its own; an old-style file or none: no table)."""
    if path is None:
        path = os.environ.get("ROPLAY_TYPICAL_FILE")
    if path is None:
        lib = Path(os.environ.get("ROPLAY_ITEM_PHYSICS") or PHYSICS_DIR)
        path = lib / "typical.yaml" if lib.is_dir() else lib.parent / "__no_typical__.yaml"
    return _typical_table(str(path))


_VOL = re.compile(r"(\d+(?:[.,]\d+)?)\s*(ml|millilit(?:er|re)s?|cl|l|lit(?:er|re)s?|fl\.?\s*oz|oz|ounces?)\b")


def stated_volume_ml(name: str) -> Optional[float]:
    """A volume said in a name ("330 ml can", "a 12 oz can", "1.5 l bottle"), in ml; None if none."""
    m = _VOL.search(str(name or "").lower())
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    u = m.group(2)
    f = 1.0 if u.startswith("m") else 10.0 if u == "cl" else 1000.0 if u.startswith("l") else 29.5735
    return v * f


def _phrase_len(entry: Dict[str, Any], ws: Sequence[str]) -> int:
    return max((len(p) for p in entry["_words"] if any(tuple(ws[i:i + len(p)]) == p for i in range(len(ws)))),
               default=0)


def _typical_dims(e: Dict[str, Any]) -> Tuple[str, List[float]]:
    if e.get("shape") == "sphere":
        r = float(e["dims"][0])
        return "cylinder", [r, 2 * r]
    return str(e.get("shape", "box")), [float(x) for x in e.get("dims") or []]


def _typical(name: str, shape: str, dims: Sequence[float], about: Dict[str, Any], cfg: Dict,
             cat_hit) -> Optional[Physics]:
    """The typical tier for one name, or None. Answers only when at least as specific as the catalogue's
    match `cat_hit`: it matched on a volume the name states, or its phrase is longer than the catalogue's,
    or as long while the catalogue's band is only an estimate and the seen size fits this form."""
    table = typical_table()
    if not table:
        return None
    ws = words(name)
    if not ws:
        return None
    vol = stated_volume_ml(name)
    best = None
    for k, e in table.items():
        n = _phrase_len(e, ws)
        if not n:
            continue
        ev = e.get("volume_ml")
        if vol is not None and ev is not None and abs(vol - float(ev)) > VOLUME_TOL * float(ev):
            continue  # said another volume
        sh, nd = _typical_dims(e)
        fit = size_misfit(shape, dims, {"shape": sh, "dims": nd}) if nd and dims else None
        if fit is not None and fit > float(e.get("size_tol", 1.3)):
            continue
        by_vol = vol is not None and ev is not None
        if ev is not None and not by_vol and fit is None:
            continue  # a volume-specific form needs a size or a stated volume to pick it
        key = (by_vol, n, -(fit if fit is not None else 1.3))
        if best is None or key > best[0]:
            best = (key, k, e, fit, by_vol, n)
    if best is None:
        return None
    _, k, e, fit, by_vol, n = best
    if cat_hit is not None and not by_vol:
        ce = cat_hit[1]
        cn = _phrase_len(ce, ws)
        estimate_only = ce.get("mass_provenance", "estimate") == "estimate"
        if not (n > cn or (n >= cn and estimate_only and fit is not None)):
            return None  # the catalogue's match is as specific and sourced: it answers, as before
    mk = e["mass_kg"]
    rel = float(e.get("rel_std", 0.05))
    fill = _fill(ws + re.findall(r"[a-z]+", str(name).lower()), {})  # the words only, as the catalogue (12-15)
    if "states" in mk:
        stt = mk["states"]
        if fill in stt:
            mass = float(stt[fill])
            std = rel * mass
        else:  # can't tell full from empty: the whole span, as the catalogue does
            lo, hi = min(stt.values()), max(stt.values())
            mass, std = (lo + hi) / 2, (hi - lo) / 4
    elif "range" in mk:
        lo, hi = (float(x) for x in mk["range"])
        mass, std = (lo + hi) / 2, max((hi - lo) / 4, rel * (lo + hi) / 2 * 0.5)
    else:
        mass = float(mk["value"])
        std = float(mk["std"]) if mk.get("std") is not None else rel * mass
    if e.get("friction") is not None:
        fr, fs, fsrc = float(e["friction"]), float(cfg["catalogue"].get("friction_std", 0.08)), "typical"
    elif cat_hit is not None:
        fr, fs, fsrc = float(cat_hit[1].get("friction", cfg["default"]["friction"])), \
            float(cfg["catalogue"].get("friction_std", 0.08)), "catalogue"
    else:
        fr, fs, fsrc = float(cfg["default"]["friction"]), float(cfg["default"]["friction_std"]), "default"
    why = f"{k} via {name!r}" + (f" ({fill})" if fill else "") + (f", size {fit:.2f}x" if fit is not None else "")
    return Physics(round(mass, 4), round(std, 4), round(fr, 3), round(fs, 3), "typical", why,
                   provenance={"mass": "typical", "friction": fsrc, "source": e["source"]})


SQ_YAW = 0.15  # rad: a superquadric's yaw spread (a rounded footprint pins the yaw less than a box's corners)

# The position spread (1 sigma, m) of a clean fit, by fitted shape: MEASURED on the 12-11 printed mat
# (docs/research/capture_1211.md section 5, P1): the straight-ahead centre errors against the mat's crosses
# (each to ~1 mm), before any offset, p90 / 2.15 (a round 2-D error), rounded up. cylinder p90 14.3 mm (n 81),
# box 8.7 (n 70), superquadric 6.0 (n 12: too few, as a box), points 24.4 (n 29). Upper bounds: the hand-placed
# crosses' own few mm are in them. Replaces 12-03's 8 mm floor + 2 x fit rms (the rms didn't track the error:
# points have rms 0 and the largest error; the can's 3 mm rms sat on a 9 mm bias). Re-measure after a calibration
# change: scripts/stage_sweep.py eyes + scripts/eyes_vs_mat_key.py.
POS_STD = {"cylinder": 0.007, "box": 0.005, "superquadric": 0.005, "points": 0.012}
# The WIDTH spread (1 sigma, m; the full width, both faces) of a clean fit, by shape, from the same capture's sizes
# (section 2, "Size and shape"): cylinders read 0..+9 mm wide (can +4, flashlight +8, balls 0 / +7.5: rms ~5);
# boxes -7..+2 (sock, lying flashlight, near cube +1.3 mean: rms ~4); a superquadric as a cylinder (the yellow
# ball); a points blob 10 (the cup's footprint between its base and lip, the screw +-4). fingers.width_spread.
WIDTH_STD = {"cylinder": 0.005, "box": 0.004, "superquadric": 0.005, "points": 0.010}
OCCLUDED_XY = 0.015  # m: partly hidden behind another item (not measured on the mat: 12-03's value kept)
FLAT_XY = 0.010  # m: flat, no depth of its own (12-03's value kept)
OUTSIDE_CALIB_XY = 0.005  # m: a look from a head / torso pose outside the head calibration's fitted ranges
#                           (scene.look_health calib_outside): 12-11's side looks at head yaw +-0.6 had p90
#                           22.2 mm vs 11.7 straight ahead (a mount error that turns with the head, P4)


def _shape_key(shape: str) -> str:
    return shape if shape in POS_STD else "box"


def pose_std(shape: str, fit_rms: float = 0.0, occluded: bool = False, flat: bool = False,
             outside_calib: bool = False) -> List[float]:
    """[xy m, yaw rad] 1-sigma for a seen item: the measured spread of a clean fit of this shape (POS_STD), plus
    OCCLUDED_XY when partly hidden, FLAT_XY when it has no depth of its own, OUTSIDE_CALIB_XY when the look came
    from a camera pose the head calibration never saw. A cylinder's yaw doesn't matter (0); a superquadric's is
    between a box's and a blob's. fit_rms is accepted and not used (12-11: it didn't track the measured error)."""
    xy = POS_STD[_shape_key(shape)] + (OCCLUDED_XY if occluded else 0.0) + (FLAT_XY if flat else 0.0) \
        + (OUTSIDE_CALIB_XY if outside_calib else 0.0)
    yaw = 0.0 if shape == "cylinder" else (0.3 if shape == "points" else (SQ_YAW if shape == "superquadric" else 0.08))
    return [round(min(xy, 0.05), 4), yaw]


def width_std(shape: str, xy: float) -> float:
    """The item's width spread (1 sigma, m) given its position spread `xy` (pose_std's first number): the shape's
    measured width spread (WIDTH_STD) plus whatever the position spread carries over the shape's clean fit
    (occlusion, flat, an uncalibrated pose: these blur the faces too, so counted in full: the larger spread is the
    stall gate's safe side)."""
    k = _shape_key(shape)
    return WIDTH_STD[k] + max(0.0, float(xy) - POS_STD[k])


def named_as(it, phrase: str):
    """`it` (a TabletopMeas item from a look that named something else) as a look named for `phrase` hands it over:
    the same names the eyes give the item the person named (objects.to_tabletop: its label, the person's words, the
    VLM's name) through the same tiers and item memory. Its VLM description isn't kept in a look, so a tier that reads
    it (a VLM guess) can come out otherwise -- then a plan made on it is "weighed differently" and not used. For the
    next-ahead rehearsal (cycle-time cut P3, 12-21: roplay.voice.table_live `_next_ahead_start`)."""
    from roplay.storage.item_memory import ItemMemory, signature

    label = "" if it.kind == "thing" else it.kind
    others = [a for a in (it.aka or []) if a not in (label, phrase)]
    names = [label, phrase, others[0] if others else ""]
    shape = "cylinder" if it.shape == "cylinder" else "box"
    ph = item_physics(names, {}, shape, list(it.dims), memory=ItemMemory.default(),
                      sig=signature(shape, list(it.dims), it.rgba))
    return it.model_copy(update=dict(mass=ph.mass, friction=ph.friction, mass_std=ph.mass_std,
                                     friction_std=ph.friction_std, physics_source=ph.source, physics_note=ph.note,
                                     aka=[n for n in dict.fromkeys(names) if n and n != "thing"] or None,
                                     memory_id=ph.memory_id))
