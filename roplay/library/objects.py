"""The console's Objects page: every item the robot knows of once, whatever file says something about it.

Five sources say what there is; each entry lists which of them it came from:

    categories     configs/library/objects/categories.yaml (what a thing is: names, a shape, physics bands)
    standard forms configs/library/objects/typical.yaml (one standard form each, a cited number)
    meshes         configs/items/<item>/ (item.yaml + parts/*.obj: the twin's real shape, convex parts)
    twin kinds     roplay/sim/tabletop.py KINDS (the shapes the tabletop twin puts on a table)
    memory         <console data>/items/memory.jsonl (what the robot weighed and how its grasps went)

Merged by what the files themselves say: a category names its mesh (`geometry.mesh`) and its twin kinds (a kind
whose name is one of the category's names); a standard form joins the category of the same key. Everything else is
its own entry. `chips` says how the twin has it: "mesh" (configs/items has its shape, or it is built from its
description) or "stand-in" (a box, cylinder or sphere of its size; neither when no size is known), and "remembered"
(the robot has handled it). Materials are a property (the
remembered material word, looked up in materials.yaml), not a list. Grip notes: the action library's grasp rules for
the item's category. Read-only.

    from roplay.library import objects
    objects.objects(data="/data/roplay")   # {"objects": [...], "chips": {...}}
    objects.mesh_file("soda_can_355", "parts/body.obj")   # a mesh part's path, or ObjectNotFound
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from roplay.library import OBJECTS_DIR
from roplay.library.view import MEMORY_FILE, _band, rel

MESH, STAND_IN, REMEMBERED = "mesh", "stand-in", "remembered"
CHIPS = {MESH: "the twin has its shape (configs/items: convex parts)",
         STAND_IN: "drawn and simulated as a box, cylinder or sphere of its size",
         REMEMBERED: "the robot has handled it (item memory)"}
MESH_SUFFIXES = (".obj", ".stl")  # what /library/mesh serves
PICK = "pick"  # the action whose grasp rules are the grip notes


class ObjectNotFound(KeyError):
    pass


def size_of(primitive: Optional[str], dims: Optional[List[float]]) -> Optional[List[float]]:
    """A shape's bounding box (full x, y, z, m): cylinder [r, h], sphere [r], box [x, y, z]."""
    if not dims:
        return None
    if primitive == "cylinder" and len(dims) >= 2:
        return [2 * dims[0], 2 * dims[0], dims[1]]
    if primitive == "sphere":
        return [2 * dims[0]] * 3
    return list(dims[:3]) if len(dims) >= 3 else None


def _entry(key: str, name: str, names: List[str]) -> Dict[str, Any]:
    return {"id": key, "name": name, "names": names, "sources": [], "mesh": None, "built": None, "shape": None,
            "size_m": None, "mass": "", "friction": "", "material": None, "facts": [], "grip": [], "memory": None,
            "chips": []}


def _shape(e: Dict[str, Any], primitive: Optional[str], dims: Optional[List[float]]) -> None:
    """The entry's stand-in shape and size, from the first source that has one (sources are read best first)."""
    if e["shape"] is None and primitive and dims:
        e["shape"] = {"primitive": primitive, "dims": [float(x) for x in dims]}
        e["size_m"] = e["size_m"] or size_of(primitive, dims)


def mesh_parts(item: str) -> List[str]:
    """The served files of a mesh item: its convex parts (parts/*.obj), as paths in its folder."""
    from roplay.sim.mesh_items import ITEMS_DIR

    d = ITEMS_DIR / item
    return [p.relative_to(d).as_posix() for p in sorted((d / "parts").glob("*")) if p.suffix in MESH_SUFFIXES]


def mesh_file(item: str, path: str) -> Path:
    """A mesh item's part file (for the page's 3-D view): only under configs/items/<item>/, only a mesh file."""
    from roplay.sim.mesh_items import ITEMS_DIR

    root = (ITEMS_DIR / item).resolve()
    p = (root / path).resolve()
    if root.parent != ITEMS_DIR.resolve() or root not in p.parents or p.suffix not in MESH_SUFFIXES or not p.is_file():
        raise ObjectNotFound(f"no mesh file {item}/{path}")
    return p


def _mesh(e: Dict[str, Any], item: str) -> None:
    from roplay.sim.mesh_items import ITEMS_DIR

    p = ITEMS_DIR / item / "item.yaml"
    info = yaml.safe_load(p.read_text()) or {}
    e["sources"].append({"kind": MESH, "id": item, "file": rel(p)})
    size = [float(x) for x in info.get("size_m") or []] or None
    e["size_m"] = size or e["size_m"]
    parts = mesh_parts(item)
    if info.get("articulated"):  # no mesh file: its closed box, the size the twin builds it at
        e["built"] = f"built in the twin from its description ({info['articulated']}: roplay/sim/articulated.py)"
        e["shape"] = {"primitive": "box", "dims": size} if size else e["shape"]
    elif parts:
        e["mesh"] = {"item": item, "parts": parts, "frame": info.get("frame") or ""}
    e["facts"] += [("mesh", f"{item}: {len(parts)} parts" if parts else item), ("mesh source", info.get("source") or ""),
                   ("licence", info.get("licence") or "")]
    if info.get("mass_kg") is not None:
        e["facts"].append(("mass in the twin", f"{float(info['mass_kg']):g} kg"))


def objects(data: Optional[str | Path] = None) -> Dict[str, Any]:
    """Every object once (module doc), by name."""
    from roplay.library import load_actions, load_objects
    from roplay.perception.eyes.physics import TYPICAL_FILE
    from roplay.sim.mesh_items import ITEMS_DIR
    from roplay.sim.tabletop import KINDS

    lib = load_objects()
    out: Dict[str, Dict[str, Any]] = {}
    kind_of: Dict[str, str] = {}  # twin kind -> the entry it joins
    mesh_of: Dict[str, str] = {}  # mesh item -> the entry it joins
    cat_file = rel(OBJECTS_DIR / "categories.yaml")
    for k, c in lib.categories.items():
        e = out[k] = _entry(k, k.replace("_", " "), list(c.names))
        e["sources"].append({"kind": "category", "id": k, "file": cat_file})
        e["mass"], e["friction"] = _band(c.mass_kg, "kg"), _band(c.friction)
        e["facts"] += [("rigidity", f"{c.rigidity.value} ({c.rigidity.provenance})"),
                       ("contents", f"{c.contents.value} ({c.contents.provenance})"),
                       ("states", ", ".join(f"{s}: {_band(v.mass_kg, 'kg')}" for s, v in c.states.items())),
                       ("parts to hold", ", ".join(c.affordances)), ("note", c.note or "")]
        if c.geometry.mesh:
            mesh_of[Path(c.geometry.mesh).name] = k
        for n in c.names:
            if n in KINDS and n not in kind_of:
                kind_of[n] = k
        _shape(e, c.geometry.primitive, c.geometry.nominal_dims)
    for item in sorted(p.parent.name for p in ITEMS_DIR.glob("*/item.yaml")):
        key = mesh_of.get(item) or item
        e = out.setdefault(key, _entry(key, item.replace("_", " "), []))
        _mesh(e, item)
    typical = (yaml.safe_load(TYPICAL_FILE.read_text()) or {}).get("items") or {}
    for k, t in typical.items():
        e = out.setdefault(k, _entry(k, k.replace("_", " "), list(t.get("names") or [])))
        e["sources"].append({"kind": "standard form", "id": k, "file": rel(TYPICAL_FILE)})
        e["names"] = list(dict.fromkeys([*e["names"], *(t.get("names") or [])]))
        _shape(e, t.get("shape"), t.get("dims"))
        mass = t.get("mass_kg") or {}
        e["facts"].append(("standard form", f"{t.get('source', '')}"))
        if not e["mass"] and mass:
            e["mass"] = (f"{mass['value']:g} kg" if "value" in mass else f"{mass['range'][0]:g}-{mass['range'][1]:g} kg"
                         if "range" in mass else ", ".join(f"{s} {v:g} kg" for s, v in (mass.get("states") or {}).items()))
            e["mass"] += " (standard form)"
        if not e["friction"] and t.get("friction") is not None:
            e["friction"] = f"{float(t['friction']):g} (standard form)"
    for n, (shape, dims, mass) in KINDS.items():
        key = kind_of.get(n) or n.replace(" ", "_")
        e = out.setdefault(key, _entry(key, n, [n]))
        e["sources"].append({"kind": "twin kind", "id": n, "file": "roplay/sim/tabletop.py KINDS"})
        _shape(e, shape, list(dims))
        e["facts"].append(("twin kind", f"{n}: {shape} {' x '.join(f'{d * 1000:.0f}' for d in dims)} mm, {mass:g} kg"))
    _memory(out, data, lib)
    acts = load_actions()
    rules = acts[PICK].grasp_rules if PICK in acts else []
    for e in out.values():
        cats = {s["id"] for s in e["sources"] if s["kind"] == "category"}
        e["grip"] = [f"{g.rule} ({g.provenance}; {g.gripper_profile})" for g in rules if cats & set(g.categories)]
        twin = [MESH] if e["mesh"] or e["built"] else [STAND_IN] if e["shape"] else []  # (no size: no shape at all)
        e["chips"] = twin + ([REMEMBERED] if e["memory"] else [])
        e["facts"] = [[k, v] for k, v in e["facts"] if v not in (None, "")]
    return {"objects": sorted(out.values(), key=lambda e: e["name"]), "chips": CHIPS}


def _memory(out: Dict[str, Dict[str, Any]], data: Optional[str | Path], lib) -> None:
    """Remembered items (the robot's own measurements) as entries of their own, with their material looked up."""
    from roplay.storage.item_memory import ItemMemory

    p = Path(data).expanduser().joinpath(*MEMORY_FILE) if data else None
    if p is None or not p.is_file():
        return
    for rec in ItemMemory(p).items.values():
        s = rec.summary()
        key = f"memory:{s['id']}"
        e = out[key] = _entry(key, s["name"], list(s["names"]))
        e["sources"].append({"kind": REMEMBERED, "id": s["id"], "file": "$ROPLAY_DATA/" + "/".join(MEMORY_FILE)})
        e["memory"] = s
        if s.get("mass_kg") is not None:
            e["mass"] = f"{s['mass_kg'] * 1000:.0f} ± {(s.get('mass_std_kg') or 0) * 1000:.0f} g (weighed {s['weighed_n']}x)"
        if s.get("size_m"):
            e["size_m"] = [float(x) for x in s["size_m"]]
            _shape(e, "box", e["size_m"])
        word = (s.get("material") or "").lower()
        mat = next(((k, m) for k, m in lib.materials.items() if word and (word == k or word in m.words)), None)
        if mat:
            e["material"] = {"name": mat[0], "friction": _band(mat[1].friction), "density": _band(mat[1].density_kg_m3, "kg/m3")}
            e["friction"] = e["friction"] or e["material"]["friction"]
        elif word:
            e["material"] = {"name": word, "friction": "", "density": ""}
        like = [k for k, c in lib.categories.items() if set(s["names"]) & set(c.names)]
        e["facts"] += [("named like", ", ".join(like)),
                       ("grasps", f"{s['held']} held of {s['grasps']} ({s['slipped']} slipped, {s['missed']} missed)"),
                       ("last seen", str(s.get("last_seen") or ""))]
