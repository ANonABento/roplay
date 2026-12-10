"""The library's read model: items and the safety guards as cards (the console's Library), and the factory's work in
progress (drafts from video, skill packages, the video verbs: its Jobs page). The skills themselves are one list read
by the skill bench (roplay/factory/bench/entries.py: the registries, the action library, the decider's tools).

Read-only. It asks each source through that source's own loader and turns every entry into one card:

    {"id", "title", "subtitle", "tags": [...], "shape": <shape block> | None, "mem": <item memory summary> | None,
     "blocks": [<display blocks>], "refs": [{"collection", "id"}]}

    from roplay.library import view
    view.library(data="/data/roplay")   # {"sections": [{"id", "title", "collections": [{"id", "title", "source",
                                        #    "note", "cards": [...], "error": None | str}]}]}

    view.wip()                          # {"collections": [...]}: the same collection shape

SECTIONS and WIP are the whole layout: a section is a list of collections and a collection is a loader. A new source
is one more Collection row; a new entry on disk (a category, a mesh item, a draft) is a new card with no change
here. A loader that fails gives its collection an `error` and leaves the others alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from roplay.library import ACTIONS_DIR, OBJECTS_DIR, ROOT
from roplay.viz import blocks

Card = Dict[str, Any]
DRAFTS_DIR = ROOT / "configs" / "skill_drafts"
DRAFT_SKIP_SUFFIX = ".evidence.json"   # a draft's evidence file sits beside it: not a draft itself
MEMORY_FILE = ("items", "memory.jsonl")  # under the console's data folder (roplay/storage/item_memory.py)
G_PER_KG = 1000.0


@dataclass(frozen=True)
class Ctx:
    data: Optional[Path]  # the console's data folder ($ROPLAY_DATA, or a replay's copy); None: no robot data


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def card(id: str, title: Optional[str] = None, subtitle: str = "", tags: Tuple[Any, ...] | List[Any] = (),
         shape: Optional[Dict[str, Any]] = None, mem: Optional[Dict[str, Any]] = None,
         blocks_: Optional[List[Dict[str, Any]]] = None, refs: Optional[List[Dict[str, str]]] = None) -> Card:
    return {"id": id, "title": title or id, "subtitle": subtitle, "tags": [str(t) for t in tags if t not in (None, "")],
            "shape": shape, "mem": mem, "blocks": blocks_ or [], "refs": refs or []}


def ref(collection: str, id: str) -> Dict[str, str]:
    return {"collection": collection, "id": id}


def _band(b: Any, unit: str = "") -> str:
    """A library Band in words: "0.37 kg (bench)" / "0.01-0.4 kg (estimate)"."""
    if b is None:
        return ""
    v = f"{b.value:g}" if b.value is not None else f"{b.range[0]:g}-{b.range[1]:g}"
    std = f" ± {b.std:g}" if b.std is not None else ""
    return f"{v}{std}{' ' + unit if unit else ''} ({b.provenance})"


def _dump(model: Any) -> Dict[str, Any]:
    return model.model_dump(mode="json", exclude_none=True)


# --- items --------------------------------------------------------------------------------------------------
def object_categories(ctx: Ctx) -> List[Card]:
    from roplay.library import load_objects
    from roplay.sim.mesh_items import ITEMS_DIR
    from roplay.sim.tabletop import KINDS

    kinds = list(KINDS.keys())
    out = []
    for k, c in load_objects().categories.items():
        refs = [ref("twin_kinds", n) for n in c.names if n in kinds]
        if c.geometry.mesh and (ITEMS_DIR / c.geometry.mesh).is_dir():
            refs.append(ref("mesh_items", c.geometry.mesh))
        rows = [("mass", _band(c.mass_kg, "kg")), ("friction", _band(c.friction)),
                ("rigidity", f"{c.rigidity.value} ({c.rigidity.provenance})"),
                ("contents", f"{c.contents.value} ({c.contents.provenance})"), ("names", c.names),
                ("affordances", c.affordances), ("note", c.note)]
        bl = [blocks.kv("physics and meaning", rows)]
        if c.states:
            bl.append(blocks.table("states", [{"mass": _band(s.mass_kg, "kg"), "friction": _band(s.friction),
                                               "contents": s.contents, "note": s.note} for s in c.states.values()],
                                   key_column="state", keys=list(c.states)))
        out.append(card(k, subtitle=", ".join(c.names), tags=[c.rigidity.value, c.contents.value, *c.affordances],
                        shape=blocks.shape(c.geometry.primitive, c.geometry.nominal_dims), blocks_=bl, refs=refs))
    return out


def typical_forms(ctx: Ctx) -> List[Card]:
    from roplay.perception.eyes.physics import TYPICAL_FILE

    out = []
    for k, e in ((yaml.safe_load(TYPICAL_FILE.read_text()) or {}).get("items") or {}).items():
        rows = {**e, "mass_kg": blocks.cell(e.get("mass_kg"))}  # {value} | {range} | {states}: one row as written
        out.append(card(k, subtitle=", ".join(e.get("names") or []), tags=[e.get("shape")],
                        shape=blocks.shape(e.get("shape"), e.get("dims")), blocks_=blocks.from_json(rows, "standard form")))
    return out


def materials(ctx: Ctx) -> List[Card]:
    from roplay.library import load_objects

    return [card(k, subtitle=", ".join(m.words), blocks_=[blocks.kv("material", [
        ("friction", _band(m.friction)), ("density", _band(m.density_kg_m3, "kg/m3")), ("words", m.words)])])
        for k, m in load_objects().materials.items()]


def mesh_items(ctx: Ctx) -> List[Card]:
    from roplay.sim.mesh_items import ITEMS_DIR

    out = []
    for p in sorted(ITEMS_DIR.glob("*/item.yaml")):
        info = yaml.safe_load(p.read_text()) or {}
        parts = sorted(x.name for x in (p.parent / "parts").glob("*")) if (p.parent / "parts").is_dir() else []
        bl = blocks.from_json(info, "item.yaml")
        if parts:
            bl.append(blocks.kv("parts", [(str(i), n) for i, n in enumerate(parts)]))
        out.append(card(p.parent.name, subtitle=rel(p.parent), shape=blocks.shape("box", info.get("size_m")), blocks_=bl,
                        tags=["articulated" if info.get("articulated") else "rigid mesh", f"{len(parts)} parts"]))
    return out


def twin_kinds(ctx: Ctx) -> List[Card]:
    from roplay.sim.tabletop import KINDS

    return [card(k, subtitle=f"{shape_}, {mass * G_PER_KG:.0f} g", tags=[shape_], shape=blocks.shape(shape_, dims),
                 blocks_=[blocks.kv("twin kind", [("shape", shape_), ("dims m", list(dims)), ("mass kg", mass)])])
            for k, (shape_, dims, mass) in KINDS.items()]


def item_memory(ctx: Ctx) -> List[Card]:
    from roplay.storage.item_memory import ItemMemory

    if ctx.data is None:
        return []
    p = ctx.data.joinpath(*MEMORY_FILE)
    if not p.is_file():
        return []
    out = []
    for rec in ItemMemory(p).items.values():
        s = rec.summary()
        out.append(card(s["id"], title=s["name"], subtitle=", ".join(s["names"]), mem=s,
                        tags=[s.get("material"), f"{s['grasps']} grasps", f"weighed {s['weighed_n']}x"],
                        blocks_=blocks.from_json(s, "remembered")))
    return out


# --- work in progress (the factory's Jobs page) -----------------------------------------------------------
def skill_packages(ctx: Ctx) -> List[Card]:
    from roplay.skills import load_library

    out = []
    for k, s in load_library().items():
        oa = s.object_abstraction
        ver = [{"embodiment": e, **_dump(v)} for e, v in s.verified_embodiments.items()]
        bl = [blocks.kv("package", [("type", s.skill_type), ("schema", s.schema_version),
                                    ("video", s.source_metadata.video_uri), ("waypoints", len(s.object_trajectory_6dof)),
                                    ("grasps", len(s.grasps)), ("stages", [st.name for st in s.stages]),
                                    ("keypoints", [kp.name for kp in s.keypoints])]),
              blocks.table("verified embodiments", ver)]
        if oa is not None:
            bl += blocks.from_json(_dump(oa), "object")
        out.append(card(k, subtitle=", ".join(oa.semantic_tags) if oa else s.skill_type,
                        tags=[s.skill_type, f"{len(s.verified_embodiments)} embodiments"], blocks_=bl))
    return out


def skill_drafts(ctx: Ctx) -> List[Card]:
    out = []
    for p in sorted(DRAFTS_DIR.rglob("*.json")):
        if p.name.endswith(DRAFT_SKIP_SUFFIX):
            continue
        d = json.loads(p.read_text())
        if not isinstance(d, dict):
            continue
        oa, src = d.get("object_abstraction") or {}, d.get("source_metadata") or {}
        bl = blocks.from_json({k: v for k, v in d.items() if blocks.is_scalar(v)}, "draft")
        bl += blocks.from_json(src, "source") + blocks.from_json(oa, "object")
        out.append(card(p.relative_to(DRAFTS_DIR).with_suffix("").as_posix(), title=str(d.get("skill_id") or p.stem),
                        subtitle=rel(p), tags=[d.get("skill_type"), p.parent.name if p.parent != DRAFTS_DIR else None],
                        blocks_=bl))
    return out


# --- safety -----------------------------------------------------------------------------------------------
def guards(ctx: Ctx) -> List[Card]:
    from roplay.library import load_guards

    return [card(k, subtitle=g.summary, tags=g.modes, blocks_=blocks.from_json(_dump(g), "guard"))
            for k, g in load_guards().items()]


def video_verbs(ctx: Ctx) -> List[Card]:
    from roplay.vid2sim.tasks import ACTIONS, PUTS

    return [card(a, tags=["puts the item down"] if a in PUTS else []) for a in ACTIONS]


# --- the layout ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Collection:
    id: str
    title: str
    source: str  # where the entries live, in words a person can follow to the file
    note: str
    load: Callable[[Ctx], List[Card]]


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    collections: Tuple[Collection, ...]


SECTIONS: Tuple[Section, ...] = (
    Section("items", "Items", (
        Collection("categories", "Object categories", rel(OBJECTS_DIR / "categories.yaml"),
                   "What a thing is: names, a shape template, physics bands with provenance. The eyes' catalogue tier.",
                   object_categories),
        Collection("typical", "Standard forms", rel(OBJECTS_DIR / "typical.yaml"),
                   "One standard form each with a cited number (the eyes' typical tier).", typical_forms),
        Collection("mesh_items", "Mesh items", "configs/items/*/item.yaml",
                   "Items the twin has a mesh for (convex parts). Drawn here as their bounding box.", mesh_items),
        Collection("twin_kinds", "Twin item kinds", "roplay/sim/tabletop.py KINDS",
                   "The kinds the tabletop twin can put on a table (what the factory's sim_build maps items to).",
                   twin_kinds),
        Collection("memory", "Item memory", "$ROPLAY_DATA/" + "/".join(MEMORY_FILE),
                   "Items the robot has handled: weighed mass, grasp outcomes. Empty until the robot has picked.",
                   item_memory),
        Collection("materials", "Materials", rel(OBJECTS_DIR / "materials.yaml"),
                   "Friction and density by material word.", materials),
    )),
    Section("guards", "Guards", (
        Collection("guards", "Safety guards", rel(ACTIONS_DIR / "_guards.yaml"),
                   "The checks a skill's safety mode names.", guards),
    )),
)
# Work in progress, not the library: shown on the factory's Jobs page (GET /factory/wip)
WIP: Tuple[Collection, ...] = (
    Collection("skill_drafts", "Skill drafts", "configs/skill_drafts/**/*.json",
               "Vid2Sim's drafts from video: not registered, not used by a run.", skill_drafts),
    Collection("skill_packages", "Skill packages", "configs/skills/*.json",
               "SkillPackages the planner's implementations use (hand-written until Vid2Sim delivers).", skill_packages),
    Collection("video_verbs", "Video verbs", "roplay/vid2sim/tasks.py ACTIONS",
               "The words a filmed take's steps use (video intake: the factory's evidence stage counts them).",
               video_verbs),
)


def collection(c: Collection, ctx: Ctx) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": c.id, "title": c.title, "source": c.source, "note": c.note, "cards": [], "error": None}
    try:
        out["cards"] = c.load(ctx)
    except Exception as e:  # noqa: BLE001 -- one source that will not load must not blank the page
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def wip(data: Optional[str | Path] = None) -> Dict[str, Any]:
    """The factory's work in progress: drafts from video, skill packages, the video verbs (WIP)."""
    ctx = Ctx(Path(data).expanduser() if data else None)
    return {"collections": [collection(c, ctx) for c in WIP]}


def library(data: Optional[str | Path] = None) -> Dict[str, Any]:
    ctx = Ctx(Path(data).expanduser() if data else None)
    return {"sections": [{"id": s.id, "title": s.title, "collections": [collection(c, ctx) for c in s.collections]}
                         for s in SECTIONS]}
