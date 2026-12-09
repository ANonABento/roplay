"""The library's read model: items, skills and actions as the console's library browser shows them.

Read-only. It asks each source through that source's own loader and turns every entry into one card:

    {"id", "title", "subtitle", "tags": [...], "shape": <shape block> | None, "mem": <item memory summary> | None,
     "blocks": [<display blocks>], "refs": [{"collection", "id"}]}

    from roplay.library import view
    view.library(data="/data/roplay")   # {"sections": [{"id", "title", "collections": [{"id", "title", "source",
                                        #    "note", "cards": [...], "error": None | str}]}]}

SECTIONS is the whole layout: a section is a list of collections and a collection is a loader. A new source
is one more Collection row; a new entry on disk (a category, a mesh item, a manifest, an action) is a new
card with no change here. A loader that fails gives its collection an `error` and leaves the others alone.

What "actions" means here: the repo has three things by that name and all three are shown, each as its own
collection -- the action library (configs/library/actions, the described actions with implementations and
measured rates), the decider's tools (roplay/orchestrator/tools.py TOOLS, what the LLM can call) and the
video verbs (roplay/vid2sim/tasks.py ACTIONS, the words a take's steps use). The cards say which is which.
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


# --- skills -------------------------------------------------------------------------------------------------
def skill_manifests(ctx: Ctx) -> List[Card]:
    from roplay.skills.registry import SkillRegistry

    reg = SkillRegistry.load()
    out = []
    for n in reg.names():
        m = reg.manifest(n)
        refs = [ref("actions", m.action)] if m.action else []
        verified = [{"embodiment": e, "real_ok": v.real_ok, "twin_eval": len(v.twin_eval), "real": len(v.real),
                     "note": v.note} for e, v in m.verified_embodiments.items()]
        bl = [blocks.kv("skill", [("summary", m.summary), ("kind", m.kind), ("entry", m.entry), ("version", m.version),
                                  ("weights", m.weights), ("safety", f"{m.safety.mode}: {', '.join(m.safety.guards)}"),
                                  ("args", [f"{a.name} ({a.kind})" for a in m.args])]),
              blocks.table("verified embodiments", verified),
              *blocks.from_json(_dump(m.needs), "needs"), *blocks.from_json(_dump(m.commands), "commands"),
              *blocks.from_json(_dump(m.provenance), "provenance")]
        if m.policy is not None:
            bl += blocks.from_json(_dump(m.policy), "policy")
        real = any(v.real_ok for v in m.verified_embodiments.values())
        out.append(card(n, subtitle=m.summary, tags=[m.kind, m.safety.mode, "real ok" if real else "twin only",
                                                     f"job {m.provenance.job}"], blocks_=bl, refs=refs))
    return out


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


# --- actions ------------------------------------------------------------------------------------------------
def action_library(ctx: Ctx) -> List[Card]:
    from roplay.library import load_actions

    out = []
    for k, a in load_actions().items():
        impls = [{"impl": i.key, "pre_check": i.pre_check, "code": i.code, "skill_packages": i.skill_packages,
                  "twin_eval": [_rate(r) for r in i.twin_eval], "real": [_rate(r) for r in i.real], "note": i.note}
                 for i in a.implementations]
        bl = [blocks.kv("action", [("summary", a.summary), ("decider tool", a.tool),
                                   ("safety", f"{a.safety.mode}: {', '.join(a.safety.guards)}"),
                                   ("preconditions", a.preconditions), ("postconditions", a.postconditions),
                                   ("note", a.note)]),
              *blocks.from_json(a.inputs, "inputs"), *blocks.from_json(a.outputs, "outputs"),
              *blocks.from_json(a.success_check, "success check"),
              blocks.table("implementations", impls),
              blocks.table("grasp rules", [_dump(g) for g in a.grasp_rules])]
        refs = [ref("guards", g) for g in a.safety.guards]
        refs += [ref("decider_tools", a.tool)] if a.tool else []
        refs += [ref("skill_packages", s) for i in a.implementations for s in i.skill_packages]
        out.append(card(k, subtitle=a.summary, blocks_=[b for b in bl if b.get("rows") or b.get("data")], refs=refs,
                        tags=[a.safety.mode, f"{len(a.implementations)} implementations"]))
    return out


def _rate(r: Any) -> str:
    n = f"{r.successes}/{r.n}" if r.n is not None else "not measured"
    return " ".join(x for x in (n, f"({r.scope})" if r.scope else "", f"@{r.version}" if r.version else "") if x)


def guards(ctx: Ctx) -> List[Card]:
    from roplay.library import load_guards

    return [card(k, subtitle=g.summary, tags=g.modes, blocks_=blocks.from_json(_dump(g), "guard"))
            for k, g in load_guards().items()]


def decider_tools(ctx: Ctx) -> List[Card]:
    from roplay.library import load_actions
    from roplay.orchestrator.tools import TOOLS

    by_tool = {a.tool: k for k, a in load_actions().items() if a.tool}
    return [card(t.name, subtitle=t.desc, tags=[f"{a.name}: {a.kind}" for a in t.args],
                 blocks_=[blocks.table("arguments", [{"name": a.name, "kind": a.kind, "desc": a.desc} for a in t.args])]
                 if t.args else [], refs=[ref("actions", by_tool[t.name])] if t.name in by_tool else [])
            for t in TOOLS]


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
    Section("skills", "Skills", (
        Collection("skill_manifests", "Registered skills", "configs/skill_manifests/*.yaml",
                   "Skills the registry offers the decider as tools (roplay/skills/registry.py).", skill_manifests),
        Collection("skill_packages", "Skill packages", "configs/skills/*.json",
                   "SkillPackages the planner's implementations use (hand-written until Vid2Sim delivers).",
                   skill_packages),
        Collection("skill_drafts", "Skill drafts", "configs/skill_drafts/**/*.json",
                   "Vid2Sim's drafts from video: not registered, not used by a run.", skill_drafts),
    )),
    Section("actions", "Actions", (
        Collection("actions", "Action library", rel(ACTIONS_DIR) + "/*.yaml",
                   "What the robot does: inputs, conditions, safety mode, implementations and measured rates.",
                   action_library),
        Collection("decider_tools", "Decider tools", "roplay/orchestrator/tools.py TOOLS",
                   "What the LLM decider can call.", decider_tools),
        Collection("video_verbs", "Video verbs", "roplay/vid2sim/tasks.py ACTIONS",
                   "The words a filmed take's steps use (Vid2Sim; the factory's evidence stage counts them).",
                   video_verbs),
        Collection("guards", "Safety guards", rel(ACTIONS_DIR / "_guards.yaml"),
                   "The checks an action's safety mode names.", guards),
    )),
)


def collection(c: Collection, ctx: Ctx) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": c.id, "title": c.title, "source": c.source, "note": c.note, "cards": [], "error": None}
    try:
        out["cards"] = c.load(ctx)
    except Exception as e:  # noqa: BLE001 -- one source that will not load must not blank the page
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def library(data: Optional[str | Path] = None) -> Dict[str, Any]:
    ctx = Ctx(Path(data).expanduser() if data else None)
    return {"sections": [{"id": s.id, "title": s.title, "collections": [collection(c, ctx) for c in s.collections]}
                         for s in SECTIONS]}
