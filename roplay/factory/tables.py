"""The kinds of table a factory job is built, taught and gated on, and the one way every stage builds them.

A table kind is data (`TABLE_KINDS`): how the robot stands at it (start joints, the arms it uses), how a seed's
table is generated, whether the table draws its items from the task's kinds or has a draw of its own (and from which
kinds), and whether the planner route's gate runs it (`gated`) and asks its success bar on it (`required`). The
stages name a kind in their options and never branch on one; a new kind is a new entry here.

    demo        the measured real table and bin, the real crouch, the right arm; its own draw of 3-6 items (a task
                picks its kinds among them, the rest is clutter)
    stationary  the demo recipe varied, for a skill that stands still: the real crouch, the table where the twin's
                coverage ranges put it, the bin on the table clear of the parked arms, the task's kinds in the work
                area clear of the parked arm (roplay.sim.grasp_bench.stationary_table)
    random      random_tabletop: the twin's upright ready pose, the bin anywhere (also on the floor). It tests the
                planner's limits and its own layout more than a skill (docs/research/skill_factory_runner.md, "Reach
                refusals"); unchanged, for whoever uses it

demo and stationary are `required`: the planner route's gate asks its success bar on both (a robot that stands still
is expected to do the task there). random is reported only. A required kind that can never show a job's items (demo,
for a body the sim build measured: `shown_kinds`) does not decide that job's gate, and the gate says so.

**Measured kinds.** A job's sim build may have made bodies for items the twin has no kind for
(`roplay.factory.sim_build`: scene.json `measured_kinds`). They exist in the twin's kinds only inside
`with scene_kinds(recipe):`, so every stage that builds a table of the job does it through `job_tables(job)`:

    with job_tables(job) as tables_for:          # the job's measured kinds are in the twin's kinds in here
        meas, start, arms = tables_for(seed, "stationary", kinds)

A process that only has the recipe (a gate's case worker) uses `scene_kinds(recipe)` itself.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

Joints = Optional[Dict[str, float]]
Arms = Optional[List[str]]


@dataclass(frozen=True)
class TableKind:
    name: str
    summary: str
    stance: Callable[[], Tuple[Joints, Arms]]  # (start joints, arms) the robot has at such a table
    build: Callable[[int, Joints, Optional[List[str]]], Any]  # (seed, start joints, the task's kinds) -> TabletopMeas
    # True: every seed's items are drawn from the task's kinds, so a measured kind appears on it. False: the table
    # has a draw of its own; the task's items are those of its kinds, the rest is clutter
    draws_task_kinds: bool
    gated: bool = True  # the planner route's gate runs it unless the job says otherwise (`gate.tables`)
    # the planner route's gate asks its success bar on it unless the job says otherwise (`gate.required`): a kind
    # a robot that stands still is expected to do the task on. False: its numbers are reported, they do not decide
    required: bool = True
    # for a kind with a draw of its own: the item kinds that draw is made from (so "can a table of this kind ever
    # show kind X" is answered from data, `shown_kinds`). None on a kind that draws the task's kinds
    own_kinds: Optional[Callable[[], List[str]]] = None

    def __post_init__(self) -> None:
        if self.draws_task_kinds == (self.own_kinds is not None):
            raise ValueError(f"table kind {self.name!r}: a kind either draws the task's kinds or names its own "
                             f"(own_kinds), not both and not neither")
        if self.required and not self.gated:
            raise ValueError(f"table kind {self.name!r}: a required kind is always run by the gate (gated)")


def _crouch() -> Tuple[Joints, Arms]:
    """The real crouch (the 11-30 snapshot) and the right arm, as roplay.sim.grasp_bench.run_table stands the G2 at
    the demo table."""
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

    return _snapshot_joints(SNAPSHOT), ["right"]


def _ready() -> Tuple[Joints, Arms]:
    """The twin's own ready pose, every arm (a random table)."""
    return None, None


def _demo(seed: int, start: Joints, kinds: Optional[List[str]]):
    from roplay.sim.grasp_bench import demo_table

    return demo_table(seed, start)


def _stationary(seed: int, start: Joints, kinds: Optional[List[str]]):
    from roplay.sim.grasp_bench import stationary_table

    return stationary_table(seed, start, kinds)


def _random(seed: int, start: Joints, kinds: Optional[List[str]]):
    from roplay.sim.tabletop import random_tabletop

    return random_tabletop(seed, kinds=kinds)


def _twin_kinds() -> List[str]:
    """The twin's own item kinds: what demo_table draws from, whatever a job has measured."""
    from roplay.sim.tabletop import builtin_kinds

    return builtin_kinds()


TABLE_KINDS: Dict[str, TableKind] = {k.name: k for k in (
    TableKind("demo", "the real table and bin, the real crouch, a fixed draw of items", _crouch, _demo,
              draws_task_kinds=False, own_kinds=_twin_kinds),
    TableKind("stationary", "the demo recipe varied over the twin's coverage ranges, the task's kinds in reach of a "
                            "robot that stands still", _crouch, _stationary, draws_task_kinds=True),
    TableKind("random", "random_tabletop: ready pose, the bin anywhere, also on the floor", _ready, _random,
              draws_task_kinds=True, gated=False, required=False),
)}
DEFAULT_TABLES = "demo"  # a job's scene unless its sim build says otherwise
# the kind a job gets when its scene needs a table that draws the task's kinds (a measured body) and the one asked
# for has a draw of its own
DRAWN_TABLES = "stationary"


def table_kind(name: str) -> TableKind:
    if name not in TABLE_KINDS:
        raise ValueError(f"tables {name!r}: {' | '.join(TABLE_KINDS)}")
    return TABLE_KINDS[name]


def gated_tables() -> List[str]:
    return [k.name for k in TABLE_KINDS.values() if k.gated]


def required_tables() -> List[str]:
    """The kinds the planner route's gate asks its success bar on by default (`TableKind.required`)."""
    return [k.name for k in TABLE_KINDS.values() if k.required]


def shown_kinds(tables: str, kinds: Sequence[str]) -> List[str]:
    """Those of the item `kinds` a table of this kind can ever show: all of them on a kind that draws the task's
    kinds, only the ones in its own draw otherwise (a measured body is never on a demo table)."""
    k = table_kind(tables)
    if k.draws_task_kinds:
        return list(kinds)
    own = set(k.own_kinds())
    return [x for x in kinds if x in own]


def stance_for(tables: str = DEFAULT_TABLES) -> Tuple[Joints, Arms]:
    """(start_joints, arms) the robot has at a kind of table."""
    return table_kind(tables).stance()


def tables_for(seed: int, tables: str = DEFAULT_TABLES, kinds: Optional[Sequence[str]] = None):
    """(TabletopMeas, start_joints, arms) of a seed's table of a kind. `kinds`: the task's item kinds (a kind that
    draws them takes its items from these; none given: from every twin kind)."""
    k = table_kind(tables)
    start, arms = k.stance()
    return k.build(int(seed), start, list(kinds) if kinds else None), start, arms


def task_items(meas, tables: str, kinds: Optional[Sequence[str]] = None) -> List[str]:
    """The items of a table a task is run on: on a kind with its own draw only those of the task's `kinds` (the
    rest is clutter); on a kind drawn from the task's kinds, all of them."""
    own = not table_kind(tables).draws_task_kinds
    return [i.name for i in meas.items if not (own and kinds) or i.kind in kinds]


# --- measured kinds ------------------------------------------------------------------------------------------
@contextmanager
def scene_kinds(recipe: Optional[Mapping[str, Any]]) -> Iterator[List[str]]:
    """The twin's kinds with a scene recipe's measured kinds added, for the length of the `with` block only (yields
    the names added). They are taken out again so that other jobs in the same process draw their tables from the
    built-in kinds as before. `recipe`: scene.json, or anything with "measured_kinds" ({kind: {"shape", "dims"[, "mesh"]}})."""
    from roplay.sim.tabletop import KIND_MESHES, KINDS, library_physics

    len(KINDS)  # fills the built-in kinds first
    added = []
    for kind, m in ((recipe or {}).get("measured_kinds") or {}).items():
        if not dict.__contains__(KINDS, kind):
            dict.__setitem__(KINDS, kind, (m["shape"], tuple(m["dims"]),
                                           library_physics(kind, m["shape"], list(m["dims"])).mass))
            if m.get("mesh"):  # (a body of convex parts: roplay.factory.assets.body)
                KIND_MESHES[kind] = str(m["mesh"])
            added.append(kind)
    try:
        yield added
    finally:
        for kind in added:
            dict.pop(KINDS, kind, None)
            KIND_MESHES.pop(kind, None)


def job_recipe(job) -> Dict[str, Any]:
    """What a later stage needs of the job's scene recipe: its measured kinds ({} when the sim build made none, was
    a stub, or has not run). Read from the sim build's scene.json, the file that stage hashes."""
    r = job.result("sim_build")
    name = (r.outputs.get("scene") if r is not None else None)
    path = job.stage_dir("sim_build", create=False) / str(name) if name else None
    if path is None or not path.is_file():
        return {"measured_kinds": {}}
    return {"measured_kinds": dict(json.loads(path.read_text()).get("measured_kinds") or {})}


@contextmanager
def job_tables(job):
    """`tables_for`, usable for the job's scene: inside the block the job's measured kinds are twin kinds (module
    doc). The one place a stage gets its table builder from."""
    with scene_kinds(job_recipe(job)):
        yield tables_for


__all__ = ["TABLE_KINDS", "TableKind", "DEFAULT_TABLES", "DRAWN_TABLES", "table_kind", "gated_tables", "required_tables",
           "shown_kinds", "stance_for",
           "tables_for", "task_items", "scene_kinds", "job_recipe", "job_tables"]
