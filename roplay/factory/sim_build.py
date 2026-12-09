"""The factory's sim-build slot, for real, for tasks the twin's tabletop can already hold.

Turns the task's items and the evidence's targets into a twin scene recipe and checks that the recipe gives
tables that stand:

1. every item of the task spec is mapped to a twin item kind (`roplay.sim.tabletop.KINDS`: exact name, then its
   last word, then `stage_options.sim_build.kinds = {"item words": "kind"}`); items the video showed that are
   not in the spec are listed as extras, never added;
2. where the video put things (the evidence's targets) is mapped to the twin's bin (bin / tub / basket / box /
   container words), since that is the only container the tabletop twin has;
3. `seeds` tables are built and stepped for `settle_s`: every item must exist, stay within `MOVE_M` of where it
   was put, stay upright and stand on the table, and each table must hold at least one item of the task.
   `tables`: "demo" (default: the measured real table and bin with random items; other kinds stay as clutter)
   or "random" (random table, bin and only the task's kinds; the planner teacher is weak there, 0/6 on 12-09).

It writes `scene.json` (the recipe: the tables, the kinds, the checked seeds) and passes both on, so the teacher
stage records picks of the task's items only.

It does NOT make new assets or fit the scene to a real look: an item with no twin kind fails the gate with the
names (make a mesh item with scripts/vid2sim/build_mesh_item.py, or map it by hand in the options), and a
target that is not a container fails it too. Both are the next pieces of this stage, not hidden passes.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from roplay.factory.evidence import noun
from roplay.factory.stage import Stage, StageResult

MOVE_M = 0.01          # an item further than this from where it was put after settling: the scene does not stand
TILT_DEG = 10.0
CONTAINER_WORDS = ("bin", "tub", "basket", "box", "container", "bucket", "crate", "tray")


def kind_of(item: str, kinds: List[str], table: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The twin kind for an item in words, or None: the options' table, the exact kind, then the last word."""
    name = " ".join(item.lower().replace("_", " ").replace("-", " ").split())
    for k, v in (table or {}).items():
        if " ".join(k.lower().split()) == name and v in kinds:
            return v
    if name in kinds:
        return name
    n = noun(name)
    hits = [k for k in kinds if noun(k) == n or k == n]
    if len(hits) == 1:
        return hits[0]
    first = [k for k in kinds if k.split()[0] == n]  # "sock" -> "sock roll"
    return first[0] if len(first) == 1 else None


def is_container(target: str) -> bool:
    return any(w in target.lower().split() for w in CONTAINER_WORDS)


def check_table(seed: int, kinds: List[str], settle_s: float, tables: str = "demo") -> Dict[str, Any]:
    """Build one table of the recipe in the twin, let it settle, say whether it stands and holds a task item."""
    from roplay.factory.episodes.check import item_poses
    from roplay.factory.episodes.teacher import tables_for
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    meas, start, _ = tables_for(seed, tables, kinds)
    r = SimRobot(scene=to_scene(meas), sensor_noise=False, **({"start_joints": start} if start is not None else {}))
    p0 = item_poses(r)
    r.wait(settle_s)
    p1 = item_poses(r)
    bad = []
    for it in meas.items:
        if it.name not in p1:
            bad.append(f"{it.name}: not in the scene")
            continue
        (a, _), (b, up) = p0[it.name], p1[it.name]
        moved = math.dist(a, b)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, abs(up[2])))))
        if moved > MOVE_M:
            bad.append(f"{it.name}: moved {moved * 100:.1f} cm while settling")
        elif tilt > TILT_DEG and it.shape != "box":
            bad.append(f"{it.name}: tipped {tilt:.0f} deg")
        elif b[2] < meas.table.height - 0.01:
            bad.append(f"{it.name}: below the table top")
    if not any(it.kind in kinds for it in meas.items):
        bad.append("no item of the task on this table")
    return {"seed": seed, "items": [it.name for it in meas.items], "ok": not bad, "problems": bad,
            "table_height_m": round(meas.table.height, 3), "bin_on_table": bool(meas.bin.z > 0)}


class TwinSimBuild(Stage):
    """Scene recipe from the task's items for the tabletop twin, checked by building it (module doc)."""

    name = "sim_build"
    needs = ("intake", "evidence")
    routes = frozenset({"sim", "planner"})
    version = "2"  # 2: demo tables by default

    def run(self, job) -> StageResult:
        from roplay.sim.tabletop import KINDS

        o = job.options(self.name)
        ev = (job.result("evidence").outputs if job.result("evidence") else {}) or {}
        kinds_all = list(KINDS.keys())
        table = dict(o.get("kinds", {}))
        mapped: Dict[str, str] = {}
        missing: List[str] = []
        for it in job.spec.items:
            k = kind_of(it, kinds_all, table)
            if k:
                mapped[it] = k
            else:
                missing.append(it)
        extras = sorted(n for n in ev.get("items_seen", []) if not any(noun(i) == n for i in job.spec.items))
        targets = dict(ev.get("targets") or {})
        odd = [t for t in targets if not is_container(t)]
        tables = str(o.get("tables", "demo"))
        if tables not in ("demo", "random"):
            raise ValueError(f"sim_build tables {tables!r}: demo | random")
        recipe: Dict[str, Any] = {"tables": tables, "kinds": sorted(set(mapped.values())), "item_kinds": mapped,
                                  "no_twin_kind": missing, "seen_but_not_in_task": extras,
                                  "targets": {t: ("bin" if is_container(t) else None) for t in targets},
                                  "twin_kinds_available": kinds_all, "checked": []}
        path = job.stage_dir(self.name) / "scene.json"

        def done(verdict: str, reason: str) -> StageResult:
            path.write_text(json.dumps(recipe, indent=1))
            return StageResult(verdict=verdict, reason=reason, files=["scene.json"], outputs={
                "scene": "scene.json", "tables": recipe["tables"], "kinds": recipe["kinds"], "item_kinds": mapped,
                "no_twin_kind": missing, "tables_checked": len(recipe["checked"]),
                "tables_ok": sum(c["ok"] for c in recipe["checked"])})

        if missing:
            return done("fail", f"no twin item for: {', '.join(missing)} (the twin has {', '.join(kinds_all)}). "
                                "Make a mesh item (scripts/vid2sim/build_mesh_item.py) or map it in "
                                "stage_options.sim_build.kinds.")
        if odd:
            return done("fail", f"the video put items on {', '.join(odd)}; the tabletop twin only has a bin to put "
                                "things into. This task needs a new scene piece (not built yet).")
        seeds: Tuple[int, ...] = tuple(range(int(o.get("seed0", 0)), int(o.get("seed0", 0)) + int(o.get("seeds", 6))))
        for s in seeds:
            try:
                recipe["checked"].append(check_table(s, recipe["kinds"], float(o.get("settle_s", 1.0)), tables))
            except Exception as e:  # a scene that cannot be built is a gate failure with its reason, not a crash
                recipe["checked"].append({"seed": s, "ok": False, "problems": [f"{type(e).__name__}: {e}"], "items": []})
        bad = [c for c in recipe["checked"] if not c["ok"]]
        n = len(recipe["checked"])
        line = (f"{', '.join(f'{i} -> {k}' for i, k in mapped.items())}; {n - len(bad)}/{n} {tables} tables stand"
                + (f"; seen in the video but not in the task: {', '.join(extras)}" if extras else ""))
        if bad:
            return done("fail", line + f"; first problem (seed {bad[0]['seed']}): {bad[0]['problems'][0]}")
        return done("pass", line)
