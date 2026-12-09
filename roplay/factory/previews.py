"""Preview builders for the factory's read model (roplay/factory/view.py PREVIEWS): a picture for a stage file
that has none. Each is `(job, stage_dir) -> Block`, built on request and cached by the view.

`twin_tables`: sim_build's scene.json names seeds, not layouts. This asks the twin for the same table each
checked seed builds (`tables_for`, the function the stage itself and the teacher use) and gives its layout as a
"plans" block: the table, the bin and every item seen from above, in the robot's base frame (x forward, y left),
with the task's kinds marked. It is the layout the twin builds, drawn as a plan: not a camera render, and not
the settled poses (the stage's own check of those is in the "checked" table beside it).

`episodes`: the teacher's dataset, one strip per episode: the phases the recorder marked on every frame
(reach, grasp, lift, carry, release ...) along time, and the gripper traces under them. Read from the saved
arrays, so it works for a dataset recorded without cameras.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from roplay.viz.blocks import Block

MAX_TABLES = 6       # seeds drawn per preview (the first ones; the block says how many there were)
ROUND_M = 4          # decimals kept for metres
MAX_EPISODES = 12    # episodes drawn per preview
MAX_POINTS = 160     # points kept per trace (evenly thinned)
ROUND_TRACE = 3
STATE_KEY = "observation.state"
TRACE_SUFFIX = "_gripper"   # the state's dims drawn as traces: those named ..._gripper in the dataset's info
PHASE_SEP = ":"             # the recorder's stage names: "<tool>:<step>:<item>"


def _r(v: float) -> float:
    return round(float(v), ROUND_M)


def table_plan(meas, task_kinds: List[str]) -> Dict[str, Any]:
    """A TabletopMeas as a plan: rectangles and footprints in the base frame."""
    t, b = meas.table, meas.bin
    return {
        "table": {"x": _r(t.near_x + t.depth / 2), "y": _r(t.y), "size": [_r(t.depth), _r(t.length)], "yaw": _r(t.yaw),
                  "height": _r(t.height)},
        "bin": {"x": _r(b.x), "y": _r(b.y), "size": [_r(b.size[0]), _r(b.size[1])], "yaw": _r(b.yaw),
                "on_table": bool(b.z > 0)},
        "items": [{"name": it.name, "kind": it.kind, "shape": it.shape, "dims": [_r(d) for d in it.dims],
                   "x": _r(it.x), "y": _r(it.y), "yaw": _r(it.yaw), "rgb": [_r(c) for c in it.rgba[:3]],
                   "task": it.kind in task_kinds} for it in meas.items],
        "obstacles": [{"name": o.name, "x": _r(o.x), "y": _r(o.y), "size": [_r(o.size[0]), _r(o.size[1])]}
                      for o in meas.obstacles],
    }


def twin_tables(job, stage_dir: Path) -> Block:
    from roplay.factory.tables import scene_kinds, tables_for

    scene = json.loads((stage_dir / "scene.json").read_text())
    kinds, tables = list(scene.get("kinds") or []), str(scene.get("tables") or "demo")
    checked = [c for c in scene.get("checked") or [] if isinstance(c, dict) and "seed" in c]
    plans: List[Dict[str, Any]] = []
    for c in checked[:MAX_TABLES]:
        with scene_kinds(scene):  # (the scene's measured kinds are twin kinds while its table is built)
            meas, _, _ = tables_for(int(c["seed"]), tables, kinds)
        plans.append({"title": f"seed {c['seed']}", "ok": c.get("ok"), "problems": list(c.get("problems") or []),
                      **table_plan(meas, kinds)})
    note = (f"{tables} tables as the twin lays them out (drawn as a plan, not a camera render; before settling)"
            + (f"; the first {MAX_TABLES} of {len(checked)}" if len(checked) > MAX_TABLES else ""))
    return {"kind": "plans", "frame": "base_link: x forward, y left, metres", "note": note, "task_kinds": kinds,
            "plans": plans}


def _phases(stage_index, names: List[str], t, item: str = "") -> List[Dict[str, Any]]:
    """Runs of the same stage index as [{name, key, t0, t1}] (the recorder marks every frame with its stage).
    key: the name without the episode's item ("pick:reach:cube_0" -> "pick:reach"), the same across episodes."""
    out: List[Dict[str, Any]] = []
    tail = PHASE_SEP + item
    for i, k in enumerate(stage_index):
        name = names[int(k)] if 0 <= int(k) < len(names) else str(int(k))
        at = round(float(t[i]), ROUND_TRACE)
        if out and out[-1]["name"] == name:
            out[-1]["t1"] = at
        else:
            out.append({"name": name, "key": name[:-len(tail)] if item and name.endswith(tail) else name,
                        "t0": at, "t1": at})
    return out


def episodes(job, stage_dir: Path) -> Block:
    """Each recorded episode as a strip of its phases over time with the gripper traces under it: what the
    teacher did, from the arrays it saved (no images needed)."""
    from roplay.factory.episodes.dataset import EpisodeDataset

    ds = EpisodeDataset(stage_dir / "dataset")
    names = list(((ds.info.get("features") or {}).get(STATE_KEY) or {}).get("names") or [])
    traced = [(i, n) for i, n in enumerate(names) if n.endswith(TRACE_SUFFIX)]
    out: List[Dict[str, Any]] = []
    for i, e in enumerate(ds.episodes[:MAX_EPISODES]):
        ep = ds.load(i, images=False)
        t = ep["timestamp"].reshape(-1)
        step = max(1, len(t) // MAX_POINTS)
        series = [{"name": n.replace("_", " "),
                   "points": [[round(float(a), ROUND_TRACE), round(float(b), ROUND_TRACE)]
                              for a, b in zip(t[::step], ep[STATE_KEY][::step, k])]} for k, n in traced]
        out.append({"title": f"{e.get('episode_index', i)} · {e.get('item', '')}", "ok": e.get("ok"),
                    "label": e.get("label", ""), "task": ep.get("task", ""), "duration_s": float(t[-1]) if len(t) else 0.0,
                    "phases": (_phases(ep["stage_index"], ep["stage_names"], t, str(e.get("item", "")))
                               if "stage_index" in ep else []),
                    "series": series})
    note = ("phases as the recorder marked each frame; traces: " + ", ".join(n for _, n in traced) + " from " + STATE_KEY
            + " (the recorder's gripper scale: 0 open .. 1 closed)"
            + (f"; the first {MAX_EPISODES} of {len(ds.episodes)}" if len(ds.episodes) > MAX_EPISODES else ""))
    return {"kind": "episodes", "note": note, "episodes": out}
