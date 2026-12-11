"""Which body lets the planner pick an item? The planner route's pick gate, run on one body at a time.

For every item of a spec and every variant asked for, a body is built (a truth mesh as convex parts, the primitive
the sim build makes today, or whatever a shape provider of roplay.factory.assets.shapes proposes), put on
"stationary" tables as the only kind, and the planner's pick skill is run through the real gate code
(roplay.factory.planner.gate.evaluate: registry, guard, state check). Nothing here plans or tunes a grasp.

    python scripts/factory/asset_shape_gate.py SPEC.json --out OUT --variants truth,primitive --seeds 1000-1029

SPEC.json: {"models": "~/roplay_data/object_models",            # where relative mesh paths start
            "items": [{"item": "white mug",                      # the words (the physics library reads them)
                       "truth": {"mesh": "hot3d/obj_000009.glb", "up": "y"},
                       "measured_dims_m": [0.106, 0.094, 0.082],  # optional: a size from video
                       "hidden_side": "box"}]}                    # optional: the clip estimate's, with measured dims

Variants:
    truth        the truth mesh, convex parts (CoACD), as the dataset stands it (slender items laid down)
    truth_as_given   the same without laying slender items down (a marker standing on its end)
    primitive    the sim build's primitive (roplay.factory.sim_build.body_of) at the TRUTH size: the class is our
                 own cylinder / box fit on the truth mesh, so only the shape differs from `truth`
    measured     the same primitive at `measured_dims_m` (what a job builds today)
    <provider>   a provider of roplay.factory.assets.shapes at the truth size (or `measured_dims_m` with --measured)

One multi-process twin sweep at a time on this Mac: the script takes ~/roplay_data/factory/sweep.lock (mkdir) around
every sweep, waits a minute at a time while another holds it, and always gives it back. `--workers 1` is one
process in all (the planner's own workers off) and takes no lock.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

LOCK = Path("~/roplay_data/factory/sweep.lock").expanduser()
LOCK_WAIT_S = 60.0
TABLES = "stationary"  # the kind a measured body is put on (roplay.factory.tables.DRAWN_TABLES)
PARTS_DIR = "_parts"  # under the models folder: each mesh's convex parts, made once
CHECK_SEEDS = 2  # tables built and settled before the gate, as the sim build does (its own default is 6)
CLAIM = "claimed"  # in a variant's folder while a copy of this script runs it (two copies can share one list)


class SweepLock:
    """The shared Mac's one-sweep-at-a-time lock (a directory: mkdir is atomic)."""

    def __enter__(self):
        while True:
            try:
                LOCK.mkdir(parents=False)
                return self
            except FileExistsError:
                print(f"sweep lock held by another agent; waiting {LOCK_WAIT_S:.0f} s", flush=True)
                time.sleep(LOCK_WAIT_S)

    def __exit__(self, *exc):
        try:
            LOCK.rmdir()
        except OSError:
            pass
        return False


def truth_path(item: Dict[str, Any], models: Path) -> Path:
    p = Path(str(item["truth"]["mesh"])).expanduser()
    return p if p.is_absolute() else models / p


def truth_mesh(item: Dict[str, Any], models: Path):
    from roplay.factory.assets.body import load_mesh

    t = item["truth"]
    return load_mesh(truth_path(item, models), t.get("up", "z"), float(t.get("scale", 1.0)))


def truth_facts(mesh) -> Dict[str, Any]:
    """The truth mesh's size (tightest box, sorted) and our own class for it (the benchmark's convention)."""
    from roplay.factory.assets import metrics as M

    return {"dims_m": [round(x, 4) for x in M.truth_dims_m(mesh)], "class": M.truth_shape(mesh)}


def build_body(variant: str, item: Dict[str, Any], models: Path, work: Path, measured: bool):
    """The Body of a variant for an item (module doc), or None when the variant has nothing to offer for it."""
    from roplay.factory.assets.body import Body, cached_mesh_body
    from roplay.factory.sim_build import body_of

    mesh = truth_mesh(item, models) if item.get("truth") else None
    facts = item.setdefault("_truth", truth_facts(mesh)) if mesh is not None else {}
    if variant in ("truth", "truth_as_given"):
        if mesh is None:
            return None
        t = item["truth"]
        return cached_mesh_body(truth_path(item, models), models / PARTS_DIR, up=t.get("up", "z"),
                                scale=float(t.get("scale", 1.0)), provider="truth", lay_slender=variant == "truth")
    if variant == "measured" or (measured and variant != "primitive"):
        if not item.get("measured_dims_m"):
            return None
        dims, side = sorted(item["measured_dims_m"], reverse=True), item.get("hidden_side", "box")
    else:
        if not facts:
            return None
        dims, side = facts["dims_m"], ("cylinder" if facts["class"] == "round" else "box")
    if variant in ("primitive", "measured"):
        shape, d = body_of(dims, side)
        return Body(shape, d, "primitive", detail={"hidden_side": side})
    from roplay.factory.assets import shapes as S

    query = S.ShapeQuery(item=item["item"], dims_m=list(dims), hidden_side=side, out_dir=work / variant,
                         estimate=item.get("estimate"), clip=item.get("clip"), clip_item=item.get("clip_item"))
    return S.provider(variant, item.get("shape_options") or {}).propose(query)


def run_body(item: str, body, out: Path, seeds: str, workers: int, items_per_seed: int) -> Dict[str, Any]:
    """The table check and the pick gate for one body as the only kind on stationary tables. Returns the summary."""
    from roplay.factory.gate import make_cases
    from roplay.factory.planner.gate import evaluate
    from roplay.factory.planner.skill import planner_manifest
    from roplay.factory.sim_build import check_table
    from roplay.factory.tables import scene_kinds

    kind = " ".join(item.lower().split())
    recipe = {"measured_kinds": {kind: body.kind_entry(item, "bench")}}
    m = planner_manifest("shape_bench_pick", "pick", job="asset_shape_gate", torso=True)
    with scene_kinds(recipe):
        checks = [check_table(s, [kind], 1.0, TABLES) for s in range(CHECK_SEEDS)]
        cases = {TABLES: make_cases(seeds, items_per_seed, TABLES, [kind])}
    t0 = time.perf_counter()
    with SweepLock() if workers > 1 else contextlib.nullcontext():  # (one process, the planner's own off: no sweep)
        rep = evaluate(m, cases, out, kinds=[kind], required=[TABLES], workers=workers, recipe=recipe,
                       source="asset_shape_gate", progress=lambda line: print(line, flush=True))
    s = rep["tables"][TABLES]
    rows = [json.loads(line) for line in (out / "cases.jsonl").read_text().splitlines()]
    whys = Counter(str(r.get("rehearsal", {}).get("why") or r.get("why_not"))[:110] for r in rows if r["outcome"] != "success")
    return {"item": item, "body": body.as_dict(), "ok": s["ok"], "n": s["n"], "refusals": s["refusals"],
            "stops": s["stops"], "failures": s["failures"], "reasons": s["reasons"], "whys": dict(whys.most_common(6)),
            "tables_stand": f"{sum(c['ok'] for c in checks)}/{len(checks)}",
            "table_problems": [p for c in checks for p in c["problems"]][:3],
            "seeds": seeds, "wall_s": round(time.perf_counter() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="truth,primitive")
    ap.add_argument("--items", default="", help="comma-separated item names (default: every item of the spec)")
    ap.add_argument("--seeds", default="1000-1029")
    ap.add_argument("--items-per-seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--measured", action="store_true", help="providers get measured_dims_m, not the truth size")
    ap.add_argument("--tag", default="", help="suffix for the variants' folders and names (e.g. 'measured')")
    a = ap.parse_args()
    if a.workers <= 1:  # one process in all: the planner forks no workers of its own either (roplay.sim.rehearse_par)
        os.environ["ROPLAY_REHEARSAL_PAR"] = "0"
    spec = json.loads(Path(a.spec).expanduser().read_text())
    models = Path(spec.get("models", "~/roplay_data/object_models")).expanduser()
    out = Path(a.out).expanduser()
    only = [x.strip() for x in a.items.split(",") if x.strip()]
    for item in spec["items"]:
        if only and item["item"] not in only:
            continue
        for variant in [v.strip() for v in a.variants.split(",") if v.strip()]:
            name = variant + (f"_{a.tag}" if a.tag else "")
            d = out / item["item"].replace(" ", "_") / name
            if (d / "summary.json").is_file() or (d / CLAIM).is_file():
                print(f"{item['item']} / {name}: already run, or being run by another copy of this script", flush=True)
                continue
            d.mkdir(parents=True, exist_ok=True)
            (d / CLAIM).write_text(str(os.getpid()))
            body = build_body(variant, item, models, d / "body", a.measured)
            if body is None:
                (d / CLAIM).unlink(missing_ok=True)
                print(f"{item['item']} / {name}: no body (nothing to build it from, or the provider declined)", flush=True)
                continue
            row = {"variant": name, **run_body(item["item"], body, d, a.seeds, a.workers, a.items_per_seed),
                   "truth": item.get("_truth")}
            (d / "summary.json").write_text(json.dumps(row, indent=1, default=str))
            (d / CLAIM).unlink(missing_ok=True)
            print(f"== {item['item']} / {name}: {row['ok']}/{row['n']}  {row['reasons']}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
