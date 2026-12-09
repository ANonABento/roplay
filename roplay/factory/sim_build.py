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

Item sizes from video (`roplay.factory.assets`, docs/research/asset_bench.md). When the evidence carries item
clips (`stage_options.evidence.clips`) or `stage_options.sim_build.assets.clips` names some, every task item
found in a clip is measured (`estimate_item_from_clip`) and the result is stored under
`outputs["item_assets"][item]`:

- an item with NO twin kind gets a body of the measured size: a box, or a cylinder when nearly every good frame
  says round; it is written to scene.json under `measured_kinds` and added to the twin's kinds
  (`roplay.sim.tabletop.KINDS`) only while tables are built (`with scene_kinds(recipe):`, here and in any later
  stage that builds tables from scene.json);
- an item WITH a twin kind keeps it; the measured size is recorded next to the kind's catalogue size
  (`delta_mm`), a free accuracy check on every job;
- every size known for an item is listed with its source, uncertainty and time (`sizes`: the twin kind's nominal
  size as "default", the video's as "video" / "video_anchored", the job spec's as "catalogue", and whatever the
  item memory holds, e.g. "robot_depth"); `size_of_record` is the best-ranked one
  (`roplay.storage.item_memory.SIZE_SOURCES`), and a new body is built from it;
- no size of record (too few frames with the item at rest and no hand on it, and no better source) for an item that needs one
  stops the stage with verdict `needs_human` and `outputs["need"]` naming the item and the reason.

    "sim_build": {"assets": {"depth": "stored" | "moge2" | "truth",       # default: stored if the clip has points, else moge2
                             "catalogue": {"soup can": [0.082, 0.066, 0.066]},  # this very item's known size, if any
                             "remember": false,                             # true: write the video's size to the item memory
                             "camera_height_m": 0.62,                       # optional anchor: camera above the table
                             "known_item": {"item": "soup can", "dims_m": [0.10, 0.067, 0.067]}}}   # optional anchor;
                                                    # without dims_m the size is looked up in the item memory

It does NOT fit the scene to a real look: without clips an item with no twin kind fails the gate with the names
(film it, make a mesh item with scripts/vid2sim/build_mesh_item.py, or map it by hand in the options), and a
target that is not a container fails it too.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

from roplay.factory.evidence import noun
from roplay.factory.stage import Stage, StageResult
from roplay.storage.item_memory import size_entry, size_of_record

MOVE_M = 0.01          # an item further than this from where it was put after settling: the scene does not stand
TILT_DEG = 10.0
SLENDER_RATIO = 4.0    # a round item over 4 diameters long is built as a lying box, not an upright cylinder: the twin's
#                        bottle (3.1 diameters) stands; a measured marker (9 diameters) built upright tipped over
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


# --- item sizes from clips ---------------------------------------------------------------------------------------
def body_of(est_dims_m, hidden_side: str) -> Tuple[str, List[float]]:
    """The twin body for measured dimensions (sorted, largest first): (shape, dims) as `ItemMeas` takes them.
    A cylinder (radius, height) when the estimate used the cylinder's hidden half and it is not a rod
    (SLENDER_RATIO): the two closest dimensions are its diameter. Otherwise a box lying on its largest face (x, y, z with z the smallest): which way up it stood
    in the video is not estimated."""
    a, b, c = (float(x) for x in est_dims_m)
    if hidden_side == "cylinder" and a > SLENDER_RATIO * (b + c) / 2:
        hidden_side = "box"  # a rod (a marker): the twin's cylinders stand upright, and an upright rod falls over
    if hidden_side == "cylinder":
        if abs(b - c) <= abs(a - b):  # tall: diameter = the two smaller
            return "cylinder", [round((b + c) / 4, 4), round(a, 4)]
        return "cylinder", [round((a + b) / 4, 4), round(c, 4)]  # a disc
    return "box", [round(a, 4), round(b, 4), round(c, 4)]


def sorted_dims_of(shape: str, dims) -> List[float]:
    """A twin body's box, sides sorted largest first (a cylinder is diameter, diameter, height)."""
    d = [float(x) for x in dims]
    return sorted([2 * d[0], 2 * d[0], d[1]] if shape == "cylinder" else d[:3], reverse=True)


@contextmanager
def scene_kinds(recipe: Dict[str, Any]):
    """The twin's kinds with a scene recipe's measured kinds added, for the length of the `with` block only: a
    stage that builds tables from scene.json wraps its table building in this. They are taken out again so that
    other jobs in the same process draw their random tables from the built-in kinds as before."""
    from roplay.sim.tabletop import KINDS, library_physics

    len(KINDS)  # fills the built-in kinds first
    added = []
    for kind, m in (recipe.get("measured_kinds") or {}).items():
        if not dict.__contains__(KINDS, kind):
            dict.__setitem__(KINDS, kind, (m["shape"], tuple(m["dims"]), library_physics(kind, m["shape"], list(m["dims"])).mass))
            added.append(kind)
    try:
        yield added
    finally:
        for kind in added:
            dict.pop(KINDS, kind, None)


def _known_item_dims(known: Dict[str, Any]) -> Tuple[Optional[List[float]], str]:
    """The reference item's true size: given in the spec, else its remembered extents in the item memory."""
    if known.get("dims_m"):
        return [float(x) for x in known["dims_m"]], "job spec"
    try:
        from roplay.storage.item_memory import ItemMemory

        mem = ItemMemory.default()
        hit = mem.match([str(known.get("item", ""))]) if mem else None
        rec = mem.get(hit[0]) if hit else None
        if rec and len(rec.sig.get("ext") or []) == 3:
            return [float(x) for x in rec.sig["ext"]], f"item memory ({rec.name})"
    except Exception as e:  # the memory is optional: without it there is simply no anchor
        return None, f"item memory not usable: {type(e).__name__}"
    return None, "not in the item memory"


def measure_items(items: List[str], clip_dirs: List[str], opts: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Every task item found in a clip, measured: item -> the estimate (`ClipEstimate.as_dict()`), the clip, the
    depth model, the uncertainty, and the truth size when the clip is from a dataset."""
    from roplay.factory.assets import clip as CL
    from roplay.factory.assets import provider as PV

    out: Dict[str, Dict[str, Any]] = {}
    known = dict(opts.get("known_item") or {})
    sources = [PV.ClipFolder(folder) for folder in clip_dirs]
    # an item some clip names in the same words is only ever that clip item ("green toy" is not the "white toy" of
    # another clip); only an item no clip names exactly falls back to the same last word ("can" -> "red can")
    named = {it for it in items if any(s.matches(it, exact=True) for s in sources)}
    for folder, src in zip(clip_dirs, sources):
        frames = src.frames()
        name = opts.get("depth") or ("stored" if frames and (frames[0].folder / "points.npy").is_file() else "moge2")
        depth = PV.make_depth(name)
        cache: Dict[str, Any] = {}
        clip_item = {it: src.matches(it, exact=it in named) for it in items
                     if it not in out or not out[it]["estimate"]["ok"]}  # a later clip may do better than "no good frames"
        fits = {it: [CL.observe_frame(o) for o in PV.observations(src, depth, m[0], cache)] for it, m in clip_item.items() if m}
        height = opts.get("camera_height_m", src.meta.get("camera_height_m"))
        ref_scale, ref_note = None, ""
        if known.get("item") and src.key(known["item"]) is not None:
            true_dims, where = _known_item_dims(known)
            ref_fits = fits.get(known["item"]) or [CL.observe_frame(o) for o in PV.observations(src, depth, known["item"], cache)]
            ref = CL.estimate_from_fits(ref_fits)
            if true_dims and ref.ok:
                ref_scale = CL.anchor_from_known_item(ref.dims_m, true_dims)
                ref_note = f"{known['item']} ({where})"
            else:
                ref_note = f"{known['item']}: no anchor ({where if not true_dims else ref.reason})"
        for it, fs in fits.items():
            anchor, note = None, "none"
            if height:
                anchor = CL.anchor_from_plane_height(fs, float(height))
                note = f"camera {float(height):.3f} m above the table" if anchor else "camera height given, but no good frame with the item on a seen plane"
            if anchor is None and ref_scale is not None and it != known.get("item"):
                anchor, note = ref_scale, f"known item: {ref_note}"
            est = CL.estimate_from_fits(fs, anchor)
            rec: Dict[str, Any] = {"clip": str(folder), "source": src.meta.get("source", ""), "depth": name,
                                   "frames": len(fs), "anchor_note": note, "estimate": est.as_dict(),
                                   "clip_item": clip_item[it][0], "other_matches": clip_item[it][1:]}
            if est.ok:
                rec["uncertainty"] = {
                    "dims_spread_mm": [round(x * 1000, 1) for x in est.dims_spread_m],
                    "scale_off_median": est.scale_off_median, "scale_off_p90": est.scale_off_p90,
                    "dims_sigma_mm": [round(x * 1000, 1) for x in est.dims_sigma_m],
                    "single_view": est.single_view, "view_change": round(est.view_change, 3), "unseen_rel": est.unseen_rel,
                    "note": "sigma = frame spread, the median scale error left with this anchor, and the side no frame saw "
                            "(20 % of each dimension when every frame saw the same side, else 10 %); "
                            "docs/research/asset_bench.md"}
            truth = src.truth_dims_m(it)
            if truth:
                rec["truth_dims_mm"] = [round(x * 1000, 1) for x in sorted(truth, reverse=True)]
                if est.ok:
                    rec["error_mm"] = [round(abs(a - b) * 1000, 1) for a, b in zip(est.dims_m, sorted(truth, reverse=True))]
            out[it] = rec
    return out


def _item_memory(writing: bool = False):
    """The item memory, or None when it is off, empty or unreadable (it is optional everywhere in this stage)."""
    try:
        from roplay.storage.item_memory import ItemMemory

        return ItemMemory.for_writing() if writing else ItemMemory.default()
    except Exception:
        return None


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
            "bodies": {it.name: {"kind": it.kind, "shape": it.shape, "dims": [round(float(d), 4) for d in it.dims]}
                       for it in meas.items if it.kind in kinds},
            "table_height_m": round(meas.table.height, 3), "bin_on_table": bool(meas.bin.z > 0)}


class TwinSimBuild(Stage):
    """Scene recipe from the task's items for the tabletop twin, checked by building it (module doc)."""

    name = "sim_build"
    needs = ("intake", "evidence")
    routes = frozenset({"sim", "planner"})
    version = "3"  # 2: demo tables by default; 3: item sizes from clips (measured kinds, catalogue deltas, the need)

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
        # item sizes from the evidence's clips: measured bodies for items with no kind, a delta for those with one
        a_opts = dict(o.get("assets", {}))
        clip_dirs = list(a_opts.get("clips") or ev.get("clips") or [])
        assets = measure_items(list(job.spec.items), clip_dirs, a_opts) if clip_dirs else {}
        measured: Dict[str, Dict[str, Any]] = {}
        needs: List[Dict[str, str]] = []
        memory = _item_memory() if assets else None
        for it, rec in assets.items():
            est = rec["estimate"]
            # every size known for this item, each with its source; the ranked table picks the size of record
            sizes: List[Dict[str, Any]] = []
            if it in mapped:
                shape, dims, _ = KINDS[mapped[it]]
                cat = sorted_dims_of(shape, dims)
                rec["twin_kind"] = mapped[it]
                rec["catalogue_dims_mm"] = [round(x * 1000, 1) for x in cat]
                sizes.append(size_entry(cat, "default", detail={"twin_kind": mapped[it]}))
                if est["ok"]:
                    rec["delta_mm"] = [round((a - b) * 1000, 1) for a, b in zip(est["dims_m"], cat)]
            if it in (a_opts.get("catalogue") or {}):
                sizes.append(size_entry(a_opts["catalogue"][it], "catalogue", detail={"from": "job spec"}))
            if est["ok"]:
                sizes.append(size_entry(est["dims_m"], "video" if est["anchor"] == "none" else "video_anchored", est["dims_sigma_m"],
                                        detail={"clip": rec["clip"], "anchor": est["anchor"], "hidden_side": est["hidden_side"],
                                                "single_view": est["single_view"]}))
            hit = memory.match([it]) if memory else None
            if hit:
                sizes += [dict(z, detail={**(z.get("detail") or {}), "memory_id": hit[0]}) for z in memory.get(hit[0]).sizes]
            record = size_of_record(sizes)
            rec["sizes"], rec["size_of_record"] = sizes, record
            if a_opts.get("remember") and est["ok"]:  # opt-in: the video's size goes into the item memory
                mem_w = _item_memory(writing=True)
                if mem_w is not None:
                    video = next(z for z in sizes if z["source"].startswith("video"))
                    iid = mem_w.identify([it])
                    rec["remembered"] = mem_w.record_size(iid, video["dims_m"], video["source"], video["sigma_m"], video.get("detail"), names=[it])
            if it in mapped:
                continue
            if record is not None:  # a body of the size of record: the video's, or a better source's if one is known
                side = (record.get("detail") or {}).get("hidden_side", "box")
                shape, dims = body_of(record["dims_m"], side)
                kind = " ".join(it.lower().replace("_", " ").replace("-", " ").split())
                measured[kind] = {"shape": shape, "dims": dims, "item": it, "from": record["source"]}
                rec["twin_kind"], rec["body"] = kind, {"shape": shape, "dims": dims, "size_source": record["source"],
                                                       "dims_mm": [round(x * 1000, 1) for x in sorted_dims_of(shape, dims)]}
                if rec.get("truth_dims_mm"):
                    rec["body_error_mm"] = [round(abs(a - b), 1) for a, b in zip(rec["body"]["dims_mm"], rec["truth_dims_mm"])]
            else:
                needs.append({"item": it, "reason": est["reason"],
                              "need": ("frames of the item at rest with no hand on it" if rec["frames"] else
                                       "frames in which the item is found (the mask source found it in none: film it, or name it as it looks)")})
        for kind, m in measured.items():
            mapped[m["item"]] = kind
        missing = [it for it in missing if it not in mapped]
        extras = sorted(n for n in ev.get("items_seen", []) if not any(noun(i) == n for i in job.spec.items))
        targets = dict(ev.get("targets") or {})
        odd = [t for t in targets if not is_container(t)]
        tables = str(o.get("tables", "demo"))
        if tables not in ("demo", "random"):
            raise ValueError(f"sim_build tables {tables!r}: demo | random")
        if measured:
            tables = "random"  # the demo table has its own fixed draw of items; a measured kind only appears on a random one
            kinds_all = kinds_all + sorted(measured)
        recipe: Dict[str, Any] = {"tables": tables, "kinds": sorted(set(mapped.values())), "item_kinds": mapped,
                                  "measured_kinds": measured, "item_assets": assets,
                                  "no_twin_kind": missing, "seen_but_not_in_task": extras,
                                  "targets": {t: ("bin" if is_container(t) else None) for t in targets},
                                  "twin_kinds_available": kinds_all, "checked": []}
        path = job.stage_dir(self.name) / "scene.json"

        def done(verdict: str, reason: str) -> StageResult:
            path.write_text(json.dumps(recipe, indent=1))
            return StageResult(verdict=verdict, reason=reason, files=["scene.json"], outputs={
                "scene": "scene.json", "tables": recipe["tables"], "kinds": recipe["kinds"], "item_kinds": mapped,
                "no_twin_kind": missing, "tables_checked": len(recipe["checked"]),
                "tables_ok": sum(c["ok"] for c in recipe["checked"]),
                **({"item_assets": assets, "measured_kinds": measured} if assets else {}),
                **({"need": needs} if needs else {})})

        need_now = [n for n in needs if n["item"] in missing]
        if need_now:  # an item with no twin kind and no trustworthy size: the job waits for better video of it
            return done("needs_human", "; ".join(f"{n['item']}: need {n['need']} ({n['reason']})" for n in need_now)
                        + ". Film the item standing on the table, hands off, for a few seconds.")
        if missing:
            return done("fail", f"no twin item for: {', '.join(missing)} (the twin has {', '.join(kinds_all)}). "
                                "Make a mesh item (scripts/vid2sim/build_mesh_item.py) or map it in "
                                "stage_options.sim_build.kinds.")
        if odd:
            return done("fail", f"the video put items on {', '.join(odd)}; the tabletop twin only has a bin to put "
                                "things into. This task needs a new scene piece (not built yet).")
        seeds: Tuple[int, ...] = tuple(range(int(o.get("seed0", 0)), int(o.get("seed0", 0)) + int(o.get("seeds", 6))))
        with scene_kinds(recipe):
            for s in seeds:
                try:
                    recipe["checked"].append(check_table(s, recipe["kinds"], float(o.get("settle_s", 1.0)), tables))
                except Exception as e:  # a scene that cannot be built is a gate failure with its reason, not a crash
                    recipe["checked"].append({"seed": s, "ok": False, "problems": [f"{type(e).__name__}: {e}"], "items": []})
        bad = [c for c in recipe["checked"] if not c["ok"]]
        n = len(recipe["checked"])
        sized = "; ".join(
            f"{it}: measured {' x '.join(f'{x * 1000:.0f}' for x in r['estimate']['dims_m'])} mm"
            + (f" (twin kind {' x '.join(f'{x:.0f}' for x in r['catalogue_dims_mm'])})" if "catalogue_dims_mm" in r else " (new body)")
            + (f", truth {' x '.join(f'{x:.0f}' for x in r['truth_dims_mm'])}" if "truth_dims_mm" in r else "")
            for it, r in assets.items() if r["estimate"]["ok"])
        line = (f"{', '.join(f'{i} -> {k}' for i, k in mapped.items())}; {n - len(bad)}/{n} {tables} tables stand"
                + (f"; sizes from video: {sized}" if sized else "")
                + (f"; seen in the video but not in the task: {', '.join(extras)}" if extras else ""))
        if bad:
            return done("fail", line + f"; first problem (seed {bad[0]['seed']}): {bad[0]['problems'][0]}")
        return done("pass", line)
