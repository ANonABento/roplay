"""Grip dreaming: twin picks of sampled scenes, every rehearsed grip kept in the grip library (M1 of
docs/research/conveyor_saved_grips_1221.md; roplay.learn.grip_library). TWIN ONLY: nothing here talks to a robot.

    python -m roplay.factory.grip_dream new --tasks 400 --workers 8 [--tables stationary demo kept] [--seed0 0]
    python -m roplay.factory.grip_dream run <job>          # resume: the tasks not done yet (safe to kill any time)
    python -m roplay.factory.grip_dream status <job>
    python -m roplay.factory.grip_dream new --tables look --looks-root <eyes copy> [--look-since <stamp>] --hours 2.5
                                                           # dream from the robot's own saved looks (nightly)

A job is a folder under the factory root (roplay.factory.job.data_root: $ROPLAY_FACTORY_ROOT, $ROPLAY_DATA/factory, or
~/roplay_data/factory) named grip_dream_<UTC time>: `spec.json` (what to sample; edit and re-run), `log.jsonl`
(append-only: task_end per finished task, with its counts). It is factory-style (the folder, the spec, the log, a
resumable runner) but not one of the skill factory's seven stage slots: dreaming fills a shared library, it does not
make a skill. The records go to the library file (`spec.library`, default grip_library.default_path()), one line per
rehearsal try, each with a record id `rid` = <job>:<task>:<item>:<try> (the loader drops repeats, so a task a kill cut
short and that runs again counts once).

A task (deterministic from the job's seed0 and its index):
1. **Scene:** a table of one of `tables`, by turns: `stationary` (roplay.factory.tables: the demo recipe over the twin's
   coverage ranges, the twin's kinds + the catalogue's mesh items in configs/items), `demo` (the real table and bin,
   random items), `kept` (the 12-06 kept bench scenes, data/bench/three_twin_scenes_1206, every item moved up to
   KEPT_JITTER_M and turned), `look` (the robot's own saved looks, `find_looks`: each look's scene.yaml as the eyes
   fitted it -- shapes, sizes, the table's height and tilt, bin, obstacles -- with the robot at the look's joints;
   the first pass over the looks as seen, later passes jittered by LOOK_*; scene id look:<stamp>:<pass>, so a check
   can hold out by day). The scorecard's scenes (capture_1211 looks, the grid scenes) are never sampled, nor any look
   from SCORECARD_DAYS. Items get the eyes' typical position spread (pose_std) so the finger fit plans as on a real
   look (a look's items keep the spread the eyes gave them).
2. **Rehearse** `items_per_table` of its items as a pick does (both arms, `rehearse` with the gate, up to `tries` grips,
   each try ending at its first violation), with no grip prior (the dream explores: it must not only confirm what the
   ranking already puts first). A grip that passes is re-run through close -> lift -> carry under `draws` randomised
   contact draws (friction, squeeze, torsion, mass): its robustness. Then `explore` more tries without that grip's
   family: evidence on the runner-up.
3. **Store** every try: held (with its draws), slipped, missed, no_reach or refused, and why.

Kill it any time: records are appended per item as soon as its tries are done; a restarted job skips tasks with a
task_end in its log.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional

KEPT_JITTER_M = 0.03  # m a kept scene's item may move (x, y)
KEPT_TURN = 0.4  # rad a kept scene's box may turn
POSE_STD_M = (0.002, 0.006)  # the eyes' position spread drawn per item (12-21 eyes: 4 mm p90)
# A saved look's table (tables "look"): the first pass over the looks is each look exactly as the eyes saw it; every
# later pass jitters it by about the eyes' own noise and a little more (an item put down again, a fit a bit off).
LOOK_JITTER_M = 0.02  # m an item may move (x, y)
LOOK_TURN = 0.3  # rad a box may turn
LOOK_DIM = 0.03  # fraction an item's fitted size may be off (each dimension)
LOOK_HEIGHT_M = 0.003  # m the table top may be off
LOOK_TILT = 0.004  # rad (0.23 deg) the table's fitted pitch / roll may be off
# Days whose looks are never dreamt on: the scorecard's own captures (data/robot/capture_1211, the printed mat) were
# taken on 12-11; a look from that day may be one of its frames. Kept out as the scorecard's scenes are.
SCORECARD_DAYS = ("20261211",)
SPEC_KIND = "grip_dream"
REPO = Path(__file__).resolve().parents[2]
KEPT = REPO / "data" / "bench" / "three_twin_scenes_1206"
CATALOGUE = REPO / "configs" / "items"

DEFAULT_SPEC = {"kind": SPEC_KIND, "seed0": 0, "n_tasks": 200, "tables": ["stationary", "demo", "kept"],
                "items_per_table": 2, "tries": 3, "explore": 1, "draws": 6, "exclude_kinds": [],
                "catalogue": True, "operator_only": True, "library": None, "looks_root": None, "looks": []}


# --- sampling --------------------------------------------------------------------------------------------------------
def catalogue_kinds() -> Dict[str, Dict[str, Any]]:
    """The item catalogue's mesh items (configs/items/<asset> with convex parts) as measured kinds for the twin's
    tables (roplay.factory.tables.scene_kinds): {asset: {shape: mesh, dims, mesh}}."""
    import yaml

    out = {}
    for d in sorted(CATALOGUE.glob("*/item.yaml")):
        if not (d.parent / "parts").is_dir():
            continue
        y = yaml.safe_load(d.read_text()) or {}
        if y.get("size_m"):
            out[d.parent.name] = {"shape": "mesh", "dims": [float(v) for v in y["size_m"]], "mesh": d.parent.name}
    return out


def draws_for(rng, n: int):
    """n randomised contact draws around the twin's default contact (0.425 mu, 25 N, 3 mm torsion)."""
    from roplay.sim.grip_draws import ContactDraw

    return tuple(ContactDraw(None, float(rng.uniform(18.0, 32.0)), float(rng.uniform(0.002, 0.005)),
                             multiccd=bool(rng.random() < 0.8), mass_scale=float(rng.uniform(0.85, 1.3)),
                             mu_scale=float(rng.uniform(0.88, 1.08)), label=f"dream{k}") for k in range(n))


def look_stamp(rel: str) -> str:
    """A look folder's stamp (YYYYmmdd_HHMMSS[_n]): its own name, `<eyes>/<stamp>` or `<eyes>/ready/<stamp>`."""
    return Path(rel).name


def find_looks(root, days: Optional[Sequence[str]] = None) -> List[str]:
    """The saved looks under `root` the dream can use, as paths relative to it, oldest first: every folder with a
    `scene.yaml` the eyes wrote (scripts/eyes_scene.py, the live session's EyesProcess / TwinEyes: <stamp>/scene.yaml,
    <stamp>/raw/look.json with the joints) that loads and has an item. Left out: the scorecard's days
    (SCORECARD_DAYS), twin looks (the scene.yaml's first line says "(twin)": a twin's own table, not a real one), and,
    with `days`, looks of other days (YYYYmmdd)."""
    from roplay.sim.tabletop import load

    root = Path(root).expanduser()
    out = []
    for p in sorted(root.rglob("scene.yaml")):
        rel = str(p.parent.relative_to(root))
        day = look_stamp(rel)[:8]
        if not (day.isdigit() and len(day) == 8) or day in SCORECARD_DAYS or (days and day not in days):
            continue
        try:
            if "(twin)" in p.read_text().split("\n", 1)[0]:
                continue
            if not load(p).items:
                continue
        except Exception:  # noqa: BLE001 -- a half-written or older look is skipped, not fatal
            continue
        out.append(rel)
    return sorted(out, key=look_stamp)


def look_start(d: Path) -> Optional[Dict[str, float]]:
    """The joints the robot had at the look (raw/look.json `joints`, else <x>_look/pose_tf.json): the start pose of
    the pick that follows it. None: not saved (the demo stance is used)."""
    for p in [d / "raw" / "look.json"] + sorted(d.glob("*_look/pose_tf.json")):
        try:
            j = json.loads(p.read_text()).get("joints")
        except (OSError, ValueError):
            continue
        if isinstance(j, dict) and any("arm_l" in k for k in j):
            return {str(k): float(v) for k, v in j.items()}
    return None


def look_chosen(d: Path) -> Optional[str]:
    """The item the look chose for the person's words (the scene.yaml's first line: "... -> obj_3. Robot frame"),
    or None (nothing chosen, or not said)."""
    import re

    try:
        m = re.search(r"-> (\S+?)\. ", (d / "scene.yaml").read_text().split("\n", 1)[0])
    except OSError:
        return None
    return m.group(1) if m and m.group(1) != "None" else None


def look_table(d: Path, rng, jitter: bool):
    """(meas, start joints) of a saved look: its scene.yaml as the eyes fitted it (shapes and sizes, the table's
    height, turn and tilt, the bin, the obstacles and what was seen), the robot at the look's joints. jitter: items
    moved / turned / resized and the table top's height and tilt moved by about the eyes' noise (LOOK_*)."""
    from roplay.sim.tabletop import load

    meas = load(d / "scene.yaml")
    start = look_start(d)
    if start is None:
        from roplay.factory.tables import stance_for

        start = stance_for("demo")[0]
    if not jitter:
        return meas, start
    u = lambda a: float(rng.uniform(-a, a))  # noqa: E731
    items = []
    for it in meas.items:
        up = {"x": float(it.x + u(LOOK_JITTER_M)), "y": float(it.y + u(LOOK_JITTER_M)),
              "dims": [float(v * (1.0 + u(LOOK_DIM))) for v in it.dims]}
        if it.shape != "cylinder":
            up["yaw"] = float(it.yaw + u(LOOK_TURN))
        items.append(it.model_copy(update=up))
    t = meas.table
    table = t.model_copy(update={"height": float(t.height + u(LOOK_HEIGHT_M)), "pitch": float(t.pitch + u(LOOK_TILT)),
                                 "roll": float(t.roll + u(LOOK_TILT))})
    return meas.model_copy(update={"items": items, "table": table}), start


def task_scene(spec: Dict, i: int):
    """(meas, start joints, arms, scene id, rng, item names, lead) of task i; lead: names[0] is a look's chosen item
    (always rehearsed)."""
    import numpy as np

    tables = list(spec["tables"])
    tab = tables[i % len(tables)]
    seed = int(spec["seed0"]) + i // len(tables)
    rng = np.random.default_rng([int(spec["seed0"]), i, 20261221])
    keep_std, first = False, None
    if tab == "look":
        looks = list(spec.get("looks") or [])
        if not looks:
            raise ValueError("tables 'look' needs spec.looks (find_looks)")
        k = seed - int(spec["seed0"])
        rel = looks[k % len(looks)]
        rep = k // len(looks)  # pass 0: the look as seen; later passes jittered
        meas, start = look_table(Path(spec["looks_root"]).expanduser() / rel, rng, jitter=rep > 0)
        sid, keep_std = f"look:{look_stamp(rel)}:{rep}", True
        first = look_chosen(Path(spec["looks_root"]).expanduser() / rel)
    elif tab == "kept":
        from roplay.sim.tabletop import TabletopMeas

        files = sorted(KEPT.glob("*.json"))
        f = files[seed % len(files)]
        d = json.loads(f.read_text())
        meas = TabletopMeas.model_validate(d["meas"])
        items = []
        for it in meas.items:
            up = {"x": float(it.x + rng.uniform(-KEPT_JITTER_M, KEPT_JITTER_M)),
                  "y": float(it.y + rng.uniform(-KEPT_JITTER_M, KEPT_JITTER_M))}
            if it.shape == "box":
                up["yaw"] = float(it.yaw + rng.uniform(-KEPT_TURN, KEPT_TURN))
            items.append(it.model_copy(update=up))
        meas = meas.model_copy(update={"items": items})
        start, sid = d.get("start"), f"kept:{f.stem}:{seed}"
    else:
        from roplay.factory.tables import scene_kinds, tables_for
        from roplay.sim.tabletop import builtin_kinds

        cat = catalogue_kinds() if spec.get("catalogue") and tab == "stationary" else {}
        with scene_kinds({"measured_kinds": cat}):
            kinds = [k for k in builtin_kinds() + list(cat) if k not in set(spec.get("exclude_kinds") or [])]
            meas, start, _ = tables_for(seed, tab, kinds if tab == "stationary" else None)
        sid = f"{tab}:{seed}"
    items = [it for it in meas.items if it.kind not in set(spec.get("exclude_kinds") or [])]
    # (a look's items keep the eyes' own spread: what the real pick after that look planned with)
    meas = meas.model_copy(update={"items": [
        it if keep_std and it.pose_std else it.model_copy(update={"pose_std": [float(rng.uniform(*POSE_STD_M)), 0.03]})
        for it in meas.items]})
    names = [it.name for it in items]
    if first in names:  # (a look's chosen item: the one the person asked for leads, the rest are drawn as usual)
        names = [first] + [n for n in names if n != first]
    return meas, start, ["left", "right"], sid, rng, names, first in names


def classify(out: Dict) -> str:
    """A failed try's result for the library: slipped / missed / no_reach / refused."""
    from roplay.sim.rehearse import _is_slip

    why = str(out.get("why") or "")
    if _is_slip(why):
        return "slipped"
    res = [g.get("result") for g in out.get("grips") or []]
    if "slipped" in res:
        return "slipped"
    if "missed" in res:
        return "missed"
    pick = out.get("pick") or {}
    if pick.get("stage") == "plan" or "Can't reach" in str(pick.get("say") or "") or "no_reach" in res:
        return "no_reach"
    return "refused"


def run_task(spec: Dict, job_id: str, i: int) -> Dict[str, Any]:
    """Dream task i: its records and counts. Runs in a worker process."""
    import contextlib
    import io

    from roplay.factory.tables import scene_kinds
    from roplay.learn import grip_library as gl
    from roplay.motion.grip_log import grip_key
    from roplay.sim.rehearse import rehearse

    if spec.get("operator_only"):
        os.environ["ROPLAY_OPERATOR_ONLY"] = "1"
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "off")
    t0 = time.time()
    cat = catalogue_kinds() if spec.get("catalogue") else {}
    recs: List[Dict] = []
    counts = {"tries": 0, "held": 0, "items": 0}
    settings = {"operator_only": bool(spec.get("operator_only")), "draws": int(spec["draws"]),
                "tries": int(spec["tries"])}
    with scene_kinds({"measured_kinds": cat}):
        meas, start, arms, sid, rng, names, lead = task_scene(spec, i)
        from roplay.sim.tabletop import to_scene

        scene = to_scene(meas)
        by_name = {it.name: it for it in scene.items}
        n_pick = int(spec["items_per_table"])
        if lead:  # the look's chosen item first (task_scene), the rest drawn
            rest = [names[1:][int(k)] for k in rng.permutation(len(names) - 1)]
            pick = ([names[0]] + rest)[:n_pick]
        else:
            pick = [names[int(k)] for k in rng.permutation(len(names))[:n_pick]]
        for item in pick:
            avoid: List[str] = []
            counts["items"] += 1
            passes = 0
            n_try = int(spec["tries"])
            k = 0
            while k < n_try:
                dr = draws_for(rng, int(spec["draws"]))
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stderr(buf):
                        out = rehearse(meas, item, start, arms=arms, avoid=list(avoid), prior=False, stop_early=True,
                                       draws=dr, draws_score=True)
                except Exception as e:  # noqa: BLE001 -- one broken rehearsal never stops the dream
                    out = {"ok": False, "why": f"error: {type(e).__name__}: {e}"}
                data = (out.get("pick") or {}).get("data") or {}
                grip = data.get("grip")
                counts["tries"] += 1
                if not grip:
                    break  # nothing was planned: another try won't plan either
                ok = bool(out.get("ok"))
                res = "held" if ok else classify(out)
                gd = out.get("grip_draws") or {}
                recs.append(gl.make_record(
                    item=by_name.get(item), grip=grip, result=res, why=None if ok else out.get("why"),
                    geom=data.get("grip_geom"), draws={"n": gd.get("n"), "held": gd.get("held")} if ok and gd else None,
                    settings=settings,
                    meta={"rid": f"{job_id}:{i}:{item}:{k}", "job": job_id, "task": i, "scene": sid, "try": k,
                          "explore": passes > 0, "rehearse_s": (out.get("timing") or {}).get("wall_s")}))
                counts["held"] += int(ok)
                avoid.append(grip_key(grip))
                if ok:
                    passes += 1
                    if passes == 1:
                        n_try = k + 1 + int(spec.get("explore", 0))  # the runner-up(s), then the next item
                k += 1
    return {"task": i, "scene": sid, "records": recs, "counts": counts, "secs": round(time.time() - t0, 1)}


# --- the job -----------------------------------------------------------------------------------------------------------
def job_root(root: Optional[str] = None) -> Path:
    from roplay.factory.job import data_root

    return data_root(root)


def new_job(spec: Dict, root: Optional[str] = None) -> Path:
    from roplay.factory.job import now

    jid = f"{SPEC_KIND}_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    d = job_root(root) / jid
    d.mkdir(parents=True, exist_ok=False)
    (d / "spec.json").write_text(json.dumps({**DEFAULT_SPEC, **spec}, indent=1))
    with (d / "log.jsonl").open("a") as f:
        f.write(json.dumps({"t": now(), "event": "created", "spec": {**DEFAULT_SPEC, **spec}}) + "\n")
    return d


def _log(d: Path, event: str, **kw) -> None:
    from roplay.factory.job import now

    with (d / "log.jsonl").open("a") as f:
        f.write(json.dumps({"t": now(), "event": event, **kw}, default=str) + "\n")


def done_tasks(d: Path) -> set:
    out = set()
    p = d / "log.jsonl"
    if p.is_file():
        for ln in p.read_text().splitlines():
            try:
                e = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if e.get("event") == "task_end":
                out.add(int(e["task"]))
    return out


def run_job(d: Path, workers: int = 3, limit: Optional[int] = None, until: Optional[float] = None,
            log=print) -> Dict[str, Any]:
    """Run the job's tasks not done yet, `workers` processes at a time; stop at `limit` tasks or wall time `until`
    (epoch s). Returns the counts."""
    from roplay.learn import grip_library as gl

    d = Path(d)
    spec = json.loads((d / "spec.json").read_text())
    lib = Path(spec["library"]).expanduser() if spec.get("library") else gl.default_path()
    todo = [i for i in range(int(spec["n_tasks"])) if i not in done_tasks(d)]
    if limit is not None:
        todo = todo[:limit]
    _log(d, "run", workers=workers, todo=len(todo), library=str(lib), pid=os.getpid())
    log(f"[dream] {d.name}: {len(todo)} tasks to do, {workers} workers -> {lib}")
    tot = {"tasks": 0, "tries": 0, "held": 0, "records": 0, "errors": 0}
    t0 = time.time()
    with ProcessPoolExecutor(max(1, workers)) as ex:
        it = iter(todo)
        live = {}
        for _ in range(max(1, workers)):
            i = next(it, None)
            if i is not None:
                live[ex.submit(run_task, spec, d.name, i)] = i
        while live:
            fin, _ = wait(list(live), return_when=FIRST_COMPLETED)
            for fu in fin:
                i = live.pop(fu)
                try:
                    r = fu.result()
                    gl.append(r["records"], lib)
                    _log(d, "task_end", task=i, scene=r["scene"], secs=r["secs"], records=len(r["records"]), **r["counts"])
                    tot["tasks"] += 1
                    tot["tries"] += r["counts"]["tries"]
                    tot["held"] += r["counts"]["held"]
                    tot["records"] += len(r["records"])
                    log(f"[dream] task {i} {r['scene']}: {len(r['records'])} grips, {r['counts']['held']} held, "
                        f"{r['secs']} s  (total {tot['records']} grips, {(time.time() - t0) / 60:.1f} min)")
                except Exception as e:  # noqa: BLE001
                    tot["errors"] += 1
                    _log(d, "task_error", task=i, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-800:])
                    log(f"[dream] task {i} error: {e}")
                if until is None or time.time() < until:
                    nxt = next(it, None)
                    if nxt is not None:
                        live[ex.submit(run_task, spec, d.name, nxt)] = nxt
    gl.write_index(lib)  # (a pick reads the buckets, not every record)
    _log(d, "run_end", **tot, secs=round(time.time() - t0, 1))
    return tot


def status(d: Path) -> Dict[str, Any]:
    spec = json.loads((Path(d) / "spec.json").read_text())
    ev = [json.loads(ln) for ln in (Path(d) / "log.jsonl").read_text().splitlines() if ln.strip()]
    ends = [e for e in ev if e.get("event") == "task_end"]
    return {"job": Path(d).name, "tasks": f"{len({e['task'] for e in ends})}/{spec['n_tasks']}",
            "grips": sum(e.get("records", 0) for e in ends), "held": sum(e.get("held", 0) for e in ends),
            "task_s_mean": round(sum(e.get("secs", 0) for e in ends) / max(1, len(ends)), 1),
            "errors": sum(e.get("event") == "task_error" for e in ev)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("--tasks", type=int, default=DEFAULT_SPEC["n_tasks"])
    n.add_argument("--seed0", type=int, default=0)
    n.add_argument("--tables", nargs="+", default=DEFAULT_SPEC["tables"])
    n.add_argument("--items", type=int, default=DEFAULT_SPEC["items_per_table"])
    n.add_argument("--draws", type=int, default=DEFAULT_SPEC["draws"])
    n.add_argument("--exclude-kinds", nargs="*", default=[])
    n.add_argument("--library", default=None)
    n.add_argument("--root", default=None)
    n.add_argument("--looks-root", default=None, help="tables look: the saved looks' folder (an eyes/ copy)")
    n.add_argument("--look-days", nargs="*", default=None, help="tables look: only these days (YYYYmmdd)")
    n.add_argument("--look-since", default=None, help="tables look: only looks with a stamp after this one")
    n.add_argument("--no-run", action="store_true")
    for p in (n, r := sub.add_parser("run")):
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--hours", type=float, default=None, help="stop handing out tasks after this long")
    r.add_argument("job")
    s = sub.add_parser("status")
    s.add_argument("job")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(_job(a.job)), indent=1))
        return 0
    if a.cmd == "new":
        looks, lroot = [], None
        if "look" in a.tables:
            if not a.looks_root:
                ap.error("tables look needs --looks-root")
            lroot = str(Path(a.looks_root).expanduser().resolve())
            looks = [r for r in find_looks(lroot, a.look_days) if not a.look_since or look_stamp(r) > a.look_since]
            if not looks:
                print(f"[dream] no usable looks in {lroot}" + (f" after {a.look_since}" if a.look_since else ""))
                return 3
        d = new_job({"n_tasks": a.tasks, "seed0": a.seed0, "tables": a.tables, "items_per_table": a.items,
                     "draws": a.draws, "exclude_kinds": a.exclude_kinds, "library": a.library,
                     "looks_root": lroot, "looks": looks}, a.root)
        print(d)
        if a.no_run:
            return 0
    else:
        d = _job(a.job)
    until = time.time() + a.hours * 3600 if a.hours else None
    print(json.dumps(run_job(d, a.workers, a.limit, until)))
    return 0


def _job(ref: str) -> Path:
    p = Path(ref).expanduser()
    return p if (p / "spec.json").is_file() else job_root() / ref


if __name__ == "__main__":
    sys.exit(main())
