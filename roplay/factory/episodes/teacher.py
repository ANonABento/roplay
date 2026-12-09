"""The planner as teacher: pick-and-place episodes in the twin, recorded for a student, and the factory stage.

One episode = one item on one table, in a fresh twin of that table, exactly the A3 bench's run
(`roplay.sim.grasp_bench.run_table` -> `roplay.sim.rehearse.rehearse`: look -> pick -> drop in the bin ->
home, under the clearance gate), with an `EpisodeRecorder` as the rehearsal's `viewer` (its attach hook hands
over the twin's robot and skills; the recorder only reads). Failures are kept and labelled
(`ok`, `label` = the bench's reason bucket, the final Receipt), never dropped.

    from roplay.factory.episodes.teacher import record_teacher_episodes
    stats = record_teacher_episodes("/tmp/ds", episodes=3, seed0=0)

Factory stage (`--impl teacher=roplay.factory.episodes.teacher:PlannerTeacher`), options from the spec's
`stage_options["teacher"]`:
    episodes (4)        how many episodes (items) to record, walking seeds seed0, seed0+1, ... item by item
    seed0 (0)           first table seed
    tables ("demo")     "random": random_tabletop(seed) (bin anywhere, even on the floor: tests the planner's limits);
                        "demo": the real demo table + bin with random items (grasp_bench.demo_table)
    items_per_seed (0)  at most this many items per table (0: all of them)
    kinds ([])          item kinds random_tabletop may draw (empty: all)
    fps (10), cameras (true), depth (true), shadows (true: colour images with shadows, ~4x the render time)
    image_size (null)   null: head 200x320, wrists 264x320 (AgiBot World's converter's sizes); "HxW" or [h, w]:
                        all three colour cameras at that size (192x320: what RLDX-1.1 takes without resizing)
    image_fit ("squash") how a size of another aspect is reached: "squash" (whole view) | "crop" (centre)
    min_success (0.5)   the gate: at least this fraction of the episodes succeeded (MIN_SUCCESS)
    prior (false)       the grip prior: false = none (deterministic); true = the bench default (the real
                        robot's grip log, if any)
    torso (false)       let the torso lean / change its crouch per item (grasp_bench --torso: rehearse(torso=True));
                        the waist joints are in the 21-d state / action either way

Each episode's meta also holds `judge` (roplay.factory.episodes.check.judge_state: item in the bin, nothing else
knocked), the state check the factory gate scores students and the teacher on.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from roplay.factory.episodes.check import in_bin, judge_state  # noqa: F401 -- in_bin: replay.py imports it here
from roplay.factory.episodes.recorder import DEFAULT_FPS, EpisodeRecorder, parse_image_size
from roplay.factory.stage import Stage, StageResult
from roplay.storage.schemas import Receipt

TOOL = "pick_place"
TABLES = ("demo", "random")
# the share of runs the planner must complete to be worth building on: the teacher stage's gate, and the planner
# route's bar for registering the planner itself (roplay.factory.planner.gate)
MIN_SUCCESS = 0.5


def task_words(kind: str) -> str:
    """The task line, in AgiBot World's converter's phrasing (abw_to_lerobot.py)."""
    return f"Pick up the {kind.replace('_', ' ')} and put it into the bin."


def stance_for(tables: str = "demo"):
    """(start_joints, arms) the robot has at a kind of table, as grasp_bench.run_table sets them: the real crouch
    and the right arm at the demo table; the twin's ready pose and every arm at a random one."""
    if tables == "demo":
        from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

        return _snapshot_joints(SNAPSHOT), ["right"]
    if tables != "random":
        raise ValueError(f"tables {tables!r}: {' | '.join(TABLES)}")
    return None, None


def tables_for(seed: int, tables: str = "demo", kinds: Optional[Sequence[str]] = None):
    """(TabletopMeas, start_joints, arms) of a seed, as grasp_bench.run_table builds them."""
    start, arms = stance_for(tables)
    if tables == "demo":
        from roplay.sim.grasp_bench import demo_table

        return demo_table(seed, start), start, arms
    from roplay.sim.tabletop import random_tabletop

    return random_tabletop(seed, kinds=list(kinds) if kinds else None), start, arms


def task_items(meas, tables: str, kinds: Optional[Sequence[str]] = None) -> List[str]:
    """The items of a table a task is run on. A demo table keeps its own item draw, so with `kinds` given only
    those are the task's (the rest is clutter); a random table was drawn from `kinds` already."""
    return [i.name for i in meas.items if tables != "demo" or not kinds or i.kind in kinds]


def episode_receipt(out: Dict[str, Any], item: str) -> Receipt:
    """The episode's final Receipt from a rehearsal's out: done only if the whole pick-and-place passed
    (pick, drop, home, clearance gate); else the first thing that went wrong, its status and stage."""
    from roplay.sim.grasp_bench import reason

    pick, drop = out.get("pick") or {}, out.get("drop") or {}
    data = {"label": reason(out), "hits": out.get("hits", []), "pick": pick or None, "drop": drop or None,
            "home_ok": out.get("home_ok"), "t_sim_s": out.get("t_sim_s"), "grip": (pick.get("data") or {}).get("grip")}
    say = str(out.get("why", ""))
    if out.get("ok"):
        return Receipt(tool=TOOL, args={"item": item}, status="done", say=f"{item} in the bin, home.", data=data)
    for r in (pick, drop):
        if r and r.get("status") not in (None, "done"):
            return Receipt(tool=TOOL, args={"item": item}, status=r["status"], say=say,
                           stage=f"{'pick' if r is pick else 'drop'}:{r.get('stage') or '?'}", data=data)
    if out.get("hits"):
        stage = "gate"
    elif out.get("home_ok") is False:
        stage = "home"
    elif "not on the table" in say:
        stage = "look"
    elif out.get("safety_refused"):
        stage = "safety"
    else:
        stage = "other"
    status = "stopped" if say.startswith("stopped") else "failed"
    return Receipt(tool=TOOL, args={"item": item}, status=status, say=say, stage=stage, data=data)


def run_teacher_episode(meas, item: str, *, seed: int, tables: str = "demo", start_joints=None, arms=None,
                        fps: float = DEFAULT_FPS, cameras: bool = True, depth: bool = True, shadows: bool = True,
                        prior: Any = False, torso: bool = False, image_size=None,
                        image_fit: str = "squash") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Record one planner pick-and-place: (arrays, meta). Never raises for the run's own trouble: a crash is a
    failed episode with its reason (as the bench counts it)."""
    from roplay.sim.rehearse import rehearse

    it = meas.item(item)
    rec = EpisodeRecorder(fps=fps, cameras=cameras, depth=depth, item=item, shadows=shadows, image_size=image_size,
                          image_fit=image_fit)
    t0 = time.perf_counter()
    try:
        out = rehearse(meas, item, start_joints=start_joints, arms=arms, viewer=rec, torso=bool(torso),
                       **({} if prior is True else {"prior": prior}))
    except Exception as e:  # noqa: BLE001 -- kept as a failure with its reason
        out = {"item": item, "ok": False, "why": f"crash: {type(e).__name__}: {e}"[:200]}
    wall = time.perf_counter() - t0
    if not len(rec):
        rec.detach()
        raise RuntimeError(f"{item} (seed {seed}): nothing recorded (the rehearsal never built its twin)")
    judge = judge_state(rec.r, item, rec.world0)  # (the twin after rehearse's own 0.3 s settle)
    rec.detach()
    arrays = rec.arrays()
    rc = episode_receipt(out, item)
    meta = {"task": task_words(it.kind), "item": item, "kind": it.kind, "seed": int(seed), "tables": tables,
            "start_joints": start_joints, "arms": arms, "ok": rc.ok, "label": rc.data["label"],
            "receipt": rc.model_dump(), "fps": fps, "duration_s": float(arrays["timestamp"][-1]),
            "wall_s": round(wall, 2), "render_s": round(rec.render_s, 2), "record_s": round(rec.sample_s, 2),
            "cameras": cameras, "depth": depth, "shadows": shadows, "torso": bool(torso), "judge": judge}
    return arrays, meta


def record_teacher_episodes(root: str | Path, episodes: int = 4, seed0: int = 0, tables: str = "demo",
                            items_per_seed: int = 0, kinds: Sequence[str] = (), fps: float = DEFAULT_FPS,
                            cameras: bool = True, depth: bool = True, shadows: bool = True, prior: Any = False,
                            torso: bool = False, image_size=None, image_fit: str = "squash", fresh: bool = False,
                            max_seeds: int = 1000, progress: Optional[Callable[[Dict], None]] = None) -> Dict[str, Any]:
    """Record `episodes` episodes into the dataset at `root` (resumes one made with the same settings).
    Returns the counts, the success rate, the failures by label, and the timings."""
    from roplay.factory.episodes.dataset import EpisodeWriter

    cfg = {"teacher": "roplay.sim.rehearse:rehearse (planner)", "seed0": seed0, "tables": tables,
           "items_per_seed": items_per_seed, "kinds": list(kinds), "cameras": cameras, "depth": depth,
           "shadows": shadows,
           "prior": prior if isinstance(prior, bool) else str(prior)}
    if torso:  # (only when set: a dataset made before the option resumes unchanged)
        cfg["torso"] = True
    image_size = parse_image_size(image_size) if isinstance(image_size, str) else image_size
    if image_size is not None:  # (same: only when set)
        cfg["image_size"], cfg["image_fit"] = image_size, image_fit
    w = EpisodeWriter(root, fps, cfg, fresh=fresh)
    done = w.done()
    seed = seed0
    while len(w.episodes) < episodes and seed < seed0 + max_seeds:
        meas, start, arms = tables_for(seed, tables, kinds)
        names = task_items(meas, tables, kinds)[: items_per_seed or None]
        for name in names:
            if len(w.episodes) >= episodes:
                break
            if (seed, name) in done:
                continue
            arrays, meta = run_teacher_episode(meas, name, seed=seed, tables=tables, start_joints=start, arms=arms,
                                               fps=fps, cameras=cameras, depth=depth, shadows=shadows, prior=prior,
                                               torso=torso, image_size=image_size, image_fit=image_fit)
            line = w.add(arrays, {**meta, "kinds": list(kinds)})
            if progress is not None:
                progress(line)
        seed += 1
    return summarise(w.episodes)


def summarise(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    ok = sum(bool(e.get("ok")) for e in eps)
    labels: Dict[str, int] = {}
    for e in eps:
        if not e.get("ok"):
            labels[e.get("label", "?")] = labels.get(e.get("label", "?"), 0) + 1
    mean = lambda k: round(sum(float(e.get(k) or 0) for e in eps) / n, 2) if n else None  # noqa: E731
    judged = [e for e in eps if isinstance(e.get("judge"), dict)]
    return {"episodes": n, "ok": ok, "success_rate": round(ok / n, 3) if n else 0.0, "failures": labels,
            "state_ok": sum(bool(e["judge"]["ok"]) for e in judged) if judged else None,
            "frames": sum(int(e["length"]) for e in eps), "bytes": sum(int(e.get("bytes", 0)) for e in eps),
            "mean_wall_s": mean("wall_s"), "mean_render_s": mean("render_s"), "mean_bytes": mean("bytes"),
            "mean_duration_s": mean("duration_s")}


class PlannerTeacher(Stage):
    """The factory's teacher slot on the sim and planner routes: planner pick-and-place episodes in the twin.
    On the planner route nothing is trained on them: they are the evidence that the planner does the task on the
    job's tables, and a dataset for later."""

    name = "teacher"
    needs = ("sim_build",)
    routes = frozenset({"sim", "planner"})
    version = "3"  # 3: tables and kinds from a real sim build's outputs; 2: torso option, the judge in each episode's meta

    def run(self, job) -> StageResult:
        o = job.options(self.name)
        n = int(o.get("episodes", 4))
        need = float(o.get("min_success", MIN_SUCCESS))
        root = job.stage_dir(self.name) / "dataset"
        sb = (job.result("sim_build").outputs if job.result("sim_build") else {}) or {}
        # the scene recipe a real sim build passed on (tables + the task's item kinds); the options override it
        tables = str(o.get("tables") or sb.get("tables") or "demo")
        stats = record_teacher_episodes(
            root, episodes=n, seed0=int(o.get("seed0", 0)), tables=tables,
            items_per_seed=int(o.get("items_per_seed", 0)), kinds=list(o.get("kinds") or sb.get("kinds") or []),
            fps=float(o.get("fps", DEFAULT_FPS)), cameras=bool(o.get("cameras", True)),
            depth=bool(o.get("depth", True)), shadows=bool(o.get("shadows", True)),
            prior=bool(o.get("prior", False)), torso=bool(o.get("torso", False)),
            image_size=o.get("image_size"), image_fit=str(o.get("image_fit", "squash")), fresh=True)
        files = ["dataset/meta/info.json", "dataset/meta/episodes.jsonl", "dataset/meta/tasks.jsonl"]
        out = {"dataset": "dataset", "format": "roplay_episodes/1", **stats, "min_success": need,
               "tables": tables, "torso": bool(o.get("torso", False))}
        fails = ", ".join(f"{k} x{v}" for k, v in stats["failures"].items()) or "none"
        line = (f"{stats['ok']}/{stats['episodes']} teacher episodes succeeded ({100 * stats['success_rate']:.0f} %, "
                f"gate {100 * need:.0f} %); failures kept and labelled: {fails}")
        if stats["episodes"] < n:
            return StageResult(verdict="fail", reason=f"only {stats['episodes']} of {n} episodes recorded; " + line,
                               outputs=out, files=files)
        return StageResult(verdict="pass" if stats["success_rate"] >= need - 1e-9 else "fail", reason=line,
                           outputs=out, files=files)
