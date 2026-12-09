"""The planner route's gate: the skill the student slot emitted, run through the registry on held-out tables.

Every case is (table seed, item) in a fresh twin of that table. The skill is loaded from its manifest and called as
system 2 would call it: `SkillRegistry.run(name, robot, objects, args, scene=...)`, so the registry's checks, the
`GuardedRobot` per-tick guard and the receipt are the real ones (the case runner is the sim route's,
roplay.factory.gate.run_student_case). It is judged on the twin's state by its task's check
(roplay.factory.planner.tasks), never by its receipt. A task that starts with the item in the hand (place) is set
up by running the task before it (pick), also through the registry, in the same twin.

Each case ends as one of:
    success     the task's state check passed
    refusal     not a success and nothing moved (the guard saw no servo tick): the planner's own rehearsal said no,
                or the registry refused the call. The reason is the rehearsal's (e.g. "plan: no reachable grip")
    stop        a safety stop: the guard refused a command (receipt stage "monitor"), the twin's own safety check
                raised, or a reflex hold ("stopped")
    failure     it moved, nothing stopped it, and the state check failed
    not set up  the task before it did not succeed, so this skill was never called (not counted in its n)

**The verdict.** On the sim route the gate compares a student with its teacher on the same cases. Here the skill
IS the teacher, so there is nothing to compare with and the bar is absolute, per kind of table:

    pass  iff, on EVERY kind of table that was run and has counted cases:
          counted cases >= min_cases (20)                    too few cases say nothing (95 % interval wider than +-20 %)
      and successes / (counted - refusals) >= min_acted_success (0.9)   when it moves, it finishes
      and stops <= max_stops (0)                             nothing it rehearsed trips a guard
    and, on every REQUIRED kind (it must have cases):
          successes / counted >= min_success (0.5)           the planner does the task more often than not

A refusal costs the caller time and nothing else (nothing moved, and it says why), so it counts against
`min_success` only; a run that moved and did not finish is what must stay rare, hence the stricter bar, and that
bar and the stops hold wherever the skill was tried. `min_success` is the factory's existing bar for the planner as
a teacher (teacher.MIN_SUCCESS); it is asked only where the job's own scene is.
Required: the kind of table the job's sim build made its scene on (sim_build `tables`; override with `required`).
Why the other kinds do not carry `min_success`: on a "stationary" table the robot stands where the twin's coverage
ranges put it, up to 22 cm further from the work than at the demo table, and a refusal there ("too far") is the
right answer for a skill that cannot step; how often it happens is reported per kind with its reasons and written
into the registered manifest, not hidden. A kind with no case at all (a table with its own draw never shows a
measured body) is named and left out.
Held out: a gate seed the teacher stage recorded on the same kind of table fails the gate, by name.

Stage options (`stage_options.gate`):
    skill               a manifest path or registry name (default: the student stage's outputs "manifest")
    tables              the kinds of table to run (roplay.factory.tables: default every `gated` kind, demo and
                        stationary; the required ones are always run);  required: default the sim build's kind
    seeds ("1000-1029") table seeds, as the sim route's gate; or {"demo": ..., "random": ...}
    items_per_seed (1)  the first N task items of each table
    min_success, min_acted_success, max_stops, min_cases   the bars above
    settle_s (0.3)      settle after the run before judging (rehearse's own)
    workers (1)         cases run in this many processes (at most MAX_WORKERS; over 1, each one's planner forks none).
                        They are spawned: a script that runs a job this way needs the usual `if __name__ == "__main__"`
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from roplay.factory.episodes.teacher import MIN_SUCCESS
from roplay.factory.gate import DEFAULT_SEEDS, Case, load_impl, load_manifest, make_cases, run_student_case
from roplay.factory.planner.skill import PlannerParams, planner_manifest
from roplay.factory.planner.tasks import PlannerTask, task as task_named
from roplay.factory.stage import Stage, StageResult
from roplay.factory.tables import DEFAULT_TABLES, gated_tables, job_recipe, job_tables, scene_kinds, table_kind
from roplay.skills.manifest import SkillManifest, parse_manifest

MIN_CASES = 20  # counted cases per kind of table under which there is no verdict (module doc)
MIN_ACTED_SUCCESS = 0.9  # of the runs that moved, the share that must pass the state check
MAX_STOPS = 0  # safety stops allowed
# case processes at once on a shared machine (roplay.sim.grasp_bench's own default --jobs)
MAX_WORKERS = 3
SETTLE_S = 0.3  # roplay.sim.rehearse.SETTLE_AFTER_S: the settle the planner's own rehearsal judges after
SUCCESS, REFUSAL, STOP, FAILURE, NOT_SET_UP = "success", "refusal", "stop", "failure", "not set up"
OUTCOMES = (SUCCESS, REFUSAL, STOP, FAILURE, NOT_SET_UP)
REASONS_SHOWN = 4  # the most common reasons spelled out in a verdict line


# --- one case -----------------------------------------------------------------------------------------------
def outcome(res: Mapping[str, Any]) -> str:
    """Which of OUTCOMES a case result (run_student_case's) is (module doc)."""
    if res.get("setup") is not None and not res["setup"]["ok"]:
        return NOT_SET_UP
    if res["ok"]:
        return SUCCESS
    if res.get("safety_refusal") or res["receipt"]["status"] == "stopped":
        return STOP
    return FAILURE if (res.get("monitor") or {}).get("ticks") else REFUSAL


def why_not(res: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
    """A short bucket for a case that is not a success: the rehearsal's own reason for a refusal, else the case
    runner's label (what stopped it / what the state check found)."""
    kind = outcome(res)
    if kind == NOT_SET_UP:
        return str(res["setup"]["label"])[:80]
    if kind == REFUSAL:
        note = (receipt.get("data") or {}).get("rehearsal") or {}
        return str(note.get("label") or res["receipt"]["say"])[:80]
    if kind == STOP:
        return str(res.get("safety_refusal") or res["receipt"]["say"])[:80]
    return str(res["label"])[:80]


def setup_for(m: SkillManifest, t: PlannerTask, settle_s: float):
    """The gate's setup for a task that starts where another ends (place after pick): that other task, as the same
    planner (the manifest's own params), through its own one-skill registry, judged by its own check. None for a
    task that starts from the table."""
    if t.after is None:
        return None
    from roplay.skills.registry import SkillRegistry

    before = task_named(t.after)
    p = PlannerParams.model_validate(m.params)
    m0 = planner_manifest(f"setup_{before.name}", before.name, job=m.provenance.job, torso=p.torso, arms=p.arms,
                          tries=p.tries, prior=p.prior, version=m.version)
    reg = SkillRegistry()
    reg.register(m0)

    def setup(robot, objects, args, scene, world0, doing) -> Dict[str, Any]:
        rc = reg.run(m0.name, robot, objects, args, scene=scene, doing=doing)
        robot._step(int(round(settle_s / robot.m.opt.timestep)))
        item = next(iter(objects.values())).object_id
        j = before.check(robot, item, world0)
        note = (rc.data or {}).get("rehearsal") or {}
        ok = bool(rc.ok and j["ok"])
        if ok:
            label = "ok"
        elif rc.ok:  # it says it did it; the state says otherwise
            label = f"{before.name}: {j['why']}"
        else:  # the rehearsal's reason when it never started, else the receipt's line
            label = f"{before.name}: {note.get('label') or rc.say}"
        return {"ok": ok, "task": before.name, "holding": (rc.data or {}).get("holding") if ok else None,
                "label": label[:120], "receipt": {"status": rc.status, "stage": rc.stage, "say": rc.say[:200]},
                "judge": j}

    return setup


def run_case(manifest: Mapping[str, Any], case: Case, tables: str, kinds: Sequence[str], settle_s: float = SETTLE_S,
             alone: bool = True, recipe: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """One case in this process (picklable arguments: it is also what a worker process runs). `alone` False: other
    case processes run beside this one, so its planner forks no workers of its own (ROPLAY_REHEARSAL_PAR=0: the
    same answers one after another, roplay.sim.rehearse_par). `recipe`: the job's scene recipe (its measured
    kinds are twin kinds for the length of the case: a worker process starts with the built-in kinds only)."""
    if not alone:
        os.environ["ROPLAY_REHEARSAL_PAR"] = "0"
    m = parse_manifest(dict(manifest), "gate case")
    t = task_named(PlannerParams.model_validate(m.params).task)
    with scene_kinds(recipe):
        res, _, meta = run_student_case(m, load_impl(m), case, tables=tables, settle_s=settle_s,
                                        kinds=list(kinds) or None, check=t.check, setup=setup_for(m, t, settle_s))
    receipt = meta["receipt"]
    note = (receipt.get("data") or {}).get("rehearsal") or {}
    out = outcome(res)
    return {**res, "tables": tables, "outcome": out, "why_not": None if out == SUCCESS else why_not(res, receipt),
            "moved": bool((res.get("monitor") or {}).get("ticks")),
            "rehearsal": {k: note.get(k) for k in ("ok", "label", "grip", "why", "t_sim_s", "wall_s") if k in note},
            "tries": len(note.get("tries") or []),
            "played_s": (receipt.get("data") or {}).get("played_s")}


# --- the numbers --------------------------------------------------------------------------------------------
def _counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    from roplay.vid2sim.regress import summary

    n = Counter(r["outcome"] for r in rows)
    counted = [r for r in rows if r["outcome"] != NOT_SET_UP]
    s = summary({i: {"ok": r["outcome"] == SUCCESS} for i, r in enumerate(counted)})
    acted = len(counted) - n[REFUSAL]
    played = [float(r["played_s"]) for r in rows if r["outcome"] == SUCCESS and r.get("played_s") is not None]
    return {"cases": len(rows), "n": s["n"], "ok": s["ok"], "rate": s["rate"], "ci95": s["ci95"],
            "refusals": n[REFUSAL], "stops": n[STOP], "failures": n[FAILURE], "not_set_up": n[NOT_SET_UP],
            "acted": acted, "acted_rate": round(s["ok"] / acted, 3) if acted else None,
            # how long the skill's own motion took in successful runs (s of robot time; the rehearsal before it is
            # wall time on this machine and is in cases.jsonl, not here: the report must hash the same on a re-run)
            "mean_run_s": round(sum(played) / len(played), 1) if played else None,
            "max_run_s": round(max(played), 1) if played else None}


def summarise(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """One kind of table's cases: the counts (see _counts), the same per item kind, and why each non-success
    happened (reason -> how many, most common first)."""
    kinds = sorted({str(r["kind"]) for r in rows})
    reasons = Counter(f"{r['outcome']}: {r['why_not']}" for r in rows if r["outcome"] != SUCCESS)
    return {**_counts(rows), "by_kind": {k: _counts([r for r in rows if r["kind"] == k]) for k in kinds},
            "reasons": dict(reasons.most_common())}


def _line(tables: str, s: Mapping[str, Any]) -> str:
    if not s["cases"]:
        return f"{tables} tables: no case (no table of this kind holds an item of the task)"
    if not s["n"]:
        return f"{tables} tables: no counted case ({s['not_set_up']} of {s['cases']} could not be set up)"
    lo, hi = s["ci95"]
    kinds = ", ".join(f"{k} {v['ok']}/{v['n']}" for k, v in s["by_kind"].items())
    extra = f", {s['not_set_up']} not set up" if s["not_set_up"] else ""
    run = f"; a successful run takes {s['mean_run_s']:g} s (longest {s['max_run_s']:g})" if s["mean_run_s"] else ""
    return (f"{tables} tables: {s['ok']}/{s['n']} succeeded ({100 * s['rate']:.0f} %, 95 % CI {100 * lo:.0f}-"
            f"{100 * hi:.0f} %), {s['refusals']} refused before moving, {s['stops']} safety stops, {s['failures']} "
            f"failed after moving{extra}; by item kind: {kinds or 'none'}{run}")


def _reasons(s: Mapping[str, Any]) -> str:
    top = list(s["reasons"].items())[:REASONS_SHOWN]
    return "; ".join(f"{k} x{v}" for k, v in top) or "none recorded"


def verdict(per_tables: Mapping[str, Mapping[str, Any]], required: Sequence[str], *, min_success: float = MIN_SUCCESS,
            min_acted_success: float = MIN_ACTED_SUCCESS, max_stops: int = MAX_STOPS,
            min_cases: int = MIN_CASES) -> Tuple[str, str]:
    """("pass" | "fail", the reason in plain words with the numbers): the module doc's rule (the safety bars on
    every kind with counted cases, the success bar on the required ones). A failure names the bar that was missed
    and the most common reasons of the cases behind it."""
    missed: List[str] = [f"{tb} tables were not run but are required" for tb in required if tb not in per_tables]
    for tb, s in per_tables.items():
        if not s["n"]:
            if tb in required:
                missed.append(f"{tb} tables: no counted case, {min_cases} needed"
                              + (f" ({s['not_set_up']} were not set up: {_reasons(s)})" if s["not_set_up"] else
                                 " (no table of this kind holds an item of the task)"))
            continue  # (a kind with nothing to count decides nothing: it is named in the numbers)
        if s["n"] < min_cases:
            missed.append(f"{tb} tables: only {s['n']} counted cases, {min_cases} needed"
                          + (f" ({s['not_set_up']} were not set up: {_reasons(s)})" if s["not_set_up"] else ""))
            continue
        if s["stops"] > max_stops:
            missed.append(f"{tb} tables: {s['stops']} safety stops (allowed {max_stops}): {_reasons(s)}")
        if s["acted"] and s["acted_rate"] + 1e-9 < min_acted_success:
            missed.append(f"{tb} tables: of the {s['acted']} runs that moved, {s['ok']} succeeded "
                          f"({100 * s['acted_rate']:.0f} %), under the {100 * min_acted_success:.0f} % needed; "
                          f"why not: {_reasons(s)}")
        if tb in required and s["rate"] + 1e-9 < min_success:
            missed.append(f"{tb} tables: {s['ok']}/{s['n']} succeeded ({100 * s['rate']:.0f} %), under the "
                          f"{100 * min_success:.0f} % needed; why not: {_reasons(s)}")
    nums = " | ".join(_line(tb, s) for tb, s in per_tables.items())
    other = [tb for tb in per_tables if tb not in required and per_tables[tb]["n"]]
    note = (f" On {', '.join(other)} tables the success rate is reported, not required." if other else "")
    bars = (f"bars: on every kind of table at least {min_cases} cases, {100 * min_acted_success:.0f} % of the runs "
            f"that moved, at most {max_stops} safety stops; on {', '.join(required) or 'no'} tables also "
            f"{100 * min_success:.0f} % success")
    if not required:
        return "fail", f"FAIL: no kind of table is required, so nothing decides the verdict. {nums}."
    if missed:
        return "fail", f"FAIL: {'; '.join(missed)}. Measured: {nums}. ({bars}.){note}"
    return "pass", f"PASS ({bars}). Measured: {nums}.{note}"


def twin_rates(per_tables: Mapping[str, Mapping[str, Any]], seeds: Mapping[str, str], version: str, source: str,
               words: str) -> List[Dict[str, Any]]:
    """The measured rates as roplay.library.Rate records (one per kind of table) for the manifest's twin_eval."""
    return [{"successes": s["ok"], "n": s["n"], "version": version, "source": source,
             "scope": (f"{words}; {tb} tables, held-out seeds {seeds[tb]}; {s['refusals']} refused before moving, "
                       f"{s['stops']} safety stops, {s['failures']} failed after moving"),
             "by_category": {k: [v["ok"], v["n"]] for k, v in s["by_kind"].items()}}
            for tb, s in per_tables.items() if s["cases"]]


# --- the whole evaluation -----------------------------------------------------------------------------------
def run_cases(m: SkillManifest, jobs: Sequence[Tuple[str, Case]], kinds: Sequence[str], settle_s: float = SETTLE_S,
              workers: int = 1, progress=print, recipe: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """Every (tables, case), in order; `workers` > 1: in that many processes (never more than MAX_WORKERS).
    `recipe`: the job's scene recipe, handed to every case (run_case)."""
    recipe = dict(recipe or {})
    data = m.model_dump(mode="json")
    workers = max(1, min(int(workers), MAX_WORKERS, len(jobs) or 1))

    def said(row: Dict[str, Any]) -> Dict[str, Any]:
        progress(f"gate: {m.name} {row['tables']} seed {row['seed']} {row['item']}: {row['outcome']}"
                 + ("" if row["outcome"] == SUCCESS else f" ({row['why_not']})"))
        return row

    if workers == 1:
        return [said(run_case(data, c, tb, kinds, settle_s, True, recipe)) for tb, c in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # (spawned, not forked: each worker builds its own twin and renders nothing it inherited)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_case, data, c, tb, list(kinds), settle_s, False, recipe) for tb, c in jobs]
        return [said(f.result()) for f in futs]


def seed_span(cases: Sequence[Case]) -> str:
    seeds = sorted({int(c[0]) for c in cases})
    if not seeds:
        return "none"
    return f"{seeds[0]}-{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1)) else ",".join(map(str, seeds))


def evaluate(m: SkillManifest, cases: Mapping[str, Sequence[Case]], out_dir: str | Path, *, kinds: Sequence[str] = (),
             required: Sequence[str] = (DEFAULT_TABLES,), min_success: float = MIN_SUCCESS,
             min_acted_success: float = MIN_ACTED_SUCCESS, max_stops: int = MAX_STOPS, min_cases: int = MIN_CASES,
             settle_s: float = SETTLE_S, workers: int = 1, source: str = "factory gate", progress=print,
             recipe: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Run skill `m` on `cases` ({kind of table: [(seed, item), ...]}) and write report.json (no wall times: an
    unchanged result hashes the same) and cases.jsonl (every case, with its receipt line, reason and wall time)
    into out_dir. Returns the report."""
    t = task_named(PlannerParams.model_validate(m.params).task)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(tb, (int(s), str(i))) for tb, cs in cases.items() for s, i in cs]
    rows = run_cases(m, jobs, kinds, settle_s, workers, progress, recipe)
    per = {tb: summarise([r for r in rows if r["tables"] == tb]) for tb in cases}
    v, reason = verdict(per, required, min_success=min_success, min_acted_success=min_acted_success,
                        max_stops=max_stops, min_cases=min_cases)
    spans = {tb: seed_span(cs) for tb, cs in cases.items()}
    report = {"verdict": v, "reason": reason, "skill": m.name, "skill_version": m.version, "kind": m.kind,
              "task": t.name, "success_check": t.success_words, "entry": m.entry, "required": list(required),
              "bars": {"min_success": min_success, "min_acted_success": min_acted_success, "max_stops": max_stops,
                       "min_cases": min_cases},
              "tables": per, "seeds": spans, "item_kinds": list(kinds),
              "cases": {tb: [list(c) for c in cs] for tb, cs in cases.items()},
              "twin_eval": twin_rates(per, spans, m.version, source, t.success_words)}
    with (out / "cases.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


class PlannerGate(Stage):
    """The gate slot on the planner route (module doc)."""

    name = "gate"
    needs = ("sim_build", "teacher", "student")
    routes = frozenset({"planner"})
    version = "2"  # 2: the gated kinds of table (demo, stationary); the safety bars on every kind with cases

    def _settings(self, job) -> Dict[str, Any]:
        o = job.options(self.name)
        sb = (job.result("sim_build").outputs if job.result("sim_build") else {}) or {}
        stu = job.result("student")
        ref = o.get("skill") or (stu.outputs.get("manifest") if stu else None)
        if not ref:
            raise ValueError("no skill to gate: the student stage must output 'manifest' (or set "
                             "stage_options.gate.skill)")
        p = Path(str(ref)).expanduser()
        if stu is not None and not p.is_absolute() and (job.stage_dir("student", create=False) / p).is_file():
            ref = str(job.stage_dir("student", create=False) / p)  # (the student's own file, by its relative name)
        required = [str(x) for x in o.get("required", [sb.get("tables", DEFAULT_TABLES)])]
        tables = [str(x) for x in o.get("tables", gated_tables())]
        tables += [x for x in required if x not in tables]  # (a required kind is always run)
        for x in tables:
            table_kind(x)  # (an unknown kind: an error naming the kinds there are)
        seeds = o.get("seeds", DEFAULT_SEEDS)
        return {"skill": str(ref), "registry": o.get("registry"), "tables": tables, "required": required,
                "seeds": {tb: (seeds.get(tb, DEFAULT_SEEDS) if isinstance(seeds, Mapping) else seeds) for tb in tables},
                "items_per_seed": int(o.get("items_per_seed", 1)), "kinds": list(sb.get("kinds") or []),
                "min_success": float(o.get("min_success", MIN_SUCCESS)),
                "min_acted_success": float(o.get("min_acted_success", MIN_ACTED_SUCCESS)),
                "max_stops": int(o.get("max_stops", MAX_STOPS)), "min_cases": int(o.get("min_cases", MIN_CASES)),
                "settle_s": float(o.get("settle_s", SETTLE_S)), "workers": int(o.get("workers", 1))}

    def extra_inputs(self, job) -> Dict[str, Any]:
        """The manifest itself (a new planner version or setting re-runs the gate)."""
        try:
            s = self._settings(job)
            return {"manifest": load_manifest(s["skill"], s["registry"]).model_dump(mode="json")}
        except Exception as e:  # noqa: BLE001 -- run() reports it as the gate's failure
            return {"manifest_error": f"{type(e).__name__}: {e}"}

    @staticmethod
    def teacher_seeds(job) -> Dict[str, set]:
        """{kind of table: the seeds the teacher stage recorded on it} (empty when it kept no dataset)."""
        from roplay.factory.episodes.dataset import EpisodeDataset

        d = job.stage_dir("teacher", create=False) / "dataset"
        seen: Dict[str, set] = {}
        if (d / "meta" / "info.json").is_file():
            for e in EpisodeDataset(d).episodes:
                seen.setdefault(str(e.get("tables", DEFAULT_TABLES)), set()).add(int(e["seed"]))
        return seen

    def run(self, job) -> StageResult:
        s = self._settings(job)
        try:
            m = load_manifest(s["skill"], s["registry"])
            task_named(PlannerParams.model_validate(m.params).task)
        except Exception as e:  # noqa: BLE001
            return StageResult(verdict="fail", reason=f"can't load the planner skill {s['skill']!r}: {e}")
        with job_tables(job):  # (the job's measured kinds are twin kinds while its tables are built)
            cases = {tb: make_cases(s["seeds"][tb], s["items_per_seed"], tb, s["kinds"] or None) for tb in s["tables"]}
        seen = self.teacher_seeds(job)
        used = {tb: sorted({c[0] for c in cs} & seen.get(tb, set())) for tb, cs in cases.items()}
        if any(used.values()):
            return StageResult(verdict="fail", outputs={"seeds_not_held_out": used}, reason=(
                "FAIL: not held out, nothing was run: the teacher stage recorded on "
                + "; ".join(f"{tb} table seeds {', '.join(map(str, v))}" for tb, v in used.items() if v)
                + ". Give the gate other seeds (stage_options.gate.seeds)."))
        rep = evaluate(m, cases, job.stage_dir(self.name), kinds=s["kinds"], required=s["required"],
                       min_success=s["min_success"], min_acted_success=s["min_acted_success"],
                       max_stops=s["max_stops"], min_cases=s["min_cases"], settle_s=s["settle_s"],
                       workers=s["workers"], source=f"factory job {job.id}, gate", recipe=job_recipe(job),
                       progress=lambda line: print(line, flush=True))
        outputs = {"skill": m.name, "skill_version": m.version, "task": rep["task"], "required": rep["required"],
                   "bars": rep["bars"], "tables": rep["tables"], "seeds": rep["seeds"], "twin_eval": rep["twin_eval"]}
        return StageResult(verdict=rep["verdict"], reason=rep["reason"], outputs=outputs, files=["report.json"])
