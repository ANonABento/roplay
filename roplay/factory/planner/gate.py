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
a teacher (teacher.MIN_SUCCESS).
Required: the kinds the table data marks `required` (roplay.factory.tables.TABLE_KINDS: demo and stationary, the
tables a robot that stands still is expected to do the task on; decided 12-09); override with `required`. The
other kinds (random) are reported with their reasons and written into the registered manifest, and do not carry
`min_success`.
A required kind that can never hold the job's items does not decide, and the verdict says so by name: a kind with
a draw of its own (demo) never shows a body the sim build measured, so a job on measured items has no case there
however many seeds are run. This is read from the table data (`tables.shown_kinds`: is the item kind in that
kind's draw), never from "no case came out": a required kind that could show the items and has no counted case
still fails the gate. When it can show only some of the job's kinds, its bar is on those and the verdict names
the kinds it leaves out. When no required kind can hold any item of the job, nothing decides: fail.
Held out: a gate seed the teacher stage recorded on the same kind of table fails the gate, by name.

**After the suggested step.** A refusal's receipt may name a stance from which the skill's rehearsal passes
(`stand`, roplay.factory.planner.stand). The gate then runs the case once more as a case of its own: a fresh twin
of the same table as measured from that stance (the robot spawned there: scene data, no base motion), the same
skill through the registry, the same state check. Its result is the row's `after_step`, and each kind of table
reports, beside its own numbers, how many refusals named a stance, how many of those succeeded from it and how
far the steps were ("would succeed after a suggested step of at most X cm"). This column does not enter the
verdict: the bars are on what the skill does from where it stands. It says what a layer that can step would add.
`after_step: false` skips these runs.

**Cases are kept.** A case's row carries `case_key`: a hash of everything its result depends on here (the
manifest, the kind of table, the seed and item, the task's kinds, the settle, the scene recipe, CASE_VERSION). A
re-run of the stage reuses the stored rows whose key still matches and runs only the others, so a change to the
verdict rule re-judges a job without re-running its sweep (`reuse_cases: false` runs everything again). The file
is written every SAVE_EVERY cases while the gate runs, so a run that is stopped or crashes goes on where it was. The key
holds the manifest's `version` (the code state the student stage saw), not today's code: after a planner change
re-run the job with --force, which writes a new manifest and so new keys.

Stage options (`stage_options.gate`):
    skill               a manifest path or registry name (default: the student stage's outputs "manifest")
    tables              the kinds of table to run (roplay.factory.tables: default every `gated` kind, demo and
                        stationary; the required ones are always run);  required: default the kinds marked
                        `required` in the table data (demo, stationary)
    seeds ("1000-1029") table seeds, as the sim route's gate; or {"demo": ..., "random": ...}
    items_per_seed (1)  the first N task items of each table
    min_success, min_acted_success, max_stops, min_cases   the bars above
    settle_s (0.3)      settle after the run before judging (rehearse's own)
    reuse_cases (true)  stored cases whose key matches are not run again ("Cases are kept" above)
    after_step (true)   run a refusal's suggested stance as a case of its own ("After the suggested step" above)
    workers (1)         cases run in this many processes (at most MAX_WORKERS; over 1, each one's planner forks none).
                        They are spawned: a script that runs a job this way needs the usual `if __name__ == "__main__"`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from roplay.factory.episodes.teacher import MIN_SUCCESS
from roplay.factory.gate import DEFAULT_SEEDS, Case, load_impl, load_manifest, make_cases, run_student_case
from roplay.factory.planner.skill import PlannerParams, planner_manifest
from roplay.factory.planner.stand import STAND_GRID_M, Step, seen_from
from roplay.factory.planner.tasks import PlannerTask, task as task_named
from roplay.factory.stage import Stage, StageResult
from roplay.factory.tables import (DEFAULT_TABLES, gated_tables, job_recipe, job_tables, required_tables,
                                   scene_kinds, shown_kinds, table_kind)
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
# part of every case's key (module doc, "Cases are kept"): bump when a stored row would no longer be what running
# the case gives (the case runner, the outcome rule, a row's fields)
CASE_VERSION = "2"  # 2: a refusal's cause and suggested stance, and the run from that stance (`after_step`)
CASES_FILE = "cases.jsonl"
# cases run between two writes of cases.jsonl: what a crash or a stopped run loses at most (the next run reuses the
# rest by key). 30: about three minutes of a three-process pick gate
SAVE_EVERY = 30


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
    # (stand_tries 0: a setup that refuses is "not set up"; where it would have worked is the pick job's question)
    m0 = planner_manifest(f"setup_{before.name}", before.name, job=m.provenance.job, torso=p.torso, waist=p.waist,
                          arms=p.arms, tries=p.tries, prior=p.prior, stand_tries=0, version=m.version)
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


def _row(res: Mapping[str, Any], receipt: Mapping[str, Any], tables: str) -> Dict[str, Any]:
    """A case result (run_student_case's) as the gate's row."""
    data = receipt.get("data") or {}
    note = data.get("rehearsal") or {}
    out = outcome(res)
    return {**res, "tables": tables, "outcome": out, "why_not": None if out == SUCCESS else why_not(res, receipt),
            "moved": bool((res.get("monitor") or {}).get("ticks")),
            "rehearsal": {k: note.get(k) for k in ("ok", "label", "grip", "why", "t_sim_s", "wall_s") if k in note},
            "tries": len(note.get("tries") or []), "played_s": data.get("played_s"),
            "cause": data.get("cause"), "stand": data.get("stand")}


def run_case(manifest: Mapping[str, Any], case: Case, tables: str, kinds: Sequence[str], settle_s: float = SETTLE_S,
             alone: bool = True, recipe: Optional[Mapping[str, Any]] = None, after_step: bool = True) -> Dict[str, Any]:
    """One case in this process (picklable arguments: it is also what a worker process runs). `alone` False: other
    case processes run beside this one, so its planner forks no workers of its own (ROPLAY_REHEARSAL_PAR=0: the
    same answers one after another, roplay.sim.rehearse_par). `recipe`: the job's scene recipe (its measured
    kinds are twin kinds for the length of the case: a worker process starts with the built-in kinds only).
    `after_step`: a refusal that names a stance is run once more from that stance (module doc); the row's
    `after_step` holds that run."""
    if not alone:
        os.environ["ROPLAY_REHEARSAL_PAR"] = "0"
    m = parse_manifest(dict(manifest), "gate case")
    t = task_named(PlannerParams.model_validate(m.params).task)
    with scene_kinds(recipe):
        res, _, meta = run_student_case(m, load_impl(m), case, tables=tables, settle_s=settle_s,
                                        kinds=list(kinds) or None, check=t.check, setup=setup_for(m, t, settle_s))
        row = _row(res, meta["receipt"], tables)
        step = (row["stand"] or {}).get("step") if row["outcome"] == REFUSAL else None
        if step and after_step:
            # the same skill, asked for no further stance: this run answers "does it work from there", no more
            m1 = m.model_copy(update={"params": {**m.params, "stand_tries": 0}})
            res1, _, meta1 = run_student_case(m1, load_impl(m1), case, tables=tables, settle_s=settle_s,
                                              kinds=list(kinds) or None, check=t.check,
                                              setup=setup_for(m1, t, settle_s),
                                              scene=lambda meas: seen_from(meas, Step.of(step)))
            r1 = _row(res1, meta1["receipt"], tables)
            row["after_step"] = {"step": step, "dist_m": round(Step.of(step).dist_m, 3),
                                 **{k: r1[k] for k in ("outcome", "why_not", "moved", "played_s", "wall_s", "monitor")}}
    return row


# --- the numbers --------------------------------------------------------------------------------------------
def _after_step(rows: Sequence[Mapping[str, Any]], ok: int, n: int) -> Dict[str, Any]:
    """The "after the suggested step" column of some cases (module doc): refusals that named a stance, how those
    runs ended, the furthest step among the ones that succeeded, and the success rate a skill that could take the
    step would have had on the same cases; `ok_within`: {step size in cm, on the suggestion's grid: successes whose
    step was at most that long} (the "would succeed after a suggested step of at most X cm" numbers). Not part of
    the verdict."""
    named = [r for r in rows if r["outcome"] == REFUSAL and ((r.get("stand") or {}).get("step"))]
    ran = [r["after_step"] for r in named if r.get("after_step")]
    ends = Counter(a["outcome"] for a in ran)
    good = [float(a["dist_m"]) for a in ran if a["outcome"] == SUCCESS]
    sizes = sorted({math.ceil(d / STAND_GRID_M - 1e-6) for d in good})
    return {"named": len(named), "ran": len(ran), "ok": ends[SUCCESS], "refusals": ends[REFUSAL], "stops": ends[STOP],
            "failures": ends[FAILURE], "max_step_m": round(max(good), 3) if good else None,
            "mean_step_m": round(sum(good) / len(good), 3) if good else None,
            "ok_within": {f"{100 * k * STAND_GRID_M:g}": sum(1 for d in good if d <= k * STAND_GRID_M + 1e-6)
                          for k in sizes},
            "ok_with_step": ok + ends[SUCCESS], "rate_with_step": round((ok + ends[SUCCESS]) / n, 3) if n else None}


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
            "after_step": _after_step(rows, s["ok"], s["n"]),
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
            f"failed after moving{extra}; by item kind: {kinds or 'none'}{run}{_step_words(s)}")


def _step_words(s: Mapping[str, Any]) -> str:
    """The "after the suggested step" column of one kind of table, for its line ('' when no refusal named a stance)."""
    a = s.get("after_step") or {}
    if not a.get("named"):
        return ""
    if not a["ran"]:
        return f"; {a['named']} of the refusals name a stance to step to (not run)"
    bad = "".join(f", {a[k]} {w}" for k, w in (("refusals", "refused there too"), ("stops", "safety stops there"),
                                               ("failures", "failed after moving there")) if a[k])
    far = (" (" + ", ".join(f"{n} within {cm} cm" for cm, n in a["ok_within"].items()) + ")") if a["ok"] else ""
    return (f"; after the suggested step: {a['named']} of the {s['refusals']} refusals name a stance, {a['ok']} of "
            f"the {a['ran']} run from it succeed{far}{bad}, which would make {a['ok_with_step']}/{s['n']} "
            f"({100 * a['rate_with_step']:.0f} %) for a robot that can take the step")


def _reasons(s: Mapping[str, Any]) -> str:
    top = list(s["reasons"].items())[:REASONS_SHOWN]
    return "; ".join(f"{k} x{v}" for k, v in top) or "none recorded"


def never_shown(tables: Sequence[str], kinds: Sequence[str]) -> Dict[str, List[str]]:
    """{kind of table: the item `kinds` of the job a table of that kind can never show}, from the table data
    (tables.shown_kinds); kinds of table that can show them all are left out."""
    out = {tb: [k for k in kinds if k not in shown_kinds(tb, kinds)] for tb in tables}
    return {tb: v for tb, v in out.items() if v}


def deciding(required: Sequence[str], item_kinds: Sequence[str] = (),
             not_shown: Optional[Mapping[str, Sequence[str]]] = None) -> Tuple[List[str], List[str]]:
    """(the required kinds of table that decide, sentences for the verdict about the others): a required kind that
    can never show ANY of the job's item kinds decides nothing; one that can show only some is still required, and
    its sentence names the kinds its bar leaves out (module doc)."""
    not_shown = not_shown or {}
    keep, notes = [], []
    for tb in required:
        gone = list(not_shown.get(tb, []))
        if item_kinds and set(gone) >= set(item_kinds):
            notes.append(f"{tb} tables are required but draw their own items and can never show {', '.join(gone)}: "
                         f"no case of this job is possible there, so they do not decide.")
            continue
        keep.append(tb)
        if gone:
            notes.append(f"{tb} tables draw their own items and can never show {', '.join(gone)}: the bar there is "
                         f"on {', '.join(k for k in item_kinds if k not in gone)} only.")
    return keep, notes


def verdict(per_tables: Mapping[str, Mapping[str, Any]], required: Sequence[str], *, min_success: float = MIN_SUCCESS,
            min_acted_success: float = MIN_ACTED_SUCCESS, max_stops: int = MAX_STOPS, min_cases: int = MIN_CASES,
            item_kinds: Sequence[str] = (), not_shown: Optional[Mapping[str, Sequence[str]]] = None) -> Tuple[str, str]:
    """("pass" | "fail", the reason in plain words with the numbers): the module doc's rule (the safety bars on
    every kind with counted cases, the success bar on the required ones). A failure names the bar that was missed
    and the most common reasons of the cases behind it. `item_kinds`, `not_shown` (never_shown's): the job's item
    kinds and those a kind of table can never show; a required kind that can show none of them does not decide and
    is named (deciding)."""
    asked = list(required)
    required, asides = deciding(asked, item_kinds, not_shown)
    aside = "".join(f" {a}" for a in asides)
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
        why = ("no required kind of table can hold an item of this job" if asked else "no kind of table is required")
        return "fail", f"FAIL: {why}, so nothing decides the verdict. {nums}.{aside}"
    if missed:
        return "fail", f"FAIL: {'; '.join(missed)}. Measured: {nums}. ({bars}.){note}{aside}"
    return "pass", f"PASS ({bars}). Measured: {nums}.{note}{aside}"


def twin_rates(per_tables: Mapping[str, Mapping[str, Any]], seeds: Mapping[str, str], version: str, source: str,
               words: str) -> List[Dict[str, Any]]:
    """The measured rates as roplay.library.Rate records (one per kind of table) for the manifest's twin_eval."""
    return [{"successes": s["ok"], "n": s["n"], "version": version, "source": source,
             "scope": (f"{words}; {tb} tables, held-out seeds {seeds[tb]}; {s['refusals']} refused before moving, "
                       f"{s['stops']} safety stops, {s['failures']} failed after moving{_step_words(s)}"),
             "by_category": {k: [v["ok"], v["n"]] for k, v in s["by_kind"].items()}}
            for tb, s in per_tables.items() if s["cases"]]


# --- the whole evaluation -----------------------------------------------------------------------------------
def run_cases(m: SkillManifest, jobs: Sequence[Tuple[str, Case]], kinds: Sequence[str], settle_s: float = SETTLE_S,
              workers: int = 1, progress=print, recipe: Optional[Mapping[str, Any]] = None,
              after_step: bool = True) -> List[Dict[str, Any]]:
    """Every (tables, case), in order; `workers` > 1: in that many processes (never more than MAX_WORKERS).
    `recipe`: the job's scene recipe, handed to every case (run_case), as is `after_step`."""
    recipe = dict(recipe or {})
    data = m.model_dump(mode="json")
    workers = max(1, min(int(workers), MAX_WORKERS, len(jobs) or 1))

    def said(row: Dict[str, Any]) -> Dict[str, Any]:
        a = row.get("after_step")
        progress(f"gate: {m.name} {row['tables']} seed {row['seed']} {row['item']}: {row['outcome']}"
                 + ("" if row["outcome"] == SUCCESS else f" ({row['why_not']})")
                 + (f"; from the stance it named, {100 * a['dist_m']:.0f} cm away: {a['outcome']}" if a else ""))
        return row

    if workers == 1:
        return [said(run_case(data, c, tb, kinds, settle_s, True, recipe, after_step)) for tb, c in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # (spawned, not forked: each worker builds its own twin and renders nothing it inherited)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_case, data, c, tb, list(kinds), settle_s, False, recipe, after_step) for tb, c in jobs]
        return [said(f.result()) for f in futs]


def seed_span(cases: Sequence[Case]) -> str:
    seeds = sorted({int(c[0]) for c in cases})
    if not seeds:
        return "none"
    return f"{seeds[0]}-{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1)) else ",".join(map(str, seeds))


def case_key(manifest: Mapping[str, Any], tables: str, case: Case, kinds: Sequence[str], settle_s: float,
             recipe: Optional[Mapping[str, Any]], after_step: bool = True) -> str:
    """What one case's result depends on, as a hash (module doc, "Cases are kept"). `manifest`: its JSON dump."""
    blob = {"manifest": manifest, "tables": tables, "case": [int(case[0]), str(case[1])], "kinds": list(kinds),
            "settle_s": float(settle_s), "recipe": dict(recipe or {}), "after_step": bool(after_step),
            "case_version": CASE_VERSION}
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stored_cases(path: Path) -> Dict[str, Dict[str, Any]]:
    """{case_key: row} of a cases.jsonl written before (rows without a key, or a file that is not there: none)."""
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["case_key"]: r for r in rows if r.get("case_key")}


def evaluate(m: SkillManifest, cases: Mapping[str, Sequence[Case]], out_dir: str | Path, *, kinds: Sequence[str] = (),
             required: Optional[Sequence[str]] = None, min_success: float = MIN_SUCCESS,
             min_acted_success: float = MIN_ACTED_SUCCESS, max_stops: int = MAX_STOPS, min_cases: int = MIN_CASES,
             settle_s: float = SETTLE_S, workers: int = 1, source: str = "factory gate", progress=print,
             recipe: Optional[Mapping[str, Any]] = None, reuse: bool = True,
             after_step: bool = True) -> Dict[str, Any]:
    """Run skill `m` on `cases` ({kind of table: [(seed, item), ...]}) and write report.json (no wall times: an
    unchanged result hashes the same) and cases.jsonl (every case, with its key, receipt line, reason and wall
    time) into out_dir. Returns the report. `required`: default the table data's required kinds. `reuse`: rows of
    an earlier cases.jsonl in out_dir whose key matches are taken as they are; only the other cases are run.
    `after_step`: refusals that name a stance are also run from it (module doc)."""
    t = task_named(PlannerParams.model_validate(m.params).task)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    asked = list(required_tables() if required is None else required)
    jobs = [(tb, (int(s), str(i))) for tb, cs in cases.items() for s, i in cs]
    data = m.model_dump(mode="json")
    keys = [case_key(data, tb, c, kinds, settle_s, recipe, after_step) for tb, c in jobs]
    kept = stored_cases(out / CASES_FILE) if reuse else {}
    todo = [j for j, k in zip(jobs, keys, strict=True) if k not in kept]
    if len(todo) < len(jobs):
        progress(f"gate: {m.name}: {len(jobs) - len(todo)} of {len(jobs)} cases reused from {out / CASES_FILE} "
                 f"(their inputs are unchanged), {len(todo)} to run")
    done = {k: kept[k] for k in keys if k in kept}
    key_of = dict(zip(jobs, keys, strict=True))

    def save() -> None:  # (every case of this run that has a row so far, in the run's order)
        with (out / CASES_FILE).open("w") as f:
            for k in keys:
                if k in done:
                    f.write(json.dumps(done[k], default=str) + "\n")

    for i in range(0, len(todo), SAVE_EVERY):  # in batches, saved as they end: a crash loses one batch at most
        batch = todo[i:i + SAVE_EVERY]
        for j, row in zip(batch, run_cases(m, batch, kinds, settle_s, workers, progress, recipe, after_step), strict=True):
            done[key_of[j]] = {**row, "case_key": key_of[j]}
        save()
    rows = [done[k] for k in keys]
    per = {tb: summarise([r for r in rows if r["tables"] == tb]) for tb in cases}
    gone = never_shown(asked, kinds)
    required, _ = deciding(asked, kinds, gone)
    v, reason = verdict(per, asked, min_success=min_success, min_acted_success=min_acted_success,
                        max_stops=max_stops, min_cases=min_cases, item_kinds=kinds, not_shown=gone)
    spans = {tb: seed_span(cs) for tb, cs in cases.items()}
    report = {"verdict": v, "reason": reason, "skill": m.name, "skill_version": m.version, "kind": m.kind,
              "task": t.name, "success_check": t.success_words, "entry": m.entry,
              # `required`: the kinds that decided; `required_asked`: the job's / the table data's list;
              # `never_shown`: per kind of table, the job's item kinds it can never hold (why a kind dropped out)
              "required": list(required), "required_asked": asked, "never_shown": gone,
              "bars": {"min_success": min_success, "min_acted_success": min_acted_success, "max_stops": max_stops,
                       "min_cases": min_cases},
              "tables": per, "seeds": spans, "item_kinds": list(kinds),
              "cases": {tb: [list(c) for c in cs] for tb, cs in cases.items()},
              "twin_eval": twin_rates(per, spans, m.version, source, t.success_words)}
    save()
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


class PlannerGate(Stage):
    """The gate slot on the planner route (module doc)."""

    name = "gate"
    needs = ("sim_build", "teacher", "student")
    routes = frozenset({"planner"})
    # 2: the gated kinds of table (demo, stationary); the safety bars on every kind with cases
    # 3: required = the table data's required kinds (demo and stationary), a required kind that can never hold the
    #    job's items does not decide and is named; cases are kept by key
    # 4: a refusal's cause and suggested stance in every row; the "after the suggested step" column
    version = "4"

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
        required = [str(x) for x in o.get("required", required_tables())]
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
                "settle_s": float(o.get("settle_s", SETTLE_S)), "workers": int(o.get("workers", 1)),
                "reuse_cases": bool(o.get("reuse_cases", True)), "after_step": bool(o.get("after_step", True))}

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
                       reuse=s["reuse_cases"], after_step=s["after_step"],
                       progress=lambda line: print(line, flush=True))
        outputs = {"skill": m.name, "skill_version": m.version, "task": rep["task"], "required": rep["required"],
                   "required_asked": rep["required_asked"], "never_shown": rep["never_shown"],
                   "bars": rep["bars"], "tables": rep["tables"], "seeds": rep["seeds"], "twin_eval": rep["twin_eval"]}
        return StageResult(verdict=rep["verdict"], reason=rep["reason"], outputs=outputs, files=["report.json"])
