"""Why a planner skill refuses, and what another stance or planner setting would change. Twin only.

Takes the cases a job's gate stored (stages/06_gate/cases.jsonl) and re-runs the skill's own rehearsal
(roplay.factory.planner.skill.rehearsal: what the skill does before it moves) on each, under named variants. A
variant changes one or more of:

    step:DX,DY[,DYAW]   the robot stands DX cm ahead / DY cm to its left of the case's stance (turned DYAW deg):
                        the scene as measured from there (roplay.factory.planner.stand.seen_from). Scene data; no
                        base command exists or is sent
    env:NAME=VALUE      a planner switch read from the environment (e.g. ROPLAY_GRASP_LEAN=1), for this probe only
    param:NAME=VALUE    one of the skill's own params (roplay.factory.planner.skill.PlannerParams), JSON value
    hook:MODULE:FUNC    an experiment's own setup: FUNC() is called in the worker before the rehearsal and returns
                        a function that undoes it
    stand               when the rehearsal does not pass, also the skill's own "stand here instead" search
                        (roplay.factory.planner.stand.suggest_stand, the skill's params): the line's `stand`

    python scripts/factory/planner_reach_study.py probe --job planner_pick_1209 --only refused \\
        --variant base= --variant fwd5=step:5,0 --variant lean=env:ROPLAY_GRASP_LEAN=1 --out study.jsonl
    python scripts/factory/planner_reach_study.py report --in study.jsonl [--sizes 5,10,15,20]

`probe` appends one JSON line per (case, variant) and skips those already in --out (so it resumes). With
--until-pass a case's variants are tried in the order given and it stops at its first pass (give the steps smallest
first: the upper-bound table needs no more). Every line holds
where the item and the bin are for the robot at that stance, whether the stance is inside the twin's coverage,
the verdict, the cause as data (stand.refusal_cause), the grip, the torso's planned change and the wall time.
`report` prints: causes per variant; per variant successes; and, from the step variants, how many cases pass at
some step of at most N cm (the upper bound for a base that may step that far).

At most MAX_WORKERS case processes (the planner gate's own limit); take the shared sweep lock before running.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BASE = "base"  # the variant every other one is compared with: the case as the gate ran it
REFUSED, ALL = "refused", "all"


def parse_variant(text: str) -> Tuple[str, Dict[str, Any]]:
    """'NAME=SPEC' -> (name, {"step": [dx m, dy m, dyaw rad], "env": {...}, "params": {...}, "hooks": [...]})."""
    name, _, spec = text.partition("=")
    v: Dict[str, Any] = {"step": [0.0, 0.0, 0.0], "env": {}, "params": {}, "hooks": [], "stand": False}
    for part in filter(None, spec.split(";")):
        what, _, rest = part.partition(":")
        if what == "step":
            n = [float(x) for x in rest.split(",")] + [0.0]
            v["step"] = [n[0] / 100.0, n[1] / 100.0, math.radians(n[2])]
        elif what == "env":
            k, _, val = rest.partition("=")
            v["env"][k] = val
        elif what == "param":
            k, _, val = rest.partition("=")
            v["params"][k] = json.loads(val)
        elif what == "hook":
            v["hooks"].append(rest)
        elif what == "stand":
            v["stand"] = True
        else:
            raise ValueError(f"variant {text!r}: {what!r} is not step | env | param | hook | stand")
    return name or BASE, v


def probe(task: Dict[str, Any]) -> Dict[str, Any]:
    """One (case, variant) in this process: the skill's rehearsal at the variant's stance and settings."""
    os.environ["ROPLAY_REHEARSAL_PAR"] = "0"  # (other probe processes run beside this one: fork no planner workers)
    from roplay.factory.planner.skill import PlannerParams, rehearsal
    from roplay.factory.planner.stand import Step, covered, item_place, refusal_cause, seen_from, suggest_stand
    from roplay.factory.tables import scene_kinds, tables_for
    from roplay.sim.rehearse import max_lean

    v = task["spec"]
    saved = {k: os.environ.get(k) for k in v["env"]}
    os.environ.update(v["env"])
    undo = []
    for h in v["hooks"]:
        mod, _, fn = h.partition(":")
        undo.append(getattr(importlib.import_module(mod), fn)())
    t0 = time.perf_counter()
    try:
        with scene_kinds(task["recipe"]):
            meas0, start, _ = tables_for(task["seed"], task["tables"], task["kinds"] or None)
            step = Step(*v["step"])
            meas = seen_from(meas0, step)
            params = PlannerParams.model_validate({**task["params"], **v["params"]})
            out = rehearsal(meas, task["item"], start, params)
            t1 = time.perf_counter()
            sug = None
            if v["stand"] and not out.get("ok"):
                sug = suggest_stand(meas, task["item"], start, params, refusal_cause(out), tries=params.stand_tries,
                                    max_step_m=params.stand_max_m)
                sug["wall_s"] = round(time.perf_counter() - t1, 1)
    finally:
        for u in undo:
            if callable(u):
                u()
        for k, old in saved.items():
            os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old)
    pick = (out.get("pick") or {}).get("data") or {}
    return {"job": task["job"], "tables": task["tables"], "seed": task["seed"], "item": task["item"],
            "kind": meas.item(task["item"]).kind, "variant": task["name"], "step": step.to_dict(),
            "gate_outcome": task["gate_outcome"], "place": item_place(meas, task["item"]),
            "place0": item_place(meas0, task["item"]),
            "bin": {"x": round(meas.bin.x, 4), "y": round(meas.bin.y, 4)}, "near_x": round(meas.table.near_x, 4),
            "table_yaw_deg": round(math.degrees(meas.table.yaw), 1), "uncovered": covered(meas, start),
            "ok": bool(out.get("ok")), "why": str(out.get("why", ""))[:300], "cause": refusal_cause(out),
            "grip": pick.get("grip"), "lean": max_lean(out), "tries": len(out.get("tries") or []),
            "stand": sug, "wall_s": round(t1 - t0, 1)}


def probe_case(case: Dict[str, Any], variants: List[Tuple[str, Dict[str, Any]]], until_pass: bool, out: str) -> int:
    """One case's variants, in the order given, each appended to `out` as it ends (one write per line, so several
    processes can share the file). `until_pass`: stop at the case's first variant that passes. Returns the number
    of probes run."""
    n = 0
    for name, spec in variants:
        r = probe({**case, "name": name, "spec": spec})
        fd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        try:
            os.write(fd, (json.dumps(r, default=str) + "\n").encode())
        finally:
            os.close(fd)
        n += 1
        print(f"{r['tables']} {r['seed']} {r['item']} {r['variant']}: "
              f"{'ok' if r['ok'] else (r['cause'] or {}).get('bound')} ({r['wall_s']} s)", flush=True)
        if until_pass and r["ok"]:
            break
    return n


def job_cases(job_id: str, only: str, why: str = "", seeds: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """The job's stored gate cases as probe tasks. `only`: refused (every case that was not a success) or all;
    `why`: only cases whose stored rehearsal reason contains this text; `seeds`: only these table seeds."""
    from roplay.factory import open_job
    from roplay.factory.planner.stages import MANIFEST, read_manifest
    from roplay.factory.tables import job_recipe

    job = open_job(job_id)
    rows = [json.loads(x) for x in (job.stage_dir("gate", create=False) / "cases.jsonl").read_text().splitlines() if x]
    rep = json.loads((job.stage_dir("gate", create=False) / "report.json").read_text())
    m = read_manifest(job.stage_dir("student", create=False) / MANIFEST)
    recipe = job_recipe(job)
    return [{"job": job.id, "tables": r["tables"], "seed": int(r["seed"]), "item": r["item"],
             "gate_outcome": r["outcome"], "kinds": rep["item_kinds"], "recipe": recipe, "params": dict(m.params)}
            for r in rows if (only == ALL or r["outcome"] != "success")
            and why in str((r.get("rehearsal") or {}).get("why") or "") and (not seeds or int(r["seed"]) in seeds)]


def key(r: Dict[str, Any]) -> Tuple:
    return r["job"], r["tables"], r["seed"], r["item"], r.get("variant", r.get("name"))


def run_probe(a) -> int:
    from roplay.factory.gate import parse_seeds
    from roplay.factory.planner.gate import MAX_WORKERS

    out = Path(a.out)
    old = [json.loads(x) for x in out.read_text().splitlines() if x] if out.is_file() else []
    done = {key(r) for r in old}
    passed = {key(r)[:4] for r in old if r["ok"]} if a.until_pass else set()  # (resuming: these cases have ended)
    variants = [parse_variant(v) for v in a.variant]
    seeds = parse_seeds(a.seeds) if a.seeds else None
    cases = [c for j in a.job for c in job_cases(j, a.only, a.why, seeds)]
    work = []
    for c in cases[: a.limit or None]:
        todo = [(n, v) for n, v in variants if key({**c, "name": n}) not in done]
        if todo and key({**c, "name": ""})[:4] not in passed:
            work.append((c, todo))
    print(f"{len(work)} cases, up to {sum(len(t) for _, t in work)} probes to run (resuming {out})", flush=True)
    workers = max(1, min(a.workers, MAX_WORKERS, len(work) or 1))
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(probe_case, c, todo, a.until_pass, str(out)) for c, todo in work]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[case {i}/{len(work)}] {fut.result()} probes", flush=True)
    return 0


def band(dist_m: float, edges: List[float]) -> str:
    lo = max([e for e in edges if e <= dist_m], default=None)
    hi = min([e for e in edges if e > dist_m], default=None)
    if lo is None:
        return f"under {hi:.2f} m"
    return f"{lo:.2f} m and over" if hi is None else f"{lo:.2f}-{hi:.2f} m"


def run_report(a) -> int:
    rows = [json.loads(x) for p in a.inp for x in Path(p).read_text().splitlines() if x]
    sizes = [float(x) / 100.0 for x in a.sizes.split(",")]
    by_case: Dict[Tuple, Dict[str, Dict]] = defaultdict(dict)
    for r in rows:
        by_case[(r["job"], r["tables"], r["seed"], r["item"])][r["variant"]] = r
    kinds = sorted({k[1] for k in by_case})
    names = sorted({r["variant"] for r in rows}, key=lambda n: (n != BASE, n))
    print(f"{len(by_case)} cases, {len(rows)} probes; variants: {', '.join(names)}")
    print("\n== per variant: passes / probes per kind of table, and why not (bound x count)")
    for n in names:
        for tb in kinds:
            rs = [v[n] for k, v in by_case.items() if k[1] == tb and n in v]
            if not rs:
                continue
            why = Counter((r["cause"] or {}).get("bound") for r in rs if not r["ok"])
            unc = sum(1 for r in rs if r["uncovered"])
            lean = [max((abs(x) for x in r["lean"].values()), default=0.0) for r in rs if r["ok"]]
            leant = sum(1 for x in lean if x > 0)
            print(f"  {n:<18} {tb:<11} {sum(r['ok'] for r in rs):>3}/{len(rs):<3} "
                  f"{'; '.join(f'{k} x{c}' for k, c in why.most_common())}"
                  + (f"  [{unc} outside the twin's coverage]" if unc else "")
                  + (f"  [torso moved in {leant} of the passes, at most {max(lean):.2f} rad]" if leant else ""))
    if BASE in names:
        print("\n== base: cause by how far ahead the item is (its x in the robot's frame, m)")
        edges = [float(x) for x in a.bands.split(",")]
        tab: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        for k, v in by_case.items():
            if BASE in v:
                r = v[BASE]
                tab[(k[1], band(r["place"]["x"], edges))]["ok" if r["ok"] else r["cause"]["bound"]] += 1
        for (tb, b), c in sorted(tab.items()):
            print(f"  {tb:<11} {b:<14} " + "; ".join(f"{k} x{n}" for k, n in c.most_common()))
    for n in names:
        sug = [r for r in rows if r["variant"] == n and r.get("stand")]
        if sug:
            print(f"\n== {n}: the skill's own suggestion for the cases that did not pass (stance named / refusals), "
                  f"by cause")
            for tb in kinds:
                rs = [r for r in sug if r["tables"] == tb]
                by = defaultdict(list)
                for r in rs:
                    by[r["cause"]["bound"]].append(r["stand"])
                named = [x for x in (r["stand"] for r in rs) if x["step"]]
                far = max((x["dist_m"] for x in named), default=0.0)
                print(f"  {tb:<11} {len(named)}/{len(rs)} (furthest {far * 100:.0f} cm; search "
                      f"{sum(x['wall_s'] for x in (r['stand'] for r in rs)) / max(len(rs), 1):.0f} s mean)  "
                      + "; ".join(f"{b} {sum(1 for x in v if x['step'])}/{len(v)}" for b, v in sorted(by.items())))
    steps = [n for n in names if any(abs(x) > 0 for r in rows if r["variant"] == n for x in r["step"].values())]
    if steps:
        print("\n== base may step: cases that pass at some probed step of at most N cm (0 = where it stands)")
        print("   'covered': only stances inside the twin's coverage count")
        for tb in kinds:
            cases = {k: v for k, v in by_case.items() if k[1] == tb}
            for label, need_cov in (("any stance", False), ("covered", True)):
                line = []
                for n_m in [0.0] + sizes:
                    ok = 0
                    for v in cases.values():
                        cands = [r for nm, r in v.items()
                                 if (nm == BASE or nm in steps) and math.hypot(r["step"]["dx"], r["step"]["dy"]) <= n_m + 1e-9
                                 and not (need_cov and r["uncovered"])]
                        ok += any(r["ok"] for r in cands)
                    line.append(f"<={n_m * 100:.0f} cm {ok}/{len(cases)}")
                print(f"  {tb:<11} {label:<11} " + "  ".join(line))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--job", action="append", required=True)
    p.add_argument("--only", choices=(REFUSED, ALL), default=REFUSED, help="which of the gate's cases (not successes | all)")
    p.add_argument("--variant", action="append", required=True, metavar="NAME=SPEC")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="only the first N cases (a smoke run)")
    p.add_argument("--why", default="", help="only cases whose stored rehearsal reason contains this text")
    p.add_argument("--seeds", default="", help="only these table seeds (e.g. 1000-1029)")
    p.add_argument("--until-pass", action="store_true",
                   help="per case, try the variants in the order given and stop at the first that passes")
    r = sub.add_parser("report")
    r.add_argument("--in", dest="inp", action="append", required=True)
    r.add_argument("--sizes", default="5,10,15,20", help="step sizes (cm) of the upper-bound table")
    r.add_argument("--bands", default="0.58,0.68,0.78,0.88", help="bands of the item's distance ahead (m)")
    a = ap.parse_args(argv)
    return run_probe(a) if a.cmd == "probe" else run_report(a)


if __name__ == "__main__":
    raise SystemExit(main())
