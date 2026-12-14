"""The demo-1 scorecard: score a code state at three levels against a baseline, over many cases, so a change is judged
by the whole set and not by the one case that prompted it (docs/benchmark_plan.md).

    P=.venv/bin/python   # (a worktree without one: the main checkout's)
    $P scripts/scorecard.py run --name base_43becaa [--code DIR] [--levels l1,l2,agree] [--quick] [--workers 3]
    $P scripts/scorecard.py diff base_43becaa pickfix_9915daa [--out results/scorecard/diff.md]
    $P scripts/scorecard.py show base_43becaa

`run` scores the code in --code (default: this checkout; another branch: an export or worktree of it, with `data`
and `third_party` linked in) and writes results/scorecard/<name>.json: every case's result, and per level, metric and
item kind the counts with 95 % Wilson intervals (roplay/vid2sim/regress.py's statistics). It takes the Mac sweep lock
(~/roplay_data/factory/sweep.lock; waits while someone else holds it) and runs at most --workers processes.

Levels (what each measures, the data, the ground truth):
    l1     the eyes. data/robot/capture_1211 (the printed mat, 12-11): the 60 straight-ahead looks (10 layouts x 5
           frames + the sweep look; the side shots added as the live look does) through stage_sweep.py eyes with SAM 3
           and no VLM; graded against answers.yaml: per item kind, offered as an item, named by its phrases (and the
           absent / ask / geometry phrases), the fitted shape, the fit (shape + size within 5 mm), size error and
           centre error against the tape (mm), the table and the bin found, seconds per look. Full runs add the
           11-30 held-out naming set (data/robot/items_1130, 30 frames, *_1130) and the 12-05 labelled looks
           replayed from their saved masks (scripts/eyes_score.py: items found, the target right, centre and cube
           size error; *_1205).
    l2     plan + twin. Each capture_1211 look's twin scene, a pick + drop rehearsed for every key item from the
           look's own joints (stage_sweep.py rehearse, both arms, 3 tries): `rehearse` (items the eyes offered),
           `eyes_to_bin` (every key item; not offered = fail), seconds per rehearsal. And the 24-spot mat grid: the
           12-11 can and cube looks (data/bench/scorecard_1212) with the item moved to each mat spot, rehearsed once
           from the tucked start, unseen-space check off (the 12-12 harness).
    agree  twin vs robot. The real tries whose outcome at the lift is known (data/bench/scorecard_1212/
           real_outcomes.yaml: 14 of the 22 real runs in data/robot/thor_logs/a1), each replayed in the twin from the
           robot's own look, joints and grip (roplay.sim.calib.replay.replay_one): agreement per item kind.
           `as_run`: the robot's own close (later grip changes off); `current`: the code's own pick.
--quick (~5-10 min): 20 of the 60 capture looks (each layout's sweep look and first frame; l1 + their rehearsals),
no 11-30 set, 6 grid spots per item, agreement as_run only. Its cases are a subset of the full run's (same ids).

Caching (as regress.py): every result is kept under the code state = a hash of the code under test's roplay/,
configs/ and the pipeline scripts' contents (not git: an export has none) plus the machine's generated robot model
and reach maps. Unchanged code re-uses its results: the stage sweep's folders are per state (out/scorecard/sweeps/
<state>; it skips looks already done), the twin cases go to out/scorecard/cache.jsonl. --fresh runs everything again.

`diff A B`: per level, metric and kind, A's and B's counts and rates with intervals, the cases that flipped each way
(paired by case), the exact McNemar p of the flips, and a flag: WORSE / BETTER when the flips go one way beyond noise
(p < 0.05). Measurements (mm) are paired the same way: a case counts as worse when it grew by more than the metric's
tolerance (sign test). Times are reported, never flagged (the Mac is shared). The merge rule: no kind WORSE at any
level, or a trade the user accepts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from roplay.vid2sim.regress import mcnemar_p, wilson  # noqa: E402

BENCH = REPO / "data" / "bench" / "scorecard_1212"
CAPTURE_KEY = REPO / "data" / "robot" / "capture_1211" / "answers.yaml"
ITEMS_1130_KEY = REPO / "data" / "robot" / "items_1130" / "answers.yaml"
LOOKS_1205 = Path.home() / "roplay_data" / "thor_1205" / "roplay" / "eyes"
LABELS_1205 = REPO / "data" / "robot" / "eyes" / "labels_1205.yaml"
THOR_A1 = REPO / "data" / "robot" / "thor_logs" / "a1"
EYES_PY = Path(os.environ.get("SCORECARD_EYES_PY", Path.home() / ".venvs" / "roplay-eyes" / "bin" / "python"))
LOCK = Path.home() / "roplay_data" / "factory" / "sweep.lock"
OUT = REPO / "out" / "scorecard"
RESULTS = REPO / "results" / "scorecard"
CACHE = OUT / "cache.jsonl"
JOBS = REPO / "scripts" / "scorecard_jobs.py"
# what the code state covers besides roplay/ and configs/: the scripts the levels run
PIPELINE = ("scripts/stage_sweep.py", "scripts/grade_eyes.py", "scripts/eyes_scene.py", "scripts/eyes_score.py")

# The mat's 24 spots (robot frame, m; 12-12 grid harness, scratchpad look1212/spots.txt), the item kind each grid
# scene holds (its obj_2), and the quick subset.
SPOTS = {"A1": (0.929, 0.199), "A2": (0.926, 0.124), "A3": (0.924, 0.049), "A4": (0.864, 0.201), "A5": (0.861, 0.126),
         "A6": (0.859, 0.051), "B1": (0.914, -0.083), "B2": (0.912, -0.158), "B3": (0.910, -0.233), "B4": (0.849, -0.081),
         "B5": (0.847, -0.156), "B6": (0.845, -0.231), "C1": (0.697, -0.075), "C2": (0.695, -0.150), "C3": (0.692, -0.225),
         "C4": (0.632, -0.072), "C5": (0.630, -0.147), "C6": (0.627, -0.222), "D1": (0.708, 0.206), "D2": (0.705, 0.131),
         "D3": (0.702, 0.056), "D4": (0.643, 0.209), "D5": (0.640, 0.134), "D6": (0.637, 0.059)}
QUICK_SPOTS = ("A2", "B4", "C1", "C3", "D2", "D6")
GRID = {"coke can": "grid_can_scene.yaml", "rubiks cube": "grid_cube_scene.yaml"}
GRID_ITEM = "obj_2"
# measurement metrics: unit, the change a case must show to count as worse / better (None: report only)
TOL = {"size_mm": 2.0, "centre_mm": 5.0, "centre_mm_1205": 5.0, "cube_size_mm_1205": 2.0, "look_s": None,
       "rehearse_s": None}
P_NOISE = 0.05


def sim_python() -> Path:
    """The twin's venv: SCORECARD_PY, else the nearest .venv up from this checkout (a worktree uses the main one's)."""
    if os.environ.get("SCORECARD_PY"):
        return Path(os.environ["SCORECARD_PY"])
    for d in [REPO, *REPO.parents]:
        if (d / ".venv" / "bin" / "python").exists():
            return d / ".venv" / "bin" / "python"
    return Path(sys.executable)


# --- the code state -------------------------------------------------------------------------------------------------
def code_state(code: Path) -> str:
    """A hash of what the code under test is: the contents of roplay/, configs/ and the PIPELINE scripts, plus (as
    regress.code_state) the machine's generated robot model and reach maps, which change the plans."""
    code = Path(code)
    h = hashlib.sha1()
    files = sorted(p for d in ("roplay", "configs") for p in (code / d).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    files += [code / s for s in PIPELINE if (code / s).is_file()]
    for f in files:
        h.update(str(f.relative_to(code)).encode())
        h.update(hashlib.sha1(f.read_bytes()).digest())
    m = hashlib.sha1()
    for f in sorted((code / "data" / "twin").rglob("*.xml")) + sorted((code / "data" / "reach").rglob("*")):
        if f.is_file():
            m.update(f"{f.relative_to(code)}:{f.stat().st_size}".encode())
    return f"{h.hexdigest()[:12]}+{m.hexdigest()[:8]}"


def _git_commit(code: Path) -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=code, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# --- the lock and the cache -----------------------------------------------------------------------------------------
def take_lock(lock: Path = LOCK, wait_s: float = 60.0, log: Callable = print) -> None:
    """mkdir the sweep lock; while someone else holds it, wait and retry (never remove theirs)."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            lock.mkdir()
            return
        except FileExistsError:
            log(f"sweep lock {lock} is taken; waiting {wait_s:.0f} s")
            time.sleep(wait_s)


def release_lock(lock: Path = LOCK) -> None:
    lock.rmdir()


_cache_lock = threading.Lock()


def load_cache(path: Path = CACHE) -> Dict[str, Dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                out[r["key"]] = r["result"]
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def put_cache(key: str, result: Dict, path: Path = CACHE) -> None:
    with _cache_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"key": key, "result": result}, default=str) + "\n")


# --- metrics --------------------------------------------------------------------------------------------------------
def kind_of(name: str) -> str:
    """'coke can 2' -> 'coke can' (demo1_readiness.kind_of)."""
    return re.sub(r"\s*\d+$", "", str(name))


class Card:
    """Case-level results: metrics[level][metric][kind] = {"type": "count" | "value", "cases": {id: bool | float},
    "why": {id: reason}} (why: failures only)."""

    def __init__(self):
        self.metrics: Dict[str, Dict[str, Dict[str, Dict]]] = {}

    def _m(self, level, metric, kind, typ):
        return self.metrics.setdefault(level, {}).setdefault(metric, {}).setdefault(kind, dict(type=typ, cases={}, why={}))

    def count(self, level: str, metric: str, kind: str, case: str, ok: bool, why: Optional[str] = None) -> None:
        m = self._m(level, metric, kind, "count")
        m["cases"][case] = bool(ok)
        if not ok and why:
            m["why"][case] = str(why)[:160]

    def value(self, level: str, metric: str, kind: str, case: str, v: Optional[float]) -> None:
        if v is None:
            return
        self._m(level, metric, kind, "value")["cases"][case] = round(float(v), 2)


def summarize(m: Dict) -> Dict:
    """One metric's counts (k / n, rate, Wilson 95 %) or measurements (n, median, p90)."""
    c = m["cases"]
    if m["type"] == "count":
        k, n = sum(c.values()), len(c)
        lo, hi = wilson(k, n)
        why: Dict[str, int] = {}
        for w in m.get("why", {}).values():
            why[w] = why.get(w, 0) + 1
        return dict(k=k, n=n, rate=round(k / n, 3) if n else None, ci95=[round(lo, 3), round(hi, 3)],
                    why=dict(sorted(why.items(), key=lambda kv: -kv[1])[:6]))
    v = sorted(c.values())
    return dict(n=len(v), median=round(statistics.median(v), 1) if v else None,
                p90=round(v[int(0.9 * (len(v) - 1))], 1) if v else None)


# --- level 1 and 2 from a stage sweep -------------------------------------------------------------------------------
def _fit_ok(i: Dict) -> Tuple[bool, str]:
    from stage_sweep import _fit_why  # the scorecard's own limits, the same for every code under test

    why = _fit_why(i)
    return not why, "; ".join(why)


def grade_sweep(card: Card, run: Path, frames: Optional[Iterable[str]], level1: str = "l1", suffix: str = "",
                l2: bool = True, table: bool = True) -> int:
    """Add a stage sweep's looks (stages.json, rehearse.json) to the card. frames: only these looks (None: all).
    suffix names the set's metrics (named_1130). Returns the number of looks read."""
    from stage_sweep import bucket

    want = set(frames) if frames is not None else None
    looks = []
    for f in sorted((Path(run) / "eyes").glob("*/stages.json")):
        st = json.loads(f.read_text())
        if want is not None and st["name"] not in want:
            continue
        rj = f.parent / "rehearse.json"
        st["picks"] = json.loads(rj.read_text()).get("picks", []) if rj.exists() else None
        looks.append(st)
    heights = [lk["stages"]["3d"]["height"] for lk in looks if (lk["stages"].get("3d") or {}).get("state") == "ok"]
    med = statistics.median(heights) if heights else None
    for lk in looks:
        name, s = lk["name"], lk["stages"]
        seg = s.get("segment") or {}
        offered = seg.get("map") or {}
        missed = seg.get("missed") or []
        for n in list(offered) + list(missed):
            card.count(level1, "offered" + suffix, kind_of(n), f"{name}:{n}", n in offered,
                       None if n in offered else (seg.get("why_missed") or {}).get(n, "not offered"))
        for p in (s.get("naming") or {}).get("phrases", []):
            k = kind_of(p["want"]) if p.get("kind") == "name" else f"({p.get('kind')})"
            card.count(level1, "named" + suffix, k, f"{name}:{p['say']}", p.get("grade") == "pass",
                       f"'{p['say']}' -> {p.get('got') or 'nothing'}")
        if not table:
            continue
        cap = s.get("capture") or {}
        card.count(level1, "loaded", "(look)", name, cap.get("state") == "ok", cap.get("detail"))
        d3 = s.get("3d") or {}
        ok3 = d3.get("state") == "ok" and med is not None and abs(d3["height"] - med) <= 0.01
        card.count(level1, "table", "(table)", name, ok3, d3.get("detail") or d3.get("state"))
        if d3.get("state") == "ok":
            card.count(level1, "bin_seen", "(bin)", name, bool(d3.get("bin_seen")), "no bin seen")
        card.value(level1, "look_s", "(look)", name, lk.get("secs"))
        for i in (s.get("fit") or {}).get("items", []):
            k, cid = kind_of(i["item"]), f"{name}:{i['item']}"
            ok, why = _fit_ok(i)
            card.count(level1, "fit", k, cid, ok, why)
            if i.get("shape_wanted"):
                card.count(level1, "shape", k, cid, i.get("shape") == i["shape_wanted"],
                           f"{i.get('shape')}, is a {i['shape_wanted']}")
            card.value(level1, "size_mm", k, cid, i.get("size_err_mm"))
            if i.get("at") and i.get("xy"):
                card.value(level1, "centre_mm", k, cid,
                           1e3 * ((i["xy"][0] - i["at"][0]) ** 2 + (i["xy"][1] - i["at"][1]) ** 2) ** 0.5)
        if not l2 or lk["picks"] is None:
            continue
        for p in lk["picks"]:
            k, cid = kind_of(p["item"]), f"{name}:{p['item']}"
            b = bucket(p.get("why"))
            card.count("l2", "rehearse", k, cid, p["ok"], b)
            card.count("l2", "eyes_to_bin", k, cid, p["ok"], b)
            card.value("l2", "rehearse_s", k, cid, p.get("secs"))
        for n in missed:
            card.count("l2", "eyes_to_bin", kind_of(n), f"{name}:{n}", False, "eyes: not offered")
    return len(looks)


def grade_1205(card: Card, scores: Dict, labels: Dict) -> int:
    """eyes_score.py's rows (the 12-05 looks replayed from their saved masks) into the card, per labelled kind."""
    looks = (labels or {}).get("looks") or {}
    n = 0
    for r in scores.get("looks", []):
        lab = looks.get(r.get("stamp"))
        if lab is None or "found" not in r:
            continue
        n += 1
        items = lab.get("items") or []
        missed = list(r.get("missed") or [])
        for j, it in enumerate(items):
            nm = it.get("name", f"#{j}")
            hit = nm not in missed
            if not hit:
                missed.remove(nm)
            card.count("l1", "found_1205", it.get("kind", "?"), f"{r['stamp']}:{j}", hit, "not found")
        tgt = lab.get("target")
        k = items[tgt].get("kind", "?") if tgt is not None and tgt < len(items) else "(nothing meant)"
        card.count("l1", "target_1205", k, r["stamp"], bool(r.get("target_ok")), r.get("target_why"))
        if r.get("centre_err") is not None:
            card.value("l1", "centre_mm_1205", k, r["stamp"], 1e3 * r["centre_err"])
        if r.get("cube_size_err") is not None:
            card.value("l1", "cube_size_mm_1205", k, r["stamp"], 1e3 * r["cube_size_err"])
        if lab.get("bin") is not None:
            card.count("l1", "bin_1205", "(bin)", r["stamp"], bool(r.get("bin_found")), "bin not found")
    return n


def grade_grid(card: Card, rows: Dict[Tuple[str, str], Dict]) -> None:
    from stage_sweep import bucket

    for (kind, spot), r in sorted(rows.items()):
        why = r.get("error") or bucket(r.get("why"))
        card.count("l2", "grid", kind, spot, bool(r.get("ok")), why)


def verdict_word(held: Optional[bool]) -> str:
    return "no verdict" if held is None else "held" if held else "not held"


def grade_agree(card: Card, rows: Dict[Tuple[str, str], Dict]) -> None:
    """Twin verdict vs the robot's known outcome, per try and mode. No verdict (the twin never closed on it, or the
    replay failed) counts as a disagreement and says so; 'twin held, robot didn't' is the dangerous kind."""
    for (mode, name), r in sorted(rows.items()):
        twin, real = r.get("twin_held"), r.get("real_held")
        ok = twin is not None and twin == real
        why = (f"error: {r['error']}" if r.get("error") else
               f"no verdict: {r.get('twin_say', '')[:80]}" if twin is None else
               "twin held, robot didn't" if twin and not real else "twin didn't hold, robot held")
        if r.get("pinned") is False:
            why += " (the robot's grip name is gone: the twin's own grip)"
        card.count("agree", mode, r.get("kind", "?"), name, ok, why)


# --- running --------------------------------------------------------------------------------------------------------
def capture_frames(quick: bool, key: Path = CAPTURE_KEY) -> Tuple[List[str], List[str]]:
    """The capture's straight-ahead looks: (the sweep looks, the numbered frames); quick: each layout's first frame."""
    import yaml

    frames = yaml.safe_load(Path(key).read_text())["frames"]
    ahead = [f for f, k in frames.items() if (k or {}).get("view", "ahead") == "ahead"]
    sweep = [f for f in ahead if f.endswith("_sweep/look")]
    rest = [f for f in ahead if f not in sweep]
    return sweep, ([f for f in rest if f.endswith("_00")] if quick else rest)


def _sh(cmd: List[str], cwd: Path, env: Dict, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def twin_cases(code: Path, state: str, jobs: List[Tuple[str, Tuple, List[str]]], workers: int, env: Dict,
               log: Callable = print) -> Dict[Tuple, Dict]:
    """Run (or reuse) twin cases: jobs = [(unit, case id, scorecard_jobs.py args)], one process each, `workers` at
    a time. Cached per (code state, the jobs script's hash, unit, case)."""
    jh = hashlib.sha1(JOBS.read_bytes()).hexdigest()[:8]
    cache = load_cache()
    out, todo = {}, []
    for unit, cid, args in jobs:
        key = f"{state}|{jh}|{unit}|{'/'.join(cid)}"
        if key in cache:
            out[cid] = cache[key]
        else:
            todo.append((key, cid, args))

    def one(job):
        key, cid, args = job
        t0 = time.time()
        try:
            p = subprocess.run([str(sim_python()), str(JOBS), *args], cwd=code, env=env, capture_output=True, text=True,
                               timeout=1800)
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
            r = json.loads(lines[-1]) if lines else dict(ok=False, error=f"no result (rc {p.returncode}): {p.stderr[-300:]}")
        except subprocess.TimeoutExpired:
            r = dict(ok=False, error="timed out (30 min)")
        r["wall_s"] = round(time.time() - t0, 1)
        if "error" not in r:  # a crash is not cached: it is retried next run
            put_cache(key, r)
        return cid, r

    if todo:
        log(f"  {len(todo)} twin cases to run ({len(jobs) - len(todo)} cached), {workers} at a time")
        with ThreadPoolExecutor(max(1, workers)) as ex:
            for cid, r in ex.map(one, todo):
                out[cid] = r
                good = r.get("ok") if "real_held" not in r else r.get("twin_held") == r["real_held"]
                log(f"    {'/'.join(cid):40s} {('agree' if 'real_held' in r else 'PASS') if good else 'no':5s} "
                    f"{r.get('wall_s')} s {str(r.get('error') or r.get('why') or r.get('twin_say') or '')[:90]}")
    return out


def run(a) -> int:
    import yaml

    code = Path(a.code).resolve()
    state = code_state(code) + (f"+fresh{int(time.time())}" if a.fresh else "")
    levels = set(a.levels.split(","))
    quick = a.quick
    sweep = OUT / "sweeps" / state
    s1130 = OUT / "sweeps_1130" / state
    j1205 = OUT / "eyes_1205" / f"{state}.json"
    logs = OUT / "logs" / a.name
    env = dict(os.environ, PYTHONPATH=str(code), ROPLAY_REHEARSAL_PAR="off")
    env.pop("ROPLAY_GRIP_SQUEEZE", None)
    t_all = time.time()
    timings: Dict[str, float] = {}

    def log(s):
        print(s, flush=True)

    sweep_frames, numbered = capture_frames(quick)
    frames = sweep_frames + numbered
    log(f"scorecard {a.name}: code {code} state {state}; levels {sorted(levels)}{' (quick)' if quick else ''}")
    grid_rows: Dict = {}
    agree_rows: Dict = {}
    take_lock(log=log)
    try:
        # phase 1: the eyes (one process: SAM 3 on the Mac's GPU) beside the twin cases (the other workers)
        def eyes_chain():
            t0 = time.time()
            if levels & {"l1", "l2"}:
                ss = code / "scripts" / "stage_sweep.py"
                _sh([EYES_PY, ss, "eyes", "--side", "--key", CAPTURE_KEY, "--out", sweep, "--frames", ",".join(sweep_frames)],
                    code, env, logs / "eyes.log")
                if numbered:
                    _sh([EYES_PY, ss, "eyes", "--side", "--side-from", "{layout}_sweep/look", "--key", CAPTURE_KEY, "--out",
                         sweep, "--frames", ",".join(numbered)], code, env, logs / "eyes.log")
            timings["eyes_capture_1211"] = round(time.time() - t0, 1)
            if "l1" in levels and not quick:
                t0 = time.time()
                _sh([EYES_PY, code / "scripts" / "stage_sweep.py", "eyes", "--key", ITEMS_1130_KEY, "--out", s1130],
                    code, env, logs / "eyes_1130.log")
                timings["eyes_items_1130"] = round(time.time() - t0, 1)
            if "l1" in levels and not j1205.exists():
                t0 = time.time()
                _sh([EYES_PY, code / "scripts" / "eyes_score.py", "--labels", LABELS_1205, "--json", j1205],
                    code, env, logs / "eyes_1205.log")
                timings["eyes_1205"] = round(time.time() - t0, 1)

        th = threading.Thread(target=eyes_chain)
        th.start()
        jobs = []
        if "l2" in levels:
            for kind, scene in GRID.items():
                for spot in (QUICK_SPOTS if quick else SPOTS):
                    x, y = SPOTS[spot]
                    jobs.append(("grid", (kind, spot), ["grid", str(BENCH / scene), GRID_ITEM, f"{x},{y}",
                                                        str(BENCH / "tucked_joints.json")]))
        if "agree" in levels:
            outcomes = yaml.safe_load((BENCH / "real_outcomes.yaml").read_text())["tries"]
            for mode in (("as_run",) if quick else ("as_run", "current")):
                for name in outcomes:
                    jobs.append((f"agree_{mode}", (mode, name), ["agree", str(THOR_A1 / f"{name}.json"),
                                                                str(BENCH / "real_outcomes.yaml"), mode]))
        t0 = time.time()
        res = twin_cases(code, state, jobs, max(1, a.workers - 1), env, log) if jobs else {}
        timings["twin_cases"] = round(time.time() - t0, 1)
        th.join()
        for cid, r in res.items():
            if cid[0] in ("as_run", "current"):
                agree_rows[cid] = dict(r, kind=outcomes[cid[1]]["kind"])
            else:
                grid_rows[cid] = r
        # phase 2: the rehearsals of the capture looks (all workers)
        if "l2" in levels:
            t0 = time.time()
            _sh([sim_python(), code / "scripts" / "stage_sweep.py", "rehearse", "--out", sweep, "--workers", str(a.workers),
                 "--frames", ",".join(frames)], code, env, logs / "rehearse.log")
            timings["rehearse_capture_1211"] = round(time.time() - t0, 1)
    finally:
        release_lock()
    timings["total"] = round(time.time() - t_all, 1)

    card = Card()
    sets = {}
    if levels & {"l1", "l2"}:
        sets["capture_1211"] = dict(looks=grade_sweep(card, sweep, frames, l2="l2" in levels), dir=str(sweep))
        if "l1" not in levels:
            card.metrics.pop("l1", None)
    if "l1" in levels and not quick and s1130.exists():
        sets["items_1130"] = dict(looks=grade_sweep(card, s1130, None, suffix="_1130", l2=False, table=False), dir=str(s1130))
    if "l1" in levels and j1205.exists():
        sets["looks_1205"] = dict(looks=grade_1205(card, json.loads(j1205.read_text()), yaml.safe_load(LABELS_1205.read_text())),
                                  file=str(j1205))
    if grid_rows:
        grade_grid(card, grid_rows)
        sets["grid"] = dict(cases=len(grid_rows), spots=list(QUICK_SPOTS if quick else SPOTS))
    if agree_rows:
        grade_agree(card, agree_rows)
        sets["agree"] = dict(tries=len({c[1] for c in agree_rows}), outcomes=str(BENCH / "real_outcomes.yaml"))
    doc = dict(name=a.name, made=time.strftime("%Y-%m-%d %H:%M:%S"), code=str(code), commit=a.commit or _git_commit(code),
               code_state=state, quick=quick, levels=sorted(levels), workers=a.workers, timings=timings, sets=sets,
               summary={lv: {m: {k: summarize(v) for k, v in kinds.items()} for m, kinds in ms.items()}
                        for lv, ms in card.metrics.items()},
               metrics=card.metrics,
               grid=({"/".join(k): {kk: r.get(kk) for kk in ("ok", "why", "grip", "picked", "secs", "error")}
                      for k, r in grid_rows.items()}),
               agree=({"/".join(k): {kk: r.get(kk) for kk in ("kind", "real_held", "twin_held", "twin_say", "twin_grip",
                                                                "real_grip", "pinned", "twin_steps", "real_steps", "close", "joints",
                                                                "turned_off", "error")}
                       for k, r in agree_rows.items()}))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{a.name}.json"
    path.write_text(json.dumps(doc, indent=1, default=str))
    print(show_text(doc))
    print(f"\n{path} ({path.stat().st_size / 1e3:.0f} kB), {timings['total'] / 60:.1f} min")
    return 0


# --- reading and comparing ------------------------------------------------------------------------------------------
def _fmt_count(s: Dict) -> str:
    if not s or not s.get("n"):
        return "-"
    return f"{s['k']}/{s['n']} {100 * s['rate']:.0f}% [{100 * s['ci95'][0]:.0f}-{100 * s['ci95'][1]:.0f}]"


def show_text(doc: Dict) -> str:
    lines = [f"# scorecard {doc['name']} ({doc['made']}; code state {doc['code_state']}"
             f"{', commit ' + doc['commit'] if doc.get('commit') else ''}{', quick' if doc.get('quick') else ''})"]
    for lv, ms in doc["summary"].items():
        lines.append(f"\n## {lv}")
        for m, kinds in ms.items():
            for k, s in kinds.items():
                if "k" in s:
                    w = ", ".join(f"{x} {c}" for x, c in list(s.get("why", {}).items())[:2])
                    lines.append(f"  {m:18s} {k:22s} {_fmt_count(s):26s} {w[:110]}")
                else:
                    lines.append(f"  {m:18s} {k:22s} n {s['n']:<3d} median {s['median']}  p90 {s['p90']}")
    lines.append(f"\ntimings (s): {doc.get('timings')}")
    return "\n".join(lines)


def compare_metric(ma: Dict, mb: Dict, tol: Optional[float] = None) -> Dict:
    """One metric of one kind, A vs B, paired by case. count: k/n each, the flips (won: fail -> pass, lost: pass ->
    fail) and McNemar's exact p. value (lower is better): cases worse / better by more than tol, sign-test p. flag:
    'WORSE' / 'BETTER' beyond noise (p < P_NOISE), '' otherwise (and always '' for values without a tol)."""
    ca, cb = ma["cases"], mb["cases"]
    common = [c for c in ca if c in cb]
    if common and (len(common) < len(ca) or len(common) < len(cb)):  # e.g. a quick run vs a full one: the shared cases
        ma = dict(ma, cases={c: ca[c] for c in common})
        mb = dict(mb, cases={c: cb[c] for c in common})
    out = dict(type=ma["type"], a=summarize(ma), b=summarize(mb), paired=len(common),
               only_shared=len(common) < max(len(ca), len(cb)) and bool(common))
    if ma["type"] == "count":
        lost = sorted(c for c in common if ca[c] and not cb[c])
        won = sorted(c for c in common if cb[c] and not ca[c])
        p = mcnemar_p(len(lost), len(won))
        out.update(lost=lost, won=won, p=round(p, 4))
        ra, rb = out["a"]["rate"], out["b"]["rate"]
        out["change"] = None if ra is None or rb is None else round(rb - ra, 3)
        if common:
            flag = "WORSE" if len(lost) > len(won) and p < P_NOISE else "BETTER" if len(won) > len(lost) and p < P_NOISE else ""
        else:  # nothing paired: the intervals must not overlap
            ia, ib = out["a"]["ci95"], out["b"]["ci95"]
            flag = "WORSE" if ib[1] < ia[0] else "BETTER" if ib[0] > ia[1] else ""
        out["flag"] = flag
        return out
    worse = sorted(c for c in common if tol is not None and cb[c] - ca[c] > tol)
    better = sorted(c for c in common if tol is not None and ca[c] - cb[c] > tol)
    p = mcnemar_p(len(worse), len(better))
    ma_, mb_ = out["a"]["median"], out["b"]["median"]
    out.update(lost=worse, won=better, p=round(p, 4), tol=tol,
               change=None if ma_ is None or mb_ is None else round(mb_ - ma_, 1))
    out["flag"] = "" if tol is None else ("WORSE" if len(worse) > len(better) and p < P_NOISE else
                                          "BETTER" if len(better) > len(worse) and p < P_NOISE else "")
    return out


def diff_docs(da: Dict, db: Dict) -> Dict:
    """Every (level, metric, kind) the two runs share, compared."""
    out: Dict[str, Dict[str, Dict[str, Dict]]] = {}
    for lv, ms in da["metrics"].items():
        for m, kinds in ms.items():
            for k, ma in kinds.items():
                mb = ((db["metrics"].get(lv) or {}).get(m) or {}).get(k)
                if mb is None or mb["type"] != ma["type"]:
                    continue
                out.setdefault(lv, {}).setdefault(m, {})[k] = compare_metric(ma, mb, TOL.get(m))
    return out


def diff_text(da: Dict, db: Dict, d: Dict) -> str:
    def changed(c):
        """A row worth a line: a flag, a flip, a change in the count; a measurement that moved (times: >= 1 s)."""
        if c["flag"] or c["lost"] or c["won"]:
            return True
        if c.get("change") is None:
            return False
        return abs(c["change"]) >= (1.0 if c["type"] == "value" and c.get("tol") is None else 1e-9)

    def side(s, typ):
        if typ == "count":
            return _fmt_count(s)
        return f"med {s['median']} (n {s['n']})" if s.get("n") else "-"

    lines = [f"# scorecard diff: {da['name']} -> {db['name']}",
             f"A {da['name']}: state {da['code_state']}{', commit ' + da['commit'] if da.get('commit') else ''}"
             f"{', quick' if da.get('quick') else ''}; B {db['name']}: state {db['code_state']}"
             f"{', commit ' + db['commit'] if db.get('commit') else ''}{', quick' if db.get('quick') else ''}",
             "Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact"
             " McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test)."
             " Where the runs' case sets differ (quick vs full), both sides count only the shared cases.", ""]
    flagged = []
    for lv, ms in d.items():
        rows = [(m, k, c) for m, kinds in ms.items() for k, c in kinds.items()]
        shown = [(m, k, c) for m, k, c in rows if changed(c)]
        lines.append(f"## {lv}: {len(rows) - len(shown)} of {len(rows)} metric x kind rows unchanged"
                     + (f" ({', '.join(sorted({m for m, _, _ in rows}))})" if rows else ""))
        if shown:
            lines.append(f"| metric | kind | A | B | change | won / lost | p | |")
            lines.append("|---|---|---|---|---|---|---|---|")
        for m, k, c in rows:
            if (m, k, c) in shown:
                ch = "" if c.get("change") is None else (f"{100 * c['change']:+.0f} pts" if c["type"] == "count" else f"{c['change']:+.1f}")
                wl = f"{len(c['won'])} / {len(c['lost'])}" if (c["type"] == "count" or c.get("tol")) else ""
                lines.append(f"| {m} | {k} | {side(c['a'], c['type'])} | {side(c['b'], c['type'])} | {ch} | {wl} | "
                             f"{c['p'] if wl else ''} | {c['flag']} |")
                if c["flag"] or (c["type"] == "count" and (c["won"] or c["lost"])):
                    flagged.append((lv, m, k, c))
        lines.append("")
    lines.append("## Flips (cases that changed)")
    for lv, m, k, c in flagged:
        if c["lost"]:
            lines.append(f"- {lv} {m} {k}: lost {', '.join(c['lost'][:8])}{' ...' if len(c['lost']) > 8 else ''}")
        if c["won"]:
            lines.append(f"- {lv} {m} {k}: won {', '.join(c['won'][:8])}{' ...' if len(c['won']) > 8 else ''}")
    worse = [f"{lv} {m} {k}" for lv, ms in d.items() for m, kinds in ms.items() for k, c in kinds.items() if c["flag"] == "WORSE"]
    better = [f"{lv} {m} {k}" for lv, ms in d.items() for m, kinds in ms.items() for k, c in kinds.items() if c["flag"] == "BETTER"]
    lines += ["", f"**Worse beyond noise:** {', '.join(worse) or 'none'}", f"**Better beyond noise:** {', '.join(better) or 'none'}",
              "**Merge rule:** " + ("passes (no kind worse beyond noise)" if not worse else "fails unless the user accepts the trade")]
    return "\n".join(lines)


def load_doc(name: str) -> Dict:
    p = Path(name)
    if not p.suffix:
        p = RESULTS / f"{name}.json"
    return json.loads(p.read_text())


def diff(a) -> int:
    da, db = load_doc(a.a), load_doc(a.b)
    txt = diff_text(da, db, diff_docs(da, db))
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    return 0


def show(a) -> int:
    print(show_text(load_doc(a.name)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--code", default=str(REPO), help="the checkout to score (roplay/, configs/, scripts/, data linked)")
    r.add_argument("--commit", default=None, help="the commit the code is (an export has no git)")
    r.add_argument("--levels", default="l1,l2,agree")
    r.add_argument("--quick", action="store_true")
    r.add_argument("--workers", type=int, default=3, help="processes at most (the Mac is shared: 3)")
    r.add_argument("--fresh", action="store_true", help="ignore the cache: run every case again")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--out", default=None)
    s = sub.add_parser("show")
    s.add_argument("name")
    a = ap.parse_args(argv)
    return {"run": run, "diff": diff, "show": show}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
