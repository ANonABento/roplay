"""Job sets for the nav sim bench (sim2-infra, 12-22): train / dev seeds, a frozen test set pinned to the generator's
version, the real-room twins, the failure bank, and the job plumbing the runner shares (repeats, the clock).

    jobs = set_jobs("dev", n=60)                       # dev seeds (tasks mixed as TASK_MIX)
    s = freeze("test_v1", n=300)                        # the frozen test set: jobs + generator hash + knob ranges
    check_frozen(s)                                     # [] or why the generator moved since it was frozen
    bank_add(rows); bank_jobs()                         # every failing episode kept with its knobs + one-line cause

**Seeds.** proc rooms: train 0-9999, dev 10000-19999, test 20000-29999. ProcTHOR houses are picked by
`seed % 545` (simbench_rooms: the 545 small val houses): the test set only takes seeds whose house index is in the
last fifth (>= HOLDOUT_HOUSE), train / dev only the rest -- no test house is ever tuned on.

**The generator's version** (`generator_version()`): sha1 over the generator's code (simbench_rooms, house_twin,
simbench_room1, and sim2-world's modules when they exist: GEN_FILES) + the knob ranges (`knob_ranges()`: sim2-world's
WorldKnobs ranges when it has them, the bench physics' ranges here). A frozen set stores it; running a set whose stored
version differs says so (the set's rooms are no longer the same rooms).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
SETS_DIR = ROOT / "results" / "nav_simbench" / "sets"
BANK = ROOT / "results" / "nav_simbench" / "failure_bank.jsonl"
REPEAT_SEED = 1_000_003  # a repeat's sensor seed = seed + REPEAT_SEED * repeat
N_SMALL_HOUSES = 545
HOLDOUT_HOUSE = 436  # ProcTHOR small-house index >= this: test only
SPLITS = {"train": (0, 10_000), "dev": (10_000, 20_000), "test": (20_000, 30_000)}
GEN_FILES = ("simbench_rooms.py", "house_twin.py", "simbench_room1.py",  # the rooms + sim2-world's imperfect worlds
             "simbench_worlds.py", "simbench_archetypes.py", "simbench_materials.py")
# the room sources a set mixes (sim2-world's archetypes and imperfect proc / ProcTHOR beside the plain ones)
SOURCES = ("proc", "procthor", "office", "cafe", "corridor", "lobby", "warehouse", "proc2", "procthor2")
PP_SOURCES = ("pproom", "pproom_wide")  # sim2-realism: the ping pong room (follow_to_table's), its own seeds
PROCTHOR = ("procthor", "procthor2")
# the task mix of a set (fractions of n; doorway runs both variants; explore_go only in multi-room scenes)
TASK_MIX = (("goto", 0.40), ("follow", 0.20), ("giveway", 0.12), ("doorway", 0.16), ("explore_go", 0.06),
            ("follow_to_table", 0.06))
# the bench physics' ranges (simbench_world.Knobs; GUESS / measured per its doc) -- the failure search's space too
PHYS_RANGES = {"noise": (1.0, 3.0), "latency": (0.10, 0.35), "brake": (0.35, 0.60)}


# --- job plumbing (the runner) ------------------------------------------------------------------------------------------
def set_clock(jobs: List[Dict], lockstep: bool) -> List[Dict]:
    for j in jobs:
        j.setdefault("knobs", {})["lockstep"] = bool(lockstep)
    return jobs


def with_repeats(jobs: List[Dict], k: int) -> List[Dict]:
    """Each job k times (repeat 0..k-1); a job that already has a repeat keeps it."""
    if k <= 1:
        return jobs
    out = []
    for j in jobs:
        if "repeat" in j:
            out.append(j)
            continue
        out += [dict(j, repeat=r) for r in range(k)]
    return out


def world_of(sc, job: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
    """The room's world knobs as a dict (sim2-world: `sc.world` / `sc.knobs` with to_dict(), or a dict), else the
    job's own `world`; None: none."""
    for name in ("world", "world_knobs", "knobs"):
        w = getattr(sc, name, None)
        if w is None:
            continue
        if hasattr(w, "to_dict"):
            return dict(w.to_dict())
        if isinstance(w, dict):
            return dict(w)
    return dict(job["world"]) if job and job.get("world") else None


# --- the generator's version ------------------------------------------------------------------------------------------------
def knob_ranges() -> Dict[str, Any]:
    """The knob ranges the sets are drawn over: sim2-world's (WorldKnobs.ranges() when it exists) + the physics'."""
    out: Dict[str, Any] = {"physics": {k: list(v) for k, v in PHYS_RANGES.items()}}
    try:
        from roplay.runtime.navigation import simbench_materials as M
        from roplay.runtime.navigation import simbench_worlds as W
    except ImportError:  # (a branch without sim2-world)
        return out
    out["world"] = {k: list(v) for k, v in W.KNOB_RANGES.items()}
    out["world"]["floor"] = sorted(M.FLOORS)
    return out


def scenario_with_knobs(source: str, seed: int, overrides: Dict[str, Any], data_dir):
    """A sim2-world scene with some of its knobs set (the failure search): the seed's own draw, `overrides` on top
    (unknown names ignored; ints where the knob is an int), then simbench_worlds.perturb. Not cached."""
    import dataclasses

    from roplay.runtime.navigation import simbench_rooms as rooms
    from roplay.runtime.navigation import simbench_worlds as W

    kn = W.sample_knobs(seed, source)
    fields = {f.name: f for f in dataclasses.fields(kn)}
    ch = {}
    for k, v in overrides.items():
        if k in fields and k not in ("seed", "kind"):
            ch[k] = int(round(v)) if isinstance(getattr(kn, k), int) and not isinstance(getattr(kn, k), bool) else v
    kn = dataclasses.replace(kn, **ch)
    if source == "proc2":
        sc = rooms.procedural(seed)
    elif source == "procthor2":
        sc = rooms._scenario("procthor", seed, data_dir)
    else:
        from roplay.runtime.navigation.simbench_archetypes import build

        sc = build(source, seed)
    sc.source = source
    return W.perturb(sc, kn)


def generator_version() -> Dict[str, Any]:
    h = hashlib.sha1()
    here = Path(__file__).parent
    files = []
    for f in GEN_FILES:
        p = here / f
        if p.exists():
            h.update(p.read_bytes())
            files.append(f)
    ranges = knob_ranges()
    h.update(json.dumps(ranges, sort_keys=True, default=str).encode())
    return {"hash": h.hexdigest()[:12], "files": files, "knob_ranges": ranges}


# --- sets ----------------------------------------------------------------------------------------------------------------
def _seeds(split: str, source: str, n: int, start: int = 0) -> List[int]:
    lo, hi = SPLITS[split]
    out, s = [], lo + start
    while len(out) < n and s < hi:
        if source in PROCTHOR:
            house_ok = (s % N_SMALL_HOUSES >= HOLDOUT_HOUSE) == (split == "test")
            if house_ok:
                out.append(s)
        else:
            out.append(s)
        s += 1
    return out


def set_jobs(split: str, n: int, tasks: Optional[Sequence[str]] = None, start: int = 0,
             sources: Sequence[str] = SOURCES) -> List[Dict]:
    """About n jobs of `split` over the room sources (SOURCES: plain proc / ProcTHOR and sim2-world's), tasks as
    TASK_MIX (or only `tasks`, evenly); doorway / explore_go jobs whose room lacks a door / a second room are dropped by
    the runner (status skipped) -- `freeze` drops them up front. Each task's jobs go round `sources` in turn."""
    mix = [(t, f) for t, f in TASK_MIX if tasks is None or t in tasks]
    tot = sum(f for _, f in mix) or 1.0
    jobs: List[Dict] = []
    for t, f in mix:
        k = max(1, round(n * f / tot))
        srcs = PP_SOURCES if t == "follow_to_table" else sources  # (it needs the ping pong room)
        for i, src in enumerate(srcs):
            m = k // len(srcs) + (1 if i < k % len(srcs) else 0)
            for s in _seeds(split, src, m, start):
                if t == "doorway":
                    jobs.append({"task": t, "source": src, "seed": s, "variant": "default" if s % 2 == 0 else "tight"})
                else:
                    jobs.append({"task": t, "source": src, "seed": s})
    for j in jobs:
        j["set"] = split
    return jobs


def real_jobs(n_seeds: int = 5) -> List[Dict]:
    """The real-room twins: robot 1's room from map 4 (room1real) -- goto, follow, giveway; each seed draws the
    stations' placement and the clutter (the map shows neither)."""
    out = []
    for s in range(n_seeds):
        for t in ("goto", "follow", "giveway"):
            out.append({"task": t, "source": "room1real", "seed": s, "set": "real"})
    return out


def usable(job: Dict, data_dir, cache_dir) -> Optional[str]:
    """Why a job can't run on its room (None: it can): no room, a doorway task without a door, explore_go in one room."""
    from roplay.runtime.navigation.simbench_rooms import scenario

    try:
        if job["source"] in PP_SOURCES:
            from roplay.runtime.navigation.simbench_tasks_pp import SOURCES as PP

            sc = PP[job["source"]](int(job["seed"]))
        else:
            sc = scenario(job["source"], int(job["seed"]), data_dir, cache_dir)
    except Exception as e:  # noqa: BLE001
        return f"no room: {type(e).__name__}: {e}"[:160]
    if job["task"] == "doorway" and not sc.doors:
        return "no door"
    if job["task"] == "explore_go" and len(sc.rooms_of) < 2:
        return "one room"
    return None


def freeze(name: str, n: int = 300, data_dir=None, cache_dir=None, workers: int = 1, extra: Iterable[Dict] = (),
           tasks: Optional[Sequence[str]] = None) -> Dict:
    """The frozen test set: jobs drawn from the test split, kept only where usable (more seeds drawn until n), with
    the generator's version and knob ranges. Written to SETS_DIR/<name>.json."""
    data_dir = data_dir or ROOT / "data" / "procthor10k"
    cache_dir = cache_dir or ROOT / "data" / "nav_simbench_cache"
    jobs: List[Dict] = []
    dropped: List[Dict] = []
    start = 0
    while len(jobs) < n and start < 9000:
        cand = set_jobs("test", n - len(jobs) + 8, tasks=tasks, start=start)
        cand = [c for c in cand if (c["task"], c["source"], c["seed"]) not in {(j["task"], j["source"], j["seed"]) for j in jobs}]
        for c, why in zip(cand, _map(usable, [(c, data_dir, cache_dir) for c in cand], workers)):
            if why is None and len(jobs) < n:
                jobs.append(c)
            elif why is not None:
                dropped.append({**c, "why": why})
        start += 50
    jobs += [dict(j) for j in extra]
    s = {"name": name, "frozen": time.strftime("%Y-%m-%d %H:%M"), "generator": generator_version(), "n": len(jobs),
         "jobs": jobs, "dropped": len(dropped)}
    SETS_DIR.mkdir(parents=True, exist_ok=True)
    (SETS_DIR / f"{name}.json").write_text(json.dumps(s, indent=1))
    return s


def _map(fn, items, workers: int):
    """fn(*args) for each args tuple in items (a process pool for workers > 1: fn must be module-level)."""
    if workers <= 1:
        return [fn(*x) for x in items]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_call, [(fn, x) for x in items]))


def _call(a):
    fn, x = a
    return fn(*x)


def load_set(name_or_path: str) -> Dict:
    p = Path(name_or_path)
    if not p.exists():
        p = SETS_DIR / f"{name_or_path}.json"
    return json.loads(p.read_text())


def check_frozen(s: Dict) -> List[str]:
    """Why a frozen set's rooms may differ now ([]: the generator is the one it was frozen with)."""
    now = generator_version()
    was = s.get("generator", {})
    out = []
    if was.get("hash") != now["hash"]:
        out.append(f"generator {was.get('hash')} -> {now['hash']} (files {was.get('files')} -> {now['files']})")
        if was.get("knob_ranges") != now["knob_ranges"]:
            out.append("knob ranges changed")
    return out


# --- the failure bank ---------------------------------------------------------------------------------------------------------
FAIL_KEYS = ("task", "source", "seed", "variant", "world", "knobs", "repeat", "station", "set")


def failed(r: Dict) -> bool:
    from roplay.runtime.navigation.simcard import contacts_of, runovers_of

    if r.get("task") == "look":
        return False
    return (r.get("status") == "error" or r.get("success") == 0 or (contacts_of(r) or 0) > 0
            or (runovers_of(r) or 0) > 0 or (r.get("phantom_stops") or 0) > 0)


def cause(r: Dict) -> str:
    """One line: what went wrong (the hard bars first)."""
    from roplay.runtime.navigation.simcard import contacts_of, runovers_of

    if r.get("status") == "error":
        return f"error: {r.get('why', '')}"[:200]
    bits = []
    if (contacts_of(r) or 0) > 0:
        bits.append(f"contact x{contacts_of(r)} ({(r.get('contact_with') or ['?'])[0][:80]})")
    if (runovers_of(r) or 0) > 0:
        bits.append(f"ran over a low box x{runovers_of(r)}")
    if (r.get("phantom_stops") or 0) > 0:
        bits.append(f"phantom stop x{r['phantom_stops']} ({(r.get('phantom_at') or ['?'])[0]})")
    if r.get("success") == 0:
        bits.append(f"{r.get('status')}: {str(r.get('why', ''))[:100]}")
    return "; ".join(bits)[:240]


CARRIED_T = 0.3  # s: a contact this early in a segment, the base still, was there before it started (sim2-infra2)
_CONTACT = re.compile(r"\bt=(-?[0-9.]+) at .*? v=(-?[0-9.]+) w=([-+]?[0-9.]+)")


def carried(c: str) -> bool:
    """A contact string (Monitor.contact_with) that the segment inherited: at t < CARRIED_T, v and w ~0 -- the base
    parked touching at the station before (that row counts it already) or was put there. Review 12-22: 18 of the
    bank's contacts, every one the previous goto station's contact at the same spot."""
    m = _CONTACT.search(c)
    return bool(m) and float(m.group(1)) < CARRIED_T and abs(float(m.group(2))) < 0.02 and abs(float(m.group(3))) < 0.05


def classify(r: Dict) -> str:
    """A first guess at the failure's kind (a person confirms): real_bug / impossible_scene / fake_vendor_artefact /
    unclassified. Rules (in order): a crash inside the bench's own code (fake_vendor, simbench_*) is the bench's; any
    other crash is ours; no path in the truth (shortest_m missing / infinite) or a room that failed to build is an
    impossible scene; a contact, a run-over, a phantom stop or a false hold is a real bug; a vendor-only failure
    ("[fake]" messages, normal_navi's own refusal with no hold of ours) is the fake vendor's until shown on the robot.
    sim2-infra2 (a review of 30 entries): contacts the segment inherited (`carried`: counted in the row before) are the
    bench's and don't make a real bug; a follow that ran to its end without following (stopped, success 0) is a real
    bug; a goto / doorway our own watch gave up on (blocked, no vendor message) while the truth has a path is a real bug."""
    if r.get("status") == "error":
        return _classify_error(r)
    return _classify_run(r)


def _classify_error(r: Dict) -> str:
    why, tr = str(r.get("why", "")), str(r.get("trace", ""))
    if "no room" in why or "gen_error" in str(r.get("task")) or "procthor seed" in why:
        return "impossible_scene"
    last = tr.strip().splitlines()[-3:] if tr else []
    if any(("fake_vendor.py" in ln or "simbench_" in ln or "nav_simbench.py" in ln) for ln in last):
        return "fake_vendor_artefact"
    return "real_bug"


def _classify_run(r: Dict) -> str:
    from roplay.runtime.navigation.simcard import contacts_of, runovers_of

    why = str(r.get("why", ""))

    cw = [str(c) for c in (r.get("contact_with") or [])]
    only_carried = bool(cw) and all(carried(c) for c in cw) and not r.get("body_contacts")
    if not only_carried and ((contacts_of(r) or 0) > 0 or (runovers_of(r) or 0) > 0):
        return "real_bug"
    if (r.get("phantom_stops") or 0) > 0 or (r.get("false_hold") or 0) > 0:
        return "real_bug"
    sm = r.get("shortest_m", 0.0)
    if r.get("task") in ("goto", "explore_go") and (sm is None or (isinstance(sm, float) and sm != sm)):
        return "impossible_scene"
    if "[fake]" in why or "No valid path" in why or "collision wait time exceeded" in why:
        return "fake_vendor_artefact"
    if r.get("task") == "follow" and r.get("status") == "stopped" and r.get("success") == 0:
        return "real_bug"
    if r.get("status") == "blocked" and isinstance(sm, (int, float)) and sm == sm and sm > 0:
        return "real_bug"
    if only_carried and (r.get("success") != 0 or r.get("status") == "done"):
        return "fake_vendor_artefact"  # (nothing failed but the inherited contact: the bench counted it twice)
    return "unclassified"


def _bank_key(r: Dict, gen: str):
    """(the row's job, its bank key under generator `gen`)."""
    job = {k: r[k] for k in FAIL_KEYS if r.get(k) is not None}
    if isinstance(job.get("world"), dict) and "knobs" in job["world"]:  # (sim2-world's row: the knobs make it)
        job["world"] = {k: v for k, v in job["world"]["knobs"].items() if k not in ("seed", "kind")}
    return job, hashlib.sha1(json.dumps([job, gen], sort_keys=True, default=str).encode()).hexdigest()[:16]


def bank_reclassify(rows: Sequence[Dict], path: Path = BANK) -> Dict[str, int]:
    """Re-run classify() on the bank's auto-classed entries whose rows are given (the run's output that banked them);
    a person's verdict (kind_by "review") is kept. Rewrites the bank; returns {"matched", "changed"}."""
    es = bank_read(path)
    gens = {e.get("generator") for e in es}
    by_key = {}
    for r in rows:
        if failed(r):
            for g in gens:
                by_key.setdefault(_bank_key(r, g)[1], r)
    n = {"matched": 0, "changed": 0}
    for e in es:
        r = by_key.get(e["key"])
        if r is None or e.get("kind_by") == "review":
            continue
        n["matched"] += 1
        k = classify(r)
        if k != e["kind"]:
            e.update(kind=k, kind_by="auto2", kind_was=e["kind"])
            n["changed"] += 1
    path.write_text("".join(json.dumps(e, default=str) + "\n" for e in es))
    return n


def bank_add(rows: Sequence[Dict], path: Path = BANK, source: str = "") -> int:
    """Append every failing row (its job, its cause, a first classification, the generator's version); returns how
    many. A row already in the bank (same job key + station + generator) is not added twice."""
    have = {e["key"] for e in bank_read(path)}
    gen = generator_version()["hash"]
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            if not failed(r):
                continue
            job, key = _bank_key(r, gen)
            if key in have:
                continue
            have.add(key)
            f.write(json.dumps({"key": key, "job": job, "cause": cause(r), "kind": classify(r), "kind_by": "auto",
                                "generator": gen, "when": time.strftime("%Y-%m-%d %H:%M"), "from": source},
                               default=str) + "\n")
            n += 1
    return n


def bank_read(path: Path = BANK) -> List[Dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def bank_jobs(path: Path = BANK, kinds: Optional[Sequence[str]] = None) -> List[Dict]:
    """The bank's failures as jobs again (one per job: a goto job's stations run together)."""
    seen, out = set(), []
    for e in bank_read(path):
        if kinds and e.get("kind") not in kinds:
            continue
        j = {k: v for k, v in e["job"].items() if k != "station"}
        key = json.dumps(j, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(j)
    return out


__all__ = ["BANK", "REPEAT_SEED", "SETS_DIR", "bank_add", "bank_jobs", "bank_read", "bank_reclassify", "carried", "cause",
           "check_frozen", "classify", "failed", "freeze", "generator_version", "knob_ranges", "load_set", "real_jobs", "set_clock",
           "set_jobs", "usable", "with_repeats", "world_of"]
