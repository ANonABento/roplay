"""V3's gate: score a skill package on a frozen set of twin cases, next to the shape-only planner
re-scored in the same code state, with paired comparisons and 95 % Wilson intervals.

A case is (seed, item) on demo 1's real table (`grasp_bench.demo_table`): 3-6 random items, the
robot in its real crouch, right arm. Every item of the skill's kind on the seed's table is a case.
Each case runs the full rehearsal (look -> pick -> drop in the bin -> home, touching nothing else)
in a fresh twin, so cases are independent and can run in parallel.

Results are cached per (package hash, case, code state). The code state is the git HEAD plus a hash
of the working tree's diff under roplay/ and configs/robots, so a result is reused only while the
twin and planner code are exactly as they were; the shape-only baseline is therefore re-scored
whenever the code changed (other sessions edit roplay/sim/ while we run).

    python -m roplay.vid2sim.regress configs/skills/pick_soda_cup.json --kind "paper cup" --seeds 0-29
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.storage.schemas import SkillPackage

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "data" / "vid2sim" / "regress_cache.jsonl"
Case = Tuple  # (seed, item name) or (seed, item name, subst): subst = JSON of the item put in (kind_cases)


def code_state() -> str:
    """git HEAD + hash of the uncommitted diff of the code the twin runs (the gate's own code in
    roplay/vid2sim/ is left out: it doesn't change what the twin does)."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        diff = subprocess.run(["git", "diff", "HEAD", "--", "roplay", "configs/robots", ":(exclude)roplay/vid2sim"], cwd=REPO,
                              capture_output=True, text=True).stdout
    except OSError:
        return "unknown"
    # the generated robot model and the reach maps are built per machine and change the plans (the same
    # commit scored the mug's shape-only baseline 1/20 on one machine and 8/20 on another): part of the state
    h = hashlib.sha1()
    for f in sorted((REPO / "data" / "twin").rglob("*.xml")) + sorted((REPO / "data" / "reach").rglob("*")):
        if f.is_file():
            h.update(f"{f.relative_to(REPO)}:{f.stat().st_size}".encode())
    return f"{head[:10]}+{hashlib.sha1(diff.encode()).hexdigest()[:10]}+{h.hexdigest()[:8]}"


def package_hash(skill: Optional[SkillPackage]) -> str:
    if skill is None:
        return "shape"
    return hashlib.sha1(skill.model_dump_json().encode()).hexdigest()[:12]


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b (pass->fail) vs c (fail->pass) flips."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cases(kind: str, seeds: Sequence[int]) -> List[Case]:
    """Every item of `kind` on the demo tables of `seeds`."""
    from roplay.sim.grasp_bench import demo_table
    from roplay.vid2sim.twin import demo_start

    st = demo_start()
    return [(s, it.name) for s in seeds for it in demo_table(s, st).items if it.kind == kind]


def kind_cases(skill: SkillPackage, seeds: Sequence[int], jitter: float = 0.05, mesh: str = "") -> List[Case]:
    """One case per seed with the skill's own item on demo 1's table: its first tag, shape and size
    (size jittered +-5 %, a box turned up to +-0.6 rad), put at a random spot in the right arm's easy
    zone (10-22 cm in from the table's near edge, 2-22 cm right of centre); the seed's other items
    stay, minus any that would overlap it. The set tests the skill, not the arm's reach."""
    oa = skill.object_abstraction
    out = []
    for s in seeds:
        rng = np.random.default_rng(5000 + s)
        f = float(rng.uniform(1 - jitter, 1 + jitter))
        dm = oa.dimensions_m
        if mesh:  # a mesh asset (configs/items/<mesh>) at its own size, turned any way
            from roplay.sim.mesh_items import size

            shape, dims = "mesh", size(mesh)
        elif oa.primitive_type == "cylinder":
            shape, dims = "cylinder", [dm["radius"] * f, dm["height"] * f]
        else:
            shape, dims = "box", [dm["x"] * f, dm["y"] * f, dm["z"] * f]
        yaw = float(rng.uniform(-math.pi, math.pi)) if mesh else (float(rng.uniform(-0.6, 0.6)) if shape == "box" else 0.0)
        sub = {"kind": oa.semantic_tags[0], "shape": shape, "dims": [round(d, 4) for d in dims], "mesh": mesh,
               "mass": oa.physical_priors.estimated_mass_kg, "yaw": yaw,
               "dx": float(rng.uniform(0.10, 0.22)), "y": float(rng.uniform(-0.22, -0.02))}
        out.append((s, f"{sub['kind'].replace(' ', '_')}_0", json.dumps(sub, sort_keys=True)))
    return out


def _r(it) -> float:
    return it.dims[0] if it.shape == "cylinder" else 0.5 * float(np.hypot(*it.dims[:2]))


def case_table(case: Case):
    from roplay.sim.grasp_bench import demo_table
    from roplay.sim.tabletop import ItemMeas
    from roplay.vid2sim.twin import demo_start

    meas = demo_table(case[0], demo_start())
    if len(case) > 2 and case[2]:
        sub = json.loads(case[2])
        if sub.get("mesh"):  # tabletop measurements know only boxes / cylinders: build the Scene directly
            from roplay.vid2sim.twin import mesh_table

            x, y = meas.table.near_x + sub["dx"], sub["y"]
            r_new = 0.5 * float(np.hypot(*sub["dims"][:2]))
            keep = [o for o in meas.items if np.hypot(o.x - x, o.y - y) > _r(o) + r_new + 0.04]
            return mesh_table(sub["mesh"], sub["kind"], x=x, y=y, yaw=sub["yaw"], mass=sub["mass"], others=keep)
        new = ItemMeas(name=case[1], kind=sub["kind"], shape=sub["shape"], dims=sub["dims"], mass=sub["mass"],
                       yaw=sub["yaw"], x=meas.table.near_x + sub["dx"], y=sub["y"], rgba=[0.9, 0.3, 0.1, 1.0])
        keep = [o for o in meas.items if np.hypot(o.x - new.x, o.y - new.y) > _r(o) + _r(new) + 0.04]
        meas = meas.model_copy(update={"items": [new] + keep})
    return meas


def _run_case(args) -> Dict:
    case, skill_json = args[0], args[1]
    drop_json = args[2] if len(args) > 2 else None
    item = case[1]
    from roplay.sim.grasp_bench import reason
    from roplay.vid2sim.twin import demo_start, rehearse_with

    st = demo_start()
    lib = None
    if skill_json is not None:
        sk = SkillPackage.model_validate_json(skill_json)
        lib = {sk.skill_id: sk}
    if drop_json is not None:  # an edited bin drop (the loop may change how the held item goes into the bin)
        dk = SkillPackage.model_validate_json(drop_json)
        lib = dict(lib or {})
        lib["drop_in_bin"] = dk
    try:
        out = rehearse_with(case_table(case), item, lib, start_joints=st)
        why = reason(out)
        notes = ((out.get("pick") or {}).get("data") or {}).get("plan_notes") or []
        return {"ok": bool(out.get("ok")), "why": why, "grip": out.get("grip"), "skill": out.get("skill"),
                "picked": (out.get("pick") or {}).get("status") == "done",  # held after the lift (drop aside)
                "notes": [str(n)[:140] for n in notes[-6:]],  # the planner's last reasons (for the proposer)
                "after_pick": out.get("after_pick") or {},
                # the drop's own receipt when it failed: stage, what it said (the proposer can't fix a drop blind)
                "drop": {k: str((out.get("drop") or {}).get(k))[:160] for k in ("status", "stage", "say")}
                if out.get("drop") and not (out.get("drop") or {}).get("ok") else {}}
    except Exception as e:  # noqa: BLE001 -- a crash is a failure with its reason
        return {"ok": False, "why": f"crash: {type(e).__name__}: {e}"[:100]}


def _load_cache() -> Dict[str, Dict]:
    out = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def score(skill: Optional[SkillPackage], case_list: Sequence[Case], jobs: int = 4, state: Optional[str] = None,
          drop: Optional[SkillPackage] = None,
          use_cache: bool = True) -> Dict[Case, Dict]:
    """Run (or reuse) every case for one package (None = shape-only). Returns {case: result}."""
    state = state or code_state()
    ph = package_hash(skill) + (f"+drop{package_hash(drop)}" if drop is not None else "")
    cache = _load_cache() if use_cache else {}
    res: Dict[Case, Dict] = {}
    todo = []
    for c in case_list:
        key = _key(state, ph, c)
        hit = cache.get(key)
        # a drop failure cached before results carried the drop's receipt is run again (the loop needs it)
        if hit and not (hit["result"].get("why") == "drop failed" and "drop" not in hit["result"]):
            res[c] = hit["result"]
        else:
            todo.append(c)
    if todo:
        sj = skill.model_dump_json() if skill is not None else None
        with ProcessPoolExecutor(jobs) as ex:
            dj = drop.model_dump_json() if drop is not None else None
            outs = list(ex.map(_run_case, [(c, sj, dj) for c in todo]))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as f:
            for c, r in zip(todo, outs):
                res[c] = r
                f.write(json.dumps({"key": _key(state, ph, c), "result": r}) + "\n")
    return res


def _key(state: str, ph: str, c: Case) -> str:
    sub = hashlib.sha1(c[2].encode()).hexdigest()[:8] if len(c) > 2 and c[2] else ""
    return f"{state}|{ph}|{c[0]}|{c[1]}" + (f"|{sub}" if sub else "")


def summary(res: Dict[Case, Dict]) -> Dict:
    k, n = sum(r["ok"] for r in res.values()), len(res)
    lo, hi = wilson(k, n)
    out = {"ok": k, "n": n, "rate": round(k / max(n, 1), 3), "ci95": [round(lo, 3), round(hi, 3)]}
    if all("picked" in r for r in res.values()):
        out["picked"] = sum(r["picked"] for r in res.values())
    return out


def compare(new: Dict[Case, Dict], old: Dict[Case, Dict]) -> Dict:
    """Paired: cases that flipped each way, and McNemar's p."""
    common = [c for c in new if c in old]
    lost = [c for c in common if old[c]["ok"] and not new[c]["ok"]]
    won = [c for c in common if new[c]["ok"] and not old[c]["ok"]]
    return {"won": len(won), "lost": len(lost), "p": round(mcnemar_p(len(lost), len(won)), 4),
            "lost_cases": [list(c) for c in lost], "won_cases": [list(c) for c in won]}


def accept(new: Dict[Case, Dict], old: Dict[Case, Dict]) -> bool:
    """The V3 gate (docs/research/vid2sim.md): more cases pass, and either none that passed now
    fails, or one does but at least three more were won (a 1-in-N flip is within the twin's noise
    when the change is clearly better elsewhere)."""
    c = compare(new, old)
    return c["won"] > c["lost"] and (c["lost"] == 0 or (c["lost"] <= 1 and c["won"] >= c["lost"] + 3))


def not_worse(new: Dict[Case, Dict], old: Dict[Case, Dict], allow: int = 0) -> bool:
    """The gate: at most `allow` cases that passed before now fail, and at least as many pass."""
    c = compare(new, old)
    return c["lost"] <= allow and sum(r["ok"] for r in new.values()) >= sum(r["ok"] for r in old.values())


def main(argv=None) -> int:
    from roplay.skills import load_skill

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", nargs="?", default="")
    ap.add_argument("--kind", default="", help="score on the demo tables' items of this kind; default: the package's own item put in")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--mesh", default="", help="the package's item as this mesh asset (configs/items/)")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    cs = cases(a.kind, seeds) if a.kind else kind_cases(load_skill(a.package), seeds, mesh=a.mesh)
    state = code_state()
    base = score(None, cs, a.jobs, state)
    print(f"code state {state}; {len(cs)} cases of {a.kind or cs[0][1]!r}")
    print("shape-only:", summary(base))
    if a.package:
        sk = load_skill(a.package)
        new = score(sk, cs, a.jobs, state)
        print(f"{sk.skill_id}:", summary(new))
        print("vs shape-only:", {k: v for k, v in compare(new, base).items() if not k.endswith("cases")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
