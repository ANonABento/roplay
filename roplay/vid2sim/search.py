"""V3, first proposer: plain search over a package's numeric knobs, gated by `regress`.

No model and no knowledge of what is wrong: it tries one knob change at a time (contacts moved
in / out / up / down, the item size, the tilt range, the approach heading, the pre-grasp distance),
screens each on a few cases, scores the survivors on the whole regression set, and keeps a change
only when nothing that passed now fails (paired, `regress.not_worse`) and more cases pass. Every
candidate and score is logged to data/vid2sim/loop/<skill_id>/edits.jsonl.

`break_package` makes the roadmap's V3 test cases: hand-written packages broken the way video
breaks them (contacts +-1-2 cm, wrong size, bad approach).

    python -m roplay.vid2sim.search configs/skills/pick_soda_cup.json --seeds 0-19 --break contacts_out
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.storage.schemas import SkillPackage
from roplay.vid2sim import regress

LOG_DIR = regress.REPO / "data" / "vid2sim" / "loop"


# --- edits ---------------------------------------------------------------------------------------

def _contacts(s: SkillPackage) -> List[str]:
    return sorted({c for g in s.grasps for c in g.contacts})


def _edit(s: SkillPackage, fn: Callable[[dict], None]) -> SkillPackage:
    d = json.loads(s.model_dump_json())
    fn(d)
    return SkillPackage.model_validate(d)


def move_contacts(s: SkillPackage, d_out: float = 0.0, d_up: float = 0.0) -> SkillPackage:
    """Every grasp contact moved d_out along its own outward (horizontal, from the item's axis)
    direction and d_up in height."""
    names = set(_contacts(s))

    def fn(d):
        for k in d["keypoints"]:
            if k["name"] in names:
                p = np.array(k["pos_obj_frame"], float)
                h = np.r_[p[:2], 0.0]
                n = np.linalg.norm(h)
                if n > 1e-6:
                    p += d_out * h / n
                p[2] += d_up
                k["pos_obj_frame"] = p.round(4).tolist()
    return _edit(s, fn)


def scale_size(s: SkillPackage, f: float) -> SkillPackage:
    def fn(d):
        dm = d["object_abstraction"]["dimensions_m"]
        for k in dm:
            dm[k] = round(dm[k] * f, 4)
    return _edit(s, fn)


def set_tilt(s: SkillPackage, lo: float, hi: float) -> SkillPackage:
    def fn(d):
        for g in d["grasps"]:
            if abs(g["approach_obj_frame"][2]) < 0.7:
                g["tilt_deg"] = [lo, hi]
    return _edit(s, fn)


def turn_approach(s: SkillPackage, deg: float) -> SkillPackage:
    c, sn = math.cos(math.radians(deg)), math.sin(math.radians(deg))

    def fn(d):
        for g in d["grasps"]:
            a = g["approach_obj_frame"]
            if abs(a[2]) < 0.7:
                g["approach_obj_frame"] = [round(c * a[0] - sn * a[1], 4), round(sn * a[0] + c * a[1], 4), a[2]]
    return _edit(s, fn)


def set_pre(s: SkillPackage, pre: float) -> SkillPackage:
    def fn(d):
        for g in d["grasps"]:
            g["pre_m"] = pre
    return _edit(s, fn)


def candidates(s: SkillPackage) -> List[Tuple[str, SkillPackage]]:
    """One-knob changes, in a fixed order."""
    out = []
    for dv in (-0.02, -0.01, 0.01, 0.02):
        out.append((f"contacts_out{dv:+.2f}", move_contacts(s, d_out=dv)))
    for dv in (-0.02, -0.01, 0.01, 0.02):
        out.append((f"contacts_up{dv:+.2f}", move_contacts(s, d_up=dv)))
    for f in (0.8, 0.9, 1.1, 1.25):
        out.append((f"size_x{f}", scale_size(s, f)))
    for lo, hi in ((0.0, 50.0), (0.0, 25.0), (20.0, 60.0)):
        out.append((f"tilt_{lo:.0f}_{hi:.0f}", set_tilt(s, lo, hi)))
    for deg in (90.0, -90.0, 180.0, -45.0, 45.0):
        out.append((f"approach_turn{deg:+.0f}", turn_approach(s, deg)))
    for pre in (0.06, 0.12):
        out.append((f"pre_{pre}", set_pre(s, pre)))
    seen, uniq = set(), []
    for name, c in out:
        h = regress.package_hash(c)
        if h not in seen and h != regress.package_hash(s):
            seen.add(h)
            uniq.append((name, c))
    return uniq


# --- the V3 test cases ---------------------------------------------------------------------------

def break_package(s: SkillPackage, how: str) -> SkillPackage:
    """Broken the way a video draft can be: contacts_out (pads 2 cm outside the item), contacts_in
    (2 cm inside), wrong_size (item 35 % too big), bad_approach (side approach turned 90 deg, along
    the pad line)."""
    if how == "contacts_out":
        return move_contacts(s, d_out=0.02)
    if how == "contacts_in":
        return move_contacts(s, d_out=-0.02)
    if how == "wrong_size":
        return scale_size(s, 1.35)
    if how == "bad_approach":
        return turn_approach(s, 90.0)
    raise ValueError(how)


# --- the loop --------------------------------------------------------------------------------------

def search(start: SkillPackage, case_list: Sequence[regress.Case], tag: str, jobs: int = 6, rounds: int = 3,
           screen_n: int = 6, allow_lost: int = 0, log=print) -> Dict:
    state = regress.code_state()
    t0 = time.time()
    logf = LOG_DIR / start.skill_id / f"{tag}.jsonl"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def record(**r):
        with logf.open("a") as f:
            f.write(json.dumps({"t": round(time.time() - t0, 1), "state": state, **r}, default=str) + "\n")

    base = regress.score(None, case_list, jobs, state)
    inc, inc_res = start, regress.score(start, case_list, jobs, state)
    history = [{"version": 0, "edit": "start", **regress.summary(inc_res)}]
    record(version=0, edit="start", package=regress.package_hash(inc), shape_only=regress.summary(base),
           **regress.summary(inc_res))
    log(f"[{tag}] shape-only {regress.summary(base)}; start {regress.summary(inc_res)}")
    tried = 0
    for rnd in range(rounds):
        improved = False
        # failures the shape-only planner gets right first: they show a fix is possible on that case
        fails = sorted((c for c in case_list if not inc_res[c]["ok"]), key=lambda c: not base[c]["ok"])
        passes = [c for c in case_list if inc_res[c]["ok"]]
        screen = (fails[: screen_n // 2] + passes[: screen_n - min(len(fails), screen_n // 2)])[:screen_n]
        for name, cand in candidates(inc):
            tried += 1
            sc = regress.score(cand, screen, jobs, state)
            gain = sum(sc[c]["ok"] for c in screen) - sum(inc_res[c]["ok"] for c in screen)
            lost = sum(inc_res[c]["ok"] and not sc[c]["ok"] for c in screen)
            record(version=len(history), edit=name, stage="screen", gain=gain, lost=lost, package=regress.package_hash(cand))
            if gain <= 0 or lost > allow_lost:
                continue
            full = regress.score(cand, case_list, jobs, state)
            cmp = regress.compare(full, inc_res)
            ok = regress.not_worse(full, inc_res, allow_lost) and cmp["won"] > cmp["lost"]
            record(version=len(history), edit=name, stage="full", accepted=ok, package=regress.package_hash(cand),
                   **regress.summary(full), **{k: v for k, v in cmp.items() if not k.endswith("cases")})
            log(f"[{tag}] round {rnd} {name}: {regress.summary(full)} won {cmp['won']} lost {cmp['lost']} -> "
                f"{'keep' if ok else 'drop'}")
            if ok:
                inc, inc_res = cand, full
                history.append({"version": len(history), "edit": name, **regress.summary(full)})
                improved = True
                break
        if not improved:
            break
    out = {"tag": tag, "skill_id": start.skill_id, "history": history, "shape_only": regress.summary(base),
           "tried": tried, "wall_s": round(time.time() - t0), "final": json.loads(inc.model_dump_json())}
    record(version=len(history) - 1, edit="done", tried=tried, wall_s=out["wall_s"], **regress.summary(inc_res))
    return out


def main(argv=None) -> int:
    from roplay.skills import load_skill

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package")
    ap.add_argument("--kind", default="", help="default: the package's own item put on the demo tables")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--break", dest="brk", default="", help="contacts_out / contacts_in / wrong_size / bad_approach")
    ap.add_argument("--mesh", default="", help="the package's item as this mesh asset (configs/items/)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition("-")
    orig = load_skill(a.package)
    seeds = range(int(lo), int(hi or lo) + 1)
    cs = regress.cases(a.kind, seeds) if a.kind else regress.kind_cases(orig, seeds, mesh=a.mesh)
    start = break_package(orig, a.brk) if a.brk else orig
    res = search(start, cs, a.brk or "as_is", a.jobs, a.rounds)
    ref = regress.summary(regress.score(orig, cs, a.jobs))
    res["original"] = ref
    print(json.dumps({k: v for k, v in res.items() if k != "final"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
