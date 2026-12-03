"""V3, second proposer: structural edits a numeric search can't make, behind the same gate.

The plain search (`search.py`) turns one number at a time. Some packages need a different shape:
the mug draft's pad line (square to the handle) allows only two side headings, and for most handle
turns both face away from the robot. The fix is a new grasp (from above with the same pads, or the
pad line turned a little), not a number. Here a proposer reads the package, the regression
results (which cases fail and the planner's reasons) and the history of tried edits, and returns
edits in a small, checked vocabulary (`OPS`); the gate (`regress`) keeps an edit only if no passing
case breaks and more cases pass. Every proposal, its reason, its score, wall time and (for the API
proposer) tokens and cost are logged to data/vid2sim/loop/<skill_id>/<tag>.jsonl.

Proposers:
- `ClaudeProposer`: Claude via the Anthropic API (claude-opus-5-5, adaptive thinking, structured
  output). Needs credentials (ANTHROPIC_API_KEY or an `ant auth login` profile).
- `FileProposer`: proposals written by hand or by a Claude session into a JSON file (same format);
  used when no API credentials are set up on the machine. Logged as such.

    python -m roplay.vid2sim.proposer configs/skill_drafts/dexycb/pick_mug_video_perception.json --mesh ycb_mug \
        --proposals proposals/mug.json --seeds 0-19
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.storage.schemas import SkillPackage
from roplay.vid2sim import regress
from roplay.vid2sim.contract import check_draft

LOG_DIR = regress.REPO / "data" / "vid2sim" / "loop"
MODEL = "claude-opus-5-5"
PRICE_PER_MTOK = {"input": 4.0, "output": 20.0}  # USD, claude-opus-5-5 (skill table, 2026-11)

OPS = {
    "add_grasp": "args {name, contacts: [kp, kp], approach: [x, y, z] (object frame, unit), tilt_deg: [lo, hi], pre_m}",
    "set_grasp": "args {name, and any of approach, tilt_deg, pre_m, standoff_m}",
    "remove_grasp": "args {name}",
    "turn_pads": "args {from: [kp_a, kp_b], deg, names: [new_a, new_b]}: copies two keypoints turned deg about the "
                 "item's vertical axis (through its body centre), as new keypoints",
    "move_keypoint": "args {name, delta: [dx, dy, dz]} (m, object frame)",
    "set_upright_tol": "args {deg}",
    "set_lift": "args {height_m}: the lift stage's follow path ends this high",
}


# --- applying edits ---------------------------------------------------------------------------------

def _body_centre(d: Dict) -> np.ndarray:
    dm = d["object_abstraction"]["dimensions_m"]
    return np.array([float(dm.get("body_dx", 0.0)), 0.0])


def apply_edits(pkg: SkillPackage, edits: Sequence[Dict]) -> SkillPackage:
    """Apply proposer edits; raises ValueError on an unknown op or a result that breaks the schema."""
    d = json.loads(pkg.model_dump_json())
    kps = {k["name"]: k for k in d["keypoints"]}
    grasps = {g["name"]: g for g in d["grasps"]}
    for e in edits:
        op, a = e["op"], e["args"] if isinstance(e["args"], dict) else json.loads(e["args"])
        if op == "add_grasp":
            if a["name"] in grasps:
                raise ValueError(f"grasp {a['name']} exists")
            ap = np.asarray(a["approach"], float)
            g = {"name": a["name"], "kind": "pinch", "contacts": list(a["contacts"]),
                 "approach_obj_frame": (ap / np.linalg.norm(ap)).round(4).tolist(),
                 "tilt_deg": list(a.get("tilt_deg", [0.0, 0.0])), "pre_m": float(a.get("pre_m", 0.09))}
            d["grasps"].append(g)
            grasps[g["name"]] = g
        elif op == "set_grasp":
            g = grasps[a["name"]]
            for k_in, k_out in (("approach", "approach_obj_frame"), ("tilt_deg", "tilt_deg"), ("pre_m", "pre_m"),
                                ("standoff_m", "standoff_m")):
                if k_in in a:
                    g[k_out] = a[k_in]
        elif op == "remove_grasp":
            d["grasps"] = [g for g in d["grasps"] if g["name"] != a["name"]]
            grasps.pop(a["name"])
        elif op == "turn_pads":
            c = _body_centre(d)
            t = math.radians(float(a["deg"]))
            R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            for src, new in zip(a["from"], a["names"], strict=True):
                p = np.asarray(kps[src]["pos_obj_frame"], float)
                q = np.r_[c + R @ (p[:2] - c), p[2]]
                k = {"name": new, "pos_obj_frame": q.round(4).tolist(),
                     "desc": f"{kps[src]['desc']} (turned {a['deg']} deg about the body axis)"}
                d["keypoints"].append(k)
                kps[new] = k
        elif op == "move_keypoint":
            k = kps[a["name"]]
            k["pos_obj_frame"] = (np.asarray(k["pos_obj_frame"], float) + np.asarray(a["delta"], float)).round(4).tolist()
        elif op == "set_upright_tol":
            for st in d["stages"]:
                for c in st["constraints"]:
                    if c["kind"] == "upright":
                        c["tol_deg"] = float(a["deg"])
        elif op == "set_lift":
            for st in d["stages"]:
                if st["name"] == "lift":
                    for c in st["constraints"]:
                        if c["kind"] == "follow" and c["path"]:
                            z0 = c["path"][-1]["pos"][2] or 1e-6
                            for w in c["path"]:
                                w["pos"][2] = round(w["pos"][2] * float(a["height_m"]) / z0, 4)
        else:
            raise ValueError(f"unknown op {op!r}; known: {sorted(OPS)}")
    return SkillPackage.model_validate(d)


# --- what the proposer sees -------------------------------------------------------------------------

def diagnosis(res: Dict, base: Dict) -> Dict:
    """Failure buckets and the planner's commonest reasons, for the cases the package fails."""
    fails = [c for c in res if not res[c]["ok"]]
    reasons = Counter()
    for c in fails:
        for n in res[c].get("notes", [])[-3:]:
            reasons[n.split(": ", 1)[-1].split("(")[0].strip()[:60]] += 1
    return {"ok": sum(r["ok"] for r in res.values()), "n": len(res),
            "shape_only_ok": sum(r["ok"] for r in base.values()),
            "fail_buckets": dict(Counter(res[c]["why"] for c in fails)),
            "shape_only_passes_where_package_fails": sum(base[c]["ok"] for c in fails),
            "planner_reasons": dict(reasons.most_common(8)),
            "grips_that_worked": dict(Counter(r.get("grip") for r in res.values() if r["ok"]))}


PROMPT = """You improve a robot skill package (SkillPackage 1.2) for a parallel-jaw gripper (AgiBot G2
OmniPicker, opens 120 mm) picking an item off a table. The package was drafted from a human video:
its keypoints say where on the item the person's fingers went and where the gripper's pads should
go; its grasps say which keypoints the pads close on and from which side the gripper comes in
(approach_obj_frame in the item's own frame, z up; a side approach is horizontal and its downward
tilt range is tilt_deg; an approach of [0,0,-1] is from above). The planner tries every grasp at
every turn the item's symmetry allows, rejects those that collide or can't be reached, and the
twin runs the pick and a drop in a bin.

Keep what the video says about the item (which part is taken, e.g. "square to the handle") unless
the results show it can't work; prefer adding a way to take hold over changing the taken part.
Return 1-3 alternative proposals, each a short list of edits in this vocabulary:
{ops}
Each edit: {{"op": ..., "args_json": "<JSON object with the args>"}}.

Package:
{package}

Results on the regression cases (the item at random spots and turns on demo 1's table):
{diagnosis}

Edits already tried and their scores (don't repeat them):
{history}
"""


class FileProposer:
    """Proposals from a JSON file: [{"reason": ..., "edits": [{"op": ..., "args": {...}}, ...]}, ...]."""

    name = "file"

    def __init__(self, path: str):
        self.path = Path(path)
        self.used = 0

    def propose(self, pkg: SkillPackage, diag: Dict, history: List[Dict]) -> List[Dict]:
        items = json.loads(self.path.read_text())
        out = items[self.used:]
        self.used = len(items)
        return [dict(p, tokens=None, cost_usd=None, proposer=f"file:{self.path.name}") for p in out]


class ClaudeProposer:
    """Claude through the Anthropic API, structured output; logs tokens and cost per call."""

    name = "claude-api"

    def __init__(self, model: str = MODEL, effort: str = "high"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def propose(self, pkg: SkillPackage, diag: Dict, history: List[Dict]) -> List[Dict]:
        from typing import List as L, Literal

        from pydantic import BaseModel

        class Edit(BaseModel):
            op: Literal[tuple(OPS)]  # type: ignore[valid-type]
            args_json: str

        class Proposal(BaseModel):
            reason: str
            edits: L[Edit]

        class Proposals(BaseModel):
            proposals: L[Proposal]

        text = PROMPT.format(ops="\n".join(f"- {k}: {v}" for k, v in OPS.items()),
                             package=pkg.model_dump_json(exclude={"object_trajectory_6dof", "source_metadata"}),
                             diagnosis=json.dumps(diag, indent=1), history=json.dumps(history[-20:], indent=1))
        resp = self.client.messages.parse(model=self.model, max_tokens=16000, thinking={"type": "adaptive"},
                                          output_config={"effort": self.effort},
                                          messages=[{"role": "user", "content": text}], output_format=Proposals)
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return []
        u = resp.usage
        cost = (u.input_tokens * PRICE_PER_MTOK["input"] + u.output_tokens * PRICE_PER_MTOK["output"]) / 1e6
        props = resp.parsed_output.proposals
        return [{"reason": p.reason, "edits": [{"op": e.op, "args": json.loads(e.args_json)} for e in p.edits],
                 "tokens": {"input": u.input_tokens, "output": u.output_tokens} if i == 0 else None,
                 "cost_usd": round(cost, 4) if i == 0 else 0.0, "proposer": f"claude-api:{self.model}"}
                for i, p in enumerate(props)]


# --- the loop ----------------------------------------------------------------------------------------

def improve(start: SkillPackage, case_list, proposer, tag: str, jobs: int = 4, rounds: int = 3,
            allow_lost: int = 0, log=print) -> Dict:
    state = regress.code_state()
    t0 = time.time()
    logf = LOG_DIR / start.skill_id / f"{tag}.jsonl"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def record(**r):
        with logf.open("a") as f:
            f.write(json.dumps({"t": round(time.time() - t0, 1), "state": state, **r}, default=str) + "\n")

    base = regress.score(None, case_list, jobs, state)
    inc, inc_res = start, regress.score(start, case_list, jobs, state)
    history: List[Dict] = []
    versions = [{"version": 0, "edit": "start", **regress.summary(inc_res)}]
    record(version=0, edit="start", proposer=proposer.name, shape_only=regress.summary(base), **regress.summary(inc_res))
    log(f"[{tag}] code {state}; shape-only {regress.summary(base)}; start {regress.summary(inc_res)}")
    cost = 0.0
    for rnd in range(rounds):
        tp = time.time()
        props = proposer.propose(inc, diagnosis(inc_res, base), history)
        t_prop = round(time.time() - tp, 1)
        cost += sum(p.get("cost_usd") or 0.0 for p in props)
        kept = False
        for p in props:
            try:
                cand = apply_edits(inc, p["edits"])
                problems = [b for b in check_draft(cand) if "verified_embodiments" not in b and "video_uri" not in b]
            except (ValueError, KeyError, TypeError) as e:
                record(round=rnd, stage="rejected", reason=p["reason"], edits=p["edits"], error=str(e))
                history.append({"edits": p["edits"], "result": f"invalid: {e}"})
                continue
            full = regress.score(cand, case_list, jobs, state)
            cmp = regress.compare(full, inc_res)
            ok = regress.not_worse(full, inc_res, allow_lost) and cmp["won"] > cmp["lost"]
            record(round=rnd, stage="full", proposer=p["proposer"], reason=p["reason"], edits=p["edits"],
                   propose_s=t_prop, tokens=p.get("tokens"), cost_usd=p.get("cost_usd"), accepted=ok,
                   contract_problems=problems, package=regress.package_hash(cand), **regress.summary(full),
                   **{k: v for k, v in cmp.items() if not k.endswith("cases")})
            history.append({"edits": p["edits"], "result": regress.summary(full), "won": cmp["won"], "lost": cmp["lost"]})
            log(f"[{tag}] round {rnd} {p['reason'][:70]!r}: {regress.summary(full)} won {cmp['won']} lost {cmp['lost']}"
                f" -> {'keep' if ok else 'drop'}")
            if ok:
                inc, inc_res = cand, full
                versions.append({"version": len(versions), "edit": p["reason"], **regress.summary(full)})
                kept = True
                break
        if not kept and not props:
            break
    out = {"tag": tag, "skill_id": start.skill_id, "code_state": state, "versions": versions,
           "shape_only": regress.summary(base), "wall_s": round(time.time() - t0), "api_cost_usd": round(cost, 4),
           "proposer": proposer.name, "final": json.loads(inc.model_dump_json())}
    record(edit="done", **{k: v for k, v in out.items() if k != "final"})
    return out


def main(argv=None) -> int:
    from roplay.skills import load_skill

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package")
    ap.add_argument("--mesh", default="")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--proposals", default="", help="a FileProposer JSON; default: Claude through the API")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    pkg = load_skill(a.package)
    lo, _, hi = a.seeds.partition("-")
    cs = regress.kind_cases(pkg, range(int(lo), int(hi or lo) + 1), mesh=a.mesh)
    prop = FileProposer(a.proposals) if a.proposals else ClaudeProposer()
    res = improve(pkg, cs, prop, a.tag or (Path(a.proposals).stem if a.proposals else "claude"), a.jobs, a.rounds)
    print(json.dumps({k: v for k, v in res.items() if k != "final"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
