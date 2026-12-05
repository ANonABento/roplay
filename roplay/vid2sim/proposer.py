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
- `CLIProposer` (default): Claude through the local Claude Code CLI in headless mode, on the user's
  logged-in plan; one proposal per round, a cap per run, usage and cost logged from the CLI's JSON.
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
    "set_on_offset": "args {stage, z_m}: an 'on' constraint's height above its target (e.g. the bin drop's carry / lower)",
}
# every edit may name "package": "pick" (default) or "drop" (the bin drop the pick-and-drop runs after it)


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
        elif op == "set_on_offset":
            st = next(x for x in d["stages"] if x["name"] == a["stage"])
            con = next(c for c in st["constraints"] if c["kind"] == "on")
            con["offset_m"] = [con["offset_m"][0], con["offset_m"][1], float(a["z_m"])]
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
            "drop_failures": dict(Counter(f"{(res[c].get('drop') or {}).get('stage')}: {(res[c].get('drop') or {}).get('say')}"
                                          for c in fails if res[c].get("drop")).most_common(5)),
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


class CLIProposer:
    """Claude through the local Claude Code CLI in headless mode (the user's logged-in plan, no API key):
    `claude -p <prompt> --output-format json --json-schema <schema> --tools "" --model opus`, run in an
    empty temporary directory with no tools. One proposal per call, at most `max_calls` per run; the
    usage and cost fields the CLI returns are logged with each proposal."""

    name = "claude-cli"
    SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "edits"],
              "properties": {"reason": {"type": "string"},
                             "edits": {"type": "array", "items": {
                                 "type": "object", "additionalProperties": False, "required": ["op", "args_json"],
                                 "properties": {"op": {"type": "string", "enum": sorted(OPS)},
                                                "package": {"type": "string", "enum": ["pick", "drop"]},
                                                "args_json": {"type": "string"}}}}}}

    def __init__(self, model: str = "opus", max_calls: int = 4, timeout_s: int = 900, drop: Optional[SkillPackage] = None):
        self.model, self.max_calls, self.timeout_s = model, max_calls, timeout_s
        self.calls = 0
        self.drop = drop

    def propose(self, pkg: SkillPackage, diag: Dict, history: List[Dict]) -> List[Dict]:
        import subprocess
        import tempfile

        if self.calls >= self.max_calls:
            return []
        self.calls += 1
        head, tail = PROMPT.split("Package:\n")
        system = head.format(ops="\n".join(f"- {k}: {v}" for k, v in OPS.items())).replace(
            "Return 1-3 alternative proposals, each a short list of edits",
            "Return ONE proposal (the one most likely to help): a short list of edits")
        system += ("An edit may carry \"package\": \"drop\" to change the bin drop that runs after the pick "
                   "(when one is given); otherwise it changes the pick package.\n"
                   "Answer with the JSON object {\"reason\": ..., \"edits\": [...]} only.")
        text = ("Package:\n" + tail).format(package=pkg.model_dump_json(exclude={"object_trajectory_6dof", "source_metadata"}),
                                          diagnosis=json.dumps(diag, indent=1), history=json.dumps(history[-20:], indent=1))
        if self.drop is not None:
            text += ("\nThe bin drop that runs after the pick (edits with \"package\": \"drop\" change it):\n"
                     + self.drop.model_dump_json(exclude={"object_trajectory_6dof", "source_metadata"}))
        t0 = time.time()
        # lean headless call: no MCP servers, no slash commands, no settings / CLAUDE.md, our own system
        # prompt, no tools (a plain `claude -p` loads the user's whole setup into every call). Not --bare:
        # that turns off the subscription login.
        with tempfile.TemporaryDirectory() as cwd:
            r = subprocess.run(["claude", "-p", text, "--strict-mcp-config", "--disable-slash-commands",
                                "--setting-sources", "", "--system-prompt", system, "--output-format", "json",
                                "--json-schema", json.dumps(self.SCHEMA), "--tools", "", "--model", self.model,
                                "--no-session-persistence"],
                               cwd=cwd, capture_output=True, text=True, timeout=self.timeout_s)
        wall = round(time.time() - t0, 1)
        try:
            out = json.loads(r.stdout)
        except json.JSONDecodeError:
            return [{"reason": f"cli failed: {r.stderr[-300:] or r.stdout[-300:]}", "edits": [], "tokens": None,
                     "cost_usd": None, "proposer": self.name, "call_s": wall}]
        prop = out.get("structured_output")
        if prop is None:
            try:
                from roplay.vid2sim.proposer import _first_json

                prop = _first_json(out.get("result", ""))
            except ValueError:
                prop = {"reason": f"no proposal in: {str(out.get('result'))[:200]}", "edits": []}
        edits = []
        for e in prop.get("edits", []):
            try:
                edits.append({"op": e["op"], "args": json.loads(e["args_json"]), "package": e.get("package", "pick")})
            except (KeyError, json.JSONDecodeError):
                continue
        return [{"reason": prop.get("reason", ""), "edits": edits, "tokens": out.get("usage"),
                 "cost_usd": out.get("total_cost_usd"), "proposer": f"{self.name}:{self.model}", "call_s": wall,
                 "cli_duration_ms": out.get("duration_ms"), "num_turns": out.get("num_turns")}]


def _first_json(text: str) -> Dict:
    i = text.find("{")
    if i < 0:
        raise ValueError("no JSON")
    return json.JSONDecoder().raw_decode(text[i:])[0]


# --- the loop ----------------------------------------------------------------------------------------

def improve(start: SkillPackage, case_list, proposer, tag: str, jobs: int = 4, rounds: int = 3,
            allow_lost: int = 0, log=print, drop: Optional[SkillPackage] = None) -> Dict:
    """drop: the bin-drop package the run uses after the pick; when given, proposals may edit it
    too (edits with "package": "drop"), and it is scored together with the pick."""
    state = regress.code_state()
    t0 = time.time()
    logf = LOG_DIR / start.skill_id / f"{tag}.jsonl"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def record(**r):
        with logf.open("a") as f:
            f.write(json.dumps({"t": round(time.time() - t0, 1), "state": state, **r}, default=str) + "\n")

    base = regress.score(None, case_list, jobs, state)
    inc, inc_drop = start, drop
    inc_res = regress.score(inc, case_list, jobs, state, drop=inc_drop)
    history: List[Dict] = []
    versions = [{"version": 0, "edit": "start", **regress.summary(inc_res)}]
    record(version=0, edit="start", proposer=proposer.name, shape_only=regress.summary(base), **regress.summary(inc_res))
    log(f"[{tag}] code {state}; shape-only {regress.summary(base)}; start {regress.summary(inc_res)}")
    cost, calls_s = 0.0, []
    for rnd in range(rounds):
        if hasattr(proposer, "drop"):
            proposer.drop = inc_drop
        tp = time.time()
        props = proposer.propose(inc, diagnosis(inc_res, base), history)
        t_prop = round(time.time() - tp, 1)
        calls_s.append(t_prop)
        cost += sum(p.get("cost_usd") or 0.0 for p in props)
        kept = False
        for p in props:
            try:
                pick_e = [e for e in p["edits"] if e.get("package", "pick") == "pick"]
                drop_e = [e for e in p["edits"] if e.get("package") == "drop"]
                if drop_e and inc_drop is None:
                    raise ValueError("this run has no editable drop package")
                cand = apply_edits(inc, pick_e) if pick_e else inc
                cand_drop = apply_edits(inc_drop, drop_e) if drop_e else inc_drop
                problems = [b for b in check_draft(cand) if "verified_embodiments" not in b and "video_uri" not in b]
                if not p["edits"]:
                    raise ValueError("no edits")
            except (ValueError, KeyError, TypeError, StopIteration) as e:
                record(round=rnd, stage="rejected", reason=p["reason"], edits=p["edits"], error=str(e),
                       propose_s=t_prop, tokens=p.get("tokens"), cost_usd=p.get("cost_usd"))
                history.append({"edits": p["edits"], "result": f"invalid: {e}"})
                log(f"[{tag}] round {rnd} rejected: {e}")
                continue
            full = regress.score(cand, case_list, jobs, state, drop=cand_drop)
            cmp = regress.compare(full, inc_res)
            ok = regress.accept(full, inc_res)
            record(round=rnd, stage="full", proposer=p["proposer"], reason=p["reason"], edits=p["edits"],
                   propose_s=t_prop, tokens=p.get("tokens"), cost_usd=p.get("cost_usd"), accepted=ok,
                   contract_problems=problems, package=regress.package_hash(cand), **regress.summary(full),
                   **{k: v for k, v in cmp.items() if not k.endswith("cases")})
            history.append({"edits": p["edits"], "result": regress.summary(full), "won": cmp["won"], "lost": cmp["lost"]})
            log(f"[{tag}] round {rnd} {p['reason'][:70]!r}: {regress.summary(full)} won {cmp['won']} lost {cmp['lost']}"
                f" -> {'keep' if ok else 'drop'} (proposal {t_prop} s, cost {p.get('cost_usd')})")
            if ok:
                inc, inc_drop, inc_res = cand, cand_drop, full
                versions.append({"version": len(versions), "edit": p["reason"], "propose_s": t_prop,
                                 "cost_usd": p.get("cost_usd"), **regress.summary(full)})
                kept = True
                break
        if not props:
            break
    out = {"tag": tag, "skill_id": start.skill_id, "code_state": state, "versions": versions,
           "shape_only": regress.summary(base), "wall_s": round(time.time() - t0), "api_cost_usd": round(cost, 4),
           "proposal_s": calls_s, "proposer": proposer.name, "final": json.loads(inc.model_dump_json()),
           "final_drop": json.loads(inc_drop.model_dump_json()) if inc_drop is not None else None}
    record(edit="done", **{k: v for k, v in out.items() if k not in ("final", "final_drop")})
    return out


def step(state_path: str, package: str, mesh: str, seeds: str, jobs: int, edit_drop: bool,
         proposal_path: str = "") -> Dict:
    """One gate step for a proposer that runs elsewhere (the CLI on the Mac while the twin runs on the
    5090): a state file keeps the current pick / drop packages, history and versions. Without a
    proposal: score and return the diagnosis. With one: score it, keep it if the gate accepts."""
    from roplay.skills import load_library, load_skill

    sp = Path(state_path)
    if sp.exists():
        st = json.loads(sp.read_text())
    else:
        pkg0 = load_skill(package)
        st = {"pick": json.loads(pkg0.model_dump_json()),
              "drop": json.loads(load_library()["drop_in_bin"].model_dump_json()) if edit_drop else None,
              "history": [], "versions": [], "package": package}
    pick = SkillPackage.model_validate(st["pick"])
    drop = SkillPackage.model_validate(st["drop"]) if st["drop"] else None
    lo, _, hi = seeds.partition("-")
    cs = regress.kind_cases(load_skill(st["package"]), range(int(lo), int(hi or lo) + 1), mesh=mesh)
    state = regress.code_state()
    base = regress.score(None, cs, jobs, state)
    res = regress.score(pick, cs, jobs, state, drop=drop)
    if not st["versions"]:
        st["versions"].append({"version": 0, "edit": "start", **regress.summary(res)})
    out = {"code_state": state, "shape_only": regress.summary(base), "current": regress.summary(res)}
    if proposal_path:
        p = json.loads(Path(proposal_path).read_text())
        pick_e = [e for e in p["edits"] if e.get("package", "pick") == "pick"]
        drop_e = [e for e in p["edits"] if e.get("package") == "drop"]
        try:
            if not p["edits"]:
                raise ValueError("no edits")
            if drop_e and drop is None:
                raise ValueError("this run has no editable drop package")
            cand = apply_edits(pick, pick_e) if pick_e else pick
            cand_drop = apply_edits(drop, drop_e) if drop_e else drop
        except (ValueError, KeyError, TypeError, StopIteration) as e:
            st["history"].append({"edits": p["edits"], "result": f"invalid: {e}"})
            out["result"] = {"invalid": str(e)}
        else:
            full = regress.score(cand, cs, jobs, state, drop=cand_drop)
            cmp = regress.compare(full, res)
            ok = regress.accept(full, res)
            st["history"].append({"edits": p["edits"], "result": regress.summary(full), "won": cmp["won"], "lost": cmp["lost"]})
            out["result"] = {"accepted": ok, **regress.summary(full), **{k: v for k, v in cmp.items() if not k.endswith("cases")}}
            if ok:
                st["pick"], st["drop"] = json.loads(cand.model_dump_json()), (json.loads(cand_drop.model_dump_json()) if cand_drop else None)
                st["versions"].append({"version": len(st["versions"]), "edit": p.get("reason", ""), **regress.summary(full),
                                       "cost_usd": p.get("cost_usd"), "propose_s": p.get("call_s")})
                res = full
        logf = LOG_DIR / pick.skill_id / f"{sp.stem}.jsonl"
        logf.parent.mkdir(parents=True, exist_ok=True)
        with logf.open("a") as f:
            f.write(json.dumps({"state": state, "proposal": p, **out}, default=str) + "\n")
    out["diagnosis"] = diagnosis(res, base)
    out["history"] = st["history"][-20:]
    out["versions"] = st["versions"]
    out["pick"], out["drop"] = st["pick"], st["drop"]
    sp.write_text(json.dumps(st, indent=1))
    return out


def main(argv=None) -> int:
    from roplay.skills import load_library, load_skill

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package")
    ap.add_argument("--mesh", default="")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--proposals", default="", help="a FileProposer JSON")
    ap.add_argument("--proposer", default="cli", choices=("cli", "api", "file"))
    ap.add_argument("--max-calls", type=int, default=4, help="cap on proposer calls per run (CLI / API)")
    ap.add_argument("--edit-drop", action="store_true", help="the bin drop may be edited too")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--state", default="", help="step mode: a state file (see step())")
    ap.add_argument("--try", dest="try_", default="", help="step mode: a proposal JSON to score")
    a = ap.parse_args(argv)
    if a.state:
        print(json.dumps(step(a.state, a.package, a.mesh, a.seeds, a.jobs, a.edit_drop, a.try_), default=str))
        return 0
    pkg = load_skill(a.package)
    lo, _, hi = a.seeds.partition("-")
    cs = regress.kind_cases(pkg, range(int(lo), int(hi or lo) + 1), mesh=a.mesh)
    drop = load_library()["drop_in_bin"] if a.edit_drop else None
    if a.proposals or a.proposer == "file":
        prop = FileProposer(a.proposals)
    elif a.proposer == "api":
        prop = ClaudeProposer()
    else:
        prop = CLIProposer(max_calls=a.max_calls, drop=drop)
    res = improve(pkg, cs, prop, a.tag or prop.name, a.jobs, min(a.rounds, a.max_calls), drop=drop)
    print(json.dumps({k: v for k, v in res.items() if k not in ("final", "final_drop")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
