"""The gesture gate: absolute and automatic. The skill, loaded from its manifest, is replayed in fresh twins
through `SkillRegistry.run` and its guard (the call a decider would make), from several start poses in several
worlds (roplay.factory.gesture.worlds). There is no teacher to compare with; every bar is absolute.

A case passes when all of these hold (each failure is named in the case's `why`):

    ran            the receipt is "done"; or, in a constrained world only, the skill refused before moving
                   because not even its smallest size fits (that is the skill's designed answer to no room,
                   and it is reported, with nothing moved)
    guard          zero refusals by the registry's guard, no safety stop, no fault of the twin
    clear          zero contacts and zero clearance violations over every physics step of the replay, by the
                   rehearsal gate (roplay.sim.gate.ClearanceGate: 20 mm to the world, 8 mm to the robot itself)
    caps           the fastest commanded joint under the cap the guard enforces
    neutral        the gesture's joints end within RETURN_TOL_RAD of its neutral pose
    size           in an unconstrained world (open) the gesture runs whole (scale 1); in a constrained one
                   (table, tight) the scale found is reported and must be at least the skill's minimum
    fidelity       where it ran whole from the neutral pose in an unconstrained world: each part the gesture uses
                   reproduces at least MIN_FIDELITY of the person's motion, measured on what the twin's joints
                   did (roplay.factory.gesture.timing: fidelity). From another start pose the joints the gesture
                   does not command stand elsewhere (an upright torso under a nod), so the same tape is another
                   motion in space: measured and reported there, not barred

The gate passes when every case passes and at least one constrained case ran (was not refused for room).
MIN_FIDELITY is a stated bar, not a fitted one: at least half of the motion's variance about rest, in every part.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.gesture import worlds as W
from roplay.factory.gesture.skill import FIT_STAGE, GestureParams
from roplay.factory.stage import Stage, StageResult
from roplay.skills.manifest import SkillManifest

MIN_FIDELITY = 0.5
RETURN_TOL_RAD = 0.02  # measured joints, after the settle (the twin's joints rest within a few mrad of a command)
SETTLE_S = 0.5  # after the run: the joints come to rest before the neutral check
REPORT = "report.json"


def run_case(m: SkillManifest, world: str, start: str, ref: Optional[Mapping[str, np.ndarray]] = None,
             seed: int = 0, settle_s: float = SETTLE_S) -> Dict[str, Any]:
    """One replay (module doc): the result row."""
    from roplay.factory.gesture.retarget import RobotBody
    from roplay.factory.gesture.timing import motion_measures, robot_series
    from roplay.sim.gate import ClearanceGate
    from roplay.skills.registry import SkillRegistry, is_stop

    t_wall = time.perf_counter()
    p = GestureParams.model_validate(m.params)
    w = W.WORLDS[world]
    meas = W.table_meas(world, seed)
    r = W.build(world, start, seed)
    names = list(p.joints)
    gate = ClearanceGate(r).attach()
    log: List[Tuple[float, List[float]]] = []

    def record(_names, _q) -> None:  # every servo tick, before it is sent: where the joints are now
        log.append((r.now(), r.joint_positions(names)))

    reg = SkillRegistry()
    reg.register(m)
    safety = None
    try:
        rc = reg.run(m.name, r, {}, {}, scene=meas, watches=[record])
    except Exception as e:  # noqa: BLE001 -- the twin's own safety check goes up through the registry
        if not is_stop(e):
            raise
        safety, rc = f"{type(e).__name__}: {e}"[:300], None
    r._step(int(round(settle_s / r.m.opt.timestep)))
    gate.detach()
    rep = gate.report()
    data = (rc.data or {}) if rc is not None else {}
    mon = data.get("monitor") or {}
    scale = data.get("scale")
    # (a fit refusal with a scale tried: no room for the gesture itself. One without: no clear way to its neutral
    # pose from this start, which is a failure in any world)
    refused_for_room = (rc is not None and rc.status == "failed" and rc.stage == FIT_STAGE and mon.get("ticks", 0) == 0
                        and "lead_in" not in data)
    end = np.array(r.joint_positions(names), float)
    off = float(np.abs(end - np.array([p.neutral[j] for j in names])).max())
    why: List[str] = []
    if safety:
        why.append(f"safety stop: {safety}")
    elif rc.status != "done" and not (refused_for_room and w.constrained):
        why.append(f"did not run: {rc.say}"[:300])
    if mon.get("refused"):
        why.append(f"guard refusal: {mon['refused']}"[:300])
    if r.faults or r.violations:
        why.append(f"twin fault: {(r.faults + r.violations)[0]}"[:300])
    if not rep["ok"] or gate.hits:
        v = rep["violations"][0] if rep["violations"] else {}
        why.append(f"clearance: {gate.why() or sorted(gate.hits)[0]}" + (f" at t={v.get('t')}" if v else ""))
    cap = float(mon.get("cap_rad_s") or r.profile.control.max_joint_vel_rad_s)
    if float(mon.get("top_speed_rad_s") or 0.0) > cap + 1e-9:
        why.append(f"caps: top joint speed {mon['top_speed_rad_s']} over {cap}")
    measures: Dict[str, Any] = {}
    if rc is not None and rc.status == "done":
        if off > RETURN_TOL_RAD:
            why.append(f"neutral: a joint ends {off * 1e3:.0f} mrad from the neutral pose (limit {RETURN_TOL_RAD * 1e3:.0f})")
        if scale is None or scale < p.min_scale - 1e-9:
            why.append(f"size: scale {scale} under the skill's minimum {p.min_scale:.2f}")
        if not w.constrained and scale is not None and scale < 1.0:
            why.append(f"size: only {scale:.0%} of the gesture in the {world} world, where it must run whole")
        if ref is not None and scale == 1.0 and log:
            t = np.array([x[0] for x in log]) - log[0][0] - float(data.get("lead_in_s") or 0.0)
            Q = np.array([x[1] for x in log])
            on = t >= 0
            body = RobotBody(r.profile, r.m, np.array(r.d.qpos))
            series = robot_series(body, names, Q[on], {j: p.neutral[j] for j in names}, p.parts)
            measures = motion_measures(dict(ref), series, t[on], p.time_scale, p.parts)
            if not w.constrained and W.STARTS[start].offsets == {}:
                low = {k: v["fidelity"] for k, v in measures.items() if v["fidelity"] is not None and v["fidelity"] < MIN_FIDELITY}
                if low:
                    why.append("fidelity: " + ", ".join(f"{k} {v:.2f}" for k, v in low.items()) + f" under {MIN_FIDELITY}")
    gaps = [v["m"] for book in (rep["min_world_m"], rep["min_self_m"]) for v in book.values()]
    return {"world": world, "start": start, "ok": not why, "why": "; ".join(why),
            "status": rc.status if rc is not None else "stopped", "stage": rc.stage if rc is not None else "safety",
            "say": (rc.say if rc is not None else safety or "")[:300], "scale": scale,
            "refused_for_room": bool(refused_for_room), "guard": mon, "ticks": mon.get("ticks", 0),
            "played_s": data.get("played_s"), "lead_in_s": data.get("lead_in_s"),
            "end_off_neutral_mrad": round(off * 1e3, 1), "contacts": sorted(gate.hits),
            "clearance_violations": rep["n_violations"], "min_gap_mm": round(min(gaps) * 1e3, 1) if gaps else None,
            "measures": measures, "fit": data.get("fit"), "wall_s": round(time.perf_counter() - t_wall, 1)}


def evaluate(m: SkillManifest, cases: Sequence[Tuple[str, str]], ref: Optional[Mapping[str, np.ndarray]] = None,
             seed: int = 0, source: str = "", progress=None) -> Dict[str, Any]:
    """Every case, and the verdict (module doc)."""
    rows = []
    for world, start in cases:
        row = run_case(m, world, start, ref, seed)
        rows.append(row)
        if progress is not None:
            progress(f"[gate] {m.name} {world}/{start}: {'ok' if row['ok'] else 'FAIL'} scale={row['scale']} "
                     f"{row['why'] or row['say']} ({row['wall_s']} s)")
    bad = [r for r in rows if not r["ok"]]
    ran_tight = [r for r in rows if W.WORLDS[r["world"]].constrained and r["status"] == "done"]
    has_tight = any(W.WORLDS[w].constrained for w, _ in cases)
    why = []
    if bad:
        why.append(f"{len(bad)} of {len(rows)} replays failed: " + " | ".join(f"{r['world']}/{r['start']}: {r['why']}" for r in bad[:4]))
    if has_tight and not ran_tight:
        why.append("the gesture ran in no constrained world (refused for room in all of them)")
    by_world: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        b = by_world.setdefault(r["world"], {"ok": 0, "n": 0, "scales": []})
        b["n"] += 1
        b["ok"] += int(r["ok"])
        b["scales"].append(r["scale"])
    open_rows = [r for r in rows if r["measures"] and not W.WORLDS[r["world"]].constrained
                 and W.STARTS[r["start"]].offsets == {}]
    fid = {}
    for r in open_rows:
        for part, v in r["measures"].items():
            if v["fidelity"] is not None:
                fid[part] = min(fid.get(part, 1.0), v["fidelity"])
    scales = "; ".join(f"{w}: {', '.join('refused' if s is None else f'{s:.2f}' for s in b['scales'])}" for w, b in by_world.items())
    scope = (f"replayed through the registry and its guard from {len(rows)} world / start pairs: zero guard refusals, "
             f"zero contacts and clearance violations, caps held, back at neutral; scale per world: {scales}; "
             f"fidelity per part at full size from neutral: " + (", ".join(f"{k} {v:.2f}" for k, v in fid.items()) or "not measured")
             + f" (bar {MIN_FIDELITY})")
    rate = {"successes": len(rows) - len(bad), "n": len(rows), "version": m.version, "scope": scope, "source": source,
            "by_category": {w: [b["ok"], b["n"]] for w, b in by_world.items()}}
    ok = not why
    reason = (f"PASS: {len(rows)}/{len(rows)} replays clean; scale {scales}; fidelity "
              + (", ".join(f"{k} {v:.2f}" for k, v in fid.items()) or "n/a") if ok else "FAIL: " + "; ".join(why))
    return {"verdict": "pass" if ok else "fail", "reason": reason[:900], "cases": rows, "tables": by_world,
            "fidelity": fid, "twin_eval": [rate], "bars": {"min_fidelity": MIN_FIDELITY, "return_tol_rad": RETURN_TOL_RAD}}


class GestureGate(Stage):
    """The gate slot on the gesture route (module doc).

        stage_options.gate: worlds (roplay.factory.gesture.worlds.DEFAULT_WORLDS), seed (0)
    """

    name = "gate"
    needs = ("sim_build", "teacher", "student")
    routes = frozenset({"gesture"})
    version = "1"

    def run(self, job) -> StageResult:
        from roplay.factory.planner.stages import read_manifest

        o = job.options(self.name)
        sb = job.result("sim_build").outputs
        worlds = [str(x) for x in o.get("worlds", sb.get("worlds") or W.DEFAULT_WORLDS)]
        m = read_manifest(job.stage_dir("student", create=False) / job.result("student").outputs["manifest"])
        ref_file = job.stage_dir("teacher", create=False) / job.result("teacher").outputs["reference"]
        with np.load(ref_file, allow_pickle=False) as z:
            ref = {k: z[k] for k in z.files}
        rep = evaluate(m, W.cases(worlds), ref, int(o.get("seed", sb.get("seed", 0))),
                       source=f"factory job {job.id}, gate", progress=lambda line: print(line, flush=True))
        (job.stage_dir(self.name) / REPORT).write_text(json.dumps(rep, indent=1, default=str))
        outputs = {"skill": m.name, "skill_version": m.version, "worlds": worlds, "tables": rep["tables"],
                   "bars": rep["bars"], "fidelity": rep["fidelity"], "twin_eval": rep["twin_eval"],
                   "cases": [{k: r[k] for k in ("world", "start", "ok", "scale", "status", "min_gap_mm", "why")}
                             for r in rep["cases"]]}
        return StageResult(verdict=rep["verdict"], reason=rep["reason"], outputs=outputs, files=[REPORT])
