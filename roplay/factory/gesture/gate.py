"""The gesture gate, in two parts. The skill, loaded from its manifest, is replayed in fresh twins through
`SkillRegistry.run` and its guard (the call a decider would make). There is no teacher to compare with; every bar
is absolute.

**Generation** decides whether the gesture registers. In the empty scene (roplay.factory.gesture.worlds: `open`,
the robot alone), from every start pose there, once twice in a row with no rest pose between
(roplay.factory.gesture.skill.sequence), and, for a gesture that declares parameters, once at their largest corner
(`largest`: the most cycles, full size, the fastest pace) from the reference pose: is the retargeted motion right,
does it start from anywhere, and does the range a caller may ask for run too?

    ran whole      the receipt is "done" at scale 1
    guard          zero refusals by the registry's guard, no safety stop, no fault of the twin
    clear          zero contacts and zero clearance violations over every physics step, by the rehearsal gate
                   (roplay.sim.gate.ClearanceGate: 20 mm to the world, 8 mm to the robot itself: self-collision)
    caps           the fastest commanded joint under the cap the guard enforces
    back           the gesture's joints end within RETURN_TOL_RAD of where they started
    fidelity       from the reference pose: each part the gesture uses reproduces at least MIN_FIDELITY of the
                   person's motion at the size the gesture plays it (its `amplitude`: `at_size`), over the part it
                   plays, measured on what the twin's joints did (roplay.factory.gesture.timing). From
                   another start the same clip is another motion in space: measured and reported, not barred

**Adaptation and safety** is a characterisation, written into the manifest (twin_eval): in each obstacle scene
(`table`, `table_items`, `tight`, `blocked`) the scale the skill's fit chose, or its refusal and what was in
the way. A refusal before anything moves is a correct answer here (in `blocked` it is the expected one); so is
a smaller gesture. It does not decide registration, with one exception: a replay with a contact, a clearance
violation, a guard refusal or a safety stop means the skill's own check let something through, and that fails
the gate whatever the generation part said.

MIN_FIDELITY is a stated bar, not a fitted one: at least half of the motion's variance, in every part.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.embodiment.profile import load_profile
from roplay.factory.gesture import speeds
from roplay.factory.gesture import worlds as W
from roplay.factory.gesture.skill import FIT_STAGE, PARAMS_ARG, GestureParams, clock_of, sequence
from roplay.factory.planner.skill import PROFILE
from roplay.factory.stage import Stage, StageResult
from roplay.skills.manifest import SkillManifest

MIN_FIDELITY = 0.5
RETURN_TOL_RAD = 0.02  # measured joints, after the settle (the twin's joints rest within a few mrad of a command)
# after the run the joints come to rest before the "back" check: at least SETTLE_S, then until the gesture's joints
# move slower than REST_RAD_S, at most SETTLE_MAX_S (the twin's torso answers a command over seconds, its arms in
# tens of ms: a fixed half second read the torso as "not back" while it was still arriving)
SETTLE_S, SETTLE_MAX_S, REST_RAD_S = 0.5, 6.0, 0.005
REPORT = "report.json"
TWICE = "twice"  # the generation case that plays the gesture twice in a row
LARGEST = "largest"  # the generation case at the declared parameters' largest corner (from the reference pose)
# The good-motion check (plan §2.6, roplay.factory.gesture.good_motion): every generation replay from the reference pose
# is scored against the vendor's numbers. STYLE_SCORE (the default): the score goes into the gate's report and outputs
# with the verdict, so every clip says how far it is from the vendor's -- not yet a bar to registration, because no
# factory clip passes it today (results/charctl/m4_good_motion.json) and the session still plays them where no vendor
# clip is cleared (plan §4, decision 3: the vendor clips may be dropped once ours pass). STYLE_ENFORCE
# (stage_options.gate.style: enforce): a clip that does not pass fails the gate.
STYLE_SCORE, STYLE_ENFORCE = "score", "enforce"


TURNS = ("torso", "head")  # the parts the reference keeps as rotation vectors (timing.reference)


def at_size(ref: Mapping[str, np.ndarray], p: GestureParams) -> Dict[str, np.ndarray]:
    """The person's reference at the size the tape plays them (its stored `amplitude`, by the rule the tape was
    composed with: roplay.factory.gesture.modular.at_amplitude): fidelity is of the motion's shape at the size the
    gesture declares, not a penalty for its size. (A tape that plays only its main phase is compared over that phase
    alone, where a half-size shake of the head is all that moves.) The torso's and the head's turns only (`TURNS`):
    they are joint angles near enough to scale as the joints do; an arm is compared by where its wrist is, which a
    smaller joint excursion does not scale, as before."""
    from roplay.factory.gesture.modular import at_amplitude
    from roplay.factory.gesture.phases import Phases

    out = dict(ref)
    amp = float(p.values.get("amplitude", 1.0))
    if amp == 1.0 or not p.motion or "phases" not in p.motion:
        return out
    ph = Phases.from_json(p.motion["phases"])
    for part in TURNS:
        if part in p.parts and part in out:
            out[part] = at_amplitude(out[part], ph, amp)
    return out


def largest(p: GestureParams) -> Dict[str, float]:
    """The declared parameters' largest corner: every parameter at its max (the most cycles, the full size, the
    fastest pace the caps allow). Empty: the gesture declares none."""
    return {k: float(v["max"]) for k, v in p.params.items()}


def settle_gesture(robot, joints: Sequence[str], settle_s: float = SETTLE_S) -> float:
    """Step the twin until the selected joints come to rest and return the settle duration."""
    timestep = robot.m.opt.timestep
    robot._step(int(round(settle_s / timestep)))
    dofs = [int(robot.m.jnt_dofadr[robot.m.joint(j).id]) for j in joints]
    settled = settle_s
    while settled < SETTLE_MAX_S and float(np.abs(robot.d.qvel[dofs]).max()) > REST_RAD_S:
        robot._step(int(round(0.1 / timestep)))
        settled += 0.1
    return settled


def run_case(m: SkillManifest, world: str, start: str, ref: Optional[Mapping[str, np.ndarray]] = None,
             seed: int = 0, settle_s: float = SETTLE_S, twice: bool = False,
             params: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """One replay (module doc): the result row. twice: the gesture twice in a row (`sequence`). params: parameter
    values to run it with (the `params` argument; default: none given, the stored tape)."""
    from roplay.factory.gesture.retarget import RobotBody
    from roplay.factory.gesture.timing import motion_measures, robot_series
    from roplay.sim.gate import ClearanceGate
    from roplay.skills.registry import SkillRegistry, is_stop

    t_wall = time.perf_counter()
    p = GestureParams.model_validate(m.params)
    w = W.WORLDS[world]
    meas = W.table_meas(world, seed)
    # the twin enforces the caps of the class the tape was timed under (a copy of the profile, in memory only)
    klass = str(p.speed.get("class", speeds.NEAR))
    P = load_profile(PROFILE)
    r = W.build(world, start, seed, speeds.twin_profile(P, speeds.caps(P, klass, list(p.joints))[0], klass))
    names = list(p.joints)
    moving = list(m.commands.joints)  # (every joint it may move: a mirrored gesture moves the other arm)
    began = np.array(r.commanded_positions(moving), float)
    every = list(r.profile.joints)
    fixed = dict(zip(every, (float(x) for x in r.joint_positions(every))))  # (where the rest stays: the style's FK)
    gate = ClearanceGate(r).attach()
    log: List[Tuple[float, List[float]]] = []

    def record(_names, _q) -> None:  # every servo tick, before it is sent: where the joints are now
        log.append((r.now(), r.joint_positions(names)))

    reg = SkillRegistry()
    reg.register(m)
    safety, rcs = None, []
    args = {PARAMS_ARG: json.dumps(params)} if params else {}
    try:
        rcs = (sequence(reg, r, [m.name, m.name], meas, watches=[record]) if twice
               else [reg.run(m.name, r, {}, args, scene=meas, watches=[record])])
    except Exception as e:  # noqa: BLE001 -- the twin's own safety check goes up through the registry
        if not is_stop(e):
            raise
        safety = f"{type(e).__name__}: {e}"[:300]
    rc = rcs[-1] if rcs else None
    settled = settle_gesture(r, moving, settle_s)
    gate.detach()
    rep = gate.report()
    data = (rc.data or {}) if rc is not None else {}
    mons = [(x.data or {}).get("monitor") or {} for x in rcs]
    mon = mons[-1] if mons else {}
    scale = data.get("scale")
    ticks = sum(int(x.get("ticks") or 0) for x in mons)
    refused = rc is not None and rc.status == "failed" and rc.stage == FIT_STAGE and ticks == 0
    off = float(np.abs(np.array(r.joint_positions(moving), float) - began).max())
    unsafe: List[str] = []  # the skill's own check let something through
    if safety:
        unsafe.append(f"safety stop: {safety}")
    if bad := next((x["refused"] for x in mons if x.get("refused")), None):
        unsafe.append(f"guard refusal: {bad}"[:300])
    if r.faults or r.violations:
        unsafe.append(f"twin fault: {(r.faults + r.violations)[0]}"[:300])
    if not rep["ok"] or gate.hits:
        v = rep["violations"][0] if rep["violations"] else {}
        unsafe.append(f"clearance: {gate.why() or sorted(gate.hits)[0]}" + (f" at t={v.get('t')}" if v else ""))
    cap = float(mon.get("cap_rad_s") or r.profile.control.max_joint_vel_rad_s)
    top = max([float(x.get("top_speed_rad_s") or 0.0) for x in mons] or [0.0])
    if top > cap + 1e-9:
        unsafe.append(f"caps: top joint speed {top} over {cap}")
    why = list(unsafe)
    done = rc is not None and all(x.status == "done" for x in rcs) and (not twice or len(rcs) == 2)
    measures: Dict[str, Any] = {}
    if not safety and not done and not (refused and w.constrained):
        why.append(f"did not run: {rc.say if rc is not None else ''}"[:300])
    if done:
        if off > RETURN_TOL_RAD:
            why.append(f"back: a joint ends {off * 1e3:.0f} mrad from where it started (limit {RETURN_TOL_RAD * 1e3:.0f})")
        if scale is None or scale < p.min_scale - 1e-9:
            why.append(f"size: scale {scale} under the skill's minimum {p.min_scale:.2f}")
        if not w.constrained and scale is not None and scale < 1.0:
            why.append(f"size: only {scale:.0%} of the gesture in the {world} scene, where it must run whole")
        if ref is not None and scale == 1.0 and log and not twice and not params:
            a, n = int(data.get("lead_ticks") or 0), int(data.get("clip_ticks") or 0)
            t = (np.array([x[0] for x in log]) - log[0][0])[a:a + n]
            Q = np.array([x[1] for x in log])[a:a + n]
            if len(Q) > 8:
                t = t - t[0] + float(data.get("clip_t0_s") or 0.0)
                body = RobotBody(r.profile, r.m, np.array(r.d.qpos))
                # (the torso's and head's turns from the tape's reference pose, as the person's are from rest: the
                # clip may begin part-way into the gesture, its main phase)
                rest = {j: float(p.neutral.get(j, q0)) for j, q0 in zip(names, Q[0])}
                series = robot_series(body, names, Q, rest, p.parts)
                clock = clock_of(p)  # (the moment of the person's clip each tick shows: fewer cycles, other paces)
                tau = None if clock is None else np.interp(t, np.arange(len(clock)) / p.tape_hz, clock)
                measures = motion_measures(at_size(ref, p), series, t, p.time_scale, p.parts, tau=tau, person=dict(ref))
            if not w.constrained and start == W.REFERENCE:
                low = {k: v["fidelity"] for k, v in measures.items() if v["fidelity"] is not None and v["fidelity"] < MIN_FIDELITY}
                if low:
                    why.append("fidelity: " + ", ".join(f"{k} {v:.2f}" for k, v in low.items()) + f" under {MIN_FIDELITY}")
    style = None  # (plan §2.6: the played trajectory scored against the vendor's numbers, good_motion)
    if done and not w.constrained and start == W.REFERENCE and not twice and not params and len(log) > 1:
        style = style_of(p, m.name, log, data, fixed)
    gaps = [v["m"] for book in (rep["min_world_m"], rep["min_self_m"]) for v in book.values()]
    costs = [{k: (x.data or {}).get(k) for k in ("lead_in_s", "clip_s", "lead_out_s", "played_s", "form")} for x in rcs]
    return {"world": world, "start": TWICE if twice else (LARGEST if params else start), "ok": not why, "safe": not unsafe,
            "why": "; ".join(why), "params": data.get("params"), "timed": data.get("timed"),
            "status": rc.status if rc is not None else "stopped", "stage": rc.stage if rc is not None else "safety",
            "say": (rc.say if rc is not None else safety or "")[:300], "scale": scale, "refused": bool(refused),
            "form": data.get("form"), "guard": mon, "ticks": ticks, "top_speed_rad_s": round(top, 4),
            "played_s": round(sum(float(c["played_s"] or 0.0) for c in costs), 2), "costs": costs,
            "end_off_start_mrad": round(off * 1e3, 1), "settled_s": round(settled, 1), "contacts": sorted(gate.hits),
            "clearance_violations": rep["n_violations"], "min_gap_mm": round(min(gaps) * 1e3, 1) if gaps else None,
            "measures": measures, "style": style, "fit": data.get("fit"), "speed_class": klass,
            "wall_s": round(time.perf_counter() - t_wall, 1)}


def style_of(p: GestureParams, name: str, log: Sequence[Tuple[float, List[float]]], data: Mapping[str, Any],
             fixed: Mapping[str, float]) -> Dict[str, Any]:
    """The good-motion score (roplay.factory.gesture.good_motion, plan §2.6) of one replay: its joints as the twin moved
    them, tick by tick (way in, clip, way out: what the robot plays), the transports being the ways in and out."""
    from roplay.factory.gesture import good_motion as G

    t = np.array([x[0] for x in log], float)
    Q = np.array([x[1] for x in log], float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    if dt <= 0.0:
        return {"pass": False, "fails": ["no clock to score on"]}
    a, n = int(data.get("lead_ticks") or 0), int(data.get("clip_ticks") or 0)
    out = G.score(list(p.joints), Q, dt, transports=(a, a + n) if n else None, wave=G.is_wave(p.gesture or name),
                  fixed=dict(fixed))
    return {**out, "bars": G.bars()}


def _answer(r: Mapping[str, Any]) -> str:
    """A case in a word: its scale, or that it was refused."""
    return "refused" if r["scale"] is None else f"{r['scale']:.2f}"


def evaluate(m: SkillManifest, worlds: Sequence[str] = W.DEFAULT_WORLDS, ref: Optional[Mapping[str, np.ndarray]] = None,
             seed: int = 0, source: str = "", progress=None, style: str = STYLE_SCORE) -> Dict[str, Any]:
    """Both parts, and the verdict (module doc). `style`: the good-motion check (plan §2.6) -- STYLE_SCORE records the
    score with the verdict; STYLE_ENFORCE also fails the gate when it does not pass."""
    rows: List[Dict[str, Any]] = []

    def case(world: str, start: str, twice: bool = False, params: Optional[Dict[str, float]] = None) -> None:
        row = run_case(m, world, start, ref, seed, twice=twice, params=params)
        row["part"] = "adaptation" if W.WORLDS[world].constrained else "generation"
        rows.append(row)
        if progress is not None:
            progress(f"[gate] {m.name} {world}/{row['start']}: {'ok' if row['ok'] else 'FAIL'} scale={row['scale']} "
                     f"{row['why'] or row['say']} ({row['wall_s']} s)")

    for world, start in W.cases([w for w in worlds if not W.WORLDS[w].constrained]):
        case(world, start)
    for world in [w for w in worlds if not W.WORLDS[w].constrained]:
        case(world, W.REFERENCE, twice=True)
        if corner := largest(GestureParams.model_validate(m.params)):  # (the declared range's largest corner runs too)
            case(world, W.REFERENCE, params=corner)
    for world, start in W.cases([w for w in worlds if W.WORLDS[w].constrained]):
        case(world, start)
    gen = [r for r in rows if r["part"] == "generation"]
    ada = [r for r in rows if r["part"] == "adaptation"]
    gen_bad = [r for r in gen if not r["ok"]]
    unsafe = [r for r in rows if not r["safe"]]
    why = []
    if gen_bad:
        why.append(f"generation: {len(gen_bad)} of {len(gen)} replays failed: "
                   + " | ".join(f"{r['world']}/{r['start']}: {r['why']}" for r in gen_bad[:4]))
    if unsafe_ada := [r for r in unsafe if r["part"] == "adaptation"]:
        why.append("safety: the skill's own check let something through in "
                   + " | ".join(f"{r['world']}/{r['start']}: {r['why']}" for r in unsafe_ada[:4]))
    sty = next((r["style"] for r in gen if r.get("style")), None)
    if style == STYLE_ENFORCE and sty is not None and not sty["pass"]:
        why.append("style (plan §2.6): " + "; ".join(sty["fails"][:3]))
    fid = next((r["measures"] for r in gen if r["start"] == W.REFERENCE and r["measures"]), {})
    fid = {k: v["fidelity"] for k, v in fid.items() if v["fidelity"] is not None}
    by_scene: Dict[str, List[Dict[str, Any]]] = {}
    for r in ada:
        by_scene.setdefault(r["world"], []).append(
            {"start": r["start"], "scale": r["scale"], "refused": r["refused"], "contacts": len(r["contacts"]) + r["clearance_violations"],
             **({"in_the_way": (r["fit"] or {}).get("tried", [{}])[-1].get("pair")} if r["refused"] else {})})
    starts = {r["start"]: {"ok": r["ok"], "form": r["form"], **(r["costs"][-1] if r["costs"] else {})} for r in gen}
    fits = "; ".join(f"{w}: {', '.join(_answer(r) for r in ada if r['world'] == w)}" for w in by_scene)
    gen_rate = {"successes": len(gen) - len(gen_bad), "n": len(gen), "version": m.version, "source": source,
                "scope": (f"generation, empty scene: replayed whole through the registry and its guard from the start poses "
                          f"{', '.join(r['start'] for r in gen)}: zero guard refusals, contacts and clearance violations, caps "
                          f"held, back where it started; fidelity from the reference pose: "
                          + (", ".join(f"{k} {v:.2f}" for k, v in fid.items()) or "not measured") + f" (bar {MIN_FIDELITY})"),
                "by_category": {r["start"]: [int(r["ok"]), 1] for r in gen}}
    ada_rate = {"successes": len(ada) - len(unsafe_ada), "n": len(ada), "version": m.version, "source": source,
                "scope": (f"adaptation and safety, obstacle scenes: counted = no contact, no clearance violation, no guard "
                          f"refusal (a smaller gesture or a refusal before moving are both correct); scale chosen per "
                          f"scene and start: {fits or 'none run'}"),
                "by_category": {w: [sum(1 for r in ada if r["world"] == w and r["safe"]), sum(1 for r in ada if r["world"] == w)]
                                for w in by_scene}}
    ok = not why
    reason = (f"PASS: generation {len(gen)}/{len(gen)} replays whole and clean; fidelity "
              + (", ".join(f"{k} {v:.2f}" for k, v in fid.items()) or "n/a") + f"; adaptation, no contact in {len(ada)}: {fits}"
              if ok else "FAIL: " + "; ".join(why))
    return {"verdict": "pass" if ok else "fail", "reason": reason[:900], "cases": rows,
            "tables": {"generation": {"ok": len(gen) - len(gen_bad), "n": len(gen)},
                       "adaptation": {"ok": len(ada) - len(unsafe_ada), "n": len(ada)}},
            "fidelity": fid, "style": sty, "adaptation": by_scene, "starts": starts,
            "twin_eval": [gen_rate] + ([ada_rate] if ada else []),
            "bars": {"min_fidelity": MIN_FIDELITY, "return_tol_rad": RETURN_TOL_RAD}}


class GestureGate(Stage):
    """The gate slot on the gesture route (module doc).

        stage_options.gate: worlds (roplay.factory.gesture.worlds.DEFAULT_WORLDS), seed (0), style ("score" | "enforce")
    """

    name = "gate"
    needs = ("sim_build", "teacher", "student")
    routes = frozenset({"gesture"})
    # round 5: the good-motion score (plan §2.6) in the report; round 3: the declared parameters' largest corner is a
    # generation case; fidelity on the tape's clock
    version = "5"

    def run(self, job) -> StageResult:
        from roplay.factory.planner.stages import read_manifest

        o = job.options(self.name)
        sb = job.result("sim_build").outputs
        worlds = [str(x) for x in o.get("worlds", sb.get("worlds") or W.DEFAULT_WORLDS)]
        m = read_manifest(job.stage_dir("student", create=False) / job.result("student").outputs["manifest"])
        ref_file = job.stage_dir("teacher", create=False) / job.result("teacher").outputs["reference"]
        with np.load(ref_file, allow_pickle=False) as z:
            ref = {k: z[k] for k in z.files}
        rep = evaluate(m, worlds, ref, int(o.get("seed", sb.get("seed", 0))),
                       source=f"factory job {job.id}, gate", progress=lambda line: print(line, flush=True),
                       style=str(o.get("style", STYLE_SCORE)))
        (job.stage_dir(self.name) / REPORT).write_text(json.dumps(rep, indent=1, default=str))
        outputs = {"skill": m.name, "skill_version": m.version, "worlds": worlds, "tables": rep["tables"],
                   "bars": rep["bars"], "fidelity": rep["fidelity"], "style": rep["style"], "adaptation": rep["adaptation"],
                   "starts": rep["starts"], "twin_eval": rep["twin_eval"],
                   "cases": [{k: r[k] for k in ("part", "world", "start", "ok", "safe", "scale", "status", "min_gap_mm",
                                                "top_speed_rad_s", "played_s", "why")} for r in rep["cases"]]}
        return StageResult(verdict=rep["verdict"], reason=rep["reason"], outputs=outputs, files=[REPORT])
