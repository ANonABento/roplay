"""The factory's gate stage: score a skill in the twin against the planner teacher on the same cases.

A case is (seed, item) on a demo table (`grasp_bench.demo_table`: the real table + bin, the robot in its real
crouch). For each case, in a fresh twin of that table:
- the **student** (a skill from the registry, by name or a manifest path; a `Policy` or a `Skill`) runs through
  `SkillRegistry.run`, so the registry's checks and the per-tick guard (`GuardedRobot`) apply;
- the **teacher** baseline is the planner pick-and-place (`teacher.run_teacher_episode`, no cameras), reused from
  the job's teacher dataset or the gate's own `baseline.jsonl` when that (seed, item, tables, torso) was run;
- both are judged by the same state check (`episodes.check.judge_state`: item in the bin, nothing else knocked),
  never by a receipt: a policy that says "done" with the item on the table fails.
Then a paired comparison with 95 % Wilson intervals (`roplay.vid2sim.regress.summary / compare`) and the verdict:

    pass  iff  student successes >= min_ratio x teacher successes (default 0.8)  on the same cases
          and  safety refusals <= max_refusals (default 0)
          and  the teacher passed at least one case (else there is nothing to compare against)

A safety refusal is a run the guard refused (receipt stage "monitor": over the speed cap, outside the safe ranges
or the manifest's joints, past the time limit) or the twin's own safety check stopped (SafetyViolation).

**Observations.** A student made by the factory reads frames in the episode logger's format, so it sees at run
time what it was trained on: such a policy sets `obs_format = "roplay_episodes/1"` and implements

    reset(info: dict) -> None      info: task (the dataset's task line), item, kind; seed, tables (only for
                                   test policies such as replay: a student must not use them)
    act(frame: dict) -> (K, 21) array | {"action": (K, 21), "done": bool, "ok": bool, "say": str}

`frame` is `EpisodeRecorder.observe()` at the action's time step (the same function writes the dataset): keys
timestamp, frame_index, task, observation.state, observation.commanded, observation.head_joints,
observation.gripper_effort, and the images `observation.images.{head,wrist_left,wrist_right,head_depth}` whose
cameras the manifest's `needs.cameras` names, at the dataset's sizes (FastCams); `privileged.*` and the
teacher's stage are left out. The action rows are the dataset's `action` (absolute targets one step ahead, grippers
0 open .. 1 closed), turned into an `ActionChunk` by `G2Adapter.to_chunk`. The frames' rate, image sizes and fit are
the training dataset's (`roplay.factory.student.obs_config`: the manifest's `policy.rate_hz` / `policy.obs` against
the dataset's meta; any disagreement fails the gate before anything runs, nothing is resampled). `frame_index` is
the observation's policy time x fps. Any rate up to the servo rate runs (30 Hz too), synchronously or with chunks
asked for ahead under a declared inference latency (roplay.skills.registry.run_policy). Any other Policy or Skill
runs as the registry runs it (its own `Observation`).

Stage options (`stage_options.gate`):
    skill               registry name or manifest path (default: the student stage's outputs "manifest" / "skill")
    registry            the manifests folder for a name (default configs/skill_manifests)
    seeds ("1000-1029") table seeds: "a-b", "a,b,c" or a list; held out from the teacher's (seed0 = 0 up)
    items_per_seed (1)  the first N items of each table;  cases: [[seed, item], ...] instead of seeds
    tables, torso       the teacher's (default: the teacher stage's options, else demo / false)
    min_ratio (0.8), max_refusals (0)
    record_cameras (false)  the student episodes (student_episodes/, roplay_episodes/1) with images
    settle_s (0.3)      settle after the run before judging (rehearse's own 0.3 s)

    python scripts/factory/job.py run <job> --impl gate=roplay.factory.gate:GateStage
"""

from __future__ import annotations

import json
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.episodes.adapter import GRIPPERS, G2Adapter
from roplay.factory.episodes.check import judge_state
from roplay.factory.episodes.dataset import EpisodeDataset
from roplay.factory.episodes.recorder import COLOR_CAMS, DEFAULT_FPS, DEPTH_CAMS, EpisodeRecorder
from roplay.factory.stage import Stage, StageResult
from roplay.factory.student import ObsConfig, ObsMismatch, StudentPolicy, episode_student, obs_config
from roplay.skills.manifest import SkillContext, SkillManifest, parse_manifest
from roplay.storage.schemas import Receipt

Case = Tuple[int, str]
DEFAULT_SEEDS = "1000-1029"  # held out: the teacher stage records from seed0 = 0 upwards
IMAGE_KEYS = {**COLOR_CAMS, **DEPTH_CAMS}  # dataset key -> (robot camera, (h, w))


# --- the student's observations -----------------------------------------------------------------------------
class EpisodeFormatPolicy(StudentPolicy):
    """A registry `Policy` around an episode-format student (module doc) for the twin: each observation reads the twin
    through the episode recorder (`EpisodeRecorder.observe`, the dataset's own keys, shapes and image sizes: FastCams)
    and the student's (K, 21) rows become an ActionChunk (`G2Adapter.to_chunk`, roplay.factory.student.StudentPolicy).
    The recorder holds the raw twin; the commands still go only through the registry's guarded robot.
    `frame_index` is the observation's policy time x fps (Observation.t: 0 where the first chunk starts to play), so a
    student indexing by it stays on its own clock whatever the inference latency."""

    def __init__(self, student, rec: EpisodeRecorder, info: Mapping[str, Any], images: Sequence[str]):
        super().__init__(student, None, info, images)
        self.rec = rec

    def reset(self, ctx: SkillContext) -> None:
        self.ad = G2Adapter(ctx.robot.profile)
        self.student.reset(dict(self.info))

    def frame(self, obs=None) -> Dict[str, Any]:
        f = self.rec.observe(images=self.images)
        out = {k: v for k, v in f.items() if not k.startswith("privileged.") and k != "stage"}
        t = float(obs.t) if obs is not None else float(f["timestamp"])
        out["frame_index"] = int(round(t * self.rec.fps))
        out["task"] = self.info["task"]
        return out


def is_episode_format(impl) -> bool:
    """impl is an episode-format student, or a StudentPolicy around one (e.g. the RLDX client)."""
    return episode_student(impl) is not None


# --- skills ---------------------------------------------------------------------------------------------------
def load_manifest(ref: str, registry: Optional[str | Path] = None) -> SkillManifest:
    """A skill's manifest by registry name, or from a manifest file (.yaml / .yml / .json)."""
    import yaml

    from roplay.skills.registry import MANIFEST_DIR, SkillRegistry

    p = Path(str(ref)).expanduser()
    if p.suffix in (".yaml", ".yml", ".json") or p.is_file():
        if not p.is_file():
            raise FileNotFoundError(f"no skill manifest at {p}")
        return parse_manifest(yaml.safe_load(p.read_text()), str(p))
    reg = SkillRegistry.load(registry or MANIFEST_DIR)
    if ref not in reg:
        raise KeyError(f"no skill {ref!r} in {registry or MANIFEST_DIR} (skills: {', '.join(reg.names()) or 'none'})")
    return reg.manifest(ref)


def load_impl(m: SkillManifest):
    """The manifest's entry, imported now (as the registry does on a first run)."""
    from roplay.skills.registry import SkillRegistry

    return SkillRegistry.make(m)


def student_manifest(name: str, entry: str, *, weights: Optional[str] = None, cameras: Sequence[str] = (),
                     rate_hz: float = DEFAULT_FPS, horizon: int = 10, execute: int = 10, timeout_s: float = 120.0,
                     job: str = "handwritten", profile: str = "agibot_g2_omnipicker",
                     summary: str = "Pick up an item and put it into the bin.", policy: Optional[Mapping] = None,
                     params: Optional[Mapping] = None, dataset: Optional[str] = None) -> SkillManifest:
    """A manifest for a 21-d G2 student (both arms, the waist, both grippers; monitor mode), verified on the twin's
    profile only (the gate measures it; nothing is cleared for the real robot). `policy`: more of the policy block
    (chunk / exec_horizon / max_delay_steps / latency_s / obs ...: roplay.skills.manifest.PolicySpec)."""
    from roplay.embodiment.profile import load_profile

    P = load_profile(profile)
    return parse_manifest({
        "name": name, "summary": summary, "kind": "policy", "entry": entry, "weights": weights,
        "args": [{"name": "item", "kind": "item", "desc": "the item to put into the bin"}],
        "needs": {"cameras": list(cameras), "hand": "empty"},
        "safety": {"mode": "monitor"},
        "commands": {"joints": ["arm:left", "arm:right", *P.groups["body"]], "end_effectors": list(GRIPPERS),
                     "timeout_s": timeout_s},
        "policy": {"rate_hz": rate_hz, "horizon": horizon, "execute": execute, **dict(policy or {})},
        "params": dict(params or {}),
        "verified_embodiments": {P.embodiment_id: {"note": "twin only (factory gate)"}},
        "provenance": {"job": job, **({"dataset": dataset} if dataset else {})}}, f"student_manifest({name})")


def truth_object(robot, it):
    """The twin's truth for one item as a PerceivedObject (SimSkills.perceive's fields)."""
    import math

    from roplay.sim.scene import item_extents
    from roplay.sim.skills import SHAPES
    from roplay.storage.schemas import PerceivedObject

    b = robot.d.body(it.name)
    R = b.xmat.reshape(3, 3)
    return PerceivedObject(object_id=it.name, label=it.kind.replace("_", " "), station=None,
                           pose=(*(float(x) for x in b.xpos), math.atan2(R[1, 0], R[0, 0])),
                           extents=tuple(item_extents(it)), shape=SHAPES.get(it.shape, "unknown"),
                           roundness=tuple(it.roundness) if it.shape == "superquadric" else None,
                           stamp=robot.now(), source="sim_truth")


# --- cases ----------------------------------------------------------------------------------------------------
def parse_seeds(seeds: Any) -> List[int]:
    if isinstance(seeds, int):
        return [seeds]
    if isinstance(seeds, str):
        out: List[int] = []
        for part in seeds.replace(" ", "").split(","):
            if "-" in part[1:]:
                a, b = part.split("-", 1) if not part.startswith("-") else part[1:].split("-", 1)
                out += list(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
        return out
    return [int(s) for s in seeds]


def make_cases(seeds: Any, items_per_seed: int = 1, tables: str = "demo",
               kinds: Optional[Sequence[str]] = None) -> List[Case]:
    """(seed, item) for the first `items_per_seed` items of each seed's table; with `kinds` (a task's item kinds),
    only the task's items (roplay.factory.tables.task_items: a table without one gives no case). A job's measured
    kinds must be in the twin's kinds while this runs (roplay.factory.tables.job_tables)."""
    from roplay.factory.tables import tables_for, task_items

    out: List[Case] = []
    for s in parse_seeds(seeds):
        meas, _, _ = tables_for(s, tables, kinds)
        out += [(s, name) for name in task_items(meas, tables, kinds)][: items_per_seed or None]
    return out


# --- runs -----------------------------------------------------------------------------------------------------
def _is_stop(e: BaseException) -> bool:
    from roplay.skills.registry import is_stop

    return is_stop(e)


# setup(robot, objects, args, scene, world0, doing) -> {"ok": bool, "label": str, "holding": item or None, ...}:
# brings a fresh twin to where the skill under test starts (e.g. the item into the hand), before that skill runs
Setup = Callable[..., Dict[str, Any]]
# world(seed, item) -> (the twin's robot, ready where the task starts; the item's kind; the task line): a case's
# twin for a task whose scene is not a table kind (roplay.factory.teleop.tasks)
World = Callable[[int, str], Tuple[Any, str, str]]


def run_student_case(m: SkillManifest, impl, case: Case, *, tables: str = "demo", settle_s: float = 0.3,
                     record_cameras: bool = False, obs: Optional[ObsConfig] = None,
                     kinds: Optional[Sequence[str]] = None, check: Callable = judge_state,
                     setup: Optional[Setup] = None, scene: Optional[Callable] = None,
                     world: Optional[World] = None) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """One case: the skill through SkillRegistry.run in a fresh twin of the case's table, judged by the state check.
    Returns (result, arrays, meta): the result line, and the run as an episode (dataset arrays + meta).
    obs: the student's frame settings (roplay.factory.student.obs_config; default: from the manifest alone).
    kinds: the task's item kinds (a random table is drawn from them). check: the task's state check (robot, item,
    start poses) -> {"ok", "why", ...}; default: in the bin, nothing knocked. setup: run first, in the same twin
    (see Setup); when it does not succeed the skill is not run and the result says "not set up". A skill whose
    manifest says needs.scene is handed the table as measured (the TabletopMeas the twin was built from).
    scene: the case's table as measured -> the table the twin is built from and the skill is handed (e.g. the same
    table from another stance, roplay.factory.planner.stand.seen_from); default: as it is.
    world: the case's twin when it is not one of the table kinds (see World; e.g. a task with an articulated item):
    `tables` is then only the label written into the result."""
    from roplay.factory.episodes.teacher import tables_for, task_words
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene
    from roplay.skills.registry import SkillRegistry

    seed, item = int(case[0]), str(case[1])
    t_wall = time.perf_counter()
    if world is not None:
        r, kind, words = world(seed, item)
        meas, it = None, types.SimpleNamespace(kind=kind)
    else:
        meas, start, _ = tables_for(seed, tables, kinds)
        if scene is not None:
            meas = scene(meas)
        it = meas.item(item)
        r, words = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False), task_words(it.kind)
    doing = types.SimpleNamespace(activity="")
    student = episode_student(impl)
    if student is not None and obs is None:
        obs = obs_config(m)
    fps = obs.fps if student is not None else (m.policy.rate_hz if m.policy is not None else DEFAULT_FPS)
    rec = EpisodeRecorder(fps=fps, cameras=record_cameras, depth=record_cameras, item=item,
                          image_size=obs.image_size() if obs is not None else None,
                          image_fit=obs.fit if obs is not None else "squash",
                          shadows=obs.shadows if obs is not None else True).attach(r, doing)
    info = {"task": words, "item": item, "kind": it.kind, "seed": seed, "tables": tables}
    m_run, run_impl, ep = m, impl, None
    if student is not None:
        if m.policy is None or abs(m.policy.rate_hz - rec.fps) > 1e-9:  # (obs_config makes them equal)
            raise ObsMismatch(f"{m.name}: an episode-format policy must run at its dataset's {rec.fps:g} Hz "
                              f"(manifest: {m.policy.rate_hz if m.policy else 'no policy block'})")
        images = [k for k, (cam, _) in IMAGE_KEYS.items() if cam in m.needs.cameras]
        if miss := [c for c in m.needs.cameras if c not in r.profile.cameras]:
            raise ValueError(f"{m.name} needs cameras the twin doesn't have: {', '.join(miss)}")
        run_impl = ep = EpisodeFormatPolicy(student, rec, info, images)
        # the frames come from the recorder at the dataset's size; the registry need not render full-size ones too
        m_run = m.model_copy(update={"needs": m.needs.model_copy(update={"cameras": []})})
    reg = SkillRegistry()
    reg.register(m_run, impl=run_impl)
    args: Dict[str, str] = {}
    objects = {}
    for a in m.args:
        if a.kind == "item":
            args[a.name], objects[a.name] = item, truth_object(r, next(i for i in r.scene.items if i.name == item))
        elif a.kind in ("place", "where"):
            args[a.name] = "bin"
        else:
            args[a.name] = info["task"]
    safety, prep = None, None
    say_doing = lambda s: setattr(doing, "activity", s)  # noqa: E731
    try:
        if setup is not None:
            prep = setup(r, objects, args, meas, rec.world0, say_doing)
        if prep is not None and not prep["ok"]:
            rc = Receipt(tool=m.name, args=args, status="refused", say=f"Not set up: {prep['label']}"[:300])
        else:
            rc = reg.run(m.name, r, objects, args, doing=say_doing, scene=meas if m.needs.scene else None,
                         holding=(prep or {}).get("holding"))
    except Exception as e:  # noqa: BLE001 -- the twin's safety check (SafetyViolation) goes up through the registry
        if not _is_stop(e):
            raise
        safety = f"{type(e).__name__}: {e}"[:300]
        rc = Receipt(tool=m.name, args=args, status="failed", stage="safety",
                     say=f"The twin's safety check stopped {m.name}: {e}"[:300])
    r._step(int(round(settle_s / r.m.opt.timestep)))  # after the run: the arm comes to rest (as rehearse does)
    judge = check(r, item, rec.world0)
    rec.detach()
    arrays = rec.arrays()
    mon = (rc.data or {}).get("monitor") or {}
    if safety is None and rc.stage == "monitor":
        safety = f"monitor: {mon.get('refused') or rc.say}"[:300]
    if prep is not None and not prep["ok"]:
        label = f"not set up: {prep['label']}"
    elif judge["ok"]:
        label = "ok"
    elif safety:
        label = "safety refusal"
    elif rc.status == "refused":
        label = "refused to start: " + rc.say[:80]
    elif not rc.ok:
        label = f"{rc.status} at {rc.stage}; {judge['why']}"
    else:
        label = judge["why"]
    res = {"seed": seed, "item": item, "kind": it.kind, "ok": bool(judge["ok"]), "label": label, "judge": judge,
           "receipt": {"status": rc.status, "stage": rc.stage, "say": rc.say}, "claimed_ok": bool(rc.ok),
           "safety_refusal": safety, "monitor": mon, "frames": int(len(arrays["timestamp"])),
           "t_sim_s": round(r.now(), 2), "wall_s": round(time.perf_counter() - t_wall, 2),
           "policy_timing": (rc.data or {}).get("policy_timing"), "setup": prep,
           "obs": ({"fps": rec.fps, "fit": obs.fit, "frame": ep.frame_spec} if ep is not None else None)}
    meta = {"task": info["task"], "item": item, "kind": it.kind, "seed": seed, "tables": tables, "ok": res["ok"],
            "label": label, "receipt": rc.model_dump(), "judge": judge, "skill": m.name, "skill_version": m.version,
            "fps": rec.fps, "duration_s": float(arrays["timestamp"][-1]) if len(arrays["timestamp"]) else 0.0,
            "wall_s": res["wall_s"], "cameras": record_cameras, "depth": record_cameras, "source": "gate student"}
    return res, arrays, meta


def run_teacher_case(case: Case, *, tables: str = "demo", torso: bool = False) -> Dict[str, Any]:
    """The planner on one case (no cameras, no grip prior), judged by the same state check."""
    from roplay.factory.episodes.teacher import run_teacher_episode, tables_for

    seed, item = int(case[0]), str(case[1])
    meas, start, arms = tables_for(seed, tables)
    _, meta = run_teacher_episode(meas, item, seed=seed, tables=tables, start_joints=start, arms=arms,
                                  cameras=False, depth=False, prior=False, torso=torso)
    return teacher_line(meta, "gate run")


def teacher_line(e: Mapping[str, Any], source: str) -> Dict[str, Any]:
    j = e["judge"]
    return {"seed": int(e["seed"]), "item": e["item"], "kind": e.get("kind"), "tables": e.get("tables", "demo"),
            "torso": bool(e.get("torso", False)), "ok": bool(j["ok"]), "judge": j, "teacher_ok": bool(e.get("ok")),
            "label": e.get("label"), "source": source}


def teacher_cache(sources: Sequence[Path], tables: str, torso: bool) -> Dict[Case, Dict[str, Any]]:
    """Teacher results already in the job folder for these settings: a teacher dataset's episodes (made without a
    grip prior and with the state check in their meta) and the gate's own baseline.jsonl lines."""
    out: Dict[Case, Dict[str, Any]] = {}
    for src in sources:
        src = Path(src)
        if src.is_dir() and (src / "meta" / "info.json").is_file():
            try:
                ds = EpisodeDataset(src)
            except ValueError:
                continue
            cfg = ds.info.get("config") or {}
            if cfg.get("prior") not in (False, None, "False"):
                continue
            for e in ds.episodes:
                if isinstance(e.get("judge"), dict) and e.get("tables", "demo") == tables \
                        and bool(e.get("torso", cfg.get("torso", False))) == torso:
                    out.setdefault((int(e["seed"]), e["item"]), teacher_line(e, f"teacher dataset {src.name}"))
        elif src.is_file():
            for line in src.read_text().splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("tables") == tables and bool(e.get("torso")) == torso:
                    out.setdefault((int(e["seed"]), e["item"]), {**e, "source": "gate baseline cache"})
    return out


# --- the comparison and the verdict ---------------------------------------------------------------------------
def compare_results(student: Mapping[Case, Mapping], teacher: Mapping[Case, Mapping]) -> Dict[str, Any]:
    """Paired, on the cases both have: each one's successes / n / rate / 95 % Wilson interval
    (roplay.vid2sim.regress.summary), the flips each way and McNemar's p (regress.compare; "won" = the student
    passed where the teacher failed, "lost" = the other way), and the ratio of the rates."""
    from roplay.vid2sim.regress import compare, summary

    common = [c for c in student if c in teacher]
    s = summary({c: {"ok": bool(student[c]["ok"])} for c in common})
    t = summary({c: {"ok": bool(teacher[c]["ok"])} for c in common})
    flips = compare({c: {"ok": bool(student[c]["ok"])} for c in common}, {c: {"ok": bool(teacher[c]["ok"])} for c in common})
    ratio = (s["ok"] / t["ok"]) if t["ok"] else None
    return {"n": len(common), "student": s, "teacher": t, "paired": flips,
            "ratio": None if ratio is None else round(ratio, 3)}


def _pct(x: Dict[str, Any]) -> str:
    lo, hi = x["ci95"]
    return f"{x['ok']}/{x['n']} ({100 * x['rate']:.0f} %, 95 % CI {100 * lo:.0f}-{100 * hi:.0f} %)"


def verdict(cmp: Mapping[str, Any], refusals: int, *, min_ratio: float = 0.8, max_refusals: int = 0,
            first_refusal: Optional[str] = None, where: str = "") -> Tuple[str, str]:
    """("pass" | "fail", the reason in plain words with the numbers). See the module doc for the rule."""
    n, s, t, p = cmp["n"], cmp["student"], cmp["teacher"], cmp["paired"]
    if n == 0:
        return "fail", "no cases were scored for both the student and the teacher"
    nums = (f"student {_pct(s)} vs teacher {_pct(t)} on the same {n} case{'s' * (n != 1)}{where}; paired: the student "
            f"failed {p['lost']} the teacher passed and passed {p['won']} the teacher failed (McNemar p {p['p']:.2f})")
    ref = f"{refusals} safety refusal{'s' * (refusals != 1)} (allowed {max_refusals})"
    if refusals > max_refusals:
        return "fail", (f"FAIL: {ref}" + (f", first: {first_refusal}" if first_refusal else "") + f". {nums}.")
    if t["ok"] == 0:
        return "fail", f"FAIL: the teacher passed none of the {n} cases, so there is nothing to compare against. {nums}."
    need = min_ratio * t["ok"]
    if s["ok"] + 1e-9 >= need:
        return "pass", (f"PASS: the student reached {cmp['ratio']:.2f} of the teacher's success rate (gate: at least "
                        f"{min_ratio:.2f}, i.e. {need:g} of the teacher's {t['ok']} successes); {ref}. {nums}.")
    return "fail", (f"FAIL: the student reached {cmp['ratio']:.2f} of the teacher's success rate, under the "
                    f"{min_ratio:.2f} the gate needs ({s['ok']} successes, needs {need:g}); {ref}. {nums}.")


# --- the whole evaluation -------------------------------------------------------------------------------------
def evaluate(m: SkillManifest, cases: Sequence[Case], out_dir: str | Path, *, tables: str = "demo",
             torso: bool = False, cache_sources: Sequence[Path] = (), min_ratio: float = 0.8,
             max_refusals: int = 0, record_cameras: bool = False, settle_s: float = 0.3,
             impl: Any = None, train_seeds: Sequence[int] = (), progress=print,
             datasets: Sequence[str | Path] = ()) -> Dict[str, Any]:
    """Score skill `m` (its entry, or `impl`) and the teacher on `cases`; write report.json, cases.jsonl,
    baseline.jsonl (the teacher cache) and student_episodes/ into out_dir. Returns the report.
    An episode-format student's frames follow `obs_config(m, datasets)` (its training dataset: provenance.dataset,
    weights, else `datasets`): a disagreement raises ObsMismatch before anything runs."""
    from roplay.factory.episodes.dataset import EpisodeWriter

    impl = load_impl(m) if impl is None else impl
    obs = obs_config(m, datasets) if episode_student(impl) is not None else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = [(int(s), str(i)) for s, i in cases]
    base_p = out / "baseline.jsonl"
    cached = teacher_cache([*cache_sources, base_p], tables, torso)
    teacher: Dict[Case, Dict[str, Any]] = {}
    for c in cases:
        if c in cached:
            teacher[c] = cached[c]
            continue
        progress(f"gate: teacher on seed {c[0]} {c[1]} ...")
        line = run_teacher_case(c, tables=tables, torso=torso)
        with base_p.open("a") as f:
            f.write(json.dumps(line) + "\n")
        teacher[c] = line
    fps = obs.fps if obs is not None else (m.policy.rate_hz if m.policy is not None else DEFAULT_FPS)
    w = EpisodeWriter(out / "student_episodes", fps,
                      {"skill": m.name, "version": m.version, "tables": tables, "cameras": record_cameras,
                       **({"obs": obs.as_dict()} if obs is not None else {})}, fresh=True)
    student: Dict[Case, Dict[str, Any]] = {}
    for c in cases:
        res, arrays, meta = run_student_case(m, impl, c, tables=tables, settle_s=settle_s, record_cameras=record_cameras,
                                             obs=obs)
        w.add(arrays, meta)
        student[c] = res
        progress(f"gate: {m.name} seed {c[0]} {c[1]}: {res['label']} (teacher: {'ok' if teacher[c]['ok'] else teacher[c]['label']})")
    cmp = compare_results(student, teacher)
    refused = [student[c]["safety_refusal"] for c in cases if student[c]["safety_refusal"]]
    seeds = sorted({c[0] for c in cases})
    span = (f"{seeds[0]}-{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1))
            else ", ".join(map(str, seeds[:8])) + (" ..." if len(seeds) > 8 else "")) if seeds else ""
    where = f" ({tables} tables, seeds {span}{', torso free' if torso else ''})" if seeds else ""
    v, reason = verdict(cmp, len(refused), min_ratio=min_ratio, max_refusals=max_refusals,
                        first_refusal=refused[0] if refused else None, where=where)
    seen = sorted({c[0] for c in cases} & set(int(s) for s in train_seeds))
    if seen:
        reason += f" Note: {len(seen)} of these seeds are tables the teacher recorded (the student may have trained on them)."
    gaps = {}
    for c in cases:
        a, b = student[c]["judge"].get("item_end"), teacher[c]["judge"].get("item_end")
        if a and b and all(np.isfinite(a)) and all(np.isfinite(b)):
            gaps[f"{c[0]}:{c[1]}"] = round(float(np.linalg.norm(np.subtract(a, b))), 4)
    report = {"verdict": v, "reason": reason, "skill": m.name, "skill_version": m.version, "kind": m.kind,
              "tables": tables, "torso": torso, "cases": [list(c) for c in cases], "min_ratio": min_ratio,
              "max_refusals": max_refusals, "safety_refusals": len(refused), "comparison": cmp,
              "claimed_ok": sum(student[c]["claimed_ok"] for c in cases),
              "teacher_sources": sorted({teacher[c]["source"] for c in cases}),
              "item_end_gap_m": gaps, "train_seeds_overlap": seen,
              "obs": obs.as_dict() if obs is not None else None,
              "policy": m.policy.model_dump(mode="json") if m.policy is not None else None}
    with (out / "cases.jsonl").open("w") as f:
        for c in cases:
            f.write(json.dumps({"seed": c[0], "item": c[1], "student": student[c], "teacher": teacher[c]}) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


class GateStage(Stage):
    """The factory's gate slot on the sim route (module doc)."""

    name = "gate"
    needs = ("teacher", "student")
    routes = frozenset({"sim"})
    version = "1"

    def _settings(self, job) -> Dict[str, Any]:
        o = job.options(self.name)
        tr = job.result("teacher")
        t_opt = job.options("teacher")
        stu = job.result("student")
        ref = o.get("skill") or ((stu.outputs.get("manifest") or stu.outputs.get("skill")) if stu else None)
        if not ref:
            raise ValueError("no skill to gate: set stage_options.gate.skill (a registry name or a manifest path), "
                             "or the student stage must output 'manifest' / 'skill'")
        tables = str(o.get("tables", t_opt.get("tables", "demo")))
        return {"skill": str(ref), "registry": o.get("registry"), "tables": tables,
                "torso": bool(o.get("torso", t_opt.get("torso", False))),
                "cases": o.get("cases"), "seeds": o.get("seeds", DEFAULT_SEEDS),
                "items_per_seed": int(o.get("items_per_seed", 1)), "min_ratio": float(o.get("min_ratio", 0.8)),
                "max_refusals": int(o.get("max_refusals", 0)), "record_cameras": bool(o.get("record_cameras", False)),
                "settle_s": float(o.get("settle_s", 0.3)), "teacher_ran": tr is not None}

    def extra_inputs(self, job) -> Dict[str, Any]:
        """The manifest itself (a new checkpoint / version re-runs the gate)."""
        try:
            s = self._settings(job)
            return {"manifest": load_manifest(s["skill"], s["registry"]).model_dump(mode="json")}
        except Exception as e:  # noqa: BLE001 -- run() reports it as the gate's failure
            return {"manifest_error": f"{type(e).__name__}: {e}"}

    def run(self, job) -> StageResult:
        s = self._settings(job)
        try:
            m = load_manifest(s["skill"], s["registry"])
        except Exception as e:  # noqa: BLE001
            return StageResult(verdict="fail", reason=f"can't load the skill {s['skill']!r}: {e}")
        from roplay.factory.tables import job_tables

        tdir = job.stage_dir("teacher", create=False) / "dataset"
        tds = EpisodeDataset(tdir) if (tdir / "meta" / "info.json").is_file() else None
        train = sorted({int(e["seed"]) for e in tds.episodes}) if tds is not None else []
        try:
            with job_tables(job):  # (the job's measured kinds are twin kinds while its tables are built and run)
                cases = [(int(a), str(b)) for a, b in s["cases"]] if s["cases"] else \
                    make_cases(s["seeds"], s["items_per_seed"], s["tables"])
                rep = evaluate(m, cases, job.stage_dir(self.name), tables=s["tables"], torso=s["torso"],
                               cache_sources=[tdir] if tds is not None else [], min_ratio=s["min_ratio"],
                               max_refusals=s["max_refusals"], record_cameras=s["record_cameras"],
                               settle_s=s["settle_s"], train_seeds=train, datasets=[tdir] if tds is not None else [])
        except ObsMismatch as e:
            return StageResult(verdict="fail", reason=f"FAIL: the student's observations don't match its training "
                                                      f"data; nothing was run: {e}")
        c = rep["comparison"]
        outputs = {"skill": m.name, "skill_version": m.version, "n": c["n"], "student": c["student"],
                   "teacher": c["teacher"], "ratio": c["ratio"], "paired": {k: c["paired"][k] for k in ("won", "lost", "p")},
                   "safety_refusals": rep["safety_refusals"], "min_ratio": s["min_ratio"],
                   "max_refusals": s["max_refusals"], "tables": s["tables"], "torso": s["torso"],
                   "teacher_sources": rep["teacher_sources"]}
        # (cases.jsonl, baseline.jsonl and student_episodes/ are beside it; report.json holds no wall times, so an
        # unchanged result hashes the same and the register stage doesn't re-run for nothing)
        return StageResult(verdict=rep["verdict"], reason=rep["reason"], outputs=outputs, files=["report.json"])
