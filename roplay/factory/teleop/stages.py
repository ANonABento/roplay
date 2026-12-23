"""The factory stages of the teleop route (route `human_data`): a learned skill taught by teleoperation.

| slot    | stage          | what it does                                                                             |
|---------|----------------|------------------------------------------------------------------------------------------|
| teacher | `TeleopDemos`  | checks the raw recordings (validate.py), writes the accepted ones as the job's episode   |
|         |                | dataset; waits (needs_human) until enough good episodes on enough layouts are there      |
| student | `RldxTrainJob` | converts the dataset to LeRobot v2.1 with the existing converter, writes the training    |
|         |                | job for the GPU machine (base model, script, steps: all from the spec's options), waits  |
|         |                | (needs_human) for `checkpoint.json`, then writes the skill's manifest                    |
| gate    | `LearnedGate`  | the learned skill's gate: replay audit of the data under the guard, the student in the   |
|         |                | twin on held-out layouts, then real trials on held-out layouts (needs_human until given) |

Nothing here trains, talks to a GPU machine or to the robot: the student stage writes the command a person (or
an agent on that machine) runs, and the gate reads real trials from a file a robot day fills.

Stage options (the spec's `stage_options`):
    teacher: demos (a folder of recordings; default <job>/stages/04_teacher/demos), fps (30), image_size
             ("192x320"), image_fit ("squash"), cameras (the three colour cameras), profile, min_episodes (the
             spec's human_demos_wanted), min_layouts (MIN_LAYOUTS), limits {any IntakeLimits field}
    student: task (a name in tasks.TASKS), name (the skill; default the task id), base_model, train_script,
             remote_data (where the dataset will be on the training machine), steps, batch, extra_args [...],
             model_family ("RLDX-1.1": the base model's name must start with it), holdout_layouts ("a-b" | [..])
             or holdout_frac (HOLDOUT_FRAC) + split_seed, remote_python ("python": one with pyarrow) and
             remote_code (the checkout there; default the script's folder), template (the manifest the policy block is taken from),
             server (the policy server's address at run time)
    gate:    twin_required (false), seeds (held-out twin layouts, DEFAULT_SEEDS), audit_episodes (AUDIT_EPISODES),
             min_success (MIN_SUCCESS), min_cases (MIN_CASES), min_real_trials (MIN_REAL_TRIALS), skill (a manifest
             to gate in place of the student stage's)
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from roplay.factory.stage import Stage, StageResult
from roplay.factory.stubs import HumanDemosNeeded
from roplay.factory.teleop import intake as I
from roplay.factory.teleop import validate as V
from roplay.factory.teleop.recording import find_recordings, listing

DATASET = "dataset"
INTAKE_REPORT = "intake_report.json"
TRAIN_PLAN, TRAIN_SCRIPT, CHECKPOINT, MANIFEST = "train.json", "train.sh", "checkpoint.json", "manifest.yaml"
LEROBOT = "lerobot21"
REAL_TRIALS = "real_trials.jsonl"
DEFAULT_FPS = 30  # RLDX-1.1's recipes: 16-step chunks at 30 Hz (roplay/factory/rldx/README.md)
# A dataset on fewer scene arrangements than this is refused: with one or two the student learns the arrangement,
# and nothing is left to hold out. A stated choice (published single-task sets vary the start pose every episode).
MIN_LAYOUTS = 5
HOLDOUT_FRAC = 0.1  # the share of layouts kept out of training when the spec names none (the converter's split)
MODEL_FAMILY = "RLDX-1.1"  # the only version with the quantised runtime for the Thor (the brief of 12-09)
TEMPLATE = "pick_rldx"  # configs/skill_manifests: the RLDX-1.1 student's policy block (rate, chunk, latency, obs)
# --- the gate's bars (stated before any learned student exists; see docs/research/skill_factory_runner.md) ---
MIN_SUCCESS = 0.8  # successes / trials, in the twin (when required) and on the robot: 50 teleop demos gave 84-88 %
#                    on comparable open / close tasks (ACT, arXiv 2304.13705), and A3's own bar for the planner is 80 %
MIN_REAL_TRIALS = 20  # as roplay.factory.planner.gate.MIN_CASES: under 20 trials a rate says little
MAX_STOPS = 0  # safety stops / guard refusals allowed, anywhere
AUDIT_EPISODES = 10  # training episodes replayed under the guard in the twin (each takes about its own length)
DEFAULT_SEEDS = "1000-1019"  # held-out twin layouts (training layouts count from 0)


def _profile(o: Mapping[str, Any]):
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    return load_profile(str(o.get("profile", PROFILE)))


def _image_size(o: Mapping[str, Any]) -> Tuple[int, int]:
    from roplay.factory.episodes.recorder import parse_image_size

    v = o.get("image_size", I.DEFAULT_IMAGE_SIZE)
    hw = parse_image_size(v) if isinstance(v, str) else v
    return (int(hw[0]), int(hw[1]))


# --- teacher ------------------------------------------------------------------------------------------------------
class TeleopDemos(HumanDemosNeeded):
    """The teacher slot on the human_data route: teleop recordings, checked, as the job's episode dataset."""

    version = "1"
    stub = False

    def _folder(self, job) -> Path:
        d = job.options(self.name).get("demos")
        p = Path(str(d)).expanduser() if d else job.stage_dir(self.name) / "demos"
        if not d:
            p.mkdir(exist_ok=True)
        return p

    def extra_inputs(self, job) -> Dict[str, Any]:
        return {"demos": listing(self._folder(job))}

    def settings(self, job) -> Dict[str, Any]:
        o = job.options(self.name)
        fps = float(o.get("fps", DEFAULT_FPS))
        profile = _profile(o)
        cams = list(o.get("cameras") or I.camera_keys())
        want = o.get("min_episodes", job.spec.human_demos_wanted)
        return {"profile": profile, "fps": fps, "image_size": _image_size(o), "image_fit": str(o.get("image_fit", "squash")),
                "limits": V.default_limits(profile, fps, cameras=cams, **dict(o.get("limits") or {})),
                "min_episodes": int(want) if want else None, "min_layouts": int(o.get("min_layouts", MIN_LAYOUTS))}

    def needs_doc(self, job) -> Dict[str, Any]:
        s = self.settings(job)
        lim: V.IntakeLimits = s["limits"]
        return {**super().needs_doc(job), "put_demos_in": str(self._folder(job)),
                "how_many": s["min_episodes"] or "not set: give human_demos_wanted in the spec",
                "on_at_least_layouts": s["min_layouts"],
                "format": "one folder per episode, roplay_teleop/1 (roplay/factory/teleop/recording.py)",
                "check_before_copying": "python scripts/factory/teleop_check.py <folder of recordings>",
                "an_episode_is_rejected_for": [
                    "no ok / not ok from the operator", f"a camera missing ({', '.join(lim.cameras)})",
                    f"a stream slower than {lim.fps:g} Hz, a hole over {lim.max_gap_periods / lim.fps * 1e3:.0f} ms, or "
                    f"more than {100 * lim.max_drop_frac:.0f} % dropped samples",
                    f"camera timestamps more than {lim.max_camera_lag_periods:g} camera periods off the joints",
                    f"a joint commanded faster than {lim.max_joint_vel_rad_s:g} rad/s or outside its safe range",
                    f"a pause longer than {lim.max_idle_s:g} s, or shorter than {lim.min_s:g} s / longer than "
                    f"{lim.max_s:g} s in all"]}

    def run(self, job) -> StageResult:
        s = self.settings(job)
        need = self.needs_doc(job)
        d = job.stage_dir(self.name)
        (d / "needs.json").write_text(json.dumps(need, indent=1, default=str))
        found = find_recordings(self._folder(job))
        if not found:
            return StageResult(verdict="needs_human", outputs={"needs": need}, files=["needs.json"],
                               reason=f"needs human demos: {need['what']} (route human_data: {job.spec.route_reason})")
        if s["min_episodes"] is None:
            return StageResult(verdict="fail", reason="how many demos are wanted is not set: give human_demos_wanted in "
                                                      "the spec (or stage_options.teacher.min_episodes)")
        rep = I.ingest(found, d / DATASET, s["profile"], s["limits"], image_size=s["image_size"],
                       image_fit=s["image_fit"], fresh=True)
        (d / INTAKE_REPORT).write_text(json.dumps(rep, indent=1, default=str))
        why = ", ".join(f"{k} x{v}" for k, v in sorted(rep["rejected_by_check"].items(), key=lambda kv: -kv[1])) or "none"
        line = (f"{rep['ok']} good episodes on {len(rep['layouts'])} layouts from {rep['given']} recordings "
                f"({rep['seconds']:g} s of motion); {rep['not_done']} the operator marked not done; {rep['rejected']} "
                f"rejected ({why})")
        outputs = {"dataset": DATASET, "format": "roplay_episodes/1", "tables": I.TABLES, "fps": s["fps"],
                   "report": INTAKE_REPORT, **{k: rep[k] for k in ("given", "accepted", "rejected", "rejected_by_check",
                                                                    "ok", "not_done", "layouts", "frames", "seconds")}}
        files = [INTAKE_REPORT, "needs.json"] + [f"{DATASET}/meta/{f}" for f in ("info.json", "episodes.jsonl")
                                                 if (d / DATASET / "meta" / f).is_file()]
        short = []
        if rep["ok"] < s["min_episodes"]:
            short.append(f"{s['min_episodes'] - rep['ok']} more good episodes (wanted {s['min_episodes']})")
        if len(rep["layouts"]) < s["min_layouts"]:
            short.append(f"{s['min_layouts'] - len(rep['layouts'])} more layouts (wanted {s['min_layouts']})")
        if short:
            need = {**need, "still_missing": short, "rejected": INTAKE_REPORT}
            return StageResult(verdict="needs_human", reason=f"needs human demos: {' and '.join(short)}. So far: {line}",
                               outputs={**outputs, "needs": need}, files=files)
        return StageResult(verdict="pass", reason=line, outputs=outputs, files=files)


# --- student ------------------------------------------------------------------------------------------------------
def train_command(*, name: str, base_model: str, train_script: str, remote_data: str, steps: int, batch: int,
                  extra_args: Sequence[str] = ()) -> str:
    """The one line that starts the fine-tune on the training machine: the script's own usage
    (`BASE=<base> run_train_d.sh NAME DATA_DIR STEPS BATCH [extra launch_train args]`, scripts/factory/rldx_train_desktop.sh).
    Paths are quoted but a leading ~ is left for that machine's shell."""
    def q(p: str) -> str:
        return "~/" + shlex.quote(p[2:]) if p.startswith("~/") else shlex.quote(p)

    return " ".join([f"BASE={q(base_model)}", q(train_script), shlex.quote(name), q(remote_data), str(int(steps)),
                     str(int(batch)), *[shlex.quote(str(a)) for a in extra_args]])


class RldxTrainJob(Stage):
    """The student slot on the human_data route: the training set and the training job for RLDX-1.1, then (once a
    checkpoint is reported) the learned skill's manifest. It does not train."""

    name = "student"
    needs = ("teacher",)
    routes = frozenset({"human_data"})
    version = "1"
    REQUIRED = ("base_model", "train_script", "remote_data", "steps", "batch")

    def extra_inputs(self, job) -> Dict[str, Any]:
        p = job.stage_dir(self.name, create=False) / CHECKPOINT
        return {"checkpoint": p.read_text() if p.is_file() else None}

    def plan(self, job) -> Dict[str, Any]:
        """The training job from the options; raises ValueError naming what is missing or wrong."""
        o = job.options(self.name)
        missing = [k for k in self.REQUIRED if o.get(k) in (None, "")]
        if missing:
            raise ValueError(f"stage_options.student lacks {', '.join(missing)} (nothing about the training machine is "
                             f"built into the code)")
        family = str(o.get("model_family", MODEL_FAMILY))
        base = str(o["base_model"])
        if not Path(base.rstrip("/")).name.startswith(family):
            raise ValueError(f"base_model {base!r} is not a {family} checkpoint (its name must start with {family!r}; "
                             f"RLDX-1 has no runtime for the Thor)")
        name = str(o.get("name", job.spec.task_id))
        remote = str(o["remote_data"]).rstrip("/")
        script = str(o["train_script"])
        return {"name": name, "task": o.get("task"), "base_model": base, "model_family": family,
                "remote_python": str(o.get("remote_python", "python")),
                "remote_code": str(o.get("remote_code", script.rsplit("/", 1)[0] if "/" in script else ".")),
                "train_script": str(o["train_script"]), "remote_data": remote, "steps": int(o["steps"]),
                "batch": int(o["batch"]), "extra_args": [str(a) for a in o.get("extra_args") or []],
                "command": train_command(name=name, base_model=base, train_script=str(o["train_script"]),
                                         remote_data=remote, steps=int(o["steps"]), batch=int(o["batch"]),
                                         extra_args=o.get("extra_args") or [])}

    def convert(self, job, out: Path) -> Dict[str, Any]:
        """The job's episode dataset -> LeRobot v2.1 (the existing converter), whole layouts held out."""
        from roplay.factory.episodes import lerobot21 as L

        o = job.options(self.name)
        try:
            import pyarrow  # noqa: F401

            parquet = "require"
        except ImportError:
            parquet = "stage"  # (this machine cannot write parquet: the training machine finishes it, train.sh)
        held = o.get("holdout_layouts")
        seeds = L.parse_seeds(held) if isinstance(held, str) else set(int(x) for x in held or ())
        rep = L.convert(job.stage_dir("teacher", create=False) / DATASET, out, success="teacher",
                        holdout_seeds=seeds or None, holdout_frac=0.0 if seeds else float(o.get("holdout_frac", HOLDOUT_FRAC)),
                        split_seed=int(o.get("split_seed", 0)), image_size=None, parquet=parquet, overwrite=True)
        rep["parquet"] = parquet
        rep["checks"] = {p.name: L.check_dataset(p) for p in (out, out.with_name(out.name + "_heldout")) if p.is_dir()}
        return rep

    def manifest(self, job, plan: Mapping[str, Any], ckpt: Mapping[str, Any], dataset: Path):
        """The learned skill's manifest: the RLDX student's policy block from the template manifest, this job's name,
        task, dataset and checkpoint. Twin profile only, not real_ok (the gate and a person decide that)."""
        from roplay.factory import gate
        from roplay.factory.teleop.tasks import task

        o = job.options(self.name)
        tpl = gate.load_manifest(str(o.get("template", TEMPLATE)))
        t = task(str(plan["task"])) if plan.get("task") else None
        pol = tpl.policy.model_dump(mode="json", exclude_none=True)
        rate = float(job.result("teacher").outputs.get("fps", pol["rate_hz"]))
        pol.update(rate_hz=rate)
        pol.setdefault("obs", {}).update(fps=rate)
        params = {**(tpl.params or {}), **({"server": str(o["server"])} if o.get("server") else {}),
                  **({"server": str(ckpt["server"])} if ckpt.get("server") else {})}
        m = gate.student_manifest(
            plan["name"], tpl.entry, weights=str(ckpt["checkpoint"]), cameras=list(tpl.needs.cameras), rate_hz=rate,
            horizon=int(pol.pop("horizon")), execute=int(pol.pop("execute")), timeout_s=float(tpl.commands.timeout_s),
            job=job.id, summary=t.summary if t else job.spec.request, params=params, dataset=str(dataset),
            policy={k: v for k, v in pol.items() if k != "rate_hz"})
        return m.model_copy(update={"version": str(ckpt.get("version") or Path(str(ckpt["checkpoint"])).name)})

    def run(self, job) -> StageResult:
        from roplay.factory.planner.stages import write_manifest

        try:
            plan = self.plan(job)
        except ValueError as e:
            return StageResult(verdict="fail", reason=f"no training job written: {e}")
        d = job.stage_dir(self.name)
        out = d / LEROBOT / plan["name"]
        conv = self.convert(job, out)
        errors = {k: c["errors"] for k, c in conv["checks"].items() if c["errors"]}
        tr = conv["train"]
        plan.update(local_data=str(out), episodes=tr["episodes"], frames=tr["frames"], heldout_layouts=conv["heldout_seeds"],
                    heldout_episodes=(conv["heldout"] or {}).get("episodes", 0), parquet=conv["parquet"],
                    constant_dims=tr["q01_eq_q99"])
        steps_per_epoch = max(tr["frames"] / plan["batch"], 1e-9)
        plan["epochs"] = round(plan["steps"] / steps_per_epoch, 1)
        (d / TRAIN_PLAN).write_text(json.dumps({**plan, "conversion": conv}, indent=1, default=str))
        (d / TRAIN_SCRIPT).write_text(train_script(plan))
        files = [TRAIN_PLAN, TRAIN_SCRIPT]
        if errors:
            return StageResult(verdict="fail", files=files, outputs={"plan": plan},
                               reason=f"the converted dataset does not pass its check: {json.dumps(errors)[:300]}")
        if not tr["episodes"]:
            return StageResult(verdict="fail", files=files, outputs={"plan": plan},
                               reason="no episode is left to train on after the hold-out")
        made = (f"{tr['episodes']} episodes / {tr['frames']} frames to train on, {plan['heldout_episodes']} held out "
                f"(layouts {plan['heldout_layouts']}); {plan['steps']} steps at batch {plan['batch']} = {plan['epochs']:g} "
                f"passes over the data")
        cp = d / CHECKPOINT
        if not cp.is_file():
            need = {"what": f"fine-tune {plan['model_family']} on the training machine (this stage does not train)",
                    "steps": f"copy {out} (and {out.name}_heldout) to {plan['remote_data']} there, then run "
                             f"{d / TRAIN_SCRIPT} there, or just its last line",
                    "command": plan["command"],
                    "then": f"write {cp} as {{\"checkpoint\": <path on the server>, \"server\": \"tcp://host:port\", "
                            f"\"base_model\": ..., \"steps\": ..., \"final_loss\": ...}} and re-run the job"}
            (d / "needs.json").write_text(json.dumps(need, indent=1))
            return StageResult(verdict="needs_human", files=files + ["needs.json"], outputs={"plan": plan, "needs": need},
                               reason=f"needs a training run: {made}. Start it with: {plan['command']}")
        try:
            ckpt = json.loads(cp.read_text())
            if not ckpt.get("checkpoint"):
                raise ValueError("no 'checkpoint'")
            base = str(ckpt.get("base_model", plan["base_model"]))
            if not Path(base.rstrip("/")).name.startswith(plan["model_family"]):
                raise ValueError(f"trained from {base!r}, not a {plan['model_family']} base")
            m = self.manifest(job, plan, ckpt, out)
        except (ValueError, KeyError) as e:
            return StageResult(verdict="fail", files=files, reason=f"{CHECKPOINT} can't be used: {e}", outputs={"plan": plan})
        write_manifest(d / MANIFEST, m, f"Learned skill written by factory job {job.id} (teleop route). Not registered "
                                        f"until the gate passes; never real_ok without a person.")
        return StageResult(verdict="pass", files=files + [MANIFEST, CHECKPOINT],
                           reason=f"trained: {ckpt['checkpoint']} ({made})",
                           outputs={"manifest": MANIFEST, "skill": plan["name"], "task": plan["task"], "trained": True,
                                    "plan": plan, "checkpoint": ckpt})


def train_script(plan: Mapping[str, Any]) -> str:
    """train.sh: what to run on the training machine, in order (comments say what each line is for)."""
    data = plan["remote_data"]
    py, held = plan["remote_python"], f" {data}_heldout" if plan.get("heldout_episodes") else ""
    lines = ["#!/bin/bash", f"# Fine-tune {plan['model_family']} for the skill {plan['name']!r}. Written by the factory "
             "(roplay/factory/teleop/stages.py);", "# run on the training machine after copying the dataset there:",
             f"#   {plan['local_data']}  ->  {data}", "set -euo pipefail"]
    lines += [f"cd {plan['remote_code']}  # the checkout that holds scripts/factory and the modality config"]
    if plan.get("parquet") == "stage":
        lines += ["# the dataset was converted where pyarrow is missing: write its parquet files here first",
                  f"{py} scripts/factory/episodes_to_lerobot21.py --finish-parquet {data}{held}"]
    lines += [f"{py} scripts/factory/check_lerobot21.py {data}{held}", plan["command"], ""]
    return "\n".join(lines)


# --- gate ---------------------------------------------------------------------------------------------------------
def read_trials(path: Path) -> List[Dict[str, Any]]:
    """real_trials.jsonl: one line per trial on the real robot, {"layout": int, "ok": bool, "safety_stop": bool,
    "by": who judged, "note": ...}. Lines that are not such a record are refused (ValueError), not skipped."""
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        e = json.loads(line)
        if not isinstance(e.get("ok"), bool) or not isinstance(e.get("layout"), int):
            raise ValueError(f"{path.name} line {n}: needs \"layout\" (int) and \"ok\" (true / false)")
        out.append({"safety_stop": False, **e})
    return out


def judge_rate(ok: int, n: int, stops: int, *, min_n: int, min_success: float, what: str) -> Tuple[bool, str]:
    """(passed?, the numbers in words) of one measured rate against the bars."""
    from roplay.vid2sim.regress import summary

    s = summary({i: {"ok": i < ok} for i in range(n)}) if n else {"rate": 0.0, "ci95": (0.0, 1.0)}
    lo, hi = s["ci95"]
    line = (f"{what}: {ok}/{n} ({100 * s['rate']:.0f} %, 95 % CI {100 * lo:.0f}-{100 * hi:.0f} %), {stops} safety "
            f"stop{'s' * (stops != 1)}")
    if n < min_n:
        return False, f"{line}; needs at least {min_n} trials"
    if stops > MAX_STOPS:
        return False, f"{line}; allowed {MAX_STOPS}"
    if ok < min_success * n - 1e-9:
        return False, f"{line}; needs {100 * min_success:.0f} %"
    return True, line


class LearnedGate(Stage):
    """The gate of a skill learned from teleoperation (module doc; the bars are the constants above).

    1. Replay audit (always): `audit_episodes` of the training episodes are played back through the registry and its
       guard in the task's twin. Any guard refusal fails the gate: the data asks for motion the student would not be
       allowed to make. (With synthetic twin data the outcome must reproduce too; with real data the twin's scene is
       not the real one, so only refusals count.)
    2. The student in the twin, on held-out layouts, judged by the task's state check: always run and reported;
       required (>= min_cases, >= min_success, 0 stops) only with `twin_required`, because a student trained on real
       camera images is not expected to act right on rendered ones.
    3. Real trials on held-out layouts (`real_trials.jsonl` in the gate's folder, filled on a robot day): at least
       min_real_trials, >= min_success, 0 safety stops, none on a layout the student trained on. Until the file is
       there the gate waits (needs_human) and says what to run.
    """

    name = "gate"
    needs = ("teacher", "student")
    routes = frozenset({"human_data"})
    version = "1"

    def extra_inputs(self, job) -> Dict[str, Any]:
        p = job.stage_dir(self.name, create=False) / REAL_TRIALS
        return {"real_trials": p.read_text() if p.is_file() else None}

    def run(self, job) -> StageResult:
        from roplay.factory import gate
        from roplay.factory.episodes.dataset import EpisodeDataset
        from roplay.factory.planner.gate import MIN_CASES
        from roplay.factory.teleop.tasks import task

        o = job.options(self.name)
        stu = job.result("student").outputs
        d = job.stage_dir(self.name)
        try:
            t = task(str(o.get("task") or stu.get("task")))
            ref = o.get("skill") or str(job.stage_dir("student", create=False) / stu["manifest"])
            m = gate.load_manifest(str(ref))
        except Exception as e:  # noqa: BLE001
            return StageResult(verdict="fail", reason=f"nothing to gate: {type(e).__name__}: {e}")
        tds = EpisodeDataset(job.stage_dir("teacher", create=False) / DATASET)
        min_success = float(o.get("min_success", MIN_SUCCESS))
        trained = sorted({int(e["seed"]) for e in tds.episodes if e.get("ok")}
                         - set(int(x) for x in (stu.get("plan") or {}).get("heldout_layouts") or ()))
        report: Dict[str, Any] = {"skill": m.name, "skill_version": m.version, "task": t.name, "min_success": min_success}
        # 1. replay audit
        audit = replay_audit(tds, t, int(o.get("audit_episodes", AUDIT_EPISODES)), m)
        report["replay_audit"] = audit
        if audit["refusals"]:
            (d / "report.json").write_text(json.dumps(report, indent=1))
            return StageResult(verdict="fail", files=["report.json"], outputs={"replay_audit": audit},
                               reason=f"FAIL: {len(audit['refusals'])} of {audit['n']} training episodes are refused by "
                                      f"the guard when replayed, first: {audit['refusals'][0]}")
        # 2. the student in the twin
        seeds = [s for s in gate.parse_seeds(o.get("seeds", DEFAULT_SEEDS))]
        overlap = sorted(set(seeds) & set(trained))
        if overlap:
            return StageResult(verdict="fail", reason=f"FAIL: gate layouts {overlap[:5]} are layouts the student trained "
                                                      f"on; nothing was run")
        impl = gate.load_impl(m)
        try:
            obs = gate.obs_config(m, [tds.root]) if gate.episode_student(impl) is not None else None
        except gate.ObsMismatch as e:
            return StageResult(verdict="fail", reason=f"FAIL: the student's observations don't match its training data; "
                                                      f"nothing was run: {e}")
        rows = []
        for s in seeds:
            res, _, _ = gate.run_student_case(m, impl, (s, t.item), tables=I.TABLES, obs=obs, check=t.check, world=t.world)
            rows.append(res)
        with (d / "cases.jsonl").open("w") as f:
            f.writelines(json.dumps(r, default=str) + "\n" for r in rows)
        twin_ok, twin_stops = sum(r["ok"] for r in rows), sum(bool(r["safety_refusal"]) for r in rows)
        twin_pass, twin_line = judge_rate(twin_ok, len(rows), twin_stops, min_n=int(o.get("min_cases", MIN_CASES)),
                                          min_success=min_success, what=f"twin, held-out layouts {seeds[0]}-{seeds[-1]}")
        required = bool(o.get("twin_required", False))
        report["twin"] = {"ok": twin_ok, "n": len(rows), "stops": twin_stops, "required": required, "passed": twin_pass,
                          "line": twin_line, "why_not": _reasons(rows)}
        outputs = {"skill": m.name, "skill_version": m.version, "replay_audit": {k: audit[k] for k in ("n", "reproduced")},
                   "twin": {k: report["twin"][k] for k in ("ok", "n", "stops", "required", "passed")}}
        if required and not twin_pass:
            (d / "report.json").write_text(json.dumps(report, indent=1))
            return StageResult(verdict="fail", files=["report.json"], outputs=outputs,
                               reason=f"FAIL: {twin_line}. Why not: {report['twin']['why_not'] or 'n/a'}")
        # 3. real trials
        min_real = int(o.get("min_real_trials", MIN_REAL_TRIALS))
        tp = d / REAL_TRIALS
        twin_note = twin_line + ("" if required else " (reported, not required: trained on real images)")
        if not tp.is_file():
            need = {"what": f"{min_real} trials of {m.name} on the real robot, on layouts it was not trained on",
                    "each_trial_passes_when": t.real_check, "bar": f"{100 * min_success:.0f} % and no safety stop",
                    "not_these_layouts": trained, "write": str(tp),
                    "line_format": {"layout": 0, "ok": True, "safety_stop": False, "by": "who judged", "note": ""}}
            report["real"] = {"needed": need}
            (d / "report.json").write_text(json.dumps(report, indent=1))
            return StageResult(verdict="needs_human", files=["report.json"], outputs={**outputs, "needs": need},
                               reason=f"needs real trials: {need['what']}. So far: replay audit clean "
                                      f"({audit['n']} episodes); {twin_note}")
        try:
            trials = read_trials(tp)
        except ValueError as e:
            return StageResult(verdict="fail", reason=f"FAIL: {e}")
        seen = sorted({e["layout"] for e in trials} & set(trained))
        real_ok, real_stops = sum(e["ok"] for e in trials), sum(bool(e["safety_stop"]) for e in trials)
        real_pass, real_line = judge_rate(real_ok, len(trials), real_stops, min_n=min_real, min_success=min_success,
                                          what="real robot, held-out layouts")
        if seen:
            real_pass, real_line = False, f"{real_line}; trials on layouts the student trained on: {seen[:5]}"
        report["real"] = {"ok": real_ok, "n": len(trials), "stops": real_stops, "passed": real_pass, "line": real_line}
        (d / "report.json").write_text(json.dumps(report, indent=1))
        outputs["real"] = {k: report["real"][k] for k in ("ok", "n", "stops", "passed")}
        return StageResult(verdict="pass" if real_pass else "fail", files=["report.json", REAL_TRIALS], outputs=outputs,
                           reason=f"{'PASS' if real_pass else 'FAIL'}: {real_line}. {twin_note}. Replay audit clean "
                                  f"({audit['n']} episodes).")


def _reasons(rows: Sequence[Mapping[str, Any]], shown: int = 3) -> str:
    counts: Dict[str, int] = {}
    for r in rows:
        if not r["ok"]:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
    return ", ".join(f"{k} x{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:shown])


def replay_audit(tds, t, n: int, m) -> Dict[str, Any]:
    """Play up to `n` good training episodes back through the registry and its guard in the task's twin (the
    test-only replay policy at the student's own rate and chunking). Returns {"n", "refusals": [...], "reproduced":
    how many ended with the task's state check passed, "cases": [...]}."""
    from roplay.factory import gate

    from roplay.factory.gate_policies import ReplayEpisode

    picks = [i for i, e in enumerate(tds.episodes) if e.get("ok")][: max(n, 0)]
    if not picks:
        return {"n": 0, "refusals": [], "reproduced": 0, "cases": []}
    pol = m.policy.model_dump(mode="json", exclude_none=True) if m.policy is not None else {}
    rm = gate.student_manifest(
        f"{m.name}_replay", "roplay.factory.gate_policies:ReplayPolicy", weights=str(tds.root), cameras=[],
        rate_hz=tds.fps, horizon=int(pol.get("horizon", 1)), execute=int(pol.get("execute", 1)),
        timeout_s=float(m.commands.timeout_s),
        policy={k: pol[k] for k in ("max_delay_steps", "latency_s", "latency_mode", "slew_frac") if k in pol})
    obs = gate.obs_config(rm, [tds.root])
    cases, refusals, good = [], [], 0
    for i in picks:
        e = tds.episodes[i]
        res, _, _ = gate.run_student_case(rm, ReplayEpisode(rm, episode=i), (int(e["seed"]), t.item), tables=I.TABLES,
                                          obs=obs, check=t.check, world=t.world)
        cases.append({"episode": i, "layout": int(e["seed"]), "ok": res["ok"], "label": res["label"],
                      "safety_refusal": res["safety_refusal"], "monitor": res.get("monitor")})
        good += bool(res["ok"])
        if res["safety_refusal"]:
            refusals.append(f"episode {i} (layout {e['seed']}): {res['safety_refusal']}")
    return {"n": len(picks), "refusals": refusals, "reproduced": good, "cases": cases}
