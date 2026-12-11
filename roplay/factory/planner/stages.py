"""The planner route's student and register slots: no training, and the registry entry.

`PlannerSkillStage` (student slot) trains nothing. It writes the skill manifest whose implementation IS the planner
(roplay.factory.planner.skill: a scripted skill, rehearse mode), for the task the job names, and passes it to the
gate. The teacher stage's episodes stay what they are: evidence that the planner does the task on the job's
tables, and a dataset for later.

    stage_options.student: task ("pick_place": roplay.factory.planner.tasks), name (the spec's task_id),
                           torso (the teacher's), waist (false; with torso: waist-turn grips), arms (those the
                           job's kind of table uses), tries, prior,
                           stand_tries / stand_max_m (a refusal's "stand here instead": planner.stand; 0 tries: off)

`RegisterSkill` (register slot) writes that manifest, with what the gate measured, into the skill registry's folder
(roplay.skills.registry.MANIFEST_DIR, configs/skill_manifests; `stage_options.register.registry` for another
folder) as <name>.yaml, the file `SkillRegistry.load()` reads. What it records: the gate's rates per kind of table
as `twin_eval`, `real` empty and `real_ok` false. The twin's profile is the only embodiment named; nothing is ever
marked as verified on the real robot here. It refuses a name the registry would not load (one of the toolbox's own
tools, an unknown guard) and a name another job registered (`replace: true` to take it over). A registry file
removed by hand is not noticed: `job.py run <job> --stage register` writes it again.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

from roplay.factory.planner.skill import ENTRY, planner_manifest
from roplay.factory.planner.tasks import TASK_NAMES
from roplay.factory.stage import Stage, StageResult
from roplay.skills.manifest import ManifestError, SkillManifest, parse_manifest

MANIFEST = "manifest.yaml"  # the student stage's file
REGISTERED = "registered.yaml"  # the register stage's copy of what it put in the registry
DEFAULT_TASK = "pick_place"  # the planner's own unit, and what the teacher stage's episodes show


def write_manifest(path: Path, m: SkillManifest, header: str = "") -> Path:
    """A manifest as the registry reads it (YAML, unset fields left out), written whole or not at all. `header`:
    comment lines for the top of the file."""
    text = "".join(f"# {line}\n" for line in header.splitlines())
    text += yaml.safe_dump(m.model_dump(mode="json", exclude_none=True), sort_keys=False, width=110)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return path


def read_manifest(path: Path) -> SkillManifest:
    return parse_manifest(yaml.safe_load(Path(path).read_text()), str(path))


def code_commit() -> Optional[str]:
    """The repo's HEAD (the planner code a skill was made from), or None outside a git checkout."""
    import subprocess

    from roplay.skills.registry import MANIFEST_DIR

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=MANIFEST_DIR.parents[1], capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


class PlannerSkillStage(Stage):
    """The student slot on the planner route: the planner itself as the skill, nothing trained (module doc)."""

    name = "student"
    needs = ("sim_build", "teacher")
    routes = frozenset({"planner"})
    version = "1"

    def run(self, job) -> StageResult:
        from roplay.factory.tables import stance_for
        from roplay.skills.registry import SkillRegistry
        from roplay.vid2sim.regress import code_state

        o = job.options(self.name)
        sb = (job.result("sim_build").outputs if job.result("sim_build") else {}) or {}
        tr = (job.result("teacher").outputs if job.result("teacher") else {}) or {}
        task, name = str(o.get("task", DEFAULT_TASK)), str(o.get("name", job.spec.task_id))
        try:
            arms = o["arms"] if "arms" in o else stance_for(str(sb.get("tables", "demo")))[1]
            m = planner_manifest(name, task, job=job.id, torso=bool(o.get("torso", tr.get("torso", False))),
                                 waist=bool(o.get("waist", False)),
                                 arms=arms, tries=o.get("tries"), prior=bool(o.get("prior", False)),
                                 stand_tries=o.get("stand_tries"), stand_max_m=o.get("stand_max_m"),
                                 version=code_state(), commit=code_commit(),
                                 dataset=f"factory job {job.id}: {job.stage_dir('teacher', create=False).name}/"
                                         f"{tr.get('dataset', 'dataset')} (planner episodes; nothing was trained on them)")
            SkillRegistry().register(m)  # (the registry's own checks: the name, the guards)
        except (KeyError, ValueError) as e:  # (ManifestError is a ValueError)
            why = e.args[0] if isinstance(e, KeyError) and e.args else e
            return StageResult(verdict="fail", reason=f"no planner skill written: {why}. Tasks: {', '.join(TASK_NAMES)}.")
        write_manifest(job.stage_dir(self.name) / MANIFEST, m,
                       f"Planner skill written by factory job {job.id} (student slot, nothing trained). Not registered "
                       f"until the gate passes.")
        ep = (f"; the teacher stage's {tr.get('ok')}/{tr.get('episodes')} planner episodes are kept as evidence and a "
              f"dataset" if tr.get("episodes") is not None else "")
        return StageResult(
            verdict="pass", files=[MANIFEST],
            reason=f"no training: {name} is the planner itself ({ENTRY}, scripted, rehearse mode) for the task "
                   f"{task!r}{ep}",
            outputs={"manifest": MANIFEST, "skill": name, "task": task, "entry": ENTRY, "kind": m.kind,
                     "trained": False, "params": m.params, "skill_version": m.version})


class RegisterSkill(Stage):
    """The register slot: the gated manifest into the skill registry's folder, verified for the twin only."""

    name = "register"
    needs = ("student", "gate")
    routes = frozenset({"planner", "gesture"})  # (any route whose student writes a scripted manifest and whose gate
    #                                             outputs twin_eval rates: the gesture route registers through here too)
    version = "1"

    @staticmethod
    def _folder(job) -> Path:
        from roplay.skills.registry import MANIFEST_DIR

        d = job.options("register").get("registry")
        return Path(d).expanduser() if d else MANIFEST_DIR

    def run(self, job) -> StageResult:
        from roplay.skills.registry import SkillRegistry

        o = job.options(self.name)
        gate = job.result("gate").outputs
        m = read_manifest(job.stage_dir("student", create=False) / job.result("student").outputs["manifest"])
        rates = list(gate.get("twin_eval") or [])
        if not rates:
            return StageResult(verdict="fail", reason="nothing registered: the gate passed on no measured rates "
                                                      "(its outputs hold no twin_eval)")
        note = (f"twin only: gated in the twin by factory job {job.id} through the registry and its guard; never run "
                f"on the real robot, real_ok stays false until a person clears it after a robot day")
        data = m.model_dump(mode="json", exclude_none=True)
        data["verified_embodiments"] = {e: {"twin_eval": rates, "real": [], "real_ok": False, "note": note}
                                        for e in m.verified_embodiments}
        folder = self._folder(job)
        path = folder / f"{m.name}.yaml"
        try:
            m = parse_manifest(data, f"register({m.name})")
            others = SkillRegistry.load(folder)
            if m.name in others:
                owner = others.manifest(m.name).provenance.job
                if owner != job.id and not o.get("replace"):
                    return StageResult(verdict="fail", reason=(
                        f"nothing registered: {path} already holds a skill named {m.name!r}, made by {owner!r}. "
                        f"Rename this one (stage_options.student.name) or set stage_options.register.replace."))
            check = SkillRegistry([others.manifest(n) for n in others.names() if n != m.name])
            check.register(m, where=str(path))  # the registry's own checks: builtin names, guards
        except ManifestError as e:
            return StageResult(verdict="fail", reason=f"nothing registered: {e}")
        folder.mkdir(parents=True, exist_ok=True)
        header = (f"Registered by factory job {job.id} (route {job.spec.route}): {job.spec.request}\n"
                  f"Verified in the TWIN only. Not cleared for the real robot (real_ok false).\n"
                  f"Written by roplay/factory/planner/stages.py:RegisterSkill from the job's gate; re-run the job to "
                  f"change it.")
        write_manifest(path, m, header)
        write_manifest(job.stage_dir(self.name) / REGISTERED, m, header)
        loaded = SkillRegistry.load(folder)  # (what any caller will see: the folder still loads, with the skill)
        emb = sorted(m.verified_embodiments)
        line = "; ".join(f"{tb} tables {s['ok']}/{s['n']}" for tb, s in (gate.get("tables") or {}).items())
        return StageResult(
            verdict="pass", files=[REGISTERED],
            reason=f"registered {m.name} ({m.kind}, {m.entry}) in {folder}: verified on the twin of {', '.join(emb)} "
                   f"only ({line}); real_ok false",
            outputs={"registered": str(path), "name": m.name, "registry": str(folder), "skills": loaded.names(),
                     "verified_embodiments": emb, "real_ok": False, "twin_eval": rates})
