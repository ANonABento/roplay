"""The skill factory (Track E): a job moves through gated stages; each stage writes its outputs and a
pass/fail to the job folder, and a failed gate stops the job with a reason.

    spec.py    TaskSpec: the request in words, items, success check, route (sim | human_data | planner) + reason
    job.py     the job folder (spec, one folder per stage, append-only log.jsonl) and the data root
    stage.py   the Stage interface, StageResult, the slot order
    runner.py  Runner: resumable, stops at the first gate that is not a pass, one stage on request
    stubs.py   STUB stages for every slot (no real work), and the human_data route's teacher slot
    planner/   the planner route: the planner itself registered as the skill, gated in the twin, nothing trained
    teleop/    the human_data route: teleop recordings checked into a dataset, the RLDX-1.1 training job, the gate

docs/research/skill_factory_runner.md: the layout, the interface, how to add a real stage.
"""

from roplay.factory.job import Job, create_job, data_root, list_jobs, open_job
from roplay.factory.runner import PIPELINES, FactoryError, Runner
from roplay.factory.spec import TaskSpec, load_spec
from roplay.factory.stage import STAGE_ORDER, Stage, StageResult

__all__ = ["Job", "create_job", "data_root", "list_jobs", "open_job", "PIPELINES", "FactoryError", "Runner",
           "TaskSpec", "load_spec", "STAGE_ORDER", "Stage", "StageResult"]
