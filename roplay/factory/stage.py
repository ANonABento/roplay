"""The Stage interface: one gated step of a factory job.

A stage reads the spec and the outputs of the earlier stages it names in `needs`, writes its files
into its own folder (`job.stage_dir(name)`), and returns a `StageResult`: small JSON outputs, the
files it made, a gate verdict and a plain-words reason. The runner fills in the bookkeeping (input
hash, output hash, times) and stops the job at the first verdict that is not "pass".

    class SimBuild(Stage):
        name = "sim_build"
        needs = ("intake", "evidence")
        version = "1"            # bump when a code change should re-run finished jobs

        def run(self, job):
            ev = job.result("evidence").outputs
            ...                  # write scene.xml into job.stage_dir(self.name)
            if not looks_right:
                return StageResult(verdict="fail", reason="twin table 4 cm off the real look")
            return StageResult(verdict="pass", reason="scene built, within 1 cm of the look",
                               outputs={"scene": "scene.xml"}, files=["scene.xml"])
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, FrozenSet, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from roplay.factory.spec import ROUTES

# pass: the gate passed, go on. fail: the gate failed, the job stops with the reason.
# needs_human: the job waits for people (human demos, a safety review) and says what is needed.
Verdict = Literal["pass", "fail", "needs_human"]

# the stage slots, in order (docs/handoffs/skill_factory.md "Target shape")
STAGE_ORDER: Tuple[str, ...] = ("intake", "evidence", "sim_build", "teacher", "student", "gate", "register")


class StageResult(BaseModel):
    verdict: Verdict
    reason: str  # plain words: why it passed / failed / what is needed
    outputs: Dict[str, Any] = Field(default_factory=dict)  # small JSON outputs later stages read
    files: List[str] = Field(default_factory=list)  # files made, relative to the stage folder (hashed)
    # filled in by the runner
    stage: str = ""
    impl: str = ""  # "module:Class" that ran
    stub: bool = False
    inputs_hash: str = ""
    outputs_hash: str = ""
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0


class Stage:
    """Subclass, set the class attributes, implement `run`."""

    name: ClassVar[str] = ""  # the slot it fills (one of STAGE_ORDER)
    needs: ClassVar[Tuple[str, ...]] = ()  # earlier stages whose results it reads (their outputs hash is an input)
    routes: ClassVar[FrozenSet[str]] = frozenset(ROUTES)  # routes it may run on (default: every route)
    version: ClassVar[str] = "0"  # part of the input hash: bump to re-run jobs after a behaviour change
    stub: ClassVar[bool] = False  # a placeholder that does no real work (shown in the status)

    def extra_inputs(self, job) -> Dict[str, Any]:
        """Anything else the result depends on (files outside the job, a dataset version, a demo
        folder's listing ...): JSON-able, hashed into the inputs. Default: nothing."""
        return {}

    def run(self, job) -> StageResult:  # pragma: no cover - interface
        raise NotImplementedError

    @classmethod
    def impl(cls) -> str:
        return f"{cls.__module__}:{cls.__qualname__}"

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}{' (stub)' if self.stub else ''}>"


def check_stage(st: Stage, before: Optional[List[str]] = None) -> None:
    """A stage fits its slot: a known name, needs only stages before it."""
    if st.name not in STAGE_ORDER:
        raise ValueError(f"{type(st).__name__}: name {st.name!r} is not a stage slot {STAGE_ORDER}")
    earlier = STAGE_ORDER[:STAGE_ORDER.index(st.name)] if before is None else before
    bad = [n for n in st.needs if n not in earlier]
    if bad:
        raise ValueError(f"{type(st).__name__} ({st.name}) needs {bad}, which do not come before it")
