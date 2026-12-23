"""The console's factory desk: start, retry and cancel skill-factory jobs (plan docs/research/console_redesign_1213.md f6,
M11; user Q40: start / retry / cancel twin and GPU jobs on the Mac or the desktop, NEVER on the Thor).

    factory_run {job, stage?}     run the job: resume to the end or its first stop (Run / Retry from the failed stage --
                                  the runner re-runs what did not pass); with `stage`, that stage only (Re-run)
    factory_cancel {job}          stop this console's run of the job (SIGTERM to its process group, SIGKILL after
                                  CANCEL_GRACE_S); the runner's lock is cleared once its process is gone
    {"t": "factory_runs", ...}    to every page: this console's runs (job, stage, since, pid) and whether runs are allowed

A run is `scripts/factory/job.py run <job> [--stage S]` -- the factory's own CLI, unchanged -- as a child of the console at
nice FACTORY_NICE, its output appended to `<job>/console_run.log`, at most FACTORY_MAX_RUNS at a time (the GPU is one).
Nothing here touches the robot: these commands are not leased and never open the gate. On the Thor every one is refused
with why (the robot's computer runs the robot: plan g5, "the console never slows the robot"); the refusal is an event
every page sees, like any other. A run that ends is a `state` event (what "factory": done / failed / stopped, with the
runner's own reason).

Update budget: one poll of the children every FACTORY_POLL_S while a run is on (no file read); the job list itself is
the page's own GET (browse.py), read again every JOBS_POLL_MS on the page.
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger("roplay.console")

SOURCE = "factory"
REPO = Path(__file__).resolve().parents[4]
JOB_CLI = REPO / "scripts" / "factory" / "job.py"
RUN_LOG = "console_run.log"  # in the job's folder: what this console's runs printed
FACTORY_NICE = 10  # the run yields to the console and everything else on this machine
FACTORY_MAX_RUNS = 1  # at a time (twin / GPU work: one GPU)
FACTORY_POLL_S = 1.0  # s between two looks at the running children
CANCEL_GRACE_S = 10.0  # s from SIGTERM to SIGKILL
RUNS_ENV = "ROPLAY_FACTORY_RUNS"  # "off": this console never starts a run (it can only ever turn runs off)
EXIT = {0: "done", 1: "failed", 2: "needs_human_demos"}  # scripts/factory/job.py CODES; anything else: not finished
THOR_WHY = ("the Thor never runs factory jobs (it runs the robot): start twin / GPU jobs from the console on the "
            "desktop or the Mac")
FIX_ELSEWHERE = {"label": "Open the console on the desktop or the Mac (scripts/console_fake.sh) and run it there"}
FIX_WAIT = {"label": "Wait for the running job, or cancel it (Factory → the job → Cancel)", "page": "factory"}
FIX_DEMOS = {"label": "Nothing to retry: the job needs human demos first (teleop recording)"}


def on_thor() -> bool:
    """This machine is a Jetson (the robot's Thor): L4T's release file, or a tegra kernel."""
    return os.path.exists("/etc/nv_tegra_release") or "tegra" in platform.release().lower()


def runs_block(env=None) -> Optional[str]:
    """Why this console may not start factory runs at all (None: it may)."""
    e = os.environ if env is None else env
    if on_thor():
        return THOR_WHY
    if e.get(RUNS_ENV, "").strip().lower() in ("off", "0", "no"):
        return f"factory runs are off on this console (${RUNS_ENV}=off)"
    return None


def lock_pid(job_dir: Path) -> Optional[int]:
    try:
        return int((job_dir / "run.lock").read_text().strip() or 0) or None
    except (OSError, ValueError):
        return None


def alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class FactoryDesk:
    def __init__(self, console: Any, root: Optional[str] = None):
        self.c = console
        self.root = root
        self.runs: Dict[str, Dict[str, Any]] = {}  # job id -> {proc, stage, since, pid, cancel_at}
        self._task: Optional[asyncio.Task] = None

    def job_dir(self, job_id: str) -> Path:
        from roplay.factory.view import open_job

        return open_job(job_id, self.root).dir

    def msg(self) -> Dict[str, Any]:
        return {"t": "factory_runs", "allowed": runs_block() is None, "why": runs_block(),
                "max": FACTORY_MAX_RUNS, "runs": [{"job": j, "stage": r["stage"], "since": r["since"], "pid": r["proc"].pid,
                                                   "cancelling": r.get("cancel_at") is not None} for j, r in self.runs.items()]}

    async def command(self, ws, m: Dict[str, Any]) -> None:
        cmd, job = m.get("cmd"), str(m.get("job") or "")
        if cmd == "factory_cancel":
            r = self.runs.get(job)
            if r is None:
                return await self.c.refuse(ws, cmd, f"this console is not running job {job!r}", fix={"label": "Nothing to cancel"},
                                           source=SOURCE)
            self.cancel(job, r)
            await self.c.send_all(self.c.note(f"FACTORY cancel {job}: SIGTERM to pid {r['proc'].pid}"))
            return await self.c.send_all(self.msg())
        # factory_run
        if (why := runs_block()) is not None:
            return await self.c.refuse(ws, cmd, why, fix=dict(FIX_ELSEWHERE), source=SOURCE)
        loop = asyncio.get_running_loop()
        try:
            d = await loop.run_in_executor(None, self.job_dir, job)
        except Exception as e:  # noqa: BLE001 -- view.NotFound and a broken folder alike: refused with why
            return await self.c.refuse(ws, cmd, f"no factory job {job!r}: {e}", fix={"label": "Pick a job in the list", "page": "factory"},
                                       source=SOURCE)
        stage = m.get("stage")
        if stage is not None and not isinstance(stage, str):
            return await self.c.refuse(ws, cmd, "a stage is a name", source=SOURCE)
        if job in self.runs:
            return await self.c.refuse(ws, cmd, f"job {job} is already running here (pid {self.runs[job]['proc'].pid})", fix=dict(FIX_WAIT),
                                       source=SOURCE)
        if alive(pid := lock_pid(d)):
            return await self.c.refuse(ws, cmd, f"job {job} is being run by pid {pid} (not this console)", fix=dict(FIX_WAIT), source=SOURCE)
        if len(self.runs) >= FACTORY_MAX_RUNS:
            return await self.c.refuse(ws, cmd, f"another factory run is going ({', '.join(self.runs)}): one at a time",
                                       fix=dict(FIX_WAIT), source=SOURCE)
        if stage is None and m.get("state") == "needs_human_demos":
            return await self.c.refuse(ws, cmd, f"job {job} needs human demos: a retry would stop at the same place",
                                       fix=dict(FIX_DEMOS), source=SOURCE)
        argv = [sys.executable, str(JOB_CLI)] + (["--root", self.root] if self.root else []) + ["run", job] + (["--stage", stage] if stage else [])
        try:
            out = open(d / RUN_LOG, "a")
            out.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} console run: {' '.join(argv[1:])}\n")
            out.flush()
            proc = subprocess.Popen(argv, cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                    preexec_fn=lambda: os.nice(FACTORY_NICE))
        except OSError as e:
            return await self.c.refuse(ws, cmd, f"the run did not start: {e}", source=SOURCE)
        out.close()  # (the child has its own copy)
        self.runs[job] = {"proc": proc, "stage": stage, "since": time.time(), "dir": d}
        await self.c.send_all(self.c.note(f"FACTORY run {job}" + (f" --stage {stage}" if stage else "") + f": pid {proc.pid}, nice {FACTORY_NICE}"))
        await self.c.emit("state", what="factory", was=None, now="running", why=f"{job}" + (f" (stage {stage})" if stage else ""))
        await self.c.send_all(self.msg())
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self.watch())

    def cancel(self, job: str, r: Dict[str, Any]) -> None:
        if r.get("cancel_at") is None:
            r["cancel_at"] = time.monotonic()
            try:
                os.killpg(r["proc"].pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

    async def watch(self) -> None:
        """Until no run is left: each child's end, a cancel's SIGKILL after the grace."""
        while self.runs:
            await asyncio.sleep(FACTORY_POLL_S)
            for job, r in list(self.runs.items()):
                rc = r["proc"].poll()
                if rc is None:
                    if r.get("cancel_at") is not None and time.monotonic() - r["cancel_at"] > CANCEL_GRACE_S:
                        try:
                            os.killpg(r["proc"].pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
                    continue
                del self.runs[job]
                if (pid := lock_pid(r["dir"])) and not alive(pid):  # a killed runner's lock: the runner's own stale rule
                    (r["dir"] / "run.lock").unlink(missing_ok=True)
                state = "stopped" if r.get("cancel_at") is not None else EXIT.get(rc, f"not finished (exit {rc})")
                why = await asyncio.get_running_loop().run_in_executor(None, self.reason, job)
                await self.c.emit("state", what="factory", was="running", now=state, why=f"{job}: {why}")
                await self.c.send_all(self.c.note(f"FACTORY {job} {state}: {why}", "info" if state == "done" else "warn"))
                await self.c.send_all(self.msg())

    def reason(self, job: str) -> str:
        """The job's own words after a run (the runner's status: where it stopped and why)."""
        try:
            from roplay.factory.view import open_job, status

            s = status(open_job(job, self.root))
            return f"{s.get('state')}" + (f", stopped at {s['stopped_at']}: {s.get('reason')}" if s.get("stopped_at") else "")
        except Exception as e:  # noqa: BLE001
            return f"(status unreadable: {type(e).__name__})"

    def close(self) -> None:
        for job, r in list(self.runs.items()):
            self.cancel(job, r)
