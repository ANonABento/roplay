"""The factory's read model: every job and, per job, every stage with what it made, as the console shows it.

Read-only over the job folders (roplay/factory/job.py): it never runs, edits or deletes a job. The one thing it
writes is a preview cache, `<job>/preview/`, beside `stages/` and never inside it (the runner hashes a stage's
files; a preview must not change what a stage made).

    from roplay.factory import view
    view.jobs(root)                          # {"root", "exists", "jobs": [summary, ...]}, newest first
    view.detail("clear_table_...", root)     # the job: spec, state, and per stage its result, files and blocks
    view.job_file("clear_table_...", "stages/03_sim_build/scene.json", root)   # a file of the job, checked
    view.preview("clear_table_...", "sim_build", "twin_tables", root)          # a block built on request, cached

State and reasons are the Runner's own (`Runner.status()`), asked with the implementations the job was last run
with (its log's last "run" event): asked with the default stub pipeline, every real stage would read as stale.
When those implementations cannot be loaded here, the recorded results are shown as they are and the job's
state is "unchecked", with the reason.

What a stage shows is found, not listed per stage: FILE_RULES maps file patterns to a block kind
(roplay/viz/blocks.py), the result's `outputs` go through the general JSON rule, and PREVIEWS offers a built
picture for a file that has none (a twin table seen from above for sim_build's scene.json). A new stage, or a
stage that starts writing images or videos, shows up without a change here.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from roplay.factory.job import LOG, RESULT, Job, data_root, list_jobs
from roplay.factory.stage import STAGE_ORDER, StageResult
from roplay.viz import blocks
from roplay.viz.blocks import Block

JOB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*$")   # a job folder's name: no path parts
PREVIEW_DIR = "preview"                        # <job>/preview/<stage>/<name>.json: this module's cache
LOCK = "run.lock"                              # the runner's lock file (runner._Lock): present while a run is on
IMPL_PREFIXES: Tuple[str, ...] = ("roplay.",)  # stage classes are loaded only from these packages (a log names them)
UNCHECKED = "unchecked"                        # the job's state when the Runner could not be asked
LOG_TAIL = 200                                 # log events sent with a job (the newest)
TRACE_EVENT = "stage_error"                    # the runner's log event that carries a crash's trace
RUN_EVENT = "run"                              # ... and the one that records which implementations ran
DURATION_DECIMALS = 3                          # as the runner rounds a stage's duration_s

JSON_MAX_BYTES = 2 << 20                       # a larger .json / .jsonl is listed, not parsed for blocks
TEXT_MAX_CHARS = 4000
STAGE_MAX_FILES = 300                          # files listed per stage (the count is always exact)
STAGE_MAX_MEDIA = 24                           # images + videos shown per stage; the rest stay in the file list


@dataclass(frozen=True)
class FileRule:
    """Files matching any of `patterns` (on the file's name) are shown as `kind`."""
    patterns: Tuple[str, ...]
    kind: str  # image | video | table | facets | text


# First match wins; the order is also the order shown (pictures first). No rule: the file is only listed.
FILE_RULES: Tuple[FileRule, ...] = (
    FileRule(("*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif"), "image"),
    FileRule(("*.mp4", "*.webm", "*.mov"), "video"),
    FileRule(("*.jsonl",), "table"),
    FileRule(("*.json",), "facets"),
    FileRule(("*.txt", "*.md", "*.log"), "text"),
)
MEDIA_KINDS = ("image", "video")
HIDDEN: Tuple[str, ...] = (RESULT, "*.tmp")    # never a block: the result is the stage's own header


@dataclass(frozen=True)
class Preview:
    """A block built on request for a stage that holds `stage_file` (its path inside the stage folder; any
    stage: matched on the file, not the stage's name). `build`: "module:function"(job, stage_dir) -> Block,
    imported on first use. `version`: bump when the builder draws something else (kept previews are rebuilt)."""
    name: str
    stage_file: str
    title: str
    build: str
    version: str = "1"


PREVIEWS: Tuple[Preview, ...] = (
    Preview("twin_tables", "scene.json", "The twin's tables for the checked seeds, from above",
            "roplay.factory.previews:twin_tables"),
    Preview("episodes", "dataset/meta/episodes.jsonl", "The episodes over time: phases and grippers",
            "roplay.factory.previews:episodes", version="2"),
)


class NotFound(LookupError):
    """No such job / file / preview (the server's 404)."""


# --- jobs ---------------------------------------------------------------------------------------------------
def open_job(job_id: str, root: Optional[str | Path] = None) -> Job:
    if not JOB_ID.match(job_id or ""):
        raise NotFound(f"not a job id: {job_id!r}")
    try:
        return Job(data_root(root) / job_id)
    except FileNotFoundError as e:
        raise NotFound(str(e)) from None


def _last_impls(job: Job, log: List[Dict[str, Any]]) -> Dict[str, str]:
    """slot -> "module:Class" the job was last run with (its results' own, for a log without a run event)."""
    for e in reversed(log):
        if e.get("event") == RUN_EVENT and isinstance(e.get("impls"), dict):
            return {str(k): str(v) for k, v in e["impls"].items()}
    return {n: r.impl for n in STAGE_ORDER if (r := job.result(n)) is not None and r.impl}


def _recorded_status(job: Job, why: str) -> Dict[str, Any]:
    """The results as recorded, not checked against today's inputs (the Runner could not be built)."""
    rows = []
    for n in STAGE_ORDER:
        r = job.result(n)
        rows.append({"stage": n, "state": r.verdict if r else "pending", "reason": r.reason if r else "",
                     "stub": bool(r and r.stub), "impl": r.impl if r else "", "finished_at": r.finished_at if r else "",
                     "duration_s": r.duration_s if r else None})
    sp = job.spec
    return {"job_id": job.id, "dir": str(job.dir), "task_id": sp.task_id, "request": sp.request, "route": sp.route,
            "route_reason": sp.route_reason, "state": UNCHECKED, "stopped_at": None, "reason": why, "needs": None,
            "stubs": [r["stage"] for r in rows if r["stub"]], "stages": rows, "status_source": "recorded"}


def status(job: Job, log: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Runner.status() with the job's own implementations, plus when it was made, last touched, and whether a
    run holds its lock now."""
    from roplay.factory.runner import Runner

    log = job.read_log() if log is None else log
    impls = _last_impls(job, log)
    try:
        foreign = sorted(v for v in impls.values() if not v.startswith(IMPL_PREFIXES))
        if foreign:
            raise ImportError(f"stage classes outside {', '.join(IMPL_PREFIXES)} are not loaded here: {', '.join(foreign)}")
        s = Runner(job, stages=impls).status()
        s["status_source"] = "runner"
    except Exception as e:  # noqa: BLE001 -- a stage class that is gone or will not import must not hide the job
        s = _recorded_status(job, f"recorded results, not checked against today's inputs ({type(e).__name__}: {e})")
    times = [e["t"] for e in log if isinstance(e.get("t"), str)]
    s.update(created_at=times[0] if times else "", updated_at=times[-1] if times else "",
             running=(job.dir / LOCK).exists(), items=list(job.spec.items),
             duration_s=round(sum(r["duration_s"] or 0.0 for r in s["stages"]), DURATION_DECIMALS))
    return s


def jobs(root: Optional[str | Path] = None) -> Dict[str, Any]:
    """Every job under the root, newest first. A folder whose spec does not load is listed with its error."""
    base = data_root(root)
    out: List[Dict[str, Any]] = []
    for p in list_jobs(base):
        try:
            out.append(status(Job(p)))
        except Exception as e:  # noqa: BLE001 -- one broken folder must not hide the others
            out.append({"job_id": p.name, "dir": str(p), "state": UNCHECKED, "reason": f"{type(e).__name__}: {e}",
                        "stages": [], "stubs": [], "updated_at": "", "created_at": "", "error": True})
    out.sort(key=lambda j: j.get("updated_at") or "", reverse=True)
    return {"root": str(base), "exists": base.is_dir(), "jobs": out, "stage_order": list(STAGE_ORDER)}


# --- one job ------------------------------------------------------------------------------------------------
def _rule(name: str) -> Optional[FileRule]:
    if any(fnmatch.fnmatch(name, h) for h in HIDDEN):
        return None
    return next((r for r in FILE_RULES if any(fnmatch.fnmatch(name.lower(), p) for p in r.patterns)), None)


def _file_blocks(job: Job, stage_dir: Path, p: Path, kind: str) -> List[Block]:
    rel = p.relative_to(stage_dir).as_posix()
    if kind in MEDIA_KINDS:
        return [blocks.file_ref(kind, rel, "file", p.relative_to(job.dir).as_posix(), source=rel)]
    if p.stat().st_size > JSON_MAX_BYTES and kind != "text":
        return [blocks.text(rel, f"{p.stat().st_size} bytes: larger than the {JSON_MAX_BYTES} shown here", source=rel)]
    try:
        if kind == "table":
            from roplay.factory.episodes.dataset import _read_jsonl  # the factory's JSONL reader (torn lines skipped)

            return [blocks.table(rel, [r for r in _read_jsonl(p) if isinstance(r, dict)], source=rel)]
        if kind == "facets":
            return blocks.from_json(json.loads(p.read_text()), rel, source=rel)
        with p.open(errors="replace") as f:
            return [blocks.text(rel, f.read(TEXT_MAX_CHARS), source=rel)]
    except (OSError, ValueError) as e:
        return [blocks.text(rel, f"could not be read: {type(e).__name__}: {e}", source=rel)]


def stage_view(job: Job, name: str, log: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What a stage made: its recorded result, its files, and the blocks that show them."""
    d = job.stage_dir(name, create=False)
    r: Optional[StageResult] = job.result(name)
    out: Dict[str, Any] = {"dir": d.relative_to(job.dir).as_posix(), "verdict": r.verdict if r else None,
                           "started_at": r.started_at if r else "", "inputs_hash": r.inputs_hash if r else "",
                           "outputs_hash": r.outputs_hash if r else "", "options": job.options(name),
                           "files": [], "files_total": 0, "blocks": []}
    shown: List[Block] = []
    if r is not None and r.outputs:
        shown += blocks.from_json(r.outputs, "outputs", source=RESULT)
    trace = next((e for e in reversed(log) if e.get("event") == TRACE_EVENT and e.get("stage") == name), None)
    if trace and r is not None and r.verdict == "fail" and trace.get("t", "") >= r.started_at:
        shown.append(blocks.text("crash trace", str(trace.get("trace") or trace.get("error") or ""), source=LOG))
    if d.is_dir():
        files = sorted(p for p in d.rglob("*") if p.is_file())
        out["files_total"] = len(files)
        out["files"] = [{"path": p.relative_to(d).as_posix(), "ref": p.relative_to(job.dir).as_posix(),
                         "bytes": p.stat().st_size} for p in files[:STAGE_MAX_FILES]]
        previews = [blocks.file_ref("lazy", pv.title, "preview", f"{name}/{pv.name}", source=pv.stage_file)
                    for pv in PREVIEWS if (d / pv.stage_file).is_file()]
        by_rule: Dict[str, List[Path]] = {}
        for p in files:
            rule = _rule(p.name)
            if rule is not None:
                by_rule.setdefault(rule.kind, []).append(p)
        media = [p for k in MEDIA_KINDS for p in by_rule.get(k, [])]
        made: List[Block] = []
        for rule in FILE_RULES:
            for p in by_rule.get(rule.kind, []):
                if rule.kind in MEDIA_KINDS and media.index(p) >= STAGE_MAX_MEDIA:
                    continue
                made += _file_blocks(job, d, p, rule.kind)
        if len(media) > STAGE_MAX_MEDIA:
            made.append(blocks.text("more pictures", f"{len(media) - STAGE_MAX_MEDIA} more images / videos are in "
                                                     "the file list", source=out["dir"]))
        media_blocks = [b for b in made if b["kind"] in MEDIA_KINDS]
        shown = previews + media_blocks + shown + [b for b in made if b["kind"] not in MEDIA_KINDS]
    out["blocks"] = shown
    out["has_visuals"] = any(b["kind"] in MEDIA_KINDS + ("lazy",) for b in shown)
    return out


def detail(job_id: str, root: Optional[str | Path] = None) -> Dict[str, Any]:
    job = open_job(job_id, root)
    log = job.read_log()
    s = status(job, log)
    for i, row in enumerate(s["stages"]):
        row["index"] = i + 1
        row.update(stage_view(job, row["stage"], log))
    s["spec"] = job.spec.model_dump()
    s["log"] = log[-LOG_TAIL:]
    s["log_total"] = len(log)
    s["log_file"] = LOG
    return s


def job_file(job_id: str, rel: str, root: Optional[str | Path] = None) -> Path:
    """A file inside the job's folder (its spec, log, stage files; never anything outside it)."""
    job = open_job(job_id, root)
    base = job.dir.resolve()
    p = (base / rel).resolve()
    if base not in p.parents or not p.is_file():
        raise NotFound(f"no file {rel!r} in job {job_id}")
    return p


# --- previews -----------------------------------------------------------------------------------------------
def preview(job_id: str, stage: str, name: str, root: Optional[str | Path] = None) -> Block:
    """The preview block `name` of `stage`: built once per version of the file it is made from (and of its
    builder), kept in <job>/preview/. A build that fails comes back as a text block saying why (not cached)."""
    from roplay.models.registry import resolve_target

    job = open_job(job_id, root)
    pv = next((p for p in PREVIEWS if p.name == name), None)
    if pv is None or stage not in STAGE_ORDER:
        raise NotFound(f"no preview {stage}/{name}")
    d = job.stage_dir(stage, create=False)
    src = d / pv.stage_file
    if not src.is_file():
        raise NotFound(f"{stage} has no {pv.stage_file}")
    st = src.stat()
    stamp = [st.st_mtime_ns, st.st_size, pv.version]
    cache = job.dir / PREVIEW_DIR / stage / f"{name}.json"
    try:
        kept = json.loads(cache.read_text())
        if kept.get("source") == stamp:
            return kept["block"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        block = resolve_target(pv.build)(job, d)
    except Exception as e:  # noqa: BLE001 -- the page says why there is no picture
        return blocks.text(pv.title, f"preview not built: {type(e).__name__}: {e}", source=pv.stage_file)
    block = {**block, "title": block.get("title") or pv.title, "source": pv.stage_file}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"source": stamp, "block": block}))
    tmp.replace(cache)
    return block


__all__ = ["FILE_RULES", "PREVIEWS", "FileRule", "Preview", "NotFound", "jobs", "detail", "status",
           "stage_view", "job_file", "preview", "open_job"]
