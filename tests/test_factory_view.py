"""The factory's read model (roplay/factory/view.py) and the display blocks it is made of (roplay/viz/blocks.py):
jobs and stages as the console shows them, from job folders in a tmp dir. Stub stages and small test stages
only: no sim, no training, no server."""

import json

import pytest

from roplay.factory import STAGE_ORDER, Runner, Stage, StageResult, TaskSpec, create_job
from roplay.factory import view
from roplay.viz import blocks

PNG = b"\x89PNG\r\n\x1a\n"  # enough of a picture for a file rule (matched on the name)


def spec(**kw) -> TaskSpec:
    d = {"task_id": "stack_cups", "request": "stack these cups", "items": ["paper cup"],
         "success_check": "every cup in one stack, upright", "route": "sim",
         "route_reason": "rigid cups, pick and place"}
    d.update(kw)
    return TaskSpec.model_validate(d)


class PictureEvidence(Stage):
    """Writes what a real stage might: a JSON with counts and records, a picture, a clip, a file no rule knows."""
    name = "evidence"
    needs = ("intake",)

    def run(self, job):
        d = job.stage_dir(self.name)
        (d / "evidence.json").write_text(json.dumps({
            "takes": 3, "hands": {"left": 2, "right": 5},
            "items_seen": {"cup": {"takes": 3, "names": {"white cup": 6}}, "can": {"takes": 1, "names": {"red can": 2}}},
            "actions": [{"action": "pick", "item": "cup", "count": 3}, {"action": "put", "item": "cup", "count": 3}]}))
        (d / "frames").mkdir(exist_ok=True)
        (d / "frames" / "sheet.png").write_bytes(PNG)
        (d / "clip.mp4").write_bytes(b"mp4")
        (d / "arrays.npz").write_bytes(b"npz")
        return StageResult(verdict="pass", reason="3 takes", outputs={"takes": 3, "targets": {"tub": 3}},
                           files=["evidence.json"])


class FailingSimBuild(Stage):
    name = "sim_build"
    needs = ("intake", "evidence")

    def run(self, job):
        return StageResult(verdict="fail", reason="no twin item for: sock roll")


class CrashingSimBuild(Stage):
    name = "sim_build"
    needs = ("intake", "evidence")

    def run(self, job):
        raise RuntimeError("boom in the twin")


REAL = {"evidence": PictureEvidence}


@pytest.fixture(autouse=True)
def test_stages_may_load(monkeypatch):
    """The view loads stage classes from roplay.* only; these tests' own stages live in this module."""
    monkeypatch.setattr(view, "IMPL_PREFIXES", view.IMPL_PREFIXES + (__name__ + ":",))


def kinds(stage):
    return [b["kind"] for b in stage["blocks"]]


def by_title(stage, title):
    return next(b for b in stage["blocks"] if b["title"] == title)


# --- blocks -------------------------------------------------------------------------------------------------
def test_blocks_from_json_picks_the_block_that_fits():
    out = blocks.from_json({"takes": 3, "skipped": [], "hands": {"left": 2, "right": 5},
                            "items": {"cup": {"takes": 3, "names": {"white cup": 6}}, "can": {"takes": 1}},
                            "actions": [{"action": "pick", "n": 1}, {"action": "put", "n": 2}],
                            "deep": {"a": {"b": {"c": [1, {"x": 1}]}}}}, "f.json")
    got = {b["title"]: b for b in out}
    assert got["f.json"]["kind"] == "kv" and got["f.json"]["rows"] == [["takes", 3], ["skipped", ""]]  # empties kept
    assert got["f.json · hands"] == {"kind": "bars", "title": "f.json · hands", "rows": [["left", 2], ["right", 5]]}
    items = got["f.json · items"]
    assert items["kind"] == "table" and items["columns"] == ["name", "takes", "names"]
    assert items["rows"] == [["cup", 3, "white cup 6"], ["can", 1, None]] and items["total"] == 2
    assert got["f.json · actions"]["columns"] == ["action", "n"]
    assert any(b["kind"] == "json" for b in out)  # past FACET_MAX_DEPTH: shown raw, never dropped


def test_blocks_tables_are_capped_and_say_the_total():
    rows = [{"i": i, "nested": {"ok": True, "why": "x" * (blocks.CELL_MAX_CHARS + 50)}} for i in range(blocks.TABLE_MAX_ROWS + 7)]
    t = blocks.table("t", rows)
    assert t["total"] == blocks.TABLE_MAX_ROWS + 7 and len(t["rows"]) == blocks.TABLE_MAX_ROWS
    assert t["columns"] == ["i", "nested.ok", "nested.why"]
    assert len(t["rows"][0][2]) == blocks.CELL_MAX_CHARS and t["rows"][0][2].endswith(blocks.CUT_MARK)
    assert blocks.kv("k", [("a", None), ("b", 0), ("c", [])])["rows"] == [["b", 0]]  # a hand-made kv drops empties
    assert blocks.shape("cylinder", [0.03, 0.1])["dims"] == [0.03, 0.1] and blocks.shape(None, None) is None


# --- jobs ---------------------------------------------------------------------------------------------------
def test_jobs_lists_every_state_newest_first(tmp_path):
    assert view.jobs(tmp_path / "nowhere") == {"root": str(tmp_path / "nowhere"), "exists": False, "jobs": [],
                                               "stage_order": list(STAGE_ORDER)}
    Runner(create_job(spec(), root=tmp_path, job_id="a_done")).run()
    Runner(create_job(spec(), root=tmp_path, job_id="b_failed"), stages={**REAL, "sim_build": FailingSimBuild}).run()
    Runner(create_job(spec(route="human_data"), root=tmp_path, job_id="c_human")).run()
    create_job(spec(), root=tmp_path, job_id="d_new")
    (tmp_path / "e_broken").mkdir()
    (tmp_path / "e_broken" / "spec.json").write_text("{not json")
    out = view.jobs(tmp_path)
    got = {j["job_id"]: j for j in out["jobs"]}
    assert out["exists"] and set(got) == {"a_done", "b_failed", "c_human", "d_new", "e_broken"}
    assert [got[k]["state"] for k in ("a_done", "b_failed", "c_human", "d_new")] == ["done", "failed", "needs_human_demos", "new"]
    assert got["b_failed"]["stopped_at"] == "sim_build" and "sock roll" in got["b_failed"]["reason"]
    assert got["e_broken"]["error"] and got["e_broken"]["state"] == view.UNCHECKED  # listed with its error, not hidden
    stamps = [j["updated_at"] for j in out["jobs"]]
    assert stamps == sorted(stamps, reverse=True)
    assert got["a_done"]["items"] == ["paper cup"] and got["a_done"]["running"] is False


def test_status_is_asked_with_the_implementations_the_job_ran_with(tmp_path):
    """A real stage's pass must not read as stale because the default pipeline has a stub in that slot."""
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job, stages=REAL).run()
    assert Runner(job).status()["state"] == "in_progress"  # the default (stub) pipeline: evidence reads as stale
    s = view.status(job)
    assert s["state"] == "done" and s["status_source"] == "runner"
    ev = next(r for r in s["stages"] if r["stage"] == "evidence")
    assert ev["state"] == "pass" and ev["stub"] is False and ev["impl"].endswith(":PictureEvidence")
    # an edit to the spec after the run: the Runner's own "stale", not a recorded pass
    sp = json.loads((job.dir / "spec.json").read_text())
    sp["items"] = ["mug"]
    (job.dir / "spec.json").write_text(json.dumps(sp))
    s2 = view.status(view.open_job("j", tmp_path))
    assert s2["state"] == "in_progress" and s2["stages"][0]["state"] == "stale"


def test_status_falls_back_to_the_recorded_results(tmp_path):
    """Stage classes that are gone, or named outside roplay.*: the results as recorded, state unchecked, said why."""
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job).run()
    job.log("run", impls={"evidence": "os:system"})
    s = view.status(job)
    assert s["state"] == view.UNCHECKED and s["status_source"] == "recorded" and "os:system" in s["reason"]
    assert [r["state"] for r in s["stages"]] == ["pass"] * len(STAGE_ORDER) and all(r["stub"] for r in s["stages"])
    job.log("run", impls={"evidence": "roplay.factory.gone:Nope"})
    assert view.status(job)["state"] == view.UNCHECKED


# --- one job ------------------------------------------------------------------------------------------------
def test_detail_shows_each_stage_from_what_is_in_its_folder(tmp_path):
    job = create_job(spec(stage_options={"evidence": {"min_takes": 3}}), root=tmp_path, job_id="j")
    Runner(job, stages=REAL).run()
    d = view.detail("j", tmp_path)
    assert [s["stage"] for s in d["stages"]] == list(STAGE_ORDER) and [s["index"] for s in d["stages"]] == list(range(1, 8))
    assert d["spec"]["request"] == "stack these cups" and d["log_total"] == len(d["log"]) > 0
    ev = d["stages"][1]
    assert ev["dir"] == "stages/02_evidence" and ev["verdict"] == "pass" and ev["options"] == {"min_takes": 3}
    assert ev["started_at"] and ev["inputs_hash"] and ev["outputs_hash"] and ev["duration_s"] is not None
    # pictures first, then the result's outputs, then the files' own blocks; result.json is the header, not a block
    assert kinds(ev)[:2] == ["image", "video"] and ev["has_visuals"]
    assert by_title(ev, "frames/sheet.png")["ref"] == {"type": "file", "path": "stages/02_evidence/frames/sheet.png"}
    assert by_title(ev, "outputs · targets") == {"kind": "bars", "title": "outputs · targets", "rows": [["tub", 3]], "source": "result.json"}
    assert by_title(ev, "evidence.json · items seen")["kind"] == "table"
    assert by_title(ev, "evidence.json · hands")["kind"] == "bars"
    assert not any(b.get("source") == "arrays.npz" for b in ev["blocks"])  # no rule: listed only
    assert {f["path"] for f in ev["files"]} == {"evidence.json", "frames/sheet.png", "clip.mp4", "arrays.npz", "result.json"}
    assert ev["files_total"] == 5 and all(f["ref"].startswith("stages/02_evidence/") for f in ev["files"])
    stub = d["stages"][0]
    assert stub["stub"] is True and not stub["has_visuals"] and by_title(stub, "stub_output.json")["kind"] == "kv"


def test_detail_of_failed_crashed_and_pending_stages(tmp_path):
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job, stages={**REAL, "sim_build": CrashingSimBuild}).run()
    d = view.detail("j", tmp_path)
    assert d["state"] == "failed" and d["stopped_at"] == "sim_build"
    sb, teacher = d["stages"][2], d["stages"][3]
    assert sb["state"] == "fail" and sb["reason"].startswith("crash: RuntimeError: boom")
    assert "boom in the twin" in by_title(sb, "crash trace")["text"]
    assert teacher["state"] == "pending" and teacher["blocks"] == [] and teacher["files"] == [] and teacher["verdict"] is None


def test_media_is_capped_per_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "STAGE_MAX_MEDIA", 2)
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job, stages=REAL).run()
    for i in range(3):
        (job.stage_dir("evidence") / f"more_{i}.jpg").write_bytes(PNG)
    ev = view.detail("j", tmp_path)["stages"][1]
    assert sum(k in view.MEDIA_KINDS for k in kinds(ev)) == 2
    assert "3 more images" in by_title(ev, "more pictures")["text"] and ev["files_total"] == 8


def test_a_new_file_rule_or_preview_needs_no_other_change(tmp_path, monkeypatch):
    """The mapping is the only place a new kind of stage output is taught."""
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job, stages=REAL).run()
    monkeypatch.setattr(view, "FILE_RULES", view.FILE_RULES + (view.FileRule(("*.npz",), "text"),))
    monkeypatch.setattr(view, "PREVIEWS", (view.Preview("arrays", "arrays.npz", "Arrays", f"{__name__}:build_preview"),))
    ev = view.detail("j", tmp_path)["stages"][1]
    assert by_title(ev, "arrays.npz")["kind"] == "text"
    lazy = ev["blocks"][0]
    assert lazy["kind"] == "lazy" and lazy["ref"] == {"type": "preview", "path": "evidence/arrays"}


BUILDS = []


def build_preview(job, stage_dir):
    BUILDS.append(stage_dir.name)
    return {"kind": "kv", "rows": [["bytes", (stage_dir / "arrays.npz").stat().st_size]]}


def failing_preview(job, stage_dir):
    raise RuntimeError("no renderer")


def test_preview_is_built_once_cached_beside_the_stages_and_rebuilt_when_its_file_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "PREVIEWS", (view.Preview("arrays", "arrays.npz", "Arrays", f"{__name__}:build_preview"),
                                           view.Preview("bad", "arrays.npz", "Bad", f"{__name__}:failing_preview")))
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job, stages=REAL).run()
    before = {p: p.read_bytes() for p in (job.dir / "stages").rglob("*") if p.is_file()}
    BUILDS.clear()
    b = view.preview("j", "evidence", "arrays", tmp_path)
    assert b == {"kind": "kv", "rows": [["bytes", 3]], "title": "Arrays", "source": "arrays.npz"}
    assert view.preview("j", "evidence", "arrays", tmp_path) == b and BUILDS == ["02_evidence"]  # the second: the cache
    assert (job.dir / view.PREVIEW_DIR / "evidence" / "arrays.json").is_file()
    assert {p: p.read_bytes() for p in (job.dir / "stages").rglob("*") if p.is_file()} == before  # stage files untouched
    assert Runner(job, stages=REAL).status()["state"] == "done"  # ... so nothing went stale
    (job.stage_dir("evidence") / "arrays.npz").write_bytes(b"longer")
    assert view.preview("j", "evidence", "arrays", tmp_path)["rows"] == [["bytes", 6]] and len(BUILDS) == 2
    monkeypatch.setattr(view, "PREVIEWS", (view.Preview("arrays", "arrays.npz", "Arrays", f"{__name__}:build_preview", version="2"),
                                           view.PREVIEWS[1]))
    view.preview("j", "evidence", "arrays", tmp_path)
    assert len(BUILDS) == 3  # a new builder version: the kept one is not reused
    bad = view.preview("j", "evidence", "bad", tmp_path)
    assert bad["kind"] == "text" and "no renderer" in bad["text"]
    assert not (job.dir / view.PREVIEW_DIR / "evidence" / "bad.json").exists()  # a failure is not cached
    for stage, name in (("evidence", "nope"), ("nope", "arrays"), ("intake", "arrays")):
        with pytest.raises(view.NotFound):
            view.preview("j", stage, name, tmp_path)


def test_job_file_stays_inside_the_job(tmp_path):
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job).run()
    (tmp_path / "secret.txt").write_text("x")
    assert view.job_file("j", "spec.json", tmp_path) == (job.dir / "spec.json").resolve()
    assert view.job_file("j", "stages/01_intake/result.json", tmp_path).name == "result.json"
    for rel in ("../secret.txt", "stages/../../secret.txt", "/etc/hosts", "stages", "nope.json", ""):
        with pytest.raises(view.NotFound):
            view.job_file("j", rel, tmp_path)
    for bad in ("../j", "j/../j", ".hidden", "", "nope"):
        with pytest.raises(view.NotFound):
            view.detail(bad, tmp_path)


def test_the_read_model_writes_nothing_but_the_preview_cache(tmp_path):
    job = create_job(spec(), root=tmp_path, job_id="j")
    Runner(job, stages=REAL).run()

    def snapshot():
        return {p.relative_to(tmp_path).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
                for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    view.jobs(tmp_path)
    view.detail("j", tmp_path)
    view.job_file("j", "log.jsonl", tmp_path)
    assert snapshot() == before
