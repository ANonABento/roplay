"""Factory evidence (Vid2Sim take specs) and sim-build stages: the mapping and gates, then one real twin check."""
import json

import pytest

from roplay.factory import Runner, create_job
from roplay.factory.evidence import TakesEvidence, noun, read_evidence, spec_files
from roplay.factory.sim_build import TwinSimBuild, is_container, kind_of
from roplay.factory.spec import TaskSpec

KINDS = ["can", "bottle", "paper cup", "cube", "sock roll"]


def take(name, picks):
    steps = []
    for i, (item, hand) in enumerate(picks):
        steps += [{"action": "pick", "item": item, "target": "", "hand": hand, "start_s": i, "end_s": i + 0.5},
                  {"action": "place", "item": item, "target": "grey tub", "hand": hand, "start_s": i + 0.5, "end_s": i + 1}]
    return {"take": {"name": name, "success": True, "steps": steps}, "bimanual_overlap_s": 1.0,
            "picks": [{"reach_s": 0.4, "grasp_s": 0.6, "transport_s": 1.5} for _ in picks]}


def write_specs(d, n=3):
    d.mkdir()
    for i in range(n):
        (d / f"clip{i}.json").write_text(json.dumps(take(f"clip{i}", [("red can", "right"), ("white cup", "left")])))
    return d


def spec(specs, items=("can", "paper cup"), **ev):
    return TaskSpec(task_id="clear", request="clear the table into the tub", items=list(items),
                    success_check="all in the tub", route="sim", route_reason="rigid",
                    stage_options={"evidence": {"specs": str(specs), **ev}, "sim_build": {"seeds": 1}})


def test_noun_and_kind_mapping():
    assert noun("white cups") == "cup" and noun("sock_roll") == "roll" and noun("glass") == "glass"
    assert kind_of("paper cup", KINDS) == "paper cup" and kind_of("white cup", KINDS) == "paper cup"
    assert kind_of("red can", KINDS) == "can" and kind_of("sock", KINDS) == "sock roll"
    assert kind_of("marker", KINDS) is None
    assert kind_of("marker", KINDS, {"marker": "bottle"}) == "bottle"
    assert is_container("grey tub") and not is_container("shelf deck 2")


def test_read_evidence(tmp_path):
    ev = read_evidence(spec_files(write_specs(tmp_path / "s")))
    assert len(ev["takes"]) == 3 and ev["targets"] == {"grey tub": 6}
    assert ev["items_seen"]["can"]["takes"] == 3 and ev["hands"] == {"right": 3, "left": 3}
    assert ev["timing_s_median"] == {"reach": 0.4, "grasp": 0.6, "transport": 1.5}


N = [0]


def run(tmp_path, s):
    """The job run with the real evidence stage only (sim build stays a stub: no twin)."""
    N[0] += 1
    job = create_job(s, root=tmp_path / "jobs", job_id=f"j{N[0]}")
    Runner(job, {"evidence": TakesEvidence}).run()
    return job


def test_evidence_gate(tmp_path):
    d = write_specs(tmp_path / "s")
    assert run(tmp_path, spec(tmp_path / "nothing")).result("evidence").verdict == "fail"       # no specs
    r = run(tmp_path, spec(d, min_takes=5)).result("evidence")
    assert r.verdict == "fail" and "only 3 usable takes" in r.reason
    r = run(tmp_path, spec(d, items=("can", "sock roll"))).result("evidence")
    assert r.verdict == "fail" and "sock roll never seen" in r.reason
    r = run(tmp_path, spec(d, items=("can", "sock roll"), allow_unseen=["sock roll"])).result("evidence")
    assert r.verdict == "pass" and r.outputs["unseen"] == []
    r = run(tmp_path, spec(d)).result("evidence")
    assert r.verdict == "pass" and r.outputs["takes"] == 3 and r.outputs["targets"] == {"grey tub": 6}


def test_sim_build_refuses_item_without_a_twin_kind(tmp_path):
    d = write_specs(tmp_path / "s")
    job = create_job(spec(d, items=("can", "marker"), allow_unseen=["marker"]), root=tmp_path / "jobs")
    Runner(job, {"evidence": TakesEvidence, "sim_build": TwinSimBuild}).run()
    r = job.result("sim_build")
    assert r.verdict == "fail" and "no twin item for: marker" in r.reason and r.outputs["no_twin_kind"] == ["marker"]


@pytest.mark.slow
def test_sim_build_twin(tmp_path):
    pytest.importorskip("mujoco")
    job = create_job(spec(write_specs(tmp_path / "s")), root=tmp_path / "jobs")
    Runner(job, {"evidence": TakesEvidence, "sim_build": TwinSimBuild}).run()
    r = job.result("sim_build")
    assert r.verdict == "pass", r.reason
    assert r.outputs["tables"] == "demo" and r.outputs["kinds"] == ["can", "paper cup"] and r.outputs["tables_ok"] == 1
