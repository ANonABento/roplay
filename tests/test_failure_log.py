"""The brain's failure log (roplay.orchestrator.next.failure_log): one line per failed / refused receipt, never
an exception into the brain, composable with the hook already there, off by a setting; and its report."""

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

from roplay.orchestrator.next import failure_log as F
from roplay.orchestrator.next.receipts import FAILURE_SCHEMA, repeated
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.skills import load_library
from roplay.storage.schemas import Receipt

from tests.test_tools import PLACES, FakeSkills

G2 = "agibot_g2_omnipicker"
MISS = Receipt(tool="pick", args={"item": "can_0"}, status="failed", stage="close", say="Missed at close.", t_end=4.5)
REPORT = Path(__file__).resolve().parents[1] / "scripts" / "factory" / "failure_report.py"


def _robot(sees_truth):
    return SimpleNamespace(profile=SimpleNamespace(embodiment_id=G2), sees_truth=sees_truth)


def _world():
    return SimpleNamespace(objects={"can_0": SimpleNamespace(label="can")})


def test_only_failed_and_refused_receipts_are_written_with_who_ran_them(tmp_path):
    fl = F.FailureLog(tmp_path / "deep" / "log.jsonl", embodiment=G2, backend="twin", world=_world())
    for r in (Receipt(tool="pick", status="done", say="Holding can_0."), MISS,
              Receipt(tool="pick", status="stopped", say="Held still."),  # a person's stop is no failure
              Receipt(tool="go_to", args={"place": "moon"}, status="refused", say="No place 'moon'.")):
        fl(r)
    rows = F.read([fl.path])
    assert [(r["tool"], r["status"]) for r in rows] == [("pick", "failed"), ("go_to", "refused")] and fl.written == 2
    miss = rows[0]
    assert miss["schema"] == FAILURE_SCHEMA and miss["item"] == "can" and miss["stage"] == "close" and miss["t"] == 4.5
    assert miss["embodiment"] == G2 and miss["backend"] == "twin" and abs(miss["wall"] - time.time()) < 60
    assert rows[1]["item"] is None  # no item named: none guessed


def test_twin_real_and_stub_runs_are_told_apart():
    assert F.describe(SimpleNamespace(r=_robot(True))) == {"embodiment": G2, "backend": "twin"}
    assert F.describe(SimpleNamespace(r=_robot(False))) == {"embodiment": G2, "backend": "real"}
    assert F.describe(FakeSkills()) == {"embodiment": "", "backend": "stub"}  # skills with no robot behind them


def test_a_write_that_fails_never_reaches_the_brain_and_is_logged_once(tmp_path, caplog):
    (tmp_path / "file").write_text("")
    fl = F.FailureLog(tmp_path / "file" / "log.jsonl")  # its folder can't be made: a file is in the way
    with caplog.at_level("WARNING", logger="roplay.failure_log"):
        fl(MISS)
        fl(MISS)
    assert fl.written == 0 and len([r for r in caplog.records if "not written" in r.message]) == 1
    fl(SimpleNamespace(status="failed"))  # not even a receipt: still no exception


def test_chain_keeps_the_hook_that_was_there_and_one_raising_stops_nothing(tmp_path):
    seen = []

    def face(r):
        seen.append(r.status)
        raise RuntimeError("the face fell off")

    fl = F.FailureLog(tmp_path / "log.jsonl")
    both = F.chain(None, face, fl)
    both(MISS)
    assert seen == ["failed"] and fl.written == 1
    assert F.chain(None, None) is None and F.chain(fl) is fl


def test_attach_on_a_real_toolbox_logs_its_refusals_and_the_switch_turns_it_off(tmp_path, monkeypatch):
    monkeypatch.setenv(F.SWITCH, "1")
    monkeypatch.setenv("ROPLAY_FACTORY_ROOT", str(tmp_path / "factory"))
    got = []
    tb = ToolBox(WorldState(PLACES, load_all()["rookie"], load_library()), FakeSkills(), on_receipt=got.append)
    fl = F.attach(tb)
    assert fl.path == tmp_path / "factory" / "failures" / "brain.jsonl" == F.log_path() and fl.backend == "stub"
    assert tb.call("go_to", {"place": "counter"}).ok and tb.call("go_to", {"place": "moon"}).status == "refused"
    assert len(got) == 2  # the hook that was there still gets every receipt
    rows = F.read()
    assert [(r["tool"], r["args"], r["status"]) for r in rows] == [("go_to", {"place": "moon"}, "refused")]

    monkeypatch.setenv(F.SWITCH, "0")
    tb2 = ToolBox(WorldState(PLACES, load_all()["rookie"], load_library()), FakeSkills())
    assert F.attach(tb2) is None and tb2.on_receipt is None
    tb2.call("go_to", {"place": "moon"})
    assert len(F.read()) == 1


def test_a_torn_or_foreign_line_is_skipped_and_a_missing_log_is_no_rows(tmp_path):
    fl = F.FailureLog(tmp_path / "log.jsonl")
    fl(MISS)
    with open(fl.path, "a") as f:
        f.write('{"schema": "other/1"}\n{"schema": "brain.failure/1", "tool": "pi')
    assert len(F.read([fl.path, tmp_path / "none.jsonl"])) == 1


def test_cost_a_failure_is_under_a_millisecond_and_anything_else_is_free(tmp_path):
    """The stated cost (the module's docstring): generous bounds, so a busy test machine does not flake."""
    fl = F.FailureLog(tmp_path / "log.jsonl", embodiment=G2, backend="twin", world=_world())
    ok = Receipt(tool="pick", status="done", say="Holding can_0.")
    n = 300
    t0 = time.perf_counter()
    for _ in range(n):
        fl(MISS)
    per_failure = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(n):
        fl(ok)
    per_ok = (time.perf_counter() - t0) / n
    print(f"failure row {per_failure * 1e6:.0f} us, other receipt {per_ok * 1e6:.2f} us")
    assert per_failure < 1e-3 and per_ok < 2e-5 and fl.written == n


def test_report_lists_the_repeated_kinds_with_where_they_were_seen(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("failure_report", REPORT)
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    twin = F.FailureLog(tmp_path / "a.jsonl", embodiment=G2, backend="twin", world=_world())
    real = F.FailureLog(tmp_path / "b.jsonl", embodiment=G2, backend="real", world=_world())
    for fl in (twin, twin, real):
        fl(MISS)
    twin(Receipt(tool="go_to", args={"place": "moon"}, status="refused", say="No place 'moon'."))
    rows = F.read([twin.path, real.path])
    assert repeated(rows, 3) == [(("pick", "close", "can", None), 3)]
    assert rep.main([str(twin.path), str(real.path), "--json"]) == 0
    (kind,) = json.loads(capsys.readouterr().out)
    assert kind["n"] == 3 and kind["backends"] == {"twin": 2, "real": 1} and kind["embodiments"] == [G2]
    assert rep.main([str(twin.path), str(real.path), "--backend", "real", "--at-least", "1"]) == 0
    assert "pick | stage close | item can" in capsys.readouterr().out
    assert rep.main([str(tmp_path / "none.jsonl")]) == 2
