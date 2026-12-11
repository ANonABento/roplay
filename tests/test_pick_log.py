import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from roplay.runtime.g2 import pick_log


def test_same_second_pick_logs_keep_distinct_records_and_sidecars(tmp_path, monkeypatch):
    monkeypatch.setattr(pick_log, "time", SimpleNamespace(strftime=lambda _: "20261210_120000"))
    first = {"item": "can", "rehearsal": {"traj": {"t": [0.0]}}}
    second = {"item": "can", "real": {"traj": {"t": [1.0]}}}

    assert pick_log.write_pick_log(tmp_path, first).name == "20261210_120000_can.json"
    assert pick_log.write_pick_log(tmp_path, second).name == "20261210_120000_can_2.json"
    assert json.loads((tmp_path / first["traj_file"]).read_text()) == {"item": "can", "rehearsal": {"t": [0.0]}}
    assert json.loads((tmp_path / second["traj_file"]).read_text()) == {"item": "can", "real": {"t": [1.0]}}


def test_failed_publish_can_retry_with_the_original_replay_data(tmp_path, monkeypatch):
    log = {"item": "can", "rehearsal": {"traj": {"t": [0.0]}, "keepout": {"boxes": []}}}

    def refuse_replace(self, target):
        raise OSError("publish failed")

    with monkeypatch.context() as change:
        change.setattr(Path, "replace", refuse_replace)
        with pytest.raises(OSError, match="publish failed"):
            pick_log.write_pick_log(tmp_path, log)

    assert "log_file" not in log and "traj" in log["rehearsal"] and "keepout" in log["rehearsal"]
    assert not list(tmp_path.glob("*.tmp"))
    path = pick_log.write_pick_log(tmp_path, log)
    assert json.loads(path.read_text()) == log
    assert (tmp_path / log["traj_file"]).is_file()
    assert (tmp_path / log["gate_file"]).is_file()
