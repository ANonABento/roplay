"""scripts/quick_test.py: changed files -> the related tests (no pytest run here)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("quick_test", ROOT / "scripts" / "quick_test.py")
qt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qt)


def test_a_module_maps_to_its_tests_and_their_importers():
    rel = qt.related(["roplay/runtime/g2/voice/warm.py"])
    assert "tests/test_warm.py" in rel
    assert "tests/test_console_server.py" in rel  # the console imports warm
    assert "tests/test_rally_physics.py" not in rel


def test_a_test_file_a_script_and_a_shell_file():
    assert qt.related(["tests/test_warm.py"]) == {"tests/test_warm.py": ["changed"]}
    assert "tests/test_session_log.py" in qt.related(["roplay/runtime/g2/voice/session_log.sh"])
    assert "tests/test_quick_test.py" in qt.related(["scripts/quick_test.py"])


def test_smoke_set_and_durations_are_well_formed():
    smoke = qt.smoke()
    assert smoke and all(s.startswith("tests/test_") for s in smoke)
    for s in smoke:
        assert (ROOT / s.split("::")[0]).exists(), s
    d = json.loads((ROOT / "tests" / "durations.json").read_text())
    assert d["n"] > 100 and all(k.startswith("tests/") for k in d["tests"])
    big = [k for k in smoke if d["tests"].get(k, 0) > 30]
    assert not big, f"smoke tests must be quick: {big}"


def test_base_uses_merge_base_and_ignores_worktree_files(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Quick Test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", "-c", "core.hooksPath=", *args], cwd=tmp_path,
            text=True, stderr=subprocess.PIPE,
        ).strip()

    git("init", "-q", "-b", "base")
    (tmp_path / "tracked.py").write_text("initial\n")
    git("add", ".")
    git("commit", "-qm", "common")
    git("branch", "topic")
    (tmp_path / "only_on_base.py").touch()
    git("add", ".")
    git("commit", "-qm", "target advanced")
    git("checkout", "-q", "topic")
    (tmp_path / "committed change.py").touch()
    git("add", ".")
    git("commit", "-qm", "topic change")
    (tmp_path / "tracked.py").write_text("local edit\n")
    git("add", "tracked.py")
    (tmp_path / "untracked.py").touch()

    monkeypatch.setattr(qt, "REPO", tmp_path)
    assert qt.committed_files("base") == ["committed change.py"]


def test_base_cannot_be_combined_with_file_arguments(capsys):
    with pytest.raises(SystemExit, match="2"):
        qt.main(["--base", "HEAD", "roplay/shared.py", "--list"])
    assert "--base cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("flags, include_related, include_slow", [
    ([], False, False),
    (["--all"], True, False),
    (["--pre-deploy"], True, True),
])
def test_wide_changes_keep_all_related_tests_in_predeploy(
    tmp_path, monkeypatch, capsys, flags, include_related, include_slow
):
    related = "tests/test_related.py"
    smoke = "tests/test_smoke.py"
    (tmp_path / "test_related.py").touch()
    monkeypatch.setattr(qt, "TESTS", tmp_path)
    monkeypatch.setattr(qt, "related", lambda files: {related: ["imports shared"]})
    monkeypatch.setattr(qt, "smoke", lambda: [smoke])

    assert qt.main([*flags, "--list", "roplay/shared.py"]) == 0

    printed_command = capsys.readouterr().out.splitlines()[-1]
    pytest_args = printed_command.split(" -m pytest ", 1)[1].split()
    assert smoke in pytest_args
    assert (related in pytest_args) == include_related
    assert ("-m" not in pytest_args) == include_slow
