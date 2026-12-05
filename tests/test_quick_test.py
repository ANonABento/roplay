"""scripts/quick_test.py: changed files -> the related tests (no pytest run here)."""

import importlib.util
import json
from pathlib import Path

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
