"""The lint gate as a test (scripts/lint.py): ruff check clean, no ratchet count above tests/lint_baseline.json."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_lint_gate():
    if not (shutil.which("ruff", path=str(Path(sys.executable).parent)) or shutil.which("ruff")):
        pytest.skip("ruff not installed (pip install -e '.[dev]')")
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "lint.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]


def test_package_boundaries_get_no_worse():
    """No new roplay package-to-package import, and roplay never imports scripts/ or tests/ (scripts/import_edges.py)."""
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "import_edges.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
