"""The console app's own tests (Vitest: the safety and driving rules in console_app/src/lib/rules.test.ts, and the rest). Skipped where node or
the app's packages are missing (the Thor): cd console_app && npm install."""

import os
import shutil
import subprocess

import pytest

APP = os.path.join(os.path.dirname(__file__), "..", "console_app")


@pytest.mark.skipif(not shutil.which("npx") or not os.path.isdir(os.path.join(APP, "node_modules")),
                    reason="no node / console_app packages")
def test_console_rules():
    r = subprocess.run(["npx", "vitest", "run", "--reporter=dot"], cwd=APP, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
