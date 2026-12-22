"""Lint gate: `ruff check` clean (pyproject.toml) plus a ratchet over rules too noisy to fix at once.

    scripts/lint.sh            # the gate: exit 1 on any strict finding or any ratchet count above the baseline
    scripts/lint.sh --update   # after a cleanup: lower the baseline to today's counts (never raises it)
    scripts/lint.sh --show C901 [paths...]   # list one ratchet rule's findings

The ratchet (tests/lint_baseline.json) counts findings per rule over roplay/, scripts/ and tests/. A change
may lower a count, never raise it: new code comes in clean while the old findings are worked off file by file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "tests" / "lint_baseline.json"
PATHS = ["roplay", "scripts", "tests"]
# complexity / length, loop-variable closures, swallowed errors, unused locals, commented-out code, unclosed files
RATCHET = ["C901", "PLR0915", "PLR0912", "B023", "S110", "SIM105", "BLE001", "F841", "B006", "B018", "B904",
           "ERA001", "SIM115"]


def ruff() -> List[str]:
    exe = shutil.which("ruff", path=str(Path(sys.executable).parent)) or shutil.which("ruff")
    if exe:
        return [exe]
    try:
        import ruff as _  # noqa: F401
        return [sys.executable, "-m", "ruff"]
    except ImportError:
        raise SystemExit("ruff is not installed: pip install -e '.[dev]'")


def counts() -> Dict[str, int]:
    r = subprocess.run([*ruff(), "check", *PATHS, "--isolated", "--target-version", "py310", "--select", ",".join(RATCHET),
                        "--per-file-ignores", "tests/*:F811", "--statistics", "--exit-zero", "--output-format", "json"],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr or r.stdout)
    got = {x["code"]: int(x["count"]) for x in json.loads(r.stdout or "[]")}
    return {c: got.get(c, 0) for c in RATCHET}


def main(argv: List[str]) -> int:
    if argv[:1] == ["--show"]:
        return subprocess.run([*ruff(), "check", *(argv[2:] or PATHS), "--isolated", "--target-version", "py310",
                               "--select", argv[1], "--exit-zero", "--output-format", "concise"], cwd=REPO).returncode
    strict = subprocess.run([*ruff(), "check", *PATHS, "--output-format", "concise"], cwd=REPO)
    now = counts()
    base: Dict[str, int] = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    if "--update" in argv:
        new = {c: min(now[c], base.get(c, now[c])) for c in RATCHET}
        BASELINE.write_text(json.dumps(new, indent=1) + "\n")
        print(f"baseline: {new}")
        base = new
    worse = {c: (base.get(c, 0), n) for c, n in now.items() if n > base.get(c, 0)}
    better = {c: (base[c], n) for c, n in now.items() if c in base and n < base[c]}
    for c, (b, n) in worse.items():
        print(f"ratchet: {c} went up {b} -> {n}   (scripts/lint.sh --show {c} <your files>)")
    if better and "--update" not in argv:
        print("ratchet: lower now, run scripts/lint.sh --update: " + ", ".join(f"{c} {b}->{n}" for c, (b, n) in better.items()))
    ok = strict.returncode == 0 and not worse
    print("lint: ok" if ok else "lint: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
