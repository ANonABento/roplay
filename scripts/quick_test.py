"""The quick test tier: the tests related to a change plus the smoke set, minus the slow ones (all with --pre-deploy).

    scripts/quick_test.sh                       # files changed vs HEAD (else vs the upstream / origin/main)
    scripts/quick_test.sh roplay/voice/loop.py  # these files
    scripts/quick_test.sh --base origin/g2-runtime --pre-deploy  # committed changes on this PR branch
    scripts/quick_test.sh --pre-deploy          # quick + every slow test related to the change
    scripts/quick_test.sh --list                # which tests, without running them

Related tests (pragmatic, no coverage run): a changed test file itself; tests importing a changed
module or a module that imports it (two hops up the import graph, lazy imports inside functions
included); tests named after it (test_<stem>.py); tests mentioning a changed non-Python file
(live.sh, a yaml) or script by name. In quick mode, a change to shared plumbing that reaches more
than half the test files runs the smoke set only. Use --all to keep the related fast tests, or
--pre-deploy to keep all related tests, including slow ones.

Tiers (tests/conftest.py): `slow` = over SLOW_S in tests/durations.json (the last full timed run,
scripts/test_durations.py) or marked by hand; `smoke` = tests/smoke.txt, one end-to-end real-path
test per area, < ~2 min together.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
HOPS = 2  # how far up the import graph a change reaches
TOO_WIDE = 0.5  # a change reaching more than this share of the test files: smoke only


def git(*a: str) -> List[str]:
    r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []


def changed_files() -> List[str]:
    """Changed vs HEAD (staged, unstaged, untracked); nothing there: the commits not upstream yet."""
    files = set(git("diff", "--name-only", "HEAD")) | set(git("ls-files", "--others", "--exclude-standard"))
    if not files:
        base = (git("merge-base", "HEAD", "@{u}") or git("merge-base", "HEAD", "origin/main") or [""])[0]
        if base:
            files = set(git("diff", "--name-only", base, "HEAD"))
    return sorted(f for f in files if (REPO / f).exists())


def committed_files(base_ref: str) -> List[str]:
    """Select files in the committed branch diff, using the PR's merge base."""
    commit = git("rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}")
    if not commit:
        raise ValueError(f"base ref {base_ref!r} is not a commit")
    base = git("merge-base", "HEAD", commit[0])
    if not base:
        raise ValueError(f"base ref {base_ref!r} has no common ancestor with HEAD")
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACMRT", "-z", base[0], "HEAD", "--"],
        cwd=REPO, capture_output=True, check=True,
    )
    return sorted(os.fsdecode(path) for path in diff.stdout.split(b"\0") if path)


def module_of(path: Path) -> str:
    rel = path.resolve().relative_to(REPO).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imports(path: Path) -> Set[str]:
    """Every module a file imports, anywhere in it (lazy imports too), as dotted names (and their
    parents: `from a.b import c` counts a.b and a.b.c)."""
    try:
        tree = ast.parse(path.read_text(errors="replace"))
    except (SyntaxError, ValueError):
        return set()
    out: Set[str] = set()
    pkg = module_of(path).rsplit(".", 1)[0] if path.name != "__init__.py" else module_of(path)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                up = pkg.split(".")[: len(pkg.split(".")) - (n.level - 1)] if pkg else []
                base = ".".join(up + ([base] if base else []))
            if base:
                out.add(base)
                out.update(f"{base}.{a.name}" for a in n.names)
    return out


def py_files() -> Dict[str, Path]:
    found = {}
    for root in ("roplay", "scripts", "tests"):
        for p in (REPO / root).rglob("*.py"):
            if "__pycache__" not in p.parts:
                found[module_of(p)] = p
    return found


def facade_of(mod: str, graph: Dict[str, Set[str]]) -> Set[str]:
    """The module a part belongs to: a change to a part of a split module (roplay/sim/skills_pick.py) reaches as
    far as a change to the module itself (roplay/sim/skills.py). A facade is an importer of `mod` that also imports
    every other non-test importer of `mod`: the part is used through it alone. No hop is spent on it."""
    users = {m for m, imp in graph.items() if mod in imp and not m.startswith("tests.") and m != mod}
    return {f for f in users if users - {f} <= graph[f]}


def related(changed: Iterable[str]) -> Dict[str, List[str]]:
    """test file -> why it is related to the change."""
    mods = py_files()
    graph = {m: imports(p) for m, p in mods.items()}
    tests = {m: p for m, p in mods.items() if m.startswith("tests.") and p.name.startswith("test_")}
    texts = {m: p.read_text(errors="replace") for m, p in tests.items()}
    why: Dict[str, List[str]] = {}

    def add(t: str, reason: str) -> None:
        why.setdefault(str(tests[t].relative_to(REPO)), []).append(reason)

    for f in changed:
        p = REPO / f
        if f.startswith("tests/") and p.name.startswith("test_") and p.suffix == ".py":
            add(module_of(p), "changed")
            continue
        name = p.name
        if p.suffix == ".py" and module_of(p) in mods:
            reach = {module_of(p)} | facade_of(module_of(p), graph)
            frontier = set(reach)
            for _ in range(HOPS):  # modules importing the changed one, and their importers
                frontier = {m for m, imp in graph.items() if not m.startswith("tests.") and imp & frontier} - reach
                reach |= frontier
            for t in tests:
                hit = graph[t] & reach
                if hit:
                    add(t, "imports " + sorted(hit, key=len)[0])
            stem = p.stem
            for t in tests:
                if t.split(".")[-1] in (f"test_{stem}", f"test_{stem.lstrip('_')}"):
                    add(t, "named after it")
        for t, txt in texts.items():  # scripts, shell, configs: by name
            if (p.suffix != ".py" or f.startswith("scripts/")) and name in txt:
                add(t, f"mentions {name}")
    return {k: sorted(set(v)) for k, v in sorted(why.items())}


def smoke() -> List[str]:
    f = TESTS / "smoke.txt"
    if not f.exists():
        return []
    return [ln.split("#")[0].strip() for ln in f.read_text().splitlines() if ln.split("#")[0].strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="changed files (default: git)")
    ap.add_argument("--pre-deploy", action="store_true", help="also every slow test related to the change")
    ap.add_argument("--all", action="store_true", help="a wide change runs its related tests anyway")
    ap.add_argument("--list", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--base", metavar="REF", help="select committed changes since the merge base with REF")
    a, extra = ap.parse_known_args(argv)
    if a.base is None:
        files = a.files or changed_files()
    else:
        if a.files:
            ap.error("--base cannot be combined with explicit changed files")
        try:
            files = committed_files(a.base)
        except ValueError as e:
            ap.error(str(e))
        except subprocess.CalledProcessError:
            ap.error(f"could not read the committed diff against {a.base!r}")
    rel = related(files)
    n_tests = len(list(TESTS.glob("test_*.py")))
    smoke_only = len(rel) > TOO_WIDE * n_tests and not (a.all or a.pre_deploy)
    sm = [] if a.no_smoke else smoke()
    print(f"changed: {len(files)} file(s){': ' + ' '.join(files[:8]) if files else ''}{' ...' if len(files) > 8 else ''}")
    if smoke_only:
        print(f"related: {len(rel)} of {n_tests} test files (shared plumbing): the smoke set only "
              "(--all for related fast tests, --pre-deploy for all related tests)")
    else:
        for t, w in rel.items():
            print(f"  {t:42s} {', '.join(w)[:90]}")
    targets = ([] if smoke_only else list(rel)) + sm
    if not targets:
        print("nothing to run")
        return 0
    mark = [] if a.pre_deploy else ["-m", "not slow"]  # quick: the smoke set minus its slow ones
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *mark, *extra, *targets]
    print(("pre-deploy" if a.pre_deploy else "quick") + f": {len(rel) if not smoke_only else 0} related file(s)"
          f"{'' if a.pre_deploy else ' minus slow'} + {len(sm)} smoke test(s)")
    if a.list:
        print(" ".join(cmd))
        return 0
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    rc = subprocess.call(cmd, cwd=REPO, env=env)
    print(f"{'pre-deploy' if a.pre_deploy else 'quick'} tests: {'passed' if rc == 0 else f'FAILED (rc {rc})'} "
          f"in {time.time() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
