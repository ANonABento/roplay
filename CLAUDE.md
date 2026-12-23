# RoPlay: working rules for agents

Robotics stack for the AgiBot G2 (Jetson Thor). See `README.md` for the code map and `docs/roadmap.md` for the plan.

## Layout

- `roplay/` is the installable package. `scripts/` are entry points and benches; they import `roplay`, never the reverse.
- `roplay/runtime/g2/` runs on the robot. Treat every change there as safety-relevant.
- `tests/` holds all tests. `results/` holds committed bench evidence and scorecards. `out/` and `data/` are local only.
- Reports and write-ups go in `docs/` (session reports in `docs/reports/`), never the repo root.

## Checks before you finish

```bash
scripts/lint.sh                 # ruff check + the ratchet; must print "lint: ok"
python scripts/import_edges.py  # no new package-to-package imports (tests/import_edges.json)
scripts/quick_test.sh           # tests related to your change + the smoke set
scripts/quick_test.sh --pre-deploy   # before anything that moves the robot
```

- The lint ratchet (`tests/lint_baseline.json`) counts findings per rule. Your change may lower a count, never raise it.
  After a cleanup run `scripts/lint.sh --update`. Do not raise the baseline by hand and do not add `# noqa` to get past it.
- Merge only when the scorecard shows no kind worse beyond noise.

## Code rules

- New functions stay under the ruff complexity limits (C901, PLR0912, PLR0915). If you add to a function already over
  them, pull the new logic into a helper instead of growing it.
- New modules stay under about 800 lines. Split modules (`real_nav.py`, `console/server.py`, `sim/skills.py`,
  `voice/table_live.py`, `motion/grab.py`, `motion/stance.py`, `motion/grasp_search.py`, `perception/eyes/objects.py`)
  are a small core plus parts beside them (`real_nav_*.py`, `skills_*.py`, `table_*.py`, `grab_*.py`, `stance_*.py`,
  `grasp_search_*.py`, `objects_*.py`, the console's mixin modules): put new code in the matching part or a new one,
  not back in the core. A new `grab_*.py` part must be added to `GRIP_FILES` in `roplay/learn/grip_library.py`. A constant set on
  the core module at run time or by a test must be read through the core module (see each `tests/test_*_split.py`).
- `sys.path`: scripts keep the one standard line that puts this checkout first (worktrees share one venv). Add no
  other path edits, and do not import one script from another: shared helpers belong in `roplay/`.
- No bare `except: pass` on robot paths. Catch the narrowest error and log it.
- Refactors change no behaviour: pin the current behaviour with a test first, then move code, then run the tests.
  Keep old import paths working with a re-export when other branches still use them.
- Do not reformat or modernise code you are not otherwise changing; it conflicts with open branches.

## Git

- Work in your own worktree and branch. Leave other agents' worktrees and branches alone.
- Bench evidence worth keeping goes in `results/`. Do not commit new files under `out/` or `data/`, or logs.
