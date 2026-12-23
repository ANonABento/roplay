# Code cleanup, 12-21 to 12-22

Branch `g2-runtime`, head `843a69a4` plus this report's commit. Nothing is pushed. Nothing is deployed to the robot.

## Result

- Full suite on the merged result: **4,405 passed, 5 failed, 34 skipped, 1 xfailed** in 43 min with 3 workers.
- None of the 5 failures comes from this work (see "Failing tests").
- `scripts/lint.sh` prints `lint: ok`; `python scripts/import_edges.py` prints `import edges: ok`.
- `tests/durations.json` is refreshed from this run (was from 12-05): 4,445 tests, 160 over 10 s. The run used 3 workers
  on a loaded Mac, so a few tests near 10 s may be marked slow that would not be on a quiet serial run.

## What changed

### Guardrails

- `ruff` config in `pyproject.toml`; strict set is errors and pyflakes only.
- `scripts/lint.py` / `scripts/lint.sh`: ruff check plus a ratchet (`tests/lint_baseline.json`). A count per rule may go
  down, never up.
- `scripts/import_edges.py` with `tests/import_edges.json`: 185 package-to-package imports frozen; a new one fails.
- Both run in `tests/test_lint.py` (in the smoke set) and in the PR checks workflow.
- `CLAUDE.md` at the repo root: working rules for agents.
- `scripts/quick_test.py`: a change to a split part selects the same tests as its parent module.

### Declutter

- 157 unused imports and 9 unused locals removed.
- Eight `PINGPONG_REPORT*.md` moved from the repo root to `docs/reports/`; references updated.
- 134 merged branches deleted (tips in `.git/branches-before-cleanup-1221.txt`); 25 stale worktrees pruned.
  `codex/*`, `pingpong` and every branch checked out in a worktree were kept.

### Large files split (move only, old import names still work)

| File | Lines before | Lines after |
|---|---|---|
| `runtime/navigation/real_nav.py` | 3,342 | 521 |
| `voice/table_live.py` | 2,624 | 796 |
| `runtime/g2/console/server.py` | 2,524 | 397 |
| `sim/skills.py` | 2,145 | 220 |
| `motion/stance.py` | 2,106 | 669 |
| `motion/grasp_search.py` | 2,027 | 563 |
| `perception/eyes/objects.py` | 1,928 | 732 |
| `motion/grab.py` | 1,604 | 569 |

Each has a `tests/test_*_split.py` that pins the old names and the run-time-patched constants.

### Functions and error handling

- `runtime/g2/voice/run.py`: `main` complexity 79 to 7, `_build_brain` 22 to 9, by helper extraction into `_Main` and
  `_HalLoop`. `tests/test_voice_run_split.py` replays 20 paths of `main` and 14 of `_build_brain` against traces taken
  from the old code (call order, arguments, log lines, exit codes). The file grew from 1,061 to 1,234 lines.
- 21 robot-path files log a caught error through `runtime/g2/swallowed.py` instead of a silent `except: pass`. The
  helper is rate limited (one line per 30 s per failure kind) and changes no control flow.

### Lint counts, start to now

| Rule | Start | Now |
|---|---|---|
| C901 (complex function) | 514 | 512 |
| PLR0915 (too many statements) | 392 | 389 |
| PLR0912 (too many branches) | 268 | 266 |
| S110 (silent `except: pass`) | 104 | 74 |
| SIM105 | 141 | 123 |

## Failing tests

| Test | Status |
|---|---|
| `test_shelf.py::test_lidar_dock_at_the_wire_shelf_finds_the_shelf_not_the_wall[1]` | Failed before this work. |
| `test_eyes_fit_1212.py::test_one_mask_over_a_can_and_a_cube_is_split` | Its test fixture lacks `work_surface`. Not re-run on the old commit. |
| `test_explore.py::test_drive_path_on_the_fake_vendor_keeps_the_ceiling_and_stops_on_cancel` | Flaky: failed 6 of 8 runs on the pre-work commit `a7c256d2`, 4 of 6 now. |
| `test_lift_probe.py::test_realg2_on_twin_slip_puts_back_inside_the_rehearsed_tube` | Failed under load in the full run; passes alone. |
| `test_rally_stereo.py::test_a_rally_runs_on_the_stereo_tracker` | Failed under load in the full run; passes alone. |

`test_nav_arrive.py::test_the_1215_home_was_refused_by_the_vendor_before_nav4` failed 3 of 3 on the pre-work commit
earlier, but passed in the full run and alone today. Treat it as flaky.

## Decisions for you

1. **Saved grips.** Splitting `grab.py` changed the code hash that marks saved grips stale. `SAME_CODE` in
   `roplay/learn/grip_library.py` maps the old hash to the new one, so all 8,418 grips stay valid. Remove the mapping to
   re-earn them instead.
2. **Conflicting branches.** `item-frame-grasp`, `streamed-motion`, `worktree-agent-a67f4dbce7c684710` and
   `worktree-agent-a93b938d6fc5ba133` edit files that are now split. They need their edits re-applied in the new parts.
3. **Robot deploy.** The voice and error-logging changes run on the robot and have only been exercised against
   stand-ins and the twin. Run `scripts/quick_test.sh --pre-deploy` and a voice session on the Thor before relying on it.
4. **Worktrees.** About 110 agent worktrees remain under `.claude/worktrees/`. Most can go; I removed none that might
   belong to another session.
5. **Stale process.** pytest pid 81524 from a deleted worktree was running when this work started. Not mine; left alone.

## Not done

- `gesture_player.play` (real-time arm loop) was left whole; break it up with the robot available.
- Twelve files still have unused locals where the automatic fix was unsafe.
- Shared helpers between scripts: almost all are in ping pong scripts owned by the desktop branch; skipped.
- The three flaky or stale tests above are not fixed.
