# Robot-day dress rehearsal in the twin (12-08)

**No robot.** Nothing contacted the Thor or moved hardware: no ssh, no real GDK, no real_g2 stream to a robot.
Base g2-runtime `70aa893`; branch `worktree-agent-a47410e6b25463732`. No safety code, gate margin, profile
`control:` cap, config or permission was changed. The one ordered script for the day is
`docs/robot_day_checklist.md`; this report says what of it ran here, what broke, what is robot-only, and the two
open problems (the 102 mrad tube stop; 7/10 vs 8/10).

## 1. What ran without the robot

| checklist item | how it ran here | result |
|---|---|---|
| 0.1 twin + maps | `robot_day_twin_check.py` | all PASS (stamp 7e7339fc0c992f74, maps `b2f9e9e900c8`, carry `3749e82fb3b5`) |
| 0.2 / 1.2 preflight | `--mac-only`; `--dry-run`, the Thor-side script cut out and `bash -n` | Mac side PASS except the branch line (a worktree branch here); the Thor script parses. **Gap found:** nothing checked toppra -> fixed (below) |
| 0.3 / 1.4-1.6 deploy | new `scripts/robot_day_deploy_check.py` (package, diff, venv-lock import check) | package 551 files / 10.1 MB; the Thor's last recorded deploy 467f8b2 -> 70aa893 is 229 commits (117 files added, 87 changed, 4 deleted: old console bundles); **twin stamp inputs changed** (g2_model.py, profile.py, the profile yaml, gripper calib json): the Thor needs the rebuilt `mj4.0.1/` + maps or it hard-errors; venv locks (frozen 12-01) have no toppra in either venv, no `yaml` in the brain-venv (system site packages; it ran on 12-05, so present) |
| 0.4 / 2.1 console | `console_ui_check.py` fake feed at 1280x720 + 1440x900; `--replay` over the 12-05 copy; `--replay` over a twin bench session | 0 problems on every screen, each run. The twin session shows in Runs as one voice run + its three looks (cube, can, sock roll). **Found:** the Ramp page's speed rows were 0.30 / 0.40 / 0.50 (runbook M is 0.3 / 0.5 / 0.75 / 1.0) -> fixed |
| 0.5 quick tests | `test_stop_test_ramp`, `test_speed_cap`, `test_console_ramp`, `test_arm_loop_rt`, `test_robot_day_deploy_check`, the new `test_a1` back-off cases, `test_three_in_a_row -k kept` | all pass. **Found:** `test_console_ramp::test_time_plans_wraps_without_changing_answers` failed at 70aa893 (the rehearsal-speed merge added a `told` key) -> test fixed |
| 0.6 twin bench | `three_twin --mode after`, cube_right + demo_table seeds 0-4, the kept 12-06 tables, workers off | **8/10 three in a row, 28/30 in the bin**, 0 safety stops, tube max 9.5 mrad; every rehearsal identical to the reach-anywhere branch's run |
| 3.2-3.5 stop tests | `stop_test.py` run as the main program over the hardware twin (a stand-in `agibot_gdk` whose `Robot()` is a SimRobot of the demo table with the measured arm response, kept on the wall clock; the console's heartbeat from a thread), then `speed_ramp_check.py`. 0.3 (no prompt) and 0.5 (`--ramp`, the phrase typed through a pty) | both PASS the stop test (6 stops each, worst 109 / 237 ms < 400). `speed_ramp_check` **ABORTs both** on one slow stop each: 0.06 rad/s halted in 109 ms (> 1.2 x 86 predicted), 0.02 rad/s in 237 ms (> 1.2 x 80). The real 12-02 stop test PASSes the same check. See "C6" below |
| 4.1 warm eyes worker | `eyes_scene.py --serve` on a saved 12-05 look (Mac, MLX SAM 3, `--vlm none`), three looks over the socket | ready in 7 s (46 s the first time: the eyes venv's twin build); looks 7.5 / 5.9 / 5.6 s vs **16.8 s one-shot**; scene.yaml identical to the one-shot's ("the white cube" -> obj_4, 7.3 x 7.1 x 7.4 cm). Note: a saved look given to the worker must come after `--serve SOCK` (the request's phrase is appended to the worker's flags; argparse won't take a positional before the options) |
| 5.1-5.7 demo 1 | the optimistic bench is the full chain on the twin: TableLive (scripted decider in place of STT + Gemma) -> TwinEyes (the eyes' geometry in place of SAM 3) -> RehearsedSkills (rehearse) -> RealG2 over a hardware twin (replay, tube, gate), with the a4 session record the console reads | three in a row on 8/10 tables (above); reach / carry / retreat replayed (`reach_replay`, `carry_how`, `retreat_how` = replay); the forced back-off cases below |

Every heavy run was one process (rehearsal workers off) and at most three ran at once.

## 2. What broke and was fixed (all small, each with a test)

1. **The real back-off left the rehearsed path (investigation a).** `grab.back_off` now backs out along the
   rehearsal's own line in, reversed (`grab.reversed_line`, `SimSkills._back_replay`; the real run only). Tests:
   `tests/test_a1.py::test_realg2_backs_off_along_the_rehearsed_line` (live4 can, cube_1205; both fail without the
   change).
2. **The bench's tables (investigation b).** The 10 kept 12-06 scene files are in the repo
   (`data/bench/three_twin_scenes_1206/`); `three_twin` copies them in by default (`--scenes`, `none` draws fresh).
   Test: `test_three_in_a_row::test_the_bench_runs_on_the_kept_12_06_tables`.
3. **Deploy dry run** did not exist: `scripts/robot_day_deploy_check.py` (+ `tests/test_robot_day_deploy_check.py`).
4. **Preflight** now WARNs per venv without toppra (the voice venv times demo 1's moves too, not only the brain-venv).
5. **Ramp page** steps follow runbook M (0.3 / 0.5 / 0.75 / 1.0; caps the logs show are still added).
6. **A stale test** after the rehearsal-speed merge (`_time_plans` returns a `told` flag).

## 3. Investigation (a): the 102 mrad tube stop (realistic cube_right 6, right joint 2, first pick)

**Cause: the back-off after the stall check, an unrehearsed move.** The traceback (`real_a3.log`) ends in
`grab.back_off` called from the stall check (`grab.py:1017`): the fingers stalled wider than the pads on the item
would (the bottle: "clear", 60 % of its depth pixels dropped in the realistic bench, so the eyes' size is off), so
the arm opened and backed off to the pre-grasp. The rehearsal never backs off (its stall check passes), so that
move is planned on the spot (`move_tcp`: a straight hand line, IK from the grasp). For a 7-joint arm the same hand
line has many arm shapes; the IK going out does not retrace the shape the rehearsal came in on, and the tube compares
joints. The two-step finger open is not involved: the gripper command between servo ticks left no tick gaps in any
run here (`servo_gaps` max < 1 ms, 0 over 11 ms; twin timing only), and the wider stall comes from the item size.

Evidence:
- All 180 realistic / scene-only runs of the reach-anywhere work (its scratch `reach/`): every run with a tube max
  over 40 mrad had off-pads back-offs (the "fingers stopped N mm wider" receipts) or is the cube_right 6 stop itself
  (mid back-off), except the intermediate version's left-j7 glide stop (cause found and fixed there); the 74 mrad
  "baseline" run had two back-offs. Median tube max 13 mrad in runs with back-offs (42), 8.6 without (138).
- Forcing the stall check to fail on the real run (the rehearsal untouched; probe that logs every tube check by
  stage, the tube widened so nothing stops):

| bench (70aa893) | runs | back-off: max per run (mrad) | every other stage, max |
|---|---|---|---|
| optimistic, cube_right 0-4, 1 forced back-off each | 5 | 6.4, 9.2, 26.1, 31.7, 29.6 | 9.5 |
| realistic, cube_right 0-9 (8 with back-offs; 3 had none), 2 forced each | 9 | 9.1, 30.3, 52.8, 39.2, 30.9, 40.0, 49.4, 7.9, 5.5 | 7.3 |

  Every back-off line was solvable (no fallback to the unchecked IK stream): it is the line's own arm shape. The
  joint that drifts varies (j1, j2, j4, j5, j7). 102 mrad is the tail of this distribution, which is why three reruns
  didn't show it (the realistic bench isn't bit-reproducible; its error draws follow the number of looks).
- **Fix:** on the real run the back-off streams the rehearsed samples the arm came in on, reversed, from where the
  arm is commanded (within 30 mrad) to the sample nearest the pre-grasp (within 2 cm: a blended approach cuts that
  corner by ~1 cm). If the arm isn't on that segment, or the segment never passes the pre-grasp, the back-off is
  planned as before. The same joints the rehearsal checked, so the tube is satisfied by construction; the fingers
  are open as on the way in. Twin results with the fix: see "After the fix" below.

## 4. Investigation (b): 7/10, 27/30 vs 8/10, 28/30 -- not a regression, another table

The rehearsal-speed run (`rs_a262`, at c3ec99b and on its branch) had **9 of its 10 scene files identical to the kept
12-06 set; demo_table_1 was drawn afresh and is another table** (md5 501036.. vs kept 6b89b9..). On that table the
*can* is refused ("waypoint 0: misses by 129.7 mm"), not the sock roll as its note says. Drawn fresh today, demo_table
seed 1 comes out that other table at 2a39cbe and at 70aa893 alike (2/3, the can refused, in both).

On the kept table:

| commit | demo_table 1 (kept) | full kept set |
|---|---|---|
| 2a39cbe (before the five merges) | 3/3 | - |
| c3ec99b (the "7/10" commit) | 3/3 (alone, and after seed 0 in the same process) | - |
| 70aa893 (HEAD) | 3/3 (alone, and after seed 0) | **8/10, 28/30**, all 40 rehearsals (item, verdict, grip) identical to the reach-anywhere branch's run |

So nothing between 2a39cbe and 70aa893 changed the outcome; the input did. No bisect beyond this was needed. The fix
is infrastructure: the kept tables are files in the repo and the bench uses them by default.

## 5. What is still robot-only, and why

| item | why the twin can't answer it |
|---|---|
| deploy itself (push, pull, rsync, pip install toppra, console restart) | writes to the Thor; the package and diff were built here |
| preflight's Thor half, GDK read (cameras, battery, e-stop, health) | needs the Thor; the script was only parsed |
| voice: STT / TTS / Edge-LLM latency (< 1.5 s to first word), barge-in, change of mind < 400 ms | no Thor speech stack or Gemma here (the bench uses a scripted decider) |
| servo priority boot line, RT limits, servo_load_bench on Linux, GPU gate | Linux scheduling and the Thor's cores / GPU |
| rehearsal workers (fork) in the voice process | the fork with CUDA held by STT only exists on the Thor; default off there since 70aa893 |
| warm models: two sessions, RESET while parked, nvidia-smi | the Thor's process + GPU |
| stop / brake / lag at 0.3 and the ramp | the real arm's braking and lag (the twin's are fitted from <= 0.35 rad/s data, nothing above); hand travel from video |
| look timing with the warm worker on the Thor; TensorRT engine there; stereo pairs; ChArUco | the Thor's GPU and cameras |
| side look (head turn), bin tub vs tape, drop check on real frames | real cameras / tub |
| real grips, lift probe, gripper protocol (gauge blocks, force, pull, twist), contact-watch push | real contact; the twin's grip contact is fitted, not measured |
| PAUSE / RESUME mid-move on the real arm | the HAL's hold |
| ping pong robot 2 (sensors, eye, paddle, glide, R1, zone game, ramp to 1.5 / 2.0) | robot 2; owned by the 5090 laptop's agent (its twin walk passed 9/10 on 12-06) |

## 6. Findings for the day (also in the checklist's contradictions)

- **C6, slow stops vs the ramp check's time rule.** `speed_ramp_check.py` predicts a stop's time as lag + v/decel
  (0.075 s + v / 5 rad/s^2) and aborts above 1.2x. A stop that lands near the swing's turn-around has almost no
  speed and almost no travel, and "last moving" there is the settle of the controller, not braking: the twin went
  over at 0.06 and 0.02 rad/s (0.7 / 0.8 mrad of travel). The real 12-02 stops settled ~70 ms after being seen at
  every speed (0.12-0.25 rad/s), ~10 ms inside the limit for a near-zero stop. Not changed here (it is the ramp's abort
  rule): decide before the day whether a stop with under ~2 mrad of travel counts for the time rule.
- **C5, the hand-travel limit above 0.3** is not computed by the script (it keeps `--max-hand-m 0.05`); decide the
  number per step.
- The deploy must carry the rebuilt twin model this time (stamp inputs changed since 467f8b2).
- toppra goes into both Thor venvs, with the user's OK.

## 7. After the fix (twin, forced back-offs)

Same probe, same forced stall failures, with the fix (the worktree's code):

| bench | runs | back-off max per run (mrad) | every other stage, max | before the fix (back-off) |
|---|---|---|---|---|
| optimistic, cube_right 0-4 | 5 | 5.3, 5.9, 6.0, 5.0, 5.9 | 9.5 | 6.4-31.7 |
| realistic, cube_right 6, 0, 2, 5, 7 | 5 | 5.9, 5.9, 6.3, 5.8, 5.9 | 10.7 | 9.1-52.8 |

The ~6 mrad left is the retimed stream between the rehearsal's 10 ms samples, the same as every replayed stage. Two
optimistic runs planned one of their three back-offs as before (the arm was not on the rehearsed segment then: a
landing retry's line) and stayed at 6 mrad. Regression tests: test_grab_gates, test_pick_recovery, test_lift_probe,
test_fingers, test_a1 (incl. the two new cases): 55 passed. Not re-run: the full realistic bench (20 scenes).

## Reproduce

Scratch tools (not committed; `/private/tmp/claude-501/-Users-bentomac-roplay/c6a890ac-e875-4061-81b1-72c89273ccdb/scratchpad/dr/`):
`tube_probe.py` (per-stage tube excursions, `--force-off-pads N`), `stop_sim/` (the stand-in GDK over the hardware
twin + `run_stop_sim.py <worktree> <out> <cap> [stop_test args]`), `eyes_worker_client.py`, `bench.sh` (one bench run
of an exported commit on the kept tables). Note for scripts run by path: the main `.venv` has roplay installed
editable from the main checkout, so set `PYTHONPATH=<worktree>` (or use `python -m` from the worktree) to run a
worktree's code.
