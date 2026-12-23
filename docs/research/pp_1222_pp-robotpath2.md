# Ping pong robot path, part 2: sensor restarts, the fake-Thor chaos test, a smooth glide (pp-robotpath2, 12-22)

Branch `pp-robotpath2` (from g2-runtime 9e969b96). Twin, fake Thor and tests only: the robot was not used. Evidence is in
`results/pp_1222/pp-robotpath2/`.

## Report

**Default changes (robot path):**
1. **Sensor child restarts** (`roplay/rally/sense_restart.py`, hooks in `sense_procs.WatchProc` / `TrackerProc`).
   - **When:** a dead watch or tracker child is restarted, at most 3 times per process per stage. The backoff is
     0.5 s, then 2 s, then 5 s. A watch child that is alive but silent for more than 2 s is killed and restarted;
     it was already reading as a stop after its keep (0.16-0.35 s).
   - **Where:** spawning runs on the watch's supervisor thread or the tracker's reader thread, never on the control
     loop.
   - **Fails closed:** a dead or restarting watch child reads as a point at the shoulder. So does one whose sources
     have not all sent a frame stamped after the restart.
   - **No new mask:** a restarted child reloads the empty-scene mask that its predecessor learned with nobody near.
     No mask before means none after.
   - **Budget spent:** the watch reads as a stop for the rest of the stage, as it did before.
   - **Logs:** `[rally-sense]` lines, and `sense_restarts` in the play stages' summary.
   - **Off switch:** `ROPLAY_SENSE_RESTARTS=0` gives the 12-16 behaviour.
   - **Safety:** no stop condition is weakened ("restarting" is a new stop reason). The arm moves again only through
     the stage's existing `wait_clear`, on fresh frames.
2. **Glide timing** (`roplay/rally/glide_profile.py`, `Rally.glide`). The default `ROPLAY_GLIDE_PROFILE=smooth` keeps
   the old min-jerk sweep but caps it near each waypoint corner with an acceleration-bounded envelope (8 rad/s²).
   - The sweep is stretched when its own peak acceleration would pass 8 rad/s².
   - The samples stay exactly on the checked legs: no corner is cut. Peak speed is unchanged.
   - `minjerk` gives the old timing. `accel` (a pure trapezoid) is kept only as an option and is **not recommended**:
     the scorecard's gentle cell dropped 11 points over 3 seeds, and it fails `test_robot_path_runs_with_the_planner_pool`.

**Non-default:** the children's readers can now be injected.
- `play_rally_robot.WATCH_SENSORS`, `STEREO_SOURCE` and `STEREO_TRACKER`;
- the `TrackerProc` spec key `tracker`.

The defaults are still the GDK readers.

**Glide, before → after** (twin returns, 10 paired seeds, Thor plan delay, budget 0.09):

| arm | glide acc p99 | glide acc max | glide time / point | returns (paired) |
|---|---|---|---|---|
| minjerk (old) | 25.4 rad/s² | 190 | 1.41 s | 37.5 ± 2.6 % |
| smooth (new) | 8.1 | 9.9 | 1.50 s (+0.09 ± 0.05) | +0.05 ± 3.7 |
| accel (option) | 8.6 | 9.6 | 1.13 s (−0.28) | +0.8 ± 3.0 |

- In-point acceleration is unchanged: max 30, p99 16.5 → 16.3.
- No faults.

**Scorecard** (P2 base, cap 1.5; minjerk reproduces the base exactly):

| seeds | cell | minjerk | smooth | paired |
|---|---|---|---|---|
| 10 | gentle | 65.7 % | 63.3 % | −2.3 ± 2.8 |
| 10 | dm | 48.3 % | 50.0 % | +1.7 ± 2.5 |

- No kind is worse beyond noise.
- **One flag.** In-rally clearance aborts were 19 with smooth against 10 with minjerk, over 600 balls (p ≈ 0.1). None
  of them is in the glide: they are back-to-ready gate refusals and in-swing "dropping" stops, which come mid-rally
  after 1-5 hits. The twin diverges from its first ball on any timing change, so this is most likely noise.
  A third batch of 10 seeds (41-79) was stopped: one of those seeds hits a pre-existing `KeyError: 'middle'` (no
  middle zone in `Rally.route`, the old min-jerk arm too). That fails the whole cell.

**Chaos test** (`tests/test_rally_morning_fake_thor.py`, extended).
- **Setup:** after shadow, the test runs `returns --plan-procs 3` on the robot branch.
  - Real TrackerProc and WatchProc processes run on stub readers.
  - The stand-in arm runs on the wall clock: `_WallArm` paces 100 Hz servo ticks.
- **Faults**, one at READY on points 2, 4, 6 and 8 of 9: a killed head-depth child, the front LiDAR 0.4 s late,
  head-depth stamps frozen 0.5 s old, and the rear LiDAR's process stopped for 1 s.
- **Result:** each fault gave exactly one `person_in_reach` abort, "stopped smoothly in 2-10 ms". The next point
  played every time.
  - The killed child came back with fresh data 1.5-1.75 s after it died.
  - There was no crash, `no_faults` passed, and the arm tucked at the end.
- **Run time:** 58 s with the swing library cached, ~4 min when the library builds. The test is marked slow.
- **A bug it caught:** the first version of the supervisor killed all three watch children as "silent" while the
  parent was busy building the swing library. The heartbeats are now read by the supervisor itself.

**Tests:**
- new: `test_rally_sense_restart.py` (8), `test_rally_glide_profile.py` (8);
- `test_rally_sense_procs.py` (16), `test_rally_safe_end.py`, `test_rally_route.py` and the morning test pass;
- quick tier: the only failure was `test_robot_path_runs_with_the_planner_pool`, under the `accel` profile then
  loaded. It passes with smooth and with minjerk.
- Two `test_rally_plan_async` timing tests failed under `-n 2` on the loaded Mac and passed serially.
- `lint: ok` (PLR0915 ratchet lowered by 1); `import edges: ok`.

**Check on the robot:**
- In shadow, `kill -9` one watch child (the pids are in the summary). Expect one smooth stop, then `[rally-sense] ...
  restarted`, then "fresh data again" within ~15 s: the self-filter build is ~10 s on the Thor, under
  `wait_clear`'s 30 s.
- Check that a restarted child opens its GDK while the old one is gone.
- Kill the tracker child once.
- Watch one glide to ready in returns and compare the commanded acceleration (point logs) with the twin's.

# Details

## 1. Restarts

- **Files.** `sense_restart.Restarts` is the budget, backoff and log. `supervise_watch_child` and `restart_tracker` do
  the restarts. `save_mask` and `load_mask` hold the mask as base_link cell keys.
- **Hooks in `sense_procs`:**
  - `WatchProc.start` starts a supervisor thread (every 50 ms: `step()`, then each child);
  - `_WatchChild` gains `fresh`, `restarted_at` and `restarts`;
  - `healthy()` adds "watch process restarting (...)";
  - `TrackerProc._read_loop` restarts a dead child;
  - the child's mask step is `_child_mask`: capture-and-save, or reload.
- **A spec key `restarts`** (count) overrides the budget per process. Tests use 0-3.

## 2. Fake-Thor chaos

- **Stubs** (`tests/rally_chaos_stubs.py`):
  - `chaos_sensors`: synthetic senses with file switches `delay_<src>` and `freeze_<src>`;
  - `tick_stereo` and `FlightTracker`: pairs at 30 Hz, answering a scripted flight that the test writes at READY,
    aimed at the ready blade with the twin's launcher and ball physics.
- **Robot branch.** `play_rally_robot` takes the child readers from module constants, so the test points them at the
  stubs.

## 3. Glide

- The A/B tool `scripts/analysis/pp_robotpath_ab.py` now reports glide time per point too.
- Raw paired results: `results/pp_1222/pp-robotpath2/ab_glide.json`.
- Scorecards: `results/.../scorecard/*.md`.
- Desktop runs come from commits 0d5aac26 (arms M and A) and 25a92903 (arm S and the scorecards). Between them only
  the profile switch changed for the twin.

## Open

- The clearance-abort count with smooth (see above): resolve it with more seeds (skip the seed with no middle zone),
  or from the robot's stage logs. `ROPLAY_GLIDE_PROFILE=minjerk` brings back the old glide if it is real.
- A pre-existing scorecard bug: some twin seed in 41-79 has no "middle" zone. `Rally.route` then raises KeyError and
  the whole `rally_eval` cell fails.
- A watch fault during the SETTING glide still ends the stage. `Rally.glide` raises Interrupted, and `play_rally`
  re-raises it, so a restart cannot help there. The behaviour is unchanged and stricter. Making it skip the point
  would be a policy change.
