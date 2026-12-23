# nav sim round 12-22: bench infrastructure (sim2-infra)

Branch `sim2-infra` (base g2-runtime; sim2-world, sim2-person and sim2-realism merged in). The bench is now
deterministic, faster, has a per-bucket scorecard with a merge gate, frozen sets, a failure bank, a failure search
and a remote runner. **No robot-path behaviour change**: nav code only had its clock routed through what was already
injectable.

## What changed

- **Lock-step clock** — `roplay/runtime/navigation/sim_clock.py`.
  - `WallClock(speedup)` is the old behaviour: `FakeWorld`'s default timer, so every existing test is unchanged.
  - `Lockstep`: one participant thread runs at a time; sim time jumps to the next wake when every thread waits.
  - While it is active it patches `Thread.start/join`, `Event.wait`, `time.sleep`, and the `Lock`/`RLock` made by
    `roplay.*` code (`SimLock`: `TwistLink.send` holds its lock through a GDK call).
  - The patches apply to participant threads only; executor (GL render) threads run free.
  - A watchdog detaches a runner that blocks where the scheduler can't see. Such a row counts as a stall and is
    **invalid** (sim time runs ahead of it). `simcard` drops these rows and counts them (`clock_invalid`).
- **Wiring.**
  - `FakeWorld(timer=)`: wait, sleep, the step loop and the read lags all go through the timer.
  - `Knobs.lockstep` and `Rig.timer` / `clock_stats()`.
  - Under lock-step, follow's enrol uses the sim clock (`TrackerSource(sleep, clock)`). The wall-clock bench keeps
    the old wall-time enrol.
  - The articulated walkers, the robot-eyes feed and the pp tasks already waited through `w.wait`, so they are
    covered.
- **Runner** — `scripts/nav_simbench.py`.
  - `--clock lockstep` is now the default; `--clock wall` gives the old clock.
  - New flags: `--repeats K` (sensor seed + 1 000 003·k), `--jobs FILE` and `--card FILE`.
  - Lock-step runs use a fresh process per job (`max_tasks_per_child=1`) and `PYTHONHASHSEED=0`.
  - Every row gets `clock`, `repeat`, `world` (sim2-world's dict), `stops`, `phantom_stops` and the realism knobs.
  - Unknown tasks are `skipped`.
  - doorway: the old run-up is tried first (old scenes are bit-identical), then a short one (0.6–0.9 m, start
    clearance 0.50).
  - Refusals graded: a station that `World.expect` marks `refuse`, or a door narrower than 0.72 m, counts as success
    when it is not reached / not passed and there is no contact.
- **Phantom stops** — `simbench_stops.py`. A full stop mid-drive (the final stop is not counted) is a phantom when:
  - the footprint could slide 0.5 m on along its heading (1.0 m to the target station), and
  - no person is within 1.5 m.
  - The bands are **guesses**.
- **Scorecard v2** — `simcard.py`, `scripts/nav_simcard.py card|compare|show`.
  - Buckets: `all`, `task=`, `source=`, every `world.buckets` label, and every knob; each one is also split by task.
  - Hard bars: contacts (chassis + `body_contacts`) = 0 and run-overs = 0.
  - Soft bars: goto ≥ 0.90, follow `following` ≥ 0.80, ≤ 1 phantom per 50 m, ≤ 0.3 wiggles per m.
  - The 95 % CI per bucket comes from the repeats (t-dist).
  - `compare` FAILS when any bucket's metric is worse by more than √(ci_b² + ci_n²) (floor: one episode of a rate),
    or when any hard count rises. Buckets with fewer than 3 runs never gate.
  - `scripts/nav_scorecard.py` (the real-replay card) is untouched.
- **Sets** — `simbench_jobs.py`, `scripts/nav_simsets.py`.
  - Seed ranges: train 0–9999, dev 10000–19999, test 20000–29999.
  - ProcTHOR houses with index `% 545 ≥ 436` are test-only.
  - `test_v1` is frozen: `results/nav_simbench/sets/test_v1.json`, 309 jobs over 9 room sources + the ping pong
    room + map 4 (`room1real`). It stores the generator hash (`73eec2af2af0`: rooms, house_twin, room1, worlds,
    archetypes, materials) and the knob ranges. `check` says whether it still holds.
  - Failure bank: `results/nav_simbench/failure_bank.jsonl`. Each entry has the job, a one-line cause and an auto kind
    (`real_bug` / `impossible_scene` / `fake_vendor_artefact` / `unclassified`). Re-run it with `jobs bank`.
- **Search** — `scripts/nav_simsearch.py`.
  - Random search, then CMA-ES (`cma` 4.6; a diagonal-ES fallback) over the physics knobs and sim2-world's
    `KNOB_RANGES` (+ floor).
  - It sets the knobs through `simbench_jobs.scenario_with_knobs`.
  - Score: failure + 2·contacts + 2·run-overs + 0.5·phantoms + near-miss.
  - Every failure is banked.
- **Remote runner** — `scripts/nav_simremote.py --host spark|desktop`.
  - Steps: git bundle → checkout in `~/roplay-4d/sim2-infra` (or `~/roplay_agents/sim2-infra`) → data rsync → nohup
    run → poll → scp back.
  - Core caps: Spark 6, desktop 4.

## Numbers

**Speed** (`results/nav_simbench/sim2-infra/clock_bench.json`). The old wall clock was 4x real time, with load-dependent
stalls.

| run | wall clock 4x | lock-step |
|---|---|---|
| one goto (proc 0, 78.7 sim s), Mac | 25.2 s | 7.9 s (10.4x real time) |
| 16 dev jobs, desktop 4 workers, before sim2-realism | 1059 jobs/h | 2332 jobs/h (2.2x) |
| 23 dev jobs, desktop 4 workers, after sim2-realism (measured sensors, articulated people) | 1148 jobs/h; job wall 510 s | 1448 jobs/h; job wall 351 s (1.45x per job) |

- Lock-step is CPU-bound. The wall clock was already CPU-bound on the heavier realism jobs, and those ran at under
  the 4x they claimed: outcomes at 4x depended on host load. 2 of 56 rows differ between the two clocks.
- Spark (6 workers): 927 episodes in 2198 s = **1518 episodes/h**. ~79 000 sim s, so ~36x real time over the
  6 workers.
- follow_to_table on the Mac (3 workers): 192 jobs/h. It is a 150 sim s task and renders the robot eyes.

**Determinism.**
- These single jobs gave identical rows when run twice, handoff counts included: goto, follow, giveway, doorway,
  explore_go, room1real, office, corridor door, pproom follow_to_table, and follow with the robot-eyes person.
- A 23-job dev set run twice on the desktop: **56/56 rows identical**.
- The first Spark baseline had **206/927 jobs stall**. The first EGL render took more than 1.5 s on the loaded host,
  the runner was detached, and sim time ran away.
- Fixed: a runner waiting on a future or on `Thread.start` is never a stall. After that, 9 jobs still stalled in
  `Thread.start`; the fix to that re-ran them with 0 stalls.

**Baseline** (`results/nav_simbench/sim2-infra/baseline_card.{json,md}`): current g2-runtime nav code, `test_v1` ×
3 repeats, lock-step.

| bucket | ran | success | contacts | run-overs | phantom / 50 m | wiggles / m | following |
|---|---|---|---|---|---|---|---|
| all | 1488 | 0.29 ±0.02 | 176 | 37 | 1.61 ±0.92 | 0.33 ±0.04 | 0.37 |
| goto | 1224 | 0.31 ±0.02 | 169 | 37 | 0.72 ±0.13 | 0.23 ±0.01 | - |
| follow | 93 | 0.25 ±0.05 | 0 | 0 | 4.3 ±6.1 | 1.32 ±0.29 | 0.46 ±0.01 |
| doorway / tight | 30 / 36 | 0.00 / 0.50 | 0 | 0 | 6.5 / 24.5 | 0.33 / 0.20 | - |
| giveway | 12 | 0.92 | 0 | 0 | 0 | 0.16 | - |
| explore_go | 33 | 0.06 | 0 | 0 | 0 | 0.39 | - |
| follow_to_table (pproom, Mac) | 60 | 0.00 | 7 | - | - | - | 0.23 |
| room1real (map 4) | 27 | 0.89 | 0 | 0 | 1.3 | 0.43 | - |
| floor=glossy / dark / carpet | 264 / 105 / 225 | 0.20 / 0.31 / 0.30 | 82 / 41 / 14 | 17 / 0 / 2 | | 0.28 / 0.24 / 0.52 | |

- The hard bars fail: 176 contacts (lobby 68, proc2 50, cafe 25: glass, thin legs and dark boxes, as sim2-world
  found) and 37 run-overs.
- These soft bars fail: goto success, follow `following`, phantom stops, and wiggles.
- Of the goto rows, 385 of 1224 end `unseen`: the look never names the station.
- follow and giveway are `skipped` in 117 jobs each ("no open line from home" in the cluttered worlds): a task
  start rule to loosen next.
- The 87 hard-bar failures are in the failure bank.

**Search** (desktop, 4 workers).
- Old sources: 48 episodes in 744 s, 17 failing, 26 banked.
- sim2-world knobs: 32 episodes in 319 s, 11 failing, 17 banked. CMA-ES pushed the knobs to severity 0.97, dark share
  0.48 and narrow doors 0.68 m.
- That is too few generations to show CMA beating random: each candidate also draws a random room, so the objective
  is noisy. Run hundreds of episodes, or fix the room per CMA run.
- Bank: 130 failures. 107 are auto-classed `real_bug` (contacts, run-overs, phantom stops, false holds) and 23
  `unclassified`.

## Tests

- `tests/test_sim_clock.py`:
  - pins the wall clock: s/speedup, FakeWorld's default timer, and `_call`'s sleep;
  - pins the robot-path defaults (`time.monotonic`, `ev.wait`, `time.sleep`);
  - lock-step: the same trace twice, 100 sim s in < 5 s, a SimLock held across a sim wait, and patches removed on
    close.
- `tests/test_simcard.py`: buckets, bars, phantom rate, the CI and the gate, split disjointness and the house holdout,
  the bank round trip and classification, the stop counter, and stalled rows dropped.
- Results: `scripts/lint.sh` ok; `import_edges` ok; quick tests (before the second merge) 632 passed, 2 failed.
  - The 2 failures are `test_nav_arrive::test_the_1215_home…` and `test_explore::test_drive_path…`.
  - They fail the same way on an untouched g2-runtime checkout under Mac load ("measured 0.94–1.21 m/s, over 1.25 x
    the vendor's 0.7 m/s"): the wall-clock flakiness this clock removes.

## Guesses and caveats

- **Lock-step means zero compute time.** Our code's own ms no longer cost sim time; at 4x wall they cost 4x.
  - Command latency (0.15 s) and the head lag are still modelled.
  - A change that makes a loop slow will not show here: watch the `budget` ms instead (they are still wall
    `perf_counter`).
- `time.time` / `monotonic` reads are not patched. On the nav path they only feed budgets and log stamps, plus
  follow_head and the LiftWorker, which the bench doesn't use.
- Phantom-stop bands and the failure auto-classes are guesses; check a bank entry before acting on it.
- The generator hash moves with any edit to the room / world modules. A frozen set then warns (`check`); re-freeze
  deliberately (`test_v2`), never silently.

## Open issues

- Ship the G2 model to the hosts: a rebuild needs third_party/genie_sim_robot_model; the Mac's g2.xml has an
  absolute meshdir. Until then follow_to_table runs on the Mac only.
- follow and giveway skip 117 / 117 jobs in the worlds ("no open line from home"): their start rule needs the
  adaptive treatment doorway got.
- The auto-classifier is coarse. A person should look at the 23 `unclassified` and a sample of the `real_bug`
  entries.
- The CMA search needs a fixed room per run, or many more episodes, before it beats random search.
- The failing quick tests (`test_nav_arrive` 1215 home, `test_explore` drive_path) are wall-clock flaky on base as
  well. They could move to `Lockstep`.
