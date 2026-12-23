# Ping pong robot path, part 3: the missing middle zone, and the smooth glide's aborts (pp-robotpath3, 12-22)

Branch `pp-robotpath3` (from g2-runtime 73d2b279). Twin and tests only: the robot was not used. Evidence is in
`results/pp_1222/pp-robotpath3/`.

## Report

**1. `KeyError: 'middle'` (fixed).**
- **The seed is 73** (P2 base, grip B in the sleeve, cap 1.5, either glide profile).
- **Why it had no zones:** in setup, the twin's right gripper (with the paddle) came to rest on the counter of the
  generated booth, `table_counter`. SimRobot builds a random fast-food booth for every seed, and here its base starts
  13 cm forward. The arm therefore never reached the travel tuck: j4 was +0.31 against a wanted −0.43. The torso
  stance was also off (body_joint2 0.60 against 0.72, body_joint3 −0.26 against 0). As a result `zones_for` found no
  blade point:
  - the IK missed by 51-63 mm from the tuck;
  - 0 of 40 random IK seeds gave a zone (seed 71: 37 of 40).

  With `Rally.zones == {}`, `play_rally` → `Rally.route(q, "middle")` raised and failed the whole cell. On the robot,
  the same crash would leave the paddle arm frozen in place.
- **Fix: a refusal, not a crash.** The robot path changes only in this case; with a zone present nothing changes.
  - `routine.no_zone()` is the refusal.
  - `Rally.route` to a missing zone returns `(None, out_of_reach "no middle zone: …")`.
  - `Rally.zone_q` returns None for a missing zone.
  - `rally_play.ready_pose` returns None when nothing is cached and there is no middle zone.
  - `play_rally` refuses before anything moves. This is the new `_start_refusal`, which also holds the old cap and
    person checks, unchanged.
  - The twin's `mount.install_route_fallback` does not detour around a missing zone.
  - The two "middle zone pose" IK re-seeds (`mount.ready_follows_mount`, `robot_play.ready_for_robot`) skip a None
    seed.
- **`rally_eval`:** a seed with no zones is not played. It is reported as `summary.setup_failed`, for example
  `{"73": "no middle zone …; robot touching table_counter"}`, and left out of `per_seed`. `per_seed_min` is None when
  no seed played.
- **Unchanged elsewhere:** on the seeds that did not crash, the results are bit-identical to pp-robotpath2's
  scorecard jsons. That covers seeds 2 and 13, both cells, both glide arms (8 of 8 seed-cells: same rallies, same
  ball outcomes; `regression_seeds_2_13_vs_pp-robotpath2.txt`). Seed 71 is also identical before and after the fix.

**2. Does `smooth` raise clearance aborts?**
- **No: the 19 vs 10 was noise.**
- **Setup:** paired seeds, P2 base (`rally_scorecard_base.sh` arguments), cap 1.5, gentle and dm, 30 balls per run,
  one seed per process. The new runs used 49 seeds:
  - 41-293, primes, except 73;
  - desktop (2 cores) and Mac (2 workers).

| set | balls / arm | minjerk aborts /1000 (95 % CI) | smooth | paired Δ /1000 (± SE) | seed bootstrap 95 % | exact p |
|---|---|---|---|---|---|---|
| old (pp-robotpath2, 10 seeds) | 600 | 16.7 (8.0-30.7) | 31.7 (19.1-49.5) | +15.0 ± 6.2 | +1.7 … +30 | 0.14 |
| **new (49 seeds)** | 2940 | **24.1 (18.9-30.5)** | **24.8 (19.5-31.2)** | **+0.7 ± 3.2** | −5.1 … +6.5 | 0.93 |
| all (59 seeds) | 3540 | 22.9 (18.2-28.4) | 26.0 (20.9-31.9) | +3.1 ± 2.9 | −2.5 … +8.5 | 0.45 |

- **Clean returns** (all 59 seeds): 55.45 % against 55.34 %, paired −0.11 ± 0.70 points.
- **Faults:** 0 and 0.
- **Abort kinds** (all seeds), minjerk against smooth:
  - gate refusals ("min 12"): 35 and 34;
  - in-swing "dropping" stops: 46 and 58 (p = 0.28).
- **Hits before the abort:** both arms peak at 1 hit (49 and 53).
- **In the glide:** none.

**Why the glide can't drive in-rally aborts:**
- `Rally.glide` runs once per point, before READY (`rally_play.play_rally`). Between balls the arm returns to ready via
  `Drive`, never via a glide.
- So the profile reaches a rally only through timing: the glide is +0.09 s, which shifts the serve, the tracker's frame
  phase and the async plans.
- The person's shot draws stay paired (each ball's speed and target are identical in both arms on the 4 seeds
  checked, 41-53).
  Even so, the robot's first stroke already differs: on seed 43, ball 0's paddle peak was 1.91 against 2.19 m/s.
- From there each arm is nearly an independent sample of the same process. That fits the paired SE (3.2) being close
  to an unpaired Poisson SE (4.1).
- **No revert recommended:** `ROPLAY_GLIDE_PROFILE=smooth` stays the default.

**Tests:**
- new: `tests/test_rally_no_zone.py` (3), which failed before the fix with `KeyError: 'middle'`. It covers the route
  refusal, `zone_q` None, and `play_rally` refusing with nothing moved (including with a preset ready pose, the
  scorecard's case).
- quick tier (`--base g2-runtime`, 57 related files + smoke): 448 passed, 3 failed.
  - `test_rally_mount::test_route_fallback…` failed on this branch: its FakeRally has no `zones`. Fixed with
    `getattr`, and it passes now.
  - `test_speed_cap::test_the_retimer…` failed on a stale local twin model with desktop mesh paths. It passes with this
    Mac's model.
  - `test_rally_stereo::test_the_robot_source_pairs…` also fails on base g2-runtime (a wall-clock stamp check, ~0.1 s
    off on the loaded Mac).
  - Targeted rerun (mount, route, safe_end, no_zone, robot_play, returns): 40 passed.
  - `test_real_g2::test_real_runs_the_rehearsed_grip…` failed once in a smoke-only run and passed in the full one
    (pick_place, untouched).
- `lint: ok`, `import edges: ok`.

**Tools:** `scripts/analysis/pp_abort_ab.py`, a paired abort A/B over rally_eval jsons. It reports aborts per 1000
with an exact-Poisson CI, the split by kind and by hits, a paired mean ± SE, a seed bootstrap, and the exact
conditional binomial test.

**Open / for the robot:**
- **A twin artefact.** The ping pong twin's SimRobot stands in a random booth. Seed 73 shows that its furniture can
  touch the arm in setup. It might do so in play on other seeds, though no fault has been seen. A booth-free scene for
  the rally twin would remove it, but would change seeds where the booth is near: re-baseline the scorecard if done.
- **On the robot:** zones come from `zones_for` at the table. If none are found, a stage now logs an out_of_reach
  refusal ("no middle zone …") instead of crashing. Re-place the robot (table_setup) if this ever happens.
