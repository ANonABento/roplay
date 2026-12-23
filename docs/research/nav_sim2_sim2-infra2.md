# nav sim round 12-22: bench infrastructure, part 2 (sim2-infra2)

Branch `sim2-infra2`, based on g2-runtime 2605b2a1. It finishes sim2-infra's open items. **No nav behaviour code changed**:
only the bench, the runner, the failure bank and the tests.

## What changed

1. **The G2 model runs on the hosts.**
   - Cause: `g2_model.load_model()` already re-points `meshdir`, so the absolute meshdir was not the real problem. The
     hosts simply had neither the built twin nor `third_party/genie_sim_robot_model`.
   - `scripts/nav_simremote.py` (`ship_model`) now rsyncs two things on every setup (incremental):
     - the vendor source, `third_party/.../robots/genie/g2` (116 MB, the input to a rebuild);
     - the Mac's built `data/twin/g2/mj<host MuJoCo version>`.
   - After the sync it rewrites the copy's `meshdir` to the host's folder, so a direct `from_file` works too.
   - It warns when the Mac's twin stamp is stale.
   - Each host now gets its own bundle file. Before, two set-ups started at once raced on a single `/tmp` bundle.
   - `--tag` defaults to `sim2-infra2`.
   - I left `g2_model.py` alone on purpose: any edit to it changes `source_hash` and makes every built twin stale,
     the Thor's included.
   - **Proof.** follow_to_table on pproom 20000/20001:
     - Spark, desktop and Mac all run it (Spark 188 jobs/h, desktop 196 jobs/h on 2 workers).
     - Re-running on the Spark gave identical rows.
     - Rows are **not identical across hosts**: the times and stops differ.
2. **follow / giveway starts** (`roplay/runtime/navigation/simbench_starts.py`, hooks `_follow_start` / `_giveway_start` in
   `scripts/nav_simbench.py`).
   - Home is tried first with the old rule (heading, then ±15° steps).
   - If home fails, the bench tries the nearest free cells on a 0.2 m lattice. The search is deterministic and draws no
     rng.
   - A second pass relaxes the clearance:
     - start and line 0.50 m instead of 0.62 m;
     - the leader's waypoints 0.55 m;
     - giveway lines of 3.0 / 2.5 m.
   - Rows started away from home get `start_moved_m`, and relaxed rows get `start_clear`. Old rows get no new columns.
   - **Pinned:**
     - `tests/test_simbench_starts.py` checks that home gives the same heading, walker start and route as `_place_walker`.
     - Re-running baseline jobs (proc 20000 follow, proc 20001 giveway) with the old and the new `nav_simbench.py` on
       the same host gave identical rows.
   - Skips went from 117 → 15 (follow) and 117 → 15 (giveway). The 15 left are rooms with no 1.5 m leg or no line at
     0.50 m.
3. **Baseline**: `results/nav_simbench/sim2-infra2/baseline_card.{json,md}` + `baseline_meta.json`.
   - Set: test_v1 × 3 repeats, lock-step. Generator **73eec2af2af0**; test_v1 still holds, so there is no test_v2.
   - Split: `jobs[0::2]` ran on the Spark and `jobs[1::2]` on the desktop. The job files are `split_*_jobs.json`.
   - Throughput on 2 workers: Spark 438 /h, desktop 542 /h.
4. **Failure bank.**
   - Rule fixes in `simbench_jobs.classify`:
     - `carried()`: a contact at t < 0.3 s with the base still is inherited from the station before. It is the bench's
       (double counted), not a real bug.
     - A follow that ran out without following is `real_bug`.
     - A goto / doorway that was blocked while the truth path is open is `real_bug`.
   - New: `bank_reclassify` and `nav_simsets.py bank-reclass <runs>`.
   - Re-classified with the stored rows: 109 matched, 17 changed.
   - I reviewed a sample of 30 entries (`kind_by: review`, with a `review` note):
     - 22 of the 30 had rows. The auto class was wrong on 3 of them: 1 unclassified follow that is a real bug, and
       2 carried contacts that are the bench's.
     - The review also moved #27 to the bench: a phantom stop that was the squeeze's mode-switch stop, success 1.
     - 8 were search rows that were not kept, so they could not be checked.
   - Bank now: real_bug 104, unclassified 16, bench/fake 11 (out of 130).

## Numbers (test_v1 × 3)

| bucket | old (sim2-infra) | new |
|---|---|---|
| all ran / success | 1488 / 0.29 | 1692 / 0.30 ±0.02 |
| contacts / run-overs | 176 / 37 | 155 / 30 |
| goto success / contacts | 0.31 / 169 | 0.31 / 140 |
| follow ran / success / following | 93 / 0.25 / 0.46 | 195 / 0.25 / 0.44, 8 contacts (new scenes) |
| giveway ran / success | 12 / 0.92 | 114 / 0.54 (home 0.92, moved 0.49) |
| follow_to_table (now Spark+desktop) | 60 / 0.00 | 60 / 0.00 (5 end `done` but off the stance; 49 blocked by the vendor check), 6 contacts |
| wiggles/m all | 0.33 | 0.47 (follow 1.32 → 1.70: the new cluttered starts) |

- **Caveat: the goto change is host noise, not code.** goto ran the same code with the same starts.
  - Spark vs the old Spark rows: 587/666 identical.
  - Desktop vs Spark: 324/645 identical.
  - So `compare` against the old card shows 216 worse and many better buckets that are mostly host noise. Compare
    only with the same host split.
- Hard bars still fail: 155 contacts and 30 run-overs.

## Top failure clusters (bank, 130 entries; examples as source:seed rRepeat station)

1. **Drives into furniture** (33): lobby:20002 r0/r1 shelf, lobby:20004 r0-2 shelf, cafe:20003 r0/r1 table,
   corridor:20013 r0 shelf. Speeds were 0.2–0.7 m/s in glass, dark or glossy worlds: an obstacle that is not seen.
2. **Held / blocked with the truth path open** (19, false holds): many doorways (proc:2096, procthor:3496), cafe:4150
   conveyor belt.
3. **Bench: carried-over contact** (18): lobby:20004 r0-2 table, lobby:20013 r0-2 table, proc2:20002 r0-2 shelf.
   The scorecard still counts them, about 18 of 155.
4. **Turns in place at the vendor's rate (w = 1.0, v = 0) into furniture or a low box** (13 + 6): cafe:20000 r2 conveyor
   belt, lobby:20009 r2 shelf, proc:20051 r0 table, cafe:20001 r0 table.
   - The fake vendor's turn-on-the-spot (`_navi`, `turning_first` and the final turn) checks no swept footprint.
   - So this may be a fake-vendor artefact, or a real gap. It needs a call.
5. **Drives into a low box** (14): lobby:20013 r0/r1 shelf, cafe:20009 r0 shelf.
6. **Follow boxed in / lost** (8): proc2:7077, corridor:3016, proc2:4686.

## Tests

- `tests/test_simbench_starts.py`: 9 tests (fake grid plus three procedural seeds pinned to the old rule).
- `tests/test_simcard.py::test_classify_carried_contact_and_review_rules`.
- Related tests: 60 passed.
- `scripts/lint.sh`: ok. `import_edges`: ok.
- `quick_test.sh`: 19 passed, 1 failed. The failure is `test_real_g2::…grip_in_the_tube`, which passes alone (Mac load),
  and is not related.

## Guesses and open items

- **Guesses:** the relaxed clearances (0.50 m / 0.55 m), the `CARRIED_T` of 0.3 s, and the review verdicts.
- Rows differ across hosts. A host column, or a card per host, would make `compare` honest.
- Spark-vs-Spark rows were also 12 % different from the old baseline, cause unknown: merged code, or host load
  through the EGL watchdog?
- The scorecard counts carried contacts twice. Fixing the Monitor (no new contact at segment start) changes the hard
  bar; that needs agreement first.
- Turn-in-place sweep: check it against the real vendor before tuning our code.
- The new baseline's failures are not yet banked: `nav_simsets.py bank-add` on the two run files, which are in the
  scratchpad and not committed.
