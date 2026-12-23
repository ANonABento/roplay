# Our own go_to, round 2 (sim2-ownnav2, 12-22)

Branch `sim2-ownnav2` (g2-runtime af0b33b1 merged). Everything is behind `ROPLAY_NAV_OWN=1` (default off). The only
change on other paths is one flagged hook in `real_nav_replan._replan_loop` (`step.own_checks`: no hold gap and no turn
guard for our step) and one line in `simbench_world.Rig` (`d.own_static`, read only by own_goto).

## What changed

1. **Swept check along the commanded motion** (`own_watch.py`). The footprint (+3 cm, arm width) is swept along the
   commanded (v, w) to a standstill: latency, two sweeps, braking. It is checked against raw LiDAR points (whole-body
   band, self-masked) plus the floor watch's low points. 4 points hold.
   - It falls back to half speed, then turn only, then drive only, then stop.
   - What held it is marked for the planner.
   - The loop's watch now looks along our arc (`goto2.arc_fn`), with a band for the speed we command.
   - Square-up: the MPPI's heading term is weighted ×5 when a rollout passes within 15 cm.
2. **Static layer** (`own_static.py`):
   - The bench uses the fake vendor's map (`plan_house`; beyond the rooms counts as occupied).
   - On the robot it reads `$ROPLAY_NAV_OWN_MAP` (map files, simbench_room1's reader).
   - A coarse route on the map picks the window's goal for places past 8 m.
3. **Self-mask** (`own_selfmask.py`): the G2 FK body voxels in the drive posture (hips_crouch, or chest_upright with
   `ROPLAY_DRIVE_POSTURE=1`), dilated 6 cm, plus the chassis +5 cm. This replaces the widened boxes, for the map and
   for the swept check.
4. **Leg time** comes from the speed the clearance allows along the field, plus turns: 3× the estimate + 30 s. A leg
   also ends after 25 s without progress, counted per field.
5. **Other fixes found in the bench:**
   - `local_map3d.HIT_MIN` 2→3. The realistic LiDAR's mixed edge points left count-2 specks on open floor: 88 % of
     false voxels on proc 20001, 5–8 % of true ones.
   - 4-connected start labelling, so the start never sits in an unreachable set ("no way" with the way open).
   - `CRAWL_V` 0.05 m/s with any room past the margin. Before, the base stood still in a 0.86 m gap.
   - Sticky planner cells for 3 s. The field had flipped between a gap and a detour on every replan.
   - The polar pose law near a goal with a heading.
   - The regulator aims at the field's root when the goal is unreachable. It had crawled through a 0.70 m door the
     field had refused.
   - Seen-floor turn veto: the planner skips turns the loop would hold, and asks the gaze to glance at them (at most
     1/s).
   - Reverses only along the trail (backing.py's rule).
   - No creeping inside the margin: the old 1 cm/tick allowance crept a front corner into walls.
   - Lead-in 0.45→0.25 m, so `_aim` finds the face. A straight 0.5 m run-in stage comes before it.
   - A failed leg within 0.6 m and 8° of the lead-in hands over to the final approach.
6. **Off by default:** `MEM_CHECK` (the swept check on the planner's own cells). At 4.5 cm it held most planned moves
   (6/63). At 2 cm it did not help.

## Gate: same-host paired A/B (FAIL)

**Setup:** 53 test_v1 goto jobs (5 per source, room1real ×3, and the cluster-1/4 seeds lobby 20009/20013, proc 20051,
cafe 20009, corridor 20013), repeat 0. Each job's today and own rows were run on the same host: Spark 36 jobs, desktop
17. That gives 159 paired gotos, 108 driven.

**Results (today → own):**

| | today | own |
|---|---|---|
| success | 38 | **18** |
| contacts (rows) | 22 (18) | 8 (6) |
| body contacts | 3 | 0 |
| run-overs | 12 | 4 |
| false holds | 15 | 2 |
| wiggles/m | 0.22 | **7.8** |
| phantom stops / 50 m | 0 | **5.5** |

**Per source (success, today → own):**
- cafe 3→0, corridor 6→3, lobby 3→2, office 1→0, proc 2→1, proc2 1→1
- procthor 5→1, procthor2 4→4, room1real 8→3, warehouse 5→3

**Cluster seeds:** today had 11 contact rows on 18 gotos; ours had 2 (cafe 20001). Ours reached none of the 18.

**Own failures:** 49 "no progress for 25 s" (about half mid-route in clutter, half within 0.6 m of the lead-in), and 12
time limits. Evidence: `results/nav_simbench/sim2-ownnav2/gate_{today,own}_card.json` and `gate_summary.json`.

**Earlier rounds** (own vs the Spark baseline's r0, 97 driven, not same-host):
- r1: 29/37, 6 contacts vs 23
- r3: 34/37, but 55 contacts, mostly the final approach's unguarded trims after a handover from 1 m
- The final config: 18/38

The rounds swung ±15 with each change. Single dev rooms (proc 20006, procthor 20066) went from 4/9 to 6/6, which did
not carry over to the set.

**Verdict:** ROPLAY_NAV_OWN stays off. Follow and give-way were not moved onto the planner, because the gate did not
pass.

## Per-tick cost

These are wall times on Spark and desktop cores with 4/2 workers, from 108 legs:
- Whole own tick: p50 18.8 ms, p95 32 ms, max 79 ms.
- Map insert: 10.5 ms p50. Swept check: 2.5 ms. Field: about 2–10 ms every 0.5 s.

**Thor estimate (GUESS, 1–1.5× these cores):** p50 19–28 ms and p95 32–48 ms of the 100 ms tick. That is 0.2–0.3 of
one of the 3 cores, on top of the loop. The map insert is the one to move to the GPU first.

## Tests

- New: `test_own_watch.py` (6) and `test_own_static.py` (3, including the self-mask).
- `test_own_planner.py` +3: polar arrival, veto, crawl.
- `test_local_map3d.py` updated for HIT_MIN 3.
- own/map3d/replan/goto2/goto3/giveway2/simcard: 90 passed.
- `lint.sh` ok, `import_edges` ok.
- `quick_test.sh`: 1 failure, `test_real_g2::…grip_in_the_tube`. This is the known Mac-load flake, unrelated.

## Open issues and next steps (in order)

1. **Wiggle (7.8/m) and phantom stops.** The MPPI's per-tick command is noisy, and the checks round it hold it often.
   Next: a deterministic tracker on the field's path (pure pursuit + turn-in-place), with the MPPI only as a fallback.
   Also smooth the command, e.g. WzFilter-style.
2. **Arrival with a heading near furniture.** The seen-floor rule refuses most turns there. Use the omni base: (v, vy,
   w) in the planner. The approach already drives sideways.
3. **Mid-route stalls in clutter:**
   - The window map's narrow gaps flicker.
   - BASE_R/MARGIN are GUESSes.
   - Plan on the static layer + live, with more inflation (like the vendor's 0.85 m cost).
4. **The final approach's unguarded heading trims** (<10°) put front corners into furniture after a far handover.
5. **Bench:**
   - Today and own rows were from different runs of the same host. A same-run A/B would remove the remaining
     run-to-run noise.
   - The fake vendor's map = truth (`plan_house`), so the static layer is optimistic.

**Guesses:** every planner weight; SWEEP_MARGIN, MIN_HITS, PAD, STICKY_S, PRE_BACK, HANDOFF_*, TIME_K; the Thor
factor. The sensor models are sim2-realism's published or guessed ranges.
