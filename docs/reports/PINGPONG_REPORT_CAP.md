# Ping pong run 4 (2026-12-06/07): speed-cap sweep + rally renders (twin + offline only)

Branch `pingpong`, not pushed. **Nothing touched the robot**: no ssh / scp, no hardware, no motion. The robot profile's
`control:` block (0.3 rad/s) is unchanged; every cap above 0.3 rad/s is a labelled twin parameter
(`rally_eval.py --cap` -> `RallyTwin(vel_override=)`). No shared safety code changed (`roplay/robot/safety.py`,
`motion_gate.py`, `real_g2.py`, gate code, `swing.check_plan`, the self-body check); no config / CLAUDE.md / permission
edits. The one change near the planner is a robustness fix in `roplay/rally/swing_lib.py`: an empty swing library is
refused instead of cached (see "Found on the way"). Rally tests: **139 passed** (`MUJOCO_GL=egl pytest -q tests/test_rally_*.py`, 9.5 min on an idle machine; 135 at the start of the run + 4 new in `tests/test_rally_cap.py`).

## Headlines

| question | answer (twin, published physics, today's stack = the P2 configuration) |
|---|---|
| What does each cap step buy? | Gentle feed, 3 seeds x 30: **0.3: 20% -> 0.5: 19% -> 0.75: 28% -> 1.0: 56% -> 1.5: 59% -> 2.0: 58% -> 3.0: 56%**. DeepMind shots: 27 / 27 / 44 / 47 / 51 / 44 / 43%. **The step that matters is 0.75 -> 1.0** (gentle x2). With today's settings nothing gains above 1.0. 10 seeds: 1.0 = 55.3% gentle (worst seed 33%) / 48.3% DM; 2.0 = 55.7% (43%) / 46.7% (30%). |
| Why the plateau? | Not reach and not the cap. On the *same balls* the cap study's bound says 99-100% are returnable from 1.0 rad/s. The losses are the planner (no stroke found, mostly "run-up: not enough time" from a ready pose picked for 1.0), contacts that go into the net or wide, a few swing-and-misses, the profile's 6.5 m/s fast-ball rule, and from 1.5 up **safety aborts**: the measured-paddle watch stops follow-throughs that dip toward the table (gentle, 10 seeds: 12 at 1.0 -> 48 at 2.0 of 300 balls). Counts below. |
| A cheap per-cap retune? | **Yes, above 1.0: a ready pose picked per cap** (run 2's study re-run at each cap; labelled `ready_c<cap>.json`, the library still from the P2 pose). **2.0 rad/s, 10 seeds: 69.0% gentle (worst seed 57%) / 57.7% DeepMind (47%)** vs 55.7 / 46.7% with the 1.0 pose. 1.5: 62.3% (33%) / 53.3% (40%). 3.0 (3 seeds): 67.8 / 51.1%. At 0.75 it is worse (31 / 39 vs 28 / 44%): keep the 1.0 pose there. All 0 faults. |
| What the arm uses (twin) | Peak joint speed tracks the cap (28% of the URDF limit at 1.0, 53% at 2.0). Peak motor torque (actuator + gravity) worst on joint 4: **55% of its 35 N*m at 1.0, 73% at 2.0, 82% at 3.0**; 0 ticks at the torque limit. Peak acceleration 27 / 43 / 50 / 66 rad/s^2 at 1.0 / 1.5 / 2.0 / 3.0. **Lag behind the command: 77 mrad at 1.0, 112 at 1.5, 144 at 2.0, 178 at 3.0** (the 100 mrad line is crossed between 1.0 and 1.5). |
| Braking / person margin | Blade travel to a stop from the worst moving tick: **25 rad/s^2: 3.1 / 6.0 / 9.3 / 11.5 cm; 5 rad/s^2: 15.5 / 30 / 46 / 59 cm** at 1.0 / 1.5 / 2.0 / 3.0. With 5 rad/s^2, stop poses would break the gate from 2.0 up (21 ticks at 2.0, 29 at 3.0; 0 at <= 1.5; 0 at 25 rad/s^2 anywhere). The paddle's farthest corner stays 0.937 m from the shoulder up to 2.0 (16 cm inside the 1.1 m person rule) and reaches 0.99 m only at 3.0 with 5 rad/s^2 braking (11 cm). |
| Robot-day target | **P2: 1.0 rad/s** (the only big step; lag < 100 mrad; 0 gate breaks even at 5 rad/s^2). **P3 / the next step: 1.5, then 2.0 with the per-cap ready pose**, each only if the measured braking is >= ~10 rad/s^2 and the measured lag at the step stays under 100 mrad (2.0 needs both). 3.0 buys nothing over 2.0. Details in "What raising the cap needs". |
| Renders | 5 clips (MP4 + GIF + contact sheet) in `docs/research/ping_pong_renders_1207/`: a 0.3 rad/s topspin block, 1.0 and 2.0 gentle (+ 2.0 retuned), and 1.0 with the sim v2 hitter, a small crowd and photo walls. |

---

## Stage 1 -- the cap sweep

**Set-up.** `scripts/rally_cap_sweep.sh` -> `rally_eval.py --mode lowcap --contact published --predictor spin --spin-prior dm
--ready docs/research/ping_pong_run2_1206/ready_p2_c1.0.json --spread 0.15 --diag`, i.e. today's stack exactly as P2 was
measured: the low-cap stroke, the P2 ready pose, the `dm` spin prior, plans at 0.93 of the cap, acceleration limit 25
rad/s^2. Command cap = `--cap` (0.3 = the profile, no override). Gentle feed (twin person, +-15 cm about the middle) and
DeepMind human shots aimed at the robot (CC-BY 4.0). 3 seeds (2 / 7 / 11) x 30 balls. At 1.0 and 2.0 also 10 seeds (2 7 11 3
5 13 17 19 23 29; runs are deterministic per seed, so the 3-seed rows are those seeds of the 10-seed runs; the 1.0 10-seed
gentle run reproduces run 3's 55.3% exactly). Raw: `out/ping_pong/cap_1207/` (not committed); tables and per-cap summaries:
`docs/research/ping_pong_cap_1207/{tables.md, summary.json, tables_ready.md, summary_ready.json}`.

New instrumentation (`--diag`, `roplay/rally/arm_dyn.py`, read-only):
- per tick: each arm joint's measured speed, acceleration (10 ms differences), the actuator torque and **motor torque =
  actuator + gravity** (the twin carries gravity by gravcomp outside the actuator, so the actuator alone under-reports a
  real motor), ticks at the URDF effort, the worst joint's lag behind its command, the farthest paddle corner from the
  shoulder;
- braking (assumed): from every moving tick, each joint brakes at 5 or 25 rad/s^2 (q + qd|qd|/2a): the blade's travel, the
  stop pose's reach from the shoulder, and whether the rally gate (no margin) still clears the stop pose;
- **why each missed ball was missed**: the rally's own ending for that ball + the cap study's bound for that exact shot
  (`CapStudy.verdict`, perfect prediction, reacting from the ready pose 0.27 s after the hit). First match wins:
  `too_fast` (the profile's 6.5 m/s rule held the arm) / `out_of_reach` (no reachable point from this stance) / `cap_bound`
  (even the bound needs more cap) / `aborted` (a safety layer ended it) / `no_swing` (the bound says this cap could, the
  planner found no stroke) / `missed` (swung and missed) / `net_or_wide` (touched, didn't land).

URDF limits (vendor `g2_crs_omnipicker.urdf`, right arm joints 1-7; checked by `tests/test_rally_cap.py`): velocity 3.9 /
3.9 / 3.6 / 3.6 / 4.7 / 4.7 / 4.7 rad/s; effort 108 / 108 / 35 / 35 / 18 / 18 / 18 N*m.

### Returns per cap (today's stack)

| cap rad/s | gentle, 3 x 30 | seeds 2 / 7 / 11 | gentle, 10 seeds (worst seed) | bound on the same balls | DeepMind, 3 x 30 | seeds | DeepMind, 10 seeds (worst) | bound | faults | safety aborts (rallies, gentle / DM, 3 seeds) |
|---|---|---|---|---|---|---|---|---|---|---|
| **0.3 (profile)** | 20.0% (18/90) | 23 / 27 / 10 | | 0.0% | 26.7% (24/90) | 27 / 27 / 27 | | 5.6% | 0 | 0 / 0 |
| 0.5 | 18.9% (17/90) | 23 / 23 / 10 | | 8.9% | 26.7% (24/90) | 27 / 27 / 27 | | 51.1% | 0 | 0 / 0 |
| 0.75 | 27.8% (25/90) | 17 / 37 / 30 | | 90.0% | 44.4% (40/90) | 37 / 50 / 47 | | 86.7% | 0 | 0 / 0 |
| **1.0** | 55.6% (50/90) | 67 / 63 / 37 | **55.3% (33%)** | 98.9% | 46.7% (42/90) | 40 / 57 / 43 | **48.3% (37%)** | 96.7% | 0 | 2 / 1 |
| 1.5 | 58.9% (53/90) | 57 / 67 / 53 | | 100% | 51.1% (46/90) | 47 / 50 / 57 | | 100% | 0 | 8 / 5 |
| **2.0** | 57.8% (52/90) | 63 / 60 / 50 | **55.7% (43%)** | 100% | 44.4% (40/90) | 30 / 50 / 53 | **46.7% (30%)** | 100% | 0 | 14 / 10 |
| 3.0 | 55.6% (50/90) | 67 / 60 / 40 | | 100% | 43.3% (39/90) | 40 / 47 / 43 | | 100% | 0 | 16 / 9 |

0 faults in every run (`robot.health()`); min paddle-over-table clearance >= 15.3 cm, paddle-to-net >= 1.0 m in every run
(sweep and retune). Longest rally (10 seeds): 8 at 1.0 (gentle and DM), 7 / 5 at 2.0; 8 / 8 at 2.0 with the per-cap ready pose. Binomial noise at 90 balls is about +-5 points, at 300 about +-3.

**At 0.3 and 0.5 the stack plans (almost) no strokes**: the returns are the held paddle at the ready pose (contact paddle
speed 0.00 m/s). The bound column there is lower than the twin's returns because the bound only counts the swing
library's faces with a landing margin. A held paddle at another face can still bounce a gentle ball back by luck. P1 (block
the called zone's drive) remains the 0.3 rad/s game: 65.6% attack / 60.0% DeepMind (run 2).

### Why returns plateau above 1.0 (missed balls, 3 seeds x 30 each)

| cap | shots | too_fast (6.5 m/s rule) | out_of_reach | cap_bound | aborted (safety) | no_swing (planner) | missed | net_or_wide | returned |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | gentle | 0 | 0 | 72 | 0 | 0 | 0 | 0 | 18 |
| 0.5 | gentle | 2 | 0 | 67 | 0 | 2 | 0 | 2 | 17 |
| 0.75 | gentle | 2 | 0 | 6 | 0 | 21 | 16 | 20 | 25 |
| 1.0 | gentle | 3 | 0 | 1 | 2 | 11 | 11 | 12 | 50 |
| 1.5 | gentle | 1 | 0 | 0 | 6 | 16 | 1 | 13 | 53 |
| 2.0 | gentle | 1 | 0 | 0 | 14 | 14 | 0 | 9 | 52 |
| 3.0 | gentle | 0 | 0 | 0 | 15 | 13 | 1 | 11 | 50 |
| 1.0 | DeepMind | 4 | 0 | 2 | 1 | 15 | 14 | 12 | 42 |
| 2.0 | DeepMind | 5 | 0 | 0 | 9 | 15 | 8 | 13 | 40 |
| 3.0 | DeepMind | 4 | 0 | 0 | 9 | 18 | 8 | 12 | 39 |

10 seeds, gentle, 300 balls: **1.0**: no_swing 51, net_or_wide 37, missed 25, aborted 12, too_fast 6, cap_bound 3. **2.0**:
aborted 48, net_or_wide 38, no_swing 37, too_fast 5, missed 5.

Reading it:
1. **Out of reach from one stance: 0** for this feed. The person aims within +-15 cm of the middle, and every ball passes a
   reachable point. Real people spread wider: the cap study's mixed and DeepMind (un-aimed) sets are only 76-77% reachable
   from this stance (below), and that is the ceiling no cap moves.
2. **The cap stops binding at ~1.0**: `cap_bound` falls from 72 (0.3) to 6 (0.75) to 1 (1.0) to 0.
3. **Above 1.0 the planner is the limit, then safety.** `no_swing` stays at 13-16 per 90 from 1.0 to 3.0. The planner's
   rejections are dominated at every cap by "run-up: not enough time at this cap" (6-9 k calls a run). The stroke has to reach
   its backswing pose from the ready pose under the 25 rad/s^2 acceleration limit, and that pose was picked for 1.0. This is
   "tuned for another speed", and the retune below confirms it.
4. **Safety aborts grow with the cap** (gentle 10 seeds: 12 at 1.0, 48 at 2.0). They are the rally's measured-paddle watch
   ("paddle 23-35 cm over the table and dropping; stopped smoothly"): the layer is working, the rally ends, no fault. Their
   source is the arm's **lag** (144 mrad at 2.0). The measured follow-through runs below the planned one, which
   `check_plan` cleared with its margin. The planner (stop higher / earlier) and the controller (lag) should change, not the
   watch.
5. **Contact and prediction** (`net_or_wide` + `missed`, 23 / 90 at 1.0 gentle) stay roughly constant with cap. They need
   the measured rubber / table (R1) and the eye's real noise, not speed.

### Upper bound (cap study) vs the twin

`scripts/rally_cap_study.py --dm ... --ready <P2 pose>` (new `--ready`; default-ready run beside it), perfect prediction,
reacting from the ready pose; 365 balls: 6 synthetic kinds x 40 + 150 un-aimed DeepMind hits (wider than our aimed feed).
Files `out/ping_pong/cap_1207/cap_study_{p2ready,default}.json`.

| cap | bound, all 365 (P2 pose / default pose) | bound, gentle kind | bound, DeepMind un-aimed | twin, gentle (today) | twin, gentle (per-cap ready) | twin, DeepMind aimed (today / per-cap) |
|---|---|---|---|---|---|---|
| 0.3 | 4 / 1% | 0% | 0% | 20% (held paddle) | -- | 27% |
| 0.5 | 12 / 7% | 10% | 8% | 19% | (no strokes to pick from) | 27% |
| 0.75 | 36 / 35% | 55% | 24% | 28% | 31% | 44 / 39% |
| 1.0 | 52 / 47% | 82% | 36% | 55% (10 seeds) | = today | 48% (10 seeds) |
| 1.5 | 65 / 57% | 93% | 54% | 59% | 62% (10 seeds) | 51 / 53% (10 s.) |
| 2.0 | 69 / 63% | 93% | 63% | 56% (10 seeds) | **69% (10 seeds)** | 47 / **58%** (10 s.) |
| 3.0 | 72 / 69% | 93% | 69% | 56% | 68% | 43 / 51% |

The ~70% plateau from 1.5 rad/s holds (65-72%). Reachable from one stance: 76% of all balls, 95% of the gentle kind,
77% of DeepMind hits; slow feeds (4.2-5 m/s) 23% (they die before the robot standing 0.6 m back). On our aimed feed the
twin reaches 2/3 to 3/4 of what the bound allows; after the retune the gap at 2.0 is planner + contact + safety aborts.

### The per-cap retune: a ready pose per cap (labelled setting)

`scripts/analysis/lowcap_ready.py --cap <c>` (run 2's study, unchanged) -> `out/ping_pong/cap_1207/ready/ready_c<c>.json`.
It plans 60 gentle balls on the true flight at that cap and picks the backswing pose most strokes reach in time. The rally
waits there; the swing library (a reach map) is still built from the P2 pose (`rally_eval.py --lib-ready`, new; see "Found
on the way" for why). Each pick passes the gate with FAST_MARGIN and the position rules at load, as `--ready` always did.

| cap | blade at the picked ready pose (table frame, m) | strokes reaching their backswing in time (perfect prediction): default pose / pick |
|---|---|---|
| 0.5 | -- (the planner makes no strokes at 0.5 even on the true flight) | -- |
| 0.75 | (-1.342, -0.042, 0.276) | 10% / 38% |
| 1.0 (P2, run 2) | (-1.349, -0.026, 0.279) | 14% / 51% |
| 1.5 | (-1.435, 0.017, 0.263) | 20% / 71% |
| 2.0 | (-1.512, 0.069, 0.238) | 34% / 85% |
| 3.0 | (-1.472, 0.075, 0.263) | 41% / 88% |

Faster caps want the paddle further back and lower (a longer backswing the arm can now afford).

| cap | gentle: 1.0 pose -> per-cap pose | worst seed | DeepMind: 1.0 pose -> per-cap pose | worst seed | aborts (gentle) | lag max mrad | worst torque |
|---|---|---|---|---|---|---|---|
| 0.75 (3 seeds) | 27.8 -> 31.1% | 17 -> 30% | 44.4 -> **38.9%** | 37 -> 33% | 0 -> 2 | 56 -> 62 | 44 -> 48% (j4) |
| 1.5 (3 seeds) | 58.9 -> 68.9% | 53 -> 60% | 51.1 -> 54.4% | 47 -> 50% | 8 -> 13 | 112 -> 111 | 63 -> 61% |
| **1.5 (10 seeds)** | -- -> **62.3%** | 33% | -- -> **53.3%** | 40% | 41 | | |
| 2.0 (3 seeds) | 57.8 -> 72.2% | 50 -> 67% | 44.4 -> 52.2% | 30 -> 47% | 14 -> 12 | 144 -> 135 | 73 -> 68% |
| **2.0 (10 seeds)** | 55.7 -> **69.0%** | **43 -> 57%** | 46.7 -> **57.7%** | **30 -> 47%** | 48 -> 36 | | |
| 3.0 (3 seeds) | 55.6 -> 67.8% | 40 -> 63% | 43.3 -> 51.1% | 40 -> 37% | 16 -> 18 | 178 -> 185 | 82 -> 84% |

0 faults in every retune run. With the per-cap pose, `no_swing` at 2.0 gentle drops from 14 to 5 per 90. The remaining
losses are safety aborts (9-17 per 90), contact (`net_or_wide`), misses and the 6.5 m/s rule. **Verdict:** clearly better
from 1.5 up (2.0: +13 gentle / +11 DM over 10 seeds, worst seed +14 / +17 points); worse at 0.75 (DM -6). Keep it as a
labelled per-cap setting, not a new default. Table: `docs/research/ping_pong_cap_1207/tables_ready.md`.

### What the arm uses (today's stack; the gentle and DeepMind runs together)

| cap | peak joint speed (worst joint, share of its URDF limit) | peak accel rad/s^2 | peak motor torque (worst joint, share of URDF effort) | ticks at the effort limit | lag behind command, max / p99 (mrad) | paddle peak in play / contact median (gentle, DM) m/s |
|---|---|---|---|---|---|---|
| 0.3 | 0.28 j1 (7%) | 6 | 9.7 N*m j4 (28%) | 0 | 18 / 18 | 0.00 / 0, 0 |
| 0.5 | 0.54 j2 (14%) | 12 | 12.7 j4 (36%) | 0 | 34 / 30 | 0.77 / 0, 0 |
| 0.75 | 0.74 j3 (21%) | 22 | 15.5 j4 (44%) | 0 | 56 / 49 | 1.30 / 0.94, 0 |
| **1.0** | 1.00 j3 (28%) | 27 | 19.3 j4 (55%) | 0 | **77 / 67** | 1.94 / 1.33, 1.28 |
| 1.5 | 1.47 j3 (41%) | 43 | 22.2 j4 (63%) | 0 | **112 / 96** | 2.52 / 1.71, 1.35 |
| **2.0** | 1.91 j3 (53%) | 50 | 25.6 j4 (73%) | 0 | **144 / 122** | 3.00 / 1.79, 1.57 |
| 3.0 | 2.62 j4 (73%) | 66 | 28.7 j4 (82%) | 0 | **178 / 156** | 3.46 / 1.85, 1.68 |

At 2.0 rad/s (gentle, 10 seeds), per joint 1-7: peak speed 1.87 / 1.63 / 1.87 / 1.88 / 1.82 / 1.76 / 1.83 rad/s (the
low-cap stroke runs every joint near the cap); peak motor torque 58.6 / 39.5 / 23.5 / 25.6 / 2.8 / 2.3 / 3.4 N*m (54 / 37 /
67 / 73 / 15 / 13 / 19% of effort). Joints 3 and 4 (35 N*m) carry the speed-dependent load; the wrist (18 N*m) is far from
its limit. Peak accelerations above the plans' 25 rad/s^2 come from the twin's joint controller catching up with a lagging
command; they are the twin's, not a measurement of the G2.

### Braking and the person-in-reach margin (assumed decelerations; today's stack)

| cap | 25 rad/s^2: stop time / blade travel max (p99) | 5 rad/s^2: stop time / blade travel max (p99) | stop poses breaking the gate (25 / 5) | per-joint coast v^2/2a at the cap (25 / 5) | farthest paddle corner from the shoulder: in play / after a 5 rad/s^2 stop | margin to the 1.1 m person rule |
|---|---|---|---|---|---|---|
| 0.3 | 11 ms / 0.0 cm | 56 ms / 0.2 cm | 0 / 0 | 2 / 9 mrad | 0.937 / 0.933 m | 17 cm |
| 0.5 | 22 ms / 0.6 (0.3) | 108 ms / 3.1 (1.6) | 0 / 0 | 5 / 25 | 0.937 / 0.935 | 17 |
| 0.75 | 30 ms / 1.6 (1.3) | 149 ms / 7.8 (6.7) | 0 / 0 | 11 / 56 | 0.937 / 0.936 | 16 |
| **1.0** | 41 ms / 3.1 (2.5) | 203 ms / 15.5 (12.6) | **0 / 0** | 20 / **100** | 0.937 / 0.936 | 16 |
| 1.5 | 61 ms / 6.0 (4.4) | 305 ms / 30.1 (22.1) | 0 / 0 | 45 / 225 | 0.937 / 0.937 | 16 |
| **2.0** | 76 ms / 9.3 (6.7) | 382 ms / 45.8 (34.1) | **0 / 21 ticks** | 80 / 400 | 0.937 / 0.938 | 16 |
| 3.0 | 112 ms / 11.5 (8.6) | 560 ms / 58.9 (44.6) | 0 / 29 ticks | 180 / 900 | 0.937 / 0.991 | 11 |

(Retuned 2.0: 25 rad/s^2 8.3 cm, 5 rad/s^2 42 cm, 0 / 0 gate breaks, margin 16 cm. Retuned 1.5 swings a little wider: corner
0.967 m in play, margin 13 cm.)

- The **static reach** never comes near the person rule: the paddle stays >= 11 cm inside 1.1 m from the shoulder even with
  slow braking at 3.0. The rule's real exposure is a person *already* inside 1.1 m (reaching over the table). Then the
  blade covers v x (watch latency) + the braking travel. At 2.0 rad/s (blade peak 3.0 m/s) that is 30 cm in a 0.1 s watch
  latency plus 9-46 cm of braking. The stage 1-2 person-watch 0.5 s silence timeout (run 2: 93 cm at 1.0) becomes ~1.5 m
  at 2.0. **Unchanged from runs 1-3, still the safety owners' call: that timeout must be <= 0.2 s before any test above
  0.3 rad/s.**
- **Gate breaks at 5 rad/s^2 from 2.0 up**: if the G2 brakes as slowly as 5 rad/s^2, a stop from a 2.0 rad/s stroke can
  carry the paddle where the gate forbids it (21 of the moving ticks). At 1.5 and below, 0 at either deceleration.
- **The joint coast vs the 100 mrad rules**: the real servo latches a STOP if a held arm moves > `REFUSE_RAD` = 0.10 rad
  (g2common), and `real_g2`'s rehearsed-path tube is `TUBE_RAD` = 0.10 rad. A gate hold at speed coasts v^2/2a per joint:
  at 1.0 rad/s that is 20 mrad (25 rad/s^2) or exactly 100 mrad (5 rad/s^2). Above 1.0 with slow braking a hold would
  routinely become a latched stop. Not a safety problem (it fails safe), but it decides whether play above 1.0 is
  usable at all.

## Stage 2 -- renders

`scripts/play_rally_clip.py` (rewritten; the old rally-mode demo is `--mode rally`): plays real twin rallies exactly as
`rally_eval` does (nothing staged), records every 10 ms tick, picks returns and a miss, and replays them in a viewing-only
MuJoCo model (G2 + table with lines and legs + ball + the real blade / handle geometry; sky, checker floor). Two cameras
side by side (**side view | behind the robot**, over its right shoulder). Ball trail (0.3 s, orange) and blade trail (cyan).
Two caption lines: cap (and whether it is the profile or a twin parameter), shot kind / speed / spin, outcome, paddle speed
at contact. 0.4x speed (every tick at 40 fps), H.264 via `imageio-ffmpeg`, GIF at 12 fps / 720 px. `--hitter` animates the
sim v2 procedural hitter (`human.synth_stroke`) on every one of the person's shots. `--backdrop` adds two photo walls (the
room strip and brick wall from the robot's own head photos, the real-photo half of the run 3 background) and a small crowd
of procedural players. Contact sheet: `scripts/analysis/render_contact_sheet.py` (the frame at each shown ball's contact).

`docs/research/ping_pong_renders_1207/` (all committed: GIFs 4.0 MB, MP4s 1.6 MB together):

| clip | what it shows | balls shown | MP4 / GIF |
|---|---|---|---|
| `c0.3_block_topspin` | **0.3 rad/s, the robot's own profile, P1 block** (twin_stand, attack mix) | topspin drive 5.8 m/s / 144 rad/s **returned** off a held paddle (0.00 m/s: a block); fast drive 7.0 m/s touched, not returned; topspin drive 6.3 m/s / 171 rad/s **returned** | 0.23 / 0.39 MB |
| `c1.0_gentle` | 1.0 rad/s (twin), today's stack, gentle feed | **returned** at 1.50 m/s; **returned** at 1.37 m/s; **missed** (swung, paddle peak 1.64 m/s) | 0.29 / 0.87 MB |
| `c2.0_gentle` | 2.0 rad/s (twin), today's stack | **returned** at 1.95 m/s; touched at 1.89 m/s, net or wide; **returned** at 1.62 m/s | 0.31 / 0.98 MB |
| `c2.0_gentle_ready` | 2.0 rad/s with the per-cap ready pose (the retune) | **returned** at 1.59 m/s; **returned** at 1.88 m/s; **missed** (swung, peak 2.46 m/s) | 0.31 / 0.89 MB |
| `c1.0_gentle_hitter` | 1.0 rad/s, seed 7, **sim v2 hitter + crowd + photo walls** | **returned** at 1.38 m/s; **returned** (held, 0.00 m/s); **missed** (swung, peak 1.62 m/s) | 0.43 / 0.96 MB |
| `contact_sheet.jpg` | one row per clip, the frame at each ball's contact | | 0.32 MB |

Each clip's `.json` lists the balls played and shown, the args, faults (none) and min table clearance. What the renders
show honestly: even at 2.0 rad/s the G2's stroke is a short punch from a set position, with the elbow high and the paddle
moving ~20-30 cm. It returns the ball, but it does not look like a human forehand (run 3's finding). The 0.3 rad/s block is
a still paddle angled at the drive.

## Stage 3 -- what raising the cap needs (write-up only; nothing here changes a setting)

**Target.** The robot-day ramp should go 0.3 -> 0.5 -> 0.75 -> **1.0 (the P2 target)** -> 1.5 -> 2.0, measuring at each step
and stopping at the first step that fails its numbers:
- 0.5 and 0.75 buy no ping pong on their own (19-28% gentle). They are cheap checkpoints: there braking, lag and
  torque can be measured with little energy in the arm.
- **1.0 is where the game appears** (gentle 55%, DeepMind 48%, 10 seeds; longest rally 8). In the twin it has lag 77 mrad
  (< 100), torque 55% on joint 4, no gate break even at 5 rad/s^2 braking, stop travel 3-16 cm. It is the P2 target.
- **P3 (five-shot rallies, more robust per seed): 2.0 with its own ready pose** (69% gentle, worst seed 57%; 58% DeepMind)
  is the best the twin shows. 1.5 retuned (62 / 53%) is the step between. 3.0 buys nothing over 2.0 and costs torque (82%),
  lag (178 mrad) and gate breaks under slow braking. Do not plan for it.

**The measurements that decide each step** (the R1 arm step in `scripts/robot_day_pingpong.py` already logs most of them):

| measurement | where | pass line to go to the next step (twin-derived; the robot's numbers replace these) |
|---|---|---|
| **Braking deceleration** (stop word mid-sweep, measured) | R1 arm step (`arm_brake`) at the current cap | >= 5 rad/s^2 for 1.0 / 1.5 (0 gate breaks at 5 in the twin); **>= ~10 rad/s^2 for 2.0** (gate breaks at 5; 25 has none; 10 not swept: half the 5 rad/s^2 travel, ~23 cm). The R1 twin stop without feedforward decelerates at only 3.6 rad/s^2: below every line here. |
| **Lag behind the command** at the step's speed | R1 arm step (lag), arm log | stays under the 100 mrad rules (`TUBE_RAD`, `REFUSE_RAD`). Twin: 77 mrad at 1.0, 112 at 1.5, 144 at 2.0. 1.5 and 2.0 need either a real arm that tracks better than the twin, or the controller's feedforward tuned on the robot first. |
| **Joint-space coast after a hold** (v^2/2a) | from the two above | < 100 mrad, or a gate hold at speed latches a STOP (fails safe, but ends play) |
| **Peak torque** (joint 3 / 4, 35 N*m) | arm log (effort) | twin 55% at 1.0, 73% at 2.0 with gravity. Real friction / reflected inertia unmodelled: keep >= 20% headroom. |
| **Acceleration** | arm log | the plans assume 25 rad/s^2; the real profile's acceleration / jerk limits are unknown (none in the URDF) |
| **Person-watch latency + silence timeout** | safety owners | timeout <= 0.2 s before any cap above 0.3 (open since run 1). At 2.0 the blade moves 30 cm per 0.1 s. |

**What stays limited (honest note).**
- **One stance.** The base doesn't step and the torso doesn't turn in play. 24% of a realistic ball mix (DeepMind un-aimed:
  23%) never passes a point this arm reaches from where it stands. No cap changes that: the bound plateaus at ~70% for
  that reason. Our 55-69% are on an *aimed* feed (+-15 cm about the middle). A person who places the ball wide wins the
  point.
- **The 6.5 m/s fast-ball rule** (profile `max_safe_ball_speed_ms`) holds the arm still for fast balls. It costs 5-23 balls
  per 300 and is a safety rule, not a cap question.
- **Contact and prediction** (`net_or_wide` + `missed`, ~20-25% of balls) don't improve with speed. They need the measured
  rubber / table (R1) and the real eye's noise.
- **The stroke looks like a punch** at every cap. Faster caps add blade speed (contact 1.3 -> 1.8 m/s median), not a human
  swing shape.
- **Safety aborts grow with the cap** (lag, follow-through dipping toward the table). The fix belongs in the planner (a
  stop that stays higher) and the controller (lag), never in the watch.

## Found on the way

- **Swing library from a non-default ready pose came out empty and was cached as "nothing reachable".** The library is a
  flood fill seeded at the ready blade with the default ready face. A ready pose picked from backswing poses (a different
  face) solved nothing, and every ball then read "no contact point in reach" (the first retune runs: 18-20% returns, all
  "out of reach"; discarded, kept aside in `out/ping_pong/cap_1207_ready_broken_lib/`). A second failure: three workers
  building the same new library raced on the cache file (BadZipFile). Fixed in `roplay/rally/swing_lib.py`: an empty build
  raises instead of being cached, and cache writes go to a temp file and are renamed. `rally_eval.py --lib-ready` (and
  `play_rally_clip.py --lib-ready`) build the library from one pose and wait at another. Test:
  `test_empty_swing_library_is_refused_not_cached`. Run 2's P2 ready pose was unaffected (its face is near the default).
- The twin's actuator torque excludes gravity (gravcomp); motor torques above include it.

## Verified vs assumed

| verified (twin / offline, this run) | assumed / unverified |
|---|---|
| every return rate, per-seed number, failure count and abort count above (3 and 10 seeds, 0 faults) | twin ball / rubber / table (published parameters), eye noise (colour model), 30 fps |
| measured joint speed / accel / torque / lag in the twin, vs the vendor URDF's limits (read from the file) | that the G2 tracks, accelerates and loads its motors like the twin (the twin's lag is a fitted 11-28 model; friction / reflected inertia approximate) |
| stop travel and gate checks for 5 / 25 rad/s^2 from every moving tick | the G2's real braking (R1 arm step measures it); no 10 rad/s^2 row was run |
| cap study bound with the P2 pose (365 balls) | the bound's perfect prediction and 0.27 s commit |
| per-cap ready poses pass the gate + position rules at load | that a per-cap ready pose's route-in keeps 17 cm (only the P2 pose's routes were checked in run 2; check with `glide --twin` before use) |
| renders are replays of real twin rallies (nothing staged); captions from the twin's own truth | -- |

## Files

- New: `roplay/rally/arm_dyn.py`, `scripts/rally_cap_sweep.sh`, `scripts/analysis/cap_sweep_table.py`,
  `scripts/analysis/render_contact_sheet.py`, `tests/test_rally_cap.py` (4 tests), `docs/research/ping_pong_cap_1207/`
  (tables + summaries), `docs/research/ping_pong_renders_1207/` (clips, contact sheet).
- Changed: `scripts/rally_eval.py` (`--diag`, `--lib-ready`, per-ball diagnosis), `scripts/rally_cap_study.py`
  (`--ready`, caps 0.5 / 0.75 added), `scripts/play_rally_clip.py` (rewritten), `roplay/rally/swing_lib.py` (empty-build
  guard, atomic cache).
- Not committed (scratch): `out/ping_pong/cap_1207/` (sweep runs + cap study + per-cap ready picks),
  `out/ping_pong/cap_1207_ready/`, `out/ping_pong/renders_1207/`.
- Install: `imageio-ffmpeg` 0.8.2 (bundled ffmpeg for H.264 / GIF palettes), via `uv pip install` into
  `~/roplay_agents/.venv`; used only by `play_rally_clip.py` / the contact sheet.

## Next steps

1. Robot day: the ramp above, with the R1 arm step's braking and lag at each step deciding the next. The per-cap ready pose
   only after `glide --twin` checks its routes (17 cm).
2. Planner, the biggest twin lever left above 1.0: a stop that stays higher and ends sooner (the safety aborts at 1.5-3.0
   are 10-16% of balls). Then a 10 rad/s^2 braking row and a feedforward retune for the lag above 1.0.
3. Pick the ready pose per cap (or per feed) on robot day from the real flight data, the same way.
4. Safety owners (unchanged, open): person-watch silence timeout <= 0.2 s; watch latency + braking measured together.
