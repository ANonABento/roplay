# Magic numbers, hidden assumptions and stubs: demo-1 runtime path (audit, 12-08)

Audit only. No code changed. Base: `g2-runtime` @ e949609 (includes f0fdfab "Merge eyes table fix").
Machine-readable: `magic_numbers_audit_1208.json` / `.csv` beside this file (320 findings, one row each:
path:line, value, what it controls, class, provenance, risk, likelihood, impact, tests, fix, self-check, batch).

## Why

12-08: the eyes dropped every item. `_table_rect` (roplay/perception/eyes/obstacles.py) treated any point more
than `BELOW` = 5 cm under the table plane as "no table at this point's x,y". That is a vertical-view assumption
plus a fixed threshold. The robot stood ~9 cm further back, the floor showed past the table's front edge, and
the table was clipped to a 0.4 m patch at the side. Every item on the rest was filed as "past the work table".
Nothing logged an alarm. The twin never covered that standoff (twin tables only span near_x 0.42-0.52 m; the
real one was 0.554 m).

The bug family is: **a geometric assumption baked into a threshold + a silent drop + a twin eval that never
varies the assumption.** This audit looks for that family across the whole demo-1 path.

## Method

Five read-only passes, one per module slice, each reading every file in full, then `git blame` on the
important lines and a grep of tests/ and docs/. Top findings were spot-checked by hand (barge confirm path,
contact watch, `where_words`, gripper calibration nulls, `to_tabletop` drop, profile speed comment).

| Class | Meaning | Count |
|---|---|---|
| A | Safety constant: should stay in code, named + tested | 52 |
| B | Physical / calibration value: belongs in profile/calib with provenance | 85 |
| C | Scene-dependent threshold: should be derived from data at runtime | 52 |
| D | Wrong-assumption risk: correctness rests on an unstated geometric/physical assumption | 93 |
| E | Stub / unwired: faked, skipped, logging-only, or never called on the runtime path | 38 |

Score = likelihood (1-5, bites on the real robot in demo 1) x impact (1-5). Scores are judgement, not
measurement; use them to order work, not as probabilities.

## Top 25

Duplicates were merged: MOT-23 = RT-62 = SIM-55 (gripper calib nulls), SIM-26 = EYE-74 (twin eval range),
EYE-38 = EYE-24 (no table), MOT-07 = RT-40 (lift probe off).

| # | ID | Cls | Score | Where | What | Fix (short) |
|---|---|---|---|---|---|---|
| 1 | VO-02 | D | 25 | roplay/voice/barge.py:108 | Any final turn or 3+ words heard while the robot talks/moves -> `confirm` -> `brain.cancel` -> arm holds, order queue stops ("the person spoke"). No check that the speaker is the customer. | Addressee gate during motion (level above room floor, DOA/face, or hot/stop word); cancel speech, not the job. |
| 2 | VO-01 | D | 20 | roplay/voice/loop.py:357 | `Interrupt` `max_pause_s` 3.0 s: a VAD pause with no judged words times out -> cancels reply and job. A cough stops the run. | Timed-out pause resumes; never sets `brain.cancel` while a tool moves the arm. |
| 3 | MOT-23 | E | 16 | configs/robots/agibot_g2_omnipicker_gripper_calib.json:15 | `reading_offset_real_m` null (fitted +4.7 mm, sd 1.0, "NOT applied"), `centre_offset_m` [], `free_air_settle_err_m` null. Hooks are wired; real G2 runs on twin numbers. | Approve/measure with provenance; preflight warns loudly while null. |
| 4 | MOT-01 | E | 16 | roplay/motion/grab.py:1061 | Stall check rejects when got > want + 3 x 2 mm; the known +4.7 mm real offset is not in `want`, perception width spread never passed as `stall_sigma_m`. ~1 in 10 good holds aborted. | Apply offset; pass perception width_std. |
| 5 | SIM-26 | D | 16 | roplay/sim/tabletop.py:450 (+ eyes/twin.py:315) | Twin random tables: near_x 0.42-0.52, height 0.70-0.80, square to robot, fixed head pitch, items within +-15 cm. 12-08 real near_x 0.554. Exactly why 12-08 passed the twin. | Widen to logged real distribution + margin (near_x 0.35-0.70, yaw +-15 deg, pitch range); property test eyes+rehearsal across it. |
| 6 | EYE-22 | D | 15 | roplay/perception/eyes/scene.py:248 | `work_surface` = biggest non-floor plane by points. A neighbouring table, box lid or misread floor wins -> every item "not on the work surface". | Score by reach, plausible height (profile), candidate regions supported; log runner-up. |
| 7 | EYE-37 | E | 15 | roplay/perception/eyes/objects.py:1230 | `to_tabletop` silently drops items outside the table rect (second silent drop after tidy). | Record every dropped item + reason in the meas note and look.json. |
| 8 | EYE-59 | E | 15 | roplay/perception/eyes/tidy.py:112 | "past the work table" -> scenery, no alarm. The exact 12-08 symptom. | Consistency check (self-check S1 below). |
| 9 | MOT-02 | B | 15 | roplay/motion/grab.py:1128 | Pre-close gate: 4 mm short / 6 mm total measured-TCP error, plus `free_air_settle_err_m` (null = 0). Steady gravity sag on far reaches (standing back) aborts every grasp. | Measure settle error per pose region; keep 4/6 mm as named A tolerances on top. |
| 10 | EYE-09 | D | 12 | roplay/perception/eyes/obstacles.py:99 | Table rect is axis-aligned from polygon min/max. Robot yawed 10-20 deg -> floor falls inside the rect -> table clipped. | Oriented rect (min-area rect of outline), yaw carried in TableMeas (with SIM-19). |
| 11 | EYE-20 | D | 12 | roplay/perception/eyes/scene.py:460 | `near_x` = 1st pct of x for points with abs(y) < 0.3 m: assumes robot centred and square. | Fit near edge as a line on the outline. |
| 12 | EYE-27 | D | 12 | roplay/perception/eyes/scene.py:445 | Table plane keeps only its largest connected 2 cm patch: a table split by items/shadow/seam loses the rest. | Merge coplanar patches whose gap is explained by occlusion; report dropped patches. |
| 13 | EYE-01 | D | 12 | roplay/perception/eyes/obstacles.py:118 | TALL 0.30 m column rule: a tall bottle or a person's arm over the table cuts the table off from that row back. | Require vertical continuity from the plane and position at the outline edge. |
| 14 | EYE-55 | D | 12 | roplay/perception/eyes/tidy.py:56 | `within_reach` = straight arm from shoulder at current torso + 0.10 m; ignores torso lean/lift/crouch. Standing back hides far items as "out of reach". | Use the planner's reach oracle over the torso range. |
| 15 | MOT-03 | D | 12 | roplay/motion/stance.py:1328 | Candidates with reach-map score 0 dropped; maps are 5 cm cells, torso upright. Standing back -> "can't reach". | Treat map as ranking only; IK-verify top-N even at score 0. |
| 16 | RT-50 | C | 12 | roplay/runtime/g2/real_g2.py:236 (hook table_live.py:910) | `set_scene` adopts any scene the eyes write: no compare against last look, head-FK plane, reach, or hit count. | `check_scene` (self-check S4). |
| 17 | RT-61 | B | 12 | configs/robots/agibot_g2_omnipicker_head_calib.json:5 | `depth_r_deg` fitted at one head pitch / one range; floor reads -17..-20 mm unexplained (file's own note). Feeds table/floor classification. | Refit over several poses; store validity range; warn outside it. |
| 18 | RT-14 | E | 12 | roplay/runtime/g2/contact_watch.py:36 | Contact watch is logging only (deliberate, staged); thresholds 0.03 rad / 8 N m / 3 ticks are twin guesses, env-overridable. A blocked arm keeps streaming. | Robot day: thresholds = p99(free moves) x k in profile; then wire to `motion_gate.pause`. |
| 19 | SIM-01 | A | 12 | roplay/sim/gate.py:31 | `REHEARSE_GAP` 20 mm sized for 0.3 rad/s (~6 mrad error); at 1.5 rad/s transit error 7-16 mrad (~13 mm at the hand); twin arm has no command delay. | Keep A; add speed-dependent floor, assert at session start. |
| 20 | EYE-54 | C | 12 | roplay/perception/eyes/tidy.py:48 | `PIECE_PTS` 150 / `SPECK_PTS` 60 / `PIECE_THIN` 0.03 absolute: small, far or half-hidden items become "a speck" (point count falls ~1/r^2). | Scale by expected points at range. |
| 21 | EYE-81 | E | 12 | scripts/eyes_scene.py:323 | The look prints table/items/scenery only; no consistency/health block. | Emit a `checks` block; exit 2 with a reason when the table is missing or clipped. |
| 22 | SIM-19 | D | 9 | roplay/sim/tabletop.py:33 | `TableMeas` has no yaw: twin table always square; a few degrees off = ~3 cm edge error at the ends. | Add yaw end to end. |
| 23 | VO-03 | C | 9 | roplay/voice/loop.py:600 | `loud()` peak 7e-3 rms / 2.3x ratio measured 11-30 at one volume; 12-08 echo at volume 30 already 7.2e-3 / 11.3e-3. | Derive peak from live echo level; store volume/gain provenance. |
| 24 | VO-09 | D | 9 | roplay/runtime/g2/voice/run.py:316 | Real arm + eyes: menu empty at open, so no item names boosted in ASR or barge hot set; never updated from looks. | Seed from library names; update on each adopted look. |
| 25 | EYE-38 | E | 8 | roplay/perception/eyes/objects.py:1208, scripts/eyes_scene.py:324 | No work surface -> `rect[...]` on None / `s.height` raises instead of "I can't see the table". `PLANE_MIN_FRAC` 0.03 makes it reachable on cluttered/far tables. | Empty meas with reason; exit 2. |

### Top 10 in one line each

1. **Bystander speech stops the run** (VO-02): any 3-word utterance during motion cancels the arm and the queue.
2. **A cough stops the run** (VO-01): a wordless 3 s pause cancels the job, not just the speech.
3. **Gripper calibration still null** (MOT-23): the fitted +4.7 mm width offset sits unapproved in a comment.
4. **Stall check without that offset** (MOT-01): good holds rejected as "off the pads".
5. **Twin eval never moves the robot** (SIM-26/EYE-74): the reason 12-08 passed the twin; the next standoff/yaw bug will too.
6. **Wrong surface chosen** (EYE-22): "biggest plane" is not "the work table".
7. **Silent drop in to_tabletop** (EYE-37) and 8. **silent "past the work table"** (EYE-59): the 12-08 failure mode is still silent.
9. **Pre-close gate with zero sag allowance** (MOT-02): far reaches abort.
10. **Axis-aligned table rect** (EYE-09): the 12-08 fix handles standoff, not yaw; a yawed robot re-creates the clipping.

## Other notable findings (not top 25)

- **Real bug** RT-55, roplay/runtime/g2/eyes_look.py:131 `where_words`: the middle candidate's distance uses
  `xs[0]` (first in input order), not the nearest (`ordered[0][1]`). It can say "0 cm further back".
- **Safety interlock silently removed** RT-33 / SIM-58: profile `speed_caps.operator_link_speed_m_s: 1.0`
  (12-08) sits under a comment saying "NOT SET on purpose ... Unset, the flag refuses to start". The interlock
  is gone: `ROPLAY_OPERATOR_ONLY=1` alone now allows 1.5 rad/s transit. Needs the user's confirmation and a
  corrected comment, not a silent edit.
- **Dead-man edge cases** RT-05/06/07: `HB_TIMEOUT_S` 0.5 s vs a background browser tab throttled to 1 s
  latches STOP mid-demo; wall-clock vs mtime goes negative on a clock step (reads fresh); gate dir resolved
  per process from env (`/dev/shm` or `/tmp`), two services can disagree and never see each other's STOP.
- **No joint-state freshness** RT-21 (g2common `positions()`/`joints()`): a stalled topic feeds stale poses to
  the servo start, pushed-arm check, mirror and lead_adapt.
- **Fake bin** EYE-39: no bin seen -> `BinMeas(x=0, y=-1.5, size=0.01)` enters the twin as if real.
  EYE-40: `hollow()` can fail on a bin that already holds items -- which three-in-a-row produces.
- **Height-check inconsistency** EYE-36: `to_tabletop`/`on_twin_table` compare item base to the plane height
  at its centre; tidy uses the plane under the item. ~1.2 deg tilt drops edge items silently.
- **12-08 fix has a silent fallback** EYE-03: `_below_at_crossing` reverts to the old under-the-point rule if
  the camera origin is missing or below the plane. `BELOW` 0.05 (EYE-02) is still fixed, not derived from
  plane residual.
- **Silent "everything out of reach"** EYE-57: if body names in `SHOULDERS`/`TOOLS` don't match, `arm_reach`
  returns [] with no error.
- **Hand-tuned grasp heuristics** MOT-10: `TOP_GRIP_DEPTH`, `SIDE_FROM_TOP`, `SHORT_ITEM` in stance.py, against
  the "grasps come from data" rule; their comments contradict `pad_len_m`.
- **Clearance ignores non-primitive shapes** MOT-04: superquadric and mesh items are skipped in the approach
  check, including the picked item's finger-root check.
- **Grasp checks off** MOT-07/RT-40 (`lift_probe: off`), RT-41 (`sees_in_hand` off by default): a barely
  pinched item is only caught at the drop check after the carry.
- **Twin over-approves grips** SIM-28/30/41: grip torque and pad friction fitted values are literals in
  g2_model.py; measured arm response opt-in; pessimistic contact draws off by default.
- **Fixed session scene** VO-20: the real arm's mirror and recovery rehearsals use
  `data/robot/a4/demo_table.yaml` until the first look is adopted, with no freshness check.
- **Action library unread at runtime** VO-41: `load_actions` is only called from tests;
  `min_centre_depth_m` 0.030 in pick.yaml is not enforced from config.
- **Keepout counts occluded space as seen** SIM-14: in-frustum = seen; space behind bin walls/items is "free".
- **Gate check cadence** SIM-06: clearances every 10 ms, unseen space every 30 ms; at transit speed a link moves
  1-9 cm between checks (more than the 20 mm gap).
- `" and "` split in `ToolBox._order` (VO-30): "black and white cube" becomes two items.

## Code vs config contradictions and duplicated constants (drift risk)

| Quantity | Copies | Problem |
|---|---|---|
| Arm lag | `TAU_UNIFORM` 0.078, profile `lookahead.lead_s` 0.078, `tracking_lag_s` 0.075, `ARM_RESPONSE_MEASURED` 10-60 ms/joint | Three values for one quantity; rehearsal twin uses none |
| Gripper width | `GRIPPER_M_PER_RAD` 0.150, profile `m_per_unit`, literal 0.150 in gripper.py:28 | `max_width_m` 0.120 vs 0.785 x 0.150 = 0.1178 |
| Watchdog 15 ms | `real_g2.WATCHDOG_S` (dead), `servo_rt.GAP_WATCHDOG_S`, profile `watchdog_gap_s`; `TICK_RISK_S` hardcodes 15-10 ms | |
| Servo rate 100 Hz | `Servo(rate=100.0)`, `SpeedGovernor.rate_hz`, `rehearsed_segment` 15 ms rest gap (SIM-43) | Pose-stream at 50 Hz would replay nothing |
| Per-joint lead | `TAU_FIT` 14 joints in code, profile `lead_per_joint_s` 3 | |
| Speed governor | `Separation`/`SpeedGovernor` dataclass defaults duplicate profile `speed_caps` (1.6, 0.10, 0.20, ...) | |
| Arm friction | `ARM_FRICTION_FIT` (one set) vs vendor `fr_para` per arm in arm_dynamics.yaml (loaded for masses, friction unused) | |
| Pad length | `gate.PAD_BODIES` lets the whole fingertip link touch vs `pad_len_m` 0.015 | |
| Grasp tolerance 6 mm | `cartesian.PATH_TOL`, `grab.MEAS_GRASP_TOL`, `sim/skills.GRASP_TOL` | |
| Lift 0.12 m | `stance.PICK_LIFT`, `pick_options(lift=)`, skill_grips `contact_move`/`lift_height` | |
| Opening margin | +0.03 stance.py:1014, +0.02 stance.py:1203, -0.01 sim/skills.py:515 | three literals for one idea |
| Touch gap | `ik.TOUCH_GAP` 0.005, `clearance.TOUCH_GAP` 0.004, calib `side_min_m` 0.005 | |
| Same name, different value | `REACH_SAMPLES` 12 (stance) vs 16 (grab); `REACH_GAP` 0.003 vs ~23 mm | |
| Robot body-name prefixes | gate, keepout, rehearse, eyes/obstacles, ik, clearance, stance | a renamed body is silently "world" |
| Arm side | `== "right"` in ik/clearance vs `startswith("r")` in fingers | |
| Head calib vs profile | `depth_registered: null` vs profile `registered_to_color: true` | |

Already right (keep): NEAR_VEL / HARD_CEILING / LIMIT_MARGIN / ELBOW_J4_MAX / WRIST_DIAMOND mirror the
profile and are pinned by tests; `vel_margin` and `SAFE_SHARE` clamp so config can only lower speed; IK
`SELF_GAP` asserts >= the gate gap; speed classes live in profile + motion_timing.yaml.

### A-class constants not named or not pinned by a test

Not named: `g2common.Servo.send` ease-in floor `max(0.05, ...)` (line 315); `move_joints` 0.5 s / 1.875 /
30 hold ticks. Named, no value test: `SPEED_TOL`, `TORSO_HOLD_TOL` (2 mrad: a torso settling >2 mrad refuses
every tick), `Servo.RESUME_RAMP_S`, `PROBE_S`, `LINK_SHARE`, contact-watch thresholds, sim `GAP_SLACK`,
`UNSEEN_GAP`, `SHOULDER_FREE`, `ABOVE_TABLE`, `OVERLAP_MAX`, `RETREAT_UP_M`, `HOME_PATH_GAP_M`. `TUBE_RAD`
has only a source-string test and an env var can widen it (should be tighten-only).

## Would a test or a sanity check have caught 12-08?

- **Existing tests:** no. Before f0fdfab `_table_rect` had one test (computed once per view, monkeypatched).
  Now `tests/test_eyes_table_rect.py` pins one real look. No test varies standoff, yaw, head pitch, tall
  items, a second surface, no surface, or no bin. `tests/test_drop_check.py` is twin-only.
- **The twin:** no, by construction: near_x never exceeded 0.52 m (SIM-26).
- **A runtime check:** yes, two of the checks below would have fired on the 12-08 look: S1 (six objects whose
  base sat on the fitted plane, inside the plane outline, rejected as "past the work table") and S2 (table
  rect ~0.4 m patch vs a plane outline of over a metre: coverage far below 50 %).

## Proposed runtime self-checks (log loudly, save in look.json / receipt)

Each is cheap, reads data the code already has, and fires only when an assumption breaks.

| # | Check | Where | Fires when |
|---|---|---|---|
| S1 | **On the plane but off the table** | tidy / to_tabletop | any object whose base matches the work plane (within residual tol) and lies inside the plane outline is dropped as "past the work table" or skipped -> WARN with oids |
| S2 | **Table rect coverage + squareness** | obstacles `_table_rect` | rect area / plane-outline area < 0.5; or outline min-area-rect yaw > 5 deg; or the `_below_at_crossing` fallback ran; or > 50 % of below-plane points masked by the border strip |
| S3 | **Surface choice + presence** | scene.work_surface, eyes_scene | runner-up surface supports more candidates; near edge beyond reach; no surface or no bin -> say "I can't see the table/bin", exit 2 (no crash, no placeholder bin) |
| S4 | **Scene adoption** `RealG2.check_scene` | real_g2.set_scene | table z differs from last look / head-FK plane by more than the head-calib residual; item outside the rect; item count != look.json hits; item beyond reach -> refuse with a spoken reason |
| S5 | **Geometry outside twin coverage** | rehearse receipt | real near_x, table height, yaw, head pitch outside the ranges the twin eval sampled -> receipt says "untested geometry" |
| S6 | **Calibration preflight** | real-robot session start | any gripper/head calib entry null or marked estimate; head pose outside the head-calib validity range; `max_width_m` > open x m_per_unit; per pick, running mean of stall (got - want) drifts > 2 mm |
| S7 | **Stale inputs** | Servo tick, motion_gate | joint vector identical for > 5 ticks while commanded speed > 0 -> pause; heartbeat age < 0 -> STOP; console and mover gate dirs differ -> refuse START; heartbeat p99 > HB_TIMEOUT_S/2 -> warn |
| S8 | **Why did the arm stop** | brain.cancel | every cancel while a tool moves the arm logs the transcript and source; flag wordless (timeout) cancels and > 1 hold per item |
| S9 | **Speed vs gate margin** | session start | lever x tracking error at the session's cap > REHEARSE_GAP / 2 -> warn or refuse the CLEAR cap |
| S10 | **Vocab covers what the eyes see** | after each adopted look | an item label missing from ASR hot words / barge hot set -> add and log |

## Decisions that need the user (do not let an agent pick)

1. Apply `reading_offset_real_m` = +4.7 mm (fitted 12-05, 5 tries) now, or wait for the gauge-block test.
2. `operator_link_speed_m_s: 1.0` + stale comment: confirm the interlock is meant to be gone.
3. Contact watch: when to move from logging-only to pausing (needs a robot-day threshold fit).
4. Barge during motion: should speech ever stop a moving arm without a stop word or the item/bin name?
5. Hand-tuned grasp heuristics (MOT-10): replace with data-driven rules, or accept as interim.

## Batch plan (one agent each, no file overlap)

Batches own disjoint files. Shared files are assigned to exactly one batch; others read but do not edit them.
The CSV `batch` column assigns every finding.

**B1 eyes** (80 findings) -- owns roplay/perception/eyes/* except twin.py, scripts/eyes_scene.py,
roplay/perception/drop_check.py, configs/robots/agibot_g2_omnipicker_head_calib.json, tests/test_eyes_*,
tests/test_drop_check.py.
Top items: EYE-22, 37, 59, 09, 20, 27, 01, 55, 54, 81, 38, 39, 40, 36, 03, 02, 57, RT-61 (head-calib
validity). Self-checks S1, S2, S3. Derive `BELOW`/cell counts from plane residual and range; oriented rect;
range-scaled speck thresholds; single body-name source for the eyes (read from the model).

**B2 twin + eval coverage** (58) -- owns roplay/sim/*, roplay/perception/eyes/twin.py,
configs/robots/agibot_g2_omnipicker_arm_dynamics.yaml, tests/test_rehearsal_gate.py, tests/test_a1.py,
new property tests.
Top items: SIM-26/EYE-74 (widen ranges, sweep standoff/yaw/pitch through eyes + rehearsal), SIM-19 (table
yaw end to end; B1 produces yaw in the meas, B2 consumes it -- agree the field name `TableMeas.yaw` first),
SIM-01/06 (speed-aware gap, cadence from timestep), SIM-14 (occlusion), SIM-28/29/30/41 (fits to config,
use vendor friction), SIM-43. Self-checks S5, S9.

**B3 motion + gripper** (71) -- owns roplay/motion/*, configs/motion_timing.yaml,
configs/robots/agibot_g2_omnipicker_gripper_calib.json, tests/test_grab_gates.py, tests/test_fingers.py,
tests/test_stance.py.
Top items: MOT-23 (preflight on nulls; value only after user decision 1), MOT-01, 02, 03, 04, 05, 06, 07, 10
(after decision 5), 13, 58; consolidate the duplicated motion constants into one module. Self-check S6
(gripper half).

**B4 runtime + safety** (66) -- owns roplay/runtime/g2/* (not voice/), roplay/robot/*,
configs/robots/agibot_g2_omnipicker.yaml, tests/test_motion_gate.py, tests/test_dynamic_speed.py,
tests/test_arm_loop_rt.py.
Top items: RT-50 (`check_scene`), RT-14 (contact thresholds into profile, wiring after decision 3), RT-21,
RT-05/06/07, RT-55 (where_words bug), RT-33 (after decision 2), RT-11, duplicated lag/rate/watchdog/governor
constants read from the profile; name + pin the unnamed/untested A constants; `TUBE_RAD` tighten-only.
Self-checks S4, S6 (head/profile half), S7.

**B5 voice + brain** (45) -- owns roplay/voice/*, roplay/runtime/g2/voice/*, roplay/orchestrator/*,
configs/library/**, configs/scenarios/**, tests/test_barge.py, tests/test_voice.py, tests/test_table_live*.py.
Top items: VO-02, VO-01 (after decision 4), VO-03, VO-04, VO-09, VO-20, VO-23/14 (fixed waits), VO-24,
VO-30, VO-34, VO-41. Self-checks S8, S10. Calls B4's `check_scene` from table_live once it exists (stub the
call behind a hasattr until B4 lands).

Order: B1 and B4 first (they carry the 12-08 family and the safety items), B2 next (it needs B1's yaw field),
B3 and B5 in parallel any time. Per the quick-tests rule, each batch adds targeted tests for its own checks;
one twin e2e at the end before any motion deploy.
