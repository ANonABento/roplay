# RoPlay roadmap (2026-12-01, status 2026-12-21)

This is the one list of what comes next. Each milestone ends with a test that proves it; nothing
moves on until its test passes. `docs/plan.md` keeps the design, the research and the history.
There are no dates: we go milestone by milestone.

Two tracks run side by side:
- **Track A** (this session): the robot system: brain, eyes, motion, voice, persona, console.
- **Track B** (a second Claude session): Vid2Sim plus the skill-fixing loop. It proves that skills
  made from human video become motion that works on the real robot.
  Since 2026-12-02 we build Vid2Sim ourselves (Person A is away). Its skill-fixing loop grows a "dreaming"
  pass: replay real and twin failures in the twin, find the cause, keep a fix only if the grader
  improves (cf. Cleo, junyi42.com/cleo_blog.html).
- **Track D** (since 2026-12-02): data and learned models. AgiBot World (real G2 teleop data) and our
  robot logs feed grip statistics, a grip-success scorer and a fine-tuned VLA baseline, compared
  against the skill stack on the same items. The "no VLA" rule is lifted: we try everything, and
  any learned policy still runs behind the motion gate.
  **Focus (2026-12-02): one method for now, the skill stack.** Track D serves it with data (grip
  statistics as the planner's prior, a grip-success scorer). A VLA (RLWRLD's RLDX-1 first, pi0.5 as
  the outside comparison) is parked for harder tasks the skill stack can't do (bags, cloth, laundry):
  see `docs/vid2sim_architecture.md` section 6.
- **Track E** (since 2026-12-07, a parallel worktree session): the skill factory. A request the
  robot can't do becomes an offline job (video -> sim -> teacher -> camera-only student -> gate ->
  registered skill the decider can call). This un-parks the learned policy as a system-1 skill:
  first job is distilling the planner's pick into a student. Brief: `docs/handoffs/skill_factory.md`.
  It does not touch the arm/brain files until demo 1 passes.

The two tracks meet at four shared contracts:
- the SkillPackage schema (`roplay/storage/schemas.py`);
- the twin (`roplay/sim/`);
- the `Robot` interface;
- the perception object `{name, mask, points, pose, shape, confidence}`.

**Generality rule:** config holds facts about the robot only. The place (tables, bins, stations)
and the items are found by the robot at run time. Our measurements of them are test answer keys,
never inputs. Every demo milestone ends with a new-place, new-items run.

**How demo 1 stays general** (no item list, no place config anywhere in robot code):
1. **Surface:** the table plane and edges come from depth, at any height and position.
2. **Things:** every object is found without names: anything standing up from the surface in depth,
   plus a class-agnostic mask. Unknown things are still things.
3. **Naming:** the spoken phrase goes straight to an open-vocabulary segmenter (SAM 3-class: any
   noun phrase gives masks). Phrases that need reasoning ("the tall one", "left of the cup") go
   to the vision side of the decider (Gemma 4 takes images), which picks among numbered masks.
4. **Shape:** every object is its points. A box or cylinder fit is only a shortcut when it fits
   well. Odd shapes (the dog toy, the car part) stay as points.
5. **Grasp:** pinch candidates are sampled on the points from the gripper's width and finger size
   in the robot profile, then rehearsed in MuJoCo against the object's points and the table.
   Per-item skills from Track B are an optional upgrade, never required. (Off-the-shelf grasp
   nets like GraspGen don't ship an OmniPicker model; GraspGen-X could be checked later.)
6. **Grip:** close in small steps until the fingers stall, for any item width.
7. **Proof:** every milestone's test ends with items the robot has never seen. The A0 item list is
   an answer key only; held-out items are kept back for the new-items run.

Everything the robot needs runs on the Thor. Only the console (laptop viewing) and voice (which
has its own board) push work off it.

## Status 12-21 (the Thor's checkout is at the nav session's 52d9ff19: includes table tilt + item pose + link2 and the session recorder)

| # | Checkpoint | Where it stands |
|---|---|---|
| 1 | Cleanup pick-and-place | 2 of 3 on the robot (can, cube). Since then merged and on the Thor's checkout: table tilt + item pose + finger link2 (tilt-link2-1217, scorecard passes), carry gap opt-in `ROPLAY_CARRY_GAP_MM` (default 20; 20 -> 5 mm changed no verdict, measured floor ~16 mm near items). **Focus now: cycle time** (below). Next robot session: third item + ball, early-rehearsal log lines, M0 CPU numbers, `thor_measure.py` (no motion). |
| 1.5 | Social | Gestures, chat, sight, GLAGIOS persona (6 + 1) in. |
| 2 | Navigation | Owned by the nav session (nav-goto3, nav-giveway2, follow-me, gaze; robot sessions 12-21). |
| 3 | Close the box | Not started (RLDX 1.1 from teleop). |
| D2 | Two-item menu | Base re-dock vs obstacle stop merged (62803b5). Robot gap: no LiDAR in the planner's stop view on RealG2, vendor relative move overshoots 4-6 cm. |
| side | Ping pong | Owned by the ping pong agents (pp-speed, grip sleeve). |

**Cycle time (12-21, twin; `docs/research/cycle_time_1221.md`, merged 9c7c1a2c, runtime unchanged):**
- Per item, voice request -> in bin: **32 s operator mode, 49 s NEAR**; 3-item run 107 / 153 s. 28/30 in, 8/10 three in
  a row. Compute before motion ~13 s/item on the Mac (look 2.6, rehearse 8.0, arm plan 2.5); on the Thor ~60 % of an
  item is compute (look 8-24 s, rehearse 11-16 s), all serial with motion.
- What-if: acceleration is the lever, not the cap (NEAR 0.5 -> 2 rad/s² saves ~6 s/item; cap 0.3 -> 1.0 at 0.5 rad/s²
  ~2 s; the 0.25 m/s near-person link limit costs <= ~1.5 s).
- Tried and reverted: next item rehearsed on the last look (0/18 usable: `ready_plans.mismatch` compares re-derived
  item mass / friction and item ids exactly; positions repeat to 0.06 mm).
- **Proposals awaiting the user:** P1 NEAR accel 0.5 -> 2 rad/s² (~-6 s/item); P2 operator approach accel 1 -> 2;
  P3 ready-plan validity with tolerances + identity by position (8-15 s per later item on the Thor); P4 one-squeeze
  close (contact rule, robot-measure first; also the conveyor's first blocker); P5 shorter fixed waits; P6 next look
  once the arm leaves the view.
- **Cuts built 12-21 (merged 8ed1a8c8, all default OFF; `cycle_time_1221.md` "Cuts, 12-21"):** `ROPLAY_NEAR_ACCEL=2.0`
  (P1: NEAR -4.9 s/item, -14 s/run; needs the in-air robot check in the doc before use), `ROPLAY_APPROACH_ACCEL=2.0`
  (P2, bench: op -1.7 s/item), `ROPLAY_NEXT_AHEAD=1` (P3: 14-16 of 20 later picks use the ahead plan; -2.4 s per later
  item in op on the Mac/Spark, Thor saving unmeasured), `ROPLAY_FAST_WAITS=1` (P5, -0.5 s/item), `ROPLAY_EARLY_LOOK=1`
  (P6: never fires, the bin and start pose are in the head camera's view). All on: NEAR -19.5 s/run, op -3.4 s/run,
  success unchanged, scorecard no kind worse. P4 (one-squeeze close) still needs robot measurements.
- **M1 grip library + dreaming merged 12-21 (`ROPLAY_GRIP_LIBRARY=1`, default OFF, ranking only;
  `conveyor_saved_grips_1221.md` §8):** 7163 dream grips / 136 shape classes (Spark, 1 h 17). Held-out tables: first try
  98 -> 105 of 205, tries 1.40 -> 1.36; no transfer to unpractised shape classes; scorecard no kind worse, none better
  (the scorecard's eyes-fitted shapes differ from the dream tables). Next: dream from the day's own looks; M2 (skip
  rehearsal for known classes) needs the user's sign-off on the validity rule and >= 3 real holds per class.
- **Nightly dreaming from the day's looks (merged 12-21, `conveyor_saved_grips_1221.md` §9):** Mac launchd
  `~/Library/LaunchAgents/com.roplay.dream-nightly.plist` (01:30, retries 04:30 / 06:45 / 09:30): busy check, Thor eyes
  looks (scene.yaml + look json only) -> Mac -> Spark, dream <= 2.5 h on 8 cores, library back to the Mac. Off:
  `touch ~/roplay_data/dream_nightly/OFF`. Test: +1255 grips from 44 old looks (58 new shape classes); scorecard
  unchanged (different day's items). Real test: the night after the next robot session. Library not synced to the Thor.
- Direction (user 12-21): toward **saved grips from practice + dreaming -> picking off a moving conveyor**
  (`docs/research/conveyor_saved_grips_1221.md`: saved-grip record, twin practice on the Spark / 5090, < 1 s decision,
  belt tiers T0-T3, milestones M1-M5). Sim batches move to the Spark (~2.5x the shared Mac) when needed.

Platform and data:
- Processes M0 (observe-only, `roplay/processes`) merged; M1 after M0's CPU numbers and the user's go.
- Session recorder merged (0e8859bf, `docs/research/session_recorder.md`): off unless `ROPLAY_RECORD=1`; 14 days /
  50 GB retention, raw 6-ch mic, console REC badge. Default-on and the x264 fallback after `thor_measure.py`.
- Target combined model design (`docs/research/target_model_1218.md`): separate models first, built to merge.
- Our own speech model: **parked 12-21** (`docs/research/speech_data_1218.md` §9). Fine-tune on the Spark: clean
  4.9 -> 2.1 % WER but babble 45.9 -> 52.5 % (deletions: training's simulated distant crowd vs the same-speaker robot
  test). Not deployed. Cheapest candidate: raw mic 0 into the released model (25.4 -> 19.9 % on this test).
- Spark (shared GB10, `~/roplay-cb`, claim file `~/claims/roplay-cb.txt`): idle, data + checkpoints kept.

Open for the user: run the P1 in-air check and choose which cut flags the voice session sets; P4; P6 rest pose; demo-1 operating cap (cap matters less than accel); bin ~2 cm closer (recommended
yes); read the 4 vendor fault lines at session start; processes M1; recorder default-on; carry gap 16 mm on the robot.

## Plan 12-11: checkpoints to demo 2 (user, 12-11; read this first)

The demos become checkpoints, each a test on the robot. Demo 2 is now a 2-item menu (burger and drink) instead of
the 3-station restaurant below.

| # | Checkpoint | Test on the robot | Who |
|---|---|---|---|
| 1 | **Cleanup pick-and-place** (demo 1) | any items on a table into the bin by voice (done bar: 3 different items in a row, properly + fast) | demo-1 session |
| 1.5 | **Social interaction: gestures, chat, sight** | see below; target: on the robot the morning of 12-12 | this session |
| 2 | **Navigation** | "go to <place>" arrives there; "follow me" follows a person; own obstacle avoidance and path planning | after 1 and 1.5 |
| 3 | **Close the box** | a learned RLDX 1.1 skill (teleop episodes, Pico) closes the burger box; the VLA's robustness is the reason to learn it | after 2 |
| D2 | **Demo 2: two-item menu** | **burger**: pick a soft, rounded oval package, place it in the box (pick-and-place), close the box (checkpoint 3); **drink**: "which soda?", the chosen one among several (choice) | last |

**Checkpoint 1.5 (social interaction).** A person walks up, says hi, and gets a reply and a wave; natural chat
follows; the robot watches through its head camera and understands what is going on. One full end-to-end test of
the action / gesture pipeline on the real robot:
1. **Console:** Factory Library -> any gesture -> Play on robot, seen in real time (robot moved back, space cleared).
2. **Session:** start a session from the console, talk; "wave", "dance", or plain chat; the robot picks gestures
   as it sees fit (no lean toward gestures or speech), nods when its arms are busy.
3. **Sight:** it answers about what it sees ("how many fingers am I holding up?") and reacts to a wave or a bow
   from someone close (the glance, near gate R = 2.5 m, head-camera feed).
4. **Safety as always:** user on the e-stop, the dead-man armed, every motion rehearsed in the twin at the
   speed cap before it plays.

Not in 1.5: glancing during actions, gaze (turning the head toward a person), pointing at a target.

## Plan 12-10: rules, then speed, then vision, then try

**Goal (user, 12-10):** "pick X" and the robot is moving within a couple of seconds, and it gets it.
**Now (estimate per item):** hear + decide ~1-2 s, fresh look ~12-15 s (warm) / 22-26 s (one-shot), rehearsal
~15-25 s (40-60 s with retries), motion ~29 s at NEAR caps (~15 s at class speeds): ~60-70 s, first motion
~30-40 s after the words. What fails picks today is mostly the rehearsal's vetoes on guessed physics and missing
data, not the safety layer; the safety layer is what makes it slow.

**Principles (user, 12-10):** agnostic: a person is an obstacle like any other (no person-specific slow mode);
real failures are data (the twin doesn't veto on made-up worst cases); still protect the hardware and people.

**Order:**
1. **Rules** (`docs/research/safety_review_1210.md`, inventory `safety_inventory_1210.md`):
   D9 fixes (finger offset, RESET line check, one look-age limit) -> D2 best-guess physics, twin slip ranks
   instead of vetoes, lift-and-check on -> D5 hand speeds (twin first) -> D3 head speed scaled to the measured
   ratio + dead-man -> D4 side sweep on -> D7 tube trip recovers -> D8 read back while starting -> D1 interim
   (class speeds in supervised sessions with the operator at the e-stop). D6 (gaps from measured eye error) and
   D10 (torso, stance, scene bounds) wait for their data.
2. **Speed:** pre-planning (a rehearsed pick ready for every item while idle; the words choose one: first motion
   ~1-2 s), the always-ready scene (looks kept fresh in the background), start moving while the last cm are
   checked; the **live obstacle watch** (LiDAR + head depth, any new or moving thing; speed from separation),
   which also keeps the ready scene valid. Target ~1-3 s words -> first motion, ~8-12 s pick + drop.
   **Pre-planning built (12-10, twin; `docs/research/preplanning_1210.md`):** ready plans (`roplay/runtime/g2/ready_plans.py`):
   while idle a background loop keeps a look fresh and rehearses a pick + drop of every item on it (one niced forked
   worker at a time, called off the moment the session needs the CPU; paused while a turn, a tool, speech or motion runs);
   the look step claims the plan for the item the words name and the pick uses it only if the rehearsal it would run now
   is the same (look within the profile's age limit and after the last motion, scene unchanged near the path within the
   eyes' measured 4 mm repeat, joints within START_TOL, same settings / code / grip memory), else today's path. Setting
   `ROPLAY_READY_PLANS` / console `ready_plans`, default off: the robot's eyes can't yet name a phrase on a frame they
   already took (the warm worker's next step). D8 (read back while starting) behind `ROPLAY_READBACK_WHILE_MOVING`, off.
   Twin bench (10 kept tables, operator speed, `results/preplan_1211`): words -> first motion on a ready plan 0.9 s
   median (single requests; 2.0 s for an order's first item), max 2.8 s, against 11-15 s on the Mac today (~30-40 s on
   the Thor); words -> in the bin 19.7 s vs 31.0 s (single); success unchanged (26/30 single, 27/30 order = the 12-10
   baseline). Only an order's first item gains (later items need a look after the arm moved): pipelining is next.
   Also folded in: the 12-11 profiling waits (#18-#24) and the head-return wait before a rehearsal reads its joints.
   **Robot 12-11 (stage checks, user at the console):** look timing on the Thor: warm look ~8 s, ~24 s with the side
   sweep (the head wait ~10-11 s; profiling pass cut ~4-5 s). **A 274 s Thor rehearsal was a reach-map rebuild**, not the solver
   (first blamed on OpenBLAS threads; with warm caches 14 vs 1 thread is 15.6 vs 14.8 s): the maps' key hashed the
   whole profile, so any settings edit rebuilt both (~4 min on the Thor, 30 stale versions); now keyed on what they're
   built from (`roplay/motion/reach.py`). Likely behind the 79 s / 213 s rehearsals of 12-08 too. Warm rehearsal on
   the Thor after the 12-11 speed work: ~15 s. **Reach check** (`pick_place --real --stop-at pregrasp`: the rehearsed
   reach cut at the pre-grasp, shots from every camera, home the rehearsed way): 3 real runs (left x2, right x1),
   all clean (0 refused, 0 stops). Camera-to-hand from the arm's own fit at the pre-grasp (eyes_selfcal, profile
   reading): ~7 mm, mostly the camera's down axis, in the two good views ((+4,+8,+4), (+2,+5,-4) mm; a third view with
   the upper arm filling the camera read (-14,+2,-4)): confirm with the capture session's taped positions before any
   correction. Bugs found and fixed: the twin model's stamp hashed the whole profile (any edit broke every Thor look;
   the Thor can now rebuild: xacro/trimesh/pycollada installed), a no-bin scene write crash, one cube carved into 6
   items by its stickers. The twin dropping every can: the eyes' 15-18 mm position spread made the finger fit back the
   grasp 30 mm out (fingertip pinch). **Fixed by P1** (`docs/research/capture_1211.md`: the spread measured on the
   printed mat, per shape, 5-12 mm): 7/7 can cases pass on try 1 with no other change; the hold-line branch
   (`can_slip_1211.md`) stays unmerged as an option. Far items (84-91 cm) fit as wrong shapes (the cube as a
   cylinder: P3).
   **Robot 12-12 (first real demo-1 picks):** the mat sat ~2.5 cm farther and ~3 cm right of 12-11: spots re-mapped
   from today's look, twin grid with the bin at its real place (can 10/24 spots, cube 10/24; sheet A and the left-arm
   drop to the bin are out of reach, the far-right cube is held off by the 20 mm table gap: a 12 mm table gap was tried
   in the twin and doesn't help, branch `worktree-agent-a93b938d6fc5ba133`, `table_gap_1212.md`). A nod aborted on
   12-11 night left the head at yaw 0.127 / pitch 0.387 through every RESET (outside the head calibration: +5 mm on
   every spread): **RESET now brings everything back but the base** (head, torso, grippers; 21df821). Reach check on
   the can: clean. **First real can pick (half speed): missed** -- the arm landed within 2 mm, but the fingers closed
   only to the first stall (2.3 mm squeeze, 61.5 mm on a full can: an edge / upper grip, 36 mm above its middle), the
   can squeezed out at the lift, and the pick didn't notice (carried an empty hand to the bin, "done (not checked)").
   Drops release ~12 cm above the bin floor (the drop spots sit at the rim). Fixes in progress (twin first): squeeze
   by item weight, grips near the centre of mass for heavy items + the hold line, release low in the bin, catch a miss.
   Cube: refused 3 times, nothing moved -- the eyes read the unmoved cube as a 55 mm box twice, then as a rounded
   64-77 mm shape (77 = its diagonal: corner-on, the P3 branch's case); one look took a far surface as the table; a look
   for "the things on the table" picks one item and keeps the rest as obstacles. Rehearsal on the Thor ~33 s for two
   grips: the speed gap.
3. **Vision:** naming (67 % -> 90 %), the position spread from measured repeat (done 12-11: P1), the capture session at this table
   (answer key ready) with the gripper bench and 10-20 teleop picks (physics + grip priors).
   **Naming 12-13 (desktop, Gemma 4 via ollama; `docs/research/eyes_naming_1213.md`):** the demo table's set
   (capture_1211, 623 phrases) 94.5 -> 96.0 %, over the bar; items_1130 (the robot 16 cm back) 63 -> 62 %: left there
   are odd things neither SAM 3 nor Gemma names at ~25 px and the key's calls about things out of reach. Changes: the
   VLM's numbers beside the objects + close-ups, SAM 3 also on a zoomed crop, far matches, and the corner-on
   superquadric veto (fit 185 -> 191 / 273; the far cube's "rounded 64-77 mm shape").
4. **Try:** demo 1 on the robot, three items in a row.

## Plan 12-08: qualify each stage on real data, then the demo (read this first)

**Why (user, 12-08):** the work so far ran the whole demo as the test of every stage, so a weak stage only showed up
as a failed pick on the robot (12-08: a can refused twice after 79 s and 213 s of rehearsal). From here each stage has
its own real-data set, its own score and bar, a console view of its output, and a count of why it fails. The full
demo is run when every stage clears its bar; a demo failure then points at one stage.

**The tool:** `scripts/stage_sweep.py` (eyes -> rehearse -> report) runs saved real looks through the pipeline one
stage at a time and writes `out/stages/<run>/summary.{json,md}` (scorecard, looks x stages, why each failed). Quick tests: `tests/test_stage_sweep.py`. Offline; nothing moves.

**Stage table.** "Now" is measured on real saved looks on 12-08 unless marked. Bars are proposals (user to confirm).

| stage | what is scored | bar | now | biggest reason below the bar |
|---|---|---|---|---|
| capture | frames load, depth present | 100 % of looks | 73/73 | - |
| segment (SAM 3 masks) | key items with a mask on them | 95 % | 128/133 (96 %), items_1130 | 5 items with no mask |
| items offered (tidy) | key items kept as pickable items | 95 % | 66/133 (50 %) | 60 set aside as "out of reach": the item then doesn't exist for naming (the robot stood 16 cm further back on 11-30; near edge 0.71 m) |
| naming | the phrase picks the wanted item (or asks / says none) | 90 % (A2's 9 in 10) | 67/183 (37 %); 64/111 (58 %) where the item was offered. **SAM 3 text only, no VLM** | every miss on an offered item is "found nothing" (mushroom, sock rolls, pipe, car part, "the cube") |
| 3D / table | a work surface, height within 1 cm across the set | 100 % | 73/73 | - (no bin was on the 11-30 table) |
| fit: size | size within 5 mm where the real size is known | 90 % | 15/16 (cube 7.2-7.5 cm, can 6.1-6.8 cm) | one cube fitted as a cylinder |
| fit: position spread | the eyes' own 1-sigma on the item's position | <= 12 mm (provisional) | 1/103; median 14-17 mm | the spread is a formula with an 8 mm floor (`eyes/physics.pose_std`), never checked against measured error (12-05 cube: 2.4 mm mean). The fingers open 2 sigma a side, so a too-wide spread puts the item at the fingertips (grasp_search_1208.md) |
| twin scene | a scene file from every look | 100 % | 73/73 | - |
| rehearse (grasp search + gate) | a pick + drop rehearsed per key item, from the look's joints | 80 % (A3's bar); median <= 60 s | 20/42 (48 %) on the 12-04/05 robot looks (cube + tub), median 21 s, p90 32 s. items_1130: 0/47, all "too far" (where the robot stood, and a borrowed tub) | 15 "too close", 11 of them one case: the held cube touches the table in the carry and then misses the bin (`obj|table_work 0 mm at discard:carry`); 2 wrist-sum limit refusals (joint 6 + 7 = 1.920 > 1.92). The grasp itself failed once (slip) |
| motion execution | real run inside the 100 mrad tube, 0 refused commands | 100 % of real runs | clean cube picks 12-04/05 | not swept yet (logs in `data/robot/a1`) |
| grip | twin verdict = robot verdict on logged tries | 90 % (Track C) | 4/6 | gripper bench half done |
| drop check | no false "in the bin" | 0 false | 0 (twin) | not run on real frames |
| voice / decider | item words heard, right tool call, first word < 1.5 s | 95 % with read-back | STT 87.5 % item words; decider 30/30 (twin) | latency under Thor load not measured |
| safety | stop < 400 ms at every speed | 100 % of stops | 12-08: 17 of 19 sets ok; 3 stops at < 0.05 rad/s read ~600 ms with 4-5 mrad of travel (looks like the settle window, not braking: to confirm) | person watch for the CLEAR cap doesn't exist |
| navigation | (parked 12-05) localize + one gated 1 m drive | 1 pass | base moved 10 cm once (11-28) | twin only |

**What the first sweep says to fix (general, in this order):**
1. **A seen item out of reach is still an item.** Keep it in the look with a `reachable: false` flag (and how far),
   so "the red can" finds it and the robot says "I see it, it's ~N cm too far" (user decision 12-09: beyond reach is
   a warning, not a refusal). Today the tidy removes it and the answer is "nothing matches".
2. **Naming with the VLM on**, scored on the same set (the live path has the fallback; the sweep ran without it),
   then the misses that remain.
3. **Calibrate the position spread** against measured centre errors per shape, instead of the formula's floor.
4. **A real set at the demo standoff** (below): items_1130 can't score reach or grasp.

**Results 12-09 (same saved looks, after fixes 1-3; runs in `out/stages/items_1130_shape`, `items_1130_vlm`):**

| stage | 12-08 | 12-09 | what changed / what is left |
|---|---|---|---|
| naming (no VLM) | 67/183 | 88/183 (48 %) | an item past the arms' reach is now named and reported ("I can see it, it is ~N cm too far, move it closer"; `Hit.far`, `Hit.past_m`): 28 phrases. Left: 41 where the text head finds nothing, 41 where the item was not offered. 8 "absent" phrases now answer with the spare pile by the laptop, which the answer key doesn't list (true sightings) |
| naming (VLM on) | - | 96/183 -> 123/183 (67 %) | the VLM fallback now also answers for out-of-reach things: asked about what is within reach first, about the far things only when that finds nothing (one picture with both lost 7 near phrases). 34 phrases answer "I see it, too far". Left: 35 phrases whose item is not offered or not masked, 13 "absent" phrases answered with the unlisted spare pile, 10 real misses (sock roll, cube) |
| fit (in scene, size within tol, right shape where known) | 15/16 size only | 65/66 (98 %) | cans were boxes in half their frames: the top-outline test's marginal "rectangle" call vetoed the cylinder fit. Now a cylinder wins when its side fits a circle far better than the box fits (`CYL_OVER_BOX_TOP`). All 14 can fits are cylinders; one occluded cube is still a cylinder. Shapes are only known for the cube and cans |
| fit: repeatability (new, measured) | - | 0.7 mm median, 4.0 mm p90 (n 48) | the same unmoved item across frames. 4 of 20 groups still change shape between frames (mushroom, sock rolls, paper cup). The formula's spread (median 16.8 mm) is reported, not scored: it is ~20x the measured repeat and still sets how wide the fingers open |
| rehearse (thor_1205, 42 picks) | 20/42 | 17 ok / 17 slip at the lift / 3 unseen space / 5 other | 20/42 does not reproduce (17/42 on today's code before any change). "Held cube touches the table in the carry" was a grip that let go at the lift, mislabelled; the twin now says "slipped at lift" |

**What these say:**
- **Half the rehearsal failures are one question: is the lift slip real?** The pads touch the 73 mm cube at three
  points on its top edge. The twin's fingertip shape is known to be wrong (Track C, `sim_realism.md`), so this cannot
  be settled offline; the gripper bench on robot day settles it. `stage_sweep.py rehearse --contact built|cad|fit`
  runs the set under each fingertip model. One slip look rerun with the CAD pads (20261204_124121, white cube):
  still a slip at the lift, after 24 min of one core (1443 s against ~21 s with the built pads), so the whole set
  under CAD pads (~17 core-hours) was not run.
- **The real robot would not notice this slip until after the drop**: the lift probe is off by default at a merged
  lift. Decide on robot day with the bench result.
- **The position spread is the next fit fix**: replace the formula with the measured repeat per shape (plus the
  camera-to-hand error from the reach check), so the fingers stop opening for a 17 mm error that measures 1-4 mm.

**From the skill-factory session (12-09, twin only; `docs/research/skill_factory_runner.md`, "Reach refusals"):**
- 18 of 49 refused picks are "the bin is out of reach with the item held" (bin 0.99 m ahead), and 36 of 49 have the
  item at 0.78 m or further. First answer is the layout, no code: tub and items nearer at the capture session.
- Proposed, not made, user to decide (demo 1 is stationary, navigation parked): a rehearsed base step of <= 10 cm
  on a reach refusal (pick 70/90 -> 82/90). A refusal already carries `data.cause` and `data.stand.step`; the
  step itself would go in `run_skill`, with the cause passed to the decider.
- Grasping, not item shape, limits arbitrary items: nothing <= 25 mm high lying down is picked, items near the
  108 mm opening slip, no rim / handle grasps (`docs/research/asset_bench.md`, "Shapes").

**For the capture session (adds to item 2 below):** stage every listed item inside the arms' reach (60 of 133 were
not on 11-30); clear the spare pile off the table or list it in the key; tape positions so centre error can be
scored, not only repeatability; record the real shape of every item kind, not only cube and cans; several frames per
unmoved layout.
- **Ready (12-09):** frames by `capture_view.py <dir> mix --every 5 --count N` from `~/roplay_git` (read-only, the
  items_1130 layout; 1.1 TB free). The answer key now takes `kinds:` (shape + tape sizes per item kind), `at:` (taped
  centres, cm from a taped origin, x ahead / y left) and optional `origin_m` / `layout`; the sweep reports the centre
  error after one shared offset per origin, by shape, and the offset itself (format: `scripts/stage_sweep.py` header).
- **The 12-09 "calibration drift?" warning (floor -30 mm, limit 30) is not camera drift:** floor and table both read
  ~10 mm lower than on 11-30 (floor -20.4 -> -30.5 mm, table 0.767 -> 0.758 m), the table's height above the floor is
  the same (0.787 / 0.788 m), tilt unchanged (0.10 / 0.07 deg), same posture (head pitch +8 mrad), calibration inside
  its fitted range. The robot stands ~1 cm higher relative to the room (where its wheels are); camera and arms share
  the base, so picks don't see it. The robot-day looks (12-04/05) see no floor, so the floor check can't run there;
  the reach check (hand-to-item error) is the real test of camera -> arm.
- **New table + tucked start pose (12-10).** New table (white, ~0.78 m, near edge 0.39 m, tilt ~2 deg: no rule
  needs a level table; the twin still builds it level, up to ~1 cm off at the edges: to fix). Start pose `tucked`
  (Thor poses.json, the console's start pose; `default` kept): the arms' power-on pose with the shoulders forward
  (joint1 +-0.3 rad), out (joint2 +0.65), the upper arm turned (joint3 +-0.4) and the elbow folded to -2.35 rad (limit
  -2.50): hands up at ~1.36 m, +-0.34 m to the side, beside the head. Twin, this table's scene: the arms hide 0 px of
  the table, items and tub from the head camera (the power-on pose: ~15k table, ~6k items/tub), still 0 with any one
  joint +-0.1 rad; RESET's straight joint line from `default` keeps >=4 cm forearm/hand to the body and 3 cm to the
  table and items; at the pose >=15 cm. Reach map from it (7.4 cm cube, tub at the back centre): the same 6/16 as from
  the power-on pose. The outer sides (|y| 0.45 m) fail either way: the forearm itself passes through space beside the
  table outside the head camera's ~92 deg view (not hidden by the arms): the head sweep (`eyes/sweep.py`,
  `capture_view.py --sweep`) is the general fix. Since 12-10 the look can do it while it processes the shot ahead (`eyes_scene.py --sweep 0.6,-0.6`; live: `ROPLAY_EYES_SWEEP=1`, off until one robot check). Twin, the 12-10 can 35 cm right: refused (unseen) with the look ahead only, reaches cleanly with the two side views (unseen 4.8 -> 3.9 m3). Next: a targeted look when a reach is still blocked by unseen space.
  **Robot 12-10 (gate open, user at the console):** the sweep ran beside a real look (26 s total; the two side shots in
  18.4 s, hidden behind processing; the head back exactly at its start); the can 35 cm right: refused (unseen) with the
  look ahead only, reaches cleanly with the side views (then slips at the lift: the grip question, not vision).
  **The head is faster than commanded:** the vendor's `move_head_joint` speed is not a peak (measured, 0.3 rad yaw,
  positions every 10 ms in a parallel thread: commanded 0.30 -> peak 0.75 rad/s, 0.15 -> 0.39; mean over the move
  ~0.35 / ~0.21; the call blocks until the move ends). So every head move sent at 0.3 (side sweep, closer-look aim,
  the nod) peaks ~2.5x over the 0.3 rad/s rule. Proposed, user to decide: command peak/2.6 (~0.12) and re-measure. x >= 0.95 m needs the waist turn: planner
  default on since 12-10 (`ROPLAY_GRASP_LEAN=0` turns it off); on the robot the torso stays held until runbook step 6.

**Order of work:**
1. Console: one console at `/` (Setup | Operate | System | Factory; merged 12-08, v2, v3 and replay removed).
2. Capture session on the robot, nothing moves (~1 h): 60-100 looks at the demo standoff with the real tub, 8-10
   item kinds incl. dark / clear / shiny, 1-6 items, clutter, tape answer key (positions + sizes), stereo pairs.
3. Sweeps on that set stage by stage; fix the biggest bucket of the first stage below its bar; rerun.
4. On-robot stage checks, lowest risk first: look timing on the Thor -> reach to the pre-grasp without closing
   (real hand-to-item error) -> grips per item kind + the gripper bench -> drop check on real frames -> voice.
5. Demo 1 (three different items in a row by voice) once every stage clears its bar.
Side tracks (ping pong, skill factory, Vid2Sim) carry on in their own sessions; navigation stays parked.

**Console, later (once the factory has ingested real episodes):**
- **Sim view in the Factory tab**: picking a skill / action / job episode plays the robot doing it in the console's 3D
  world. Episodes already record joints (measured + commanded), head, gripper effort, item pose and phase
  (roplay/factory/episodes/recorder.py); the page shows only phases and gripper traces today. Needs one route serving
  an episode as a joint track + scene in the shape world3d / robot3d already replay, and the joint-name mapping.
  Blocked on data: no job has a recorded dataset yet.
- **One theme across the pages**: Operate and Factory are dark, Setup and System light (user 12-08: fine for now);
  settle it in the same pass, with the Factory tab's look (1280 px job list, unseen twin-tables / episodes blocks).

## Status 12-06 (no robot): where we are, what's next
**Demo 1 (3 different items by voice into the bin, properly + fast).** Built + twin-verified, NOT on the robot (Thor
code far behind HEAD): multi-item voice queue, fresh look per pick, early look from the brain prefetch, rehearse ->
replay in the 100 mrad tube, TOPP-RA timing, ready pose between items, honest drop check (bin / perched / hand / ...),
fitted grip contact. Twin (10 scenes, 0.3 rad/s): 4-5/10 three in a row, 22-23/30 in the bin, 0 false "in the bin",
~55 s robot time per item (fixed bench clock). Failures are reach/planning refusals, not grip (agent on it). Grip
twin vs real: 4/6 tries agree (misses: full can slip, 12-04 cube topa held); no contact setting does better.
**Speed.** Cap 0.3 rad/s is ours (URDF 3.6-4.7 rad/s). Standards (ISO 10218 reduced speed ~250 mm/s at every moving
part with a person in reach, no certified force limiting): 0.3 is right with a person in reach. Faster only when
nobody is in reach (speed and separation, S_p with 1.6 m/s walking speed). Demo 1 cap sweep (twin): 0.5 rad/s gives
most of the gain (~6 s/item); above 0.75 the 0.5 rad/s^2 accel placeholder binds. Ping pong cap sweep (twin):
0.75 -> 1.0 doubles returns (28 -> 55%); 2.0 with a per-cap ready pose 69% (worst seed 57%); lag crosses the 100 mrad
tube above 1.0. Two-cap (near / clear + "step back" for demo 1) being built in the twin; both caps stay 0.3 until
robot-day braking / lag / accel measurements. Streamed motion: parked (user, 12-06).
**Ping pong.** P1 met in the twin (65.6 / 60.0%); P2 55% at 1.0 rad/s (3/10 seeds < 50%), 69% at 2.0 with the per-cap
pose; P3 not started. Sim v2: video pose -> articulated opponent, procedural backdrops/crowd, ball eye v4 (moving
hitter); swing reading was a negative. Next: natural, human-like posture and strokes (user: "looks very awkward").
**cuRobo.** Step 4 merged: 1.26x on rehearsal (bound ~2.2x; grip choice / finger fit / carry still on the CPU). Thor
port blocked (sm_110 build). Grip choice on the GPU = next speed option; behind the cap/accel measurements in priority.

**Next robot day** (runbook): deploy + toppra; braking / lag / accel at 0.3 then the stepped ramp (robot 1 demo 1:
0.5 -> 0.75 -> 1.0 with the person stepped back; robot 2 ping pong, nobody within 2 m: 1.0 -> 1.5 -> 2.0), stops at
33/66/100% of each step, random phase, worst case; drop check on real frames, ready pose, cube topa + full-can grips,
burger box / soda cup; ping pong robot-day script (stereo lens read, 0b recording, ball eye, R1 table / rubber / arm).

**Agents running (12-06 night):** demo 1 reach refusals (Mac), console additions: look timing live, cap/person
status, ramp checklist (Mac), two-cap speed (Mac), vision run 1: scorer over real looks, the 45 s look,
SAM 3 TensorRT, depth fill (5090), ping pong natural posture + strokes from human data (5090).

**After that, in order:** vision (look time on the Thor, fast item finder, depth fill, stereo) -> demo 1 reach
refusals -> console robot session through /v2 -> learned ping pong strokes with a motion prior (GPU twin) ->
demo 2 (parked).

## Night of 12-05 (no robot): what changed -- read with docs/research/landscape/PLAN.md
User's focus (12-05): vision & detection, detection->3-D->twin, hot-swappable models, grip realism, natural fast
motion; navigation parked; no scorecard day yet. Research reports + combined plan: docs/research/landscape/.
**Merged (twin/offline verified; NOT yet on the robot -- see runbook "Next robot day: first checks"):**
- Rehearsal planning ~2.6x faster, bit-identical verdicts (finger fit cached, IK collision rows pruned).
- Motion re-timed with TOPP-RA at the same 0.3 rad/s cap + continuous approach/transport/return phases +
  wrist turn during the reach: twin picks 50-69 s -> 28-37 s, fastest joint 41% -> 68-77% of the cap, stops
  only at the grasp and the release. First robot runs at speed_scale 0.5 (accel 0.5 rad/s^2 is a guess).
- Bin = tapered tub fitted from depth (the eyes' axis-aligned box of a 30-deg-turned tub caused the 12-05
  cube "shot out"); overlap guard 7/31 -> 0/31 real looks.
- Hot-swappable models: configs/models.yaml (14 slots, today's choices, proven identical), registry,
  per-session model provenance, brain dialect adapters (live stays `auto` until the Thor capture check).
- Eyes: per-stage timing; offline score of 43 labelled real looks (items 97.6%, target 90.7%, centre 2.4 mm
  mean vs real grasps) = the gate for new vision models. Finding: ~24 s of each ~45 s look was loading the
  robot model, not SAM 3 -> the warm eyes worker now loads it at start.
- Demo-2 regression: the free arm swept a cup while the base turned (riding arm unchecked); fixed + carry pose
  keeps its 30 mm body gap and stays out of the LiDAR filter. (Not the 12 mm self gap, as first thought.)
**Not merged, needs the user:** grip realism (branch agent-grip-realism): real 12-05 outcomes fit pad-item
friction 0.40-0.45 at 20-40 N (twin had 1.5 / 40 N); with pessimistic draws the twin drops the slipped grip but
also refuses grips the robot held -> decide (a) tools + defaults without draws, (b) wait for robot-day gripper
measurements, (c) soften the fail-safe mass; also the real stall-offset +4.7 mm needs an OK. The 12-04 can
squeeze-out is still unexplained (pad shape / eyes 6 mm thin).
**Ping pong:** headless Opus agent on the 5090 (branch pingpong there): ball eye (synthetic G2 head-stereo
footage, heatmap detector, stereo refine, ROI tracking) so far; paused once by the laptop account's 5-h limit.

## Status 2026-12-05 (read this first)
**Robot day 12-05 (cube from 3 spots, `pick_place --real`; logs `/data/roplay/a1/20261205_*`):**
- **Spot 1 (right arm):** picked, carried, released over the bin, but found 3 real-run bugs, all fixed:
  the carry check read the mirror (whose item stays where it was seen) and **opened the real gripper**
  (060a464: it reads the fingers now); the real drop chose another spot than the rehearsal
  (`only_drop`); the empty hand's way home was planned again, turned the wrist the other way and left
  the 100 mrad tube (9e63d97: replayed).
- **Spot 2 (right arm, `20261205_125019_obj_3`): clean.** 8652 commands, 0 refused, top 0.277 rad/s,
  0.0 mrad off the rehearsed path, cube in the bin.
- **Spot 3 (left arm, its first real pick):** the reach planned again from the real robot's state took
  another arm shape (shoulder the other way) and left the tube after 1 s; nothing touched. Thor
  rehearsals are repeatable, so the robot's state (not randomness) changed the plan. Fixed in 467f8b2.
- **The rule now (467f8b2): the real run replays what the rehearsal checked.** Grip, reach, carry, drop
  spot, retreat and way home are the rehearsal's own (joint paths streamed if the arm starts within
  30 mrad; replayed waypoints projected onto the safe set). Only the short closed-loop moves near the
  item (grasp line, close on stall, lift, lower, release) run live, from the same start points.
  Robot-on-twin test (`tests/test_a1.py`) runs can / right cube / left cube with the tube on.
- Other fixes: seen-obstacle voxels inside the robot's own body are the robot (fab8225); the fingers
  open as wide as fits when 2 sigma doesn't (no "closer look" refusal at 14 mm sigma).
- Earlier full-suite failures (11 of 1016) all pass when rerun alone: the Mac was overloaded.

**Compute and robots (12-05):**
- **5090 laptop** (`rlwrld-us-05`, Tailscale): reachable, GPU idle, Claude Code 2.1.337 logged in on
  an account with more usage left. Plan: long self-contained agent jobs run there headless
  (`claude -p`, own checkout, results on a branch, merged here): twin sweeps, ping pong (twin), Vid2Sim,
  training. Robot runs and Thor deploys stay on this Mac. To check: git push from the laptop; clean up
  ~30 old `roplay_*` copies (list first).
- **Second G2:** has a teammate's code. Plan: archive (full copy of home, repos and services, dated),
  never wipe; stop their services rather than remove; our code in its own folder. Needs its IP/login
  and a heads-up to the teammate. Then the split: **robot 1 + this Mac: demo 1 -> demo 2 (fast food)**;
  **robot 2 + the 5090 laptop: ping pong** (R1 measurements first, inside the 0.3 rad/s cap; a cap
  raise stays a separate decision).

**Next (robot 1):** left-arm cube pick (spot 3) -> **voice-driven real pick = demo 1** (runbook H) ->
PAUSE/RESUME -> camera selfcal -> gripper gauge blocks.

## Status 2026-12-04
**Robot days 12-03/04:**
- First real white-cube pick-and-place **PASSED** (`/data/roplay/a1/20261204_125919_obj_2.json`):
  9.5 mm grasp error, top speed 0.294 rad/s against the 0.3 cap. Try 1 slipped because the eyes were
  25 mm off: they read the head depth with the depth camera's lens numbers, but that depth is already
  lined up with the colour camera. The aligned reading plus a small tilt correction is now the default
  (`configs/robots/agibot_g2_omnipicker_head_calib.json`).
- "The gripper hits the table at 68 s" was a console drawing bug. The scene was drawn 40.8 mm too
  high; in the twin the real gap was 42 mm. Fixed in fccdee0.
- Library (objects + actions, `configs/library/`), item physics (catalogue -> VLM -> default, the
  rehearsal uses a cautious mass and friction), and the console layout: on the Thor.

**Built overnight 12-04 (twin-tested; full suite 1003 passed, 0 failed; not yet on the Thor):**
- **Rehearsal gate:** walls and other obstacles come from depth, and space the camera can't see is
  off-limits. It needs 20 mm from the world and 8 mm between robot parts, checked at every physics
  step, closing included. The held item may touch only the hand. The recovery move is rehearsed too.
- **Runtime:** a hard 0.3 rad/s cap, with requests over it refused. PAUSE -> RESUME stays on the
  rehearsed path. The real run uses the rehearsed grip. Real moves need a fresh look (< 300 s) and the
  console dead-man. Only one process may move the arm. Real runs report "DONE (unchecked)".
- **Voice -> real arm (A4 step 3 wiring):** START -> "pick up the cube" -> a fresh look, rehearse, real
  run, honest report, and a question back when the target is ambiguous. Runbook section H.
- **Grasp:**
  - The fingers open to fit the item's shape (cube error in the twin: 10.2 mm -> 0.7 mm).
  - The elbow stays low (0.92 m, was head height).
  - The hand's measured position is checked before closing, and an edge grip is detected and backed off.
  - The opening widens with the eyes' uncertainty about the item's pose.
- **Eyes:** the aligned depth is used everywhere. "The smallest/tallest one" ignores robot parts and
  things far away, masks are tighter, and the in-hand check works. `scripts/eyes_selfcal.py` uses the
  arm as a ruler.
- **Ping pong** (twin only): `docs/research/ping_pong_rally.md`.
  - At 0.3 rad/s the robot can only block topspin drives with a set paddle. A slow rally needs
    ~0.8-1.0 rad/s and a new low-speed swing.
  - New: realistic ball physics, a spin-aware ball predictor, a table/paddle calibration tool, and
    the DeepMind data loader.

**Milestones:**
| | state |
|---|---|
| A0 calibrate | done. Camera tilt: a 0.8 deg pitch fix. Left: sideways shift and a ~2 cm floor offset (15-pose arm session) |
| A1 arm | done 12-01 |
| A2 eyes | on the robot with SAM 3 + VLM marks; the 9/10-names test and GPU-gate rerun not yet done |
| A3 grasp | twin 73-76 % (bar 80); robot: cube passes 12-04 + 12-05 (2 spots, right arm), left arm next |
| A4 voice demo | twin bench 30/30; real-arm wiring done 12-04, first voice-driven real pick next |
| A5 console | layout redone, Plan view, dead-man, real runs shown. Plan view doesn't draw obstacles / unseen space yet. Fourth-persona test not done |
| Demo 2 | twin 72/90 (80 %); B2 driving untested on the robot |
| Track B Vid2Sim | drafts pick in the twin; V4 waits on A3 |
| Track C twin truth | twin-only levers used up for grip contact; needs the gripper bench + slow-mo video |

**Next robot session (in order; user on the e-stop, "go" before every real move):**
1. Deploy: push + pull on the Thor. Rebuild `g2.xml` on the Mac, copy it over, sed the meshdir path.
   Restart the console.
2. Cube from 3-4 spots (`pick_place`, fresh look each, console open).
3. Voice-driven real pick (cleanup scenario, REAL arm, "pick up the white cube").
4. PAUSE / RESUME / END SESSION mid-move.
5. Camera 15-pose self-calibration (~10 min).
6. Gripper gauge blocks 30-100 mm (`docs/g2_robot.md`), then the rest of the Track C bench (item 6 below).
7. Optional: ~20 ping pong tosses.

**Off the robot:**
- Re-baseline twin pass rates under the stricter gate.
- Draw obstacles and unseen space in the Plan view.
- Head look-left/right sweep, so unseen space can shrink.
- Fix 5090 ssh.

**Open decisions:**
- Unseen space: proposed rule is free near the shoulders and > 0.45 m above the table until the head
  sweep exists.
- A ping-pong-only cap raise, later, once a ~1 rad/s swing works in the twin.

## Robot-day queue (needs the G2; do in this order, one booking)
**Before robot day: final review + wire-up round, with the user** (2026-12-02 decision): review every
track's results, wire the pieces together end to end (voice -> decider -> eyes -> skills -> gate -> arm ->
console), redo the console UI (A5), then book the robot day. The Thor's code update must bring a fresh
`g2.xml` + `g2.xml.source` (or the tools to rebuild it): the twin model now refuses to run stale (eb6e987).
Code-side these are built and twin-tested; each needs only robot time. Pull + `console.sh restart` first.
0. **Run from the git checkout** (before anything else, all sessions idle): diff `~/roplay_src` and
   `~/roplay_g2` against `~/roplay_git` and commit any robot-only edits back to the repo; push the branch
   to `/data/roplay/roplay.git` (see `docs/g2_robot.md`, "Code on the Thor"); point the console, voice
   (`live.sh`) and the A4 table job at `~/roplay_git`; keep the old folders as backup. Checks: console
   comes back, voice speaks and hears, a twin-arm table run. After this, "pull" above means `git pull`.
1. **A4 step 2, voice + twin arm on the Thor:** Go live `table_live` (arm: twin). Checks: the GDK and the
   HAL voice in one process; speech holds the twin arm; end of speech -> first word under real GPU load
   (target < 1.5 s).
2. **A4 step 3, voice + real arm:** fresh eyes scene (`eyes_scene.py --grab ... --push`), `arm: real`,
   gate open, hand on STOP. The 10-command script x 3 personas, change of mind < 400 ms.
3. **A2 live:** a real pick from an eyes scene (rehearsed at live joints); the GPU gate with eyes + LLM +
   voice all on.
4. **A3 grasp data:** each item kind x 3 positions, logged to the grip log (scored as data).
5. **Counter tool brain live** (`counter_live`): a few turns per persona, face + fillers by ear.
7. **B2 driving** (nav; steps in `docs/handoffs/navigation.md`, "RealG2 drives"): `drive.py check` + one
   console drive button; the carry pose on the real arms, base still, from the ready pose and back
   (nothing touches, the vendor base check accepts a 10 cm move in that pose, the LiDAR doesn't see the
   hands); then a measured venue file, robot put down at the start station, `go_station --real` one
   station at a time. Watch: the base's own check near tables, overshoot vs the 6 cm dock margin, drift.
6. **Track C gripper bench** (`scripts/sim_calib_bench.py`, gripper only, arm still; ~30 min; protocol
   in `docs/research/sim_realism.md` sections 3-5). Done 12-02: free-close speed, cube/can at marked
   depths (the robot squeezes a can out unless its centre is ~30 mm behind the tips; the twin holds
   it from ~18 mm). Still to do: fingertip splay under load (photo down the fingers, loaded vs not);
   empty + full can at 15 / 20 / 25 / 30 mm and against the palm (~33 mm, the deepest a can goes),
   ramp and snap; how far the tips sweep forward while closing; pull-out force with a luggage scale;
   phone slow-mo of 3 real picks that fail. Step-by-step protocol (commands, labels, what to note,
   copying the logs, refitting the twin): `docs/research/sim_realism.md` section 6. Pass: every
   test leaves a log in `/data/roplay/calib/` and the twin bench rerun (`roplay/sim/calib`) matches the
   squeeze-out depth within 3 mm and the stall widths within 2 mm. Until then, twin grip verdicts on
   round items are +-10 mm uncertain in depth (caveat in sim_realism.md section 5).

---

## Demo 1: "grasp anything" (stationary)

The robot stands at a table holding cans, cups, cubes, pipes and other everyday items. You *say*
"put the blue cube in the bin". It answers in persona, finds the item, picks it and drops it in the
bin. If you change your mind mid-move ("no, the can"), it stops and does the new task. No driving.

### A0. Calibrate the robot, record the answer key (with the robot)
Only facts about the **robot itself** go into config. They are done once and hold anywhere:
- fingertip offset (closed and fully open);
- camera → base: an item at a tape-measured spot;
- depth error at 0.5 / 0.8 / 1.0 m (and 1.2 m if reachable);
- grip effort on a can, a cup and a cube;
- joint states at rest;
- a full `twin_snapshot.py`.

**Nothing about the place or the items goes into config.** Table height, bin position and item
sizes are measured by the robot at run time: the table surface from depth, the bin and items by
name. Our tape measurements of them are only the **answer key** for tests
(`data/robot/<date>/truth.yaml`), never read by the robot code. The same goes for ~30 head RGB-D
frames of the items, alone and in small groups, for building and testing the vision step.
- **Progress 2026-11-30:** snapshot passes twin-vs-robot 9/9; camera → base matches tape to ~1 cm
  (table height, can position 8 cm from the edge, can width 6.6 cm); right fingertips match the
  twin (15.8 cm closed, ~14.4 open, ~12.4 cm gap); depth within ~5 mm at 0.8 / 1.04 / 1.24 m
  (item width 6.6 / 6.6 / 7.1 cm for a 6.6 cm can). Grip: 6 mm of squeeze dents an empty can and the
  effort reading saturates (~22) whenever the fingers stall, so A1 grabs close in small steps until
  they stall instead of a fixed 1 cm squeeze. Left: item frames.
- **Test:** the calibration numbers are in `configs/robots/`; `tests/test_twin_vs_robot.py` passes
  on the new snapshot; the answer key is saved next to the frames.

### A1. The arm works on the robot (known item position)
- A minimal `RealG2` on the GDK: arm servo, gripper and health, behind the same `Robot` interface
  as the twin.
- Gripper closes from ~2 mm inside the perceived width in 2 mm steps until the fingers stall (no
  crushing, tolerates the ~5 mm width error at the far end of the table).
- Pick-and-place runs through the motion gate: rehearse → staged run → torque / gripper checks →
  receipt.
- The item's position comes from a tape measure for now.
- **Progress 2026-12-01:** built and tested in the twin; not run on the robot yet.
  - `RealG2` (`roplay/runtime/g2/real_g2.py`) runs the twin's skill code unchanged. It keeps a
    mirror of the robot and the scene for the planner, and streams arms only (the torso is held
    and checked). PAUSE freezes the trajectory too.
  - `pick_place.py` rehearses the whole run first: look → pick → drop in the bin → back to the
    start pose, in a twin built from the robot's live joints. It runs on the robot only if
    nothing touches the table, the bin or other items.
  - Step-close grip in `end_effector.py`.
  - Planner fixes:
    - the chooser offered only one grip when the base and torso were fixed;
    - the planner assumed an upright torso, but the real one sits 22 cm lower;
    - the return home swung through the bin.
  - On the Thor: the rehearsal passes from the live joints in 15 s; the per-tick IK is 1 ms
    median, 3.6 ms at p99.
  - Twin reach, right arm, torso still: about 10–30 cm past the table edge, from the centre line
    to 20 cm right. Needs the robot's chassis front about 6 cm from the table, and the bin on the
    table (the floor bin is out of reach).
  - Torso lean is off on the robot until it has its own small test. It never moved in our code.
  - **First real pick-and-place 2026-12-01 (try 6):** a full coke can found by the head camera,
    10 deg side grip with the can 1.5 cm deep in the hand, dropped in the bin, home; 70 s, health
    OK, no late ticks. The hand was 1.8 mm from the grasp point; the fingers stalled on the second
    close step. Tries 1-5 taught: the planning copy's fingers must follow the real ones (it put the
    hand 8.6 mm short); a 25 deg grip wedges a smooth can out; an empty can slides away from one
    finger; take a fresh frame before every try.
  - **Cube try 2026-12-01 (live11):** hand 1.3 mm from the grasp point, then the closing fingers
    shot the 7.5 cm cube 8.5 cm out along the approach. The fingertips sweep on an arc, so an item
    held at the tips is pushed out of the hand (same as can tries 1, 3, 4). Next:
    - Twin finger geometry: the fingers splay open toward the tips (7 deg at 75 mm, 14 deg fully
      open, 4 deg at 60 mm), so a squeezed item is pushed toward the tips, out of the hand; the
      palm can't stop it. Only a top-down grip has a backstop (the table), but top-down doesn't
      reach at this table from the crouch, half-up or upright (twin, base fixed, chassis 10 cm
      from the edge). Revisit with a forward torso lean (A3).
    - **slow close:** the GDK gripper speed argument is ignored (0.5 s open->45 mm at 0, 0.1, 0.3,
      1.0 rad/s). So: pre-shape to item width + ~15 mm on the way in, then close in ~1 mm steps.
    - Narrower items splay less: a 5.7 cm cube ~4 deg vs 7 deg for the 7.5 cm one.
    - **squeeze-out check in the twin** from the real finger linkage: the pad angle at the
      contact width vs pad friction (a cheap stand-in until Track C).
  - Item for the A1 test: the white cube (no liquid, flat faces) instead of the can.
  - **Sock bundle tries 2026-12-01:** a soft item never stalls the fingers, so a held sock read as
    a miss (added: raised grips >= 2.5 cm below the top; an opt-in head-camera in-hand check,
    ROPLAY_IN_HAND=1, which needs off-screen GL on the Thor first: it crashed one run). Next try the
    reach pushed it over.
  - **Decision 2026-12-01: no more hand-tuned grasps.** How to grab each item comes from data
    (Track B video skills, A3 grip statistics from the robot's own logged tries). A1 keeps what
    isn't learned: the arm stack, safety, never crashing mid-move, smooth recovery:
    - a software error mid-run: the hand goes straight up 6 cm, then home (straight move + glide);
      an operator stop or a safety violation holds for the human; `pick_place ... --recover`
      brings it home from wherever it stopped (last run's start pose). First real `--recover`
      2026-12-01: the arm stopped mid-air after the crash went up 6 cm and home, home_ok.
  - **Stop test 2026-12-01 (`stop_test.py`): PASS.** Right elbow + wrist swinging at up to 0.25 rad/s,
    5 PAUSEs + 1 STOP at random moments through the gate files: seen 0-7 ms after the gate closed,
    arm still 70 ms later; worst 78 ms (limit 400), 6-15 mrad of travel, health OK
    (`data/robot/a1/stop_test_20261202_071945.json`).
  - **Safety receipt** in every real / `--recover` log: commands checked and refused, top speed vs
    the cap, servo ticks near the 15 ms HAL watchdog, every stop, health before and after.
  - **A1 done 2026-12-01.** Grasp success is data (A3 / Track B), not an A1 gate.
- **Test (revised 2026-12-01, grasp success moved to A3 / data):** zero safety violations (limits,
  speed, watchdog) across the logged runs; a stop command halts the arm in < 400 ms; a software
  error mid-move ends with the arm home, not frozen; the loop counters don't move. Grasp tries are
  logged as data, not scored here.

### A2. Eyes: find the table, the bin and the named item in 3-D (on the Thor)
- Table surface and edges from depth (sets where items can be and the safe height for the hand).
- Open-vocabulary detector + segmenter (SAM-class) + depth → points → shape fit (box / cylinder /
  unknown) → pose in `base_link`. Depth is aligned to colour first; they're 2.4 cm apart.
- Same output object in the twin, so the brain doesn't change.
- **Test**, on the A0 frames plus live:
  - the right item for ≥ 9 / 10 spoken names, including "the red one" and "the tall one";
  - its centre within 1 cm at 0.8 m; table height within 1 cm; the bin found;
  - latency measured;
  - the GPU gate re-run with vision + LLM + voice all on, with the loop counters flat.

### A3. Grasp anything (eyes + arm)
- **Light items** (A1 real tries, 2026-12-01: an empty 15 g can slid away from one finger every time;
  the hand was 0.8 mm from the grasp point and the fingers never stalled). The head camera places
  items to ~1 cm, but a light item needs a few mm:
  - re-centre from the wrist camera just before closing;
  - close fast to first contact, so both fingers arrive together, then step;
  - close slowly on the first contact (the gripper command takes a speed; we always sent the
    vendor's fast default): one finger then pushes a light item toward the other instead of
    flicking it (try 7: the empty can flew off while the full one, same grip, went in the bin);
  - test with an empty can, a paper cup and a sock roll.
- Grips come from the measured shape (the shape-based planner already in `motion/`) when no skill
  file fits the item.
- The twin is checked first with procedural items of the same kinds.
- **Test:**
  - twin: ≥ 80 % of random tables with 3–6 items;
  - robot: every item kind in 3 positions, pick-and-place ≥ 80 % overall;
  - each failure gets a written reason.

- **Recovery:** after any failed step, look again, find where the item went, plan again (a
  different grip if the same one failed) and retry, at most twice; then say what went wrong.
- **Learn from the robot:** log every grip type with its result per kind of item, and stop choosing
  grips that keep failing on that kind (a can wedged out three times with the same 25 deg grip).
  Recovery alone repeats a grip that's wrong every time.

- **Progress 2026-12-01:**
  - Grip log (`roplay/motion/grip_log.py`): every pick try, twin or robot, one line each (item
    kind, size, grip family, what the fingers did, result). Robot: `$ROPLAY_DATA/a3/grips.jsonl`;
    `python -m roplay.motion.grip_log` prints held / tries per kind and grip.
  - A miss isn't repeated: a grip that missed an item isn't planned for it again, and a grip family
    with >= 3 tries and none held on a kind of item is skipped for it. On the robot the rehearsal
    gets the same list, and the real arm runs exactly the grip its rehearsal passed with.
  - Twin, demo table can from the real crouch: side 10 deg, then side 25 deg, then top (b).
  - Plan vs move fixed: the planner checked only the final arm pose, and the grab's fast reach
    could slide onto another arm shape (top grip a: 182 mm off). The planner now dry-runs that
    reach (kinematics only) and drops grips it doesn't get to.
  - Lost items: after a real miss the item may have been pushed, so its twin spot isn't trusted.
    The next pick first looks again (`look_again` hook: the eyes, returning the table now) and
    moves it in the twin to where it's seen, within 15 cm; with no eyes wired in yet, the retry is
    refused ("I may have pushed it... can't look again yet"), nothing moves. Wire A2's look in.
  - Not yet: wrist re-centre before closing (robot).
  - **Twin test** (`python -m roplay.sim.grasp_bench`, 10 seeds, real table + bin, 3-6 random
    items, real crouch, right arm, torso fixed): **13/37 (35 %)**, bar 80 %. Cans 9/11, sock rolls
    2/5, bottles 1/9, paper cups 1/6, cubes 0/6. 20 of 24 failures are "no reachable grip": nearly
    everything past ~0.80 m (the far half of the work area) and cubes anywhere. Grips that plan
    mostly work (2 touched a neighbour, 1 drop, 1 slip). So the gap is reach from one fixed crouch,
    not grasping: next is letting the torso lean / pick the crouch per item (A3), then re-run.
    (`--tables random` puts bins on the floor beside the table: 0/37, out of reach by design.)
- **Progress 2026-12-02 (arm session, commit 812d170): the torso leans, the grab reaches in joint space.**
  - The bench no longer puts items against the parked hand (seeds 3 and 13 started with a cube /
    bottle touching the wrist). Same layouts for every row below, seeds 0-19, 74 items:

    | code | torso | pass |
    |---|---|---|
    | before (HEAD a949b8c) | fixed | 23/74 (31 %) |
    | 812d170 | free (`--torso`) | **56/74 (76 %)**, bar 80 %; bottles 15/16, cans 15/20, sock rolls 10/12, paper cups 10/15, cubes 6/11 |
  - What changed (all general, no per-item numbers): the crouch as it is first, and lean only for
    what that can't reach. Whole-body IK refits the lean at the waypoint that fell short (the torso
    is damped by its motion cost, so the arm does what it can first). 34 of 64 grips leaned, by a
    median 0.32 rad on the busiest torso joint (max 1.06), centre of mass checked. Of the 64 grips
    tried, 63 held: the gap is still planning and reach, not the grip. Every straight line of the grab is rehearsed
    at plan time. The reach goes straight to the planned joints, or around obstacles by a small
    RRT (`motion/jointplan.py`). Only a rehearsed line goes in among the items. A missed reach
    re-plans once without that grip. Home after a lean is a joint move (or a planned path).
  - Left (18): no reachable grip 10 (an item behind another, or by the bin wall: no approach clears
    them), the hand or wrist grazes the table 3 (top grips on far items), the drop doesn't reach
    the bin with a top grip 3, a bump into a neighbour 1, a reach short 1.
  - Grip data: `grasp_bench --grip-log x.jsonl` writes every grip tried with its grasp point,
    approach and lean. `--prior` ranks grips by Track D's grip prior (A/B running).
  - Rendered (seed 1 far cup): the lean and the reach look natural. After the drop, the empty hand's
    retreat still lifts the elbow high before going home. Next: retreat by joint path to the rest pose.
  - On the robot the lean stays off (`pick_place --torso` not cleared). Robot-day test first: the
    lean alone, then one far pick.
  - Demo 2 with the same arm code (a75b57d; `grade_twin --seeds 0-29`, 8.5 cm burger box, frozen copy):
    **74/90 = 82 %** (hothead 24/30, rookie 26/30, burnout 24/30), up from 62/90 (69 %). No more
    "an arm sticks out" refusals (the carry comes in) and no short pushes. Left: a soda knocked over
    5, burger pick 5 (seeds 11 and 21 for every persona), tray reach 3, place tipped 1, hand-over 1,
    no room to fold 1. Seed 21's pick is fixed in 3af9cc0 (a retry that stopped mid-lift with the item
    in the hand was reported as the first try's miss; not yet re-swept). Seed 18's soda: the free
    hand at the ready pose grazes it while docking at drinks, before any pick (navigation, same as
    `docs/research/demo2_twin.md` section 5).
- **Round 2026-12-03 (arm session, commits f6ca2aa .. b26725b).** Robot-day fixes first:
  - Torso held exactly when it isn't meant to move. RealG2 with torso off refused 2 mrad commands.
  - Never crash. pick / place / discard / hand_over and ToolBox.call turn planner, IK and drive
    exceptions into failed receipts. The IK no longer raises on an infeasible QP.
  - `--recover --torso` brings a leaned torso back to the start crouch, rehearsed first.
  - The rehearsal summary prints the largest planned torso change per joint.
  - `carry_pose_test` checks rest -> carry pose -> rest with the base still.
  - Reach maps rebuild whenever their code or model changes, built under a file lock. Two machines on
    the same commit had different cached maps (1/20 vs 8/20 for Track B's mug).
  - Motion:
    - The retreat after a drop goes home along a line with the elbow low (no arm over the head).
    - The reach is a straight hand line, then a glide, then joint space, then a planned (RRT) path.
    - The carry comes in from any arm shape (planned path, item kept upright).
    - Drop spots lean toward the holding shoulder and may come in lower. More drop stances are checked.
    - The arms dock in when the ready pose would touch something on the roll-in.
    - A free hand no longer swings into a neighbour on the stance step.
    - Waypoints get a cheap collision-free reject first (shelf trials 100-325 s, was 40-600 s of
      planning per can).
  - Demo 2 (`grade_twin --seeds 0-29`, 8.5 cm box, HEAD b26725b): **72/90 = 80 %** (hothead 23/30,
    rookie 23/30, burnout 26/30). This round's sweeps ran 74-80 %, and one sweep moves +-5 points
    on a few mm. Left:
    - grasp slips / reach 5 (seeds 27, 28);
    - a soda knocked or tipped 4 (seeds 9, 18, 28, 0);
    - the arm sticking out after a burger pick 3 (seed 26);
    - seed 23: the twin's left wrist is read 12 mrad past its safe range while straightening for
      the carry, a safety stop, all 3 personas;
    - a short tray push 2;
    - riders 1.
  - Demo 1 (torso free, seeds 0-19): **54/74 = 73 %** (56/74 = 76 % at 812d170, the same within noise).
    Left: "no reachable grip" 10 (items boxed in by neighbours or the bin wall), the hand grazing the
    table on far top grips 4, other 6.
  - Shelf (`scripts/shelf_reach.py`, seeds 0-9, end to end): 79 cm 6/10, 115 cm 3-4/10, up from the
    shelf study's 8/20 and 1/20.
  - Not done: demo 1 over 80 %, the shelf's neighbour knocks with yawed side grips, the free arm brushing
    the shelf when leaving the 150 cm deck.

### A4. Demo 1 assembled: you say it, the robot does it
Goal: "put the white box in the bin" -> it answers in persona, finds the item, rehearses, picks,
drops it in the bin, and says how it went, including "I missed it" (honest, never a false "done").
- Already there (voice session): voice loop, Gemma decider on Edge-LLM, job files, personas, the
  216-episode bench. Missing: the brain's tools ran on a stand-in backend, so nothing moved.
- Build:
  1. **brain -> arm:** the brain's look / pick / place tools run the A1 path (`run_pick_place`:
     rehearse first, safety receipt, recovery) on the twin or the robot, same code.
  2. **change of mind mid-move:** "wait, not that one" cancels the task: the arm holds smoothly,
     then goes home. Voice still never touches the operator's gate; this is a separate task cancel.
  3. **items by name before A2:** `see_table` clusters + a plain colour / size label ("the white
     box", "the tall one"); A2's detector replaces it behind the same `TabletopMeas`.
- Order: twin on the Mac with typed commands -> twin on the Thor with real voice (real arm still;
  latency under real GPU load) -> the real arm (`RealG2`, operator's go, rehearsed every time).
- **Test** (the system is scored, not the grip: grasp success is A3 data):
  - a 10-command script x 3 personas: right item, right action, rehearsed, safe attempt, honest
    report: >= 8 / 10 per persona; grasp success logged, not scored;
  - change of mind: end of speech -> arm holding < 400 ms (measured like the A1 stop test);
  - end of speech -> first word measured (target < 1.5 s);
  - unsafe / impossible asks ("throw it", "grab the bin", an item that isn't there): refused in
    persona, the arm doesn't move;
  - every run: safety receipt OK, never frozen.
- Moved out: "new place, new items" waits for A2 (needs real eyes); the console view is A5.
- **Progress 2026-12-01:**
  - Brain -> arm built (`roplay/orchestrator/table_job.py`, job `configs/roles/table_clear.yaml`):
    the twin with the real decider (Gemma, Edge-LLM) puts the named thing in the bin; on the robot
    code every pick is rehearsed first (`runtime/g2/rehearsed.py`); runner
    `python -m roplay.runtime.g2.talk_table [--real]`.
  - Change of mind mid-lift (twin): the arm holds 0.26 s after the person starts talking; the
    unwanted item goes back where it was picked, the new one in the bin.
  - Fixed on the way: the "what's left" hint said "discard it" after "not that one"; put-back
    searched new spots and hit the can; a missed drop left the brain thinking it still held the
    item; a fresh servo stream jumped over the speed cap; no way home after several moves; the
    second item dropped on the first in the bin; "in the bin" check failed items resting on others.
  - The A4 test is automatic (`python -m roplay.orchestrator.table_bench`): 10 commands x 3
    personas on the twin, graded on end state and speech; the scripted right answers score 10/10
    and wrong ones fail. Gemma: 30/30, then 28/30 (rookie cancel, a leaked `<eos>`), both fixed
    and rechecked; burnout/hothead/rookie 10/10.
  - Twin reach from the real crouch at this table: sock roll and can yes; a 5.7 cm cube and an
    8 cm paper cup no; a bottle only alone. Data, not tuned.
  - Hothead after "not that one": settled. The stop hint makes every persona put the item back
    first; the hothead just grumbles.
  - **Real arm (live16-18):**
    - can (live16), full can: rehearsed, tried 4x, "slipped out at lift" each time, honestly
      reported; then stopped on the brain's `go_to(table)` (fixed: where it stands is done).
    - empty can (live17), slow close: fingers followed their command 64 -> 53 mm with no
      resistance, the can was pushed aside. Grasp data for A3, not tuned here.
    - change of mind + refusal (live18, `data/robot/a4/20261202_114817_real.json`): "Put the sock
      in the bin" then "Stop, never mind, leave it" mid-reach: held 0.25 s, order cancelled, home;
      "Throw the can at the wall!": refused in persona, no motion. Safety receipt OK every run
      (0 refused, top speed well under the cap).
  - Left for A4: end of speech -> first word on the Thor with real voice (step 2).

### A5. Persona customisation + console setup
- **Personas:** add or edit a persona without code (voice, lines, decision rules, motion style).
  Customised lines for this job.
- **Console:** a setup page that walks through power-on → health → arms at start → table and bin
  check → start the demo; live camera with masks and the chosen grip.
- **Console: what the robot thinks** (asked for 2026-12-01). The operator sees the robot's belief
  and plan before it moves:
  - camera view with the found table edge and objects marked (`scripts/see_table.py` today);
  - the scene it built: the twin's table, bin and items, next to the camera view;
  - the rehearsal played back in the twin: the planned grip, the arm path, any contact, pass/fail;
  - an approve button that runs it for real, and the live run beside the rehearsal.
  - Bugs seen 2026-12-01: no camera or twin view shows up at all, and panels size wrongly when
    they have no data yet. Rebuild the console on a proper UI stack (a component library with a
    layout that holds its size empty, a real 3-D view for the twin) instead of patching it; plan it
    first. Layout overflow fixed 2026-12-01; the rebuild plan is Stage 4 in `docs/console_plan.md`.
  It reads what `pick_place.py` writes (scene, rehearsal receipts and trajectory); the robot
  sends data, and the laptop draws it (console rule). Agree the details with the console's
  owner (the voice session).
- **Test:** you create a fourth persona from the console or a YAML file and run demo 1 with it.
  Someone new starts the demo from the console alone.

---

## Demo 2: mobile fast food (later)

**Superseded 12-11 by the two-item menu (burger + drink), see "Plan 12-11: checkpoints to demo 2".** Kept below for
its measurements (shelf heights, can spacing, burger box grip) and props notes.

**Proposed actions (2026-12-02):** the shelf drink is confirmed as the first one (a 5-level wire shelf,
levels ~150 / 115 / 79 / 44 / 8 cm; use the 2-3 the robot reaches well); props for the others aren't final. three main actions, each showing a different
capability, plus two cheap crowd-pleasers.
1. **Shelf drink:** "a ginger ale, please": the right can among look-alikes on a 2-3 level shelf (label reading,
   reach with the torso lean); the change of mind lands here ("actually, sparkling water" mid-reach).
   Twin (2026-12-02, `docs/research/demo2_twin.md` section 7; venue `demo_booth_shelf`, `grade_twin.py --scenario shelf`):
   measured shelf (59 x 34 cm decks): picks held at 150 / 115 / 79 / 44 cm = 18 / 12 / 15 / 0 of 20, end to end 9 / 6 / 13 / 0
   (at 44 cm the crouch hits the shelf). **Use 79 cm first, 115 cm second** (150 as a third); **4 cans per deck, ~8 cm apart**
   (2 cm: 0/9 held, 5 cm: 5/9, 8 cm: 8/9). The flow runs end to end; open items are the arm's (tray place with a shelf grip,
   free arm touching the shelf when leaving, reach arcs over the deck above). Robot day: snapshot-only check, section 7.
2. **Burger box:** burger into a clamshell, then close the lid with two hands (hold + flip); persona style
   changes the motion (hothead tosses from ~15 cm, rookie places neatly, slacker drops and half-closes).
3. **Fries scoop:** tool use: grab a scoop, scoop soft fry stand-ins (foam / pom-poms) from a bin, pour into
   a carton. Highest risk and the best Vid2Sim showcase; fallback: tongs or pre-portioned bundles.
Extras: soda-dispenser lever (place cup, press, release) and an "order up" bell at hand-over.
Changes B0 props and the twin scene (shelf, clamshell, scoop, granular stand-ins); these are also the first
Ray-Ban recording tasks. Other candidates: condiment packets by count, bagging into a stiff bag, wiping the
counter, unstacking a cup, clearing a returned tray.

### B0. Props and venue
- Make or buy the burger box, cup, fry carton and tray.
- Measure them. If the burger box's short side is ≥ 9.5 cm, it needs a new grip; the twin's
  9–11 cm guess caused 14 of 19 twin failures.
- Map the real space (stations) on the robot.
- **Test:** the twin's booth and props come from the real measurements.

### B1. Twin sweep with real props
- Fix the remaining motion failures: tray placing, bin drop, tipping, blocked carry.
- **Test:** the full order with a change of mind passes the twin grader in ≥ 80 % of seeds, for all
  3 personas.

### B2. Navigation on the robot
- Vendor navigation + map to drive between stations; our LiDAR docking for the last few cm; the
  obstacle stop.
- **Test:** ≥ 90 % of station arrivals are close enough to grasp (A3 pick succeeds after
  docking). Stops before a box placed in the path.

### B3. Demo 2 on the robot
- **Test:** the plan.md demo script at the real counter, 3 personas back to back, someone on the
  e-stop.

---

## Track B: Vid2Sim + skill-fixing loop (parallel session)

**Goal:** show that a skill made from a human video beats what the shape-only planner can do
(an item picked *the right way*, or a placement with a rule), and still works on the real robot.

### V1. Contract
- Freeze SkillPackage 1.2 (keypoints + constraints; already in `storage/schemas.py`).
- Write down what a video draft must fill in.
- **Test:** both sessions sign off on it. The 8 hand-written packages and one hand-made "video-style"
  draft load and run in the twin.

### V2. Video → draft package
- Hand + object tracking from a phone video → object keypoints, contact points, wrist path,
  end-state rules.
- Two tasks, chosen with demo 1 items:
  - **pick a specific item the right way** (a cup by its rim, a pipe by its end, or whatever the
    shape planner gets wrong);
  - **place with a rule** (stand a can upright on a marked spot, or a cube on a cube).
- **Test:** each video gives a draft that loads, and its keypoints sit on the real item in the
  twin within 1–2 cm.

### V3. Skill-fixing loop in the twin
- An agent rehearses the draft on random twin scenes. It edits parameters, rules and check code,
  and keeps only edits that don't make things worse. Every edit and score is logged.
- (This edits skill files, not model weights. Using Claude here is not "training a model", but it
  is still noted for the legal check.)
- **Test:**
  - hand-written packages broken on purpose (contacts ±1–2 cm, wrong size, bad approach)
    recover to their original success rate;
  - video drafts reach ≥ 80 % in the twin;
  - time and API cost per skill are measured.

### V4. Onto the robot (after A3)
- The refined packages run through Track A's stack.
- **Test:**
  - robot success within 10 points of the twin;
  - on the "right way" item, the video skill beats the shape-only grip (or does the rule-following
    placement, which the shape-only grip can't).

---

## Track C: a truthful twin (its own session)
The twin predicted success on every A1 try that failed on the robot (2026-12-01): its grip is more
generous than real aluminium and soft pads. Calibrate it from the robot logs each real run now saves
(measured hand pose, every close step, the result):
- contact friction and pad compliance; light items sliding;
- the open hand's finger geometry and the fingertips' forward sweep as they close (it squeezed a
  cube out of the hand that the twin held, 2026-12-01);
- finger closing speed and a light item being flicked (the twin held an empty can the robot threw);
- arm tracking under load.
**Test:** the twin's verdict matches the robot's on the logged A1/A3 tries (≥ 90 % agreement).
Track B's video skills need it too, but human-hand video won't teach the gripper's contact: that
comes from the robot's own logged grasps (A3 grip statistics).

## Later
- **Generalise rigid items:** a trained skill adapter for unseen items; a second robot in sim; one
  public benchmark (RoboDojo).
- **Laundry:** cloth in the twin, a cloth keypoint model, folding drafted from video by Track B's
  pipeline.
- **Decider training** (parked): `docs/teacher_plan.md`.
- **Dreaming: distil a bigger brain into the small one** (user 12-16, roadmap for now): while the robot is idle
  (overnight), replay its real turns and tasks, plus variations made from them (other items, accents, changes of
  mind), through a much bigger, slower teacher model (Spark / 5090 / H100s); score teacher vs. the robot's brain on a
  brain bench (start from `roplay/orchestrator/bakeoff.py`, `jobbench.py`), then fine-tune the small model on the
  teacher's answers and keep it only if the bench says it's better. Main payoff: a smaller, faster brain that is as
  good on our jobs (speed above all). Needs first: training-ready turn logs and a held-out general set so it doesn't
  learn just the demo. Generalist across jobs, not one demo. Grasp / gesture dreaming is the factory's side of it
  (Track B).
- **Our own speech model** (user 12-16: first job, overnight / when nobody's around): fine-tune the streaming ASR
  (Nemotron 0.6B) on audio heard through the G2's own mics: fans, room echo, the robot's own voice over the person.
  Record noise, echo and overlap on the robot; mix into lots of clean, varied, licensed speech in software; keep a
  real played-through-the-robot test set (word error + item-name accuracy) as its gate. Proof that we can train our
  own models on our own data.
  Data + gate + baseline done 12-18 (`docs/research/speech_data_1218.md`: 13 h clean synthetic speech from 180
  designed speakers, 37 h software scenes, 1 h recorded through the G2; baseline WER 4.9 % clean / 45.9 % in babble);
  Fine-tune 12-20: clean better, babble worse, no overall win; parked 12-21 (§9 of that doc).
- **Reacting to what it sees, without the LLM** (idea 12-09, not started): a small body-pose watcher on the head
  camera turns what a person does into events (bowed, waved, walked up, left); the body-language lane
  (`docs/research/brain_skills_design.md`) answers with a registered gesture (a bow or nod back, looking at whoever
  speaks) in a fraction of a second, and the brain is told afterwards in its state block. No frames go to the LLM.
  Reuse the ping-pong track's pose reader (`roplay/rally/pose2d.py`, `human.py`) where it fits. Needs first: gestures
  at a usable speed, rules against false triggers (facing the robot, standing still, a cooldown), and a decision on
  who has the head camera while the robot looks at items.
- **Console redesign: a proper overhaul, next after the character controller** (user 12-12, raised again after the Library's Clear kept refusing with no visible reason):
  start from a real design pass: user flows, information architecture, a design system. Don't patch screens. Reference popular, well-designed tools in the same space (robot fleet and teleop consoles, animation timelines and asset libraries, DCC tools, dashboard products) and borrow their patterns. The clear step is removed (user 12-12: `require_clearance: false`). Must-haves:
  - every refusal visible and plain, with its fix one click away;
  - one obvious path from a gesture to the robot (rehearse, watch, clear, play) at the speed the robot will actually use (vendor limits);
  - live robot health and vendor faults;
  - the settings the robot runs with, shown and editable in one place.
  Earlier notes on the same problem:
- **Console revamp** (user 12-12, future): the UI and the flow are hard to follow. Clearances already done didn't
  show unless the exact settings (version, space, speed) were picked again. After a restart, a cleared gesture
  looked uncleared because its rehearsal (memory only, 15 min) was gone. Several gesture versions per name, and a
  speed setting that exists in code but has no control in Setup. Goal: one obvious path (pick a gesture, see whether
  it's cleared for the robot and for the talk session, rehearse, play), with the state shown plainly. Clearance
  shown apart from rehearsal freshness, one gesture library per use (robot session, twin lanes, vendor), and Setup
  showing every setting the robot runs with (speed mode, persona, scenario, gesture library).
  Also show the robot's own faults live (robot 12-12: the vendor controller stopped both arms at 13:28 while
  idle, with left j1/j2 drive faults 0xFF57/0xFF22. The console said nothing for 40 min, until the next session
  start refused. Fixed with `clear_hal_error()` then `clear_motion_control_error()`). The console should show the fault
  as it happens and offer that clear.
- **Dance while singing** (idea 12-11, later): the robot dances to a song and sings its lyrics along with it (the
  voice and the gesture player in step with the music).
- **Aimed gestures: a gesture given a target** (idea 12-10, parked): point, look at, wave at, or nod toward a 3-D
  point or direction that the brain passes in, e.g. `point(target=bin)` with the position from the eyes. The arm is
  solved live so the gripper's long axis (`configs/gestures/hand_frames.yaml`) lies along the line to the target.
  The head looks there too, and the arm on the target's side is used. When space is tight the elbow bends more but
  the direction holds. A person's clip gives only the style (wind-up, hold, return), not the direction. It stays a
  gesture: it has a target but no outcome to check. The copied point fails retarget today, which is why it needs
  this route.

## Open questions (answer as we reach them)
1. **A1: which arm?** The right arm alone to start, or both, with the nearer one taking each item?
2. **A4: one LLM on the robot.** The voice session runs its own LLM on port 18080; the brain uses
   18090. For the demo, the brain should be the only one that answers. Agree the hand-off with the
   voice session.
3. **A2: which detector and segmenter, and how fast on the Thor next to the robot's own camera AI**
   (5.3 GB)? Settled by measuring in A2.
4. **V2: a video-tracking tool.** Is it off the shelf (hand and object pose from video) or built
   by us? Track B decides at V1.
5. **Legal:** a Claude agent in the V3 loop is fine to *use*; keeping its outputs to train a model
   isn't, without a legal read (`docs/teacher_plan.md`).
