# Checkpoint 2, navigation: plan (12-12)

The user's ask (12-12): **tell the robot by voice to go somewhere, then "follow me".** Places as people say them: "the
edge of the table", "the burrito station", "the drink shelf", "take position at that end of the ping pong table". This
feeds demo 2 (burger + drink; the shelf drink is its first action). Research, plan and a twin prototype; nothing ran
on the robot. It builds on `docs/research/navigation_plan_1211.md` (vendor API, options and licences, first robot-day
tests: not repeated here), `docs/navigation_plan.md` (12-08 stages), `agibot_self_answers_1208.md`,
`base_motion_debug_1208.md` and `vendor_assets_thor_1212.md` §9. New here: places relative to what the eyes see and
taught by voice, the speed question with twin numbers, the follow-me rules, the voice tools on charctl's off-turn job
and stop path, and a milestone list split robot vs twin. **Speed above all**: every choice below is the one that keeps
the person from waiting, inside the safety rules.

## 0. Decisions in one table

| piece | pick | why (evidence) |
|---|---|---|
| map + localisation | **vendor SLAM** (LiDAR-inertial, NDT reloc), our places in its map frame | runs on the vendor cores, tuned to these Mid-360s; reloc recipe known (`agibot_self_answers` C1/C4); ours (GLIM) only if reloc fails |
| "go to X", path + obstacles | **vendor `Pnc.normal_navi`** under `g2base` (gate, dead-man, readiness) | grid planner + MPPI with a dynamic-obstacle critic: it *avoids*; ours (`relative_move` legs, `real_base.py`) only stops, 2 m odometry cap, turn-stop-go |
| last few cm at a table | **our LiDAR dock** (`dock.py`, 5 mm / 0.3 deg) | vendor `high_precision_navi` is "not live" (docs) and needs tags |
| places | **`PlaceMap`**: named stand poses per map id (`data/robot/maps/<id>/places.json`), taught by voice or made from a seen table | no vendor write API for guide points (C3); our JSON survives reboots with the map |
| "follow me" | **our tracker + `FollowController`**, vendor **"smart" velocity mode** (`request_chassis_control(2)`, collision check on) | the vendor's person-aware nav (`guarded_navigation`) isn't in the GDK; re-sending goals is stop-go |
| voice | `go_to(place)`, `follow()`, `remember_place(name)` as **off-turn body jobs**; stop = the existing stop words | charctl M0: the next turn never waits for a body job; the barge-in already stops jobs |
| speed | **decision for the user (§3)**: our 0.3 m/s ceiling or the vendor's 0.7 m/s with the vendor's pedestrian stop | twin: home -> shelf 9.0 s vs 5.6 s; catching a person who stopped 3 m ahead: 11 s vs 3.6 s |

## 1. How "go to X" works: a semantic place map

A **place** = a name (+ aliases) and a stand pose (x, y, yaw in the map frame: where base_link parks, facing the way it
works), plus, when it came from a table, that table's box (its anchor). Built: `roplay/runtime/navigation/places.py`.

| how it is made | said | what happens |
|---|---|---|
| **taught** | "remember this spot as the drink shelf" | `remember_place("drink shelf")` stores the pose now (after a console drive, a follow, or a push) |
| **from a seen table** | "the edge of the table", "the left end of the ping pong table" | the eyes' table rectangle (`perception/eyes/obstacles.table_rect`, robot frame; or the ping-pong fit `rally/head_depth.table_from_depth`) + the pose it was seen from -> a map `TableBox` (`table_from_eyes`) -> four spots (`table_spots`): the near edge, left end, right end, far side, each `STANDOFF` = 0.46 m back from that face and facing it (the demo booths' standoff, every twin pick graded from it) |
| **deictic** | "take position at **that** end of the ping pong table" | the end nearest a floor point (`PlaceMap.resolve_end`): where the person points (wrist-elbow ray from the pose watcher's keypoints, hit on the floor) or, with no point, where the speaker stands. (Proposed, not built: when the two ends are about equally near, ask "this end or the far one?") |
| **from the venue** (twin, demo 2) | "the burrito station" | stations of `configs/venues/*.yaml` loaded as places |

Names are matched loosely (case, articles, plurals, aliases: "the drinks shelf" = "drink shelf") but **never guessed**:
an unknown name is refused with the known list, and the brain asks. Each table spot keeps its table as an anchor, so
on arrival the dock re-fits that face with the LiDAR (`dock.py`) and corrects for map drift. Tables seen while driving
can be offered as places ("I see a table here; shall I call it the prep table?"); the user accepts. Semantic maps
(VLMaps, ConceptGraphs, OK-Robot: 55-82 % end to end, `navigation_plan_1211` §3e) stay a later experiment.

## 2. Localisation

The vendor's (`Slam` / `Map`). Recipe (`agibot_self_answers` C4): map the room once from a **taped home mark**,
relocalise there with `global_local(origin, [0, 0, 0])` at each boot, let the saved pose bring back power-on
relocalisation (today it is skipped: map id mismatch 1 vs 3). Watch `get_odom_info().loc_state / loc_confidence` at
5 Hz; `go_to` refuses when lost ("I'm not sure where I am; can you drive me to home?"). Re-anchor at every table
arrival (dock). Fallback: GLIM + our localiser, only if robot-day test N2 fails.

## 3. Path planning, obstacles and speed

**Pick: the vendor's `normal_navi`** for anything beyond a short shift, wrapped in `g2base.Base.navigate_to(map_pose)`
(proposed, 12-11 §2): poll at 50 ms; gate PAUSE -> `pause_task`, RESUME -> `resume_task`, STOP / dead-man / robot error ->
`cancel_task`; "collision wait time exceeded" or state 8 -> blocked, never retried; readiness before every task (task
idle, rails, chassis error, charger). Our `relative_move` legs stay for shifts < 0.6 m (`real_base.SHIFT_MAX`) and the
dock. Reasons: the vendor's planner avoids (ours only stops), runs on the vendor's cores (0 of our 3), and already
fuses both LiDARs, the ultrasonics and a dynamic-obstacle layer. Nav2 in a Jazzy container stays the fallback
(Kilted is end of life; costs about a core).

**Arms**: carry pose before any drive (`trip.py`), so the vendor's live-arm collision spheres stay over the chassis
(the 11-28 "collision wait time exceeded" came from arms out near tables).

**Speed: a decision for the user.** `normal_navi` has no speed argument; it drives at its yaml's MPPI `vx_max` 0.7 m/s,
`wz` 1.0 rad/s. Our own ceiling has been 0.3 m/s / 0.5 rad/s "until the stop tests" (12-06). Twin numbers
(`twin_drive`, demo-2 booth, home -> station, arrival within 5 cm / 3 deg):

| to | counter | drinks | fries | burgers | **shelf** | trash |
|---|---|---|---|---|---|---|
| 0.3 m/s ceiling | 1.9 s | 4.5 s | 9.1 s | 8.6 s | **9.0 s** | 7.5 s |
| 0.7 m/s vendor | 1.7 s | 3.4 s | 5.6 s | 5.5 s | **5.6 s** | 4.8 s |

Recommendation (speed above all): run the vendor's 0.7 m/s in open space **with people treated by the vendor's own
pedestrian rule** (stop at 1.2 m in the +-90 deg cone ahead, resume at 1.5 m after 1 s clear, give up after 5 s:
`mppi_controller_omni_stop.yaml`). That rule is in the vendor's guarded navigation, which the GDK doesn't expose, so
until AgiBot answers, **our watch enforces it** beside `normal_navi` (`watch.py` grown to people: LiDAR + head depth +
ultrasonics; pause the task on a person inside 1.2 m, resume at 1.5 m). Braking from 0.7 m/s at the vendor's 1.0 m/s^2
takes 0.25 m, inside the 1.2 m. Robot-day test N4 measures the real braking before the 0.7 is used near anyone.

## 4. Arrival precision for manipulation

| after | needed | how |
|---|---|---|
| `normal_navi` | within 5 cm / 3 deg (12-11 test 4 bar; vendor `check_arrived_hd` checks 3 cm / 0.02 rad) | the vendor's final pose controller; measured on the robot (N3) |
| at a table (pick, place, shelf drink) | the face at `STANDOFF` +-5 mm, square +-0.3 deg | our LiDAR dock (`dock.py` DONE_POS / DONE_YAW, max 3 steps), on the place's table anchor |
| then | items found where they are | the eyes look again on arrival (demo 1's eyes find items anywhere in reach), so residual base error moves the item in the image, not the grasp |

Demo 2 evidence: twin docking error of "a few mm flips a pick" (`demo2_twin.md`), hence the dock, not the nav alone.

## 5. "Follow me"

Built (twin): `roplay/runtime/navigation/follow.py` (`FollowController`, pure, stepped at 20 Hz).

- **Who**: the person who said "follow me": the nearest person facing the robot when the words ended (pose watcher's
  main track, `social/watcher.py`), enrolled into a track. Later: appearance re-id (OSNet x0.25, MIT) for crossings.
- **Sensing**: head RGB-D (10 Hz feed, ~92 deg; person box -> depth median -> floor x, y in odom), the head turning to
  keep them centred (yaw limit 1.2217 rad, vendor). LiDAR leg clusters confirm range (knees at LiDAR height). One
  alpha-beta track; a detection beyond 2 m of the prediction is someone else (the vendor tracker's gate).
- **Keep distance** (vendor guarded-nav numbers): drive once the person is beyond **1.5 m**, stop at **1.2 m**;
  hysteresis between. Speed = gap term + the person's own speed along the heading, capped by the ceiling and by what
  still stops before 1.2 m if they stopped dead (`v <= sqrt(2 a room)`, 0.1 s sensing lag counted). Forward speed
  falls with the bearing (big turns on the spot).
- **Stop rules**: a stop word / "no" / a correction (barge-in, §6), the gate, the dead-man, the e-stop; the person
  standing still (it holds at 1.2 m); the person lost.
- **Losing the person**: unseen -> brake to 0 at once (never drive toward someone unseen), keep turning toward where
  they went for up to 5 s (vendor's hold-then-abort), then stop and say "I lost you, so I'll wait here." Seen again
  within 5 s: follow on.
- **Driving**: the vendor's smart velocity mode (`request_chassis_control(2)`, collision check on, time-to-collision
  slow-down), our twist renewed every 50 ms (the mode drops a command after 200 ms: the backstop if our process dies).
  Mode numbers unconfirmed until robot test N7; if mode 2 has no collision check, fall back to re-sending
  `normal_navi` to a point 1.2 m short of the person.

Twin (walker at 1 m/s, 3.5 m straight, a left turn, 3 m, stops; `tests/test_nav_plan.py`):

| | 0.3 m/s ceiling | 0.7 m/s vendor |
|---|---|---|
| closest | 1.25 m (never under 1.2) | 1.25 m |
| largest gap while walking | 4.21 m | 2.99 m |
| holding at 1.2 m after the person stopped | **10.9 s later** | **3.6 s later** |
| stop word -> stopped, rolled | 0.04 m | 0.23 m |
| lost (gone for good) -> said | 5 s after last seen | same |
| 1 s occlusion; another person crossing while ours is hidden | follows on, keeps its person | same |

So at 0.3 m/s follow-me can't keep up with a walking person; 0.7 m/s nearly does. Part of the same user decision (§3).

## 6. Voice tools and the brain

Built (twin): `roplay/runtime/navigation/nav_tools.py`. Specs in `tools.py`'s own `ToolSpec` form (imported, not
edited; `tools.py` is a forbidden file):

| tool | does | receipt (said at once) | end (said off the turn) |
|---|---|---|---|
| `go_to(place)` | resolve the place, drive | "On my way to the drink shelf." / refused: "I don't know a place called X. I know: ..." | "I'm at the drink shelf." / "I stopped on the way to the drink shelf: <why>." |
| `follow()` | enrol the speaker, follow | "Following you." | "I lost you, so I'll wait here." (nothing when stopped by the person) |
| `remember_place(name)` | store the pose now | "Got it: this is the burrito station." | |
| stop | **no tool**: the stop words already stop body jobs | | |

How it fits (the charctl M0-M2 pattern for gestures, same rules):
- **Off the turn.** The tool returns at once; the drive runs on its own thread; the brain's next turn never waits
  (twin test: the receipt in < 50 ms). Chat goes on while the base moves.
- **Barge-in.** `NavTools.job()` ("go_to:shelf", "follow") is read by the barge-in judge like `gesture_job`
  (`BrainVoice.tool_running` / `_cut_running`). A stop word, a "no" or a correction (`loop.job_interrupt`: any of
  "stop", "wait", "hold" anywhere, so "stop following me" counts) calls `NavTools.stop(why)`: the cancel the drive loop
  reads every 50 ms -> `cancel_task` / zero twist -> the base brakes at 1.0 m/s^2. Other speech is answered while it drives.
- **Latency budget for "stop"**: ASR end of word (~0.3 s, the voice's stop path) + one 50 ms tick + braking (0.25 m from
  0.7 m/s). The e-stop and the console STOP stay instant and independent.
- **Wiring (next step, additive)**: the social session offers the nav specs beside `act` (`session.yaml tools`), its
  toolbox dispatches them to `NavTools`, and `SocialBrain.gesture_job` / `stop_gesture` also consult `NavTools`
  (`session_live.py` is additive-only). A new `go_to`/`follow` replaces the running one; a gesture during a drive is
  allowed only for head-only clips (arms stay in carry).

## 7. Safety, layer by layer

| layer | go_to | follow | owner |
|---|---|---|---|
| vendor obstacle check (`relative_move` / `normal_navi` / smart mode; costmap, ultrasonics, live-arm spheres) | on | on (mode 2) | vendor |
| vendor brake on cancel, 200 ms command timeout | on | on | vendor |
| our gate (PAUSE/STOP every 50 ms), dead-man, one-mover lock, base readiness | on | on | `g2base.Base` (exists) |
| our person/obstacle watch (1.2 / 1.5 m rule, LiDAR + head depth + ultrasonics, blind ring under 0.9 m ahead covered by ultrasonics) | pauses `normal_navi` | caps the twist | `watch.py` grown (to build) |
| stop words -> brake | on | on | `NavTools.stop` (built) |
| arms in carry while driving, `moves_arms_while_driving = False` | on | on | `trip.py` (exists) |
| e-stop (chest; note: it cuts arm/waist power, **the wheels keep power**, SafeStop goes to PNC as a software stop: `agibot_self_answers` B) | on | on | robot |

No check is weakened. The chest e-stop leaving the wheels powered is the reason the dead-man and our watch run on
every base motion.

## 8. Twin prototype (built 12-12, branch `nav-plan`)

| file | what |
|---|---|
| `roplay/runtime/navigation/places.py` | `PlaceMap` (teach, resolve, persist per map id), `TableBox`, `table_from_eyes`, `table_spots`, `nearest_end` |
| `roplay/runtime/navigation/base_limits.py` | every speed/stop number with its source; `Limits.ceiling()` / `Limits.vendor()` |
| `roplay/runtime/navigation/follow.py` | `FollowController`, `PersonTrack` |
| `roplay/runtime/navigation/twin_drive.py` | kinematic base (20 Hz), the twin's model of `normal_navi` (venue A* + leg following + the pedestrian rule) under our cancel, scripted `Walker`, camera visibility |
| `roplay/runtime/navigation/nav_tools.py` | `NavTools` (go_to / follow / remember_place off the turn, `job()`, `stop()`), `nav_specs`, `TwinDriver` |
| `tests/test_nav_plan.py` | 16 tests, 1.3 s |

Limits of the kinematic twin: no wheel slip, no 4-6 cm overshoot (11-28), no costmap inflation; the MuJoCo base
(`SimRobot.move_base_to`) stays the one for arm-and-base trips. Each run takes milliseconds.

## 9. Milestones (twin first; the person shouldn't wait)

| # | milestone | where | pass bar |
|---|---|---|---|
| N0 | places, follow controller, voice tools (this branch) | twin | done: 16 tests |
| N1 | wire the nav tools into the social session (additive), barge-in stop on `NavTools.job()`, receipts in the dialects test | twin | "go to the shelf" ... "stop": stopped < 0.35 s after the stop word in the twin session -- **done 12-13 (twin), §11** |
| N2 | robot: read-only checks, map the room from a taped home, relocalise 5/5 | **robot** | `loc_state` 0, pose within 3 cm / 1 deg |
| N3 | robot: `navigate_to` (normal_navi under g2base) 1 m, PAUSE/RESUME/STOP; teach 3 places by voice, reboot, go to each | **robot** | 3/3 within 5 cm / 3 deg, places survive the reboot |
| N4 | robot: braking and the person rule: box and person stepping in at 0.3 then 0.7 m/s | **robot** | never touches; braking distance logged (replaces watch.DECEL's guess) |
| N5 | eyes -> table places: "the edge of the table", "that end of the ping pong table" (point / speaker) | twin (MuJoCo head camera + `twin_person`), then robot | right spot 9/10; dock to 5 mm -- **twin 12-13: spots 20/20, dock 16/20 (twin LiDAR mount error), §11** |
| N6 | person tracker on the head camera + LiDAR legs, base still | twin (`twin_person` walking), then **robot** | keeps the user 2 min with one crossing, range +-10 cm -- **twin 12-13: 6/6, §11** |
| N7 | robot: smart velocity mode check (mode 2 collision check; kill our process: wheels stop in 200 ms) | **robot** | as stated, or fall back to goal re-sending |
| N8 | follow me on the robot, open space, then a crossing person | **robot** | 1.2-1.5 m kept, stops when the user stops, "stop" ends it |
| N9 | demo 2 first action: "a ginger ale from the drink shelf" = go_to shelf + dock + shelf drink | twin (`sim/shelf_drink.py` exists), then robot | twin grader as demo 2; robot 3/3 -- **twin 12-13: blocked by the shelf pick (demo 2's own grader 0/10 on this branch), §11; after the shelf fix (025e8fa) 3/10 at each speed, still under the bar** |

Robot-day order: N2 -> N3 -> N4 -> N7 -> N8 (N5/N6 twin parts can run before). All with the user at the e-stop, charger
out, battery >= 40 %, arms in carry.

**Status 12-14 (branch `nav-robot`): the robot's driver is built, nothing ran on the robot yet.**
- `navigation/real_nav.py` is NavTools' driver on the vendor GDK: `normal_navi` under the gate, the dead-man, the
  carry pose, the charger check and our LiDAR watch; follow by the smart velocity mode with a twist watchdog.
- Every GDK call sits in `vendor_nav.py`, and the guessed signatures are marked there.
- `fake_vendor.py` runs every path in tests and in the twin lane.
- `scripts/nav_robot.py` covers N2-N8 as stages; the runbook is `docs/nav_robot_session.md`.
- Session: `ROPLAY_NAV_REAL=1`. Under the 0.3 m/s ceiling, `normal_navi` (0.7 m/s) runs only supervised.
- Twin results on the fake: N1's stop bar 10/10 (transcript -> `cancel_task` sent: 1.3 ms median, 9.4 ms max).
- N6 through `real_nav.TrackerSource`, which enrols the person ahead of the robot: 2/2 seeds kept the user for 120 s
  with one crossing; range within 10 cm on 99.0-99.6 % of frames.
- Next on the robot, in this order: N7 (`velmode`) before N4 (`brake`), because only the velocity mode lets us
  choose 0.3 m/s.

## 10. Questions for the user

1. **Speed**: our 0.3 m/s ceiling, or the vendor's 0.7 m/s with the 1.2 / 1.5 m person rule after the N4 braking
   test? (Twin: the shelf 9.0 vs 5.6 s; follow-me can't keep up at 0.3.)
2. **Follow gap**: the vendor's 1.2 m stop / 1.5 m go, or closer?
3. **May we map the room** (changes the vendor SLAM state; replaces map 3)? Which room and which places for
   checkpoint 2?
4. **AgiBot** (with 12-11's list): call `guarded_navigation` / `target_track_id` from outside the Pad; a speed limit
   for `normal_navi`; the `request_chassis_control` mode numbers; start the lidar person detector.

## 11. Twin milestones, 12-13 (branch `nav-twin`)

| # | built | twin result vs the bar |
|---|---|---|
| N1 | `social/nav_lane.py` (session.yaml `nav`, `$ROPLAY_NAV`, default off): go_to / follow / remember_place beside `act`, places = the venue's stations + spoken aliases ("the drink shelf"); the barge-in's job is the drive (`SocialBrain.gesture_job`), a stop word stops base and gesture; reflex trip and console PAUSE stop the base; `follow` refused with no person source; real arm: not offered (no driver). Speed setting `nav.speed` / `$ROPLAY_NAV_SPEED`: `ceiling` (default) / `vendor` | "Stop." at top speed: transcript -> brake 0.2 ms (the drive tick wakes on the cancel), + the ASR's ~0.30 s (§6 estimate) = **0.30 s < 0.35**, 10/10 per speed; chat mid-drive answered, drive kept. To a standstill 0.59 s / 0.98 s, rolled 3.5 / 21 cm (0.3 / 0.7 m/s). `nav_stop_bench.py` |
| N5 | `navigation/table_eyes.py` (eyes' table -> map box; ping pong snapped to ITTF; people on head depth), `n5_twin.py` (random tables / ping pong + a speaker, look -> words -> trip on the eyes' table -> LiDAR dock, graded on truth) | right spot **10/10 tables, 10/10 "that end"** (speaker found by the head, 7/10 after a head turn), spots 0-3 cm off; docked within 5 mm along the face 8/10 + 8/10 (max 7.1 mm): the misses are the twin's LiDAR mount error (sigma 5 mm / 0.005 rad); exact mounts: 1-3 mm |
| N6 | `navigation/person_tracker.py` (head people + LiDAR torso band, gate grows with unseen time, coasts 0.5 s), `n6_twin.py` | **6/6 seeds kept the user 120 s** with one crossing (5 in front, 1 behind); range within 10 cm on 99.0-99.7 % of frames, p95 6-7 cm, max 12-23 cm |
| N9 | `navigation/n9_twin.py` (shelf drink + the place as said + the speed setting) | go_to "the drink shelf" + dock: 10/10 (0.7 m/s), 9/10 (0.3); words -> docked 19 s vs 25 s. Grader 0/10 / 1/10: **blocked by the shelf pick** ("no grip has a clear approach"), not navigation: `grade_twin.py --scenario shelf` scores 0/10 on this branch with no nav at all (0/4 on d3e4735) <br>**Shelf fix 12-13 (025e8fa):** the pick's 12 cm straight lift ran the wrist camera into the deck above under the gate's 20 mm (since f09d383, 12-03), and end-of-row cans stood 2-3 cm from a post: lift cut to what clears (>= 3 cm), cans keep the can gap from the posts. N9 now 3/10 (0.3 m/s) and 3/10 (0.7 m/s); grader 3/30 (rookie 2/10). Left: the tray slide tips a can, shallow can grips 1 mm short of the palm gap (then 25 deg grips miss), the link-speed check at exactly 0.250 m/s. `results/shelf_fix/`, ~/roplay_agents/shelf_fix_REPORT.md |

Changes found on the way (general): place names kept as said ("fries", not "frie"; the plural strip only for
matching); `SimRobot.dock_at` docks on the face it faces (an end: the table's depth); `SimRobot.base_speed /
base_turn` settings; the twin person is procedural (`social/twin_walker.py`): the CMU clips are not on the desktop.
LiDAR legs were tried for range and dropped for the torso band (mid-stride the near leg hides the far one).
Robot-day items these leave: LiDAR extrinsic calibration before the 5 mm dock is believed; the ASR stop-word time
(estimated 0.30 s, never measured on the Thor); the head's tracking speed (the twin caps it at NEAR 0.3 rad/s: a
person crossing at 1.1 m outran it for 1.2 s); the body-depth push (0.10-0.20 m) on real people.
