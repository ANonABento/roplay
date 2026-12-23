# Navigation on the robot: the session runbook (12-15, after nav4)

One page, in order: do the rows top to bottom and stop at the first failure (its row says what to do). Each row is a
stage of `scripts/nav_robot.py` (or the command in the row). Each stage writes
`$ROPLAY_DATA/nav/<time>_<stage>/summary.json`, exits 0 only if every pass line passed and ends with a `next:` line.
Every stage was rehearsed against the fake vendor GDK (`--fake`; `tests/test_real_nav.py`,
`tests/test_nav_floor_speed_looks.py`) and passes there. Rows 0-7 and the 12-15 results below ran on the robot once;
everything from C0 / S1 on has not.

**The first 30 minutes (next robot session).**
1. Cable-free if at all possible (12-15 finding 1: the tether is in the vendor's costmap). Else `ROPLAY_NAV_TETHER=1`.
2. "Before anything" below, then `check` (C0) until `VERDICT: ready to drive`.
3. `reloc --tries 3` (row 2) on map 4, robot on the home tape.
4. `speed --dist 2.0` (S1): settles 12-15's "0.36 at 0.30" (the reading or the base).
5. `floor --secs 20` (D1), then `brake --speed 0.3` with a 15 cm box (D2): the floor watch on the robot.
6. `arrive --place home --supervised` (A1): the 12-15 "No valid path" case by stand-off + final approach.
7. P1 (the torso alone, base still, half speed) -- only if the drive posture is wanted today.
8. H0 (the head alone at 20 Hz), then H1 (follow with the head turning, at the maker's 0.66 rad/s).
9. The voice session (end of the page): "go to home" ... "follow me" ... "stop".
10. Bring back every `summary.json`. Anything red: stop, send it, don't retry in a loop.


**Before anything.**
- Charger out. Battery at least 40 %.
- Someone at the chest e-stop. Note: the e-stop does **not** cut wheel power (agibot_self_answers B).
- Arms in the carry pose (`python roplay/runtime/g2/carry_pose_test.py --real`). The driver refuses otherwise.
- Nobody within 1.5 m unless a step says so.
- The console is open and the session is at START (that gives the dead-man). Without the console, use
  `ROPLAY_NO_DEADMAN=1`, but only with the e-stop in hand.
- On the Thor: `source roplay/runtime/g2/voice/env.sh`, then `python scripts/nav_robot.py <stage> ...`.
- A typed `stop` + Enter stops the base in every motion stage. Console PAUSE, STOP and the e-stop work as everywhere.

| # | stage (milestone; 12-11 test) | do | pass bar | on failure |
|---|---|---|---|---|
| C0 | `check` | **before every motion session**, robot standing where it will start; nothing moves | one `VERDICT: ready to drive`: charger out, no chassis error, a current map, localised, pose poll / watch / CPU budgets as row 0, both LiDARs ≥ 5000 points, the tether either not in view or `ROPLAY_NAV_TETHER=1`, the floor watch getting head depth frames | do the VERDICT's fix (it names the first one; the FAIL lines list the rest), then `check` again. The tether line fails while the cable is in view without the filter: unplug it (the vendor's costmap sees it too) |
| 0 | `status` (test 0) | nothing moves | getters readable; charger 0; map id read; pose poll p95 ≤ 20 ms; watch p95 ≤ 10 ms; ≤ 0.25 core; ≥ 5000 points per LiDAR sweep | charger: unplug. Task not idle: wait ≤ 90 s, poll again; never send more (A4). chassis_error: `clear_hal_error()`, then the power-off recipe (A3). Too few points: check both Mid-360s. Budgets over: **send us `summary.json`**; its `raw` block also shows what `get_curr_pose` / `get_odom_info` really return (the guessed shapes in `vendor_nav.py`) |
| 1 | `map-start --yes`, drive, `map-stop --yes` (N2; test 1) | **user's OK first: this replaces map 4 (12-15).** Tape a home mark facing a wall. Start mapping there, standing still. Drive a loop with the console's step pad at ≤ 0.3 m/s. Come back to the tape and stop mapping | `slam_state` 1, then 2; a new map id is current; under 10 min | state not 1: the base moved, or SLAM is busy (`status` raw). No new id: run `map-stop` again, check `get_all_map` in `status` |
| 2 | `reloc --tries 5` (N2; test 2) | robot on the home tape; Enter for each try (nudge it off and back between tries) | 5/5: `loc_state` 0, confidence ≥ 50, within 3 cm / 1° of home. Saves `home` in the map's places | low confidence: write down the values (`LOC_CONF_MIN` is a guess). Off the tape: re-tape, retry. `global_local` raises: the map isn't current. Fails again and again: GLIM is the fallback (plan §2). Tell us |
| 3 | `repeat --marks 3 --visits 3` (test 3) | push or drive to 3 taped marks, 3 rounds | every revisit within 3 cm / 1° of the first | write down the scatter. Above 3 cm, arrival can't meet its bar either: tell us before step 4 |
| 4 | `goto --dist 1.0 --supervised` (N3; test 4) | `--supervised` = the e-stop is held: `normal_navi` drives at the **vendor's 0.7 m/s** (it has no speed input). Run it 3 times: once plain, once with PAUSE then RESUME from the console, once with `--stop-test` | arrives within 5 cm / 3°. PAUSE holds (the vendor `pause_task`, or cancel + re-send). Stop: `cancel_task` ≤ 50 ms after the stop; rolls ≤ v²/2a + 0.3 s × v | refused: read the reason (charger, arms, not localised, dead-man). "collision wait time exceeded": arms out? Clear the area. On 11-28 only a restart cleared it, so never retry in a loop. Off the bar: write down `off` and `max_speed` (the parking roll) |
| 5 | `places teach NAME` × 3, reboot, `reloc`, `places tour --supervised` (N3; test 5) | step-pad to each spot, then teach it (or say "remember this as the window" in a session). Reboot, relocalise on home, then tour | 3/3 arrive within 5 cm / 3°; the places are still there after the reboot (`places list`) | places gone: check `$ROPLAY_DATA/robot/maps/<id>/places.json` and that the map id didn't change |
| 6 | `velmode --speed 0.2` (N7; test 7) | A: a 30 cm box about 1.5 m ahead. B: box out; the twist sender is killed mid-move | mode 2 accepted; **the vendor's check** stops ≥ 10 cm from the box (our watch is only the backstop); wheels still ≤ 0.2 s + v/a + 0.1 s after the last command | refused: the mode numbers are wrong. Follow then re-sends goals (slower, stop-go): tell us. Vendor didn't stop: mode 2 has no collision check: **don't follow by velocity**, tell us |
| 7 | `brake --speed 0.3` (N4; test 6) | box about 2 m ahead, then a person stepping in at 2 m | our watch stops it; ≥ 10 cm left. Braking is logged (m/s²) | under 10 cm: stop here, send `summary.json`. Repeat 3× each; the measured braking replaces `watch.DECEL` (0.5 guess) and decides the 0.7 m/s question (user) |
| 8 | `track --secs 120` (N6; test 8) | base still. The user walks 1-4 m around; someone crosses once; stop on taped ranges when asked | person kept ≥ 90 % of frames; range within 10 cm at the tapes | lost or switched: send `summary.json` (rows). Range off: the head depth scale / LiDAR extrinsics |
| 9 | `follow --secs 60` (N8; tests 9-10) | open space: "follow me", walk 5 m, turn, stop; type `stop`. Then once more with a crossing person and a box | stopped by `stop`; zero twist ≤ 50 ms; never over 0.3 m/s; closest ≥ 1.15 m; holds 1.0-1.6 m when the user stands | too close: stop; send it. Lost often: the head isn't turned while following (the base turns instead); tell us |

**Robot 1's room (12-17): T1-T3 in ~15 min** -- `look` (the look-around, suggestions saved), `places accept-all`,
`arrive --place table|shelf|conveyor`, `find --item "soda can"`: docs/nav_room1_runbook.md (twin: room1_twin).

**Navigation 3 rows (12-15): explore, landmarks, find.** After rows 0-2 and 6-7 pass (velocity mode accepted, our
watch stops it). Every motion here is real_nav's velocity mode at **0.3 m/s** (the ceiling holds: no supervised flag
needed), under the same dead-man, PAUSE / STOP, charger, carry-pose and LiDAR-watch rules. Twin first: every row's
logic passed in the two-room MuJoCo house (`explore_twin`, `landmarks_twin`, `find_twin`; results/nav_twin/*.json).

| # | stage | do | pass bar | on failure |
|---|---|---|---|---|
| E1 | `explore --yes --bound 5 --budget 600` | **user's OK first: this replaces the current map.** Robot on the home tape, room cleared of people and loose cables, e-stop in hand. It maps, picks frontiers by itself, drives to them, comes home and saves | slam_state 1 then 2; ends "done" (no frontier) or "budget"; home ≤ 10 cm; plan ms p95 ≤ 50; integrate ms p95 ≤ 10; a new map id; 0 touches (watch it) | velocity mode refused **while mapping**: tell us (the explorer can drive `normal_navi` legs supervised instead: a code switch). Home off: relocalise is next anyway; write down `home_off_m`. A touch: STOP, send `summary.json` (its `grid` and `events`). `vendor_grid_while_mapping` in the summary: tells us whether the GDK hands out its live map (null: ours is used, as in the twin) |
| E2 | `reloc --tries 3` on the new map | as row 2, on E1's map | 3/3 as row 2 | as row 2 |
| L1 | `look --secs 60` | step-pad the base round the room: tables, a shelf, a counter, a bin, a door in view. It looks through the head feed with SAM 3's text head (11 words: 6 landmarks, 5 items) | look p95 ≤ 2.5 s; GPU share at one look per 1.5 m at 0.3 m/s ≤ 0.25; ≥ 1 landmark suggested, the operator says which are right | over 2.5 s or the share over 0.25: send `summary.json` (`look_ms`): we cut the words per look (`detect.budget_words`) or look every 2.5 m. Wrong suggestions: the summary's `suggestions` with hits / misses |
| L2 | the session with `ROPLAY_NAV=1 ROPLAY_NAV_REAL=1`, Places page | the console's Places → **Suggested places**: rename / ✓ accept / × reject what L1 and E1 suggested | an accepted one shows as places (its 4 spots for a table); go_to drives to it (supervised: row 4); a rejected one never comes back | not listed: the session's map folder (`$ROPLAY_DATA/robot/maps/<id>/landmarks.json`) |
| F1 | the session with also `ROPLAY_NAV_FIND=1` | put a soda can on an accepted table. Say "find the soda can"; then "where is the soda can?" (memory); move it to another table and ask again; hide it and answer "on the counter" when asked | found and said in ≤ 60 s from the first word; the second ask answered from memory in ≤ 5 s; the moved can found; the answer remembered (`objects.json` usually_at) | not found where it stood: the look's distance (find.LOOK_BACK_M) or pitch (PLACE_PITCH); send the log lines `[voice] find` |
| F2 | as F1 (nav5: the person's words) | only a mug on an accepted table, seen once (walk past it). Say "find the cup", "find a coke", "find the kettle"; then, without `ROPLAY_NAV_SUPERVISED=1`, "go to the counter" | "cup": answered in the receipt at once ("I haven't seen a cup, but I saw a mug at the ...; let me check there.") and ends "... there's a mug at the ..."; "coke": looks for the soda can; "kettle": refused at once ("I don't know what the kettle looks like ..."), no head or base move; the unsupervised go_to says one short line ("... someone at the stop button."), the long reason only in the log | a word mapped wrong: send the `[voice] find '<word>' -> ...` log line (find_words: the object library's names / sizes decide) |

**Navigation 4 rows, part 1: speed truth, low obstacles, arriving near furniture** (C0 `check` is in the table above, first). Twin first:
`arrive_twin`, `floor_watch_twin`, `speed_truth` (results/nav_twin/arrive.json, floor_watch.json, speed_truth.json).
Every stage now ends with a `next:` line that names the next row (or what to fix).

| # | stage | do | pass bar | on failure |
|---|---|---|---|---|
| S1 | `speed --dist 2.0` | after row 7. 3 m of clear floor ahead, walls / furniture in LiDAR view, nothing moving. It drives 0.3 m/s for 2 m by velocity mode | map / odometry / LiDAR ICP distances within 3 cm of each other; base speed (odometry, map fit, map by stamps) within 5 % of 0.3 | the VERDICT says which: **the reading** (the read-time estimator peaks high, the others don't: nothing to do, 12-15's 0.36 was that; the fake reproduces 1.29 x with a 0.1 s SLAM lag) or **the base** (all read high: set `ROPLAY_NAV_TWIST_GAIN=<the printed gain>`, run S1 again: must pass; then tell us, it becomes `real_nav.TWIST_GAIN`) or **the odometry scale** (odometry alone off: tell us, the approach drives on it) |
| D1 | `floor --secs 20` | base still, head at the home pose's pitch (0.3535 rad, the drive pitch), arms in the chest carry. First a clear floor 1.6 m ahead, then a 10-20 cm box ~0.8 m ahead | head pitch within 0.05 rad of 0.3535; floor view starts ≤ 0.60 m ahead of base_link (the robot model's FK gives 0.601 m upright / 0.606 m crouched at 0.3535: on the bar, so a reading of 0.61 is a pass by the model and says the drive pitch wants ~0.38); floor watch ms p95 ≤ 10; 0 obstacle points on the clear floor; the box seen | view starts farther: the arms / chest hide the near floor (send `summary.json`: a steeper drive pitch, or the chest carry's hands lower). Points on the clear floor: glossy floor or the robot itself in the band (send it). Box not seen: depth holes on a dark box (send it; the LiDAR is still the backstop) |
| D2 | `brake --speed 0.3` with a **15 cm** box ~2 m ahead | as row 7, the floor watch on (default; `ROPLAY_NAV_FLOOR=0` turns it off) | stopped by our watch, ≥ 10 cm left (12-15: the LiDARs alone gave this box 7 points, under the 8 needed) | under 10 cm: stop, send `summary.json` (`floor_watch_ms`, the watch distances). Repeat with a 25 cm box |
| A1 | `arrive --place home --supervised` | the 12-15 case: home (the tape) 0.57 m from the table edge; start ~2 m away | `done`, within 3 cm / 2 deg of home (and on the tape by eye); the events show "no path ... stand-off", the vendor's normal_navi to it, then our final approach (**plain** velocity mode accepted: else "plain velocity mode refused" in the events and the smart mode stops ~0.40 m short) | "plain velocity mode refused": tell us (mode 0 is a guess from the vendor's bt_tree). Off the bar: send `summary.json` (`speeds`, `events`). The stand-off is kept on the place (`places.json`) for next time |
| A2 | `arrive --place "<table> edge" --supervised` | a table spot made from a seen table (an accepted suggestion, L2) | `done`, the events say "dock: docked" (the LiDAR face fit), within 3 cm / 2 deg | "not docked": no face in the LiDAR band (a table on legs): the approach alone stands; send `summary.json` |

**Navigation 4 rows, part 2: the drive posture, the follow head, voice, Places.** Twin first: P rows from
`drive_posture rehearse` (open floor and the demo table pass; renders `docs/research/img/drive_posture_demo_table_1215_*`),
H rows from `follow_head` (results/nav_twin/follow_head.json), V1 from `nav_voice_twin` (24 lines x 4 dialects, all right).
Our side has **never streamed the torso** on the robot: P1 is its own row, base still, half speed, nothing else moving.

| # | stage | do | pass bar | on failure |
|---|---|---|---|---|
| P1 | `python -m roplay.runtime.navigation.drive_posture rehearse --real`, then `stand --real`, then `crouch --real` (half speed, `ROPLAY_DRIVE_POSTURE_SCALE` unset) | robot in its working crouch, base still, wheels unpowered or the e-stop in hand, nothing near the arms. `rehearse` plans from the robot's joints only (nothing moves); `stand` straightens the torso and tucks the arms to the chest; `crouch` back | rehearse prints a plan (straight or via); stand and crouch each end "done", every joint within 0.05 rad of its stance; the receipt `ok` (no vendor trip, no refusal); stand ~10 s, crouch ~9 s at half speed (twin 10.4 / 8.7 s); the base pose unchanged (< 1 cm) | no plan: send the printed `tried` list (its closest pair). A refusal "torso motion is off": the torso flag didn't reach RealG2 (`_torso_on`). Trails / the vendor trips: e-stop, send the `[posture]` JSON line and the `[safety]` receipt; do not repeat. The torso moves but slower than planned: note `move_s` vs `est_s` (the waist's 0.15 s control delay) |
| P2 | as P1 with `ROPLAY_DRIVE_POSTURE_SCALE=1` | the same, at the natural speed (the maker's gesture waist speed 0.41 rad/s, arms at transit). The user watches: natural? | as P1; stand ~8 s, crouch ~6 s (twin 7.9 / 6.2 s at the demo table); the user's word on "natural" (compare the renders) | as P1. Looks robotic: tell us which part (torso first vs arms first: the planner's via pose) |
| P3 | the session with `ROPLAY_DRIVE_POSTURE=1` (+ row 4's flags) | "go to the open floor", then "go to home" | the log shows `[posture] stand` before the first wheel command, `crouch` after "done"; "stop" during a stand ends it where it is; arms never move while the wheels do | the drive refused "drive posture: ...": read the reason (base not still / no plan). Crouch skipped after a stop: correct (only after an arrival) |
| H0 | `python -m roplay.runtime.navigation.follow_head head-test --real` | base still: the head alone turns 0.5 rad left, right and back through the vendor's head stream at follow's 20 Hz (the 12-12 probe streamed at 100 Hz) | `ok`; `trail_max_rad` ≤ 0.03 (gesture player's head_track_stop_rad); `call_ms_max` ≤ 5; nothing skipped | refused (rc): the head stream doesn't take a 50 ms dt -> tell us (stream at 100 Hz from a thread instead). Trail over: the slew is above what the head does at 20 Hz -> halve `follow_head.FOLLOW_HEAD_VEL` (0.66 rad/s, user 12-15) |
| H1 | row 9 again with `ROPLAY_FOLLOW_HEAD=1` | "follow me", walk 5 m, side-step 2 m left and right at 1.5 m, stop; "stop" | as row 9, and the person kept ≥ 90 % of frames (the summary's track rows); the head back at its start after; the arms never move | lost when side-stepping: send `summary.json` (the head slew `vel` in the `[follow]` log: 0.66 rad/s, the maker's head speed, user decision 12-15 over our 0.3 rad/s joint cap; head yaw only) |
| G0 | `python scripts/nav_robot.py gaze-g0 --cycles 2` | nav-gaze, base still, head only: the gaze's moves (up at a person 2 m out, down to the drive pitch, left / right 0.6 rad, back) on the vendor head stream at 20 Hz, yaw and pitch at the maker's 0.66 rad/s (user 12-17) | all PASS: commanded peaks ≤ 0.67 rad/s / ≤ 3.57 rad/s²; measured vs commanded ≤ 0.1 rad; the user's word on "natural" | refused: the reason line (gate / dead-man / another head mover). Trail over: send `summary.json` (g0) |
| G1 | `python scripts/nav_robot.py gaze-g1` | base still, head only, a 10-20 cm box ~0.9 m straight ahead; the G0 moves with the floor watch read at every hold | the box seen at every straight-ahead floor look; kept (memory, the "seen" replace rule) at the up / aside looks | not seen at a floor look: send `summary.json` (holds: near_x, dist). Lost at an up look: the replace rule (floor_watch.replace_seen) didn't hold it: send it |
| G2 | `ROPLAY_NAV_GAZE=1 python scripts/nav_robot.py follow --secs 60` | as row 9: "follow me" from a standing start 1.5-3 m out, walk the room, stop; "stop" | as row 9; enrolled (enrol_tries in the summary); `gaze: floor looks` ≥ 1; the head looks at the person between floor looks; never lost during a floor look | lost in a floor look: send `summary.json` (gaze log + track rows). Slow (stale floor): the gaze log's `reach` column |
| G3 | `ROPLAY_NAV_GAZE=1 python scripts/nav_robot.py gaze-g3 --dist 1.5` | drive_path 1.5 m ahead then 1 m left (our velocity drive, ceiling 0.3); clear floor 2.3 m ahead and 1.4 m left | all PASS: done; commanded ≤ 0.3; floor looks ≥ 2; the head looked left into the turn before the base turned | send `summary.json` (gaze log) |
| V1 | on the Thor, no motion: `python -m roplay.social.nav_voice_twin --url http://127.0.0.1:18090/v1/chat/completions --parser gemma4 --out /data/roplay/nav/voice_v1.json` | the Edge-LLM answers the 24 scripted lines against the twin booth (nothing on the robot moves) | ≥ 22 / 24 right tool; every failure said plainly (unknown place, blocked, lost, not found) | send `voice_v1.json`: its rows say which line got which tool and what was said |
| C1 | Places with the session of P3 / F1 | the map: the robot's pose (Now → pose, x / y in m, heading in deg), places, suggested places to accept, last-seen items; once `arrive`'s places carry a stand-off, a small square with a dotted line to the place | the pose row matches `status`; Follow me / Stop base / hold-to-go work as in row L2 | a place without its stand-off square: the places file has no `standoff` / `final` (that is the arrive step's) |

**nav5: the replanning drive core** (`ROPLAY_NAV_REPLAN=1`, off by default; after rows 9 and H1). Follow-me plans a
path to the person 2x a second (cut 1.2 m short along it) instead of steering straight at them, falls back to the
straight steering in open space, works through a recovery ladder when held (wait 2 s, mark + replan x2, back up 0.3 m,
then **asks out loud**), and searches for a person it lost (last-seen point, look, the openings near their heading).
"Go around" (the answer to "Should I wait, or go around?") is a tool: the same core to the blocked goal in velocity
mode, the blocker marked. Twin: `python -m roplay.runtime.navigation.replan_twin --goal` (docs: the nav5 report).

| # | stage | do | pass bar | on failure |
|---|---|---|---|---|
| R1 | `ROPLAY_NAV_REPLAN=1 python scripts/nav_robot.py follow --secs 90` | a doorway (0.8-0.9 m). The user starts ~2 m from it, 45 deg off its axis, walks through at an angle and on 3 m into the next room, then turns and stops; `stop` | the robot goes through the doorway's middle (by eye: never closer than ~5 cm to a jamb), no touch, no silent stop longer than 10 s; ends within 1.6 m of the user; never over 0.3 m/s; the summary's `costmap_ms` p95 ≤ 15 and `replan_step_ms` p95 ≤ 40 (twin Mac: plan 13-17 ms p90 at 2 Hz) | a touch: STOP, send `summary.json` (events: the route, the ladder). Held at the jamb then "I can't get through here...": the door is under 0.8 m or the robot drifted (send it: `replan.DRIVE_INFLATE` / `ALIGN_TOL`). Budgets over: send it (REPLAN_HZ 2 -> 1) |
| R2 | as R1 | the user walks through, **stops in the doorway** for 10 s, then walks on | holds 1.2-1.6 m behind them (the gap along the path), never pushes into the doorway, follows on within 3 s once they walk | crept closer than 1.15 m: STOP, send it. Asked "I can't get through" while they stood there: the person's own LiDAR points weren't cleared (`costmap.PERSON_CLEAR_R`): send it |
| R3 | the session with `ROPLAY_NAV=1 ROPLAY_NAV_REAL=1 ROPLAY_NAV_REPLAN=1` (+ row 4's flags) | a box (~40 cm, taller than 30 cm) in a ≥ 2.5 m wide passage between the robot and a place. "go to <place>": the drive is held, it says "... Should I wait, or go around?"; answer "go around" | the go_around tool runs ("Going around."); drives round the box (≥ 10 cm from it by eye), arrives within 5 cm / 3 deg ("I'm at the ..."); at 0.3 m/s max | refused "no velocity mode": row 6. "I can't get around it": the gap was too narrow for the watch (under ~1 m beside a wall: twin `around_tight`), say so. Arrived off the bar: send the `[voice] base` log + summary |
| R4 | as R3 | block the passage completely (boxes wall to wall), "go to <place>", then "go around" | within 20 s of standing still it says "I can't get around it. Can you move what's in the way?" (follow: "I can't get through here. Can you come back, or move what's in the way?"); then ~30 s later the end line; never a silent hold; moving a box away during the wait lets it drive on | silent for over 20 s held: STOP, send it (the events show the ladder's steps; the bug the nav4 review found was 4 minutes silent) |

**nav-fix1: follow me to the ping pong table, then take my spot** (12-22; bench numbers: docs/research/nav_sim2_nav-fix1.md).
Rehearse first on the Mac: `python scripts/nav_robot.py pp-spot --fake --pproom 3 --supervised` (and `--end near`).

| # | stage | do | pass bar | on failure |
|---|---|---|---|---|
| PP1 | `python scripts/nav_robot.py pp-spot --supervised` | robot 1-2 m from the table, beside it or off an end; the user stands ~0.7 m past one end | the head looks round (10 looks, ~10 s); "the table made out" passes (spread <= 0.10 m); it drives round the table (never under the top: the top's edge >= 5 cm from the bumper by eye) to the OTHER end, setup_stand (0.764 m behind the end line, 0.30 m to its left, facing the user) within 10 cm / 5 deg | "can't make out the table": stand it where it sees the whole top (send summary.json: `pp_spot.fit`). "I don't see you at the table": `--end near` / `--end far` (your end, from the robot). A touch or the top over the bumper: STOP, send it |
| PP2 | `ROPLAY_FOLLOW_TRAIL=1 python scripts/nav_robot.py follow --secs 90`, then PP1 | the user walks from the next room through the door (0.8-0.95 m) to past the table's end, says stop | follow steers along the user's own trail (the tick log's `aim`), through the door with the squeeze ("squeeze: plain mode" in the events) and round the table's corner (>= 15 cm from the top by eye), no touch | held at the jamb > 10 s or a corner cut toward the top: STOP, send summary.json (ticks: `aim`, `squeeze`) |

**The landmark looks' GPU** (nav3 L1: ~43 % of the Thor's GPU at one look per 1.5 m): `ROPLAY_NAV_LOOKS` =
`sparse` (default: at stops and after turns, at most one per 7.6 s: one look's Thor GPU time / 0.25), `dense` (nav3's every 1.5 m) or `on_request` (only
find's looks / on arrival). Twin numbers in results/nav_twin/landmarks_modes.json.

**Then the voice session** (test 11):
- Start it with `ROPLAY_NAV=1 ROPLAY_NAV_REAL=1`.
- Until N4 passes, also set `ROPLAY_NAV_SUPERVISED=1`: the same 0.7 m/s caveat as step 4.
- After step 9, also set `ROPLAY_NAV_FOLLOW=1`; after H1, `ROPLAY_FOLLOW_HEAD=1`; after P3, `ROPLAY_DRIVE_POSTURE=1` if wanted; after R1-R4, `ROPLAY_NAV_REPLAN=1` (follow by the planner, "go around").
- The floor watch is on in the session too (needs the head feed; `ROPLAY_NAV_FLOOR=0` off). A drive our watch holds until it gives up is said with what blocked it and a question: "I stopped on the way to the shelf: something low stayed in the way (0.42 m ahead, 3 s). Should I wait, or go around?" ("go around" -> the model sends go_to again; the vendor plans round it).
- After F1, also set `ROPLAY_NAV_FIND=1` ("find the mug", "pass me the soda can" in demo 2's flow: find, then go_to,
  fetch, hand over).
- Try: "go to the drink shelf" … "stop"; "remember this as the window"; "follow me" … "stop".
- The console's Places page drives the same lane: hold-to-go, Follow me, Stop base, and the robot's map with its pose. Reload the page once the session runs, so it fetches the robot's map.
- The arms refuse to move while the base has a job.

**Bring back:** every `$ROPLAY_DATA/nav/*/summary.json` (small JSON, no footage).

## Robot results, 12-15 (robot 1, map 4, the laptop's Ethernet tether still plugged in)

| step | result |
|---|---|
| map (`scripts/nav_automap.py map`) | map 4 saved: a full circle + 47 cm; the second leg was refused by the vendor's check (a table 0.97 m ahead) |
| reloc | 5 / 5 agree within 1 mm / 0.01 deg; the vendor's `loc_state` reads **1** while localised (`LOC_OK = 1`, was guessed 0) |
| status | 8 / 8: pose poll 0.23 ms, watch 6.4 ms, 0.2 core |
| goto 1 m (normal_navi, 0.7 m/s vendor) | arrived 1.4 cm / 0.2 deg, top 0.57 m/s, 6.7 s |
| PAUSE / RESUME | the vendor's `pause_task` / `resume_task` work; arrived 3.6 cm / 0.8 deg |
| STOP | our cancel is sent at once; the vendor's log stops the drive controller 72 ms and the stop controller 173 ms after it; `cancel_task` itself blocks 0.45-0.9 s (post-cancel tidy-up): timed apart now |
| velmode A (smart mode 2) | mode 2 accepted and it IS the collision-checked mode: commanded 0.3 m/s at a box, the vendor slowed from ~1 m and stopped 0.40 m short (our watch never had to act) |
| velmode B (kill the sender) | moving 0.36 m/s, wheels still 0.60 s after the kill, rolled 19 cm: ~0.5 m/s^2 (watch.DECEL's 0.5 guess holds) |
| places | `home` (the tape, map origin) and `open floor` taught |
| go to `home` | refused: "No valid path" for the last 0.44 m -- home is 0.57 m from the table edge, inside the vendor planner's margin |

Findings to act on:
1. **The tether**: the Ethernet cable at the back-right corner reads as an obstacle to our watch (fixed: `ROPLAY_NAV_TETHER=1`) **and to the vendor's costmap** (not fixable from our side): every vendor collision refusal today came with the cable near the base. Cable-free (a phone hotspot / travel router; the robot's Wi-Fi change needs its admin password) before more vendor-nav tests. Tailscale works (userspace, `~/tailscale`, node g2-robot1) but goes through a peer relay in Seoul (~320 ms): not for the dead-man.
2. **Places near furniture**: the vendor won't plan to a spot inside its margin (~0.6 m from a table). Teach a stand spot with clearance and finish with our dock (the plan's "arrival = stance").
3. **Low obstacles**: a 21 cm box 0.75 m ahead gave the LiDARs 7 points (the watch needs 8): low things near the base are nearly invisible -> the head depth camera should watch the floor ahead while driving.
4. **Speed**: commanded 0.30 m/s, map-pose speed read 0.36-0.37 twice: check against wheel odometry before any raise.

## Smoothness near things (nav-smooth, after robot 12-18)

The wiggle in front of a box (12-18 brake: 8 s at 0.002-0.024 m/s, the pose swinging +-1 cm / +-1 deg) was our command
fighting the vendor's smart mode: it holds a forward command ~0.35-0.40 m short of a box and its MPPI tries sideways
ways out while we keep pushing; our watch's own band at 0.3 m/s is 0.20 m, so it never stopped us. Now
(`roplay/runtime/navigation/smooth.py`, `ROPLAY_NAV_SMOOTH=0` turns it off): forward speed tapers to stop 0.45 m short
(bare footprint), held there with a zero twist (drive_path: "blocked" after 5 s, the replanning core: its ladder), a
stall (commanded, not moving for 1 s) holds too, small turn trims have a deadband, the go-around keeps its side of a
blocker, follow counts its stop room to the last sighting at the measured 0.5 m/s^2. Twin: `python -m
roplay.runtime.navigation.smooth_twin` (results/nav_twin/smooth.json vs smooth_off.json).

Every velocity stage's summary now has `ticks` (20 Hz: t, clock, wall = time.time() for watch_rec, the commanded twist,
map / odometry poses with their times, held reason, the watch's distance ahead, follow's person / gap / detection).

| # | stage | do | pass bar | on failure |
|---|---|---|---|---|
| S1 | `brake --speed 0.3` | the 12-18 box ~2 m ahead | stops by `our watch` (`hold_gap` true) ~0.45 m short, no wiggle by eye, `ticks` cmd zero after | still wiggles: send `summary.json` (the ticks show what we sent) |
| S2 | `speed --dist 2.0` toward the table | as 12-18 083656 | ends `blocked` within ~10 s of reaching the table, no creeping | creeps: send it |
| S3 | `follow --secs 60` with `scripts/watch_rec.py` alongside | walk, stop dead, then step 0.5 m toward the robot | closest >= 1.15 m while the robot moves (the robot never reverses: a person stepping in closes the gap by themselves -- the ticks' `cmd` 0 says which) | send `summary.json` + the recording |
