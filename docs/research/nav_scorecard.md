# The navigation scorecard (nav-overnight, 12-17 → 12-18)

One command scores the whole navigation stack before any robot run. It runs on recorded real data and on the twins.
The merge gate is: no metric worse beyond noise vs the baseline card.

```
python scripts/nav_scorecard.py --label NAME --base results/nav_scorecard/baseline_1217.json      # ~20-25 min, 3 workers
python scripts/nav_scorecard.py --label NAME --only real --merge results/nav_scorecard/baseline_1217.json --base ...  # ~5 min
python scripts/nav_scorecard.py --label NAME --env ROPLAY_GAZE_QUICK_START=1 ...                    # a flag scored
```

Output: `results/nav_scorecard/<label>.json` (`--rows` also saves every replayed tick). Exit code 1 means the gate
failed. Code: `roplay/runtime/navigation/nav_card.py` (metrics, bars, gate) and `follow_shadow.py` (the replay).

## (a) Recorded robot runs: the follow shadow

These are all the 12-18 robot-1 follow runs under `data/robot/nav_1217` (`nav/*_follow` plus the `ping_pong/*_watchrec_*`
recording made alongside each one). The recordings are follow1217 (it failed to enrol, so it has no ticks),
follow1217b/c/d, follow1217gaze, giveway_r1/r1b, selfmask_r1c, clear_r1b and behind_r1b (run 140957).

`follow_shadow.shadow()` runs **today's `RealNavDriver._follow_smart` itself** on a virtual clock. The clock steps to
the robot's own tick times, which ran at ~12 Hz. Each tick sees, at its moment in the recording:

- the recorded LiDAR sweeps, through the real LidarGuard, the turn guard and its SelfMask;
- the recorded head depth, through the real person detection and tracker, and through the real floor watch;
- the logged odometry pose.

With ROPLAY_NAV_GAZE=1, as on the robot, the gaze head is simulated: its own scheduler drives a model head at the
recorded crouch camera. So the start gate and the stale-floor creep are today's policy.

The loop is open in the pose: the base did what it did that day. What gets judged is what today's code would send and
hold for, from what the sensors really saw. The twins judge anything that needs the base to respond (gaps kept,
give-way settle, contacts). The as-run numbers of the logged ticks are reported next to the shadow's.

The clear runs are clear_r1b and behind_r1b: the user said "completely empty space". Phantom holds and turn holds are
judged only on those two.

## (b) The twins

- `smooth_twin`: every scene, 2 seeds. The doorway, box-pass, overhang and corridor scenes and the new follow-door
  scenes run with ROPLAY_NAV_TIGHT=1.
- `room1_twin`: T1-T3, seeds 0-3, with the default margins and with tight margins (8 runs).
- `replan_twin`: every follow scene, by the controller and by the planner, 2 seeds.

## Metrics and bars

| metric | bar | how |
|---|---|---|
| following share, open space | ≥ 0.90 | ticks with the person beyond PED_RESUME (1.5 m) and the straight line to them clear in the recorded LiDAR (`reach_ok`): the share in state `following` |
| cmd vs desire, open space | ≥ 0.90 | Σ sent / Σ the controller's desire over those ticks (desire > 0.05). Every hold, cap and ramp counts against it |
| spin (open) / swivels | fewer | spin: turning on the spot while it wants to drive. Swivels: a turn on the spot followed within 0.5 s by a forward drive, so the steerable wheels re-steer |
| searching | ≤ 3 % | share of ticks searching or lost |
| unnamed throttles | 0 | ticks sent > 0.02 m/s under the desire with no `held` name |
| phantom holds (clear runs) | 0 | hold events (watch / hold gap / stall / room / taper) for something nearer than the person's front |
| turn holds (clear runs) | ≈ 0 (≤ 5 ticks) | `held == turn`, not counting cable ticks. A cable tick is one whose swept hits all lie on the robot's skin (≤ 8 cm outside the footprint) or at its back: the cable or strap, which the user said not to chase |
| track jumps | 0 | a detection folded in further from the last one than a brisk walk covers since then, + 0.35 m |
| gaze start hold | info | the longest start held still for the floor look |
| robot-caused closest | ≥ 1.15 m | as run (logged), and in the twins |
| contacts | 0 | twins |
| give-way settle | 1.1-1.3 m | twin follow_walk_in end gap |
| doorway 0.80 m | all pass | smooth_twin door80 straight + 30 deg (tight), and the new follow-me through a door |
| room1 T1 / T2 / T3 | 24/24, 100 %, ≥ 90 % | room1_twin |

## What changed overnight (branch nav-overnight)

1. **Follow drives at the commanded speed.**
   - The controller's ramp now uses each tick's real length. The robot's loop ran at ~12 Hz on 12-18, so the old
     fixed 0.05 s ramped at 0.31 m/s² instead of ACCEL's 0.5. In the replay that ramp cost 8.7 % of the open-space
     speed the person asked for.
   - Option (b), the quick start glance, sits behind `ROPLAY_GAZE_QUICK_START=1` (default off). A start waits at most
     0.8 s for its floor look (the full gate waits 2.5 s), then creeps at 0.1 m/s until the look lands. Both are
     scored below so the user can choose.
2. **Counter / conveyor merge**, behind `ROPLAY_TRACK_KEEP=1` (default off). Someone pressed against a counter merges
   with it in the torso band. The fix looks at the chest band (1.05-1.5 m) over the merged clump and takes the pieces
   that are person-wide as KEEP-only pieces. Those pieces only hold an existing track, at the spot where the person
   was last seen, and only when that spot is inside the merged clump. They never start a track, never confirm one and
   never renew the sighting (the gate keeps growing).
   - The first version moved the track onto the piece and renewed the sighting. On the 12-17 gaze run that chained the
     track along the room's rail, and the gate stayed shut on the person 0.7 m away.
   - The scorecard's `track_off_logged` caught it (0.019 → 0.58 on that run). That is why the fix ships off.
3. **Steerable-wheel swivel.** With the person within 0.6 rad, follow drives an arc no tighter than 0.5 m radius, so
   the wheels keep one steering angle while the speed builds. A start held for the gaze's look waits with the wheels
   straight instead of turning on the spot and then re-steering. `ROPLAY_FOLLOW_BLEND=0` gives the old behaviour.
4. **Doorway squeeze in `_follow_smart`**, behind `ROPLAY_NAV_TIGHT=1`. The squeeze runs only when driving straight at
   the person, never while detouring or backing out. It uses the squeeze's own full-height points (the LiDAR body
   band 0.05-1.8 m plus the floor watch). A smart-mode stall starts the squeeze when there is a way through. Before
   this, the stall read as "the vendor holds for the person", and with the person standing past the door it waited
   forever.
   - New twin scenes follow_door80 and follow_door80_off (12 cm and 10 deg off the door's axis): 4/4 pass, 0 contacts.
5. **Find's second look**, behind `ROPLAY_FIND_HEAD=1`. Find's looks across a place turn the head through the gaze
   head owner (`GazeHead.look_at`, at the maker's envelope, only with no nav job running). A refused move never
   passes off a frame taken at another yaw: `robot_eyes.head_grab` checks the frame's own joints. room1_twin models
   it in sim time.

## Results

The baseline is `baseline_1217`: g2-runtime 526a2b0 plus the scorecard, with the real section re-measured on that code
using the final tools. The final card is `final_1218`: branch nav-overnight, with g2-runtime's floor-watch fixes
(ab0b2bb) merged and default flags. Both are in `results/nav_scorecard/`.

| metric | bar | baseline | final | pass | worse |
|---|---|---|---|---|---|
| real.following_open | >= 0.90 | 0.968 | 0.968 | PASS |  |
| real.cmd_desire_open | >= 0.90 | 0.773 | 0.793 | FAIL |  |
| real.spin_open | info (turn on the spot while it wants to drive) | 0.047 | 0.024 |  |  |
| real.swivels | fewer (turn on the spot -> drive) | 51 | 39 |  |  |
| real.searching | <= 0.03 | 0.025 | 0.025 | PASS |  |
| real.unnamed | = 0 | 0 | 0 | PASS |  |
| real.phantom_holds_clear | = 0 | 1 | 0 | PASS |  |
| real.turn_holds_clear | ~ 0 (<= 5 ticks; cable apart) | 20 | 20 | FAIL |  |
| real.turn_holds_clear_cable | info (the trailing cable) | 38 | 38 |  |  |
| real.track_jumps | = 0 | 1 | 1 | FAIL |  |
| real.track_off_logged | ~ 0 (share off the day's own track) | 0.085 | 0.085 | FAIL |  |
| real.gaze_start_max_s | info (quick start: <= 0.8 s) | 2.313 | 2.313 |  |  |
| real.logged_closest_robot_caused | >= 1.15 (as run) | 1.055 | 1.055 | FAIL |  |
| twin.smooth.following_open | >= 0.90 | 1.000 | 1.000 | PASS |  |
| twin.smooth.cmd_desire_open | >= 0.90 | 0.869 | 0.894 | FAIL |  |
| twin.smooth.swivels | fewer | - | 54 |  |  |
| twin.smooth.steer_revs_s | fewer | 1.314 | 1.100 |  |  |
| twin.smooth.searching | <= 0.03 | 0.000 | 0.000 | PASS |  |
| twin.smooth.unnamed | = 0 | 0 | 0 | PASS |  |
| twin.smooth.closest_robot | >= 1.15 | 1.210 | 1.206 | PASS |  |
| twin.smooth.contacts | = 0 | 0 | 0 | PASS |  |
| twin.smooth.giveway_settle | 1.1-1.3 m | 1.173, 1.172 | 0.948, 0.948 | FAIL | WORSE |
| twin.smooth.door80_passed | all (drive_path straight + 30 deg) | 4/4 | 4/4 | PASS |  |
| twin.smooth.follow_door80_passed | all (follow-me through a 0.80 m door, tight) | - | 4/4 | PASS |  |
| twin.smooth.door80_around_passed | info (load-sensitive) | 2/2 | 2/2 |  |  |
| twin.smooth.tight_contacts | = 0 | 0 | 0 | PASS |  |
| twin.room1.t1_done | 24/24 | 24/24 | 24/24 | PASS |  |
| twin.room1.t2_found | 100 % | 8/8 | 8/8 | PASS |  |
| twin.room1.t3_found | >= 90 % | 8/8 | 8/8 | PASS |  |
| twin.room1.contacts | = 0 | 0 | 0 | PASS |  |
| twin.replan.contacts | = 0 | 0 | 0 | PASS |  |
| twin.replan.success | no worse | 29/52 | 29/52 |  |  |

gate: FAIL twin.smooth.giveway_settle


How to read the gate:

- **The only metric that gets worse is give-way settle, and that is on purpose.** In twin follow_walk_in the person
  walks back past the robot's own start point. The robot now reverses only over floor it drove forward, plus one
  10 cm step. So it stops at the end of its trail, 0.95 m from them, where before it settled at 1.17 m. The old
  settle came from a bug: each reverse tick added its own pose to the trail, so the trail grew backwards without end.
  In the generated-room bench that bug backed the robot 1.5 m blind onto a low box.
- **Still failing their bars, and not made worse:**
  - **cmd vs desire 0.79** (bar 0.90). What remains: the gaze start gate and the stale-floor creep (0.075), and the
    box runs' hold gap and taper (0.055).
  - **Turn holds on clear runs: 20 ticks.** They are clear_r1b at 22.9-25.1 s. They come from the same strap returns
    at base (0.0, 0.34-0.42) as the 38 ticks tagged as cable, but those returns sit just past the 8 cm skin.
  - **Track jumps: 1.** follow1217d at 57.7 s.
  - **track_off_logged 0.085.** Most of it is selfmask_r1c, where the shadow tracker differs from that day's logged
    one; this was already there in the baseline.
  - **Robot-caused closest 1.055 m.** This is the as-run log from 12-18: the day's code, not today's.
- **Phantom holds on the clear runs: 1 → 0**, from the merged floor-watch fixes.

### The flags (each on recorded real data, otherwise final defaults)

| flag | what it changes | numbers | recommendation |
|---|---|---|---|
| `ROPLAY_GAZE_QUICK_START=1` | start waits ≤ 0.8 s for its glance, then creeps | longest start hold 2.31 → 0.80 s; start holds total 10.3 → 7.7 s; cmd vs desire 0.792 → 0.799; gate passes | the user's pick: robot step 2 A/B |
| `ROPLAY_TRACK_KEEP=1` | KEEP-only chest pieces | searching 0.025 → 0.015; clear_r1b searching 0.084 → 0.002; following 0.968 → 0.994; but track jumps 1 → 2 (follow1217d) | keep off until the jump is understood |
| `ROPLAY_FIND_HEAD=1` | find turns the head at each place | room1 T3 8/8 → 8/8, T3 time 1.4-41 s → 32-75 s (every look-around look moves the head too) | off: slower with no gain in this room |
| `ROPLAY_NAV_TIGHT=1` | squeeze in follow | follow_door80 4/4 (straight and off-axis), 0 contacts, closest robot-caused ≥ 1.15 m | with the doorway stage, robot step 4 |

## The generated-room benchmark (scripts/nav_simbench.py, g2-runtime 59c6fad, merged)

Before is the coordinator's `full_mac.json`, same seeds. After is this branch:
`results/nav_simbench/overnight_follow_giveway.json` and `overnight_quick.json`.

| row | before | after |
|---|---|---|
| follow (12 rooms): contacts / low-box run-overs | 7 / 5 | **0 / 0** |
| follow: success / share in `following` / end gap | 0/12, 0.31, 1.64 m | 0/12, 0.05, 0.76 m |
| give way (5): success / contacts / closest person gap | 3/5, 0, 0.045 m | 3/5, 0, 0.043 m |
| quick: goto (same 12 rows) | 5/12, 0 contacts | 4/12, 0 contacts (go-to is nav-goto2's lane; no change of mine is in its path) |
| quick: doorway default / tight | 0/2, 0/2 | 0/2, 0/2 |

Why follow now holds still: `follow procthor 0` and the other seeds start a deadlock. The bench's lead walker routes
back through the robot and never steps within 0.75 m of it, so it waits. The robot may no longer back away blind.
Before the fix it did back away, by the unbounded-trail bug, onto low boxes and into furniture.

A real person walks round. The bench walker needs a pass-by in lead mode, as its polite mode already has, for follow
to score success here. That is a bench change for its owner, not made here.

The other contact, the person in procthor 3, came from a reversing arc while giving way. The robot now backs straight
when giving way.

## Morning robot test (20 min, robot 1)

Deploy branch `nav-overnight` only after the user's OK. Before starting: e-stop in hand, console page open (it arms
the dead-man), arms in the carry pose, open floor about 5 m long, and the 0.80 m two-box gap (or the real door) set up
3 m to the side. For every run, start the watch recorder first, so that the morning's runs can be scored afterwards:

    python scripts/watch_rec.py <label> 80 &

| # | min | command (on the Thor) | what the user does | pass |
|---|---|---|---|---|
| 0 | 2 | `python scripts/nav_robot.py status` | nothing | localised; no fault but the known pedal flag |
| 1 | 4 | `ROPLAY_NAV_GAZE=1 python scripts/nav_robot.py follow --secs 60` (label `open_a`) | stand 2 m ahead. Walk 4 m straight away, stop, walk 2 m at 30° left, stop, walk back toward it | drives straight at you with no turn-then-drive dance; starts within ~2.5 s of you walking off; closest robot-caused ≥ 1.15 m; give way settles 1.1-1.3 m |
| 2 | 4 | the same with `ROPLAY_GAZE_QUICK_START=1` (label `open_q`) | the same walk | as 1, and starts within 0.8 s (the user picks a or q) |
| 3 | 3 | the same as 1 (label `behind_a`) | walk round behind it to the left-rear at about 1 m, then stand pressed against the conveyor for 5 s, then walk off | turns to face you; never drives backwards more than ~0.15 m beyond the floor it drove; searching ≤ 3 s |
| 4 | 4 | `ROPLAY_NAV_TIGHT=1 ROPLAY_NAV_GAZE=1 python scripts/nav_robot.py follow --secs 60` (label `door`) | lead it through the 0.80 m gap, straight on | passes; events show `squeezes 1`; nothing touched; then the foot test: put a foot into the gap during the crawl, and it must stop |
| 5 | 3 | on the Mac, after copying the morning's `nav/` and `ping_pong/` to `data/robot/nav_1218`: `python scripts/nav_scorecard.py --label robot_1218 --only real --day nav_1218 --merge results/nav_scorecard/final_1218.json` | none | no unnamed throttles, phantom holds 0 on `open_*`, cmd vs desire ≥ the replay's 0.79 |

Stop and send the summary.json if any of these happen: anything is touched; there is a reverse longer than 0.2 m
with no forward drive before it; or the closest robot-caused gap is under 1.15 m.
