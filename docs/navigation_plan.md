# Navigation plan: from the brain to "the robot goes there" (12-08)

The question: how does the brain get the G2 to a place? Map and auto-mark landmarks? One search skill or
several? First it has to move. Short answer: **the vendor already runs SLAM, a map store and
navigate-to-pose on the Thor.** We put our safety gate around it (or around plain relative moves until
it localizes), add a thin semantic layer of named places and object sightings over its map frame, and
give the brain two tools: `go_to(place)` and one `find(object)` that escalates. Search is one tool for
the brain, built from a few small skills it doesn't see.

## Inventory (12-08)

**Ours (branch g2-runtime)**

| piece | path | state |
|---|---|---|
| drive loop: relative moves as legs (translate, then turn), gate PAUSE/RESUME/STOP every 50 ms, "collision wait time exceeded" = blocked, 2 m per drive | `roplay/runtime/g2/g2base.py` | twin-tested (`tests/test_real_drive.py`); **never drove the robot** |
| CLI over it: `check`, `move DX DY DYAW`, `to X Y YAW` (odometry) | `roplay/runtime/g2/drive.py` | the console runs it; not run on the robot since the refactor |
| first move script (one `Pnc.relative_move`, odometry + LiDAR before and after) | `roplay/runtime/g2/base_move.py` | **worked once, 11-28** (after a restart): 10 cm asked, 14-16 cm moved (overshoot 4-6 cm), straight |
| venue-frame driving for RealG2 on odometry: A* route from the twin, turn, straight, turn; dock 6 cm short | `roplay/runtime/navigation/real_base.py` (`RealBase`) | twin only; no LiDAR on RealG2 yet |
| the trip: leave, carry pose if needed, route, unfold, dock | `roplay/runtime/navigation/trip.py`, `posture.py` (carry pose from IK, arm sweep vs furniture) | twin: overnight sweep 12-02 clean |
| LiDAR table docking (RANSAC edge fit) and the strip obstacle stop | `roplay/runtime/navigation/dock.py`, `watch.py`, `roplay/perception/lidar.py` | twin + offline on real sweeps; not wired to RealG2 |
| GDK base faked by the twin (whole RealG2 path vs physics) | `roplay/runtime/navigation/twin_hw.py` | works |
| station-to-station on the robot | `roplay/runtime/g2/go_station.py` (`--twin` / `--real`) | `--real` **never run** |
| RealG2 base calls | `roplay/runtime/g2/real_g2.py:832-868` | refuse unless built with `base=`; the voice loop builds it without one (demo 1) |
| brain tools `go_to` / `hand_over` | `roplay/orchestrator/tools.py:106,114`; refused on the robot in `roplay/runtime/g2/rehearsed.py:336` ("I don't drive yet") and by `_driver()` in `real_g2.py:839` | twin only |
| venue = tables + stations (stand spot = table edge + standoff) | `configs/venues/demo_booth.yaml`, `demo_booth_shelf.yaml`; `roplay/sim/venue.py` | made-up numbers, not measured |
| console Operate minimap and drive pad: LiDAR from above, odometry trail, stations, hold-to-drive (1 s hold, release cancels) | [`Minimap.tsx`](../console_app/src/pages/operate/Minimap.tsx), [`DrivePad.tsx`](../console_app/src/pages/operate/DrivePad.tsx), [`nav.ts`](../console_app/src/lib/nav.ts), [`server.py`](../roplay/runtime/g2/console/server.py) | stations saved **in odometry**, tagged with the boot id (stale after every restart) |
| object memory with last-seen pose + confidence decay | `roplay/storage/schemas.py:333` (`ObjectMemoryEntry`, `MemoryState`) | schema only (stage-0 era), not fed by the eyes |
| eyes: SAM 3 text + tracker heads -> 3-D objects | `roplay/perception/eyes/segment.py`, `objects.py` | runs per look at a table, not while driving |

**Vendor, on the Thor (read-only look 12-08)**

- Running processes: `slam_state_machine` (`~/app/bin/slam`, build snap-1.1.28, AgiBot genie_slam),
  `quark_navigation` (`~/app/bin/navigation`, configs per base `g02*`, a BT/OMPL/PCL planner stack),
  `tagloc_state_machine` (ArUco / reflector-strip localization, `~/app/bin/tagloc`), `lidar`. ROS 2 kilted
  is installed but unused; the vendor topics ride AimRT/Fast DDS and aren't visible to `ros2 topic list`
  (`docs/g2_robot.md`).
- SLAM: LiDAR-inertial on the Livox clouds (`/livox/lidar`, `/livox/imu`, both chassis LiDARs + extrinsics),
  tiled maps, offline mapping/localization tools. On disk: `~/app/data/{map.pcd (47 KB), grid_map/*.png,
  keyframes}` from **11-30** (small: one area). `Map.get_all_map()` = ids 1 and 3, current 3, both unnamed.
  Right now `Slam.get_slam_state()` = 0 and `get_curr_pose()` fails ("Slam odom is null"): **not localized**.
- GDK Python (`agibot_gdk`, `help()`):
  `Slam`: `start_mapping / stop_mapping / cancel_mapping`, `global_local(grid_map_pt, map_pt)` (relocalize from
  a hint), `get_curr_pose[_hd]`, `check_arrived_hd`, `get_odom_info`, `record_spec_loc`.
  `Map`: `get_all_map / get_curr_map / switch_map / get_map(id) -> MapInfo` (grid_map, clouds, **guide_pts,
  walls, infeasible_areas**), `remove_map`, `query_guide_point_hd`; `UpdateMapInfo` edits guide points / walls /
  no-go areas.
  `Pnc`: `normal_navi`, `omni_navi`, `high_precision_navi[_ex]` (navigate to a map pose), `relative_move`,
  `move_chassis(twist)` (velocity, **no collision check**), `pause/resume/cancel_task`, `get_task_state`,
  `request_chassis_control`.
- Known (docs/g2_robot.md, 11-28): the vendor collision checker models the whole robot incl. arms (sphere per
  hand sized for another hand) against a map-frame costmap; unlocalized it logged "no transform base_link ->
  map" ~18k times and refused, until a restart cleared a stuck state.

So: real = relative moves (once), odometry, LiDAR reads, the console view. Stub/never-run = RealBase,
go_station --real, LiDAR docking on the robot, every brain base tool on the robot. Unused but present =
the vendor's SLAM, maps, navigate-to-pose, guide points.

## Stages

Each stage: what to build, effort (agent-days unless noted), done-measurement, data it leaves behind.

### Stage 0: make it move (blocker under investigation elsewhere)
- **Now:** the base won't take our commands (pedal fault / PNC task state); another agent owns that. Not
  investigated here.
- **Then:** `drive.py check`, then `drive.py move ±0.10 0`, `move 0 0 ±15` with the remote in hand; repeat
  `base_move.py` to compare with 11-28. Then one console hold-to-drive press.
- **Done:** 5 forward/back + 4 turns succeed; odometry vs LiDAR scan-match agree within 1 cm / 0.5 deg;
  overshoot measured again (11-28: 4-6 cm). **Effort:** 0.5 robot-day after the fault clears.
- **Data:** `/data/roplay/base_<date>/` sweeps + TF per move (the overshoot model for `DOCK_SHORT`).
- **Risk:** stuck vendor state that only a restart clears; keep the recipe in `docs/g2_robot.md`.

### Stage 1: safe local motion
- **Exists:** gate checks in `g2base.py`; `watch.py` strip stop; 2 m cap; console hold-to-drive.
- **Build:** (a) run `watch.ObstacleWatch` on live sweeps beside every base move (both LiDARs, 10 Hz,
  one CPU core budget) and cancel on a hit, so we don't rely only on the vendor check; (b) people zones:
  speed by nearest person/obstacle (the 12-06 near/clear two-cap rule; base starts at 0.2 m/s, 0.3 rad/s);
  (c) every base task holds the dead-man and shows in the console's motion strip; (d) the live view
  draws the stop strip and the planned leg. Measure the real braking (`DECEL` is a guess) with a cardboard
  box test.
- **Done:** 20 drive-at-box trials, stop before contact every time, stop distance within the predicted
  `stopping_distance`; a released dead-man stops the base < 0.3 s. **Effort:** 2 days + 0.5 robot-day.
- **Data:** stop-test logs (speed, detection time, stop distance) -> real `DECEL`, `CONFIRM`.
- **Depends on:** stage 0.

### Stage 2: map + localize
- **Recommendation: vendor SLAM first.** It is already running, tuned to these LiDARs and extrinsics,
  free to use with the robot, and its maps feed its own planner. Steps: map the room with
  `start_mapping` while driving with the console (or the G02 Pad), name/switch the map, relocalize with
  `global_local` from a station hint, read `get_curr_pose` at 10 Hz into the console. Then try
  `normal_navi` to a map pose **with the arms in the carry pose** (the 11-28 refusals point at the arm
  spheres and the missing localization).
- **Fallback (only if the vendor can't localize repeatably):** our own on the GDK clouds: KISS-ICP (MIT)
  odometry + slam_toolbox (LGPL-2.1: OK commercially, link dynamically) for 2-D map/localization; Nav2
  (Apache-2.0) only if we leave the vendor planner. nvblox (Apache-2.0) for a 3-D/ESDF layer later.
  **Keep out:** FAST-LIO2 / Point-LIO (GPL-2.0). **Check before use:** cuVSLAM / PyCuVSLAM (NVIDIA
  proprietary binary; treat as eval-only until the terms are read), Isaac ROS on Thor/JetPack 7 (targets
  Jazzy, we have kilted). Mark each in `configs/models.yaml` with its licence.
- **Storage:** vendor keeps maps; we keep `data/robot/maps/<map_id>/` = an export (grid PNG + cloud +
  our stations/places JSON keyed by map id), so stations survive reboots (today's odometry stations
  don't). Boot: relocalize at the last station, check the scan fits, else ask the operator to drive to
  a station and press "here".
- **Done:** 10 reboots, relocalized each time without help or with one console press; pose repeatability
  at a taped mark < 3 cm / 1 deg; a 5 m loop closes < 5 cm. **Effort:** 3-4 days (vendor path), +5 if
  fallback.
- **Data:** the room map, relocalization logs, ground-truth taped marks.
- **Risk:** vendor docs are thin (Chinese Pad workflow); `global_local` semantics guessed. Ask AgiBot early.

### Stage 3: semantic map (places + things)
- **Places (now):** operator-named stations in the console, saved in the **map** frame: "drive there, press
  Save as `shelf`". A place = pose + stand spot + optional table/shelf box (the venue file's schema, so
  `trip.py` and `dock.py` keep working). Write them back as vendor guide points too.
- **Places (auto, next):** while driving, every N metres the head RGB-D frame goes through SAM 3 with a
  short open vocabulary ("table", "counter", "shelf", "bin", "fridge", "sink", "washing machine") plus a
  Gemma caption of the frame for area names ("kitchen"); detections lifted to the map by depth + pose,
  merged by overlap, shown in the console as **suggestions the operator accepts or renames**. Never
  auto-trusted for driving targets until accepted.
- **Things:** feed `MemoryState` (`schemas.py:333`) from every look: label, map pose, time, confidence
  with decay; plus a "usually at" count per (label, place). Persist per map.
- **Done:** 6 places named; auto-labeller proposes >= 4/6 correct places in a walk-through with < 2 false
  places; an item seen at place A is recalled at A by the brain after 10 min. **Effort:** 2 days (named)
  + 4 days (auto + memory).
- **Data:** labelled frames with map poses (also training data for the eyes), the place graph.
- **Depends on:** stage 2 (a frame that survives reboots).

### Stage 4: brain -> place
- **Tools:** keep `go_to(place)` (names from the semantic map, listed in the prompt like stations today);
  add `go_near(object)` = pick the place where memory has it, else its "usually at" place, and stand at
  that place's stand spot facing it. The brain only ever names places/objects, never coordinates.
- **Arrival = stance:** go to the stand spot (vendor nav, arms carried) -> `trip.py` unfold -> `dock.py`
  LiDAR edge fit (re-anchors to the table, absorbs nav error) -> the reach check from demo 1 decides if a
  torso/crouch or a small shift is needed.
- **Failure speech:** blocked ("Someone's in my way, I'll wait"), lost ("I'm not sure where I am, can you
  drive me to the counter?"), unknown place ("I don't know a place called X; is it one of ..."). Receipts
  already carry reasons (`PathBlocked`).
- **Wire:** `real_g2.py` gets a `base=` in the voice loop when the venue has places; drop the refusals
  in `rehearsed.py:336` / `real_g2.py:839` for that mode only (demo 1 stays stationary).
- **Done:** 10 spoken "go to the X" across 4 places: arrive within 3 cm of the stand spot after docking
  in >= 9, no contact, clean safety receipt. **Effort:** 3 days. **Depends on:** 1-3.

### Stage 5: search
- **Primitives (skills, not brain tools):** `look_here` (one look, today's `look`); `look_around`
  (head pan/tilt sweep, 3-5 views, natural speed, eyes on each); `turn_and_look` (base yaw when the
  head can't cover the back); `visit(place)` + `look_around`.
- **Brain tool: one `find(object, where?)`** that escalates: memory (fresh enough) -> look_here ->
  look_around -> visit places ranked by P(object | place) from memory and priors (a small table per
  label: "cups: counter, sink, shelf"; Gemma fills it for new labels, memory updates it) -> ask the
  human ("I can't find the cola. Where should I look?") and remember the answer as a prior.
- **One or several?** One for the brain: Gemma picks tools worse as the list grows, and the escalation
  order is policy we want to tune with data, not something the LLM should re-derive each turn. Several
  underneath, so each primitive is tested and later replaced by a learned policy (e.g. a VLM choosing
  the next view) without changing the brain's prompt. `where` lets the brain pass a hint ("in the
  kitchen") from the user.
- **Done:** 20 hidden-item trials across 4 places: found >= 16, median time < 60 s, asks the human only
  when the item truly isn't in a known place. **Effort:** 4 days (twin first: the twin has the venue +
  eyes on renders). **Depends on:** 3, 4.
- **Data:** search traces (views, hits, misses, time) = the dataset for a learned next-best-view later.

### Stage 6: mobile manipulation (demo 2)
- **Sequence:** go_to(shelf) -> stance -> pick (demo-1 pick at a shelf height; reach via torso) -> carry
  pose with the item (`trip.py keep=`) -> go_to(counter) -> stance -> place / hand over.
  Shelf drink is the first action.
- **People-aware speed:** base and arm caps from the person distance (NEAR 0.25 m/s link limit by people,
  clear cap only after the stop tests); never arms and wheels together until measured
  (`moves_arms_while_driving = False`).
- **Done:** "a cola from the shelf to the counter" 5/5 in a row, item kept, no contact, < 90 s each,
  motions judged natural on the twin render first. **Effort:** 4-5 days after 4; the pick at shelf
  height is the long pole. **Depends on:** 4 (5 not needed for a fixed shelf).

## Order and what's skipped

0 -> 1 -> 2 -> 4 with named places -> 6 (demo 2) is the shortest path; auto-labelling (3b) and search (5)
follow, in the twin first. Skipped for now: driving among moving crowds, doors/elevators, multi-room
maps, learned navigation policies (vendor planner + our gate is enough until the data says otherwise).
Open question for AgiBot: `global_local` arguments, how `normal_navi` checks collisions with arms out,
and whether guide points can be written from the GDK without the Pad.
