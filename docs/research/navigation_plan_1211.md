# Checkpoint 2, navigation: plan (12-11)

The test (roadmap "Plan 12-11", checkpoint 2): **"go to <place>"** arrives there; **"follow me"** follows a person;
in both, the robot avoids obstacles and plans its own path. Research and planning only: nothing ran on the robot or
the Thor for this note. It builds on `docs/navigation_plan.md` (12-08, stages 0-6) and
`docs/research/agibot_self_answers_1208.md` (the vendor API read from the Thor), and adds what those didn't cover:
follow-me, the vendor's velocity mode with its own collision check, speed, and the map view.

**Recommendation in one paragraph.** Keep the vendor's SLAM, map and planner for "go to": they already run on the
Thor's vendor cores, fit these LiDARs, and avoid obstacles (MPPI with a dynamic-obstacle critic). We add a thin layer:
named places in the map frame, one `go_to(place)` that calls `Pnc.normal_navi` under our gate and dead-man, and our
LiDAR watch beside it. For "follow me", don't re-send navigation goals: drive the base by velocity through the
vendor's **"smart" remote-control mode** (`request_chassis_control(2)` + `move_chassis`), which runs the vendor's
collision check and slows on time-to-collision, with our own person tracker (head RGB-D, a small GPU detector + a
tracker + re-identification, LiDAR legs for range) choosing the velocity. One speed rule for both: speed from the
distance to the nearest thing in the way, a person included. The console gets a map view (vendor grid + pose + places
+ the followed person). No ROS 2, Nav2 or our own SLAM for the first robot day; they are the fallback.

## 1. What we already have

| piece | where | state |
|---|---|---|
| Drive loop: relative moves as legs, gate PAUSE/RESUME/STOP every 50 ms, dead-man + one-mover lock, base readiness (task state, chassis error, rails, charger), blocked = "collision wait time exceeded" never retried | `roplay/runtime/g2/g2base.py` | twin-tested; **on the robot 11-30**: 10 cm moves ran (overshoot 4-6 cm), turns ±15 deg within ~2 deg, PAUSE/RESUME worked, 25 cm back ran (`docs/console_plan.md` "Stage 6 tried") |
| CLI and console buttons over it (`check`, `move`, `to` in odometry) | `runtime/g2/drive.py`; console drive pad + minimap (`console_app/src/pages/operate/{DrivePad,Minimap}.tsx`, `lib/nav.ts`, `lib/navdraw.ts`) | worked from the page 11-30; stations saved **in odometry** (stale after a reboot) |
| First-move recorder (odometry + both LiDARs before/after) | `runtime/g2/base_move.py` | the 11-28 numbers came from it |
| Station-to-station trip: leave, carry pose if needed, A* route on the venue, unfold, dock | `runtime/navigation/{trip,posture,real_base}.py`, `runtime/g2/go_station.py` | twin: clean (overnight sweep 12-02); `--real` **never run** |
| LiDAR table docking (RANSAC edge fit) | `runtime/navigation/dock.py`, `perception/lidar.py` | twin + offline on real sweeps; not wired to RealG2 |
| Strip obstacle stop (footprint slid along the heading, 2-sweep confirm, braking distance) | `runtime/navigation/watch.py` | twin only; `DECEL` (0.5 m/s²) is a guess |
| GDK base faked by the twin (whole RealG2 path vs physics) | `runtime/navigation/twin_hw.py` | works |
| Head RGB-D feed (colour + registered depth + joints, 10 of 30 Hz) | `runtime/g2/head_feed.py`, `configs/social/head.yaml` | built 12-11 (glance); 640x400, ~92 deg horizontal |
| Near-change gate (anything new within R = 2.5 m, own body masked) | `social/near_gate.py` | built; the glance trigger |
| Person keypoints behind one interface (MediaPipe worker, twin truth; RTMW on the GPU laptop) | `social/pose_source.py`, `social/twin_person.py` (mocap person in the twin) | built; no tracker, no re-id |
| Speed/separation model (ISO/TS 15066 separation, NEAR/CLEAR caps, stop model) | `robot/speed_cap.py`, `robot/speed_policy.py` | arms only; base not covered |
| Live obstacle watch (D1: LiDAR + head depth, any new or moving thing, speed from separation) | `docs/research/safety_review_1210.md` D1 | **decided, not built** |
| Brain tool `go_to(place)` | `orchestrator/tools.py:106` (read-only here) | twin only; refused on the robot (`rehearsed.py:444` "I don't drive yet", `real_g2.py` without `base=`) |
| Venue = tables + stations (stand spots) | `configs/venues/*.yaml`, `sim/venue.py` | made-up booth numbers |

What works on the robot today: small relative moves and turns with our gate, odometry, both LiDARs (10 Hz, ~20k
points each), the console's LiDAR minimap. What has never run: anything in the map frame, `normal_navi`, docking on the
robot, any brain base tool, anything about following.

## 2. What the vendor stack gives us (GDK 4.1.5, read 11-28 and 12-08)

Running on the Thor's vendor cores (not our 3): `slam_state_machine` (LiDAR-inertial SLAM on both Mid-360s,
NDT relocalisation), `quark_navigation` (a Nav2-like stack: BT, Smac planners, MPPI and iLQR controllers, 2-D and
3-D costmaps with point-cloud, ultrasonic and dynamic-obstacle layers, TARE exploration), `tagloc_state_machine`
(ArUco / reflector localisation for the "high-precision" mode), 8 ultrasonic sensors around the chassis at ~0.18 m.
Configs copied in `~/roplay_data/visit_1128/robot/navigation/nav_params.tgz`; docs in `.../visit_1128/gdk_docs.tgz`.

| need | GDK call | notes |
|---|---|---|
| map a room | `Slam.start_mapping()` ... drive ... `stop_mapping()` (stops **and saves**) | stand still at the start; the map origin = where mapping started. No naming API |
| localise | `Slam.global_local([gx, gy, res], [x, y, yaw])`; power-on relocalisation from `/data/parameters/current_pose.txt` | docs promise it only at the map's start pose (NDT searches ±180 deg, 3 m around the hint). Today the robot boots **unlocalised** (map id mismatch 1 vs 3) |
| where am I | `Slam.get_curr_pose()`, `get_odom_info()` (`loc_state` 0 ok / 1 lost, `loc_confidence` 1-100) | fails until localised ("Slam odom is null") |
| read the map | `Map.get_map(id)`: grid (0.05 m), clouds, guide points, walls, no-go areas | **no write API** for places, walls or no-go areas (the Pad uses `/map/update_map_req`) |
| go to a pose | `Pnc.normal_navi(NaviReq)` (map frame) = coarse grid planner -> MPPI (omni, ≤ 0.7 m/s, ≤ 1.0 rad/s, replans, dynamic-obstacle critic) -> final pose controller; `omni_navi` similar | `pause_task / resume_task / cancel_task(id)`, `get_task_state()`. **No speed argument**: limits only in vendor yaml |
| last few cm | `high_precision_navi[_ex]` (tag / HD map, ~1 cm arrival check `check_arrived_hd`) | marked "not live" in the docs; needs tags |
| small step | `Pnc.relative_move` (base_link; "simple stop, no avoidance") | what we use now; overshoots 4-6 cm |
| velocity | `request_chassis_control(mode)` then `move_chassis(Twist)` at ~10 Hz | vendor BT (`bt_tree/remote_control.xml`): mode 0 = plain remote control (**no collision check**), 1 = position, **2 = "smart"** (MPPI-filtered, **collision check on**, time-to-collision warn 1.0 s / stop 0.1 s, odom frame, so no map needed), 3 = spin, 4 = VR. Every mode drops the command after **200 ms** without a new one. Mode numbers come from the config, **unconfirmed on the robot** |
| collision model | the whole robot: chassis octagon ~0.78 x 0.59 m + URDF spheres of the **live arm pose** + a 16 cm sphere per hand | arms out = refusals near tables (11-28/11-30); carry pose keeps the spheres over the chassis |
| ROS 2 | GDK can publish `/gdk/lidar/livox_{front,back}`, `/gdk/odom_info`, `/gdk/tf` after `mode_switch --mode base-fastdds` | changes the vendor middleware mode: **not tried**; not needed for the plan below |
| person following | none exposed. The nav BT has a `guarded_navigation` with a `target_track_id` and a "target" frame, not reachable from the GDK | ask AgiBot |

How to call it from our code: one place, `g2base.Base`, which already owns readiness, the gate loop, the dead-man and
the one-mover lock. Add two methods beside `drive_to`:
- `navigate_to(map_pose)`: `normal_navi`, then poll `get_task_state` every 50 ms; gate PAUSE -> `pause_task(id)`,
  RESUME -> `resume_task(id)` (navigation tasks can pause, unlike `relative_move`), STOP / lost heartbeat / robot
  error -> `cancel_task(id)`; state 8 or "collision wait time exceeded" -> `PathBlocked`, never retried in a loop.
- `velocity_session(mode=2)`: `request_chassis_control(2)`, then a 20 Hz loop that sends the follow controller's
  twist only while the gate is open and the dead-man fresh, and an explicit zero twist otherwise (the vendor's 200 ms
  timeout is the backstop if our process dies).

## 3. Options per piece, and what we recommend

Sources and licences are in the tables; "ours" means code in this repo. Two facts shape every row:
- **The Thor's ROS 2 is Kilted, which reached end of life on 2026-11-30**
  ([last sync](https://discourse.openrobotics.org/t/new-packages-for-kilted-kaiju-2026-11-30/60441)). Kilted's arm64
  binaries have Nav2 1.4.2, but not `opennav_following` and not `pointcloud_to_laserscan`. Jazzy has both.
- **Isaac ROS 4.x targets Jazzy on JetPack 7.x, and 5.x targets Lyrical**
  ([releases](https://nvidia-isaac-ros.github.io/releases/index.html)).

So any ROS-based option means running Jazzy in a container beside the vendor stack, on our 3 cores. That is a real cost, so ROS is the fallback here, not the plan.

### 3a. Mapping and localisation

| option | licence | runs on | fit |
|---|---|---|---|
| **Vendor SLAM** (`Slam` / `Map`, LiDAR-inertial, NDT reloc) | vendor | vendor cores | already tuned to these LiDARs and extrinsics, and its maps feed its planner. Weak spots: relocalisation is only promised at the map's start pose, and there is no write API for places |
| GLIM ([docs](https://koide3.github.io/glim/)) | MIT | CPU or CUDA; Orin tested, Thor unconfirmed | best error on a public Mid-360 benchmark ([thread](https://discourse.openrobotics.org/t/slam-benchmark-on-livox-mid-360-public-dataset-our-own-uav-flight-data-kiss-icp-dlio-fast-lio2-glim/57912)); the fallback if the vendor SLAM can't relocalise repeatably |
| RKO-LIO / KISS-ICP ([rko_lio](https://github.com/PRBonn/rko_lio), [kiss-icp](https://github.com/PRBonn/kiss-icp)) | MIT | CPU, light | odometry only; RKO-LIO has Kilted/Jazzy arm64 binaries |
| slam_toolbox ([repo](https://github.com/SteveMacenski/slam_toolbox)) | LGPL-2.1 | CPU, light | 2-D only; needs a laser scan made from the clouds |
| RTAB-Map ([repo](https://github.com/introlab/rtabmap_ros)) | BSD-3 | CPU | LiDAR ICP odometry plus loop closure; heavier on CPU |
| Isaac ROS occupancy-grid localiser, cuVSLAM, nvblox ([mapping](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_mapping_and_localization/index.html), [nvblox](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html)) | wrappers and nvblox Apache-2.0; cuVSLAM under the [NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM) (NVIDIA hardware only) | GPU; nvblox ESDF ~1 ms on Thor | needs Jazzy; nvblox is the best later choice for a 3-D obstacle layer from head depth |
| Cartographer | Apache-2.0 | CPU | [no longer maintained](https://github.com/cartographer-project/cartographer): skip |
| FAST-LIO2 | GPL-2.0 ([LICENSE](https://github.com/hku-mars/FAST_LIO)) | CPU | keep out (GPL) |

**Recommendation: the vendor SLAM.** The recipe comes from `agibot_self_answers_1208.md` C4:
1. Start mapping at a taped home mark, facing a fixed direction.
2. Relocalise there with `global_local(origin, [0, 0, 0])`.
3. Let a saved pose bring back power-on relocalisation.
4. Re-anchor at each arrival with our LiDAR edge fit (`dock.py`) where there is a table.

Switch to GLIM plus our own localiser only if test 3 in section 5 fails.

### 3b. Path planning and obstacle avoidance ("go to")

| option | licence | fit |
|---|---|---|
| **Vendor `normal_navi`** (grid planner -> MPPI with dynamic-obstacle critic, replanning, costmap from both LiDARs and the ultrasonics) | vendor | runs now; avoids rather than only stops. Gaps: no speed input (0.7 m/s in yaml), arm spheres refuse near tables, stuck states seen on 11-28 |
| our A* route + `relative_move` legs (`real_base.py`) | ours | works on odometry; stops but doesn't avoid; 2 m cap; turn-stop-go motion (not natural) |
| Nav2 1.4 on Kilted / 1.3 on Jazzy: planner, MPPI, route server, docking ([repo](https://github.com/ros-navigation/navigation2)) | Apache-2.0 (AMCL LGPL) | full control incl. speed filters, but needs ROS on, a `cmd_vel -> move_chassis` bridge and our cores (MPPI ~half an Orin core, [maintainers](https://discourse.openrobotics.org/t/nav2-speedups-in-mppi-smac-planner/41667)). Duplicates what the vendor runs |

**Recommendation: vendor `normal_navi`, carry pose, our gate around it.** Our A* legs stay as the fallback, and they still handle short moves and docking. Nav2 only comes in if the vendor planner proves unusable.

### 3c. Our safety watch (beside any motion)

| option | licence | fit |
|---|---|---|
| **ours: `watch.py` strip stop, extended** (both LiDARs + ultrasonics + head depth, speed from distance) | ours | exists for LiDAR; GDK reads only; numpy at 10 Hz, estimated < 10 % of one core (to time on the Thor) |
| Nav2 Collision Monitor (stop / slowdown / limit / approach zones, VelocityPolygon; [README](https://github.com/ros-navigation/navigation2/tree/kilted/nav2_collision_monitor)) | Apache-2.0 | good design to copy (zones by speed, time-to-collision "approach"); ~4-20 ms per cloud; needs ROS; not safety-rated |

**Recommendation: ours, borrowing the Collision Monitor's zone design.** It is the D1 watch, built once for the base and later reused for the arms.

**Blind zone to cover.** The Mid-360 sees −7 to +52 degrees vertically ([specs](https://www.livoxtech.com/mid-360/specs)) and has a 0.1 m blind range. Ours sit at about 0.37 m, tilted about 9 degrees down along their facing. Our estimate from the mounts, still to measure:
- ahead (front LiDAR) and behind (rear LiDAR), the lowest ray is about −16 degrees, so a 10 cm box is unseen inside about 0.9 m;
- to the sides, the lowest ray is about −7 degrees, so a 10 cm box is unseen inside about 2 m.

The ultrasonics (0.18 m high) and the head depth must cover that ring.

### 3d. Follow me

The person tracker:

| piece | options (licence) | recommendation |
|---|---|---|
| detector | RT-DETR / PeopleNet via [Isaac ROS object detection](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_object_detection) (Apache-2.0 wrapper; PeopleNet weights' licence unconfirmed), D-FINE / RT-DETR (Apache-2.0), YOLO via Ultralytics ([AGPL](https://www.ultralytics.com/license)), MediaPipe (ours, CPU), SAM 3 (ours, too slow per frame) | a small Apache-2.0 detector in TensorRT at 10 Hz on the head colour (a few ms of GPU, estimate); MediaPipe keypoints stay for gestures |
| tracker | [ByteTrack](https://github.com/ifzhang/ByteTrack), [OC-SORT](https://github.com/noahcao/OC_SORT), [BoT-SORT](https://github.com/NirAharon/BoT-SORT) (MIT); StrongSORT (GPL-3.0); [boxmot](https://github.com/mikel-brostrom/boxmot) (AGPL-3.0) | OC-SORT or ByteTrack, vendored (MIT; association ~700 FPS on one CPU core) |
| re-identification | [OSNet / torchreid](https://github.com/KaiyangZhou/deep-person-reid) (MIT), [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) (MIT, heavier), TAO ReIdentificationNet ([NVIDIA EULA](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet)) | OSNet x0.25 plus an online appearance model of the one target, enrolled when "follow me" is heard (Koide's design, [repo](https://github.com/koide3/monocular_person_following), BSD) |
| range | head depth inside the box; LiDAR leg clusters ([leg_tracker](https://github.com/angusleigh/leg_tracker), BSD-3, ROS 1; [DR-SPAAM](https://github.com/VisualComputingInstitute/2D_lidar_person_detection) is GPL-3.0) | depth median in the box, checked against our own LiDAR clusters at leg height (the knees are at LiDAR height). A Kalman filter on the floor plane in odom gives the position |
| head | head yaw ±90 deg, ~92 deg camera | the follow loop owns the head and keeps the target centred; the base turns when the head passes ~45 deg |

Driving to the person:

| option | fit |
|---|---|
| **vendor "smart" velocity mode** (`request_chassis_control(2)` + `move_chassis` at 20 Hz) | smooth (no task restarts); the vendor collision check and time-to-collision slowing stay on; works in odom without a map; we own the speed. **Unconfirmed until test 7** |
| re-send `normal_navi` to a point ~1.2 m short of the person about once a second (Nav2's [follow_point](https://docs.nav2.org/tutorials/docs/navigation2_dynamic_point_following.html) pattern) | the vendor planner avoids obstacles, but every new task restarts the wheel set-up: stop-and-go, which goes against natural motion. Needs a map |
| Nav2 [Following server](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/others/configuring_following_server/) (Apache-2.0; `desired_distance`, `detection_timeout`, search by rotating) | Jazzy or Lyrical only, not Kilted. A reference design: we copy its parameters and lost-target behaviour |
| plain `move_chassis` (mode 0, no collision check) | no: only our watch would stand between the robot and a person |
| learned (Uni-NaVid, NavDP non-commercial, NaVILA 8B, Alpamayo 2 Edge) | research or non-commercial, unproven on a shared Thor: later, not for checkpoint 2 |

**Recommendation: smart velocity mode, with goal re-sending as the fallback.**
- The controller keeps the target at 1.2 m and turns toward it, capped by the speed rule in section 4.
- If the target is lost, it stops, turns the head, then the base, for up to ~5 s (Nav2's search-by-rotating), then says so.
- If the target is lost behind an obstacle or more than 3 m away, it sends one `normal_navi` to the last-seen point.

What others ship: Unitree Go2 follows a UWB remote, not vision ([go2](https://www.unitree.com/go2)). Spot's SDK follows fiducials ([example](https://dev.bostondynamics.com/python/examples/fiducial_follow/readme)). HSR RoboCup@Home teams use a detector plus a tracker plus re-identification ([paper](https://arxiv.org/pdf/2410.06192)). We found no public AgiBot follow mode. So a camera-plus-LiDAR tracker is the normal way to build this, not an exotic one.

### 3e. Language to place

| option | licence | reported | fit |
|---|---|---|---|
| **named poses on the vendor map** (operator saves "kitchen", "counter"; the LLM picks from the list) | ours | (no published comparison) | dependable, Gemma-sized; can't go to places nobody named |
| OK-Robot ([repo](https://github.com/ok-robot/ok-robot), MIT) | MIT | 58.5 % pick-and-drop in 10 homes; semantic retrieval 9.3 % of failures ([paper](https://arxiv.org/html/2401.12202v2)) | desktop GPU |
| stretch_ai / DynaMem ([repo](https://github.com/hello-robot/stretch_ai)) | Apache-2.0 | 70 % on moved objects ([paper](https://arxiv.org/html/2411.04999v2)) | off-board GPU PC |
| VLMaps, ConceptGraphs, ConceptFusion | MIT | no robot success numbers in the READMEs | SAM-H + LLaVA / GPT-class; not on a Jetson |
| HOV-SG ([site](https://hovsg.github.io/)) | MIT, academic only | ~55 % real world | no |

**Recommendation: named poses now** (stage 3 of `navigation_plan.md`), stored as `data/robot/maps/<map_id>/places.json`.
- Each place is a pose, a stand spot and an optional table box, in the venue schema, so `trip.py` and `dock.py` keep working.
- Later, the eyes suggest places (SAM 3 vocabulary plus a Gemma caption while driving), and the operator accepts each one.
- Semantic maps are a later experiment. Their reported 55-82 % end-to-end success isn't demo-grade.

### 3f. UI and visualisation

| option | licence | fit |
|---|---|---|
| **our console's minimap, grown into a map view** (canvas, `lib/navdraw.ts`) | ours | no new stack; same feed, safety checks and hold buttons |
| [Lichtblick](https://github.com/lichtblick-suite/lichtblick) (Foxglove Studio fork) | MPL-2.0 | self-hostable debug viewer; panel code reusable (MPL files stay MPL); needs ROS topics or MCAP |
| Foxglove app | closed since 2.0 ([note](https://foxglove.dev/blog/foxglove-vs-foxglove-studio-two-years-on)); [embed](https://docs.foxglove.dev/docs/embed/foxglove-embed) is an iframe on their hosting with an account | no (hosting, accounts, and the "nothing leaves the robot" habit) |
| [foxglove_bridge](https://index.ros.org/p/foxglove_bridge/) / [Foxglove SDK](https://github.com/foxglove/foxglove-sdk) | MIT | the way to feed Lichtblick live if ROS is on; the SDK can log MCAP without ROS |
| [roslibjs](https://github.com/RobotWebTools/roslibjs) + [ros2djs](https://github.com/RobotWebTools/ros2djs) + rosbridge | BSD | map widgets if we go ROS; ros2djs is old |
| RViz2 | BSD | desktop only |

**Recommendation: our console.** Add one option: write nav logs as MCAP with the Foxglove SDK, so a run can be replayed in Lichtblick on the Mac. That is cheap, MIT, and nothing leaves the machine.

### 3g. Budget on the Thor (our 3 cores and the shared GPU)

| load | where | estimate (to time on the Thor) |
|---|---|---|
| vendor SLAM, planner, costmaps | vendor cores | 0 of ours |
| our watch (2 LiDARs, 10 Hz) + gate loop | CPU | ~0.1 core |
| head feed decode at 10 Hz (640x400) | CPU (nvJPEG if it shows up) | ~0.1-0.2 core (`head_feed` logs it) |
| detector + re-identification at 10 Hz | GPU, TensorRT | a few ms per frame; small next to Gemma and SAM 3 |
| tracker + Kalman + controller at 20 Hz | CPU | < 0.05 core |
| map view feed (pose 5 Hz, grid once) | CPU | negligible |

It fits beside Gemma and the eyes, provided SAM 3 looks don't run while following (they aren't needed then).
Any ROS 2 + Nav2 container would add roughly a core or more, which is why it stays the fallback.

**RLWRLD internal tools:** RLDX-1 (VLA), RRC (teleop and recording) and DexBench (manipulation benchmark) don't cover navigation or person tracking (our notes; `rd-rrc-release/docs`). Nothing internal to reuse here, apart from RRC's recording for logging drives as data later.

## 4. How it ties into our stack

**Brain tools** (`orchestrator/tools.py` is shared and not edited here; these are the proposed specs):
- `go_to(place)`: unchanged signature; the place list comes from the named-place file of the current map (not the
  venue's stations when there is a map). Receipt: "Arrived at the kitchen." / "Stopped: something in the way, I
  waited 10 s." / "I'm not sure where I am; can you drive me to home?" (localisation lost) / "I don't know a place
  called X; I know: ...". Unknown words ("the fridge" when only "kitchen" exists): Gemma picks from the list or asks;
  never coordinates.
- `follow(person="me")`: starts following the person who spoke (the nearest person facing the robot when the words
  ended; re-id enrolled from that frame). Ends on "stop" / "stay" / "that's far enough", on losing the person for
  more than ~5 s ("I lost you; I'll wait here"), or on the gate. One tool, not several: the brain only starts and
  stops it.
- Both run as long tools in the body lane: the conversation keeps going while the base moves; barge-in "stop" ends
  them (the voice stop already exists).

**Motion gate and dead-man.** No change in the rules: every base task holds the dead-man (a console page open and
driving) and the one-mover lock; PAUSE pauses (nav) or zeroes the twist (follow); STOP cancels. The arms go to the
carry pose before any base motion (`trip.py` already does), and `moves_arms_while_driving` stays false. The head is
the follow loop's while following (`social/head_owner.py`): the glance lane yields.

**Speed policy: a person is an obstacle like any other.** One rule for the base, in `robot/speed_cap.py`'s terms:
the base speed along its heading is capped by the distance to the nearest thing in its swept strip (LiDAR + head
depth + ultrasonics; no class for people): `v <= sqrt(2 a (d - d_stop))`, with `a` and the latency from the stop test,
and a hard ceiling (0.3 m/s and 0.5 rad/s until the robot-day stop tests, as the 12-06 cap decisions say). Follow-me
falls out of the same rule: the followed person is the nearest thing ahead, so the follow distance (1.2 m) is just
the controller's set point inside that cap, and anyone stepping between is slowed for the same way. For `normal_navi`,
which has no speed input, our watch can only pause it (on/off), so until AgiBot gives a speed limit (or the user OKs
a vendor yaml change from 0.7 to 0.3 m/s) `go_to` runs in supervised sessions only, operator at the e-stop (D1's
interim rule).

**Console: the map view.** Grow the Operate minimap into a map: the vendor grid (`Map.get_map`, a PNG once per map
change), the robot pose (`get_curr_pose` at 5 Hz) and `loc_confidence`, named places (click to go, a hold button
like today's drive pad), "save here as <name>", the live LiDAR points already drawn, the followed person's track and
the follow set point, and the vendor task state. Stations move from odometry to the map frame, keyed by map id, so
they survive reboots. Foxglove / Lichtblick stay a debug option only if we ever turn the ROS 2 topics on.

## 5. First robot-day tests, in order

Charger out, battery ≥ 40 %, user at the e-stop, arms in the carry pose, nobody within 1.5 m unless the test says so.
Stop at the first failure.

| # | test | pass bar |
|---|---|---|
| 0 | Read-only checks (`base_motion_debug_1208.md`): task idle, rails on, chassis_error 0, `get_slam_state`, current map | all green; note the map ids |
| 1 | Map the test room: tape a home mark, `start_mapping` there, drive a loop with the console pad (≤ 0.3 m/s), `stop_mapping` | map saved; grid PNG shows the walls; mapping time < 10 min |
| 2 | Relocalise at home: `global_local(origin, [0, 0, 0])`, read `get_odom_info` | `loc_state` 0, confidence ≥ 50 (to calibrate), pose within 3 cm / 1 deg of the tape, 5 tries out of 5 |
| 3 | Pose repeatability: push/drive to 3 taped marks, read the pose | within 3 cm / 1 deg of the first visit, 3 marks x 3 visits |
| 4 | `normal_navi` 1 m straight to a pose, arms in carry, under our gate (`navigate_to`) | arrives within 5 cm / 3 deg; PAUSE pauses, RESUME finishes; STOP cancels within 0.3 s |
| 5 | Named places: save 3 places from the console, reboot the robot, relocalise, `go_to` each | 3/3 arrive within 5 cm; places still there after the reboot |
| 6 | Obstacle: a 30 cm box dropped 1.5 m ahead on the path; then a person stepping in | the robot stops or goes round, never touches; our watch's stop distance logged (gives `DECEL`) |
| 7 | Velocity mode: `request_chassis_control(2)`, a 0.2 m/s twist toward a box, then kill our process mid-move | the vendor check slows/stops before the box; the wheels stop within 200 ms of the last command |
| 8 | Person track only (base still): the user walks around at 1-4 m, another person crosses | the track keeps the user (no ID switch) over 2 min with one crossing; range error ≤ 10 cm vs tape |
| 9 | Follow in open space at ≤ 0.3 m/s: "follow me", walk 5 m straight, turn, stop | keeps 1.0-1.5 m, stops when the user stops (≤ 0.5 m overshoot), "stop" ends it |
| 10 | Follow with a crossing person and a box on the way | no contact; slows for the crosser; keeps or re-finds the user within 5 s |
| 11 | Voice end to end: "go to the kitchen", "come back", "follow me" ... "stop" | 3/3 each, receipts honest |

Checkpoint 2 passes at 11, with 4-10 each logged (`$ROPLAY_DATA/nav/<time>.json`: poses, task states, watch
verdicts, track IDs, speeds).

## 6. Open questions for the user

1. **Speed for `go_to`.** `normal_navi` has no speed input, and its yaml caps it at 0.7 m/s. Our watch can only pause it. Pick one:
   (a) ask AgiBot for a speed-limit call or setting;
   (b) allow one vendor yaml edit (MPPI `vx_max` 0.7 -> 0.3) on the robot, with a backup;
   (c) run `go_to` only in supervised sessions at the vendor speed until (a) answers.
   We suggest (a) and (c) together.
2. **Follow-me speed and distance.** 0.3 m/s and 1.2 m to start? Raise them only after the base stop tests (test 6 gives the real braking).
3. **Velocity mode.** May we try `request_chassis_control(2)` ("smart", vendor collision check on) at test 7? If it turns out to be mode 0 (no check), follow-me falls back to goal re-sending.
4. **Mapping the room.** Which room and which places for checkpoint 2 (e.g. home, kitchen, counter, door)? Is the vendor's saved map 3 (11-30) to be replaced? Mapping changes the vendor's SLAM state, so the user must OK it.
5. **Who to follow.** "Follow me" enrols the person who spoke (nearest person facing the robot). Is that enough, or should it also confirm out loud ("following you in the red jacket")?
6. **ROS 2.** Kilted is end of life. Should we ever turn on the GDK's ROS 2 mode (`mode_switch --mode base-fastdds`) or run a Jazzy container? Not needed for this plan. We propose to leave the vendor middleware alone until a fallback needs it.
7. **AgiBot questions** to send together:
   - a speed limit for navigation;
   - the `request_chassis_control` mode numbers;
   - whether `guarded_navigation` / `target_track_id` (a follow or escort mode in their nav tree) can be reached;
   - writing places (guide points) without the Pad;
   - relocalisation away from the map's start pose.
