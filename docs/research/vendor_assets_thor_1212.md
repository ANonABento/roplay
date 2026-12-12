# Vendor assets on the G2's Thor: what RoPlay should use (12-12)

A read-only survey of AgiBot's own software on robot 1's Thor (`agi@10.42.1.101`), done 12-11/12. We used only
ls/cat/grep/find/strings and small read-only python. Nothing on the Thor was written, started, stopped or called (no GDK
calls, no sudo). Secrets were noted as present and never read. No images or video left the robot.

Robot: G2A, AID `G2A1005C900038`, body `t2v2`, arms `crs` (Tianji CoolDrive, harmonic), OmniPicker x2. Software
`genie_g02_rb_2.4.1` (2026-09-15), GDK 4.1.5 (071be97), motion-control 0.6.22, hal 2.2.48, navigation 1.2.26,
genie_robot_description 1.2.15, teleop_it 4.0.60, cosine_runner `snap-2.0.28-wuji-retarget-teleop3`
(`~/app/.pkg_version`, `/data/version/robot_version.json`).

Already covered elsewhere (only referenced here): the guangtie gesture trajectories, `safety_conf.json`, `mc_conf.json`
and the arm HAL `J*.xml` (another agent); the nav API, collision spheres, relocalization and chassis faults
(`docs/research/agibot_self_answers_1208.md`); identified arm dynamics (`configs/robots/agibot_g2_omnipicker_arm_dynamics.yaml`);
camera intrinsics/mounts from the GDK (`configs/robots/agibot_g2_omnipicker.yaml`).

Paths: `~` = `/home/agi`. `MC/` = `~/app/bin/motion-control/configuration/robot/G2_t2v2_crs/` (no `real_robot.yaml`
exists, so every `default.yaml` there is live). Checkpoints: **C1** pick-and-place cleanup, **C2** social, **C3** navigation,
**C4** box closing VLA from teleop, **C5** burger + drink.

## Top 10 by value

| # | Finding | Key numbers | CP | Use it how |
|---|---|---|---|---|
| 1 | **Real head command limits** `MC/model/head_{yaw,roll,pitch}.yaml` | j1 yaw ±1.2217 (0.78 x URDF), j2 ±0.3491 (1.0 x), j3 ±0.4712 (0.9 x); vel 2.5, acc 40 | C2, C3 | Replace the flat `command_share: 0.9` in our profile with these per-joint limits. Today yaw targets 1.22-1.41 would be refused, and j2 is trimmed for nothing. Note the vendor calls j2 "roll" and j3 "pitch" |
| 2 | **Vendor contact (collision) detection**, `MC/wbc_observer/default.yaml` + GDK `Robot.set/get_collision_detection_config` | off by default; thresholds (J1-2 / J3-7 N·m) High 2.1/0.8, Med 4.2/1.7, Low 6.2/2.5; needs ≥ 3 joints over | C1, C2, C5 | On robot day: read the live state, then enable at sensitivity 2 and push-test. A real contact stop under our logging-only `contact_watch` |
| 3 | **Command priority (arbitrator)** `~/app/config/arbitrator_config_base.json` | `/teleop/retarget` 100 > `/gdk/model_predict` 82 > `/gdk/retarget` 81 > `/gdk/joint_control` 40; lock decay 5000 ms | C4, safety | Vendor Pico teleop silently takes the arm from us for 5 s. Our players and dead-man must watch for takeover. `/gdk/model_predict` (82) is the slot for a learned policy |
| 4 | **Teleop recording to AgiBot World format**: `dlb` + `~/app/bin/dlb_h5_g2.py`, Pico app `~/app/apk/vr/GenieLink-2.7.9.apk`, `~/app/bin/remote_hal/g02_remote_hal_cfg.json` | 8 cameras as h265 + per-topic `.pbdat`; `aligned_joints.h5` state/action groups; pico_adapter `enable_data_collection: true` | C4 | Fastest path to box-closing episodes: the user's Pico + GenieLink + dlb gives LeRobot/AgiBot-World-loadable data. `gdk/examples/python/pb_to_mcap.py` documents `.pbdat` |
| 5 | **Waist limits we don't model**: `MC/general_coupled_bound/default.yaml`, `MC/mass_center_limits/default.yaml`, `MC/model/waist.yaml` | coupled rows like 0.022·q2 + 0.449·q3 − 0.893·q4 < 0.47; CoM box ±0.14 x ±0.11 m; waist acc 2.0 rad/s², `control_delay` 0.15 s | C1, C2, C5, twin | Add the waist rows and the CoM box to our safety rules and `stance.py`; cap waist accel at 2.0; model 150 ms waist lag in the twin |
| 6 | **Pedestrian-aware "guarded navigation"** (`navigation.xml` `GuardedNaviToGoal`, `mppi_controller_omni_stop.yaml`) + lidar detector/tracker + 8 ultrasonics | stops 1.2 m from a pedestrian, resumes at 1.5 m, aborts after 5 s held; tracker gate 2 m, publish after 3 hits | C3 | Copy these numbers into follow-me / people-as-obstacles. Ask AgiBot how to call guarded_navigation (needs `target_track_id`, not in GDK) and start the detector. Use `UltrasonicRadar` for the near stop ring |
| 7 | **Payload is 0 kg on both arms** `/data/parameters/system_tool_config.yaml` | payload 0, TCP 0; GDK `set_payload` / `get_payload` exist | C5, C1 | Call `set_payload(mass)` after grasping a drink or box, reset on release (test in twin first). Without it, gravity comp and collision detection ignore the item |
| 8 | **Wrist camera latency + hidden wrist depth**: `/data/sensor_data/calib_products/time_sync/hand_{left,right}_dt_offset.json`; `~/app/conf/camera_config/camera_startup.json` | wrist image vs arm TF: right 37.8 ms, left 35.3 ms; wrist ToF 640x480 @30 Hz runs and is aligned onboard (~17 ms) but is not published to the GDK | C1, C4 | Stamp wrist frames −36 ms in in-hand checks and datasets. Ask AgiBot to publish wrist depth |
| 9 | **Social assets**: 8 vendor dances `~/app/gdk/aim_master/resources_data/`, 11 face videos `~/app/conf/agibot_voice/res/`, LED states `~/app/conf/media_manager/media_state.json` | dances 136-194 s, 22 joints @100 Hz + chassis track; arm peaks ~3 rad/s; LED: blue = driving, yellow = avoiding, red = fault | C2 | Dances: source clips for the gesture factory (retimed under our caps, twin-checked). Faces: `Interaction.play_video(path, loop)`. Match vendor LED colour meanings |
| 10 | **OmniPicker force scale** `~/app/conf/hal/ending_range.yaml`, live `uniform_{left,right}_config.yaml` | 0..255 ↔ 0..−0.785 rad; force full scale 30 N; speed 171.4 mm/s; default_force 0.5 | C1, C5 | Express grip force in newtons (0.5 ≈ 15 N if linear) per item; soft burger vs rigid cup. Add to the gripper calib |

Also high on the list, and worth a user decision now (not a feature): **the robot has two cloud links** (section 12).

## Full list by category

### 1. Live configs vs generic ones (which files the robot really uses)

From the `mc_hal_app` boot log (`/data/logs/latest/mc_hal_app.log.INFO.*`):
- Arms: `~/app/conf/hal/tianji_arm_config.yaml` → `tianji_{left,right}_arm_ccs_t1_config.yaml`; motor params
  `/data/parameters/hardware/arm_parameters.yaml`.
- Head: `genie02_head_config.yaml` → `juxie_head_config_t2.yaml`. Waist: `juxie_waist_config_v2.yaml`.
- Grippers: `uniform_{left,right}_config.yaml` (the `omnipicker_*.yaml` files are not loaded).
- Base: `genie02_config.yaml`. **`conf/hal/config.yaml` (Genie-1/G01) is not loaded**: ignore it.
- Chassis: `lowerlimb_config.yaml` + `fourwheel_chassis_config.yaml` (200 Hz).
- Motion control: `MC/<topic>/default.yaml` (no `real_robot.yaml` overrides exist).
- URDF: `~/app/share/genie_robot_description/urdf/G2_t2v2_crs/model.urdf` → the **identified** URDF
  `/data/parameters/identify/urdf/G2_t2v2_crs/G2_t2v2_crs_omnipicker.urdf`; SRDF `srdf/G2_t2v2_crs/G2_t2v2_crs_omnipicker.srdf`.
- Lidar: `~/app/conf/lidar/lidar.G2A` (the G2S / lds50c files are another variant).
- Cameras: `~/app/conf/camera_config/camera_startup.json` (camera_service runs with it).
- Use: when reading a vendor number, check it is in this chain. Skip everything named realman, luoshi, g2air, genie01, dahuan, wuji, ctek.

### 2. Joint and actuator parameters (twin, C1/C2/C5)

| Path | What | Numbers | Use |
|---|---|---|---|
| `MC/model/{left,right}_arm.yaml` | arm planning/servo params | vel 3.9/3.9/3.6/3.6/4.7/4.7/4.7 rad/s; acc 17.44 (j4 20); jerk 1000; kp/kd 100/1 (j2 1000/5, j3 1000/1); hardware stops j4 ≤ 1.3963, j6 ±1.1694, j7 ±1.7279 | twin ceilings; `position_ik` preferred ranges (left j1 [−1, 2.35], j2 [−2.06, 1.0], j3 [−2.96, −0.17], j4 [−2.35, −0.2]) and `center_position` as IK seed/cost for human-like arm shapes (natural motion) |
| `MC/model/waist.yaml` | waist | vel 1.21, acc 2.0, jerk 10; kp/kd 15000/300; `control_delay` 0.15 s; `velocity_ik_scale` 0.3 on j1-3 | waist cap + lag in twin |
| `MC/model/head_*.yaml` | head | see top 10 #1; torque 50; kp/kd 100/1 | profile fix |
| `MC/model/{left,right}_omnipicker.yaml` | gripper | vel 10, acc 50 | twin gripper rate |
| mc_hal_app boot log | trip limits | torque command and torque sensor trip at 1.2 x limit (0.1 s window); velocity trip 1.2 x; servo acc bound = 1.2 x model (arm 20.9, j4 24, head 48, waist 2.4) | record as the vendor's hard ceiling in `speed_cap_decisions`; our 2.0 rad/s ramp is far below the ~4.3-5.6 rad/s trips |
| `conf/hal/juxie_head_config_t2.yaml`, `juxie_waist_config_v2.yaml`, `tianji_*` | HAL hardware | head JXZN ZY_R48_1, reduction 101, yaw belt 1.2, 1 kHz CAN-FD; waist ZQKJ, reduction 161; arms gear 120/120/100/100/100/100/100, torque coeff 150/150/100/100/80/80/80, encoders 20/19 bit, 1 kHz EtherCAT | friction/backlash priors for the twin (head and waist numbers are new) |
| `MC/arm_follow_error/default.yaml` | "move finished" rules | goal error 0.004 rad; a MotionPlan must start within 0.008 rad of the current pose or is refused; stop acc factors waist/head 2.0, arm 1.5 | explains plan refusals; start vendor plans from the measured pose |
| `MC/arm_motion_parameter/default.yaml` | vendor reference speeds | joint_move 90/90/120/120/150/150/150 deg/s, acc 300 deg/s²; cartesian 0.3 m/s, 0.8 rad/s | sanity reference for our phase speeds |
| `MC/se3_track_setting/default.yaml` | servo stream filters | `gdk_task_setting`: pvt 12 ms, low-pass 5 Hz, feedforward 0.0; `vla_task_setting` / `vr_task_setting`: feedforward 0.6 ("low latency") | likely part of our ~78 ms lead; ask which GDK entry gets the VLA setting (C4 streamed policy) |
| `~/app/share/genie_robot_description/mjcf/G2_t2v2_crs_omnipicker_flat.xml` | vendor MJCF | arm armature 0.15/0.08/0.04, damping 3/1.5/0.8, frictionloss 1/0.5/0.3; OmniPicker linkage as linear joint equalities | compare with our twin; the linkage equalities may replace our loop-joint workaround. Generic sim tuning, not measured |
| `/data/parameters/identify/data_files/20260824_112937/` | identification recordings | q/qd/tau per arm | known; already used |
| `/data/running_in.log` | factory burn-in | 6394 moves, ~8.9 h, 5 s per move, up to ~2.7 rad per step (~0.5 rad/s mean) | evidence the joints handle sustained motion; says nothing about people |

### 3. Model files (URDF/meshes) vs our twin

- Identified URDF = packaged URDF except arm links 2-7 ~5 % heavier (e.g. link2 1.943 → 2.040 kg) and an added
  `gripper_[lr]_center_joint` at 0.14308 m. Limits and efforts identical. Our twin already uses the identified inertials.
- Head limits in the onboard URDF (±1.5708 / ±0.3491 / ±0.5236) are wider than the public xacro; our profile already overrides.
- Meshes are byte-identical to `third_party/genie_sim_robot_model` except: the Thor's `head_link3` convex is 17 KB (vs 270 KB),
  and the Thor has `meshes/gripper/omnipicker/swept_hull/{left,right}_gripper.STL` (not public).
- SRDF disables 410 pairs; the planner reports 385 collision pairs.
- Use: copy the swept-hull STLs for a cheap gripper collision body; cross-check our self-collision exclusions against the SRDF. Otherwise no change.

### 4. Safety, collision detection, limits (C1/C2/C5)

- **External collision detection** (top 10 #2): `MC/wbc_observer/default.yaml`. Also: release time 1, dynamic threshold on,
  self-collision distance 0.08 m (F_rep_max 40), force-control entry needs joint torque below [10, 10, 7, 7, 5, 5, 5] N·m.
  On a trip the GDK docs say the arm switches to position mode and back after `checkout_timeout_ms` (docs start at
  sensitivity 2, example 500 ms). Not used anywhere in our repo.
- **Coupled bounds + CoM box** (top 10 #5). The wrist |j6| ± |j7| < 1.92 rule we already have. The planner's CoM check is off
  by default (`default_enable_com_check: false`), so the box is a guard we should add, not one the vendor enforces for us.
- **Self-collision guard on our servo stream**: on 12-11 11:22 mc_hal_app logged 4 x "collision imminent" (left arm) and
  "coupled constraint over half margin" (wrist at 1.87 of 1.92). On 12-05 16:43-17:14 it logged 654 x
  "WBC safety: j12 torque command −23..−26.6 exceeds allowable 21.6 N·m; clamped" with "runtime damping adapt from
  coupled limit" (`/data/logs/boot00000027/mc_hal_app.log.INFO.*`). Use: a log watcher for "WBC safety", "collision
  imminent" and "coupled constraint" lines into the console health strip. Ask which joint "j12" is.
- **Planner margins** (mc_hal_app log, `motion_plan_service_dispatch`): collision start 0.01 m, path 0.025 m; joint-limit,
  coupled-bound and CoM margins 0.05 at start; NLopt IK, max 10000 iterations. `MC/ik_solver_tuning`: SLSQP, 1 mm / 3 mrad.
- **Phantom planning objects** `MC/object_infos/default.yaml`: 4 "junpu" objects (workspace shelves at base_link +0.5 m)
  with collision on. Env collision is off by default, but watch for vendor MotionPlan refusals near x ≈ 0.5 m.
- **Fault tables** `~/app/config/g02_fault_code.json`, `g02_fault_manager.json`, `~/app/share/fault_codes/`: known (chassis answers doc).

### 5. Motion planning and named poses (C1/C5)

- `skill_agents/motion_plan_skillagent/motion_plan_config.json`: default_speed 0.1, accel 1.0 (known).
- **Production speeds** (`~/app/conf/task_manager/*.xml`, not guangtie): MultiMotionPlan speed ratio 0.8 in 90 nodes, 1.0 in 13,
  0.1 in 16. The 0.1 default is not what AgiBot runs in production.
- `~/app/conf/task_manager/pbtxt/longqi/plan/*.pbtxt`: 41 named whole-body poses (bend_body, face_conveyor, prepare/perception).
  Use: vendor-tested stances for low/far reaches (C1/C5).
- `~/app/config/initial_pose.json`: `waist_standard` [−0.698, 1.571, −0.873, 0, 0], `left_arm_standard`
  [1.571, −1.571, −1.571, −1.571, 0, 0, 0], plus packing and kneel. Use: named carry/rest stances (C2/C3).
- `~/app/bin/ik_7d`: vendor whole-body FK/IK Python module (used by `dlb_h5_g2.py`). Use: offline reference FK to check ours.

### 6. Task skills (C1/C4/C5)

- `~/app/conf/skill_agents/skill_agents.json`: 20 agents, 17 enabled (motion_plan, navigation, hd_navigation, tag location,
  QR pose, force_control, dual_arm_impedance, set_payload, control_end_effector, teleop_wait, interaction, torque_sensor_calib, RL).
  - force_control: move-until-contact at 100 Hz, step 0.01, **force_threshold 20 N**. Use: closing a box lid / placing on a
    surface (C4/C5) as a reference threshold.
  - set_payload agent: see top 10 #7.
- **ArUco station localization** `~/app/conf/tag_loc1/`, `tag_loc2/`: per station × arm, the wrist camera finds an ArUco
  (`ARUCO_MIP_36h12`) board, needs ≥ 2 tags, reprojection < 4 px, two consistent fixes within 5 mm / 0.3°, then replays a
  taught grasp via `tf_baselink_tag.json` + `tf_tag_ee.json`, 5 cm pre-grasp. Use (C5): a proven recipe if the burger/drink
  station gets a fixed tag board; it uses the wrist intrinsics and `extrinsic_end_T_hand_*_rgbd.json`. Scene-specific, so only
  as a station anchor, not as grasp logic.
- `~/app/conf/algorithm_integration/icp`: YOLO + FPFH/ICP template pose for one object (intrinsics from another robot). Skip.
- `~/app/conf/customer/*`, `task_flow`, `aorta`, `cosine_system`: customer integrations. Skip.

### 7. Cameras and calibration (C1/C3/C4)

- `/data/calib/*.json` (known via GDK): head Orbbec **Gemini 335Lg** colour 640x400 fx 305.5, depth fx 314.6; wrist colour
  1280x1056 fx 485.4. New details:
  - `params_head_rgbd.json`: 18 factory intrinsic sets; native colour 1280x800 (fx 611). Ask whether 1280x800 colour can stream.
  - Wrist ToF: 640x480, FOV 89x68°, reprojection 0.44 px, temperature compensation, median filter + flying-pixel removal
    (`/data/calib/rgbd_hand_*/…/calib_group1.json`, `filter.json`). Streams at 30 Hz onboard, not published (top 10 #8).
- `/data/parameters/sensor/`: all extrinsics. Two head RGB-D calibrations: `extrinsic_end_T_head_front_rgbd.json` ("mani",
  what we use) and `…_rgbd_nav.json` (~9 mm and ~1° apart). Keep "mani" for grasping.
- Wrist hand-eye was refit online on 11-24 (`calib_mode: online`, ~0.2° change); offline originals in `/data/parameters/sensor/offline/`.
  Tool: `~/app/bin/genie02_online_calibration` (moves the arms; don't run without the user).
- Head stereo pair (ISX031, 1920x1536 @60, fx 1014, baseline 59.8 mm) is published (known). **Three head fisheyes** (left,
  right, back; 1920x1536 @30, fx 473) run but are not published. Use (C2/C3): 360° awareness of people if AgiBot enables them.
- All cameras are hardware-triggered in a 30 Hz GPIO sync group (+ a 60 Hz channel).
- `/data/calib_check/`: URDF-over-image edge check (Open3D). Recipe only.

### 8. Lidar, IMU, ultrasonics (C3)

- Two Livox Mid-360 (`/lidar/livox_{front,back}` + `/imu/livox_*`), front at (0.167, 0.210, 0.329), pitch ~9.3° (known).
- 8 ultrasonics `struct_base_T_*_ultrasound{1,2}.json` at z ≈ 0.185 m; GDK `UltrasonicRadar.get_latest_ultrasonic_radar()`
  → `{id, distance_mm, fault_state}` (example `~/app/gdk/examples/python/uss_demo.py`). Not used by us yet. Use: near-field stop ring.
- Chassis IMU at base z 0.066 m; head IMU in the Orbbec, read every 10 ms. Twin sensor placement.

### 9. Navigation (C3)

Known basics are in `agibot_self_answers_1208.md`. New here (`~/app/bin/navigation/share/bringup/params/`):
- **Guarded navigation** = `MPPIControllerGuarded` (`mppi_controller_omni_stop.yaml`): pedestrian critic stops at 1.2 m in a
  ±90° cone ahead, resumes at 1.5 m after ≥ 0.5 s stopped + 1 s clear, aborts if held 5 s; a target-OBB heading critic faces a
  tracked target (`target_track_id`). It exists in the task service (`onGuardedNavigationServiceRequest`) but not in the GDK.
- **Vendor lidar 3D detector + tracker**: `~/app/conf/algorithm_integration/fusion/pack_rc_thor` (TensorRT voxel model 214 MB,
  ±5 m, score > 0.35, `/perception/lidar_detect_objects_3d`) and `~/app/conf/perception_tracking/tracking_config.yaml`
  (gate 2 m, max match 3 m, publish after 3 hits, drop after 0.3 s, static < 0.1 m/s). Not running now; classes unknown.
  Use: copy the tracker gains into our follow tracker; ask if it detects people.
- Speed limits: MPPI vx 0.7 / vy 0.5 / wz 1.0 (omni), stabilization controller brake decel 1.0 m/s²; teleop chassis 0.6 m/s.
  Wheel max 1.465 m/s. Our 0.3 m/s ceiling stays.
- Footprint, collision spheres, relocalization: known.

### 10. Voice and face (C2)

- `~/app/conf/agibot_voice/res/app_config.json` (AISpeech DUI on the head's RK3588S board): wake words "ni hao jing ling"
  (0.24) and "hai ji ni" (0.52); 4-mic circular array, 60 mm (wake) / 70 mm (AEC/NR) profiles, 1 reference channel,
  8 ch at 64 kHz, channel order 56781; VAD pause 500 ms. Use: array geometry and channel order for our MVDR beamformer.
- Face videos: 11 clips (start, default, listening, understanding, speaking, playing, charging, charged, low_power,
  machine_error, machine_stop). GDK `Interaction.play_video(path, loop_count)` and `set_display_switch(bool)`; files must
  sit on the voice board (push with adb as for `play_audio`). media_manager's own `/display/video_display` calls all failed this
  boot. Use: our own expression clips driven by the brain.
- LEDs `media_state.json`: 7 lamps, modes 1-7 / 129-134, prioritized states (e-stop 1, fault 2, avoid 6, nav 7, idle 255).
- Head board also hosts a customer person-attribute detector (`~/app/head/local/guangtie`, RKNN: wheelchair, child, stroller,
  person with bag). Skip, but it shows AgiBot has person models.

### 11. Data, teleop, learning (C4)

- **Recording**: `~/app/conf/record/record_topic.json` (rolling buffer), `~/app/conf/dlb/`, `/data/record/<ts_uuid>/`:
  `camera/<cam>/<cam>.h265` (8 cams: head colour, 3 fisheyes, stereo pair, both wrists; no depth), `record/*.pbdat` per topic
  (joint state/cmd, tf, odom, lidar, IMU, retarget, wbc), `meta_info.json` (robot, urdf, task/episode ids, text).
  `dlb` builds `aligned_joints.h5` (AgiBot World layout); `dlb_h5_g2.py` adds EEF pose, head/waist pose, per-frame camera
  extrinsics using `ik_7d`. Two 10 s HMI clips on disk (11-28, 12-08).
- **Teleop**: `GenieLink-2.7.9.apk` (Unity, PICO SDK; no Quest build). `~/app/share/teleop_it/yaml/G2_t2v2_crs.yaml`:
  relative partwise IK, 90 Hz filter, retarget scale 1.3 (0.7-1.8), arm length 0.943 m, chassis 0.6 m/s, reset speed 0.2;
  stale-data rules (NaN, backwards timestamp, 20 duplicate frames → takeover off). Use: copy the stale-data rules and start
  state into our teleop; or use vendor teleop directly for data.
- pico_adapter (`~/app/bin/remote_hal/g02_remote_hal_cfg.json`): data collection on, task_mode ODC, export to `/tmp` (lost on reboot).
- **RL slots**: `~/app/conf/rl_generic`, `rl_longqi`, `rl_huatian_skillagent`: one arm, 10 Hz, inputs TCP force/pose/vel +
  one 128x128 wrist RGB, EEF-delta actions. Model dir missing: no policies ship. Use only as an I/O template; arbitrator
  variants `arbitrator_config_rlinf_{joint,eef}.json` route `/model/*_command` at priority 80.
- `localsim`: topic/camera replay, no physics. Skip as a twin.

### 12. Cloud links (decision for the user, not a feature)

- **Remote SSH tunnel**: `edge-client` / `edge-link` (systemd `edge-client.service`) run frpc, which tunnels the robot's SSH
  port 22 to `rops.agibot.com` whenever online; MQTT to a cloud broker. Credentials file exists (not read).
- **DLB upload**: dlb tries to upload clips and fault logs to `tsp-aip.agibot.com` / `aidea-data.agibot.com` / OSS. It fails
  now ("UploadInitComplete failed" every ~2 min); `/data/dlb/upload` holds 114 files (556 MB), mostly fault-log tarballs + 2 clips.
- Use: tell the user; ask AgiBot how to disable both. Don't change anything ourselves.

### 13. Web UIs and tools

- `gdk_http_server` on :8849 ("CoRobot control panel": status/start/stop/config); `~/app/conf/web/index.html` = LocalSim command
  center; Pad HMI `hmi_g2_rc-2.2.6-1` (Android + a Linux build in `~/app/hmi_app/linux`). Use: read-only status views at most. Skip for control.
- `~/app/gdk/examples/python` (39 files): new and useful are `uss_demo.py`, `pb_to_mcap.py`, `interaction_demo.py`, `hd_bt_navigation_example.py`.

### 14. Logs

- `/data/logs` keeps only boots 27-33 (~12-04 onward, 384 MB). No vendor gesture or task runs appear, so **the logs can't show
  the speeds the factory gestures ran at**. The 5 s/move burn-in and the 0.8 production speed ratio are the best evidence.

### Secrets present (contents not read)

`~/app/conf/cfssl`, `~/app/config/gx_rtc_trro_device.pem`, `gx_rtc_*private*`, `login_info.json`, `user_info.json`,
`/data/mqtt-pki`, `edge-client` frpc config, dlb `rclone.conf`, the voice `auth` block, `server.key`/`server.crt` in `/data/logs`.

## Open questions for AgiBot

Motion and safety
1. Head limits: is yaw ±1.2217 (`MC/model/head_yaw.yaml`) the intended limit for `move_head_joint` and the head servo? Can a `real_robot.yaml` safely widen it?
2. Collision detection: what is the live default after boot? Do sensitivity 1/2/3 map to the Low/Medium/High rows? Does it cover head and waist?
3. `set_payload`: does it update gravity comp and the collision observer at once? Should the OmniPicker count as payload, given the identified URDF includes it?
4. Are the waist coupled bounds and CoM box enforced on `move_waist_joint` and the waist servo, or only in MotionPlan?
5. Which joint is "j12" in the 21.6 N·m WBC clamp, and what is "runtime damping adapt from coupled limit"?
6. Which GDK entry uses `vla_task_setting` (feedforward 0.6)? What makes up the ~78 ms servo lag?
7. Are the "junpu" workspace objects active in our MotionPlan calls? How do we clear them or add our own table?
8. OmniPicker: what is `default_force` 0.5 in newtons, is 30 N the command full scale, and can force be set per grasp from the GDK?
9. Is the waist `control_delay` 0.15 s real? What head/waist kp/kd run on the drives?

Teleop and data
10. Can GDK commands outrank `/teleop/retarget`, or can teleop_main_node / pico_adapter be disabled while we drive? Is the 5 s lock configurable?
11. How do we start/stop a full teleop episode from GenieLink, where does it land (export_dir `/tmp`), and what is task_mode ODC?
12. Does dlb build `aligned_joints.h5` on the robot, at what rate, and is it the AgiBot World schema? Can we have the `genie-msgs-pb` wheel?
13. Is there a GenieLink build for Quest? Which Pico models are supported?
14. Dance/replay files: column order and group-mask bits (575, 515, 527, 543)? Authoring tool? Replay `speed_scale` limits?
15. Can the RL slots (rl_generic, thor orca pack) host a customer model, and what is the pack format?

Perception and navigation
16. How do we get wrist ToF depth (cam 20/24) and the head fisheyes through the GDK? What does `publish:false` in `thor_camera_conf.json` control?
17. Is the ~36 ms wrist camera vs TF offset compensated in GDK image timestamps?
18. What classes does the lidar detector in `algorithm_integration/fusion` produce, and how is it started? Does it feed nav's dynamic obstacles?
19. How do we call guarded_navigation (with `target_track_id`) from outside the Pad? Is it a follow/escort mode?
20. Head extrinsic for a third-party nav stack: "nav" or "mani"? Can the head RGB-D stream 1280x800 colour?
21. Why does `/display/video_display` fail, and what path and format does `play_video` need?

Cloud
22. How do we disable the frpc remote-SSH tunnel and DLB cloud upload during our tests, and what is AgiBot's access policy?
