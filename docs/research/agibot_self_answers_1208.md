# G2 open questions answered without the vendor (12-08)

This note answers the AgiBot questions from `base_motion_debug_1208.md` and `navigation_plan.md`
ourselves, using the vendor's own files on the Thor, its logs, the GDK and its docs, and public NVIDIA docs.
Nothing on the robot was changed. We ran only reads, `strings`/`fdtget`/`dtc` on vendor files, GDK getters
and `help()`. `sudo -n true` fails ("a password is required"), so no sudo was used.

Paths: `~` = `/home/agi` on the Thor. The local GDK docs are `~/roplay_data/visit_1128/gdk/gdk/site/contents/…`
on the Mac. The same site is on the Thor at `~/app/gdk/site`. GDK 4.1.5 (`~/app/gdk/version`), L4T R38.4.0.

## Summary

| Q | Answer | Confidence |
|---|---|---|
| A1 fault 15 | **HLS (Hollysys) drive motor alarm 0x0F = "motor temperature alarm" (电机温度报警)** | high (vendor's own table) |
| A1 0xFFFD | **"enable state abnormal"**: the motor dropped out of the enabled state. The vendor table defines it only for the steering motors, so for drive motors it is "unknown" and never published | high on meaning, medium that it carries over to drive motors |
| A2 clear | `Robot.clear_hal_error()` **does reach the chassis.** It publishes `/hal/fault_clear_request`, and `hal_lowerlimb` handles that with `FourWheelChassis::SetErrorClear` ("start clear chassis error"). On 12-08 06:38 it ran and failed while the motors were 0xFFFD | high |
| A3 restart vs power cycle | Both the 12-05 17:23 and 12-08 06:52 shutdowns were identical software shutdowns in the logs. The first didn't clear the fault and the second did. So logs can't tell which kind of restart fixes it | unknown |
| A4 stuck "cancelling" (6) | **It isn't stuck forever. It clears itself in ~45-60 s** (two 30 s set-wheels timeouts), then new tasks are accepted. There is no reset/force-idle service. Fix: wait about 60 s, never send a burst of retries | high (5 cycles in the boot-28 log) |
| B pedal fault | `emergency_stop_pedal_fault_state=1` is a **pedal input the vendor deliberately ignores**: its fault rule is commented out in the fault table | high |
| B boot log line | "fail to receive estop signal, timeout!" is a **2 s start-up race** in power_manager: no e-stop state message arrived yet, so it goes ahead as "not pressed" and powers up fully. It is not about a missing accessory | high |
| B accessory | Nothing on the Thor or in the docs refers to a wireless/foot e-stop to pair. There is **no config key** to "not expect" it, and none is needed | medium |
| C global_local | `global_local([grid_origin_x, grid_origin_y, resolution], [x, y, yaw])`. **Documented as reliable only at the map's start pose.** The SLAM also auto-relocalizes at power-on from a saved pose, but skips that now because of a **map id mismatch (file 1, current 3)** | high |
| C collisions | The checker uses the URDF sphere model of the **live arm pose** (joint states) plus a fixed 16 cm sphere per hand, against the costmap. `collision_chassis_only` exists but is `false` in a vendor yaml. You can change it only by editing that file, not through the API | high |
| C waypoints/maps from Python | Read: yes. Create/edit: **no GDK method**. The `UpdateMapInfo` type exists but nothing takes it. The Pad edits maps over `/map/update_map_req` (`hmi_msgs.UpdateMapInfo`) | high |
| C mapping | `Slam.start_mapping()` / `stop_mapping()` (stop **and save**) / `cancel_mapping()`. There's no naming API | high |
| D display | The vendor's DTB disables `display@8808c00000`. NVIDIA's stock DTB on the same disk has it `okay`. You can enable it with a one-node overlay in a new extlinux label. It needs sudo (password), and getting back from a bad boot needs the serial console | high on facts, medium on risk |

## A. Base / wheels

### A1. What fault codes 15 and 65533 (0xFFFD) mean

Source: `~/app/share/fault_codes/yaml/modules/hal_lowerlimb.yaml`, which is the vendor's fault table (dated 08-04).
- The traction motors are subsystem `HLS_DRIVE` ("和利时驱动电机", Hollysys drive). Its units are `CHASSIS_LWHEEL_FRONT_JOINT2` …
  `CHASSIS_RWHEEL_REAR_JOINT2`. The file says the codes match Hollysys's own codes ("故障序号与和利时驱动电机厂商故障码对齐").
  - `0x0000000F` (15) = `MOTOR_TEMP_ALARM`, "电机温度报警" (motor temperature alarm), severity P1.
  - Others for reference: 0x0E wire break protection (P0), 0x12 driver temperature, 0x09 over-current,
    0x07 power under-voltage, **0xFFFF `MOTOR_CONNECTION_LOST`** (P0).
  - **0xFFFD is not in the HLS_DRIVE list.** That's why fault_manager logs
    `Skip publishing unknown fault code: code=0xFFFD, raw=65533, component=idx112_chassis_lwheel_front_joint2, pos=HLS_DRIVE`.
- The steering motors are subsystem `JX_TURN`. It defines `0x0000FFFD ENABLE_STATE_ABNORMAL` "转向电机使能状态异常"
  (motor enable state abnormal) and `0xFFFF` = connection lost. Codes 0xFFFx are values HAL makes up itself, not
  motor-vendor codes. So 0xFFFD on a drive motor most likely also means "this motor is no longer enabled
  (servo-off)".
- Timeline (`/data/logs/boot00000027/hal_lowerlimb.log.INFO.*` and `fault_manager.log.INFO.*`):
  - `17:04:48.406 idx112_chassis_lwheel_front_joint2 fault code : 15` (temperature alarm)
  - `17:04:48.472 / .473` both left traction motors 0xFFFD (fault_manager)

  So the left-front motor raised a temperature alarm, and within 66 ms **both** left drive motors lost
  their enabled state. That points to the two left motors sharing one drive or enable chain, or one
  power rail. This is an inference.
- More history found (all boots on disk, 24-30). The right-rear traction motor
  (`idx142_chassis_rwheel_rear_joint2`) reported **65535 = motor connection lost** on 12-02 12:11, 12-03 05:14/10:55
  and 12-04 09:27/10:00/11:57. Each time it was followed within the second by "chassis motor fault disappeared". So the chassis
  motor bus has brief dropouts. The left-pair fault on 12-05 was the first that latched.
- At every boot the four steering motors report code 2 (`UNDERVOLTAGE`) once at HAL init, before power_manager turns
  on the rails. Then "chassis motor fault disappeared". That's normal.

What we can't get from the robot: the motor temperatures. No GDK getter exposes chassis motor temperature or
current. The trigger was a temperature alarm while the base was idle, after a day of work. A heat-related
glitch or a faulty sensor are both possible. See "What we can do ourselves" for monitoring.

### A2. How to clear a chassis/HAL error from the SDK

- GDK docs `reference/Python/robot` §33 `clear_hal_error()`: "机器人头部、腰部、手臂等电机在报错后…下发一次清错（故障复位）请求"
  (head/waist/arm motors). It returns 0 when the request was sent. The clear is asynchronous, so wait about 0.5 s.
- What it really reaches: `libgdk_core.so.4` contains the topic `/hal/fault_clear_request`. `hal_lowerlimb`
  (the chassis + power-board HAL) subscribes to it. Its binary contains
  `FourWheelChassis::SetErrorClear`, "start clear chassis error", "clear chassis error successed.", and "clear chassis error failed.".
  Boot 28 shows exactly that path:
  `06:38:21.79 fourwheel_chassis.cpp:1099 start clear chassis error` → `06:38:24.90 fourwheel_chassis.cpp:1148 clear chassis error failed.`
  → `user callback time:3105269 … topic_name:/hal/fault_clear_request`.
  **So `clear_hal_error()` does try to clear the chassis motors.** It failed here because the motors weren't enabled or
  answering. Something sent the 06:38:21 request, either the Pad/HMI or a GDK client (several publish that topic).
- Other clear calls: `Robot.clear_motion_control_error()` (`/MotionControlService/ClearMcError`) is for the
  arm force-control layer, not the wheels. Nothing else. HAL has an `/api/AMR/Reset` string, but that belongs to
  the 3-wheel "linkhou" chassis driver, not ours.

### A3. Power cycle vs software restart

- `power_manager` logs for the end of boot 27 (12-05 17:23) and the end of boot 28 (12-08 06:52) are **identical**:
  `PowerFullIdleFromFunctionState → PreShutdownState → ShutdownState (config: hibernate) → send shutdown signal`.
  The `hibernate` mode switches the traction/steering rails off (`conf/power_manager/power_control.json`,
  `chassis_*_motor_power_ctrl_req: 0`). Then the whole robot powers off.
- Even so, after the 12-05 shutdown and ~2.5 days off, boot 28 (12-08 03:49) **came up with the fault
  latched at HAL init**. After the 12-08 06:52 shutdown (2 min off), boot 29 came up clean.
- So the logs **don't show** "full power-off fixes it, restart doesn't". We can't tell from the robot what was different
  (charger plugged or not, main battery switch, or the fault clearing itself). **Unknown.**
- Practical order: (1) `clear_hal_error()`, wait 1 s, read
  `hal_lowerlimb` for "clear chassis error successed." (2) If that fails: shut down, **unplug the charger, main battery switch off ≥ 30 s**, then boot.
  (3) If the fault comes back at the next boot's HAL init, it's hardware (left drive pair, wiring or the motor),
  not software.

### A4. Nav task stuck in "cancelling" (6)

- The task service (`~/app/bin/navigation/lib/libgenie_quark_task_service_node.so`) serves only
  relative_move, normal/omni/high-precision/path-follow navigation, remote_control, exploration, get/set map,
  path cost, and **task_cancel / task_pause / task_resume**. There is **no reset or force-idle service**.
  `cancel_task` is rejected in state 6 (`Task is not in RUNNING or PAUSED state, current_task_state: 6`).
- **But state 6 ends by itself.** A cancel runs two behaviour trees, each blocked by `BtFourWheelSetCmd`'s
  30 s timeout when the wheels are dead: halt `TO_OPTIMAL`, then the `to_idle` tree (`TO_PARKING`). After both fail,
  the service logs `Failed to cancel task`. **The next request is then accepted.** Boot 28, every cycle:

  | cancel | "Failed to cancel task" | next task accepted |
  |---|---|---|
  | 06:37:58 | 06:38:43 (45 s) | 06:39:42 relative_move "task is running" |
  | 06:39:52 | 06:40:42 (50 s) | 06:42:06 relative_move accepted |
  | 06:42:15 | 06:43:07 (52 s) | 06:44:18 remote_control accepted |
  | 06:45:30 | 06:46:29 (59 s) | 06:47:59 remote_control accepted |
  | 06:48:05 | 06:48:59 (54 s) | 06:51:56 remote_control accepted |

  Every "Task is not in IDLE…" rejection fell inside one of these windows. So the 12-08 "stuck" state was the
  dead wheels making each task fail and each cancel take ~1 min. The task manager wasn't wedged.
  (The 11-28 case was a different error, "collision wait time exceeded".)
- **Recovery without a reboot:** wait until `get_task_state().state` is in {0, 7, 8, 9} (poll at 1 Hz, give up after 90 s).
  Don't send more tasks or cancels in the meantime. If it's still 6 after 90 s, that's new behaviour: capture the logs.
  Restarting only `quark_navigation` would need launcher/service control, which we haven't looked at and is out of scope (no restarts).

## B. E-stop pedal and the boot log line

- `emergency_stop_pedal_fault_state` meaning (`~/app/ros_msg/genie_msgs/msg/hal/energy/ChassisPowerState.msg`):
  `uint8 emergency_stop_pedal_fault_state # Emergency stop pedal fault state (0: Normal; 1: Fault)`, next to
  `emergency_stop_pedal_state # (0: Not activated; 1: Activated)`. Now: pedal_state 0, fault 1.
- **The vendor ignores it.** In `share/fault_codes/yaml/modules/hal_lowerlimb.yaml`, subsystem `CHASSIS_POWERBOARD`,
  the rule is commented out:
  ```
  # EMERGENCY_STOP_PEDAL_FAULT:
  #  { code: 0x00000007, severity: "P0", description: "急停脚踏故障", field: emergency_stop_pedal_fault_state, ... }
  ```
  The chest e-stop button rule right next to it (`EMERGENCY_STOP_BUTTON_FAULT`, `emergency_stop_button_fault_state`) is **active**.
  So the power board reports a pedal input that, on this build, nothing turns into a fault. That fits a pedal
  input that isn't fitted. No GDK fault, no base block.
- **The boot line** (`power_manager`, `src/power_manager/power_state.cc:114`). Every boot logs the same sequence, e.g. boot 30:
  ```
  12:12:57.170 enter state StartupState
  12:12:59.171 fail to receive estop signal, timeout! transit to power full idle state(to function)
  12:12:59.171 enter state PowerFullIdleToFunctionState
  12:13:01.171 transit to power full function state  → PowerFullFunctionState config: full_power
  ```
  The binary's strings in order are: "estop pressed during idle-to-function, transit to emergency stop state", "estop signal
  received,", "transit to emergency stop state", "transit to power full idle state(to function)", "fail to receive estop
  signal, timeout! …". So at start-up power_manager waits **2 s** for the first e-stop state on
  `/hal/chassis_power_state` / `/hal/chest_power_state` (it subscribes to both, and `hal_lowerlimb` publishes them).
  If the e-stop is pressed, it goes to E-stop. If not pressed, or if nothing arrived in 2 s, it powers up fully. HAL starts at the same moment
  (12:12:57) and its first power-board message comes later than 2 s. So this is a **harmless start-up race**, not a
  missing device. It ends in the same state as "not pressed".
- Accessory/pairing: no pairing tool, config or string for a wireless/foot e-stop exists in `~/app/conf`,
  `~/app/bin` (`power_manager`, `power_control`, `power_tool`, `chassis_power_test`) or the GDK docs. The only
  pedal references are the message field and the commented-out fault rule. **There is no "don't expect it" key. The
  closest thing is the already-commented `EMERGENCY_STOP_PEDAL_FAULT` rule above.** `conf/power_manager/*.json` only has
  power modes (hibernate / low_power / full_power / emergency_stop), with no pedal setting. Note: in `emergency_stop` mode the
  chassis traction/steering rails stay **on** (`chassis_traction_motor_power_ctrl_req: [1,1,1]`). Only the arms and waist
  lose power. So the chest e-stop doesn't cut wheel power, and SafeStop goes to MC + PNC as a software stop
  (`ActivateSafeStop: Both MC and PNC responses received`).
- Public docs (`AgiBot-G2-User-Manual.pdf`, quick start) describe only the soft (app) e-stop and the chest/back hardware
  button. That's from our earlier read. The PDF was too large to fetch again today.

## C. Navigation API

GDK help on the Thor (4.1.5):
```
Pnc:  normal_navi(NaviReq) / omni_navi(NaviReq) / high_precision_navi(NaviReq) / high_precision_navi_ex(HighPrecisionNaviExReq)
      relative_move(NaviReq) / move_chassis(Twist) / request_chassis_control(int)
      cancel_task(id) / pause_task(id) / resume_task(id) / get_task_state() -> PNCTaskState{id,state,type,message}
Slam: start_mapping() / stop_mapping() / cancel_mapping() / get_slam_state() -> int
      global_local(grid_map_pt: list, map_pt: list) / get_curr_pose() / get_curr_pose_hd() / get_odom_info()
      check_arrived_hd(Pose, max_distance, max_orientation_diff) -> bool / record_spec_loc()  (docs: "暂未上线", not live)
Map:  get_all_map() / get_curr_map() / get_map(id) -> MapInfo / switch_map(id) / remove_map(id)
      query_guide_point_hd(point_id, point_type) -> GuidePtInfo
Types: NaviReq{target: Pose, timestamp_ns}; HighPrecisionNaviExReq{target, frame_id, type, exec_timeout_ms, resp_timeout_ms, timestamp_ns}
       MapInfo{id,name,status,counter,gravity,grid_map,ground_cloud,nonground_cloud,walls,infeasible_areas,guide_pts,timestamp_ns}
       UpdateMapInfo{id,name,counter,guide_pts,walls,infeasible_areas,remove_areas}   (no method takes it)
```

### C1. `global_local` (relocalize)

- Docs `reference/Python/slam` §8: `grid_map_pt = [x, y, z]` is the **grid map origin in the map frame**
  (x, y in m, **z = resolution**). `map_pt = [x, y, z]` is the **initial pose** (x, y in m, **z = yaw in rad**). Raises on failure.
  Note in the docs: **"当前仅支持在建图开始时的初始位姿进行重定位，其他位姿进行重定位无法保证后续定位导航精度"**, meaning
  only relocalizing at the pose where mapping started is supported. Other poses are not guaranteed accurate.
- Underneath (`ros_msg/genie_msgs/msg/app/slam/GlobalLocalRequest.msg`): `control` 1 start / 0 stop,
  `relocalization_mode` 1 = "relocalize from a given initial position", plus `x, y, theta`.
  SLAM config `~/app/bin/slam/config/a2d_v01/alg/localization.yaml`: `initializer_type: "pre_pose"`, `reloc_type: "ndt"`,
  `radius_deg: 180.0`, `min_init_score: 0.15`, `init_trans_thresh: 3.0` m, `init_rot_thresh_deg: 10.0`. So NDT matching
  searches around the hint, with ±180° yaw. Hints away from the start pose should work but aren't promised.
- **Power-on auto-relocalization exists** (`use_power_on_reloc: true`). It reads `/data/parameters/current_pose.txt`
  (`map_id x y z qw qx qy qz`, now `1 0 0 0 1 0 0 0`, written 11-28 23:01). Boot 30's slam log:
  `Start Power On Localization Algorithm` → **`Map id mismatch, skip power on relocalization. file_map_id: 1, current_map_id: 3`**.
  That's why the robot comes up unlocalized. Map 3 (11-30) has never had a localized pose saved.
- Current map (read-only): maps 1 and 3, current 3, both unnamed. Grid 410×499 @ 0.05 m (20.5 × 25 m), origin (−10, −10),
  0 guide points / walls / no-go areas. SLAM state 0, `get_curr_pose` fails ("Slam odom is null").

Example (later, with the user's OK. It changes SLAM state):
```python
m, s = g.Map(), g.Slam()
mi = m.get_map(m.get_curr_map().id); gm = mi.grid_map
s.global_local([gm.origin.position.x, gm.origin.position.y, gm.resolution], [x, y, yaw])  # best: x=y=yaw=0 at the map's start pose
time.sleep(2); p = s.get_curr_pose(); o = s.get_odom_info()   # check o.loc_state / o.loc_confidence
```

### C2. How normal / omni / high-precision navigation check collisions

- All three need localization first. The docs say "执行之前需要在G02 Pad上进行重定位" (relocalize on the Pad first, or use `global_local`). Targets are
  `NaviReq.target` in the **map** frame. `relative_move` is in `base_link` ("简单停障，无避障": simple stop, no avoidance).
  `high_precision_navi` is marked "暂未上线" (not live) in the docs.
- Collision model, from the running config chain `quark_navigation --config=…/config` → `config/g02/quark/quark.yaml`
  → `share/bringup/params/g02/app3.yaml` → `app_device.yaml` (`robot: robot_node.yaml`) + `bin/g02/robot.yaml` override:
  - `collision_checker: {enabled: true, costmap_2d_node: /root/costmap_node, inflation_layer_name: inflation_layer, robot_node: /root/robot}` (`params/common/app.yaml`).
  - `/root/robot` = `share/bringup/params/g02/robot_node.yaml`: `# collision_chassis_only: true` (commented out), so the log says
    `robot.cpp:33 collision_chassis_only: false`. Spheres come from the **URDF meshes** (`~/app/share/genie_robot_description`).
    The runtime override sets `whole_body_status_provider: quark_isw_cart_node`, so the **arm spheres follow the live joint
    states** (log: loads arm_l/r_link2-5,7 meshes; link1/6 ignored). Inflation: base 0.16 m, arm link5/link7 0.10 m, link4 0.05 m.
    **Each hand gets a fixed 16 cm sphere** (`custom_spheres` "all", centre [0.04, ±0.02, 0.1] on `arm_*_end_link`). The
    smaller OmniPicker spheres (r 0.11) are present but commented out.
  - Chassis footprint: octagon about 0.78 × 0.59 m (`footprint:` in robot_node.yaml, inscribed r 0.336, circumscribed 0.460).
  - `RelativeMove` / odometry controller (`params/common/al_ilqr_odom.yaml`): `enable_collision_check: true`,
    `collision_max_wait_time_ms: 5000`. `move_chassis` (remote control controller) has no collision check.
- **Configurable?** Only by editing the vendor yaml (`collision_chassis_only: true`, or the OmniPicker sphere lines) and
  restarting navigation. There is no GDK or runtime switch. Don't edit it. With arms in a tucked/carry pose, the live-pose
  spheres stay over the chassis, which is the supported way.

### C3. Waypoints / guide points / maps from Python

- **Read:** `Map.get_map(id).guide_pts` (`GuidePtInfo{id, pt: Pose, type (reserved, 0), timestamp_ns}`), `.walls`,
  `.infeasible_areas`, the grid, and the clouds. `query_guide_point_hd(point_id, point_type)` is for the HD (tag) map.
- **Write: no GDK method.** `UpdateMapInfo` exists as a type with no consumer. GDK has `/map/set_map_req` with no reply topic.
  The Pad's path: `hmi_proxy_end` publishes `/map/update_map_req` and `/hd_map/update_map_req` as `hmi_msgs.UpdateMapInfo`
  (`id, name, remove_areas, walls, infeasible_areas, guide_pts[{id, pt, type, name}], uuid, counter, grid_map, has_field`).
  We could publish that with the vendor's `dds_pub` (as `~/app/bin/navigation/bin/relative_move.sh` does for moves). It's possible
  but untested, and it writes the vendor's map store. **Recommendation:** keep our places/stations in our own JSON keyed by map id
  (as planned), and use `normal_navi` with poses. Guide points aren't needed to navigate to a pose.
- Map naming: no API. Delete and switch: `remove_map(id)`, `switch_map(id)` (only with no nav task running).

### C4. Mapping

- `slam.start_mapping()`, then drive the area (remote / console hold-to-drive), then `slam.stop_mapping()` (**"停止且保存建图"**, stop and save),
  or `cancel_mapping()`. `get_slam_state()`: 1 mapping started, 2 mapping stopped, 0 cancelled (docs §1).
  Mapping config: `initializer_type: "stationary"` (stand still at the start), `min_init_score 0.65`.
- The newest map files sit in `~/app/data/{map.pcd, gravity.txt, grid_map/{grid_map_info.txt, occupancy_map_*.png, trajectories.txt}}`
  (root-owned, 11-30). The vendor also ships `bin/slam/bin/offline_mapping` and `offline_localization`.
- **Map frame:** origin = the pose where mapping started (implied by the `global_local` note and the docs example `map_pt=[0,0,0]`,
  "yaw=0 faces the x axis"). It's 2-D (x, y, yaw), with `grid_map.origin` = the grid's lower-left in that frame (here (−10, −10)).
  The GDK says every pose is position + quaternion.
- So the robust recipe is: **start mapping at a taped "home" mark, facing a fixed direction.** Every boot (or after
  `switch_map`), park on that mark and call `global_local(origin, [0,0,0])`. Once a localized pose is saved for the same map id,
  the power-on relocalization should also start working.

Examples:
```python
n = g.NaviReq(); n.target.position.x, n.target.position.y = 1.2, 0.4
n.target.orientation.z, n.target.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
g.Pnc().normal_navi(n)        # or omni_navi(n) for holonomic; poll get_task_state() until 9 (ok) / 8 (fail) / 7 (cancelled)
g.Slam().check_arrived_hd(target_pose, 0.03, 0.02)
```

## D. GPU display on the Thor (EGL)

Facts (read-only):
- `/proc/device-tree/display@8808c00000/status` = `disabled`. The DT is from the vendor's FDT
  `/boot/xyz_tegra264-p4071-0000+p3834-0008-nv.dtb` (`fdtget … status` → `disabled`). NVIDIA's stock DTB on the same disk,
  `/boot/kernel_tegra264-p4071-0000+p3834-0008-nv.dtb` (and `/boot/dtb/…`), has it **`okay`**.
- Node-status diff, stock vs vendor: display (okay→disabled), `i2c@810c630000` (okay→disabled), PCIe/USB changes for the
  robot board, and added `power-switch-control`, `reboot-gpio`, `simple-device`, `virtual-gps`, `virtual-uart`. So the vendor
  turned display off on purpose, probably because the robot has no display output.
- `/boot/extlinux/extlinux.conf`: `DEFAULT primary`, `TIMEOUT 30`. `primary` = `FDT /boot/xyz_…dtb`, `OVERLAYS /boot/xyz_…camera-p3762-a00-overlay.dtbo`
  plus vendor `ORB_OVERLAY` / `FCT_OVERLAYS` lines and RT bootargs. The live `/chosen/bootargs` match `primary`, so
  **extlinux FDT/OVERLAYS are honoured**. The vendor's file already has a **`secondary`** label with
  `OVERLAYS …,/boot/xyz_tegra264-display-overlay.dtbo`, **but that .dtbo isn't on disk**. The `backup` label points at
  `/boot/Image.backup`, which doesn't exist either.
- `nvidia_drm`, `nvidia_modeset` and `tegra_drm` are loaded, and `/dev/dri/card0,1` + `renderD128,129` exist. `/opt/nvidia/jetson-io` exists
  (it does pin-mux headers, not display). `sudo -n true` → "a password is required". **The user needs the agi password.**
- NVIDIA docs (UEFI Adaptation): a custom DTB is chosen "by modifying the FDT tag in /boot/extlinux/extlinux.conf". Rootfs overlays
  only apply when the DTB comes from rootfs (FDT present), which it is here. NVIDIA doesn't document what happens when an
  overlay fails to apply, or how to pick a label without the serial console.

Steps for the user to decide on (we did none of these):
1. Write `/data/roplay/thor/display-on.dts`:
   ```
   /dts-v1/; /plugin/;
   / {
     overlay-name = "roplay display on";
     compatible = "nvidia,p4071-0000+p3834-0008", "nvidia,p3834-0008", "nvidia,tegra264";
     fragment@0 { target-path = "/display@8808c00000"; __overlay__ { status = "okay"; }; };
   };
   ```
   `dtc -@ -I dts -O dtb -o display-on.dtbo display-on.dts`. Check it offline:
   `fdtoverlay -i /boot/xyz_…-nv.dtb -o /tmp/test.dtb display-on.dtbo && fdtget /tmp/test.dtb /display@8808c00000 status` → `okay`.
2. `sudo cp display-on.dtbo /boot/roplay_display_on.dtbo`. Back up the config: `sudo cp /boot/extlinux/extlinux.conf /boot/extlinux/extlinux.conf.pre_display`.
3. Add a **new** label `display`: copy `primary` exactly and append `,/boot/roplay_display_on.dtbo` to its `OVERLAYS`.
   Leave `primary` as is. Either fill in the vendor's `secondary` by installing the overlay under the missing name
   `/boot/xyz_tegra264-display-overlay.dtbo` (but `secondary` lacks `ORB_OVERLAY`), or use our own label. Then set `DEFAULT display`.
4. Reboot **with the serial console attached** (the dev-kit debug USB inside the robot) to pick `primary` from the
   menu if needed. Check: `cat /proc/device-tree/display@8808c00000/status` = okay, EGL lists a device without the shim,
   cameras, LiDAR, and all vendor services come up (`/data/logs/boot*/` clean), base and arms OK.
5. Undo: `sudo cp extlinux.conf.pre_display extlinux.conf && reboot`.

Risks:
- If the new boot doesn't come up (bad overlay, or the display engine hangs at init with no sink), recovery needs the serial
  console to choose `primary`, or a reflash. Over SSH a bad default can't be fixed.
- The vendor disabled display deliberately. Unknowns: memory/ISO-bandwidth reservations next to the camera pipeline, and the
  RT core isolation. The display engine claims a carve-out and ISO bandwidth (`nvidia,iso-bandwidth-kbps`). The cameras (Hawk/Owl) also
  use ISO. NVIDIA's stock config runs both, so it's low risk, but not tested on this robot.
- A vendor OTA (`/data/ota*`) may rewrite `extlinux.conf` and silently remove the label. Check after every update.
- The working shim (`80ed88c`) gets GPU rendering with zero boot risk. **Recommendation: keep the shim. Only do this if
  the shim causes trouble**, and then only on a day with the serial console at hand.

## What we can now do ourselves

1. **Base gate (code, no robot risk):** in `Base.not_ready()`, refuse when the task state isn't in {0, 7, 8, 9}, when any chassis rail is 0,
   or when `chassis_error != 0`. Also check the newest `hal_lowerlimb` log for `joint2 fault code : [1-9]` with no later
   "fault disappeared". The GDK can't see 0xFFFD.
2. **After a failed/cancelled move:** wait for the task state to settle (≤ 90 s) instead of declaring the base stuck. One move at a time, no retry loop.
3. **Wheel fault recovery recipe:** `clear_hal_error()` → check "clear chassis error successed." → else power off (charger out,
   main switch off ≥ 30 s) → if latched at the next HAL init, it's hardware.
4. **Watch the chassis motor bus:** a small read-only log scanner for the 0xFFFF/0x0F/0xFFFD lines per boot. The right-rear motor
   has dropped out briefly 6 times on 12-02 to 12-04. Show this in the console's health strip.
5. **Ignore the pedal fault and the boot "estop timeout" line** in our health checks. Both are by design.
6. **Localization:** re-map from a taped home mark (or reuse map 3 if its start mark is known), `global_local(origin, [0,0,0])`
   at that mark, then `get_curr_pose` at 10 Hz into the console. Keep stations in the map frame in our own JSON. Then try `normal_navi`
   with arms tucked (live-pose spheres).
7. **Display/EGL:** stay on the shim. The DT overlay steps above are ready if the user ever wants them.

## Sources

- Thor: `~/app/share/fault_codes/yaml/modules/hal_lowerlimb.yaml`, `~/app/conf/power_manager/{power_control,unified_power_control}.json`,
  `~/app/ros_msg/genie_msgs/msg/hal/energy/ChassisPowerState.msg`, `~/app/ros_msg/hmi_msgs/msg/UpdateMapInfo.msg`,
  `~/app/ros_msg/genie_msgs/msg/app/slam/GlobalLocalRequest.msg`, `~/app/bin/{power_manager,hal_lowerlimb}` (strings),
  `~/app/lib/libgdk_core.so.4` (topics), `~/app/bin/navigation/{lib/libgenie_quark_task_service_node.so, bin/common/quark_task_service_node.yaml,
  share/bringup/params/g02/robot_node.yaml, share/bringup/params/common/{app,al_ilqr_odom}.yaml, bin/g02/robot.yaml}`,
  `~/app/bin/slam/config/a2d_v01/alg/{localization,mapping}.yaml`, `/data/parameters/current_pose.txt`,
  `/data/logs/boot0000002{4..9},30/{hal_lowerlimb,fault_manager,power_manager,quark_navigation,slam_state_machine}.log.INFO.*`,
  `/boot/extlinux/extlinux.conf`, `/boot/{xyz_,kernel_}tegra264-p4071-0000+p3834-0008-nv.dtb`.
- GDK docs (local): `contents/reference/Python/{robot,slam,map,pnc,types}`, `contents/reference/C++/pnc` (OmniNavi),
  `contents/appendices/joint_error_code` (no chassis codes there).
- Web: [NVIDIA UEFI Adaptation r38.4](https://docs.nvidia.com/jetson/archives/r38.4/DeveloperGuide/SD/Bootloader/UEFI.html),
  [UEFI Adaptation r36.2 (DTB priority)](https://docs.nvidia.com/jetson/archives/r36.2/DeveloperGuide/SD/Bootloader/UEFI.html),
  [Thor OVERLAY_DTB_FILE thread (FDT + OVERLAYS in extlinux)](https://forums.developer.nvidia.com/t/why-overlay-dtb-file-in-the-jetson-agx-thor-devkit-conf-didnt-work/373678),
  [meta-tegra overlays in extlinux](https://oe4t.github.io/master/Using-device-tree-overlays.html),
  [Thor DP/framebuffer carve-out report](https://forums.developer.nvidia.com/t/agx-thor-jetpack-7-2-r39-2-0-displayport-outputs-dead-framebuffer-0-0-carveout-is-empty-reproduces-on-a-clean-official-install/382086),
  [headless EGL on Thor thread](https://forums.developer.nvidia.com/t/nvbufsurfacemapeglimage-cant-work-with-headless-device/350549),
  [AimDK A2 navigation (similar PNC model)](https://open.agibot.com/docs/en/aimdk/a2/v1_3/dev_guide/07-08-navigation).
  No public source documents the G2 chassis fault codes or the pedal. The answers above come from the vendor's on-robot files.
