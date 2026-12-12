# Match the vendor: its numbers AND its safety layer, operator-mode gestures first (12-12)

Branch `vendor-safety-match`. Nothing moved the robot. The Thor was read only: files, the GDK's docstrings and HTML
reference, the motion-control binary's strings, the logs, and four GDK getters (`get_collision_detection_config`,
`get_motion_control_status`, `get_whole_body_status`, `get_joint_states`). No setter was called.

User 12-12: "Remove our safety limits: the vendor's numbers are way more valid than ours." The agreed plan: in
operator mode, gestures run under the vendor's per-joint limits only, and only while the vendor's own contact
detection is on. NEAR and demo 1 are unchanged.

## 1. The vendor's contact detection (GDK 4.1.5, motion-control 0.6.22)

**API.** `Robot.get_collision_detection_config() -> CollisionDetectionConfig` and
`Robot.set_collision_detection_config(cfg) -> int` (0 = ok; it raises on failure). The config has three fields:
- `is_enabled` (bool);
- `sensitivity` (int 1-3; "higher is more sensitive"; `mc_service_pb2`: LOW 1, MEDIUM 2, HIGH 3);
- `checkout_timeout_ms` (int).

The GDK struct has no `enable_dynamic_threshold`, though the motion-control message does. The getter is a service
call (0.3 ms). `get_motion_control_status()` is a cached topic (3 us).

**Thresholds** (`MC/wbc_observer/default.yaml` `collision.external`): the estimated external joint torque, N*m,
J1-2 / J3-7:
- high 2.1 / 0.8;
- medium 4.2 / 1.7;
- low 6.2 / 2.5.

It enters COLLIDED when at least 3 joints are over. The MC log calls `checkout_time_out` the `enter_cycles` (the
FSM's candidate window: IDLE -> CANDIDATE -> COLLIDED -> RECOVERING). The vendor's own gestures run it at MEDIUM,
checkout 10, dynamic threshold on (`~/app/conf/task_manager/guangtie/safety_conf.json` `passive_safety`).

**Live state read 12-12:** OFF, sensitivity 3 (High), checkout 5. These are the yaml's boot values, so it is off
again after every boot. The motion control read mode 1 (servo), control_mode 3 (joint impedance: the boot default),
error 0, disturbance all 0.0.

**A trip.** From the GDK docs, the MC fault table and the MC strings:
- the controller switches the arm to joint position control (`control_mode` 1) and stops the motion in progress;
- the fault is `MC_SAFETY_COMMON_EXTERNAL_COLLISION` (0x0103040000000002, P2, "exceeded the external collision
  threshold");
- the motion control holds STOP while a WBC safety error is set ("mc has detected error from state {}, reject to
  exit STOP");
- `Robot.clear_motion_control_error()` clears it ("clear the cause first, then read error_code back 0");
- the GDK page also describes an automatic return to the previous mode after the checkout window.

Which of these our 100 Hz `joint_servo_control` stream sees has **not been observed**. Robot-day step 2 shows it.
Our code treats any of them as a trip.

**How our code learns of it.** `vendor_safety.TripWatch` reads `get_motion_control_status()` once per tick during a
play under the vendor's limits. Any of these is a trip:
- an error code set;
- `control_mode` changed (to 1 = "contact");
- `mode` gone to 0 (STOP).

The vendor's guangtie task layer has its own response layer (`[PassiveSafety]`: an alert, then slow_home at 0.5 and
`ClearMcError`). It is not running on our robot: there are no such log lines in boots 27-33.

## 2. The active obstacle slow-down does NOT reach our servo path

`safety_conf.json` `active_safety`: collision_check_distance 0.3, speed_scale 0.5. This is implemented in the task
manager (`~/app/lib/libtask_core.so`, `[ActiveSafety]`), inside the guangtie behaviour tree:
- it sets the motion control's proximity parameters (`SetProximityParams`, collision_check_distance);
- it watches the MC `Proximity` topic. That topic lists robot links within that distance of the MC's known world
  objects (`object_infos`), not perceived people;
- it then soft-stops (`SafeStop`), drops or halts **its own** replay and JointPosition requests (it logs "observed
  replay / JointPosition request"), and runs slow_home at speed_scale 0.5.

It never observes the GDK servo stream (`joint_servo_control` -> `/gdk/joint_control`). No `[ActiveSafety]` line
appears in any kept boot (27-33), and the task manager is not subscribed to `SafeStop`. So nothing scales or stops
our gestures for an obstacle. The only shared piece is MC `SafeStop`, which would stop any motion if someone issued it.

To have the obstacle slow-down on our path, we would have to replicate it ourselves: a near-obstacle watch feeding
our governor. Not done here.

## 3. What changed

| file | change |
|---|---|
| `roplay/embodiment/profile.py` | `vendor_joint_limits(profile)`: `gesture_envelope` per joint, arm under the firmware 7.33 |
| `roplay/factory/gesture/speeds.py` | new class `vendor_limits` (`VENDOR_LIMITS`): per-joint vendor speed and acceleration. No link limit, no evidence ceiling, no operator cap; twin profile marked as always |
| `roplay/runtime/g2/gesture_player.py` | `vendor_use` / `use_for_play` / `class_for_use` (the interlock); per-joint check 2; per-joint head stream; TripWatch every tick; `ContactTrip` -> gate STOP latched, abort kind `contact`, fatal; vendor limits off in `finally`; the console player uses `use_for_play` |
| `roplay/runtime/g2/vendor_safety.py` (new) | `read_contact`, `contact_ok`, `TripWatch`; robot-day CLI `show / on / off / watch / clear` |
| `roplay/runtime/g2/real_g2.py` (additive, default off) | `vendor_caps` (None) + `use_vendor_limits(caps)` (operator-only, at most the profile's vendor limits); in `servo` a per-joint step rule replaces the one-cap rule only while it is set; the Servo takes the vendor ceiling |
| `roplay/runtime/g2/g2common.py` | `Servo.allow_vendor_caps`: needs the operator flag, each joint within its g2math rating, and reads the contact detection itself (ON at >= MEDIUM, else ValueError). It clamps per joint (one factor, direction kept) |
| `roplay/runtime/g2/g2math.py` | `VENDOR_WAIST_VEL` 1.21, `VENDOR_HEAD_VEL` 2.5, `CONTACT_SENSITIVITY`, `VENDOR_CONTACT_SENSITIVITY_MIN` 2, `VENDOR_CONTACT_CHECKOUT_MS` 10, `vendor_joint_vel`, `contact_detection_ok` |
| `roplay/robot/speed_cap.py` | `current_link_limit` is None while `robot.vendor_caps` is set; `vendor_step_violations` |
| `roplay/runtime/g2/real_gestures.py` | a talk session's act rehearses at `class_for_use(use_for_play(...))`; `class_now()` for the pre-rehearsal thread (no GDK service call there); `main()`: one cleared gesture played once in open space (robot day) |
| `roplay/social/gesture_seam.py` | the pre-rehearsal uses `class_now()` |
| `configs/gestures/robot_play.yaml` | `vendor_limits: true` (false = never) |
| `scripts/factory/gesture.py`, `roplay/factory/bench/catalog.py` | `--speed vendor_limits vendor-import`; the saved speed of the class |

Untouched: `roplay/robot/safety.py`, `motion_gate.py`, `orchestrator/tools.py`, `sim/skills.py`, `rehearsed.py`,
`HARD_CEILING_RAD_S` / `g2math.HARD_CEILING` (still 2.0 for everything else), the NEAR cap, the speed classes, and
demo 1's paths.

## 4. The interlock

At the start of each play (`gesture_player.use_for_play`), read by getters. The vendor's limits are used only if:
1. `robot_play.yaml vendor_limits` is true;
2. the session is operator mode (`speed_policy.mode`: ROPLAY_OPERATOR_ONLY=1, no governor);
3. the profile has vendor limits, and the robot can read the contact detection and stream under them;
4. `get_collision_detection_config()` reads `is_enabled` true at sensitivity >= 2 (MEDIUM).

If all hold, the play uses `{"limits": "vendor", "joint_caps": {...}, "link_m_s": None}` and rehearses at
`vendor_limits`.

Otherwise it uses the session's own caps (operator: 1.5 rad/s, link 1.0, class `envelope`). The record carries
`speed.in_use.vendor = {"on": false, "why": ...}`. A vendor-class rehearsal is then refused with "...; the vendor's
limits are not in use: the vendor's contact detection is OFF". NEAR gets nothing added.

The same rule is enforced twice more on the Thor, independently:
- `RealG2.use_vendor_limits` refuses outside operator mode and above the profile's limits;
- `Servo.allow_vendor_caps` re-reads the contact detection itself and refuses if it is not ON at >= MEDIUM.

## 5. Durations (twin re-time, link limit off, vendor per-joint limits on)

Written to new folders: jobs `~/roplay_data/gestures/jobs_modular_core_vendor/` and `jobs_vendor_full/`, manifests
`registry_modular_core_vendor/` and `registry_vendor_full/` (real_ok false). The live `registry_modular_core_envelope`
and `registry_vendor` are untouched.

All 18 pass the gate: generation from every start, no contact, fidelity 0.97-1.00. As before, the vendor's arm
gestures refuse the table / tight / blocked scenes before moving, because their way in would cross the table. They
play in open space.

**The vendor's gestures** (whole file; recording / before = envelope class / after = vendor_limits):

| file | recorded | before | x rec | after | x rec | binds after | reached (rad/s, rad/s^2, hand m/s) |
|---|---|---|---|---|---|---|---|
| waveOneHand | 3.84 s | 6.30 s | 1.64 | **4.20 s** | 1.09 | acc | 3.36, 16.7, 2.66 |
| waveTwoHand | 5.46 | 7.65 | 1.40 | **6.10** | 1.12 | acc | 3.06, 17.1, 2.13 |
| bow_v1 | 5.79 | 8.65 | 1.49 | **6.25** | 1.08 | acc | 3.01, 19.1, 2.14 |
| bow_v2 | 5.17 | 5.85 | 1.13 | **5.20** | 1.01 | acc | 2.01, 16.4, 1.53 |
| nod | 4.80 | 4.80 | 1.00 | **4.80** | 1.00 | none | 0.63, 5.8, - |
| thinking | 6.58 | 8.25 | 1.25 | **6.60** | 1.00 | none | 2.62, 12.1, 2.34 |
| handRaise | 3.42 | 6.50 | 1.90 | **4.00** | 1.17 | acc | 3.92, 18.6, 2.10 |
| handShake | 9.04 | 9.05 | 1.00 | **9.05** | 1.00 | none | 0.98, 7.9, 0.93 |
| fistAndRaise | 5.49 | 7.45 | 1.36 | **5.75** | 1.05 | acc | 3.32, 19.5, 2.17 |
| idle_v1 | 11.43 | 11.45 | 1.00 | **11.45** | 1.00 | none | 0.90, 5.2, - |

Five of ten now play at the recorded pace (1.00-1.01x). The rest are 1.05-1.17x, held only by acceleration: the
model files say 17.44 rad/s^2 (j4 20), while the vendor's own recordings reach about 1.2x that (21-25). That is the
servo bound `mc_hal_app` logs (1.2 x model: arm 20.9, j4 24). Matching 1.0x everywhere would mean timing at that
bound instead of the model numbers. That is a decision for the user and is not taken here.

**Our gestures** (main phase played, as in vendor_envelope_1212.md section 6; before = envelope, after = vendor_limits):

| gesture | before | after | binds after | note |
|---|---|---|---|---|
| bow | 6.15 s | **5.30 s** | speed | the torso at its vendor 1.21 rad/s |
| nod | 2.75 | **2.30** | speed | = the person's clip (2.3 s); head at 2.37 rad/s, under its 2.5 |
| shake_head | 1.25 | **1.25** | acc | unchanged |
| thinking | 4.85 | **4.20** | acc | |
| wave (amp 0.5) | 2.60 | **2.50** | acc | hand 2.6 m/s |
| look_around_head | 23.30 | **17.80** | speed | head 2.3 rad/s |
| gangnam | 22.75 (amp 0.75) | **18.20 (amp 1.0)** | acc | the factory now picks the full size |
| gangnam_full | 23.70 (amp 0.65) | **23.70 (amp 0.95)** | acc | same time, a larger motion |

## 6. Robot-day steps (exact)

Order: after the agents finish, in the joint robot day. Operator at the hardware e-stop, nobody else in the room.

**Deploy:**
- the merged branch in `~/roplay_git` on the Thor (the console's usual update);
- the new registries copied over:
  `scp -r ~/roplay_data/gestures/registry_vendor_full ~/roplay_data/gestures/registry_modular_core_vendor agi@10.42.1.101:~/roplay_data/gestures/`;
- the console in its **operator** speed setting.

On the Thor, every command runs from `~/roplay_git` with:
`source ~/app/env.sh ~/app; export ROPLAY_DATA=/data/roplay; PY=$ROPLAY_DATA/venv/bin/python`.

1. **Contact detection ON at MEDIUM, read back.**
   - `$PY -m roplay.runtime.g2.vendor_safety show`: expect `"enabled": false, "sensitivity": 3, "checkout_timeout_ms": 5`
     and "vendor limits NOT allowed".
   - `$PY -m roplay.runtime.g2.vendor_safety on`: expect `read_back {"enabled": true, "sensitivity": 2,
     "checkout_timeout_ms": 10}` and "ON and read back".
   - `grep -h "SetCollisionDetectionConfig ok\|CollisionDetector\] config applied" /data/logs/latest/mc_hal_app.log.INFO.* | tail -2`:
     check `enable=true sensitivity=Medium` and note `dynamic_threshold`. The vendor runs true; the GDK cannot set it.
2. **Push test.**
   - Console: gate at START, dead-man held, no task running; the arm holds still where it is.
   - Run `$PY -m roplay.runtime.g2.vendor_safety watch 60`, then push the forearm gently by hand.
   - Expected: `TRIP (contact)` with the status read (error code, control_mode 3 -> 1, mode). Our gate is latched to
     STOP (the console shows STOPPED). Write down what the MC did: error set, mode 0, and whether it went back on its own.
   - To clear:
     1. take the hand away;
     2. `$PY -m roplay.runtime.g2.vendor_safety show`;
     3. if error_code is not 0: `$PY -m roplay.runtime.g2.vendor_safety clear`. It refuses unless our gate is at STOP
        and no process holds the arm. Expect "cleared";
     4. RESET in the console, as after any STOP.
   - "no trip seen" after a firm-but-gentle push: try once more. Then stop and report; do not raise the sensitivity
     without the user.
3. **Vendor waveOneHand at full pace, open space.**
   1. Console bench: `gestures_vendor_full / vendor_wave_one_hand`, rehearse in the twin, watch it, **Clear** it for
      the robot.
   2. Console: END SESSION (no other mover), START, dead-man held. The operator at the e-stop checks nothing is within
      ~1.2 m of either hand (the hand reaches 2.7 m/s).
   3. `ROPLAY_OPERATOR_ONLY=1 $PY -m roplay.runtime.g2.real_gestures ~/roplay_data/gestures/registry_vendor_full vendor_wave_one_hand --open`
   4. Expected lines: `[real] VENDOR LIMITS ON ...`, `[servo] VENDOR LIMITS: per-joint step caps ...`, and a RESULT
      with status "done". The record is `/data/roplay/gesture_play/<time>_vendor_wave_one_hand.json`, with
      `speed.in_use.limits` "vendor" and `vendor_safety.trip` null. Main phase about 4.2 s, plus about 3 s in and out.
   5. If it prints "the vendor's limits are not in use (...)": the interlock fell back and the reason is printed. It
      plays at the envelope pace (about 6.3 s).

**The undo:** `$PY -m roplay.runtime.g2.vendor_safety off`. It reads back `enabled false` (sensitivity 3, checkout 5,
as `on` found them), and every vendor-limits play falls back to the operator caps. A reboot does the same. To switch
the vendor's limits off in software regardless: `vendor_limits: false` in `configs/gestures/robot_play.yaml`.

## 7. For the demo-1 session

- `RealG2` gained `vendor_caps` (default None) and `use_vendor_limits()`. Only the gesture player calls it, and it
  turns it off in `finally`. With it off, `servo()` runs exactly as before: the same `step_violations`, link check and
  Servo session cap.
- `speed_cap.current_link_limit(robot)` returns None only while `robot.vendor_caps` is set.
- The vendor's contact detection is global: once ON (robot-day step 1), it also guards demo-1 motions until `off` or a
  reboot.
  - A contact trip during a pick would stop the arm and set an MC error; `g2common.health` then refuses the next
    RealG2 until `vendor_safety clear`.
  - The arm carries items with `set_payload` still 0 (vendor_assets_thor_1212.md #7), so a heavy item could false-trip
    at MEDIUM. Test a pick with contact detection on before the demo, or turn it `off` for demo-1 runs.
- The console bench's "robot caps" pre-check still uses the static operator numbers. The bench UI has no class picker
  for `vendor_limits`, so robot-day step 3 uses the `real_gestures` command instead.
