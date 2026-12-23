# Base motion debug, 12-08

Why the G2's base refused `Pnc.relative_move` on 12-08, and a safe test plan to get it moving again.
Nothing was moved or changed on the robot for this note. It only used log reads and GDK getters.

## Short answer

1. **Most likely cause (strong evidence): both LEFT traction (drive) motors were faulted.**
   `idx112_chassis_lwheel_front_joint2` and `idx122_chassis_lwheel_rear_joint2` had error
   **65533 (0xFFFD)**. That error started on **12-05 17:04:48** (left-front first reported code
   **15**). It stayed through the 12-08 03:49 boot and was still there when we tried to drive at
   06:39. A set-wheels command (`BtFourWheelSetCmd`) can't finish with dead motors. So the move
   failed, the cancel failed, and the "back to idle" tree (`TO_PARKING`) failed too. The task
   manager was then stuck between states. Every new task (ours or the handheld remote's) got
   *"Task is not in IDLE, FAIL, SUCCESS or CANCELED state"*. This is the "task not in idle" message
   on the vendor console, and the GDK raises it as `RuntimeError: RelativeMove failed`.
2. **The 06:52/06:54 restart cleared the wheel fault.** Boot 29 and the current boot 30 (12:13)
   have clean traction motors. In boot 29 the handheld remote drove fine (`set cmd success`).
   **Our code has not tried a move since that restart.** So "a failed relative_move brings the stuck
   state back" isn't shown for 12-08. That pattern is from 11-28/11-30, and it was a different
   failure ("collision wait time exceeded"), covered below.
3. **The pedal fault is very likely unrelated.** `emergency_stop_pedal_fault_state=1` is still set
   now, yet the chassis is healthy: all motor power rails are on and `chassis_error=0`. Also,
   power_manager logs *"fail to receive estop signal, timeout! transit to power full idle state (to
   function)"* on **every** boot, including the boots where driving worked. Our reading: the
   e-stop pedal input expects an optional wireless/foot e-stop accessory that isn't paired or
   connected. The power manager times out and goes to full power anyway. This is not confirmed by
   AgiBot. Ask them (questions at the end).
4. **Now (12-08 13:10, read-only):** the PNC task is idle (`id 0, state 0, type 0`). Motion control
   has no error. `whole_body.chassis_error=0`. All chassis power rails are on (left/right traction +
   steering = 1). **The charger is plugged in and charging (50.5 V, 14.8 A). Battery is 28-29 %.**
   The charger alone blocks our own drive path (`g2base.not_ready`), so unplug it before any test.

## Evidence

Vendor logs are in `/data/logs/bootNNNNNNNN/` on the Thor. Times are Thor local time.

| boot | span | traction motors at init | base result |
|---|---|---|---|
| 27 | 12-05 08:18 to 17:23 | ok | **17:04:48 `idx112 ... fault code : 15`**, then idx112 + idx122 = 65533 (~1100 times) |
| 28 | 12-08 03:49 to 06:52 | **idx112, idx122 = 65533 at init** (`hal_lowerlimb`, fourwheel_chassis.cpp:911) | ~10,900 times "Joint [...joint2] error_code: 65533" + "wheel state is invalid". 06:38:21 "start clear chassis error" -> **"clear chassis error failed."** Our 06:39-06:42 moves and the remote's 06:44-06:51 tasks all failed |
| 29 | 12-08 06:54 to 11:28 | clean (only the usual one-off steering 65533 at init, then "chassis motor fault disappeared") | 06:54:57 remote_control: `TO_OPTIMAL ... set cmd success`, ran, cancelled cleanly, `TO_PARKING ... success` |
| 30 | 12-08 12:13 to now | clean | no base tasks yet |

- `~/app/conf/hal/fourwheel_chassis_config.yaml`: `joint2` = **traction**, `joint1` = steering.
  The fault manager logs these joints as `pos=HLS_DRIVE` and says *"Skip publishing unknown fault
  code: code=0xFFFD"*. So the vendor's own fault table (`conf/hal/fault_codes.yaml`) has no entry
  for it, and the fault never reaches the GDK fault list.
- Both faulted motors are the **left** traction pair. `ChassisPowerState` has a separate
  `chassis_left_traction_motor_power_state` rail. One left-front fault (15), then both left motors
  going 0xFFFD (which looks like "no reply"), points to the left traction power rail or that pair's
  bus dropping. This is a guess; ask AgiBot.
- It happened while the base was idle. At 12-05 17:04 there was no nav task, and our voice session
  had ended at 17:01. **Our code didn't cause it.**
- The 03:49 boot came up with the fault still latched. That boot probably didn't power-cycle the
  wheel drives (a Thor/software restart, or the chassis board kept power from the charger). The
  06:52 restart did clear it. If that one was a full power-off, that's the reliable fix.
- Our 06:39:42 move (`quark_navigation`, boot 28):
  `relative_move: task is running` -> planner OK (`DirectOdom`, path to (-0.10, 0)) ->
  `BtFourWheelSetCmd: cmd = TO_OPTIMAL` -> `OptimalServo: wheel state is invalid` -> our 10 s
  timeout cancels -> `set cmd failed` -> `TO_PARKING` -> `set cmd failed` ->
  `tree to_idle finished with failure` -> `Failed to cancel task`. The next request then gets
  `Task is not in IDLE, FAIL, SUCCESS or CANCELED state, requeset: 2, current: 2`, and the GDK raises
  `RelativeMove failed`. This matches the console log (`/data/roplay/console.log`, 06:39-06:42).
- GDK states: 0 idle, 1 starting, 2 running, 3 pausing, 4 paused, 5 resuming, 6 cancelling,
  7 cancelled, 8 failed, 9 succeeded. Types: 0 idle, 1 point nav, 2 high-precision nav, 3 remote
  control, 4 relative move, 5 path nav (GDK docs, `Pnc.get_task_state`). The stuck state was
  **6 (cancelling)** with the cancel tree failed. Only a restart of the nav stack or a power cycle
  gets out of it.

### What our code can and can't see

- `g2common.health()` checks the arms, waist, lift, neck and end effectors. It does **not** check
  `get_whole_body_status()['chassis_error']`. `get_joint_states()` has no chassis joints. So
  `drive.py` / `g2base` had no idea the wheels were dead and sent the move anyway.
  **Fix (not made here):** in `Base.not_ready()`, refuse when `chassis_error != 0`, when any
  traction/steering power rail is 0, or when the task state isn't 0/7/8/9. Whether `chassis_error`
  actually goes non-zero on 0xFFFD is **unverified** (the fault manager skips that code). The task
  state check is the safe catch-all.
- Our 10 s "no result" cancel fires before the vendor's 30 s set-wheels timeout. With healthy wheels
  that's harmless: boot 29 cancelled a running task cleanly. With dead wheels it just shows the
  stuck state sooner.

### The 11-28 / 11-30 failure is different

That was `StabilizationControllerOdom` "collision detected" -> "collision wait time exceeded"
(error 350004), with healthy wheels. Its causes are the collision checker's sphere model including
the arms, the unlocalized costmap, and people nearby (`docs/g2_robot.md` "Base driving"). If a
test below fails with *that* message, it's the collision issue, not the wheels.

## Read-only checks (safe any time)

Run on the Thor. Getters only, no commands sent:

```bash
source ~/app/env.sh ~/app && /data/roplay/venv/bin/python - <<'EOF'
import agibot_gdk as g, time
assert g.gdk_init() == g.GDKRes.kSuccess
r, p = g.Robot(), g.Pnc(); time.sleep(1.0)
t = p.get_task_state(); print("task id/state/type/msg:", t.id, t.state, t.type, repr(t.message))
c = r.get_chassis_power_state()
for k in ("charge_plug_insert_state", "emergency_stop_pedal_state", "emergency_stop_pedal_fault_state",
          "chassis_power_board_state", "chassis_power_board_fault_state",
          "chassis_left_traction_motor_power_state", "chassis_right_traction_motor_power_state",
          "chassis_left_steering_motor_power_state", "chassis_right_steering_motor_power_state"):
    print(k, getattr(c, k))
print("soc:", [round(b.battery_soc, 1) for b in c.battery_states])
print("chassis_error:", r.get_whole_body_status().get("chassis_error"))
print("motion_control:", r.get_motion_control_status().error_code)
g.gdk_release()
EOF
```

Wheel-motor faults (these are only in the vendor logs):

```bash
B=$(ls -d /data/logs/boot* | tail -1)
grep -a "fourwheel_chassis" $B/hal_lowerlimb.log.INFO.* | grep -aE "fault code : [1-9]|disappeared|clear"
grep -aE "error_code: [0-9]+|wheel state is invalid" $B/quark_navigation.log.INFO.* | tail -5
grep -aE "quark_task_service_node|BtFourWheelSetCmd|tree .* finished|collision" $B/quark_navigation.log.INFO.* | tail -20
```

**Go** only when all of these hold:
- the task state is 0 (or 7/8/9)
- `charge_plug_insert_state` is 0
- all four traction/steering rails are 1
- `chassis_error` is 0
- `hal_lowerlimb` shows "chassis motor fault disappeared" with no later `fault code : <non-zero>`
- `quark_navigation` has no `error_code: 65533` / "wheel state is invalid" lines after boot

## Test plan (the user runs it, remote in hand)

Do it in order and stop at the first failure. After **every** step, run the read-only checks and the
`tail -20` nav grep above. Clear space: ≥ 1 m around the chassis, nobody within ~1.5 m except the
operator at the e-stop. Arms in the tucked/start pose.

0. **Before anything:** battery ≥ 25 % (it's 28 % now; charge to ≥ 40 % first if you can).
   **Unplug the charger** and confirm `charge_plug_insert_state=0`. Run the go checks. If the wheels
   show faults, do a **full power-off** (main switch off, wait ~30 s, on; not just a Thor reboot),
   wait ~4 min for services, and check again.
1. **Vendor remote, ~10 cm forward and back, slowly.** This proves wheels, power and the task
   manager. Afterwards the task state must be back to 0/7/9. In the nav log you should see
   `TO_PARKING ... set cmd success` and `tree to_idle finished with success`. If the remote fails,
   stop: it's vendor-side (step 6).
2. **Release the remote.** Its task has to end first: the task state must read 0/7/9, not 2.
   A running remote_control task blocks ours.
3. **Our smallest relative move, through the console's drive (same `g2base` path): -5 cm (back)**,
   or `base_move.py <out> back5 --dx -0.05`. Moves under ~1 cm are ignored, so 5 cm is the useful
   minimum. Expect ~5-10 cm of travel (known overshoot). Check the nav log: `relative_move: task is
   running` -> `set cmd success` -> controller runs -> `TO_PARKING ... success`, final state 9.
   - `RelativeMove failed` right away: read the task state. If it's 2 or 6, a task is still active.
     Wait for the remote/old task to end. Don't loop retries.
   - "collision wait time exceeded": the 11-28 collision issue. Clear the area, tuck the arms, step
     back, try once more. If it fails again, restart, and report it to AgiBot.
   - "wheel state is invalid" / 65533: the traction fault is back. Stop and power-cycle. Grab
     `hal_lowerlimb` and `quark_navigation` from that boot for AgiBot.
4. **+5 cm forward, then a 15° turn**, one at a time, checking between each.
5. **Velocity mode (optional, only if relative moves fail and the remote works):**
   `request_chassis_control(0)`, then `move_chassis(Twist(linear.x=0.05))` at 10 Hz for 1 s, then 0.
   Per the 11-28 config this controller runs **without a collision check**, so only do it with
   someone on the e-stop and nothing within 1 m. Not wired into our gate. Hand-run only.
6. **Ask AgiBot** if the left traction fault comes back, or if steps 1/3 fail with healthy-looking
   rails.

## Questions for AgiBot support

1. What do traction motor fault **15** and **0xFFFD (65533)** mean on G02 traction motors (traction
   fw 2026.321.301, steering 1.14.09, power board sw 0.1.13)? On 12-05 17:04:48 the left-front
   traction motor reported 15 while idle. Then both left traction motors reported 0xFFFD, which
   survived a restart and couldn't be cleared ("clear chassis error failed"). Is that the left
   traction power rail, the bus, or the motor? Is a hardware check needed?
2. What clears a latched chassis motor fault without a full power cycle? Does `Robot.clear_hal_error()`
   cover the chassis motors (the docs mention only head/waist/arm)?
3. Does a restart with the charger plugged in keep the chassis motor drivers powered, so faults
   survive it?
4. `emergency_stop_pedal_fault_state=1` on every boot, and power_manager logs "fail to receive estop
   signal, timeout! transit to power full idle state". Is this the optional wireless e-stop / foot
   pedal accessory, not paired or not fitted? Does it limit base motion in any mode? How do we pair
   or disable it?
5. When the cancel/`to_idle` tree fails, the task manager stays in cancelling (6) and refuses every
   task, including the handheld remote. Is there an API or service call to reset the task manager
   without a reboot?
6. Can `RelativeMove`'s collision check use a chassis-only footprint (`collision_chassis_only`)? The
   arm spheres are set up for the `o10_t2` hand, and we use the OmniPicker. This is the separate
   11-28 "collision wait time exceeded" issue.

## Web

The public G2 manual and quick start describe the soft (app) and hard (back button) e-stops. The
hard one cuts actuator power, and recovery can take minutes. No public source covers the GDK
`relative_move` task errors or the 0xFFFD wheel code. Our local GDK docs
(`~/roplay_data/visit_1128/gdk/gdk/site`) are the best reference. Sources:
[G2 User Manual](https://cdn.robotshop.com/media/A/Agb/RB-Agb-09/pdf/AgiBot-G2-User-Manual.pdf),
[G2 Quick Start](https://cdn.robotshop.com/media/A/Agb/RB-Agb-09/pdf/AGIBOT-G2-Quick-Start-Guide.pdf),
[AimDK navigation (A2, similar PNC task model)](https://open.agibot.com/docs/en/aimdk/a2/v1_3/dev_guide/07-08-navigation).
