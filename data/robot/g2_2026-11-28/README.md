# G2 snapshot, 2026-11-28 (robot standing still, read-only GDK 4.1.5 calls)

Taken with `roplay/runtime/g2/twin_snapshot.py`'s calls; the twin tests (`tests/test_twin_vs_robot.py`)
check the twin against these files.

| File | What |
|---|---|
| `pose_tf.json` | all joint positions + the robot's TF tree from base_link (60 frames), same instant |
| `sensor_extrinsics.json` | factory sensor mounts, `TF.get_tf_from_sensor` ("XToY" = pose of X in Y) |
| `camera_intrinsics.json` | `Camera.get_camera_intrinsic`: fx fy cx cy + distortion (OpenCV k1 k2 p1 p2 k3 ...) |
| `lidar_static.npz`, `lidar_meta.json` | 5 sweeps per Livox Mid-360 (raw bytes: x y z f32, reflectivity u8, tag u8, timestamp u64; 22 B/point; sensor frame) |
| `efforts_static.json` | joint positions + torques (`effort`, N*m) averaged over 1 s at rest, grippers on |
| `arm_ident_samples.npz` | AgiBot's arm identification recordings of this unit (no gripper; 2026-08-24), filtered, every 10th sample (100 Hz): q, qd, qdd, tau per arm |
| `head_color.jpg`, `head_depth.npy`, `*_wrist_color.jpg`, `views_meta.json` | one frame per camera + joints at capture (wrist depth: none sent) |

The robot stood in an office, torso bent forward, both arms raised in front.

## Evening additions (2026-11-28)
- `arm_resp_1128_{right,left}.npz` -- `runtime/g2/arm_response.py`: per arm joint (one at a time),
  hold 1 s, sine +-0.04 rad at 4 s and 2 s periods, step +0.03 rad and back; 100 Hz servo, joint
  states at 50 Hz (t, cmd, q/qd/effort of all 7). Tracking p50 3-4 mrad, no errors, waist still.
  For the twin's joint friction + impedance (calibration item 5).
- `gripper_can_1128.log` -- right OmniPicker on an empty 66 mm can (`gripper.py`, `gripper_steps.py`):
  touches at ~67 mm on the tip scale; holding a target inside the can winds the effort up to the
  max (~22) within ~1 s and dents an empty can; a round can held in the air gets pushed out even
  at the touch point. Effort is not a clean contact signal (it also winds up with no contact when
  the position sits ~0.5 mm off target; position readback steps ~0.6 mm). Judge grips by width.
- `snap_b/` -- second `twin_snapshot.py` after the robot was moved back ~0.5 m: LiDAR points that
  stay put in base_link between the two spots are the robot's own body (~10 % of each sweep).
- `base/` -- first base moves from our code (`runtime/g2/base_move.py`, `Pnc.relative_move`, 10 cm
  back): both tries refused with task state 2 -> 8 "collision wait time exceeded!" after 6-10 s; the
  base did not move (odom 1 mm). Second try had >= 30 cm clear around the chassis (`snap_c/`: the
  only near points are the robot's own arms/body), so not the table. Suspects: arms out in front
  (outside the footprint) seen as an obstacle, ultrasonic/ToF, or nav needs Pad relocalization
  first. Odometry works (TF `odom`, showed the hand push of ~0.29 m). `cancel_task` needs the
  task id. Charger must be unplugged (`charge_plug_insert_state`).
