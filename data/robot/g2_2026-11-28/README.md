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
