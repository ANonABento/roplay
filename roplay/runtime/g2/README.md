# runtime/g2 — onboard AgiBot G2 layer

Runs **on the G2's Thor** against the vendor GDK. Robot facts and the test order:
[`docs/g2_robot.md`](../../../docs/g2_robot.md).

```bash
# from the laptop (robot at 10.42.1.101)
tar cf - -C roplay/runtime g2 | ssh agi@10.42.1.101 'mkdir -p ~/roplay_g2 && tar xf - -C ~/roplay_g2'
ssh agi@10.42.1.101
cd ~/roplay_g2/g2 && source ~/app/env.sh && python3 -u probe.py
```

These are standalone scripts (`from g2common import ...`, run from this directory). Pure numbers and
math live in `g2math.py` (no GDK import, so it loads on the Mac); `g2common.py` re-exports them and
adds the GDK helpers. `tests/test_embodiment.py` checks `g2math` agrees with
`configs/robots/agibot_g2_omnipicker.yaml`.

| Script | Moves? | What |
|---|---|---|
| `probe.py` | no | TF frames, head camera intrinsics/extrinsics, EE poses, enum names, interaction status, GPU tooling |
| `gpu_gate.py` | one wrist joint, ±0.08 rad | sine with and without GPU load; loop lateness, tracking error, health. Build the load: `/usr/local/cuda/bin/nvcc -O2 -cudart shared -o /tmp/gpu_burn gpu_burn.cu`, then `--load-cmd "/tmp/gpu_burn {secs} 64"` |
| `gripper.py` | gripper | `set <rad>` / `close-log`; 0.0 closed (squeezes), −0.785 open |
| `ee_nudge.py` | one arm, ≤ 5 cm | vendor `end_effector_pose_control` (50 Hz, whole-body IK); aborts if the waist drifts |
| `cam_snap.py` | no | one head color JPEG + Z16 depth (.npy, preview .png) + joints |
| `cam_fk.py` | no | head camera pose in base_link from URDF FK + vendor extrinsic; draws the flanges on a live frame |
| `character.py` | head (nod) | `tts`, `led`, `nod`; never changes persistent language/volume settings |

`g2common.Servo` safety: starts from measured joints, clamps to reported limits minus
0.035 rad, elbow j4 ≤ −0.1, ≤ 0.3 rad/s per joint, `enable_low_latency` off. Every moving script
checks `health()` (motion-control / HAL / joint error codes, e-stops) and stops on the first
problem.
