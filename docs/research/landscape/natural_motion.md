# Natural, fast, coordinated arm motion: diagnosis and landscape (2026-12-05)

Question: demo-1 arm motion looks "like one motor at a time, slow". Why, and what would make it
natural, coordinated and fast while keeping every pick "rehearsed in the twin, then replayed inside
the 100 mrad tube" and the 0.3 rad/s cap (now and when it is raised)?

## 1. Diagnosis from the recorded trajectories

Data: `~/roplay_data/thor_1205/roplay/a1/*.traj.json`. 13 full rehearsals (25 Hz, right arm 7 joints)
and 5 real runs (20 Hz measured), robot days 12-04 and 12-05. The scripts are in the session
scratchpad (`nm/an.py`, `nm/an2.py`, `nm/retime2.py`). "Leader" means the fastest joint at each sample.
"Cap-bound" means the time the same path would take if the leader always ran at 0.3 rad/s, with
infinite acceleration. It is the lower bound for this geometry.

| stage (median of 13 rehearsals) | now (s) | cap-bound (s) | now / bound | leader peak (rad/s) |
|---|---|---|---|---|
| reach (line to staging, then glide) | 21.8 | 8.7 | 2.5x | 0.20 |
| pre + grasp (TCP line at 0.08 m/s) | 1.9 | 0.7 | 2.5x | 0.225 |
| close (gripper steps + 0.8 s wait, arm still) | 3.0 | 0 | n/a | 0.00 |
| lift | 2.0 | 0.9 | 2.2x | 0.225 |
| carry (0.12 m/s) | 4.8 | 3.0 | 1.8x | 0.30 |
| lower / release / rise | 3.6 | 1.3 | 2.8x | 0.175-0.225 |
| retreat | 15.9 | 7.2 | 2.2x | 0.225 |
| way home (after retreat) | 28.5 | 9.6 | 3.0x | 0.15 |
| **whole pick -> bin -> home** | **~75-85** | **~31** | **~2.5x** | |

Whole-run statistics (all rehearsals agree within a few %):
- **Slow overall.** Mean leader speed while moving is 0.124 rad/s, 41 % of the cap. 34 % of samples are
  below 0.1 rad/s. Only 2 % are above 0.25 rad/s.
- **Many stops.** One run (125019) has 25 full stops below 0.01 rad/s. Every stage starts and ends at zero.
- **Very slow ramps.** The reach takes about 10 s to reach its 0.2 rad/s peak and about 10 s to come
  back down. Its acceleration is about 0.02 rad/s². That is the "slow" the user sees.
- **The joints do not move together (the "one motor at a time" look).** While moving, only 3.5 of 7
  joints move faster than 0.03 rad/s. Only 2.6 joints run within 50 % of the leader's speed. Leadership
  also hands over inside a single stage. In the reach, j1 and j3 lead for about 13 s, then the wrist
  (j5) takes over. In the carry, j4 leads, then j3 and j5 lead.
- **The torso is unused.** The body joints moved at most 3 mrad in every run, so there is no whole-body lean.
- **The real run copies the rehearsal's slowness.** Real reach, grasp, close and carry times are within
  2 % of the rehearsal. The real lift is +3.7 s (5.7 s against 2.0 s) in all 3 runs that got there.
  This is the hand-off between the pick and the discard tool, an extra stop the twin does not have.

What in the code causes it:
1. **One smoothstep over a whole move.** `stream_joint_path`, `servo_path`, `joint_glide`, `joint_move`
   and `move_tcp` all time the move as u²(3−2u). The peak speed is 1.5x the mean, and the whole move is
   one bell. A 23 s reach therefore spends about 10 s accelerating. Mean speed is limited to
   frac/1.5 × cap, so about 0.1 rad/s at `frac_vmax=0.5`.
2. **Speeds set below the cap.** `frac_vmax` is 0.5 for retreat, home, bring_in and replay. It is 0.6 for
   the reach (`REACH_FRAC_VMAX`, `ARM_FRAC_VMAX`). `servo_path` uses 0.7 × cap. TCP speeds are low:
   0.08 m/s for pre, grasp and lift, half that for a retry, 0.12 m/s for the line reach and carry, and
   0.05 m/s for place-lower.
3. **One function call per stage, each ending at rest.** The sequence is reach line → glide → pre →
   grasp → 0.25 s settle → close (2 mm steps, then `advance(0.8)`) → lift → carry → lower → release →
   rise → retreat → home. Most of these boundaries do not need a stop. Only the grasp landing gate
   (it measures the hand) and the gripper close really do.
4. **Phases inside the reach run one after another.** `line_reach` moves the hand along a line, then
   `joint_glide` reshapes the arm onto the planned pre-grasp. The leader changes from shoulder to wrist,
   and that is the "one motor, then the next" look.
5. **The real replay re-times the path.** `SimSkills._replay` streams the rehearsed samples through
   `stream_joint_path(frac_vmax=0.5)`, which applies another whole-path smoothstep. The rehearsal's own
   timing is thrown away.

Important for the fixes: `RealG2._check_tube` compares each command with the **nearest rehearsed pose,
whatever its time**. Re-timing the same geometry therefore cannot leave the tube. Only changing the
geometry, for example blending corners, needs a new rehearsal, and that is already how every pick works.

**Estimated gain: retime the same rehearsed paths** (velocity and acceleration time-optimal pass over
each recorded path, resampled every 0.03 rad; `retime2.py`). This is an estimate: the path-curvature
acceleration term is approximated, and the close is shortened to about 1 s in the "blended" column only.

| limits | stop at every stage | blended (stops only at close/release) | vs now (~75 s) |
|---|---|---|---|
| cap 0.3 rad/s, accel 0.5 rad/s² | 35-41 s | 32-37 s | **~2.1-2.3x** |
| cap 0.3, accel 1.5 | 31-38 s | 28-35 s | ~2.3-2.6x |
| cap 1.0, accel 1.5 | 17-19 s | 14-16 s | ~4.5-5x |
| cap 1.0, accel 3.0 | 14-16 s | 11-13 s | ~5.5-6.5x |

At the 0.3 cap, about 31 s is the floor for **these** paths. Going further needs shorter paths. The
leader joint travels about 2.6 rad in the reach and about 5 rad in retreat plus home. A ready pose
nearer the table, a direct reach that turns the wrist during transport, and a torso lean all shorten them.

## 2. Candidates (2025-2026)

| name | does | licence | maturity | Jetson Thor / CPU fit | link |
|---|---|---|---|---|---|
| **TOPP-RA** | time-optimal timing of a fixed path under joint velocity and acceleration limits (also torque, or a TCP-speed constraint you add); no jerk | MIT | stable, pip, used in MoveIt2/Drake | pure CPU, ms per path; runs on the Mac and the Thor | [github](https://github.com/hungpham2511/toppra), [paper](https://arxiv.org/abs/1707.07239) |
| **Ruckig** (Community) | jerk-limited, time-optimal, time-synchronised multi-joint trajectories from any start state, computed online at 1 kHz | MIT; intermediate waypoints run on a cloud API only, local waypoints need Ruckig Pro (commercial) | stable, pip, in MoveIt2 | CPU, microseconds per call | [github](https://github.com/pantor/ruckig), [RSS'21](https://arxiv.org/abs/2105.04830) |
| TOTG (Kunz & Stilman) | time-optimal timing along a path with circular blends at corners | BSD (MoveIt2) | stable | CPU | [MoveIt time parameterization](https://moveit.picknik.ai/main/doc/examples/time_parameterization/time_parameterization_tutorial.html) |
| Jerk-limited path traversal (2024) | third-order (jerk) path tracking, benchmarked against TOPP-RA | paper | research | CPU | [arXiv 2407.13423](https://arxiv.org/abs/2407.13423) |
| **cuRobo v2** | GPU IK, collision-free planning and B-spline trajectory optimisation (smooth, time-optimal seed fitting, whole-body / humanoid kinematics, depth to ESDF) | Apache-2.0 (v2) | v2 is a 2026 rewrite with a new API (v1 pinned at v0.7.8) | about 100 ms median plans reported on AGX Orin (v1); Thor untested; needs G2 collision spheres | [github](https://github.com/NVLabs/curobo), [site](https://curobo.org) |
| Drake KinematicTrajectoryOptimization | B-spline optimisation for minimum time or length under velocity, acceleration, jerk and collision limits | BSD-3 | stable | pip wheels for x86/macOS only; aarch64 Linux by tarball | [drake](https://drake.mit.edu/installation.html) |
| VAMP | SIMD sampling-based planner, microsecond plans | open source (check the licence) | research, active | ARM NEON supported | [github](https://github.com/kavrakilab/vamp), [ICRA'24](https://arxiv.org/abs/2309.14545) |
| Minimum-jerk reach model | bell-shaped human hand speed; transport and grip overlap in reach-to-grasp | theory | classic | trivial | Flash & Hogan 1985, J. Neurosci. 5(7) |
| HL-IK (2025) | elbow prior learned from human motion (AMASS) added as an IK cost | paper | research | CPU (IK cost term) | [arXiv 2509.20263](https://arxiv.org/abs/2509.20263) |
| Learned policies (RLDX-1 style VLA, diffusion/ACT) | continuous action chunks with human timing learned from demos | internal / various | in progress elsewhere in roplay | GPU | (internal: `~/rlwrld-ro` on the 5090) |

We already have mink IK (null-space elbow shaping), RRT plus shortcut, Bezier corner blends, and
`roplay.robot.safety` per-tick checks. Nothing above replaces these. The top two candidates only
change **timing**.

## 3. Ranked recommendations

1. **Time-optimal re-timing in the rehearsal, and real replay at the rehearsed timing.** Cheapest
   change, biggest gain.
   - Replace the whole-move smoothstep in `stream_joint_path`, `servo_path` and `joint_glide` with
     TOPP-RA over the same path: per-joint speed ≤ 0.95 × cap, per-joint acceleration ≤ A (start at
     about 0.5 rad/s² and measure; `arm_response.py` is a natural place).
   - Make the ends jerk-limited (Ruckig as a 100 Hz filter, or fit a jerk-bounded spline) so that each
     move ramps over about 0.3-0.6 s, not about 10 s. This keeps the human-like bell at the ends with a
     fast middle.
   - For a real pick, stream the rehearsal's `(t, q)` samples **by time** instead of re-timing them in
     `_replay`. `Servo.clock()` already pauses and resumes a time-indexed path.
   - Expected: **about 2x at the 0.3 cap** (75 → about 35-40 s). The tube is unaffected (same geometry).
     Low risk.

2. **One continuous motion per phase.** Natural look plus 10-15 % faster.
   - Approach: reach + glide + pre + grasp as one path.
   - Transport: lift + carry + lower.
   - Return: rise + retreat + home.
   - Concatenate the rehearsed joint sets, blend corners (the existing `_blend`, or TOTG/Ruckig-style
     blends), and time the whole phase once.
   - Slow down only near contact. Add a TOPP constraint "TCP speed ≤ f(clearance to the item)" instead
     of a separate 0.08 m/s stage. The hand then decelerates into the grasp as a human's does.
   - Keep true stops only for the measured landing gate and the gripper close. Also start the next tool
     without waiting (the real +3.7 s pick → discard gap).
   - The geometry changes, so it is rehearsed as usual.

3. **Overlap the gripper and wrist with the transport, as a human does.**
   - Turn the wrist to the grasp orientation along the **whole** reach. Plan the reach in joint space
     straight to the pre-grasp, or seed the line's IK with the final shape, instead of a line followed by
     a reshaping glide. This removes the shoulder-then-wrist hand-over.
   - Pre-shape during the approach (it already opens during the reach).
   - Shorten the 3.0 s close: the 2 mm steps plus `advance(0.8)`. Close fast to just above the expected
     stall, then step. The gain depends on the gripper.

4. **Shorter paths: a ready pose and the torso.**
   - Use a "relaxed but forward" ready pose between picks.
   - Return to it in one blended move. The home tail is now 28 s, the single biggest stage.
   - Allow a small torso lean for far items so the arm's joints travel less (A3 already plans this).
   - Expect up to a further 20-30 % at any cap. Judge it on twin renders, per the natural-motion note.

5. **Optimisation planners, when path quality becomes the bottleneck.**
   - cuRobo v2 on the Thor: Apache-2.0, GPU, whole-body. It needs a G2 sphere model and a Thor build check.
   - Drake KinematicTrajectoryOptimization offline on the Mac.
   - Either gives minimum-time, jerk-bounded, collision-free B-splines for whole phases. It is overkill
     until items 1-4 are done. The 31 s floor shows that timing, not planning, is today's problem.

6. **Learned human priors (later, data-driven, in line with "no hand-tuned grasps").**
   - An HL-IK-style elbow and posture prior learned from human motion (AMASS, or our Ray-Ban captures).
   - Speed profiles fitted from human reach videos.
   - Eventually RLDX-1-style policy outputs. Always passed through the same rehearsal, re-timing and tube gate.

**With a raised cap.** Items 1 and 2 scale almost linearly until acceleration dominates. At 1.0 rad/s,
the estimate is about 14-19 s per pick (4.5-6x). Beyond that, the limits are the twin's fidelity at speed
(tracking lag: about 25 mrad behind the command at 0.3 rad/s today, likely more at speed; the tube checks
**commands**, so lag shows up as a twin-versus-real mismatch, not a tube trip), gripper time, and the
checks that need a still arm.

## 4. Integration sketch: rehearse, then replay inside the tube

```
twin (plan time, Mac or Thor CPU):
  geometry   : existing IK / line_reach / RRT+shortcut  -> joint waypoints per phase
  blend      : _blend corners; re-check clearance (as now)
  time       : TOPP-RA(vel <= 0.95*cap per joint, acc <= A, tcp_speed <= f(gap)) -> s(t)
  smooth     : jerk-limit the ends (Ruckig filter / spline)            -> q(t) at 100 Hz
  rehearse   : stream q(t) through robot.servo in the twin (same safety checks); record (t, q)
real (Thor):
  replay     : Servo streams the recorded q(t) by Servo.clock() (pause/resume already ramp)
  guards     : per-tick step cap (unchanged backstop) + tube check on commands (unchanged)
               + optional per-tick accel check in robot.safety; a global time-scale knob
               (e.g. 0.5x on the first robot day, then 1.0x)
  stops      : only at the landing gate and the close (measured checks)
```

Safety is unchanged in kind:
- The velocity cap is still enforced per tick by `Servo`.
- What runs is exactly what was rehearsed (same samples, same times).
- The tube is geometric, so it still holds.
- New: an acceleration limit (plus jerk at the ends), which the current code does not have at all. Its
  ramps are slow only because they are long.

## 5. Open questions

- What acceleration, jerk and tracking bandwidth do the G2 arms have through the GDK, and how does the
  lag grow with speed? This must be measured before choosing A. Does the GDK interpolate
  `control_period = 1.2/rate`?
- Will the user raise the cap, and to what? Does AgiBot impose its own per-joint limits?
- Can the landing gate measure the hand on the fly (deceleration plus a short dwell) instead of a full
  stop plus 0.25 s settle?
- What is the gripper close-time floor (OmniPicker speed against the stall-detection steps)?
- Pause/resume in the middle of a blended phase: confirm that `Servo.clock()` time-indexing with the
  re-timed path stays inside the tube after a reanchor.
- Does a trapezoidal middle section at the cap look "robotic"? A/B the twin renders (jerk-limited
  trapezoid against a minimum-jerk bell of the same duration) before the robot day.
- cuRobo v2: build on JetPack 7 / Thor, and the effort to make a G2 sphere model.

Sources: [TOPP-RA](https://github.com/hungpham2511/toppra) · [TOPP-RA paper](https://arxiv.org/abs/1707.07239) ·
[Ruckig](https://github.com/pantor/ruckig) · [Ruckig waypoints doc](https://docs.ruckig.com/md_pages_2__intermediate__waypoints.html) ·
[Ruckig paper](https://arxiv.org/abs/2105.04830) · [cuRobo](https://github.com/NVLabs/curobo) · [curobo.org](https://curobo.org) ·
[cuRobo Orin timing](https://developer.nvidia.com/blog/cuda-accelerated-robot-motion-generation-in-milliseconds-with-curobo) ·
[Drake install matrix](https://drake.mit.edu/installation.html) · [Drake binaries](https://drake.mit.edu/from_binary.html) ·
[VAMP](https://github.com/kavrakilab/vamp) · [VAMP paper](https://arxiv.org/abs/2309.14545) ·
[jerk-limited traversal](https://arxiv.org/abs/2407.13423) · [HL-IK](https://arxiv.org/abs/2509.20263) ·
[MoveIt time parameterization](https://moveit.picknik.ai/main/doc/examples/time_parameterization/time_parameterization_tutorial.html) ·
Flash & Hogan, "The coordination of arm movements", J. Neurosci. 1985.
