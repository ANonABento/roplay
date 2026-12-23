# Vendor vs our gestures: what makes AgiBot's waves look natural (12-12)

**Sources.** The vendor files, read-only, from the Thor at `~/app/conf/task_manager/guangtie/{waveOneHand,waveTwoHand,nod,thinking}`. They are 100 Hz rows; the sha256 of each matches the local copy in `~/roplay_data/gestures/vendor_src/guangtie/` (waveOneHand 96e4bb24…). They were read with `roplay.factory.gesture.vendor.read`. Ours: `registry_modular_core_envelope/{wave,nod,thinking}`, rehearsed with `roplay.factory.bench.run` (scene `open`, start `reference`, class `envelope`). I used the plan the skill commanded, tick by tick, including its ways in and out. Wave defaults: 2 cycles, amplitude 0.5. Forward kinematics come from `data/twin/g2/mj4.0.1/g2.xml`; "hand" means `right_tool_tcp` and "elbow" means `arm_*_link4`. Velocity and jerk were computed after an 8 Hz zero-phase low-pass. The scratch scripts, `metrics.json` and the plot are in `/private/tmp/claude-501/s/651001242179/scratchpad/`; the plot is `vendor_motion/wave_compare.png` (hand height, hand speed, front-view path, joints).

## Comparison

| | vendor waveOneHand | vendor waveTwoHand | **ours wave** |
|---|---|---|---|
| Total / moving time | 3.84 / 2.76 s | 5.46 / 4.35 s | **7.94 / 7.5 s** |
| Raise (to 80 % height) · up · lower | 0.51 · 1.32 · 0.93 s | 0.63 · 2.52 · 1.20 s | **1.5 (3.03 s joint-line way in) · 2.53 · 2.38 s way out** |
| Cycles, period | ~1.5, 0.88 s | ~3.5, 0.72 s | 2, 1.27 s |
| Interior stops (speed < 3 % of peak) | 0 | 0 | **2 (0.41 s), at the stage seams** |
| Hand-speed shape | bell to 2.8 m/s, dips never reach 0 | bell to 2.15 m/s | **flat 0.35 m/s plateau, stop, 0.64 m/s cycles, stop, plateau** |
| Peak joint speed | 3.79 rad/s | 3.53 rad/s | 1.28 rad/s (ways in/out 0.38) |
| SPARC / LDLJ (higher is smoother) | −2.25 / −11.4 | −3.0 / −13.1 | −2.56 / −14.1 |
| RMS / peak arm jerk | 92 / 405 rad/s³ | 86 / 430 | 13 / 127 (slow, not smooth) |
| Hand travel (z) | 0.61 → 1.60 m (from hanging) | 0.62 → 1.63 m | 0.96 → 1.45 m (from crouch, hands forward) |
| Hand vs shoulder (up) | +0.24 m up, **+0.44 m forward**, in line with the shoulder | +0.27 up, +0.44 fwd | +0.27 up, **+0.10 fwd, 0.15 m outboard** |
| Elbow vs shoulder | −0.19 m, outboard, forward | −0.20 m | −0.22 m, under the hand (forearm 75° vs vendor 50°) |
| Oscillation direction (PC1 of hand) | **lateral** (y 0.85) | lateral (y 0.97) | **diagonal fore-aft** (x 0.76, y 0.64) |
| Hand / elbow oscillation RMS | 143 / 15 mm (pivot at the elbow) | 82 / 17 mm | **50 / 14 mm** |
| Who carries the oscillation | j3 0.19, j4 0.25, j5 0.33 (upper arm, elbow, forearm) | j3 0.31, j4+j5 0.32 | **wrist j5–j7 0.63** |
| Palm normal facing forward (abs x) | **0.96** | 0.92 | **0.72** (≈43° to the side) |
| Wrist bend during the wave | 27° ± 4° (rigid) | 13° ± 6° | 39° ± 5° |
| Secondary motion | head 0.03–0.05, waist 0.004–0.013, idle arm ≤ 0.30 rad | waist ≤ 0.057 | **none (all other joints frozen)** |
| Start / end | canonical upright stance, arms hanging; end = start | same pose (to 1 mrad) | the demo crouch; start = end |

Nod: the vendor's is 4.8 s, head pitch only, 0.23 rad (13°) range, 3 dips of about 1.3 s each, peak 0.63 rad/s, no stops. Ours is 8.0 s, with a 2.5 s way in and a 2.75 s way out at 0.38 rad/s, a **0.92 rad** pitch range plus 0.3–0.38 rad of yaw and roll, peak 1.38 rad/s, and 3 stops.
Thinking: the vendor's is 6.6 s and holds the hand at the chin (5 deliberate holds, 0.67 s in all). Ours is 13.0 s, of which **6.5 s is the way out** at 0.38 rad/s, because it has to undo 2.24 rad of j5.

**Signs of capture.** The data points to captured human motion (mocap or teleop) that was then cleaned up; it was not keyframed:
- no sample repeats exactly, and joints that should be still drift by about 3 µrad per sample;
- moving joints carry a 0.12–0.18 mrad noise floor, 10× ours;
- the first row is already moving (0.05–0.09 rad/s);
- in the two-hand wave the arms are not mirrors of each other: velocity correlation 0.69–0.96, the left arm leads by 10–50 ms, and the ranges differ by up to 40 %;
- the waist and the idle arm move a little.

The waist micro-motion makes whole-body mocap slightly more likely than VR teleop. After capture, every clip was blended into one shared start/end stance. The nod is head-only, and 86 % of its samples repeat exactly, so it may be keyframed.

## Why the vendor wave looks better

1. **It is one continuous motion.** The raise and lower are part of the performance and follow a bell-shaped speed profile, and the speed never drops to zero inside the gesture. We cut out the person's own raise and lower (span `main`) and replace them with rest-to-rest joint-line ways in and out at 0.38 rad/s. The result has constant-speed plateaus and two full stops, and the ways take 5.4 of our 7.9 s.
2. **Speed and tempo.** The vendor raises the hand 1 m in about 0.5 s (peak 3.8 rad/s, 2.8 m/s) and finishes the gesture in 3.8 s. Ours peaks at 1.28 rad/s (cap 1.5, link limit 0.98 m/s), and its cycles are played at 2.06× the source's period.
3. **Posture and palm.** The vendor's hand is high and in front of the shoulder with the palm square to the viewer (0.96), the forearm at about 50° and the elbow out. Ours sits beside the shoulder, the forearm is near vertical, and the palm faces about 43° sideways. This supports the user's orientation hypothesis: the vendor sets the palm once during the raise (forearm j5 about −1.3 rad, j7 about −0.5) and keeps the wrist rigid.
4. **The right joints oscillate.** The vendor's wave is a lateral windshield wiper pivoting at the elbow: hand-to-elbow oscillation ratio 10:1, carried by j3, j4 and j5. Ours is mostly a wrist flap with a fore-aft component, at a third of the amplitude (default amplitude 0.5×).
5. **The body is alive.** The vendor has small head, waist and idle-arm motion, and its upright stance raises the shoulder by 16 cm. Ours freezes every joint the gesture does not use, from the demo crouch.

## "Good motion" criteria to enforce

These are for the clip factory gate and the character controller. The vendor values are the targets.
- **No interior stops:** between the first and last movement, joint-space speed stays at or above 3 % of its peak, except for holds the gesture declares. Ways in and out are blended into the clip; there are no rest-to-rest seams.
- **Bell-shaped transport:** each raise or lower has a single-peaked hand speed. Less than 20 % of a transport may be spent above 90 % of its peak speed (no plateau). Whole-gesture SPARC ≥ −2.5 and LDLJ ≥ −12.5. Use these dimensionless measures, not raw jerk, which grows with speed.
- **Wave timing:** raise ≤ 0.8 s; 1.5–3.5 cycles at 0.7–0.9 s each; the lower takes 1.5–2× the raise; total 3.5–5.5 s. Nods are 3 dips of 0.2–0.3 rad at about 1.3 s each.
- **Wave geometry:** hand at least 0.2 m above and 0.3 m in front of the shoulder; elbow 0.15–0.25 m below the shoulder and outboard; oscillation PC1 |y| ≥ 0.8; hand oscillation RMS ≥ 80 mm with an elbow pivot ratio ≥ 5; j3 + j4 + j5 carry at least 60 % of the oscillation and the wrist joints j6 + j7 at most 25 %.
- **Wrist and palm:** palm normal toward the addressee at ≥ 0.9; hand pointing up (approach z ≥ 0.85); wrist bend varies ≤ 15° during the oscillation.
- **Secondary motion:** joints outside the gesture are not frozen: head 0.03–0.05 rad, waist ≤ 0.05 rad, idle arm ≤ 0.3 rad, all below 2 Hz.
- **Stance:** gestures start from and return to one canonical gesture stance (end = start). The controller reaches that stance with one blended, bell-shaped move.

Criteria 1 and 2 need the ways in and out rebuilt as minimum-jerk blends, or the person's own lead-in kept (span `clip`). Wave timing is out of reach under the current 1.5 rad/s cap and 0.98 m/s link limit: a 1 m raise takes at least about 1.2 s. Whether to allow a faster "clear" class for social gestures with nobody within reach is a speed-cap policy decision (see the speed-cap memo), not a tuning question.

## Vendor clips as a base library or a style reference

- **As a base library, for the greeting demo: yes.** The clips are already in the robot's joints (no retarget step), they are continuous, and they already sit in `registry_vendor`, cleared for the twin only. To use them we need:
  - the vendor's upright stance, or a blended entry from the crouch (0.91 rad away);
  - either a cap class that allows about 3.8 rad/s, or acceptance of about 2.5× time-scaling, which loses the snap;
  - the licence, which is internal use only.
- **As a style reference, for everything else: yes, and this generalises.** Turn the criteria above into retarget objectives and gate checks: palm-forward and rigid-wrist constraints, elbow-pivot oscillation, keeping the lead-in and lead-out, and vendor phase timing as the default tempo. Then any human-video gesture inherits the vendor's look. Keep the vendor metrics as fixtures in the gesture gate.
