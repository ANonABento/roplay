# Ping pong run 5 (2026-12-07): a natural, human-like stance and strokes (research + twin only)

Branch `pingpong`, not pushed. **Nothing touched the robot**: no ssh / scp, no hardware, no motion. The profile's
`control:` block (0.3 rad/s) is unchanged; 1.0 and 2.0 rad/s are labelled twin parameters (`rally_eval.py --cap`).
No shared safety code changed (`roplay/robot/safety.py`, the motion gate, `real_g2.py`, gate code,
`swing.check_plan`, the self-body check, the person rule); no config / CLAUDE.md / permission edits.

**Summary.** Today's robot scores U 1.92-2.00 on a human-naturalness metric (0 = a person) -- elbow above the
shoulder, blade hanging, upright torso, free arm hanging straight. A player's stance (torso leaned 21 deg, head
level, free arm bent in front), standing back by the lean, a human posture prior in the IK's null space and a
kinetic-chain stroke bring the ready pose to **U 0.78-0.91** and the contact pose to **0.56-0.87**, with **0 faults**
and every existing check in force. At twin cap **2.0** the natural robot returns **52.2% / 51.1%** (gentle /
DeepMind; run 4: 72.2% / 52.2%); at **1.0** it costs 2/3 of the returns (18.9% / 17.8% vs 55.6% / 46.7%; a
"reach" ready pose that keeps the stance gets 34-36%). The twin-only waist turn shows 2-3 deg and costs returns:
not recommended as is. The wrist bend and the raised upper arm remain (structural with this paddle mount).
Renders: `docs/research/ping_pong_natural_1207/before_after_human_c{1.0,2.0}.{mp4,gif}` + `_sheet.jpg`.

## Stage 1 -- research (written first)

Searched by topic only (no company or user names). Numbers were read off the cited tables / text; anything I could
not check is marked "not verified".

### How others make robot table tennis / humanoid arms look human

| method | examples (2024-26) | what it fixes | cost | fits our planner (planned strokes + hard gate)? |
|---|---|---|---|---|
| Model-based planner + RL whole-body tracker of **retargeted reference strokes** | HITTER (humanoid, 2025): 2 clips (one forehand, one backhand, 1.88 s, strike at 0.86 s) from video -> GVHMR -> GMR retargeting, DeepMimic-style tracking, racket reward near the hit; 92% returns, 106-shot rally. https://arxiv.org/abs/2508.21043 | posture, style, returns | small data, RL training | **partly**: its planner interface (racket pos / vel / time) is ours; the retargeted-clip part reuses without RL |
| Mocap library + motion-VAE + **nearest-neighbour motion matching** + task RL | SMASH (humanoid, 2026): 400 retargeted strike clips (+-0.54 s around contact), VAE adds 5 k, reference picked by hit point. https://arxiv.org/abs/2604.01158 | style, footwork, whole body | high (mocap, VAE, RL) | **the matching step only** (look up a key-pose set by hit point) |
| End-to-end RL, no motion prior | PACE (humanoid, 2025): 93.5% hits, 61% success on hardware, residuals on a fixed raised-hand pose; no style reward. https://arxiv.org/abs/2509.21690 | returns | RL | n -- and it shows the robotic look you get without a prior |
| Hierarchical RL skill library (arm on gantries) | competitive robot table tennis, 2024: 13 / 29 matches won. https://arxiv.org/abs/2408.03906 | timing, returns | very high | n (not a humanoid; no style) |
| **Biomimetic stroke planner** | Muelling et al. 2011: awaiting / preparation / hitting / finishing stages, a virtual hitting point, 5th-order polynomials per stage, redundancy resolved by a **comfort-posture cost**. https://www.ias.informatik.tu-darmstadt.de/publications/Muelling_ABJ2011.pdf | posture, timing | engineering | **y**: our architecture; swap its fixed comfort posture for a human-derived one |
| **Kinematic retargeting as an IK null-space prior** | GMR (MIT per repo) https://arxiv.org/abs/2510.02252 / https://github.com/YanjieZe/GMR; PHC https://arxiv.org/abs/2305.06456; H2O https://arxiv.org/abs/2403.04436; OmniH2O https://arxiv.org/abs/2406.08858 | posture | low (offline) | **y**: retarget offline, use the directions / joints as null-space targets; the gate is unchanged |
| Upper-body imitation + leg commands | ExBody https://arxiv.org/abs/2402.16796 | style | RL | n (later) |
| **Adversarial motion priors** (AMP) | Peng 2021 https://arxiv.org/abs/2104.02180; on a real humanoid: https://arxiv.org/abs/2509.05581 | style | RL + discriminator, touchy | **not now**: a reward term, needs a learned policy in the twin |
| Latent skill embeddings | ASE https://arxiv.org/abs/2205.01906, CALM https://arxiv.org/abs/2305.02195 | style, transitions | heavy | n |
| **Motion matching** (no learning) | Learned Motion Matching (Holden 2020) https://www.theorangeduck.com/media/uploads/other_stuff/Learned_Motion_Matching.pdf; SMASH's lookup | style, variety | low | **y**: key poses by hit point and stroke type |
| Diffusion trajectory priors | BeyondMimic https://arxiv.org/abs/2508.08241 | style | very high | n |
| **Minimum jerk** | Flash & Hogan 1985 https://www.jneurosci.org/content/5/7/1688 | smoothness, bell-shaped speed | none | **y** -- already: our quintics are min-jerk per segment. The robotic look is synchronous joints and the wrong poses, not the speed profile |
| **Proximal-to-distal kinetic chain** | tennis: Landlinger 2010 https://jssm.org/jssm-09-643.xml-Fulltext; table tennis: Iino & Kojima ISBS 2008 https://ojs.ub.uni-konstanz.de/cpa/article/view/1984 | timing, the whip | low | **y**: per-joint time offsets inside the quintics |

Other racket-sport humanoids: badminton https://arxiv.org/abs/2511.11218, tennis https://arxiv.org/html/2603.12686.

### Human table-tennis kinematics (the reference numbers)

JSSM20 = Bankosz & Winiarski 2020, topspin forehand, n = 7 elite, IMU (https://www.jssm.org/jssm-19-138.xml-Fulltext);
ABB20 = https://pmc.ncbi.nlm.nih.gov/articles/PMC7238326 (CC BY).

| quantity | value | source |
|---|---|---|
| ready: elbow flexion | 68 +- 10 deg; 66 +- 7 deg | JSSM20; ABB20 |
| ready: shoulder flexion / abduction | 18 +- 8 / 4 +- 9 deg (upper arm ~20 deg off hanging) | JSSM20 |
| ready: knee flexion | 37-42 deg | JSSM20; ABB20 |
| ready: lumbar flexion; whole-trunk forward inclination | 22 +- 8 deg; 30 +- 12 deg (standing 3 deg), n = 22 | JSSM20; https://peerj.com/articles/9170 |
| ready: wrist extension | 8 +- 26 / 45 +- 42 deg (very variable) | JSSM20; ABB20 |
| ready: racket height over the table | not verified (no published number found) | -- |
| phases, topspin forehand | backswing 0.5 s, hit 0.1 s, follow-through 0.2 s, back to ready 0.4 s | ABB20 |
| final racket approach (experts) | ~80 ms | Muelling 2011 citing Ramanantsoa & Durey 1994 |
| racket at 25% of impact speed | -94 to -115 ms before contact | Iino & Kojima 2008 |
| racket speed at impact, topspin forehand | 18-20 m/s (block / push: not verified) | Iino & Kojima 2008 |
| shoulder flexion backswing -> contact -> finish | 2 -> 31 -> 82 deg | JSSM20 |
| elbow flexion backswing -> contact -> finish | 44 -> 47 -> 72 deg | JSSM20 |
| hip (pelvis) rotation backswing -> contact -> finish | -30 -> -22 -> +3 deg (~33 deg); lumbar only -0.4 to -6.8: **the turn is at the hips** | JSSM20 |
| hip transverse range, whole stroke | ~43 deg | https://pmc.ncbi.nlm.nih.gov/articles/PMC10177840 |
| kinetic-chain peak times | table tennis: not verified; tennis forehand proxy: pelvis -75 ms, trunk -57 ms, shoulder after impact | Landlinger 2010 |
| free arm | shoulder flexion ~30 deg in the backswing, ~0, then up to ~40 deg at the hit; mirrors the playing arm | https://www.mdpi.com/2073-8994/13/11/2054 |

### Public motion data (licences)

| dataset | content | licence | commercial-OK? |
|---|---|---|---|
| TTMD6 https://pmc.ncbi.nlm.nih.gov/articles/PMC10861488 | 9 k strokes, 30 pros, 14 joints + paddle, 120 Hz mocap | article CC BY 4.0, **data licence not stated** | unclear (ask the authors; the best stroke mocap) |
| T3Set https://zenodo.org/records/15516144 | video + sensors + text | CC BY-NC-SA 4.0 | no |
| TTSwing https://pmc.ncbi.nlm.nih.gov/articles/PMC11865293 | racket IMU, 93 players, no body pose | article CC BY; data probably CC0 (Dryad), not checked | likely |
| TT4D https://arxiv.org/abs/2605.01234 | 140 h broadcast -> SMPL, 3-D ball + spin | CC BY-NC-SA repo (run 3), SMPL | no |
| CMU Mocap https://mocap.cs.cmu.edu/ | general motion, no racket sports found | "free for all uses" | yes (nothing useful) |
| AMASS, Motion-X, BEDLAM, Human3.6M, Fit3D | general motion | non-commercial / academic | no |
| OpenTTGames (run 3, in the repo's data dir) | side video -> our RTMW lift, 402 strokes | CC BY-NC-SA 4.0 | **no: eval only** (used here only to cross-check the bands) |
| own video -> GVHMR -> GMR (the HITTER recipe) | a few forehand / backhand clips we record | GMR MIT; GVHMR licence not verified | yes, if GVHMR allows |

**What this run uses:** published joint-angle numbers (facts from the papers above, no dataset) as the reference
bands and the posture prior; a kinematic reference player built from those published angles (`natural.reference_player`, drawn with `human.body_segments`) for the side-by-side human; OpenTTGames
lifted clips **only to cross-check** the bands (eval only, nothing derived from them is in the planner). No new
dataset or model downloaded.

### What fits our case (the plan for stages 2-5)

1. **A ready stance from the published numbers** (torso forward ~20-30 deg on the torso pitch joints, knees bent,
   elbow ~70-100 deg, upper arm ~20-30 deg off hanging, free arm bent at ~30 deg flexion), set before play so the
   gate, the body check and the paddle IK all see it frozen as they see today's torso. Cheapest, most visible.
2. **A human posture prior in the IK null space** (Muelling's comfort posture, from human directions): the arm shape
   the IK picks among those that put the same face at the same place (elbow swivel, roll about the face normal).
3. **The body turn at the waist** (the hips carry ~33 deg in people). In the twin only, and only where the existing
   checks see it -- the waist turn moves the shoulder, which the person rule assumes fixed: written up, not changed.
4. **A time-staggered kinetic chain** inside the quintics (proximal joints start / peak earlier), the backswing and
   follow-through from run 3's shapes, slowed to the cap.
5. Later (next steps): a style reward (tracking / AMP) on retargeted clips in the twin, once a commercial-OK clip set
   exists (own video -> GMR, or TTMD6 if its data licence allows).

## Stage 2 -- "awkward", measured

### The metric (`roplay/rally/natural.py`)

Both bodies (the robot's MuJoCo FK, `RobotSkeleton`; a person's joints, `person_points`) are reduced to the same
points (pelvis, both shoulders / elbows / hands, blade centre, blade tip) in a **player frame** (x toward the net,
z up, table-top height = 0). From those points come scalar features; each has a human band `(lo, hi, scale)` from
the published numbers in stage 1. A feature inside its band scores 0, outside it scores (distance to the band) /
scale. **U = RMS of the scaled deviations** (0 = inside every band; 1 = on average one scale off).

* **Ready** (11 features, `READY_BANDS`): elbow flexion, upper-arm elevation off hanging, forearm pitch, wrist
  deviation (forearm vs paddle handle), blade-tip elevation, paddle height over the table and forward of the
  shoulder, torso lean, free-arm elbow flexion / hand forward / hand drop below the shoulder.
* **Contact** (`CONTACT_BANDS`, wider: the stroke's own pose at contact).
* **Stroke** (`STROKE_BANDS`, -0.5 .. +0.4 s around contact): trunk turn (shoulder line yaw range, deg),
  backswing (blade travel back before contact, m), follow-through (forward after), follow rise, and
  **chain_order** = the fraction of the pairs (shoulder, elbow), (elbow, wrist), (shoulder, wrist) whose forward-swing
  onsets (25% of each segment's peak speed, cf. Iino & Kojima) come proximal first. Blade log dimensionless jerk
  (LDLJ) is logged, not banded.
* Cross-check (eval only): the bands hold the OpenTTGames lifted strokes' medians (CC BY-NC-SA, nothing from it
  enters the planner).
* `tests/test_rally_natural.py` pins it: the reference player from the published angles scores U < 0.05 at ready,
  trunk turn 33 deg, chain order 1; today's P2 pose scores U > 1.5.

### Today's robot vs the human reference

Ready pose (features in deg / m; bands from stage 1):

| feature | human band | P2 (run 4, cap 1.0) | run 4 per-cap ready, 2.0 | **run 5 library seed** | **run 5 ready, 1.0** | human reference |
|---|---|---|---|---|---|---|
| elbow flexion | 55-100 | 77 | 90 | 105 | 95 | 68 |
| upper arm off hanging | 5-45 | **128** | **130** | 77 | 71 | 8 |
| forearm pitch | -30..20 | -39 | -50 | -8 | -20 | -30 |
| wrist deviation | 0-45 | 52 | 59 | 62 | 82 | 29 |
| blade tip elevation | -40..30 | **-65** | **-65** | -27 | -11 | -1 |
| paddle height (m) | 0-0.40 | 0.28 | 0.24 | 0.28 | 0.27 | 0.26 |
| paddle forward of shoulder (m) | 0.15-0.55 | 0.52 | 0.35 | 0.36 | 0.26 | 0.32 |
| torso lean | 15-40 | **1** | **1** | 21 | 21 | 25 |
| free elbow flexion | 50-120 | **14** | **14** | 73 | 73 | 88 |
| free hand forward (m) | 0.05-0.40 | 0.14 | 0.14 | 0.32 | 0.32 | 0.24 |
| free hand below shoulder (m) | 0.15-0.45 | **0.58** | **0.58** | 0.35 | 0.35 | 0.31 |
| **U** | 0 | **1.92** | **2.00** | **0.74** | **0.90** | **0.00** |

So the "stiff, odd" look is, in numbers: the elbow held *above* the shoulder (upper arm 128 deg off hanging, a
person ~8-20), the blade hanging tip-down (-65 deg), an upright torso (1 deg vs 25) and a free arm hanging
straight (14 deg flexion). Strokes (render seed 2, gentle, cap 1.0, two shown strokes): contact U 1.75-1.94, trunk
turn **0.03-0.07 deg** (human ~33), backswing 0.09-0.12 m and follow-through 0.14 m (human 0.3+), chain order
**0.0-0.33** (the wrist starts first: onsets wrist -0.33 s, elbow -0.13, shoulder -0.10) -- the robotic,
all-joints-at-once look of run 3's shaped strokes.

Render: `docs/research/ping_pong_natural_1207/today_vs_human_c1.0.{mp4,gif}` and `_sheet.jpg` (today's robot | the
reference player at the same moment, side and behind cameras, 0.25x).

## Stage 3 -- a player's stance and a human posture prior

All twin-only; all of it runs **through** the existing checks (the gate, the position rules, `swing.check_plan`,
the body gap) -- nothing in shared safety code changed.

1. **The stance** (`natural.stance_posture`, `RallyTwin(posture=)`, `rally_eval --stance`). Set once before play,
   then frozen exactly as today's torso is (the paddle IK, the gate and the body check are built on it):
   * torso leaned ~21 deg by the body pitch joints (`body_joint1` -0.36, `body_joint2` +0.72: a crouch -- knee-like
     joint back, hip-like joint forward); published whole-trunk lean 30 +- 12 deg;
   * the head pitched back by the lean (-0.36) so the head (and its camera) stays level -- **on the robot that
     changes the real eye's view: a robot-day item** for the vision owner;
   * the free (left) arm retargeted from human directions by bounded least squares on FK (upper arm ~30 deg flexion,
     forearm forward and in, elbow ~73 deg, hand in line), inside the safe ranges and the wrist-sum rule;
   * all joints inside the profile's position rules (test `test_stance_is_static_posture_the_gate_and_rules_see`).
2. **Stand back by the lean** (`--standoff 0.764`, a twin placement parameter, venue config untouched). The lean
   moves the shoulder **16.4 cm toward the net** and 7.6 cm down. The low-cap planner's contact window and the
   library are both shoulder-relative, so the first natural runs (standoff 0.60) met every ball 16 cm nearer the
   bounce: 14% / 24% returns (gentle, 1.0 / 2.0; `out/ping_pong/natural_1207/ablate/no_standback`). Standing back
   0.164 m puts the leaned shoulder where today's upright one is -- what a person does (lean *and* stand back).
3. **The posture prior in the IK** (`NaturalKin`, `--prior`). After PaddleKin's own solve, a task-priority
   redundancy resolution: primary = the blade's position + face normal (5 DOF); secondary, in its null space = the
   elbow direction and the blade-tip direction of a person at ready (from the published angles: elbow down-out,
   tip up-forward). The result is kept **only if PaddleKin's own acceptance passes** (position <= 1 cm, face <= 5 deg,
   position rules, wrist-sum rule) and the prior cost went down; otherwise the plain solve stands. The swing library
   built with it is keyed separately (default keys unchanged: run 4's P2 cache is reused bit for bit).
4. **The ready pose** (`scripts/analysis/natural_ready.py`): the library seed = the most natural gate-cleared ready
   solve (U 0.74) among blade positions / faces near READY_FACE / IK seeds; then run 2's reach-in-time study on that
   library, picking the best reach among candidates with U <= seed + 0.25.

| ready pose | U | reach-in-time (true flight, 60 balls) |
|---|---|---|
| run 4, cap 1.0 (P2) | 1.92 | 0.51 |
| run 4, cap 2.0 (per-cap) | 2.00 | 0.85 |
| **run 5 natural, cap 1.0** (`ready_c1.0.json`) | **0.78** | 0.14 |
| run 5 "reach", cap 1.0 (`ready_reach_c1.0.json`, U <= 1.7) | 1.69 | 0.48 |
| **run 5 natural, cap 2.0** (`ready_c2.0.json`) | **0.91** | 0.53 |

The trade-off at 1.0 is a cliff (Pareto: U 0.59 / 0.11, 0.78 / 0.14, 1.44 / 0.16, 1.57 / 0.23, 1.65 / 0.39,
1.69 / 0.48): at 1.0 the strokes' backswing poses sit in the elbow-high arm shape, and a slow arm must wait near
them. At 2.0 the arm is fast enough to come from a natural pose for half the balls.

What the stance does not fix: the **upper arm stays ~70-80 deg off hanging** (a person ~8-20) and the **wrist
deviation stays 70-80 deg** (a person < 45). Both are structural on this arm + paddle mount: the face normal is
perpendicular to the gripper's approach axis, so a forehand face with the forearm forward needs the wrist bent
~70+ deg, and the shoulder must lift the elbow for that. A mount tilted ~40-50 deg about the handle (a hardware
change, not tried) is the lever; see next steps.

## Stage 4 -- strokes with a kinetic chain, and the re-run

**The chain** (`lowcap.Staggered`, `rally_eval --chain`): today's low-cap stroke is one quintic per phase with all
7 joints starting and stopping together (the "all at once" look). With `--chain` the ramp into the contact
state is per-joint quintics that **start staggered** -- shoulder joints 1-3 lead by 70 ms, the elbow by 35 ms, the
wrist last (Iino & Kojima: racket at 25% of impact speed ~100 ms before contact; tennis proxy pelvis -75 ms) -- and
all arrive at the same contact position and velocity at the same instant (test
`test_staggered_ramp_meets_the_cruise_state`); the stop after contact lasts longer for the proximal joints (a
follow-through: 120 / 60 / 0 ms extra). Each chain plan goes through the same `check_plan` (5 ms samples, gate,
body gap) as today's; if it fails, or there is no time to stage the longer ramp, the planner falls back to today's
stroke (`plain stroke (chain fell back)`). Slowed to the cap: the stagger is a fixed time, the speeds stay under
the twin cap.

**The waist turn** (`natural.WaistTurn`, `--waist 0.8`, TWIN-ONLY): waist yaw = 0.8 rad per m of forward blade
travel (torso frame), +-0.5 rad, rate-limited at 0.95 x the cap. Coupled into the paddle FK, so the gate,
`check_plan`, the body gap, the IK (fixed point) and the measured paddle all see the turned torso. **Not** seen by
the person rule (a sphere around the shoulder computed once): max shoulder shift measured **1.0-1.6 cm** --
written up for the safety owners below, nothing changed.

**The matrix** (3 seeds x 30 balls each, gentle feed + DeepMind shots, `--spread 0.15`, spin predictor; twin caps
1.0 / 2.0 rad/s; the profile stays 0.3). "before" = run 4's best per cap, reproduced exactly (55.6 / 46.7 / 72.2 /
52.2%). All natural configs: stance + stand back 0.764 m + IK prior + natural ready pose.
`scripts/rally_natural_matrix.sh`, table by `scripts/analysis/natural_table.py`; summaries in
`docs/research/ping_pong_natural_1207/matrix_summaries.json`.

| config | returns | worst seed | faults | aborts | min table clear (m) | ready U | contact U | stroke U | trunk turn (deg) | backswing (m) | follow (m) | chain order | waist: shoulder shift (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before, gentle, 1.0 | 55.6% | 37% | 0 | 2 | 0.166 | 1.92 | 1.87 | 1.16 | 0.1 | 0.10 | 0.13 | 0.33 | - |
| natural, gentle, 1.0 | 15.6% | 13% | 0 | 0 | 0.177 | 0.78 | 0.56 | 1.30 | 0.0 | 0.11 | 0.09 | 0.67 | - |
| natural_reach, gentle, 1.0 | 34.4% | 27% | 0 | 7 | 0.162 | 1.69 | 1.63 | 1.13 | 0.0 | 0.12 | 0.12 | 0.33 | - |
| natural_chain, gentle, 1.0 | 18.9% | 17% | 0 | 0 | 0.170 | 0.78 | 0.56 | 1.18 | 0.0 | 0.11 | 0.09 | 0.67 | - |
| natural_waist, gentle, 1.0 | 8.9% | 7% | 0 | 0 | 0.173 | 0.78 | 0.56 | 1.06 | 2.3 | 0.10 | 0.09 | 0.83 | 0.016 |
| before, dm, 1.0 | 46.7% | 40% | 0 | 1 | 0.170 | 1.92 | 1.83 | 1.13 | 0.0 | 0.09 | 0.11 | 0.67 | - |
| natural, dm, 1.0 | 17.8% | 10% | 0 | 0 | 0.172 | 0.78 | 0.56 | 1.65 | 0.0 | 0.04 | 0.02 | 0.50 | - |
| natural_reach, dm, 1.0 | 35.6% | 33% | 0 | 6 | 0.167 | 1.69 | 1.57 | 1.32 | 0.0 | 0.07 | 0.07 | 0.33 | - |
| natural_chain, dm, 1.0 | 17.8% | 13% | 0 | 0 | 0.147 | 0.78 | 0.56 | 1.21 | 0.0 | 0.10 | 0.09 | 0.67 | - |
| natural_waist, dm, 1.0 | 15.6% | 13% | 0 | 0 | 0.173 | 0.78 | 0.56 | 1.10 | 2.3 | 0.08 | 0.09 | 1.00 | 0.016 |
| before, gentle, 2.0 | 72.2% | 67% | 0 | 12 | 0.162 | 2.00 | 1.92 | 1.01 | 0.1 | 0.19 | 0.16 | 0.33 | - |
| natural, gentle, 2.0 | 50.0% | 40% | 0 | 1 | 0.167 | 0.91 | 0.86 | 0.91 | 0.0 | 0.21 | 0.18 | 1.00 | - |
| natural_chain, gentle, 2.0 | 52.2% | 47% | 0 | 1 | 0.173 | 0.91 | 0.87 | 0.91 | 0.0 | 0.23 | 0.18 | 0.67 | - |
| natural_waist, gentle, 2.0 | 41.1% | 40% | 0 | 14 | 0.172 | 0.91 | 0.89 | 0.82 | 2.6 | 0.22 | 0.16 | 0.83 | 0.01 |
| before, dm, 2.0 | 52.2% | 47% | 0 | 11 | 0.167 | 2.00 | 1.88 | 1.01 | 0.1 | 0.19 | 0.16 | 0.67 | - |
| natural, dm, 2.0 | 43.3% | 33% | 0 | 1 | 0.170 | 0.91 | 0.80 | 0.94 | 0.0 | 0.18 | 0.17 | 0.67 | - |
| natural_chain, dm, 2.0 | 51.1% | 47% | 0 | 2 | 0.157 | 0.91 | 0.81 | 0.92 | 0.0 | 0.21 | 0.18 | 0.67 | - |
| natural_waist, dm, 2.0 | 33.3% | 27% | 0 | 9 | 0.165 | 0.91 | 0.90 | 0.88 | 2.7 | 0.18 | 0.14 | 0.83 | 0.01 |

(contact / stroke U and the stroke features are medians over every stroke that touched the ball; chain order: share
of proximal-before-distal onset pairs; trunk turn = waist yaw range in -0.5 .. +0.4 s.)

Ablation (first try, standoff 0.60, i.e. no stand-back; `ablate/no_standback`): natural 14.4% / 13.3% (1.0
gentle / DM), 24.4% / 21.1% (2.0), with 25 / 18 aborts at 2.0 -- standing back is worth +26 and +22 points at 2.0.

What the numbers say:

* **Safety: 0 faults in every configuration**; the natural ones (without the waist) abort less (2.0: 1-2 vs 11-12
  "too close to the table" aborts; why was not traced); min table clearance 0.147-0.177 m (today 0.162-0.170).
* **Naturalness: ready U 1.92-2.00 -> 0.78-0.91; contact U 1.83-1.92 -> 0.56-0.90** (the pose at contact is now a
  person's within ~1 scale). The torso leans 21 deg (person 25), the free arm is bent in front (73 deg elbow), the
  blade no longer hangs (tip -27 / -35 deg vs -65), the elbow is below the shoulder.
* **Stroke U barely moves (1.0-1.3 -> 0.8-1.3)**: the strokes are still short (backswing 0.1-0.2 m, follow-through
  0.1-0.2 m; a person 0.3+) and the trunk does not turn. These are the cap's doing: at 1-2 rad/s the arm has no
  time for a long backswing.
* **Returns, cap 2.0: natural_chain 52.2% gentle / 51.1% DM vs 72.2% / 52.2%** -- the DeepMind shots are a wash,
  the gentle feed loses 20 points. The misses moved from aborts (before: 9 aborted, 5 missed, 3 net-or-wide) to
  bad contacts (natural_chain: 15 swung-and-missed, 16 net-or-wide); "no time" is not it (`react_at_cap` 1.0).
  Likely the prior-chosen arm shape at contact pushes the ball less exactly (not verified).
* **Returns, cap 1.0: the natural pose costs ~2/3 of the returns (15.6-18.9% vs 46.7-55.6%)**: 33 of 90 balls get no
  swing (the arm at 1 rad/s cannot get from a person's ready shape to the elbow-high backswing in time). The "reach"
  ready pose (stance, prior and free arm kept; arm elbow-high, U 1.69) gets back to 34.4% / 35.6%.
* **The chain**: at 2.0 it is used for 39% (gentle) / 33% (DM) of the strokes and is the best natural config
  (+2.2 / +7.8 points over natural without it; seeds spread +-10 points, so not a proven gain); at 1.0 it never fits (no time to stage the
  longer ramp: every stroke falls back). Blade LDLJ -11.3 vs -12.0 today (smoother).
* **The waist turn hurts and shows little**: 2.3-2.7 deg per stroke (a person ~33 deg), returns -10 to -18 points.
  The turn follows forward blade travel, and the low-cap strokes travel 0.1-0.2 m; a bigger gain makes the waist
  chase the arm's speed into its own rate limit (gain 2.0 smoke: 365 / 3664 ticks rate-bound, 30% returns on 10
  balls). A visible turn needs the turn planned on its own timeline (wind up during the wait, unwind through
  contact) -- and the person rule to follow the shoulder. Not recommended as is.

## Stage 5 -- renders

`docs/research/ping_pong_natural_1207/` (MP4 + small GIF + contact sheet + JSON with the shown strokes' scores):

* `today_vs_human_c1.0.*` -- stage 2: today's robot | the human reference, same moment.
* `before_after_human_c1.0.*`, `before_after_human_c2.0.*` -- **before** (run 4's best at that cap) | **after**
  (stance + stand back + prior + natural ready + chain) | the **human reference**; top row side camera, bottom row
  behind the robot; each robot plays a real twin rally (seed 2, gentle feed, nothing staged) and its k-th return is
  aligned on contact (t = 0); 10 ms per frame at 25 fps = 0.25x. The sheet shows t = -0.3 s (backswing), 0
  (contact), +0.2 s (follow-through).

What the clips show (shown strokes, from the JSONs; 0 faults in both robots' rallies):

| cap | robot | ready U | contact U | backswing / follow (m) | chain order |
|---|---|---|---|---|---|
| 1.0 | before | 1.92 | 1.94, 1.75 | 0.12 / 0.14, 0.09 / 0.14 | 0.0, 0.33 |
| 1.0 | after | 0.78 | 0.67, 0.56 | 0.15 / 0.09, 0.09 / 0.09 | 0.67, 0.33 |
| 2.0 | before | 2.00 | 1.93, 1.86 | 0.17 / 0.15, 0.23 / 0.17 | 0.33, 0.33 |
| 2.0 | after | 0.91 | 1.15, 0.82 | 0.26 / 0.20, 0.18 / 0.16 | 1.0, 1.0 |

By eye: the "after" robot leans in over the table in a crouch, the elbow below the shoulder, the blade
up in front and the free arm bent in front of the body, like the reference; "before" stands upright with the elbow
raised over the shoulder, the blade hanging and the free arm straight down. Still robotic in both: the wrist's
sharp bend (structural, see stage 3), no trunk turn, short strokes. Render rallies (24 balls, seed 2, gentle): 1.0
before 16 / after 4 returns; 2.0 before 20 / after 18 -- the same pattern as the matrix.

## Datasets, models, installs

* **No dataset or model downloaded; no install** this run (`uv pip` not used).
* The reference numbers are facts read from the papers in stage 1 (JSSM20, ABB20 -- CC BY, PeerJ, Iino & Kojima,
  Landlinger) -- used as bands, the posture prior's directions and the reference player's keyframes.
* OpenTTGames (CC BY-NC-SA 4.0, already in the repo's data dir from run 3): **eval only**, to cross-check the
  bands (`out/scratch/natural/ttg_feats.py`); nothing derived from it is in the planner, the prior or a model.
* Nothing here trains a model. For a learned style prior later, the licences in the stage 1 table decide: only
  commercial-OK clips (own video -> GMR (MIT), GVHMR's licence to be checked; TTMD6 only if its data licence turns
  out to allow it).

## Verified vs assumed

Verified (in the twin, this run):
* "before" reproduces run 4 exactly; the default code path and the run-4 library cache key are unchanged (test).
* Every natural configuration: 0 faults over 3 x 30 balls x 2 shot sets x 2 caps; all poses through the gate, the
  position rules, `check_plan` and the body gap (nothing bypassed; the prior's poses are kept only if PaddleKin's
  acceptance passes).
* The naturalness numbers above (metric as defined; the reference player scores ~0).
* The stand-back's effect (+26 / +22 points at 2.0) and the 1.0 trade-off.

Assumed / not verified:
* The human bands are from small elite samples (n = 7-22), mostly topspin forehands; ready racket height has no
  published number. The bands are a target, not ground truth for a block / push.
* The reference player is a kinematic picture of published angles (humeral rotation and the free arm set by eye),
  not a recording.
* The G2's body pitch joints as a "crouch" (joint 1 back, joint 2 forward): reads right in the twin; the real
  robot's balance with the torso leaned 21 deg and the arm swinging is **not checked** (the twin's base is fixed).
* Twin caps 1.0 / 2.0 rad/s are twin parameters; the robot's profile stays 0.3.
* Why the natural contact shape returns fewer gentle balls at 2.0 (bad contacts, not time): not traced.

## For the safety / arm / vision owners (written up, nothing changed)

1. **Waist turn vs the person rule.** `SafetyGate`'s person rule is a sphere around the shoulder computed once
   (`shoulder_table`). A turning waist moves the shoulder (measured up to 1.6 cm at gain 0.8, +-0.5 rad limit;
   ~r x angle in general). Before any waist motion on the robot: the person rule must follow the live shoulder (or
   carry that margin). `real_g2`'s stream drops torso joints that stay put and **refuses** any torso motion unless
   its torso mode is on (`RealG2._split`) -- correct as is; a waist turn would need that mode deliberately enabled
   and reviewed. Not recommended anyway at these caps (see stage 4).
2. **The stance changes the torso the gate is built on.** The stance is static and set before play, so the gate,
   IK and body check are built on it (as on today's torso) -- but the robot would have to move the body pitch joints
   to the stance *before* the gate is built, as a separate move through the existing motion gate (with `real_g2`'s
   torso mode, which today refuses torso motion by default); and whether the base stays stable
   with the torso leaned 21 deg must be checked on the robot (balance is not in the twin).
3. **Head pitch** (-0.36 rad to keep the head level) changes the head camera's view of the table: the vision side
   should check the ball eye's field of view and extrinsics in that pose.
4. **Standoff 0.764 m** (twin placement): on the robot that is where the base is put; the venue config was not
   edited.

## Next steps

1. **Paddle mount tilt** (hardware, the biggest remaining lever): the wrist deviation (70-80 deg) and the raised
   upper arm come from the face being perpendicular to the gripper's approach axis. A mount tilted ~40-50 deg about
   the handle should let the forearm point forward with a human wrist; test in the twin first (`paddle_mount_deg`
   in the rally config, a library rebuild).
2. **1.0 rad/s**: the natural ready pose costs 2/3 of the returns there. Options: the "reach" ready pose (keeps
   the stance and free arm, 35% returns), or a ready pose that moves toward the predicted backswing as soon as the
   ball is read (a person's split step) -- the planner already knows the shot early.
3. **Learning strokes with a motion prior in the twin** (the HITTER recipe, stage 1): the planner gives racket
   position / velocity / time; a tracking policy (or an AMP-style style reward) on a few commercial-OK retargeted
   clips (own video -> GVHMR -> GMR) makes the whole body follow, with the existing gate as the hard layer. Needs
   the waist and the person-rule work above before any body turn reaches the robot.
4. **The trunk turn**: plan the waist on its own timeline (wind up while waiting, unwind through contact), checked
   by a person rule that follows the shoulder.
5. **TTMD6**: ask the authors about the data licence; it is the best stroke mocap found (9 k strokes).
6. Improve the contact shape under the prior (why gentle balls return less at 2.0): bias the prior less at
   contact, keep it at ready / follow-through.
