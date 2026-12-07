# Ping pong run 5 (2026-12-07): a natural, human-like stance and strokes (research + twin only)

Branch `pingpong`, not pushed. **Nothing touched the robot**: no ssh / scp, no hardware, no motion. The profile's
`control:` block (0.3 rad/s) is unchanged; 1.0 and 2.0 rad/s are labelled twin parameters (`rally_eval.py --cap`).
No shared safety code changed (`roplay/robot/safety.py`, the motion gate, `real_g2.py`, gate code,
`swing.check_plan`, the self-body check, the person rule); no config / CLAUDE.md / permission edits.

*(Results sections are filled in below as the stages finish.)*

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
bands and the posture prior; our own procedural player (`human.synth_stroke`) for the side-by-side human; OpenTTGames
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
