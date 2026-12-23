# Ping pong rallies -- research, physics, speed-cap analysis, plan (2026-12-03, overnight)

Stream: `roplay/rally/` (stages 0-2 and the twin stack: `docs/research/ping_pong.md` sections 1-16,
robot-day runbook `docs/research/ping_pong_robot_day.md`). **Twin only; nothing here ran on the robot.
The robot's cap stays 0.3 rad/s** -- every faster number below is a twin parameter.
"UNVERIFIED" = seen only in a secondary source / snippet, not in the primary document.

## TL;DR

- **Paddle speed at 0.3 rad/s is ~0.5 m/s, not 0.18.** With all seven arm joints at the cap the blade
  can move 0.56 m/s at the ready pose (0.50 m/s along the face normal; 0.62 median / 0.83 max across the
  contact window). The old 0.18 m/s was one joint's lever. Twin model, Jacobian zonotope (section 4).
- **What 0.3 rad/s can return (upper bound: perfect prediction):** reacting from the ready pose,
  **~1% of balls** -- the arm can't get there in time. With the paddle **already where the ball comes**
  (the zone game, the person aiming at it) **25%**: almost every topspin drive (97%) and fast drive
  (100%) comes back off a near-still paddle (0-0.5 m/s push), but no gentle / backspin ball does (they
  need 1.2-1.45 m/s of push). So the one return at today's cap is a **set-paddle block of a topspin
  drive** -- the person attacks the robot's called zone.
- **A slow friendly rally needs ~0.8-1.0 rad/s** in the upper bound (48-57% of mixed balls, 60-70% of
  gentle ones); returns plateau at ~70% by 1.5-2.5 rad/s (the rest are out of reach from one stance).
  **The twin stack today needs 2.5 rad/s**: on the published physics it returns 35-40% of a gentle feed
  at 2.5 and **0% at 1.0 and 0.3** (its strokes were designed at 2.5). The soft twin's 33-43% "returns"
  at 0.3-1.0 rad/s are balls bouncing off the held paddle's too-lively rubber -- not real (section 4.3).
- **The twin's ball contacts were too soft.** MuJoCo's default friction moved ~0.3 m/s of a sliding
  ball's tangential speed where rigid-ball theory (Nakashima; Sony 2026 fit, mu 0.25) gives ~1.2, and
  its rubber barely turned spin into a jump. New `contact="published"` scene: Coulomb table (matches the
  model within 0.1 m/s) + analytic rubber (Sony 2026 restitution / grip) + spin-dependent Magnus.
  Default stays "soft" so earlier results stay comparable.
- **Prediction: whichever model matches the table wins, so the table must be measured.** On the
  published table the spin-aware fit predicts the contact point 0.3 s ahead to 4.6 cm / 12 ms (median)
  vs the EKF's 14 cm / 74 ms; on the soft table the EKF (fitted to it) wins until the calibration
  hook measures the table from 20 tosses -- then the fit is level (median within 1 cm, 90th percentile
  better: 8.5 vs 14 cm at 0.3 s) (section 5). In full rallies on the published scene: 35 -> 40% gentle.
- **Stage R2 built and twin-tested (12-04, section 8): "block the drive" at the robot's own 0.3 rad/s
  returns 73% of an attack mix on the published physics** (topspin drives 86%, fast drives 59%, 3 seeds x
  30 points, 0 faults, paddle <= 0.41 m/s); DeepMind human hits aimed at the zone 62%. The gap to the
  97% bound: the arm has ~0.2 s and 0.2-0.5 m/s of push, so the face is set per zone from the predicted
  drives (per ball: hold or push speed, sometimes a slide), and fast drives are held still by the
  profile's fast-ball rule.
- **Usable data:** DeepMind's 15.8k real ball states with spin (CC-BY 4.0) -- the best shot prior we
  can use commercially; SpinDOE / AIMY / TT3D for checking flight + bounce (non-commercial or unclear
  licences: evaluation only). Loader: `roplay/rally/shot_data.py`.

## 1. Robot table tennis systems

| system | body | ball sensing | latency | prediction / spin | hitting | result | code / licence |
|---|---|---|---|---|---|---|---|
| [DeepMind high-speed learning system (2023)](https://arxiv.org/abs/2309.03315) | ABB IRB 120T / 1100 (joints 420-600 deg/s) + 2-DoF Festo gantry (2 m/s) | 2 Ximea, **125 Hz**, 27k-param CNN detector | ball obs 40 +- 8 ms, ABB action 71 +- 6 ms (sum ~110 ms, ours) | Kalman, no spin | ES-trained 1k-param CNN policy, 100 Hz; PyBullet with measured latencies | sim study: sharp drop **below 50 FPS or above 150 ms** latency; 4 cm obs bias -> -80% return; table e +8% -> -36% | none |
| [DeepMind "human-level" (2024)](https://arxiv.org/abs/2408.03906) | ABB IRB 1100 + gantry | 2 x 125 Hz | as above | spin: binary top / under classifier on serves only | 17 skill controllers (50 Hz) + high-level picker | 45% of matches; beginners 100%, intermediate 55%, advanced 0% | **data** CC-BY 4.0 + Apache-2.0 notebook ([repo](https://github.com/google-deepmind/competitive_robot_table_tennis)) |
| [i-Sim2Real (2022)](https://arxiv.org/abs/2207.06572) | same family | 125 Hz | -- | -- | human-behaviour model, sim <-> real | cooperative rallies avg 22, best 150 hits | none |
| [Sony AI "Ace" (Nature 652, 2026)](https://ace.ai.sony/) (full text not read; from Sony's page + press release) | 8-joint (2 prismatic + 6 revolute) | 3 event cameras on galvo mirrors + 9 x 200 Hz frame cameras | perception 10.2 ms (end-to-end 20 ms UNVERIFIED) | spin measured (> 9,000 rpm) | deep RL in sim, 1 kHz policy | beat elite players 3/5 (2025), a professional (12-2025) | none; physics paper below |
| [Sony physics for sim-to-real (2026)](https://arxiv.org/abs/2606.28805) | -- | -- | -- | **fitted C_D, C_M, table + racket contact** | -- | -- | paper (our parameter source) |
| [Tübingen KUKA Agilus](https://uni-tuebingen.de/en/132097) | 6-DoF industrial | stereo 140-350 fps, later event cameras | -- | EKF + drag + **Magnus; spin from the curve** (most accurate of 3 methods, [ICRA 2020](https://arxiv.org/abs/1905.07967)); SpinDOE dots | RL picks racket state at the hit (speed 0-2 m/s), [ICRA 2021](https://arxiv.org/abs/2011.03275) | 88-100% returns | [SpinDOE](https://github.com/cogsys-tuebingen/spindoe) Apache-2.0 |
| [MPI muscular arm (Büchler, T-RO 2022)](https://arxiv.org/abs/2006.05935) | 4-DoF pneumatic muscles | 180 Hz colour | -- | -- | RL from scratch, hybrid sim/real | 75% returns at ~5 m/s, 29% smashes at 12 m/s | [code](https://github.com/intelligent-soft-robots/learning_table_tennis_from_scratch) BSD-3 |
| Mülling / Peters (IJRR 2013) | Barrett WAM 7-DoF | -- | -- | -- | motor primitives, virtual hitting point | 88% after 1 h (secondary source, UNVERIFIED) | none |
| [HITTER (2025)](https://arxiv.org/abs/2508.21043) | **Unitree G1 humanoid** | 9 OptiTrack, **360 Hz**, mocap | 0.42 s reaction to a smash | quadratic LSQ + drag, **no Magnus** | virtual hitting plane at the end line; PPO whole-body from human video | 92% returns, 106-shot rally | none |
| [SMASH (2026)](https://arxiv.org/abs/2604.01158) | G1 humanoid | **onboard head ZED X stereo, 60 Hz** (Jetson Orin) | -- | adaptive EKF, range-dependent noise, no spin | analytic planner + PPO with mocap priors | 642 balls onboard: **93.7% contact, 59.7% return** (forehand 67%, backhand 39%) | none -- **closest to us** |
| [PACE (ICRA 2026)](https://arxiv.org/abs/2509.21690) | Booster T1 | -- | -- | learned hit-point predictor | end-to-end RL | sim 92% return | [code](https://github.com/purdue-tracelab/PACE-ICRA2026) MIT |
| [Hitter to Player](https://arxiv.org/html/2610.14067), [PingpongDuo](https://arxiv.org/html/2610.20579v1) (10-2026) | G1 | external 100 Hz / mocap | -- | drag, no spin | PPO motor + strategy | beat a recreational player 3 games | none |
| [MIT arm (2025)](https://arxiv.org/abs/2505.01617) | 5-DoF, 180-300 m/s^2 at the paddle | 6 OptiTrack 120 Hz | compute 7.5-16 ms | drag, no spin | MPC swing (2.8 ms) | 88% hit; exit 7-11 m/s | none |
| [SpikePingpong (2025)](https://arxiv.org/abs/2506.06690) | ABB IRB 120 | RealSense 60 Hz + spike camera | -- | ballistic + learned correction | imitation | 92% within 30 cm | announced |
| Omron FORPHEUS | parallel robot (coach) | high-speed cameras (specs UNVERIFIED) | -- | -- | -- | coaching robot | none |
| KUKA "The Duel" (2014) | -- | -- | -- | -- | -- | **scripted ad, not a system** ([IEEE Spectrum](https://spectrum.ieee.org/robots-playing-ping-pong-whats-real-and-whats-not)) | -- |

**Numbers that matter for us.** Amateur balls cross the table in ~0.4 s at up to 9 m/s (2309.03315).
Arms that return amateur balls hit at **2-7 m/s** (Tübingen RL: racket 0-2 m/s plus the ball's own
rebound; DeepMind controllers 5-7 m/s); human topspin forehands are 18-20 m/s at the racket
([Iino & Kojima 2008](https://ojs.ub.uni-konstanz.de/cpa/article/view/1984/1852)). Every working system
senses at >= 60 Hz; DeepMind's sim puts the knee at 50 FPS / 150 ms; the only onboard-stereo humanoid
(SMASH) runs 60 Hz and returns 60%. Humanoid systems all skip spin; the arm systems that handle real
opponents (Tübingen, Sony) model it. Nobody publishes a person-in-reach safety rule (cells / distance).

**Architecture they share (and we already have):** physics prediction (drag, bounce, +-Magnus) + a
separate hitting planner (virtual hitting plane / chosen racket state) + a fast low-level controller;
learned parts sit on top (skill choice, residuals), trained in sim with measured latencies and noise.

## 2. Open datasets

| dataset | contents | licence | what it gives us |
|---|---|---|---|
| [DeepMind ball states](https://github.com/google-deepmind/competitive_robot_table_tennis) | 15,792 states just after a hit (13,088 rally, 2,704 serve): position, velocity, **spin**; MuJoCo notebook | **CC-BY 4.0** data, Apache-2.0 code | the person's shot prior (amateur): speed median 5.5 m/s (p5 3.8, p95 7.8), spin median 55 rad/s (8.7 rps, p95 16.5 rps). Loader `roplay/rally/shot_data.py` (frame z assumed = above the table top: check) |
| [SpinDOE](https://cogsys-tuebingen.github.io/spindoe) | launcher trajectories with accurate spin (dotted ball, 350 fps) | CC BY-NC-SA 4.0 | check flight + bounce with spin (evaluation only) |
| [AIMY launcher set](https://arxiv.org/abs/2210.06048) | 3,761 trajectories, up to 15.4 m/s / 192 rad/s | UNVERIFIED | same |
| [TT3D eval](https://github.com/cogsys-tuebingen/tt3d) | 130 3-D trajectories at 200 Hz + 2-D views | MIT repo, data licence unstated | monocular -> 3-D lifting benchmark |
| [OpenTTGames](https://lab.osai.ai/) (TTNet) | 120 fps HD match video, 4,271 bounce / net events, 2-D ball | CC BY-NC-SA 4.0 | 2-D ball / bounce detector (research only) |
| [RacketVision](https://huggingface.co/datasets/linfeng302/RacketVision) | 435k frames, 3 sports; ball + racket keypoints | MIT | racket pose -> reading the person's stroke |
| [TT4D](https://arxiv.org/abs/2605.01234), [LATTE-MV](https://arxiv.org/abs/2503.20936) | 3-D reconstructions of broadcast play (146 h / 50 h), spin, human meshes | release announced, UNVERIFIED | shot placement + stroke priors if released |
| [Sony "1000 Rallies"](https://arxiv.org/abs/2606.25620) | > 1,000 rallies with 1 kHz ball + spin | not stated, no download | spin estimator if released |
| [TTSwing](https://datadryad.org/dataset/doi:10.5061/dryad.0zpc8677f) | 90k swings, racket IMU | Apache-2.0 repo | racket acceleration statistics |
| P2ANet, TTStroke-21, Extended OpenTTGames, BlurBall | stroke labels / blur-aware ball, 2-D | unstated / research agreement / CC BY-NC-SA / MIT | stroke classification, ball detection |

No public marker mocap of table-tennis strokes was found; AMASS has none confirmed.

## 3. Ball physics with published parameters (`roplay/rally/ball_physics.py`)

| quantity | value we use | published range | source |
|---|---|---|---|
| ball | 2.7 g, 40 mm, thin shell I = 2/3 m r^2 | ITTF laws 2.3.1-2 | ITTF |
| drag | a = -kd \|v\| v, C_D 0.50 -> kd 0.140 1/m | C_D 0.55 at 2.5 m/s, 0.37-0.45 at 17.5 m/s | [Sony 2026](https://arxiv.org/abs/2606.28805) |
| Magnus | F = C_M rho V (w x v), C_M = 0.37 - 8.0e-4 \|w\| (>= 0) | Sony fit at 7.5 m/s; lift crisis near S ~ 0.5 ([Miyazaki 2017](https://www.ru.uec.ac.jp/e-bulletin/topics/2017/fluid-mechanics-of-table-tennis-balls-discovery-of-spin-crisis.html), curve UNVERIFIED) | Sony 2026 |
| spin decay | 0 | no published number; Sony and Gossard keep spin constant | -- |
| table restitution | e = 0.98 - 0.02 \|v_n\| (0.94 at 2 m/s, 0.88 at 5) | ITTF drop 30.5 -> ~23 cm: e ~0.88 at 2.4 m/s | Sony 2026; ITTF 2.1.3 |
| table friction | Coulomb mu 0.25, slide-or-roll switch (alpha = min(2/5, mu (1+e) \|v_n\| / \|slip\|)) | 0.25-0.3 | Sony 2026; [Nakashima 2010](https://nagoya.repo.nii.ac.jp/records/12580); Gossard serve paper (0.3) |
| rubber restitution | e = 0.878 - 0.020 \|v_n\| (0.84 at 2 m/s, 0.78 at 5, 0.68 at 10) | slope 0.017-0.021 | Sony 2026 Table IV; [Gossard 2026](https://arxiv.org/abs/2604.11349) |
| rubber grip | elastic: the contact point's slip comes back reversed x e_t = 0.819 - 0.010 \|slip\| | anti-spin e 0.53, mu 0.2 | Sony 2026 |

Twin checks (`tests/test_rally_ball_physics.py`): a 30.5 cm drop rebounds 23-27 cm; topspin dips and
kicks long, backspin floats and checks; a flat ball slides and leaves the table with topspin; a blocked
topspin ball jumps up off a vertical face, backspin drops.

**The twin's scene was off.** `PingPongScene()` (soft, unchanged default) vs the model, 12 table
bounces (2-6 m/s, +-150 rad/s): mean tangential error **0.71 m/s**, spin error 56 rad/s; rubber 0.58 /
1.51 m/s, i.e. spin hardly changes a block. `PingPongScene(contact="published")`: table 0.07 / 0.11 m/s
(MuJoCo with `solreffriction="0 -200"`: a hard friction constraint that reaches the Coulomb limit), blade
exact (analytic impact with the blade's own velocity, since MuJoCo's contact can't give rubber's
elastic grip), air from `BallParams`. `RallyTwin(contact="published")` also makes the twin person aim
with the same physics. What it changes: a flat 4 m/s ball leaves the table at ~2.8 m/s instead of ~3.7,
so balls arrive at the robot slower and steeper -- and slow feeds die before a robot standing 0.6 m back
can reach them (section 4).

Calibration hook (`roplay/rally/ball_calib.py`, `scripts/rally_calibrate.py`): each recorded flight is
split at its bounce, both halves fitted with the spin-aware model, the incoming ball flown down and the
outgoing one back to the bounce -> (v_in, spin_in, v_out) per bounce -> e0 (and the slope when the
bounces span >= 1 m/s of normal speed) and mu by least squares. Self-test on the twin, 15-20 flights at
30 Hz: published table recovered (mu 0.24 vs 0.25); the soft table found to have **mu 0.04, e0 ~1.0**
(the weak friction above). `BallParams.save/load` carries the result to the predictor.

## 4. Speed caps: what the arm can do, which balls it can return

`roplay/rally/cap_analysis.py`, `scripts/rally_cap_study.py` -> `out/ping_pong/cap_study.json`.
Twin arm (vendor model, today's mount, `PaddleKin`), rally stand (0.60 m behind the end line), the
swing library's reachable poses (all faces over the window), published ball physics.

### 4.1 Blade speed envelope

Fastest blade speed with every joint at |qdot| <= cap (vertex of the joint-box image); m/s:

| cap rad/s | ready pose, any direction | ready, along the face normal | window median / max, any | window, along normal (median / max) | one joint only (median) |
|---|---|---|---|---|---|
| **0.3** | **0.56** | **0.50** | 0.62 / 0.83 | 0.51 / 0.77 | 0.18 |
| 0.6 | 1.12 | 1.01 | 1.24 / 1.65 | 1.01 / 1.53 | 0.36 |
| 1.0 | 1.86 | 1.68 | 2.06 / 2.75 | 1.69 / 2.55 | 0.60 |
| 1.5 | 2.79 | 2.51 | 3.09 / 4.13 | 2.53 / 3.83 | 0.90 |
| 2.5 | 4.65 | 4.19 | 5.16 / 6.88 | 4.22 / 6.38 | 1.51 |

Upper bounds: any acceleration / jerk limit, the controller's lag and a min-jerk profile (peak speed for
an instant) lower them. The planner's push pre-screen used one joint's lever (0.6 m per rad/s); the
coordinated number is ~1.7 (`swing.LEVER`, a twin knob; section 4.3).

### 4.2 Returnable balls by cap (upper bound)

Per incoming ball: least push (m/s along the face normal) that lands it on the person's half, over every
reachable contact point on its path and every library face; the cap that push needs at that pose;
**react** adds the move from the ready pose, started 0.27 s after the person's hit (3 frames at 30 Hz +
50 ms pipeline + 50 ms plan + 70 ms arm lag), acceleration 25 rad/s^2; **preset** = the paddle already
waits where the ball comes (zone game), push only. Perfect prediction. Shares of balls:

| shots (n) | reachable | median push | react 0.3 | 0.6 | 0.8 | 1.0 | 1.5 | 2.5 | preset 0.3 | 0.6 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all (215) | 75% | 1.25 m/s | **1%** | 26% | 48% | 57% | 65% | 71% | **25%** | 64% | 73% |
| gentle 5-6.5 m/s (40) | 93% | 1.2 | 0 | 20 | 60 | 70 | 75 | 85 | 0 | 78 | 93 |
| topspin drive (40) | 100% | 0.7 | 3 | 70 | 85 | 85 | 100 | 100 | **97** | 100 | 100 |
| fast drive 7-9 m/s (15) | 100% | 0.5 | 13 | 60 | 93 | 93 | 100 | 100 | **100** | 100 | 100 |
| backspin push (40) | 62% | 1.45 | 0 | 3 | 35 | 53 | 57 | 60 | 0 | 30 | 60 |
| sidespin (40) | 88% | 1.15 | 0 | 23 | 45 | 62 | 78 | 82 | 0 | 82 | 88 |
| slow feed 4.2-5 m/s (40) | 23% | -- | 0 | 0 | 0 | 0 | 0 | 15 | 0 | 17 | 17 |
| **DeepMind real human hits (150)** | 77% | 1.2 | **0** | 10 | 28 | 32 | 45 | 61 | **33** | 69 | 76 |

The DeepMind row: 150 random human rally hits from the CC-BY dataset (speed median 5.5 m/s, spin median
60 rad/s), not aimed at the robot's zone, so they spread wider: reacting is harder than for our scripted
person (median cap 1.7 rad/s), presetting a little easier (more of them are fast topspin).

Reading it:
- **At 0.3 rad/s returns exist only as blocks of fast / topspin balls into a paddle that is already
  there** (6% of all balls are returned by a completely still paddle: the face angle alone). The person
  must attack the called zone; a gentle or backspin ball needs 1.2-1.45 m/s of push, 2.5-3x what the
  arm has.
- **A friendly rally is a 0.8-1.0 rad/s question** in this bound (gentle 60-70%, all 48-57%); above
  1.5 rad/s reach, not speed, limits (75% of balls pass a reachable point from one stance; the rest go
  wide to the backhand -- the waist / base would have to move).
- **Slow feeds don't work from 0.6 m back** on a realistic table: a 4-5 m/s ball loses ~30% of its
  speed in the bounce and drops below the window or bounces twice before the robot can reach it. A slow
  game needs the robot closer (the stand / reach trade-off, `docs/research/ping_pong.md` sec. 9) or the
  person feeding deeper.

### 4.3 Full twin rallies at lower caps

`scripts/rally_eval.py`, the whole twin stack (30 Hz eyes, EKF, swing library + refine, feedforward,
gate), person feeding the middle (+-15 cm, gentle 5-6.5 m/s), 3 seeds, the **soft** scene (as in
`ping_pong.md` sections 8-12), swing speed limit = the cap, command cap 1.05x. `--lever` 1.6 = the
coordinated push pre-screen. Files `out/ping_pong/capsweep_v*_l*.json`.

| cap rad/s | returned (lever 0.6) | returned (lever 1.6) | longest rally | paddle ever over the table? | top reasons no swing was planned |
|---|---|---|---|---|---|
| 0.3 | -- | 9 / 21 (43%, 4 rallies a seed) | 3 | no | no face / push lands it |
| 0.6 | 12 / 36 (33%) | 12 / 36 (33%) | 3 | no | no face / push lands it |
| 1.0 | 17 / 53 (32%) | 17 / 53 (32%) | 3 | no | push (needs 1.0 m/s), stroke out of reach, time |
| 1.5 | 25 / 61 (41%) | 28 / 64 (44%) | 3-4 | yes (>= 17 cm) | stroke out of reach, push, time |
| 2.5 | -- | 77 / 113 (68%) | 8 (cap) | yes (>= 17 cm) | reach, time |

0 faults everywhere. **Up to 1.0 rad/s the soft twin's "returns" are the held ready paddle**: almost no
swing is planned (the paddle never leaves its ready pose behind the table), balls fed at it come back
because the soft scene's rubber returns ~0.92 of the normal speed and its table keeps ~94% of the
ball's horizontal speed. The upper bound on the published physics (4.2) says those same gentle balls
need 1.2 m/s of push. So the soft twin flatters low caps; real swings start to count at 1.5 rad/s and
dominate at 2.5. The coordinated push pre-screen changes little (+3 points at 1.5): timing and reach
bind first, not push.

On the **published** scene (same feed, 2.5 rad/s, 10 rallies x 3 seeds): EKF **35%** (16 / 46, longest
rally 3) vs spin-aware predictor **40%** (20 / 50, longest 7) -- vs 68% on the soft scene. A real table
costs the current stack about half its returns, mostly "net or wide" (the face / push chosen for a ball
that arrives slower and steeper than the EKF thinks) -- this is what the calibration hook and the
spin-aware predictor are for. Mixed spin shots (same set-up): EKF 32% (14 / 44) vs spin-aware 35% (16 / 46); backspin pushes 0 / 7 ->
3 / 8, topspin drives 7 / 10 -> 4 / 8 (samples of ~10 per kind: +-15 points; treat as "not worse", not
as a measured gain). **At 0.3 and 1.0 rad/s on the published scene: 0 returns** (0 / 18 each, 6 rallies
x 3 seeds, spin predictor): the held paddle no longer sends gentle balls back (7 / 18 touched it and
went into the net or wide), and at 1.0 rad/s the planner finds no swing ("contact pose / stroke out of
reach", "needs 1.0-1.25 m/s", "not enough time", and balls passing under the window). Against the
upper bound's 57% at 1.0 rad/s, the gap is the planner (tuned at 2.5 rad/s: short strokes, contact
window 40-80 cm in front of the shoulder) -- a low-cap rally needs its own stroke design (longer
run-ups started earlier from a coarse prediction, contact lower / nearer), not just a lower limit.


## 5. Spin-aware prediction (`roplay/rally/spin_fit.py`)

`SpinAwareEKF` keeps the EKF (its reset / reversal logic and velocity sigma) and replaces the path:
Levenberg-Marquardt over the track since the last hit, state [p0, v0, topspin, sidespin] through the
published model (bounce included), a 120 rad/s Gaussian prior on spin, staged cold start (the bounce makes
the cost kinked), 2 warm iterations a frame. Drop-in for the planner (`rally.predictor = "spin"`,
`rally.ball_prm`); its spin also feeds the paddle contact when picking a face (`swing.SPIN_CTX`).

`scripts/rally_predict_eval.py` (40 mixed shots, the twin's 30 Hz eyes with their range noise; error
where the ball crosses the contact plane x = -1.75 m after its bounce; median, p90 in brackets):

| table | predicted ... before contact | EKF (no spin, Kz/Kxy fitted to the soft table) | spin-aware fit |
|---|---|---|---|
| published | 0.4 s | 21 cm (32), 96 ms | **6.9 cm (14), 19 ms** |
| published | 0.3 s | 14 cm (23), 74 ms | **4.6 cm (8), 12 ms** |
| published | 0.2 s | 7.3 cm (12), 35 ms | **3.1 cm (9), 8 ms** |
| soft | 0.3 s | **2.9 cm (14)**, 6 ms | 17.5 cm (41), 93 ms (published params: wrong table) |
| soft, after calibration (20 tosses) | 0.4 / 0.3 / 0.2 s | 2.9 (17) / 2.9 (14) / 3.3 (9) cm | 6.8 (13) / 3.7 (8.5) / **2.2 (5.1)** cm |

With perfect eyes the fit is 2.2 cm median (model error) vs the EKF's 23 cm on the published table:
the EKF's fixed bounce is the problem there, not noise. With the twin's noise, early predictions are
noise-limited (stereo sigma ~4 cm at 3.5 m): eyes still matter most early. Compute: 25-65 ms a frame in
Python on the Mac -- over the 33 ms frame budget, so on the Thor it needs a compiled flight model (or
fewer frames per fit) before it replaces the EKF there.

In full rallies (section 4.3, published scene, 2.5 rad/s): gentle 35% -> 40% (longest rally 3 -> 7),
mixed spin 32% -> 35%; small samples. `rally.predictor` stays "ekf" by default.

## 6. Recommended plan

Ordered; each stage gated on the one before. Nothing raises the robot's cap without the user.

**Stage R0 -- twin realism (now, twin only).**
1. Make `contact="published"` the twin's default for ping pong once the robot's table is measured (R1),
   with `BallParams` from the calibration hook; until then report both (soft numbers flatter low caps
   and gentle balls).
2. Give the person the DeepMind shot distribution (`shot_data.py`) next to the scripted kinds: real
   amateur speeds / spins (median 5.5 m/s, 8.7 rps) instead of our guesses. The cap study on 150 of
   those shots (section 4.2, last row): reacting needs ~1.7 rad/s for half of them; preset 33% at 0.3.
3. Predictor: compile the flight model (numba / C) so a spin-aware fit costs < 5 ms a frame; tighten the
   spin prior early in a track (early predictions are noise-limited). Then switch the default.

**Stage R1 -- Robot day, at 0.3 rad/s (measurements; the arm hardly moves).** Add to
`docs/research/ping_pong_robot_day.md` stage 1:
1. **Table bounce:** ~20 hand tosses (flat, plus some top / back spin) bouncing once on the robot's half
   within ~2.5 m of the head, recorded by the stereo stage; `scripts/rally_calibrate.py --obs` -> e0,
   slope, mu. (DeepMind: an 8% table-restitution error cost 36% of returns.)
2. **Rubber:** balls dropped / tossed onto the paddle held still in the gripper (zone pose) -> rubber
   e0 and grip (same fit, the paddle's face as the surface). Our paddle's rubber is unknown.
3. **Eyes:** stereo noise vs range on a ball held at 1-4 m (the twin assumes 0.4 cm + 0.3 cm/m^2);
   frame-to-observation latency.
4. **Arm at its cap:** coordinated 0.3 rad/s moves of all 7 joints, measured blade speed (the twin says
   ~0.5 m/s), command -> motion lag, and the controller identification the feedforward needs.

**Stage R2 -- the one return 0.3 rad/s allows: "block the drive" (twin first, then robot).** The robot
calls a zone, sets the paddle there with the face the planner picks for a topspin drive into that zone,
and holds; the person attacks the zone with topspin. Upper bound: 97% of such drives come back off a
still or ~0.5 m/s paddle. Needs: a face chosen from the predicted ball (not a fixed ready face) inside
the zone game, the spin-aware contact model, and the person-in-reach rule as today. Twin-test it with
`contact="published"` before any robot time.

**Stage R3 -- a slow friendly rally (needs the user's speed decision).** On realistic physics the upper
bound is 48-57% of balls at 0.8-1.0 rad/s and ~70% from 1.5 rad/s; the current stack needs 2.5 rad/s
for 35-40% on the published table (68% on the soft one). Before asking for a cap, build the low-cap
stroke (long run-ups from a coarse early prediction, contact nearer the body, re-aim only across the
face) and show it in the twin at 1.0 rad/s. Then a robot test at the cap the user picks, with
measured accel / jerk limits (unknown today) and the safety layers of `ping_pong.md` section 8.

**What needs the robot:** table + rubber bounce, stereo noise / latency, arm speed / lag / controller at
the cap (R1); anything with the arm faster than 0.3 rad/s (R3, the user's decision). Everything else in
R0 / R2 is twin work.

## 7. Files

- `roplay/rally/ball_physics.py` -- published-parameter flight / table / rubber model (+ `BallParams` save / load)
- `roplay/sim/ping_pong_scene.py` -- `contact="published"` (Coulomb table, analytic rubber, published air); default unchanged
- `roplay/rally/spin_fit.py` -- spin-aware fit + `SpinAwareEKF`; `rally_play.make_predictor`; `swing.SPIN_CTX`, `swing.LEVER`
- `roplay/rally/ball_calib.py`, `scripts/rally_calibrate.py` -- calibration hook (bounces -> table e0 / slope / mu; optional whole-track fit of cd etc.)
- `roplay/rally/cap_analysis.py`, `scripts/rally_cap_study.py` -- blade speed envelope + returnability by cap
- `roplay/rally/metrics.py`, `scripts/rally_eval.py` -- rallies with per-ball return rate by kind / speed / spin / placement; `--contact`, `--predictor`, `--vel/--cap`, `--lever`
- `roplay/rally/shot_data.py` -- DeepMind ball states (CC-BY 4.0) as the person's shots
- `roplay/rally/sim_launcher.py`, `twin.py` -- the person aims with the published physics when the scene uses it
- `tests/test_rally_ball_physics.py`
- `roplay/rally/block.py`, `scripts/rally_eval.py --mode block`, `tests/test_rally_block.py` -- stage R2 (section 8)


## 8. Stage R2 results: "block the drive" in the twin (2026-12-04)

`roplay/rally/block.py` (`BlockGame(rally).play(zone)`), `scripts/rally_eval.py --mode block`,
`tests/test_rally_block.py`. **The robot's own profile, 0.3 rad/s, no speed override anywhere**; block
plans at 0.28 rad/s (`BLOCK_LIM`), commands clamped by `rally_play.Drive` under the cap, every rally
safety layer unchanged (route + glide with the gate and person check, `swing.check_plan` with
FAST_MARGIN and a stop from contact, smooth stops on a stop word / person, the live clearance watch).

**How it plays.**
1. *Before the hit (per zone, cached):* the robot simulates the drives it asks for (the attack mix aimed
   through the zone, published physics, spin-aware rubber) at 5 candidate contact points just inside its
   end line (x -1.33..-1.23, z 0.26-0.30), ranks faces by the upper bound, and re-scores the reachable
   ones with what the arm really does there: **hold** (the set pose's own face) or **push** through the
   point at the push the arm has at that pose. That push comes from a linear program on the blade
   Jacobian (max speed along the face with every joint <= 0.28 rad/s, no sideways rub): **0.2-0.5 m/s
   depending on the zone** (middle ~0.25, forehand ~0.5); holding the face fixed during the push gives
   only ~0.1, letting the blade also slide gives the cap study's ~0.45. The set pose waits 3 cm back
   along the push. The person is asked to aim at the chosen point (`Rally.target`).
2. *After the hit (per ball):* the spin-aware predictor (its spin prior centred on the expected attack,
   `spin_fit` `spin_mean`) predicts the path; the planner decides by the contact model: **hold** (the
   still face lands it), **push at the speed this ball needs** (the set's push, timed so the blade passes
   the point at that speed; it waits for the next frame while the push needn't start yet), or a still /
   pushed block with the blade slid across its face or turned up to 10 deg (`nudge`: least max-joint
   travel by LP) when the ~0.2 s allow it (8 of the 29 pushes on the attack run slid the blade; none turned the face).
3. Balls over the profile's `max_safe_ball_speed_ms` (6.5 m/s: "the arm holds still") get no motion;
   the set is chosen knowing that. `--fast-push` (twin flag) lets them have the push too.

**Results** (3 seeds x 30 points, zones middle / forehand / backhand x 10 each; `out/ping_pong/block_*.json`):

| physics | person's shots | returned | by kind | faults | paddle peak (m/s) |
|---|---|---|---|---|---|
| **published** | attack (60% topspin drive 5.5-6.5 m/s, 40% fast drive 7-9 m/s) | **66 / 90 = 73%** (seeds 67 / 77 / 77) | topspin **45/52 = 86%**, fast **19/32 = 59%**, fell back to gentle 2/6 | 0 | 0.41 |
| published | attack, `--fast-push` | 67 / 90 = 74% | topspin 86%, fast 62% | 0 | 0.42 |
| published | attack, zero-mean spin prior (ablation) | 63 / 90 = 70% | topspin 77%, fast 66% | 0 | 0.43 |
| published | **DeepMind human hits aimed at the zone** | **56 / 90 = 62%** (50 / 57 / 80) | top 47/70 = 67%, back 3/5, side 3/6, flat 3/9 | 0 | 0.37 |
| published | the rally doc's mixed person (gentle / backspin / sidespin / wide) | 28 / 90 = 31% | topspin 84%; backspin, sidespin, wide 0% | 0 | 0.38 |
| soft | attack | 53 / 90 = 59% | topspin 54%, fast 4/9 (the soft-model person often can't aim a fast drive there: 31 fell back to gentle, 71%) | 0 | 0.41 |
| soft | DeepMind aimed | 46 / 90 = 51% | top 44%, side / flat ~70% (the soft rubber's lively bounce) | 0 | 0.31 |

By zone (published attack): middle 22/30, forehand 22/30, backhand 25/30. Safety: 0 robot faults in
every run, measured paddle >= 12.2 cm over the table (the limit is 12; the low point is the rung-0
route out of the tuck, not the block), >= 1.13 m from the net, no aborts; the test checks every command
step <= 0.3 rad/s and the torso / head / left arm untouched. Paddle speed while a ball is in play
<= 0.41 m/s; ~2/3 of balls are blocked by the still paddle (decisions: 61 hold, 29 push on the attack).
The soft scene is for comparison only (section 4.3: its rubber flatters still paddles but its person
aims differently); it used the soft table's calibrated BallParams.

**Against the 97% upper bound** (perfect prediction, best contact point on the path, push up to the
coordinated 0.5 m/s): topspin drives 86%. What's missing:
- **Time.** From a usable prediction to contact a drive leaves ~0.2-0.35 s; a 0.28 rad/s arm needs
  ~0.2 s for even a 5 cm push stroke and 0.4-1 s for a 5 deg face turn or a 4 cm slide. So the face is
  chosen per zone from the predicted drives, and per ball mostly hold / push speed (8 of 29 pushes were
  also slid across the face; no per-ball face turn fitted in time). Early predictions (before the robot-side bounce) were poor with a zero-mean spin prior;
  centring the prior on the expected topspin is +9 points on topspin drives.
- **Fast drives** are held still by the fast-ball rule; allowing the push adds little (+3 points): at
  0.2-0.3 m/s it rarely changes a 3.3 m/s ball's fate. A fast drive's still-block face differs from a
  topspin drive's push face; one set serves both.
- **Push available** is 0.2-0.5 m/s, not 0.5 everywhere: the middle zone's pose gives ~0.25.
- The model's landing margin (15 cm inside the lines, 3 cm over the net) is conservative: some
  "doesn't land" holds still came back.
- DeepMind hits: a third of the rows (45 / 135) couldn't be aimed through the zone with their speed and
  spin (fast flat / sidespin ones) and were skipped -- the 62% is over the aimable ones.

**What's still needed on the robot (stage R1 measurements, section 6) before trying R2 there:**
1. **Rubber** (most important here): restitution and grip of our paddle held still in the zone pose
   (drops / tosses onto it) -- the whole hold-vs-push decision and the set face hang on the spin-to-jump
   grip (published Sony values today).
2. **Table bounce** (e0, slope, mu) -- the contact point's height and the spin after the bounce.
3. **Arm at 0.3 rad/s:** command -> motion lag and the blade speed a short coordinated push really gets
   (the twin's LP says 0.2-0.5 m/s); a 3 cm / 0.25 m/s push timed to +-20 ms.
4. **Eyes:** stereo noise and latency in the first 0.15 s after the person's hit (the push must start
   ~0.2 s before contact) and the robot's predictor compute (the spin fit is 25-65 ms a frame on the Mac).
5. Then on the robot: the zone game with the person attacking a called zone, the arm at its own cap,
   held still first (set face only), then with pushes.


## 9. Overnight 2026-12-05: ball eye, fast predictor, R1 kit, low-cap stroke (twin + offline only)

Full report: `docs/reports/PINGPONG_REPORT.md`; per-stage detail in `docs/research/ping_pong_ball_eye.md`
and `docs/research/ping_pong_overnight_1205/stage{2,3,4,5}_*.md`. Nothing ran on the robot; the profile
stays at 0.3 rad/s; no shared safety code changed.

**Stage 1 -- the robot-side ball eye (synthetic, held-out backgrounds).** Camera: the head stereo pair
(1920x1536 JPEG, 30 fps, 5.98 cm baseline; lens still unread), decoded at 1/2; the head RGB-D is too
coarse for the ball. A 0.36 M-parameter two-frame heatmap net (`roplay/rally/ball_net.py`), trained on
`ball_synth.py` footage (MuJoCo twin views + the G2's real head frames as backgrounds and depth for
occlusion, motion blur over 0.5-16 ms exposures, noise, JPEG), plugged into `StereoTracker(detector=,
refine=)` with a new stereo patch-correlation refinement. Whole DeepMind flights at 30 Hz (40 flights):

| tracker | found | wrong fix (> 10 cm) | error < 1.5 / 1.5-2.5 / 2.5-3.5 m (median mm) | ms a pair (laptop) |
|---|---|---|---|---|
| colour blobs (today, orange only) | 80% | 16% | 7 / 16 / 29 | 10 |
| **net v3 + refine** (orange + white) | **96%** | **1.0%** | **1.6 / 9 / 13** | 13 (decode 6.5 of it) |

The colour tracker's wrong fixes (wooden desks, cans, skin paired across views) are the bigger problem
than its misses. In the closed loop on the *plain* twin render (R2 block, 3 x 30 points) the net does not
win (60% returned vs colour 66%, noise model 69%: within noise, and the plain render is colour's best
case), so the rally default stays the colour tracker until real footage decides. The net's weak spots: beyond 2.5 m (72% found) and still balls on unfamiliar plain
backgrounds (the R1 kit's twin eye step: fails at 1-2 m where colour passes). Thor estimate ~15-25 ms a pair
tracking (unmeasured). Robot-day protocol: `ping_pong_ball_eye.md`.

**Stage 2 -- predictor.** The spin-aware fit compiled with numba (`flight_jit.py`): **22 -> 1.1 ms a
frame** median (p90 38 -> 1.4), outputs bit-identical on 2,285 recorded frames. A spin prior centred on
DeepMind's amateur spin for the ball's speed (`prior="dm"`) helps on human shots (0.4 s before contact:
within 10 cm 58-60% -> 66-71%), costs ~1 cm on big-spin scripted shots; default unchanged. Fixed: the fit
froze on tracks longer than 1 s. The first 0.15-0.25 s stay noise-limited (20-38 cm).

**Stage 3 -- R1 kit** (`scripts/rally_r1_kit.py eyes / table / rubber / arm`, protocol
`ping_pong_r1_protocol.md`): twin dry-runs pass for eyes, table (mu 0.17 vs 0.25: low but in tolerance),
arm (lag recovered to the ms, camera stamp offset 23 vs 25 ms); **rubber grip e_t0 is weakly
determined** (0.80-0.97 vs 0.819) because the head sees the blade's back. Found: the tuck -> ready route
passes 4.6 cm from the table's body (robot-day bar 10 cm); the backhand block pose is at joint 2's limit
(4 pushes refused by the gate).

**Stage 4 -- low-cap stroke (1.0 rad/s as a twin parameter).** `roplay/rally/lowcap.py`: early coarse
run-up to a backswing, quintic re-plans from the arm's current state, contact 15-62 cm from the shoulder,
coordinated push. 3 seeds x 30: **1.0 rad/s 31% gentle / 31% DeepMind** (current planner 3% / 7%:
held-paddle bounces only); 0.6 and 0.3 rad/s: no real strokes. G2's >= 50% is **not met**; the upper bound
at 1.0 is 70% (gentle). Misses are lateral (10-50 cm): early predictions are noise-limited and moving the
blade to the robot's right is the arm's slow direction. Safety at 1.0 (twin): 0 faults, paddle >= 17 cm
over the table, stops in 40-50 ms (2.4-3.5 cm); stop distance depends on the robot's unmeasured braking
(2.5 cm at 25 rad/s^2, 12 cm at 5); at 1.0 rad/s the blade travels 93 cm in the stage 1-2 person-watch
0.5 s silence timeout -- needs <= 0.2 s before any such test (a safety-layer change: the user's call).

**Stage 5 -- R2 block at 0.3 rad/s:** re-run reproduces 73% attack (fast drives 56%) / 63% DeepMind, 0
faults; one change tried (set-face ranking with fast balls held) gave identical results and was
reverted. The fast-drive lever is the held face against fast topspin, i.e. our rubber (R1).

## 10. Run 2, 2026-12-06: robot-day readiness + P2 levers (twin + offline only)

Full report: `docs/reports/PINGPONG_REPORT_1206.md`; data summaries and the P2 ready pose in
`docs/research/ping_pong_run2_1206/`. Goals renamed P1 / P2 / P3 (block at 0.3 rad/s; return a gentle feed at a
twin cap; 5-shot rallies). Nothing ran on the robot; the profile stays at 0.3 rad/s; no shared safety code changed.

**Route-in clearance.** Every glide route (tuck -> ready -> zones -> ready -> tuck) now keeps the paddle 17 cm from
the table's body on every straight joint leg (runbook 14 cm + fit + tracking; or no closer than its own ends), the
rally gate, 1 cm from the robot's body, and the position rules on every via pose (`routine.route` / `route_home`).
Twin: 4.6-5 cm before, 17.1 cm planned and measured after; tuck -> ready takes 16 s. A route may leave a pose
already near the body (a swing ended at -13 mm in the IK's body model and stranded the arm in one run).

**P1 (0.3 rad/s).** The backhand block stroke ended on joint 2's limit (the gate refused 6 R1 pushes). A set is now
accepted only if the whole push stroke keeps 0.05 rad from every limit; R1 dry-run 27 moves / 0 refused. Cost:
attack 73.3% -> 65.6% (backhand 24 -> 20 of 30), DeepMind 63% -> 60.0%; 0 faults. Re-scoring the pulled sets
recovered attack (71%) but lost DeepMind (52%): not kept.

**P2 levers (1.0 rad/s, twin parameter).** With the true flight, only 14% of low-cap strokes can reach their
backswing in time from the old ready pose; a ready pose picked from where the backswings are (8 cm in, 7 cm right,
6 cm lower) reaches 51%. Gentle feed, 3 x 30, 0 faults everywhere:

| | base | `dm` prior | ready pose | ready + `dm` | + net-eye noise (what-if) | + 60 fps too (what-if) |
|---|---|---|---|---|---|---|
| 1.0 rad/s | 28.9% | 35.6% | 40.0% | **55.6%** | 61.1% | 64.4% |

DeepMind shots at 1.0: 30.0% -> 46.7%. At 0.3 / 0.6 the stroke still makes (almost) no swings; the ready pose
alone lifts held-paddle returns 3% -> 20-28%. Seed spread is large (67 / 63 / 37%). Safety at 1.0 with the P2
configuration: 0 faults, paddle >= 16.5 cm over the table, stops measured in the twin 3-4 cm from 1.1-1.25 m/s;
blade stop distance 2.5 cm at 25 rad/s^2, 12 cm at 5 (0 strokes break the gate at either). The R1 kit's twin stop
without feedforward decelerates at only 3.6 rad/s^2 -- the robot's braking (now measured by the R1 arm step)
decides which row applies, and the 0.5 s person-watch timeout (93 cm of blade travel at 1.0 rad/s) is still open.

**Ball eye.** `roplay/rally/ball_eye.py`: full-res far crops as a fallback when the 1/2-res net pairs nothing
(default), colour blobs as a further fallback for still balls (opt-in: on whole flights they paired strays while
the ball was hidden, wrong fixes 1.0% -> 3.2%). Synthetic, cold start: 95.5% right / 2.3% wrong (net 94.6 / 2.3);
beyond 2.5 m 97.3% vs 94.5%. Whole flights: equal to the net (95.8 / 1.0%). With the colour fallback every R1
still-ball hold is found. Cost: a full-res JPEG decode (18 ms a pair here) whenever nothing pairs -- p90 ~30 ms;
needs hardware JPEG decode on the Thor. TensorRT 11 fp16: 0.53 ms whole frame,
0.07 ms window on the RTX 5090 Laptop (Thor estimate 3-6x slower on the GPU side; CPU decode dominates).

**Robot day in one walk.** `scripts/robot_day_pingpong.py`: check -> 0b -> eye replay -> latency -> R1 eyes ->
paddle -> glide -> R1 table / rubber / arm (now with braking: stop word mid-sweep, measured stop time, blade travel,
deceleration). Twin: 9 of 10 PASS (rubber's known measurement lines); every arm command <= 0.294 rad/s.

## 11. Run 3, 2026-12-06: sim v2 -- human opponent, swing reading, human-shaped strokes (twin + offline only)

Full report: `docs/reports/PINGPONG_REPORT_SIMV2.md`; summaries and example images in
`docs/research/ping_pong_simv2_1206/`. Nothing ran on the robot; the profile stays at 0.3 rad/s; no shared safety code
changed.

**Swing self-body check.** Run 2's routes kept 1 cm from the robot's body, but swings didn't: one ended at -13 mm in
the IK's body model. `swing.check_plan` (every 5 ms sample + the stop pose) and the late re-aim now keep
`SWING_BODY_GAP` (the routes' rule) or, from a start already nearer, never come closer. Cost: none in the P2 / P1
configurations (55.6% / 65.6% / 60.0% unchanged); 11 plans refused in the base 60 fps config. P2 over 10 seeds: 55.3%,
3 seeds under 50%.

**Data.** Nothing public with commercial terms pairs a hitter's pose with the ball's outcome. OpenTTGames (CC BY-NC-SA,
side camera, 120 fps) is the eval set: 402 lifted stroke clips (RTMW-l whole body + a table-calibrated least-squares
lift), 335 with a landing. TT4D is the only large pose + outcome set and is non-commercial.

**Opponent.** A procedural capsule hitter (and crowd) in the twin's camera, depth and LiDAR renders. With it moving
in frame, the ball eye v3 loses a quarter of its detections (recall 100% -> 73-75%; 45-49% near the racket; the moving
blade and hands fire the two-frame motion cue). A moving-hitter training bank (procedural, 800 pairs) and a 6000-step fine-tune give v4: 92.6-94.5% with a moving hitter (86-90% near the racket), 0.02 false positives per frame on the hitter, no regression on the standard set; in-distribution only, not the default until a real-frame replay. The person watch
stops at a true 1.08-1.13 m for every approach with head depth + LiDARs, 0 misses; the stop has no margin for latency
or braking, which still needs measuring on the robot.

**Swing reading.** A reader trained on 400 procedural players predicts held-out procedural players' landings to 28 cm
(vs 49 cm without reading). On 274 real strokes it is worse than the mean (53-59 vs 38 cm), and a model fitted to real
strokes (leave one video out) finds no signal either; a single side camera can't see the lateral cue. In the twin at
1.0 rad/s even a perfect reading (oracle) adds +10 points on DeepMind shots and nothing on the gentle feed; at 0.3 /
0.6 rad/s nothing, because the binding limit there is the push, not the time. Not a P2 lever on this evidence.

**Human-shaped strokes.** Backswing / follow-through lean toward the human directions (back and down 33 deg, forward
and up 44 deg; procedural, matching OpenTTGames within 5 deg in the camera's plane) through an LP inside the ramp's
limits; returns unchanged within noise (54.4 vs 55.6% gentle, 50.0 vs 46.7% DeepMind at 1.0 rad/s), blade path 10 deg
from the human vs 20 deg straight. Visually the G2's 20 cm stroke still reads as a block at this cap.

## 12. Run 4, 2026-12-07: speed-cap sweep + rally renders (twin + offline only)

Full report: `docs/reports/PINGPONG_REPORT_CAP.md`; tables, summaries and the per-cap ready poses in
`docs/research/ping_pong_cap_1207/`; clips in `docs/research/ping_pong_renders_1207/`. Nothing ran on the robot; the profile
stays at 0.3 rad/s (every faster cap is a twin `vel_override`); no shared safety code changed.

**Today's stack (the P2 configuration) at each cap**, published physics, 3 seeds x 30, 0 faults everywhere:

| cap rad/s | 0.3 (profile) | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|---|
| gentle feed | 20.0% | 18.9% | 27.8% | 55.6% (10 seeds 55.3%) | 58.9% | 57.8% (10 seeds 55.7%) | 55.6% |
| DeepMind shots | 26.7% | 26.7% | 44.4% | 46.7% (10 seeds 48.3%) | 51.1% | 44.4% (10 seeds 46.7%) | 43.3% |
| per-cap ready pose (retune), gentle / DM | -- | -- | 31.1 / 38.9% | (= P2) | 62.3 / 53.3% (10 s.) | **69.0 / 57.7% (10 s.)** | 67.8 / 51.1% |

The one big step is **0.75 -> 1.0**. Above it today's stack plateaus because of the planner (a ready pose picked for 1.0:
"run-up: not enough time"), contacts (net or wide), the 6.5 m/s fast-ball rule and, growing with the cap, the
measured-paddle watch's smooth stops (gentle 10 seeds: 12 at 1.0, 48 at 2.0 of 300). It is not reach on this aimed feed (0
out of reach) and not the cap (the bound says 99-100% of the same balls are returnable from 1.0). A ready pose picked per cap
(run 2's study at each cap) is a clear gain from 1.5 up (2.0: +13 / +11 points, worst seed 43 -> 57% / 30 -> 47%) and
worse at 0.75. The cap study's bound with the P2 pose: 52 / 65 / 69 / 72% of 365 mixed balls at 1.0 / 1.5 / 2.0 / 3.0
(76% reachable from one stance).

**What the arm uses (twin):** lag behind the command 77 / 112 / 144 / 178 mrad at 1.0 / 1.5 / 2.0 / 3.0 (the 100 mrad
rules are crossed between 1.0 and 1.5). Peak motor torque (with gravity) on joint 4: 55 / 63 / 73 / 82% of its 35 N*m. No
tick at a torque limit. Blade stop travel at 25 rad/s^2: 3 / 6 / 9 / 12 cm; at 5 rad/s^2: 16 / 30 / 46 / 59 cm, with
stop poses breaking the gate from 2.0 up at 5 rad/s^2. The paddle stays >= 11 cm inside the 1.1 m person rule from the
shoulder even then.

**Robot-day reading:** 1.0 rad/s is the P2 target (lag < 100 mrad, no gate break at either braking). 1.5 and then 2.0 with
its own ready pose come next, only if the measured braking is >= ~10 rad/s^2 and the measured lag stays under 100 mrad.
3.0 buys nothing. Still limited at every cap: one stance (24% of a realistic mix is out of reach), the 6.5 m/s rule,
contact / prediction, a punch-like stroke. Found and fixed: a swing library built from a ready pose far from the default
face came out empty and was cached as "nothing reachable" (now refused; atomic cache writes for parallel workers).

## 13. Run 5, 2026-12-07: a natural, human-like stance and strokes (research + twin only)

Full report: `docs/reports/PINGPONG_REPORT_NATURAL.md`; poses, table, summaries and renders in
`docs/research/ping_pong_natural_1207/`. Nothing ran on the robot; the profile stays at 0.3 rad/s; no shared safety
code changed; no download, no install.

**Measured "awkward"** (`roplay/rally/natural.py`): the robot's and a person's bodies reduced to the same points, scalar
features against human bands from published table-tennis kinematics, U = RMS of the scaled deviations (0 = a person). Run 4's
ready pose scores **U 1.92** (elbow above the shoulder: upper arm 128 deg off hanging vs ~8-20; blade tip -65 deg; torso
upright 1 deg vs ~25; free arm hanging straight); its strokes: no trunk turn, 0.1 m backswing, wrist starting first.

**Changes (all twin-side, all through the existing gate / rules / check_plan / body gap):** a static player's stance (torso
leaned 21 deg by the body pitch joints, head pitched back to stay level, free arm retargeted bent in front); **stand back
0.164 m** (the lean moves the shoulder forward by that -- without it returns fell to 14-24%); a human posture prior in the
paddle IK's null space (kept only if PaddleKin's acceptance passes); the ready pose picked for U and reach-in-time; a
kinetic-chain ramp (proximal joints start 35-70 ms earlier); a twin-only waist turn coupled into the FK.

**Result, 3 seeds x 30, 0 faults everywhere** (gentle / DeepMind):

| cap | run 4 | natural + chain | ready U | contact U |
|---|---|---|---|---|
| 2.0 | 72.2 / 52.2% | **52.2 / 51.1%** | 2.00 -> 0.91 | 1.92 -> 0.87 |
| 1.0 | 55.6 / 46.7% | 18.9 / 17.8% ("reach" ready pose: 34.4 / 35.6%) | 1.92 -> 0.78 (reach: 1.69) | 1.87 -> 0.56 |

At 2.0 the natural robot keeps the DeepMind returns and loses 20 points on the gentle feed; at 1.0 a person's ready shape
costs 2/3 of the returns (the slow arm cannot reach the elbow-high backswing in time). The chain fits only at 2.0 (~35% of
strokes). The waist turn shows 2-3 deg per stroke (strokes travel 0.1-0.2 m) and costs 10-18 points: not recommended as is.
Still unnatural: the wrist (70-80 deg deviation) and a raised upper arm -- structural with the face perpendicular to the
gripper's approach; a tilted paddle mount is the next lever. Written up for the owners: the person rule assumes a fixed
shoulder (a waist turn moves it 1-1.6 cm), `real_g2` refuses torso motion unless its torso mode is on, the head pitch
changes the ball eye's view, balance with a leaned torso is not in the twin.

## 14. Run 6, 2026-12-07: a tilted paddle mount (printed adapter) and returns with the natural stance (twin only)

Full report: `docs/reports/PINGPONG_REPORT_TILT.md`. Screen, tables, part spec, sketches, grip loads, ready poses and renders
are in `docs/research/ping_pong_tilt_1208/`.
- Nothing ran on the robot, and the profile stays at 0.3 rad/s.
- No shared safety code changed, and there was no download or install.
- Everything new is an option. The run 4 and run 5 defaults reproduce bit for bit.

**The mount** (`roplay/rally/mount.py`) is tilt about the pads' normal, twist about the handle, and a bend offset past the
TCP. It is modelled as a rigid printed adapter:
- its boxes are in the gate and the IK's self-body check;
- a new paddle-vs-own-arm gap is checked;
- its mass and inertia are on the twin's gripper.

**Screen (276 cases):**
- With no bend offset no tilt is buildable: the blade cuts the fingers. 5 cm past the TCP gives a 10-25 mm finger gap.
- -45 / -30 and -60 / -45 reach 69-75 % of the contact targets in the natural stance, against 25 % today.

**Rally sweep** (3 seeds x 30, gentle / DeepMind, 0 faults in every valid run):

| configuration | cap 1.0 | cap 2.0 | mean | contact U | upper arm at contact |
|---|---|---|---|---|---|
| run 4 (upright, today's paddle) | 55.6 / 46.7% | 72.2 / 52.2% | 56.7% | 1.83-1.92 | 128-132 deg |
| run 5 (natural + chain) | 18.9 / 17.8% | 52.2 / 51.1% | 35.0% | 0.56-0.87 | 75-80 deg |
| upright, **-45 / -30 / 5 cm** | 26.7 / 31.1% | 66.7 / 57.8% | 45.6% | 0.92-1.15 | 52-59 deg |
| upright, -60 / -45 / 5 cm | 55.6 / 32.2% | 50.0 / 31.1% | 42.2% | 1.12-1.27 | 96-104 deg |
| natural, -45 / -30 | 6.7 / 20.0% | 60.0 / 47.8% | 33.6% | 0.69-0.98 | 49-51 deg |
| natural, -45 / -30, no prior at contact | 14.4 / 25.6% | 63.3 / 60.0% | **40.8%** | **0.52-0.85** | 51-59 deg |
| ... + reach margin 5 cm | 13.3 / 26.7% | 60.0 / 58.9% | 39.7% | 0.53-0.84 | 53-57 deg |

**Chosen: -45 / -30, bend 50 mm.** It has the best returns in both stances. It lowers the upper arm and brings the face
normal to 52 deg from the approach axis (90 today).
- **Wrist:** it barely changes (62-86 deg). Only -60 / -45 fixes the wrist (24-33 deg), at the cost of a raised arm and
  DeepMind returns.
- **Stage 3, each lever alone:**
  - Dropping the posture prior at contact is +7 points.
  - A weaker prior does nothing.
  - The full split step improves no cell (mean -5 to -17 points); a 30 % glide trades gentle for DeepMind returns.
    A rest-to-rest glide eats the run-up, and `check_plan` only takes rest starts.
- **Run 4 is not beaten.** At 1.0 the natural stance stays cap-bound.

**Safety, all checks in force:**
- **Reach:** the longer paddle reaches 4-6 cm past the person rule's 1.10 m radius. The opt-in `--reach-margin`
  constrains the strokes and pulls in the widest zone pose; the worst margin is then +0.06 m natural and +0.19 m
  upright.
- **Table:** closer passes upright at 2.0 (0.115 m).
- **Joint 3:** it reaches its URDF torque at twin cap 2.0 (1.03-1.07; 0.6-0.8 at 1.0).
- **Stuck routes:** with any rigid paddle model a route back to a zone could be refused forever. A fallback via the
  ready or zone poses fixes it, with the same leg checks.

**Part** (`part.md`):
- a PETG grip block, 30 x 24 x 117.5 mm (today's handle section);
- a 36 x 30 mm socket at -45 deg, 50 mm past the TCP, with the paddle's handle stub bonded and bolted in, keyed for
  the -30 deg twist;
- 243 g on the gripper (+61 g).

**Grip:** the twin's swing torques (up to 1 N·m) and hit peaks (2-6 N·m, assuming a 1 ms contact) about the pads'
normal exceed the pads' friction hold (0.15-0.18 N·m) for any paddle, today's included.
- The twin turns it 0.1-0.7 deg per hit (today's 0.1-1.4).
- The spec adds fingertip pockets, a strap and a tether.
- A bench torque and strike test comes before any robot use.

## 15. Run 7, 2026-12-07/08: contact prediction, two sim fixes, and how the gripper holds the paddle (twin only)

Full report: `docs/reports/PINGPONG_REPORT_RUN7.md`. Tables and summaries: `results/ping_pong_run7_1208/`. Part
spec, sketches, ready poses and renders: `docs/research/ping_pong_run7_1208/`.
- Nothing ran on the robot, and the profile stays at 0.3 rad/s.
- No shared safety code changed.
- Installs: numba + llvmlite (the existing `flight_jit` path) and imageio-ffmpeg (renders).
- Data: the DeepMind rallies, as before (CC-BY-4.0).
- Every new behaviour is an option, except the two sim fixes the brief asked for.

**Sim fixes:**
- `return_rate` is now the clean rule: the first touch after the hit must be on the opponent's half. The old
  rule is `return_rate_loose`; `rally_eval --judge loose` restores it.
- A dead ball (at rest, rolling, off the table) ends the point in `rally_play` (`dead_ball`), so no hang.
- Runs 4-6 re-stated (clean; gentle / DM at caps 1.0 and 2.0, mean):

| configuration | cap 1.0 | cap 2.0 | mean |
|---|---|---|---|
| run 4 (upright) | 43.3 / 27.8% | 64.4 / 48.9% | 46.1% |
| run 5 (natural + chain) | 13.3 / 8.9% | 56.7 / 41.1% | 30.0% |
| run 6 natural -45 / -30 / 5 cm, no prior, reach margin | 10.0 / 24.4% | 60.0 / 56.7% | 37.8% |
| run 6 upright -45 / -30 / 5 cm | 12.2 / 10.0% | 63.3 / 51.1% | 34.2% |

The old judge reproduces the published numbers within 0-4 balls of 90.

**Contact prediction** (`rally_eval --pred-log`, `scripts/analysis/pred_error.py`; 509 last plans):
- Median error 7.2 cm, 19.4 cm on missed balls.
- Removing the eye noise gives 7.6 cm on missed balls. True spin gives 15.4, no latency 12.6, the model alone
  4.2 (before the bounce).
- 19 % of last plans come from fewer than 6 frames: 24 cm median error, 17 % returned. The cap-1.0 arm refuses
  the later re-plans (run-up).
- **Levers, none better than the baseline:** a bounce model fitted to the twin (`table_k`, `table_dz`), an
  uncertainty-aware contact choice, deferring the first plan, re-planning later.
  - The fitted bounce model is accurate (model error 4 to 1 cm) but loses returns. The published model predicts
    the ball 2.2 cm high, which lets the planner take low balls under `swing.CLEAR_OVER` (20 cm).
  - Next: plan the contact off the blade's centre.
- **A 60 Hz camera (what-if) helps:** run 4 46.1 to 50.0 %, run 6 37.8 to 39.1 %.

**Holding the paddle:**
- `RallyConfig.paddle_grip` = `handle` (today) / `in_hand` / `sleeve`.
- `rally_eval --grip-slip` makes the paddle really turn in the fingers. Per grip axis it is stick-slip: friction
  about the pads' normal, geometric seating about the other axes, fingertip stops for the sleeve.
- At the assumed pad friction (0.15 N·m about the pads' normal), every friction-only grip loses the paddle:
  - today's (upright: 43.0 to 15.0 %; natural: lost before the first hit);
  - the bare in-hand tilt;
  - run 6's plain adapter.
- The verdict hangs on the pads' torsional friction (unmeasured). At double it, today's grip survives at cap 1.0.
- Fingertip-cradle sleeves hold in every run (0 lost of 36).
- **Recommended part:** a clamp-on cradle sleeve holding the intact handle at -45 / -30 with no bend.
  - 36.1 % mean, the same as run 6's bent adapter with cradles.
  - The most natural poses yet (ready U 0.35, contact U 0.37-0.65).
  - 0.20-0.24 m of reach margin (adapter 0.06 m); 234 g.
- Spec in `part.md`; measure the real fingertip and handle first.

## 16. Run 8, 2026-12-08: the playing grip, A vs B vs a sleeve, with the real V fingertips (twin only)

Report: `docs/reports/PINGPONG_REPORT_RUN8.md`. Data and docs: `docs/research/ping_pong_run8_1208/` (`vtip.md`, `part.md`,
`shadow_swings.md`, `shadow/`, `ready/`, renders). Caps 1.0 / 1.5 / 2.0 are twin parameters; profile and safety code
unchanged.

**What changed in the twin (opt-in):**
- The measured handle, 26 x 97.5 x 25 mm (`--handle measured`). The profile's box is unchanged.
- Grip B = `in_hand` at twist 90: the pads on the flat faces, seated on its flats.
- The real V fingertips (`--grip-contact vtip`):
  - each finger touches along a 20 mm tip line;
  - 0.106 N*m about the pads' normal;
  - +-5 deg of free play about the third axis inside the V (estimated from the stall and the wrist photo, low-medium
    confidence).
- The printed TPU tube (`paddle_grip=tube`).
- Grip-aware ready poses (`natural_ready.py --hold-frac`).
- Slip counted from the first ball (`--grip-slip-from serve`).
- Saved load traces with an offline friction sweep (`scripts/analysis/grip_threshold.py`, numba).

**Findings:**
- **B moves the hits off the friction axis** (verified): the median hit's peak torque about the pads' normal is
  0.5-0.8 N*m against A's 1.5-3.1.
- **The swing's own inertia and gravity still overload it in both grips** (p99 0.18-0.36 N*m against the V tips'
  0.106). Bare A, bare B, grip-aware B and the printed tube all lose the paddle within 0-8 hits. Counted from the
  twin's first tick, all of them lose it on the walk-up to the ready pose.
- **The friction needed to keep the face within 5 deg is ~0.25-0.43 N*m in every grip:** 2.4-4x the V-tip estimate,
  1.3-2.0x for the TPU tube's tips.
- **Welded, B is the better geometry:** 29.6 % mean returns against A's 22.2 % (best at cap 1.5: 45.6 / 38.9 %).
  Its ready pose is less natural (U 0.84-0.89 vs 0.60-0.76).
- **Pick: grip B in a V-matched TPU sleeve with fingertip pockets.** 0 of 18 seed-runs lost, 29.8 % returns (=
  welded B), face error at hits p90 0.9 deg.
  - Bore: the 24.4 x 23.4 mm fit ring if it seats firmly. TPU, not PLA.
  - A plain tube, however tight, still slips at its tip lines.
- **Shadow-swing test planned:** 9 real twin strokes at caps 1.0 / 1.5 / 2.0, peak 0.99 / 1.54 / 1.89 rad/s, >= 0.41 m
  from the table at the robot's placement, through the gate, with the approach from the arm-hanging start pose.
- **Next: measure the pads' torsional friction on the bench.** At >= 0.45 N*m bare grip B is playable without the
  sleeve.
