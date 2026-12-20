# Ping pong: anticipation from the opponent's body, and a fair returns benchmark (12-18, pp-anticipate)

Branch `pp-anticipate` (from `g2-runtime` 116afdba), not merged or pushed. Twin and offline only: nothing here
touched the robot. Anticipation is off by default (`ROPLAY_RALLY_ANTICIPATE=1` turns it on). No speed cap was changed.

## TL;DR

- **Benchmark** (section 1): every incoming ball gets a class: easy / medium / hard / outplayed / over_rule. The
  class comes from the arm cap a return needs and the time the robot has. It includes base motion within its caps
  and the moment the person's body made the shot legible. The fair rate leaves out outplayed and over_rule balls.
  The old overall rate stays. On the pose opponent in the twin at cap 1.5: easy 50 %, medium 32 %, hard 1 %,
  overall 18.3 %, fair 19.4 %. Only 1 of 300 balls was outplayed; 51 were over the 6.5 m/s rule.
- **Intent from pose on real data** (section 2): 16 server strokes; the server was found in nearly every frame and
  the hit was found for all 16. Nothing beats the class share on held-out strokes at any time before the hit (0 to
  600 ms). **Too few strokes, and the wrong ones**: guided serves at 1.3-4.4 m/s, 2 to the robot's left, no fast
  shot. Roughly 300 deliberately varied strokes are needed, and the protocol is in section 2.
- **Twin opponent with a body** (section 3): direction, depth and speed cues ramp up before the hit, and 15 % of
  strokes are disguised. The timing is an assumption from racket-sport studies, not a fit: the real data are too
  few. The parameters are swappable.
- **Anticipation** (section 4; `ROPLAY_RALLY_ANTICIPATE=1`, default off). The arm drifts its ready pose toward the
  read and must be at rest 0.1 s after the hit; the base takes half the shift with minimum-jerk moves under its caps.
  - **Physics twin, cap 1.5, 10 seeds x 30 balls, paired**:
    - assumed timing (direction legible 0.15 s before the hit): **-3.3 +- 2.3 points** (18.3 -> 15.0 %). Most
      drifts don't fit before the ball is planned: 234 of 362 reads gave no drift;
    - cues 0.3 s earlier: **+0.7 +- 3.3** (18.3 -> 19.0 %). It is a trade: sided balls 3.6 -> 8.3 %, long
      20 -> 27 %, but middle 53 -> 44 % and short 19 -> 14 %. Aborts went 5 -> 11 (all too_close_to_table; the
      paddle never under 15.4 cm against the 12 cm limit; 0 faults).
  - **Fast reach / timing bound** (300 strokes; same bound for every robot):
    - assumed timing: +1.7 points fair with the arm (7 gained, 3 lost to wrong reads), base adds 0;
    - 0.3 s earlier cues: arm +7.3, **arm+base +9.3** points (fair 66 -> 75 -> 77 %); gains are on hard balls
      (27 -> 48 -> 57 %). Wrong reads cost 7 (arm) / 11 (arm+base) of 300 balls. At cap 3.0: +3.6 / +6.0.
  - **The base is slow for this.** At 0.3 m/s, 0.5 m/s^2 and 0.15 s latency it travels 4.5 / 7.4 cm (p50 / p90)
    in a stroke's read window, with 0 reversals.
- **Recommendation**: keep it off. Anticipation pays only if the body is readable ~0.3 s before the hit. Even then
  the physics twin shows a trade, not a gain, until the planner can start a stroke from a moving arm (today it starts
  from rest where the drift ends). Next steps:
  - record ~300 varied strokes to measure the real cue timing;
  - let the first plan start from the drift's moving state;
  - raise the commit threshold and drop the back-step for reads that aren't sure (short balls lost most).

## 1. The benchmark: classes of incoming shot (`roplay/rally/shot_class.py`)

The question each ball is asked is what the robot's body could have done with it. What the robot actually did is
scored separately. This is the definition for you to agree with or adjust; every threshold is a named constant.

**need** is the least arm cap (rad/s) a return of this ball needs. It is the cap study's upper bound
(`roplay/rally/cap_analysis.py`): perfect prediction and no jerk limit. It is the smallest over every point on the
ball's path after its bounce that the swing library reaches, every face, and the push along that face that lands the
ball on the person's half (spin-aware ball model). It takes the larger of two things: the cap that push needs at that
pose, and the cap the rest-to-rest move from the waiting pose needs in the time left. Three versions:

| need | the robot | moves from |
|---|---|---|
| `need_stance` | base still | the ready pose, 0.27 s after the person's hit (3 frames + pipeline + plan + arm lag: reading the ball, no anticipation) |
| `need_base` | the base may also slide (shot_class.BaseLimits: 0.3 m/s, 0.5 m/s^2, 0.15 s command latency, from `runtime/navigation/base_limits.py` / `smooth.py`, unchanged) | the same moment |
| `need_best` | base + arm | the **earliest moment the shot was legible**: the stroke's body cues if they gave it away, else the ball's flight |

**ratio** = need_stance / the arm cap in force.

| class | rule | counts against the robot |
|---|---|---|
| easy | ratio <= 0.5 | yes |
| medium | 0.5 < ratio <= 0.8 | yes |
| hard | returnable at the cap but only at its edge (ratio > 0.8), or only with base motion, or only if the robot read the body before the ball flew | yes |
| **outplayed** | `need_best` > cap: not returnable even by the best robot moving base and arm from the earliest legible moment, or no contact point in reach at all. A good shot beat the robot | **no** |
| over_rule | launch speed over the profile's `max_safe_ball_speed_ms` (6.5 m/s): the robot's own safety rule holds the arm | no (your rule, not physics; reported apart) |

The scorecard keeps the old overall clean-return rate and adds:
- returns by class;
- the **fair rate** = returns / (balls - outplayed - over_rule);
- `landed_far` per ball: the return's first table or net touch is the person's half (the clean rule, `metrics.is_clean_return`).

Wiring: `rally_eval --shot-class` (or `--opponent pose`) adds `class`, `need_stance`, `need_best`, `ratio_stance`,
`placement_y`, `legible_s` and `landed_far` to every ball row. It also adds `summary.by_class` and
`summary.per_seed_fair`. `scripts/analysis/rally_scorecard.py` prints a by-class table under the old one, with the
change against the base per class. The old rate and the paired merge rule are unchanged.

Choices you may want to move:
- EASY / MEDIUM (0.5 / 0.8 of the cap);
- the 0.27 s reaction commit;
- whether over_rule balls count as outplayed (today: excluded from the fair rate, listed apart);
- "legible": the twin's opponent knows per stroke when its direction showed (section 3). On the robot that moment
  has to come from the pose read, so real-robot classes use the ball's flight only (legible_s = 0) until a reader is
  validated.

### What the classes show on today's stack (physics twin, pose opponent, cap 1.5, 300 balls, anticipation off)

| class | balls | returned | why the rest were missed (diagnose) |
|---|---|---|---|
| easy | 26 | 50.0 % | no_swing 7, missed 4 |
| medium | 106 | 32.1 % | no_swing 46, missed 15, net_or_wide 8 |
| hard | 116 (read needed 65, base needed 30, edge of the cap 21) | 0.9 % | cap_bound 74, no_swing 21, out_of_reach 11 |
| outplayed | 1 | 0 % | |
| over_rule | 51 | 13.7 % | (the rule reads the tracked speed after drag, so some > 6.5 m/s launches are still swung at) |
| all / fair | 300 / 248 | 18.3 % / 19.4 % | |

- The bound is optimistic against the real planner: half the medium balls and nearly all hard balls are missed.
  The classes say *where* the robot fails. Easy balls missed by no_swing and missed are the robot's to fix.
- The pose opponent (placements +-0.45 m, 15 % smashes) is much harder than the scorecard's 0.15 m feed: the
  scorecard base returns ~45-60 % there.
- Almost nothing is outplayed at cap 1.5. "Read needed" (65) and "base needed" (30) are hard balls that the bound
  says a robot reading the body or sliding its base could reach. They count against the robot, by design. If you
  would rather count "read needed" as outplayed for a robot without a reader, that is a one-line change
  (`ShotClassifier.classify`).

## 2. Intent from pose on the real recordings (`scripts/pp_intent_pose.py`)

Data: the 16 server strokes toward the robot in `data/robot/pp_1215`, from truth pass 2's pieces
(`~/roplay_data/pp_truth2`):
- 145954 x1, 150301 x1, 151328 x1, 153004 x5, 154420 x8;
- one 151328 stroke is a toss that never crossed.

Each stroke has an outcome from the truth fit:
- direction: y at the robot's contact line (x = -1.0 m); left / middle / right at +-0.10 m;
- depth: first bounce beyond x = -0.80 = long;
- speed: 6 m/s at the net = fast.

RTMW-x whole-body pose ran on both views for 36 frames (1.2 s) before each stroke's first truth frame: 1060 new
pose frames on the Mac CPU at ~0.4-0.7 s each, plus pass 1's frames. The server was found in 31-39 of 38 frames per
stroke. Keypoints were triangulated in the table frame. The 6 cm baseline puts 0.2-0.5 m of noise on a keypoint's
depth at 3-4 m, so the features use lateral (y) and height (z) only.

**The hit.** Truth pass 2's flights mostly start at the serve's own-side bounce, not at the bat. The ball's fitted
flight is therefore extended back in time (drag + gravity, the bounce undone) and projected into the left image. The
hit is the frame where it passes nearest a wrist: median 18 px, p90 46 px; a blade is ~50 px at 3 m. The hit was
found for all 16 strokes, 0-19 frames (median 4) before the first truth frame.

Bat hand: a serve's back-extended flight also passes the toss hand. So each run's bat hand is the one found most
often in that run.

Features at each time before the hit:
- hand y and z relative to the shoulders;
- the hand's lateral and vertical velocity over 0.1 s;
- the shoulder line's yaw;
- the body's y.

Classifier: leave-one-out nearest-centroid (standardised), both leave-one-stroke-out and leave-one-run-out. Two
references: the largest-class share, and a fixed no-training rule (the hand's lateral swing, else its side of the
body). The rule's sign accuracy is scored on sided strokes only.

| frames before hit | ms | n | direction LOSO | direction LORO | direction class share | direction rule, sign on sided | depth LOSO | depth LORO | depth class share |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 14 | 0.07 | 0.21 | 0.50 | 0.67 | 0.50 | 0.57 | 0.50 |
| 3 | 100 | 16 | 0.25 | 0.31 | 0.50 | 0.20 | 0.60 | 0.53 | 0.53 |
| 6 | 200 | 15 | 0.07 | 0.20 | 0.53 | 0.50 | 0.57 | 0.43 | 0.57 |
| 9 | 300 | 14 | 0.50 | 0.29 | 0.50 | 0.67 | 0.54 | 0.62 | 0.54 |
| 12 | 400 | 15 | 0.47 | 0.27 | 0.47 | 0.78 | 0.57 | 0.50 | 0.50 |
| 15 | 500 | 15 | 0.80 | 0.33 | 0.47 | 0.78 | 0.50 | 0.36 | 0.50 |
| 18 | 600 | 14 | 0.36 | 0.36 | 0.50 | 0.56 | 0.39 | 0.39 | 0.54 |

Labels: direction right / middle / left 8 / 6 / 2; long / short 8 / 7; fast 0 of 16. All strokes were 1.3-4.4 m/s
guided serves.

**Verdict: too few strokes, and the wrong ones.**
- Nothing learned beats the class share held-out, at any time before the hit. Leave-one-run-out direction accuracy
  is 0.20-0.36 against a share of 0.47-0.53.
- The no-training rule's sign accuracy on the ~9 sided strokes (0.2-0.78) swings from bin to bin. That is noise at
  n = 9.
- **Speed cannot be measured at all**: no fast shot was recorded.
- Only 2 strokes went to the robot's left.

A usable measurement needs roughly 100-150 strokes per time bin to tell 75 % from 50 % (+-10 points, 95 %). It also
needs placements and speeds that vary on purpose:
- a server told per stroke to go left / middle / right, short / long, push / drive / smash;
- or free play;
- ~300 strokes in a 20-minute `sensors` session (both head views, 30 Hz) at the 12-16 stance.

`pp_intent_pose.py strokes / posejobs / score` then reruns unchanged. Its `score` stage writes the accuracy-vs-time
curves that should replace the twin opponent's assumed cue timing (`CueParams`, section 3).

## 3. The opponent with a body in the twin (`roplay/rally/opponent.py`)

The real data cannot fit an opponent model yet. The twin's opponent therefore follows table tennis biomechanics as a
stated assumption, with every number in `CueParams`. `OpponentModel.from_json` replaces it once real curves exist.

- **Strokes**:
  - direction: the robot's right / middle / left, 0.35 / 0.30 / 0.35, aimed y_wide = 0.45 m off the robot's middle,
    +-0.10;
  - depth: short / long, aimed READY_X + 0.22 / + 0.02;
  - speed: push / drive / smash, 0.45 / 0.40 / 0.15. These are SimHuman's backspin_push / topspin_drive / fast_drive
    (7-9 m/s: over the robot's 6.5 m/s rule).
- **Cues the body shows** (one number each, classes ~1 unit apart when fully legible, Gaussian noise). Each grows
  from nothing to full size over its window before the hit:

  | cue | what it is | none before | full at | noise sd |
  |---|---|---|---|---|
  | lateral | the hand's side + swing (the real study's features) | 0.30 s | 0.05 s | 0.45 |
  | depth | the bat's height / lift | 0.30 s | 0.08 s | 0.55 |
  | speed | the backswing's size | 0.50 s | 0.15 s | 0.40 |

  The timing comes from racket-sport temporal-occlusion work: stroke type and power show in the take-back
  ~0.3-0.5 s before contact, direction mostly in the last ~0.1-0.2 s from the bat and forearm. It is an assumption,
  not a fit.
- **Disguise** (15 % of strokes): the body shows another side until 0.06 s before the hit. That is too late to use,
  so such a stroke is legible only from 0.06 s. This is the person out-juking the robot: the benchmark may count
  such a ball as outplayed.
- **The robot's reader** (`IntentReader`): Bayes over the cue model. It accumulates each body frame (30 Hz, 50 ms
  late) and doubts the side by the disguise rate. A stroke is "legible" for the benchmark when the true direction cue
  reaches 60 % of its size: 0.15 s before the hit for an honest stroke, 0.06 s for a disguised one.
- `--opp-earlier S` shifts every cue S s earlier: a player who telegraphs, or a reader that uses the stance and
  setup.

## 4. Anticipation (`roplay/rally/anticipate.py`, `ROPLAY_RALLY_ANTICIPATE=1`)

- **Arm**:
  - the waiting blade drifts toward the read once it is >= 60 % sure: y = the expected side x y_wide, rounded to
    0.1 m, at most 0.3 m;
  - 8 cm back for a long or fast read;
  - the drift keeps the ready pose's arm shape (least joint motion, `_near_ik`: ~0.2 rad for 10 cm, where a full IK
    landed in another shape at 0.5-0.75 rad);
  - one rest-to-rest glide with a bell-shaped speed (the intent drift's), at most a commit + one correction a
    stroke, and only for a change >= 0.1 m (no dithering);
  - the glide must be at rest 0.10 s after the hit, else it is shortened in 5 cm steps (a partial lean) or dropped.
    The planner's first plan starts from rest where the drift ends, so a later drift costs the stroke its run-up.
    The first twin try without this rule returned 0 of 5 balls.
- **Base** (`BaseMover`):
  - half the arm's sideways shift, plus 8 cm back for long or fast reads;
  - each target is a minimum-jerk move from the base's present position, speed and acceleration, under 0.3 m/s and
    0.5 m/s^2 after the 0.15 s command latency. Acceleration stays continuous through re-targets, with no stop-and-go;
  - a 3 cm deadband;
  - it brakes smoothly to rest when the ball flies, so the plan sees a still base.
- **Twin wiring**:
  - `rally_eval --opponent pose` with the env flag: rally_play's additive hook beside the intent drift; no hook runs
    without a reader;
  - the physics twin moves the arm only. Its swing library and planner assume a fixed base, so the base is scored in
    the fast benchmark below;
  - the robot path (`play_rally_robot.py`) has no rally base command and no pose reader; nothing here commands a
    robot.

## 5. Anticipation before / after, by class

### Physics twin (MuJoCo, the scorecard base's robot + the pose opponent, cap 1.5, seeds 2 7 11 13 17 19 23 29 31 37 x 30 balls; the same strokes in base and candidate)

Assumed timing (direction legible 0.15 s before the hit):

| class | balls | off | on |
|---|---|---|---|
| easy | 26 | 50.0 % | 57.7 % |
| medium | 106 | 32.1 % | 23.6 % |
| hard | 116 | 0.9 % | 0.0 % |
| over_rule | 51 | 13.7 % | 9.8 % |
| **all** | 300 | 18.3 % | 15.0 % (paired -3.3 +- 2.3) |
| **fair** | 248 | 19.4 % | 16.1 % (paired -3.2 +- 2.2) |

Every cue legible 0.3 s earlier (`--opp-earlier 0.3`):

| class | balls | off | on |
|---|---|---|---|
| easy | 26 | 50.0 % | 42.3 % |
| medium | 106 | 32.1 % | 32.1 % |
| hard | 116 | 0.9 % | 3.4 % |
| over_rule | 51 | 13.7 % | 15.7 % |
| **all** | 300 | 18.3 % | 19.0 % (paired +0.7 +- 3.3) |
| **fair** | 248 | 19.4 % | 19.8 % (paired +0.5 +- 3.6) |

By the stroke's truth (fair balls, off -> on):

| | n | timing as assumed | 0.3 s earlier |
|---|---|---|---|
| sided | 169 | 3.6 -> 1.8 % | 3.6 -> 8.3 % |
| middle | 79 | 53.2 -> 46.8 % | 53.2 -> 44.3 % |
| honest | 210 | 19.5 -> 17.1 % | 19.5 -> 21.0 % |
| disguised | 38 | 18.4 -> 10.5 % | 18.4 -> 13.2 % |
| long | 113 | 20.4 -> 21.2 % | 20.4 -> 26.5 % |
| short | 135 | 18.5 -> 11.9 % | 18.5 -> 14.1 % |

Other rows:
- Drifts: with the assumed timing, 128 drifts applied and 234 reads gave none (no time before the deadline); with
  0.3 s earlier cues, 237 applied and 234 gave none.
- 0 faults in every run.
- Aborts (too_close_to_table): 5 off, 2 on with the assumed timing, 11 on with earlier cues. The paddle's lowest
  point was 16.7 / 16.7 / 15.4 cm against the 12 cm limit. That aborts row got worse.
- Arm motion: at most a commit plus one correction per stroke; 0 side reversals in the fast bound. Each drift is a
  rest-to-rest bell-shaped glide.

Reading: with the assumed timing the read comes too late. A drift has to finish before the first plan, and a 10 cm
drift takes ~0.3 s at this cap. The partial leans that do fit move the arm off its tuned ready pose for nothing, so
middle and short balls lose. With earlier cues the sided and long balls gain what the middle and short balls lose.
Losses on disguised strokes are the out-juking working as designed.

### Fast reach / timing bound (`scripts/pp_anticipate_sim.py`, 300 strokes a row)

Robots compared:
- **react**: today's robot;
- **arm**: the arm drifts;
- **arm+base**: the arm drifts and the base slides.

Each is judged on the same cap-study bound, from where it is when the ball is read (0.27 s after the hit).

| cap, cue timing, disguise | fair: react / arm / arm+base | hard: react / arm / arm+base | gained / lost to wrong reads (arm+base) | read side right / wrong (sided) | base travel p50 / p90 |
|---|---|---|---|---|---|
| 1.5, assumed, 15 % | 69.4 / 71.1 / 71.1 % | 37 / 40 / 40 % | 7 / 3 | 36 / 5 % | 0 / 0 cm |
| 1.5, 0.3 s earlier, 15 % | 65.6 / 74.5 / 76.9 % | 27 / 48 / 57 % | 39 / 11 | 65 / 9 % | 4.5 / 7.4 cm |
| 1.5, 0.3 s earlier, 0 % | 68.1 / 70.4 / 77.8 % | 33 / 43 / 64 % | 41 / 16 | 77 / 6 % | 6.2 / 7.4 cm |
| 1.5, 0.3 s earlier, 40 % | 68.1 / 72.7 / 74.2 % | 27 / 43 / 49 % | 30 / 14 (11 disguised) | 56 / 18 % | 3.6 / 6.6 cm |
| 3.0, assumed, 15 % | 87.2 / 86.8 / 86.8 % | 28 / 26 / 26 % | 1 / 2 | 36 / 5 % | 0 / 0 cm |
| 3.0, 0.3 s earlier, 15 % | 83.1 / 87.5 / 90.3 % | 16 / 54 / 76 % | 30 / 12 | 68 / 10 % | 5.9 / 9.3 cm |

- Easy and medium balls lose a few points with anticipation (1.5 / 0.3 s: medium 100 -> 98 / 95 %). These are
  wrong reads, the cost a person pays too.
- The more the opponent disguises, the less anticipation buys. At 40 % disguise, disguised strokes go 66 -> 60 / 57 %.
  The person out-jukes the robot.
- Base smoothness (minimum-jerk moves):
  - 0 speed reversals in every row;
  - peak 0.11-0.15 m/s, under the 0.3 m/s cap;
  - RMS jerk ~1.9 m/s^3, path ~6 cm a stroke.
- The bound is optimistic: the physics twin's planner misses most of what the bound calls returnable. The bound's
  gains did not carry over to the physics twin.

Numbers: `docs/research/pp_anticipate_results.json` (fast-bound summaries; twin summaries: late_a0 / a1 = assumed timing off / on, early_a0 / a1 = 0.3 s earlier off / on). `scripts/analysis/pp_anticipate_compare.py BASE.json CAND.json` prints the tables from full rally_eval outputs.

## Reproduce

```
# intent from pose (real 12-16 data)
PP_RECORDINGS=data/robot/pp_1215 PYTHONPATH=. .venv/bin/python scripts/pp_intent_pose.py strokes
PP_RECORDINGS=data/robot/pp_1215 PYTHONPATH=. .venv/bin/python scripts/pp_intent_pose.py posejobs
~/.venvs/roplay-pose/bin/python scripts/pp_truth_pose.py ~/roplay_data/pp_anticipate/2026*
PP_RECORDINGS=data/robot/pp_1215 PYTHONPATH=. .venv/bin/python scripts/pp_intent_pose.py score   # -> pp_anticipate_intent.json
# fast benchmark (one twin built for its arm + swing library; ~1 s a stroke)
PYTHONPATH=. .venv/bin/python scripts/pp_anticipate_sim.py --strokes 300 --cap 1.5 [--earlier 0.3] [--p-disguise 0.4] --out ...
# physics twin, the scorecard base + the pose opponent; anticipation on / off
[ROPLAY_RALLY_ANTICIPATE=1] MUJOCO_GL=disable PYTHONPATH=. .venv/bin/python scripts/rally_eval.py --mode lowcap --spread 0.15 \
  --contact published --predictor spin --diag --seeds 2 7 11 13 17 19 23 29 31 37 --workers 1 --stance --standoff 0.764 \
  --chain --reach-margin 0.05 --handle measured --mount 0 90 0 --paddle-grip sleeve --grip-load \
  --ready docs/research/ping_pong_run8_1208/ready/Bsleeve_c1.5.json --cap 1.5 --shots gentle --acc 17.4 \
  --arm-response fast --lag-comp lead --table-watch window --correct-partial 0.6 0.35 --balls 30 --opponent pose [--opp-earlier 0.3]
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_rally_anticipate.py
```
