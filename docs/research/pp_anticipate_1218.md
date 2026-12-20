# Ping pong: anticipation from the opponent's body, and a fair returns benchmark (12-18, pp-anticipate)

Branch `pp-anticipate` (from `g2-runtime` 116afdba), not merged or pushed. Twin and offline only: nothing here
touched the robot. Anticipation is off by default (`ROPLAY_RALLY_ANTICIPATE=1` turns it on). No speed cap was changed.

## TL;DR

__TLDR__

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

__BENCH_RESULTS__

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
__INTENT_TABLE__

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

__RESULTS__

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
