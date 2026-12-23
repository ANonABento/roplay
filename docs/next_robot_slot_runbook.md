# Next robot slot: runbook (robot 1; written 12-22 from the sim2 + pp 12-22 rounds)

One ordered list for the next session. Nothing here moves the robot without the user's go, someone at the e-stop,
and the console's dead-man page open. Every step names the doc with the details. Robot behaviour that changed by
default since the Thor's last deploy is marked **[default changed]**.

## 0. Deploy (5 min, no motion)

1. Mac: `scripts/quick_test.sh --pre-deploy` on g2-runtime; then push to the Thor and pull (see memory / deploy note).
2. Thor: `source roplay/runtime/g2/voice/env.sh`; `python -c "import numba"` in `/data/roplay/venv` (without numba,
   stroke planning is ~5x slower: compute audit).
3. Deploy note must list the defaults changed since the last deploy:
   - ping pong play stages: safe ends (smooth hold on error, SIGTERM/SIGINT = stop, checked auto-tuck when the watch is
     clear), stop pipe `echo stop > $ROPLAY_DATA/ping_pong/stop.fifo`, plan budget 0.05 -> 0.09 s, cmdtime + 30 rad/s^2
     acceleration clip, sensor child restarts (3 per stage), smooth glide to ready, ENDS_STAGE names the real clearance
     stops, a missing middle zone refuses (out_of_reach) instead of crashing **[default changed]**;
   - everything else from 12-22 is behind default-off flags.

## A. No-motion measurements (robot can stay on the charger; ~30 min)

| # | What | Command / doc | Pass / use |
|---|---|---|---|
| A1 | Planning time with the fast planner + fast check | `docs/research/pp_1222_pp-learnplan2.md` §3 (plan_phase_bench `--ab check_fast --equiv 2`, `--ab learned`, then `play_rally_robot.py budget --plan-procs 0,2,3`) | `bit_identical == jobs`, `mismatches == 0`; set `--plan-budget` = best p90 rounded up to 5 ms + 5 ms (0.03-0.09) |
| A2 | Ball detector latency (detect2 multi) under Edge-LLM load | `scripts/pp_detect_gpu_bench.py --contend 4096` (`pp_detect_truth.md`) | p90 <= 25 ms with ping pong mode on -> turn on `ROPLAY_BALL_DETECT2=1,multi` |
| A3 | Person detector engine + timing | `docs/research/nav_sim2_sim2-person.md` "On the Thor" (trtexec build, LLM idle vs busy) | detect p95 <= ~15 ms, CPU not spinning |
| A4 | 3-D map insert time on the Thor | `scripts/local_map3d_replay.py` on one 12-17 recording (`nav_sim2_sim2-ownnav.md` §3.1) | ms per frame, CPU share |
| A5 | Copy the vendor nav files, read-only | list in `nav_sim2_sim2-ownnav.md` §1.5 | to the Mac (data/, never committed) |
| A6 | Read the 4 vendor fault lines at session start | robot status | note them |

## B. Navigation (supervised, cable slack held, e-stop in hand; ~40 min)

| # | What | Command / doc | Watch for |
|---|---|---|---|
| B1 | Follow re-check (3 min) | `ROPLAY_NAV_GAZE=1 ROPLAY_GIVEWAY_SEEN=1 python scripts/nav_robot.py follow --secs 90` (`nav_simbench.md` §12.7) | reverses only over seen floor; `reversed beyond evidence 0.000 m` |
| B2 | Follow with the person detector, colour recorded | same with `ROPLAY_FOLLOW_DETECTOR=1` (A3 first); record `head_color` | searching %, false people, ID swaps vs B1; the first real colour data of a walking person at follow range |
| B3 | Cancel-brake at 0.7 m/s, open floor (3 runs) | `nav_simbench.md` §8 morning list | stopping distance -> unlocks go-to speed decisions |
| B4 | Follow me to the ping pong table + take your spot | `docs/nav_robot_session.md` rows PP1 (`nav_robot.py pp-spot --supervised [--end near\|far]`) then PP2 (`ROPLAY_FOLLOW_TRAIL=1 ... follow --secs 90`, then PP1). Leave ROPLAY_NAV_NAVI_TURN / ROPLAY_NAV_WATCH_ACCUM / ROPLAY_PP_END_FIX off | table made out (spread <= 0.10 m); setup stand at the end away from you within 10 cm / 5 deg; top's edge >= 5 cm from the bumper; through the door without a jamb hold > 10 s. Sim: 28/60 (door rooms 9/30) |
| B5 | Materials walk (20 min, read-only driving) | `scratchpad`/`nav_sim2_sim2-world.md` open issues: glass door, mirror, black bin and legs, glossy tile, carpet, rug lip, wall cabinet at 0.5/1/2/3 m | replaces the guessed material numbers in the sim |

## C. Ping pong (robot at the table, `pingpong_mode.sh on`, operator >= 1.8 m to the side; ~60 min)

| # | What | Command / doc | Watch for |
|---|---|---|---|
| C1 | setup -> take -> stance | `play_rally_robot.py setup [--nudge]`, `take`, `stance --session latest` | setup view sees all contacts; nudge <= 10 cm |
| C2 | Stop/crash checks in shadow (no ball) | SIGTERM once during shadow; `echo stop >` the pipe; `kill -9` one watch child, then the tracker child (pids in the summary) (`pp_1222_pp-robotpath.md`, `pp_1222_pp-robotpath2.md`) | smooth stop, auto-tuck when clear; restart + "fresh data again" within ~15 s |
| C3 | In-air tracking ramp, 1.0 -> 1.5 rad/s (10 min) | `pp_speed_1218.md` §5, contact detection ON | no vendor contact trips; tracking error vs the lag model |
| C4 | Shadow at 1.5 with stop reasons logged | `play_rally_robot.py shadow` | stops from self-detection? -> measure joint-to-depth skew; motion pad flag `ROPLAY_WATCH_MOTION_PAD` |
| C5 | Returns: 10 slow feeds to the forehand | `returns --points 10`, `--plan-budget` from A1; fast plan flags if A1 passed (`ROPLAY_RALLY_LEARNED_PLAN=1 ROPLAY_CHECK_FAST=1`); prediction flags `ROPLAY_BALL_SEGMENT=1 ROPLAY_BALL_REAL_PRIOR=1` | expected 1-3 of 10; every miss's reason |
| C6 | 20-min varied-strokes recording | `docs/research/pp_1222_pp-predict.md` §5 (5 x 4-min `sensors --record-watch` blocks; copy off the Thor between blocks, ~31 GB) | the data for the flight model and the cue study |

## Open decisions for the user (before or at the session)
- Widen user.slice by 2 cores (sudo; compute audit #2).
- Auto-tuck after an unclean end (on by default now) vs hold until confirmed.
- Scorecard double-counted carried-over contacts: fix the count (recommended).
