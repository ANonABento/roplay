# Ping pong, first robot session (12-13): the day's plan

Prepared overnight 12-12/13 without the robot. The detailed commands and pass lines are in
`docs/research/ping_pong_robot_day.md` (stages 0-2); this page is the order of the day, what changed since,
and what the overnight dry runs found. **Nothing here has run on the robot. Every motion step needs your go.**

## What "playing" means tomorrow

The zone game (rung 0): the robot calls a zone (forehand / middle / backhand), sets the paddle there and holds;
you hit balls at it; it calls blocked / passed. Arm at the profile's 0.3 rad/s. That is the first game the robot
can play, and the code for it is ready and rehearsed.

Returns and rallies are **not** possible tomorrow: there is no robot command for them (the live rally refuses
the real arm, `REAL_NOT_CLEARED`), and at 0.3 rad/s the twin returns < 5 % (8-12 % at 1.0). They need: R2 speed
ramp to >= 1.5 (stop-tested 12-08 up to 2.0), R3 shadow swings with the sleeve, and a robot entry point for the
returns stage -- see "After tomorrow".

## Before anything (decisions, ~10 min)

1. **Overnight code to deploy?** Committed on `pingpong` 12-13 (not pushed); the Thor only gets what is pulled
   (runbook step 0). For tomorrow:
   | change | commit | needed tomorrow? |
   |---|---|---|
   | governor overflow after > ~42 s idle (the next glide raised) | `dc53acd` `speed_cap.py` (+ test) | **yes**: a zone point waited on for > 42 s would end the stage |
   | glide-back segment starts at now + LAG_S (no first-tick jump); the smooth stop brakes from the last command sent | `9ce05b8` `rally_play.py` (+ test) | for `r1_arm`: **needs your OK** (it changes how the arm stops: shorter, same deceleration) |
   | twin-only P1 options (arm response, lead, table watch window, push ref, ball-speed rule) | `07203a9` | no (twin; defaults unchanged) |
2. **Paddle geometry = grip B in the TPU sleeve?** The profile's `rally:` block still describes the bare handle at
   twist 0; run 8 chose grip B (fingers on the handle's flat faces = twist 90) in the sleeve. The blade centre is
   the same, so the tape check (1a) passes either way, but **the gate's paddle corners and the zone poses' face
   direction would be off by a quarter turn about the handle**. If you mount grip B + sleeve, apply
   `out/ping_pong/session_1213/profile_grip_b_sleeve.patch` (4 lines in `rally:`, nothing in `control:`):
   `git apply out/ping_pong/session_1213/profile_grip_b_sleeve.patch`. Rehearsed on the twin overnight: check,
   paddle, glide, every stop and the zone game pass with it (paddle never under 17 cm over the table, 0 faults).

3. **Head turned ~11 deg right (head yaw -0.20 rad; + = left) for the whole session.** With the head straight
   ahead the forehand zone's blade is outside both head stereo images (pixel u ~2550 of 1920; the robot stands
   0.30 m left of centre and the forehand zone is ~64 deg to its right): the tracker loses the ball ~60 cm before
   the blade and the robot calls a blocked ball "passed". Twin zone game, 20 points, grip B + sleeve:
   | head yaw | calls agree | forehand ball last seen | backhand ball last seen |
   |---|---|---|---|
   | 0 (today's stance) | 14/20 FAIL (6 forehand "lost the ball"; every ball hit the paddle) | 60 cm before the blade | at the blade |
   | **-0.20 rad** | **18/20 PASS**; sensors stage ALL PASS (table fit, 93 % in-flight, person seen) | 20 cm | 15 cm |
   | -0.25 rad | (not run) | 15 cm | 30 cm |
   The stage scripts read the head joints live (table fit, stereo and person watch all follow it); nothing moves
   the head during play. **There's no "turn the head and stay" command yet**: `capture_view.py --sweep` /
   `closer_look --aim` turn it and come back. Set it with the vendor's tools, or we add a 10-line head-only hold
   in the morning (your call; head only, nobody by the head).

## The day, in order

| # | step | command (Thor, `~/roplay_git`, after setup) | motion | time | pass (summary) |
|---|---|---|---|---|---|
| 0 | move the robot to the table | base 0.60 m behind the end line, 0.30 m left of the centre line (the twin's `rally_stand`); head pitch ~0.45 rad, **yaw -0.20 rad** (decision 3); orange 40 mm balls; good light | base (you) | 30-60 min | head camera sees the whole table |
| 1 | setup | `docs/research/ping_pong_robot_day.md` "Setup" (import check prints `ok 4.0.1`, files present) | none | 10 min | imports + files |
| 2 | 0a check | `python scripts/play_rally_robot.py check` | none | 2 min | lens, baseline 5.5-6.5 cm, depth >= 60 %, LiDARs >= 500 pts |
| 3 | 0b sensors | `python scripts/play_rally_robot.py sensors` (60 s tossing balls, 20 s walk-in) | none | 5 min | table fit; >= 25 pairs/s; ball found in >= 85 % of flight frames; person seen; <= 2 % false person |
| 4 | 0c analyse | `python scripts/play_rally_robot.py analyse /data/roplay/ping_pong/<time>_sensors` | none | 2 min | (numbers for the twin) |
| 5 | mount the paddle | grip B in the sleeve; fingers on the handle's flat faces | gripper | 10 min | no play when shaken (gate PAUSEd) |
| 6 | 1a paddle | `python scripts/play_rally_robot.py paddle` (tape the 4 numbers) | none | 10 min | each within 1 cm. **No motion until it passes** |
| 7 | 1b glide + stops | console page open, START; `python scripts/play_rally_robot.py glide` | 0.3 rad/s | 15 min | every stop <= 0.3 s; paddle >= 12 cm over the table; top speed <= 0.315 |
| 8 | 2 zone game | `python scripts/play_rally_robot.py zone --points 20` | 0.3 rad/s | 20 min | calls agree >= 90 %; 0 faults |
| 9 | (data) R1 table bounce | `python scripts/rally_r1_kit.py table` (~20 tosses on the robot's half) | none | 5 min | e / mu fit |
| 10 | (data) R1 eyes | `python scripts/rally_r1_kit.py eyes` (ball on a stand at 1-4 m) | none | 15 min | noise by range |
| 11 | (data, optional) R1 arm | `python scripts/rally_r1_kit.py arm --ball-on-blade` (pushes, sweeps, 6 stop-word brakes per zone, no ball in play) | 0.3 rad/s | 15 min | no stop / refusal; brake <= 50 mm and <= 0.5 s; paddle >= 12 cm. Needs commit `9ce05b8` (decision 1) |

Then play more zone game, as long as you like. Every point is logged (`/data/roplay/ping_pong/<time>_zone/`).

Skip in `robot_day_pingpong.py`: `eye_replay` / `eye_latency` load the neural ball detector and need `torch`
(missing in this machine's venv; check the Thor's): `--only check sensors r1_eyes paddle glide r1_table`.

## What the overnight twin dry runs found (12-12 night)

- **Robot-day walk** (`robot_day_pingpong.py --twin`): check, sensors, r1_eyes, paddle, glide, r1_table PASS.
- **`r1_rubber` crashed** (`OverflowError` in the speed governor after a 240 s hold): `limit_at`'s catch-up after
  > ~42 s idle overflowed `exp()`. Same at HEAD. Fixed (exponent capped; identical envelope), test added.
- **`r1_arm` stopped itself** ("speed cap back to near"): `_glide_fast` started its segment at `now` while the
  drive (no feedforward on the robot) commands 70 ms ahead, so its first tick jumped 3 mrad (read as 0.315 rad/s
  > the 0.3 cap). Same at HEAD. Fix: start at `now + LAG_S` without a feedforward (as the rally's strokes do).
- **With that fixed, `r1_arm`'s braking check failed** (blade 56-64 mm past the stop word, limit 50): at NEAR the
  drive's link-speed clip holds the command back (0.185 rad/s sent vs 0.263 on the path), and the smooth stop
  braked from the path, so its command chased that backlog ~100 ms past the stop word. The robot runs the same
  Drive, so it would have done the same. Fix: brake from the last command sent (same deceleration). `r1_arm` twin:
  **ALL PASS** (brake 26-30 mm, still in <= 170 ms, paddle >= 17.7 cm over the table).
- **Zone calls 14/20 in the twin** (default and sleeve geometry alike); the paddle stopped 20/20. Not occlusion:
  the forehand zone is outside the head cameras' view (see decision 3). A "lost at the blade = blocked" call rule
  was tried and reverted (the ball is lost ~0.4 m out, so there's no late prediction to trust). Head yaw -0.20 rad:
  18/20, PASS.

## The twin's rally numbers after the 12-13 night (twin only; nothing changes on the robot)

- A twin bug (the blade read as still for 2 ms of every tick, so some mid-swing hits used zero blade velocity) made
  every earlier rally number pessimistic. It is fixed in the CPU and GPU twins (`9840ec1`, `37825bf`). It changes no
  robot code.
- On the fixed twin, the P1 config H (window table watch, 85 ms lead) returns **61.3 % of the gentle feed at
  1.5 rad/s** (bar 60 %) and 44.3 % of the DM shots, 10 seeds, 0 faults. Rallies of 3+ robot hits: 23 % (bar 25 %).
  Tables: `docs/ping_pong_mvp_plan.md` P2.
- Returns on the robot still need R2 (speed ramp to 1.5), R3 (shadow swings with the sleeve) and a robot entry
  point for `play_rally`. That entry point doesn't exist yet: `REAL_NOT_CLEARED` stays.
- At the twin-only 3.6 rad/s cap (DM shots, seed 17), a paddle corner once got to 11.2 cm over the table, under
  the 12 cm limit. That seed's only abort was the table watch's `too_close_to_table`; I haven't checked that it
  fired at that instant. At caps up to 3.0 the paddle stays at 16 cm or more. This is one more
  reason a cap above 3.0 waits on the evidence (`HARD_CEILING` stays 2.0).

## After tomorrow (each needs your go)

1. R2 speed ramp: `stop_test.py --ramp --cap 2.0 --joints 1,4 --track --lookahead` (repeat 2.0 first), then 2.5 /
   3.0 (`docs/research/vendor_envelope_1212.md` section 4). Records j2 / j3 / j5-7 at speed for the twin fit.
2. R3 shadow swings with the sleeve at 1.0 -> 1.5 -> 2.0 (run 8's list); needs a small robot script.
3. R5 returns: a robot entry for `play_rally` at the passed cap with every gate on; twin first.
