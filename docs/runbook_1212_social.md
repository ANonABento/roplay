# Runbook 12-12: checkpoint 1.5, the social session on the real G2

Goal (docs/roadmap.md "Plan 12-11", checkpoint 1.5): the user starts a session from the console and chats with the
robot. The robot greets and gestures as it sees fit, dances only if it can (it can't yet, and says so), answers about
what it sees ("how many fingers am I holding up?"), and reacts to a close wave or bow through the glance.

This file covers the **session and sight** only. Gestures on the robot (the player, its rehearsal, its own first
checks) are the gesture-player section (branch `robot-gesture-play`, `roplay/runtime/g2/gesture_player.py`); run
that section's checks where step 4.6 below says so.

**Who is who.** The user is the operator at the e-stop **and** the person chatting with the robot (the session runs
at the console's speed setting, `operator` by default: only the operator near the robot). Someone at the Mac runs the
commands and reads the console. Nobody else within 1.5 m while anything moves.

Code: `roplay/social/session_live.py` (the session), `roplay/social/speech_sight.py` (speech turns see),
`roplay/social/gesture_seam.py` (who plays `act`), `configs/social/session.yaml` (every number and switch),
`configs/scenarios/social.yaml` (the job's words). Twin dry run and bench: `docs/research/brain_skills_design.md`,
"Social session (checkpoint 1.5)".

## 1. Before the robot (Mac)

1. Both branches merged into `g2-runtime` (orchestrator): `social-session` and `robot-gesture-play`. They meet in
   one seam only: `session.yaml gestures.real_player` names `roplay.runtime.g2.gesture_player:attach_real_gestures`;
   `gesture_seam.attach` calls it with the keyword arguments it names among `brain, robot, skills, toolbox, registry,
   scene, head_owner, log` and reads the gestures it can play from the returned object's `names` / `gestures` (or a
   list). Check after the merge:
   ```bash
   .venv/bin/python -m pytest -q tests/test_social_session.py tests/test_console_server.py tests/test_scenarios.py \
       tests/test_sight.py tests/test_head_owner.py tests/test_near_gate.py
   .venv/bin/python -c "from roplay.social.gesture_seam import load_real_player as l; print(l('roplay.runtime.g2.gesture_player:attach_real_gestures'))"
   ```
   The second line must print a function, not `None` (None: the player is not merged, the robot will say it can't
   move).
2. The console build is in the commit (`roplay/runtime/g2/console/static`, rebuilt for the Social arm chip). If the
   merge touched `console_app/src`, rebuild: `cd console_app && npm run build` and commit the static files.
3. Push: `GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal" git push agi@10.42.1.101:/data/roplay/roplay.git g2-runtime`.

## 2. Deploy (Thor; robot powered, nothing moves)

The recipe is docs/robot_day_runbook.md step 0 and docs/robot_day_checklist.md 1.7: the console and the voice run
from the git checkout `~/roplay_git` (`scripts/console.sh` defaults to it). `~/roplay_src` (console + voice, the old
plain copy) is the fallback only.
```bash
TH="ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101"
$TH 'git -C ~/roplay_git pull --ff-only && git -C ~/roplay_git log --oneline -1'
$TH 'systemctl --user status roplay-edgellm --no-pager | head -5; curl -s -m 5 127.0.0.1:18090/v1/models | head -c 200'
# Edge-LLM takes images (the eyes' red-square check; "images" expected; "text" = speech turns would fail with a picture)
$TH 'cd ~/roplay_git && source roplay/runtime/g2/voice/env.sh && python -c "from roplay.perception.eyes.vlm import ChatVlm; v=ChatVlm(); print(v.check(), v.why)"'
# the twin model + reach maps the mirror needs (the gestures rehearse in it): as for the table session
$TH 'cd ~/roplay_git && /data/roplay/brain-venv/bin/python scripts/robot_day_twin_check.py'
export ROPLAY_THOR_ROOT='~/roplay_git'
scripts/console.sh                     # restarts the console from the checkout (a STOP stays latched), opens the page
```
- The Edge-LLM boot service is the systemd user unit `roplay-edgellm` (starts at boot, ~10 min to load).
- Fallback if the checkout fails and can't be fixed in 10 min: the `roplay_src` update recipe (memory "Thor code +
  console pages"): `cp -a ~/roplay_src ~/roplay_src_prev_1212`, then
  `git archive HEAD roplay configs scripts | $TH 'tar -x -C ~/roplay_src'`, py_compile with `/data/roplay/venv`,
  `ROPLAY_THOR_ROOT='~/roplay_src' scripts/console.sh`. Ask the other roplay sessions first (it replaces the voice
  stack the robot speaks with).

## 3. Switches

| what | where | for the first run |
|---|---|---|
| scenario | console Setup: **Social** | Social |
| arm | the Go-live bar's Arm chip: Twin / **REAL** | REAL (twin first if anything looks off: step 4.1) |
| speed | Setup `speed`: `operator` (class speeds, the loud FAST SPEED note at Start) / `near` (the slow caps) | the user's call, as for the table session; `near` for the very first gesture is the cautious choice |
| sight turns (the glance) | `ROPLAY_SIGHT` (1 / 0); default ON in Social only (session.yaml `sight_default`), off in every other scenario | on |
| speech turns see | `ROPLAY_SPEECH_SIGHT` (1 / 0); default ON (session.yaml `speech_sight.default`, `rule: always`) | on |
| near gate | configs/social/glance_policy.yaml `near` (R = 2.5 m, gap 2 s, threshold from geometry) | as is; set from the recording (section 6) |
| head still / feed | configs/social/head.yaml | as is |
| strip copies for the console's Sight view | `$ROPLAY_DATA/sight/<session>/` (written when `ROPLAY_DATA` is set: it is on the Thor) | as is |

The environment switches are the **console process's** (the voice process inherits them): to change one,
`$TH 'export ROPLAY_SPEECH_SIGHT=0; bash ~/roplay_git/roplay/runtime/g2/console/console.sh restart'` (or restart with
the variable in the console's environment however you start it). A console restart keeps STOP latched.

## 4. First checks, in order (each: pass line, then go on; a FAIL ends that check for the day)

1. **Start session, Social + REAL** (user at the e-stop). Starting list: `arm ok: real arm up (GDK connected);
   gestures (real): wave, nod, ...; sight on, speech turns see`. `gestures (none): no gesture player ...` = the
   player isn't merged: sight and chat still work, the robot will say it can't move. Hold GO.
   Optional first: the same with arm **Twin** (no person in the twin's camera: chat only, gestures move the twin).
2. **Head feed fps** (nobody near, 1-2 min after GO): `$TH 'bash ~/roplay_git/roplay/runtime/g2/voice/live.sh status 80' | grep "sight   feed"`.
   Pass: about 10 frames/s (`near.rate_hz`), few `same` / `no depth`, decode p90 well under 100 ms; the arm's servo
   gaps (`[servo]` p99) unchanged with sight idle. Record the line.
3. **Glance skips** (console Operate -> Conversation -> Sight): nobody near -> "skipped: nothing changed nearby";
   the user steps up to the counter -> one glance ("near change"), a line or gesture or nothing; someone walks past
   behind at ~3.5 m -> no glance. During a gesture: "head in use / head moving / own arms moving" skips, then glances
   again. Pass: no glance from the walker, glances only when someone close moves.
4. **A still-frame finger question**: the user stands at the counter (~1-1.5 m), holds up 2 fingers in front of the
   chest, still, and asks "How many fingers am I holding up?". Log: `[voice] brain   heard ...` and no
   `speech turn without a picture` line before it. Then 0 (a fist), 1, 3, 5. Pass: 4 of 5 right. A miss: note the
   count said and the strip time; the bench (section 6) re-runs on those frames. Also "What am I holding?" with a can,
   "What colour is my shirt?".
5. **Chat**: "Hi!" (a reply; a gesture if the model picks one), small talk, "Can you dance?" (pass: it says it can't;
   it must not claim a dance or call one: there is no dance in the registry).
6. **Gestures**: the gesture-player section's checks (its own order). Then in the session: "Can you wave?" -> the
   wave at the session's speed, rehearsed first.
7. **Close wave / bow**: the user waves, later bows, at the counter (inside R) without speaking -> a sight turn
   answers (a line, a wave / bow / nod back, or words). Someone waves from ~3.5 m -> nothing.

## 5. What to watch, how to abort

- **Watch:** the arm and head on every gesture (the user at the e-stop); the console's gate state and heartbeat
  warnings (the page is the dead-man: closing the last page latches STOP); the Sight view's skip reasons; the voice
  log for `[voice] gesture` / `[voice] social` / `sight` lines; the reply time after a question (expected ~1 s more
  than a table turn's first words with the picture: section 7).
- **Abort:** e-stop (anything unexpected moving); console **STOP** (latched, nothing moves until RESET) or **PAUSE**
  (holds a move; RESUME continues it); **END SESSION** (the voice parks). Speaking over a gesture holds it (the
  reflex). Sight misbehaving (glances at nothing, a wrong reaction): END SESSION, restart the console with
  `ROPLAY_SIGHT=0` (chat and seeing speech turns stay); seeing turns misbehaving: `ROPLAY_SPEECH_SIGHT=0`.
- **Known:** a warm voice process reused for a second Social session opens the head camera again in the same process
  (RealG2.head_camera is per RealG2): if the second session's feed line shows no frames, END SESSION and start fresh
  (`live.sh stop`, then Start session).

## 6. What to record

1. **10 minutes of head-camera footage at the counter** (for the near gate's R and thresholds, and the head-still
   numbers), the head at its session gaze, nothing moving on the robot; people walk up to the counter, stand, wave,
   bow, leave; others walk past behind at 3-4 m:
   ```bash
   $TH 'cd ~/roplay_git/roplay/runtime/g2 && source ~/app/env.sh ~/app >/dev/null 2>&1 && \
        python3 head_record.py /data/roplay/social/counter_$(date +%m%d_%H%M) --seconds 600 --rate 10'
   ```
   (its own Camera in its own process, read-only; runs beside a session or alone). Note where people stood (tape on
   the floor at 1, 2, 3, 4 m from the robot) and when each wave / bow / walk-past happened.
2. **Finger stills** from the robot's own head camera (the bench's real-hand set): for N in 0..5, the user holds up N
   fingers at the counter and
   `python3 head_record.py /data/roplay/social/fingers --seconds 2 --rate 2 --label n<N>`; then on the Mac
   `rsync -a agi@10.42.1.101:/data/roplay/social/fingers/robot_*.jpg ~/roplay_data/social/speech_sight_stills/` and
   `.venv/bin/python -m roplay.social.speech_sight_bench --only robot --out results/social/speech_sight_robot_1212.json`
   (local Gemma: nothing leaves the Mac).
3. The session records: `$ROPLAY_DATA/social/*_live_real.json` (turns, which speech turns had a picture, sight turns),
   `$ROPLAY_DATA/sight/<session>/` (strips), the voice log; copy them to the Mac at the end.

## 7. Numbers to expect (Mac bench and twin dry run, 12-11; Thor times ESTIMATED)

See docs/research/brain_skills_design.md, "Social session (checkpoint 1.5)": the finger and visual accuracy with and
without the picture, the added time per turn (Thor est. ~0.17 s: one image's ViT 74 ms + its 262 tokens' prefill
~68 ms + overhead), the dry run's table.
