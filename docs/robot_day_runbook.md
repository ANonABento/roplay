# Robot day runbook (prepared overnight 2026-12-02/03)

One ordered plan for the first joint robot day: a 15-minute final review, the wire-up round, then
the robot steps in order. Built from `docs/roadmap.md` ("Robot-day queue"), the A3 torso-lean test,
`docs/research/sim_realism.md` section 6, `docs/handoffs/navigation.md` ("RealG2 drives"),
`docs/research/demo2_twin.md` section 7 and `docs/research/ping_pong_robot_day.md`.
Everything here was prepared without touching the robot. Commands were checked to exist at HEAD
(`340b5a3`); the twin dry run (section D) and the test triage (section E) ran on a clean export of `ec1d494`,
with the later commits' effects noted where they matter.

**Rules for the whole day**
- The user is at the e-stop for every step that moves anything (gripper, arm, torso, base). Nobody
  else within 1.5 m of the robot while it moves. Every motion step needs the user's spoken "go".
- **Re-capture a fresh frame before every real attempt** (head frame + joints -> new scene). Never
  rerun on a scene from before the last try: a miss may have pushed the item (12-01: a can moved
  8 cm). Also check the rehearsal's chosen grip isn't one that already failed on the robot.
- The console page stays open on the laptop the whole time: it is the dead-man (heartbeat). Closing
  the last page latches STOP. A console restart keeps a STOP latched.
- One step at a time. A step's FAIL ends that step for the day (note why, move on). Never retry a
  base "collision wait time exceeded" in a loop (11-28: only a restart cleared it).
- The 0.3 rad/s profile cap is never edited. Torso lean only in the steps that say so.
- Logs: everything lands in `/data/roplay/<a1|a3|a4|b2|calib|eyes|ping_pong>/`. Copy them to the Mac
  at the end (section C).

**Who does what.** *User*: e-stop, "go / no go", places items, watches the robot. *Operator* (the
orchestrator or a person at the Mac): runs the commands, reads the pass lines out loud, writes the
log notes. The operator never starts a motion command until the user said go.

**Shorthands used below**
```bash
# Mac
cd ~/roplay   # branch g2-runtime
TH="ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101"
E=~/.venvs/roplay-eyes/bin/python                      # eyes venv (SAM 3 + Gemma on the Mac)
# Thor (after step 0; the fallback replaces roplay_git with roplay_g2 / roplay_src, see step 0)
cd ~/roplay_git && source ~/app/env.sh ~/app >/dev/null 2>&1; export ROPLAY_DATA=/data/roplay
B=/data/roplay/brain-venv/bin/python                   # MuJoCo + mink + GDK: pick_place, talk_table, go_station
```

---

## Morning 12-12: first demo-1 tries (prepared 12-11 night; read this first)

Since the last robot session: P1 (the eyes' position spread measured on the mat: a can 7 mm, was 14-18), the
rehearsal-speed work (~15 s warm on the Thor), the reach check (`--stop-at pregrasp`). Overnight agents (branches
reviewed with the user before anything is deployed): the readiness sweep on the 12-11 capture
(`docs/research/demo1_readiness_1211.md`: which 3 items, where), vision P3 (corner-on boxes) + P5 (hollow / clear
items), P6 (the VLM says "none"). The usual rules above hold: the user's "go" before anything moves, a fresh look
before every real attempt, the console page open the whole time.

0. **Deploy** (Mac): push g2-runtime (`GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal -o BatchMode=yes" git push -q
   agi@10.42.1.101:/data/roplay/roplay.git g2-runtime`), then on the Thor `git -C ~/roplay_git pull -q --ff-only`.
   Check the reach-map prebuild of 12-11 (`tail /tmp/reach_build.log`; lost -> `$B -m roplay.motion.reach`, ~4 min:
   run it now, not inside the first rehearsal). The twin model rebuilds itself if its stamp is stale.
1. **Checks before touching** (read-only): console log tail, the gate files (`/dev/shm/roplay_motion_*`), our
   processes, `who`, other sessions. Preflight (section B).
   **Items and places (overnight readiness sweep, twin, 60 real looks):** the coke can, the Rubik's cube, the clear
   bottle (the only kinds named without the VLM that pass). Mat spots, x ahead / y left (m): can (0.90, +0.155) or
   (0.68, -0.20); cube (0.68, -0.05) or (0.62, +0.08), never the far-left row; bottle (0.90, -0.05). Items >= 5 cm
   apart; ask for the can first (the left arm reaches one bin drop spot only). Bin where it stood 12-11 (0.757, -0.436).
   **Every look with the side sweep** (without it most right-arm drops are refused as unseen space).
2. **One look, no motion** (~1 min): LOOK NOW with the 3 items on the table. Check in the scene: each item's shape
   and `pose_std` (cylinder 0.007, box 0.005; more means occluded / flat / an unvalidated head pose), the names.
3. **Reach check on the first item** (`pick_place <scene> <item> --real --stop-at pregrasp`, ~1 min, arm only):
   the hand stops at the pre-grasp, shots from every camera, home. Look at the wrist shot: the fingers either side
   of the item, centred.
4. **One real pick per item, by command, not voice** (`pick_place <fresh scene> <item> --real`): the first at
   `ROPLAY_SPEED_SCALE=0.5`, then 1.0 if clean. Fresh look before each. Note per pick: rehearsal seconds, time from
   the command to the first motion, the grip, held / slipped, in the bin. A can that slips: stop the cans for the day
   and run the can depth test (`can_slip_1211.md` section 6, ~20 min, gripper only) before the hold-line decision.
5. **A pick straight after a side-sweep look** (`--sweep 0.6,-0.6` on the look): confirm no start-pose mismatch
   (the head must be back before the start joints are read; 12-11 fix, not yet seen on the robot).
6. **Demo 1 by voice**: console Start, "pick up the <item 1>", then 2, then 3, each into the bin. The bar: three
   different items in a row, each in the bin, without a hand on the keyboard. Time each from the words to the item
   in the bin.
7. **Logs to the Mac** at the end (`/data/roplay/{eyes,reach_check,a4,calib}` and the console log).

Abort as in the rules above; any refused / STOP / unexpected contact ends that step, note why, move on.

**How 12-12 went** (details in `docs/roadmap.md`, Robot 12-12): the mat had moved, so the spots came from that day's
look -- can **B4**, cube **C1**, bottle **C5**, bin right of the mat; order can -> bottle -> cube (the bottle blocks
the cube). RESET now also brings the head, torso and grippers back: press it after any gesture before a look. Looks
for a pick: name the item ("the rubik's cube"), not "the things on the table" (that picks one item and keeps the rest
as obstacles). Reach check clean; the can pick missed (weak squeeze, high grip, not noticed); the cube was refused on
the eyes' corner-on reading. Next: the pick fixes (squeeze, grip height, low release, miss check) and the eyes P3
branch, then retry.

## A. Final review (15 min, before anything else)

| min | topic | what to look at |
|---|---|---|
| 0-3 | **Demo 1 arm (A1/A3/A4)** | A1 done (stop test 78 ms worst, 400 limit; first real pick 12-01). A3 twin with torso free 56/74 = 76 % (bar 80 %); 63/64 planned grips held; remaining failures are reach/planning. A4 table bench 30/30 + 10/10 per persona on the twin; real arm live16-18: can slipped 4x (honest report), change of mind held in 0.25 s, refusal OK. New tonight (c2ee5d6): carry from any arm shape, `--recover --torso` brings the torso back. |
| 3-5 | **Eyes (A2)** | committed 77d1f90. Live frames: right item 11/11 within 2-3.5 mm on measured scenes; naming 115/183 phrases (SAM 3 then Gemma). Runs **on the Mac** (MLX), not the Thor: decide below. Never run for real yet. |
| 5-7 | **Track C (gripper truth)** | robot holds a can only with its centre >= ~30 mm behind the tips; planner aims ~27 mm. Twin grip verdicts on round items are +-10 mm uncertain until the bench refit (step 8). |
| 7-9 | **Demo 2 / B2 / shelf** | demo-2 sweep 74/90 = 82 %. RealG2 drives on odometry in the twin (counter -> drinks -> fries -> trash, touches nothing). Shelf at the measured size (f7c0928): picks held 150/115/79/44 cm = 18/12/15/0 of 20, end to end 9/6/13/0; 3-4 cans per deck ~8 cm apart, 79 cm first, 115 second. **No real shelf pick path yet** (K5): robot day is snapshots only. |
| 9-11 | **Ping pong** | twin only; returns 73/61/52/43 % in the twin at speed. Robot day: stages 0-2 = sensors, paddle + stops, zone game with balls, all at 0.3 rad/s (`scripts/play_rally_robot.py`, its own runbook in ping_pong_robot_day.md). Paddle mount spec written, not built. |
| 11-13 | **Readiness** | preflight result (section B), test triage (section E), dry-run table (section D), console wire-up list (section F). |
| 13-15 | **Decisions** (section G) | go / no-go per step; cut line if the day runs short. |

---

## B. Preflight (Mac, ~3 min, read-only)

```bash
scripts/robot_day_preflight.sh            # Mac + Thor; PASS/FAIL/WARN/INFO per line; exit 0 = no FAIL
scripts/robot_day_preflight.sh --dry-run  # shows exactly what would run on the Thor, sends nothing
scripts/robot_day_preflight.sh --no-gdk   # skip the GDK read (cameras, health, battery)
scripts/robot_day_preflight.sh --src ~/roplay_g2   # fallback: check an old copy instead of ~/roplay_git
```
It checks: the Mac branch / uncommitted edits; the Mac twin model + reach maps
(`scripts/robot_day_twin_check.py`, never rebuilds); the eyes venv; on the Thor: `~/roplay_git` branch
and HEAD vs the bare repo vs the Mac, local edits, the fallback copies and how far `roplay_src`
differs, which folder the console / voice run from, the venvs and their key imports (incl. MuJoCo in
the voice venv, which the `cleanup` scenario (was `table_live`) needs), the Thor's own `g2.xml` freshness and reach maps, Edge-LLM
(boot service + `:18090`), the console, `gdk_service`, the motion gate (must be closed), the saved
`default` start pose, stray motion / bench / agent-compute processes, disk / RAM / GPU, the data
dirs, and a GDK read (5 cameras publishing, robot health, battery, charger, e-stop pedal state).
Run it before step 0 (expect FAILs about the checkout) and again after step 0 (expect all PASS).

---

## C. The robot steps

Times are estimates with setup. Total ~8.5 h; **cut line** (if the day is short): steps 0-5 are the
demo-1 core; 6-10 can move to a second day.

| # | step | moves | time |
|---|---|---|---|
| 0 | power on, run from the git checkout | nothing | 50 min |
| 1 | A4 voice + twin arm on the Thor | nothing | 20 min |
| 2 | eyes path: fresh look -> rehearsal -> one real pick | right arm | 30 min |
| 3 | A4 voice + real arm (10 commands x 3 personas) | right arm | 75 min |
| 4 | A2 live + GPU gate with everything on | one wrist joint | 20 min |
| 5 | A3 grip data (each kind x 3 positions) | right arm | 60 min |
| 6 | A3 torso lean (rehearse, then one far pick) | torso + right arm | 30 min |
| 7 | counter tool brain live (scenario `fast_food`, was `counter_live`) | nothing | 15 min |
| 8 | Track C gripper bench | gripper only | 45 min |
| 9 | B2 driving incl. the carry pose | arms, then base | 75 min |
| 10 | shelf drink at 79 / 115 cm: snapshots only (if a shelf is there) | nothing (see K5) | 60 min |
| 11 | ping pong stages 0-2 (sensors, paddle + stops, zone game) | stages 1-2: right arm | 60-90 min |
| end | copy logs, put the robot to rest | arms home | 15 min |

### Step 0. Power on, run from the git checkout (all sessions idle; nothing moves; 50 min)
Goal: the console, voice and table job all run from `~/roplay_git` at the Mac's HEAD, with a fresh
twin model, so "pull" means `git pull` from now on.
1. *User*: the robot was switched **off** overnight (a push to its git timed out at night). Power it on
   (check the battery / charger), wait ~10 min for the Edge-LLM boot service to load (`:18090`).
   Right after boot, before anything moves the arms: if preflight says no `default` start pose,
   `cd ~/roplay_src/roplay/runtime/g2 && source ~/app/env.sh ~/app && python3 home.py save default`.
   *Operator, Mac*: tell every other roplay session to stop touching the Thor (ListAgents + SendMessage).
   Then `scripts/robot_day_preflight.sh` (baseline; Edge-LLM may still FAIL while it loads).
2. *Thor (read-only)*: look for robot-only edits in the running copies:
   ```bash
   diff -rq -x __pycache__ -x '*.pyc' ~/roplay_src/roplay ~/roplay_git/roplay | head -50
   diff -rq -x __pycache__ -x '*.pyc' ~/roplay_g2/roplay  ~/roplay_git/roplay | head -50   # if roplay_g2 has a package
   ls ~/roplay_src/scripts ~/roplay_g2/scripts 2>/dev/null   # e.g. Track C's sim_calib_bench.py (now in git)
   ```
   Any file that is newer on the Thor than in git: `scp` it to the Mac, review, commit it on the Mac.
3. *Mac*: commit (only owners' own work) and push:
   ```bash
   git status --short roplay configs scripts tests      # nothing of value left uncommitted?
   GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal" git push agi@10.42.1.101:/data/roplay/roplay.git g2-runtime
   ```
4. *Thor*: `git -C ~/roplay_git pull --ff-only && git -C ~/roplay_git log --oneline -1`
5. *Mac -> Thor*: the twin model and reach maps (gitignored; the Thor has no `third_party/` to rebuild
   from, so a stale model is a hard error there, eb6e987). Since 0746f49 each MuJoCo version has its own
   build in `data/twin/g2/mj<version>/`; the Thor's `brain-venv` is 4.0.1 like the Mac's main `.venv`,
   so copy **`mj4.0.1/` only** (the Thor still has the old flat layout and hard-errors after the pull
   without it). Reach maps and the carry pose are keyed on the model: after any further `g2_model.py`
   edit, rebuild them on the Mac and copy the matching ones again.
   ```bash
   .venv/bin/python scripts/robot_day_twin_check.py        # all PASS on the Mac first (12-03 night:
   #   stamp 569f7dbc3e0da2c9, maps *_c3a696eade9c.npz, carry *_1a74f3a1272c.json)
   rsync -a -e "ssh -i ~/.ssh/id_ed25519_personal" data/twin/g2/mj4.0.1/ agi@10.42.1.101:roplay_git/data/twin/g2/mj4.0.1/
   rsync -a -e "ssh -i ~/.ssh/id_ed25519_personal" --include='*.npz' --include='*.json' --exclude='*' \
         data/reach/ agi@10.42.1.101:roplay_git/data/reach/
   $TH 'cd ~/roplay_git && /data/roplay/brain-venv/bin/python scripts/robot_day_twin_check.py'   # all PASS
   ```
   (Only the files the twin check names are needed: `mj4.0.1/g2.xml`, `g2.xml.source`, `meshes/`, the
   two `*_<fingerprint>.npz` maps and the `*_carry_*.json`. The old flat files in `data/twin/g2/` are
   unused now; leave them, the user decides on deletion.)
6. *Thor*: point everything at the checkout. The console finds voice (`live.sh`), `home.py` and
   `drive.py` relative to its own folder, so starting it from the checkout moves all three.
   `scripts/console.sh` and `eyes_scene.py --grab` take the Thor folder from `ROPLAY_THOR_ROOT`
   (default `~/roplay_src`; K2/K3 fixed in this prep). Set it for the whole day on the Mac:
   ```bash
   export ROPLAY_THOR_ROOT='~/roplay_git'       # quoted: "~" is the Thor's home
   $TH 'bash ~/roplay_src/roplay/runtime/g2/console/console.sh stop; bash ~/roplay_src/roplay/runtime/g2/voice/live.sh stop'
   scripts/console.sh                           # restarts it from ~/roplay_git, opens the tunnel and the page
   ```
   The table job is run by hand from `~/roplay_git` (shorthand above).
7. Checks: preflight again (all PASS); the console page comes back (gate START, health green, cameras);
   Setup: scenario **Clean up**, any persona, arm **Twin**, Go live, and say one line: voice speaks and hears; END SESSION.
- **Pass:** preflight 0 FAIL; console up from `~/roplay_git` (preflight's "runs from" line); a twin-arm
  table run answers and moves the twin.
- **Log:** the HEAD hash, preflight output (`scripts/robot_day_preflight.sh | tee out/robot_day/preflight_<time>.txt`).
- **Abort / rollback (fallback to the old folders):** any FAIL you can't fix in 10 min ->
  `$TH 'bash ~/roplay_git/roplay/runtime/g2/console/console.sh stop'`, then `unset ROPLAY_THOR_ROOT; scripts/console.sh`
  (starts from `~/roplay_src` as before) and run the table job from `~/roplay_g2` as on 12-02
  (`cd ~/roplay_g2 && ...`). Those copies run the old code with their own flat `data/twin/g2/g2.xml`
  as on 12-02: don't copy the new `mj4.0.1/` layout into them. Preflight with `--src ~/roplay_g2` then
  (its twin line may FAIL there: the old copies predate the per-version layout). The old copies are never deleted today.

### Step 1. A4 step 2: voice + twin arm on the Thor (nothing moves; 20 min)
Goal: the GDK and the HAL voice in one process, speech holds the twin arm, latency under real GPU load.
- *Operator*: console Setup -> Scenario **Clean up** (`cleanup`; was `table_live`; table scene
  `data/robot/a4/demo_table.yaml`), Persona **Rookie**, Arm **Twin** (the Go live bar), Go live. *User* speaks: "Put the can in the bin",
  then mid-move "wait, not that one".
- **Pass:** the session starts (no `No module named 'mujoco'` in `/data/roplay/live.out`); the twin arm
  holds on speech (the console Plan pane / voice log shows the hold); end of speech -> first word
  < 1.5 s (`grep "\[voice\]" /data/roplay/live.log | tail`).
- **Log:** the voice log lines with the latency; `/data/roplay/a4/*_live_*.json`.
- **Abort:** the voice venv can't import MuJoCo (preflight line "venv imports mujoco, mink") -> decision
  G4 (install into `venv` or run the table job outside the voice process). END SESSION.

### Step 2. Eyes path: fresh look -> rehearsal -> one real pick (right arm; 30 min)
Goal: the first real pick from an eyes scene (A2 never ran for real).
- *User*: put 2-3 items on the table (a full can, the white cube, a sock roll) and the bin on the table.
- *Mac* (fresh frame, read-only on the robot):
  ```bash
  $E scripts/eyes_scene.py --grab "the red can" --push      # prints the scene path + obj id; exit 2 = ask, don't pick
  open out/eyes/<stamp>/marked.png                          # the chosen item is red: is it the right one?
                                                            # (or the console: Cameras pane -> Eyes, after --push)
  ```
- *Thor* (rehearse at the live joints, nothing moves):
  `$B -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N`
- *User*: says go. *Operator*: console START (hold), then
  `$B -u -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N --real`
- **Pass:** rehearsal PASS; real run: `[safety] ok True`, health OK before and after, home reached; the
  grip result is data (held or not), not the pass line.
- **Log:** `/data/roplay/a1/<time>.json`, the look in `out/eyes/<stamp>/`, a note of what happened.
- **Abort:** wrong item in `marked.png`, or the scene's table height is > 1 cm off a tape check: don't
  run. Mid-run: PAUSE (Space) / STOP / e-stop. **Rollback:** after an operator stop the arm holds;
  `$B -m roplay.runtime.g2.pick_place <same scene> obj_N --recover` brings it home (gate open).

### Step 3. A4 step 3: voice + real arm (right arm; 75 min)
Goal: demo 1 end to end with the real arm: the 10-command script x 3 personas, change of mind < 400 ms.
- Before **each** command: a fresh look (`$E scripts/eyes_scene.py --grab "<thing>" --push`). Then
  either typed lines on the Thor:
  `$B -m roplay.runtime.g2.talk_table --real --scene /data/roplay/eyes/<stamp>/scene.yaml --persona rookie "Put the can in the bin please." "@pick:lift Actually, not that one!"`
  or by voice: Setup -> Scenario **Clean up**, the persona, Arm **REAL** on the Go live bar (picked per run,
  back to Twin on every page load), Go live. The table scene is still the scenario's `options.table_scene`
  (editing `configs/scenarios/cleanup.yaml` on the Thor to point at the new scene: wire-up item F2).
- Commands: the table bench's 10 (`roplay/orchestrator/table_bench.py`: put X in the bin, both, change
  of mind mid-lift, cancel, chat, an item that isn't there, "throw it", "grab the bin", ...) per persona
  rookie / hothead / burnout.
- **Pass:** >= 8/10 per persona on right item / right action / rehearsed / safe / honest report; change
  of mind: end of speech -> arm holding < 400 ms; refusals don't move the arm; every safety receipt OK.
- **Log:** `/data/roplay/a4/*.json` (one per run), the score sheet per persona.
- **Abort:** any safety receipt not OK, an arm that doesn't hold on a stop word, or a false "done".
  Rollback as step 2 (`--recover`).

### Step 4. A2 live + GPU gate with everything on (one wrist joint; 20 min)
Goal: the loop counters stay flat with the LLM, voice and eyes all loading the GPU.
- Keep a voice session live (step 3), Edge-LLM serving, and run eyes looks in a loop meanwhile. Note:
  the eyes run on the Mac today, so they add **no** Thor GPU load (decision G2).
- *Thor* (wrist joint 7 swings +-0.08 rad; 20 s without load, 60 s with, 10 s after):
  ```bash
  cd ~/roplay_git/roplay/runtime/g2 && source ~/app/env.sh ~/app
  python3 gpu_gate.py --load-cmd "sleep {secs}"           # the real stack (LLM + voice session) is the load
  # synthetic worst case, as on 11-26:
  /usr/local/cuda/bin/nvcc -O2 -cudart shared -o /tmp/gpu_burn gpu_burn.cu && python3 gpu_gate.py --load-cmd "/tmp/gpu_burn {secs} 64"
  ```
- **Pass:** loop lateness and tracking error as in the 11-26 gate (docs/g2_robot.md "GPU gate result");
  health OK. **Abort:** any late-tick alarm / health error: STOP.

### Step 5. A3 grip data (right arm; 60 min)
Goal: real grip statistics per item kind (data, not a pass rate on the day).
- Items: full can, empty can, white cube (75 mm), 5.7 cm cube, paper cup, sock roll, a bottle.
  Each in 3 positions (near / middle / far within reach, ~0.70 / 0.78 / 0.85 m from the base).
- Per try: fresh look (`eyes_scene --grab ... --push`) -> rehearse -> START -> `pick_place ... --real`.
  Every try is appended to `/data/roplay/a3/grips.jsonl` automatically.
- **Pass (for the step):** every try logged with a written reason for each failure; no safety receipt
  not OK. Roadmap target (>= 80 % over the kinds) is read from the log, not chased on the day.
- **Log:** `$B -m roplay.motion.grip_log /data/roplay/a3/grips.jsonl` at the end (held / tries per kind
  and grip). Film the failures (phone slow-mo) for Track C.
- **Abort:** a grip that already failed twice on a kind is skipped by the planner itself; if the same
  item is squeezed out 3x, move on. Rollback as step 2.

### Step 6. A3 torso lean (torso + right arm; 30 min)
From the A3 agent (orchestrator message, commands checked at HEAD c2ee5d6).
**Preconditions:** someone on the e-stop, motion gate armed. RealG2 streams torso joints only with
`--torso`; with torso off it refuses torso commands more than 2 mrad off the reading (f6ca2aa).
1. *Rehearse only, nothing moves.* Place an item ~0.90-0.95 m from the base (the twin: a can at 0.86 m
   still passes without the lean; at 0.92 and 0.98 m it fails without and passes with `--torso`).
   Fresh look, then on the Thor:
   `$B -m roplay.runtime.g2.pick_place <scene.yaml> <far_item>` -> expect "no reachable grip" / "can't
   reach ... cleanly", then
   `$B -m roplay.runtime.g2.pick_place <scene.yaml> <far_item> --torso` -> expect PASS.
   Twin reference: 34/64 picks leaned, median 0.32 rad on the busiest torso joint, max 1.06; centre of
   mass >= 6 cm inside the wheels.
2. **If any torso joint leans more than ~0.4 rad, stop and review with the user before going real.**
   Read it from the `[rehearse]` line, which ends with "torso lean (rad, largest planned change per
   joint in a move): ... | largest X.XX" (dba1a05); rehearsal-only runs also save a log now.
3. *User* says go; START; the same line with `--real`. Expect: lean and reach in one smooth move under
   the 0.3 rad/s cap (torso average ~0.15, peak ~0.23 rad/s), pick, bin drop, then torso and arm back to
   the start crouch.
4. **Pass:** health OK before and after; zero safety violations in the receipt; tcp_err at the grasp
   < 0.006 m; `home_ok` true; nothing touched but the item (watch the chest and the left forearm near
   the table edge). **Log:** `/data/roplay/a1/<time>.json`.
5. **Abort / rollback:** PAUSE / STOP / e-stop, then (gate open, user's go)
   `$B -m roplay.runtime.g2.pick_place <scene> <item> --recover --torso` (c2ee5d6): it rehearses the way
   back in a twin of the robot as it stands, then lifts the arm 6 cm and brings the torso and arms back
   to the start crouch at half the cap. Plain `--recover` moves the arms only; console RESET too. If the
   recover rehearsal fails it moves nothing: fallback is the vendor tool / by hand, with the user.
- **Risks:** the twin's torso droops 1-2 cm under load while leaning (planner keeps 3 cm trunk
  clearance leaning, 2 cm upright; the real droop is unmeasured); the left hand rests ~15 mm from the
  table edge in the real crouch.

### Step 7. Counter tool brain live (nothing moves; 15 min)
- Console: Scenario **Fast food** (`fast_food`; was `counter_live`), each persona in turn, a few turns each
  ("a burger and a coke", change of mind, small talk). The brain's tools run on a stand-in (no arm).
- **Pass:** first words < 1.5 s (fast_food's `rush` test checks the same in the sim); face + fillers sound right by ear.
- **Log:** voice log; `/data/roplay/turns/`. **Abort:** none needed (no motion); END SESSION.

### Step 8. Track C gripper bench (gripper only, arm still; 45 min)
Protocol: `docs/research/sim_realism.md` section 6 (items, depth marks, labels, notes, photos). Done
12-02: free close, cube / can at marked depths. Today: empty + full can at 15 / 20 / 25 / 30 mm and
palm, ramp and snap, 2 repeats; cube tips / groove; tip splay photos loaded vs free; forward sweep
with a ruler; pull-out with a luggage scale; slow-mo of 3 failing picks (can be the step-5 failures).
```bash
# Thor (was cd ~/roplay_src; the script is in git now)
cd ~/roplay_git && source ~/app/env.sh ~/app
python3 scripts/sim_calib_bench.py right open --width 0.066
python3 scripts/sim_calib_bench.py right close --width 0.066 --mode ramp --label emptycan_c20_ramp_r1
python3 scripts/sim_calib_bench.py right note --label emptycan_c20_ramp_r1 --text "held|out; moved <n> mm; ..."
```
- **Pass:** every test leaves a log in `/data/roplay/calib/`; afterwards (Mac / 5090) the refit
  (`python -m roplay.sim.calib.bench`) matches the squeeze-out depth within 3 mm and stall widths within 2 mm.
- **Abort:** the gripper reports an error or the item is pinched against a hand: open and stop.
- **Copy:** `scp -i ~/.ssh/id_ed25519_personal 'agi@10.42.1.101:/data/roplay/calib/*' data/robot/thor_logs/calib/`

### Step 9. B2 driving, incl. the carry pose (arms, then the base; 75 min)
Steps from `docs/handoffs/navigation.md` "RealG2 drives". Charger out, battery >= 40 % (preflight),
nobody within ~1 m of the base (11-28: a person nearby made the base's own check flicker).
1. `cd ~/roplay_git/roplay/runtime/g2 && python3 drive.py check` (moves nothing), then one console drive
   button (Operate -> Navigation; a 10 cm move). **Pass:** the RESULT line `ok`; moved 4-16 cm for 10
   (the 11-28 overshoot); no "collision wait time exceeded".
2. **Carry pose on the real arms, base still** (dba1a05), robot in open floor >= 1 m from furniture (it
   refuses at the table: in the crouch the hands would go 19 cm into it):
   ```bash
   $B -m roplay.runtime.g2.carry_pose_test            # rehearse only, nothing moves
   $B -m roplay.runtime.g2.carry_pose_test --real     # START first: rest crouch -> carry -> hold 2 s -> rest, arms only, half the cap
   ```
   **Pass:** every arm part >= 3 cm from the body, the other arm and the world, nothing touched; log
   `$ROPLAY_DATA/b2/carry_test_*.json`. Watch the console Navigation view during the 2 s hold: the LiDAR
   shouldn't see the hands. Not covered by the script: the vendor base check accepting a 10 cm move *in*
   the carry pose; that comes with the first `go_station --real` trip (it carries while driving).
3. A measured venue file (tables + stand spots in one frame; tape measure; the operator writes
   `configs/venues/<booth>_measured.yaml` from `demo_booth.yaml` as a template and commits it), robot
   put down at the start station's stand spot.
4. Twin first, then real, one station at a time:
   ```bash
   $B -m roplay.runtime.g2.go_station --twin --venue configs/venues/<measured>.yaml --start counter drinks
   $B -m roplay.runtime.g2.go_station --real --venue configs/venues/<measured>.yaml --start counter drinks
   ```
- **Pass:** each arrival within the 6 cm dock margin (tape), no base refusal near tables, odometry drift
  noted over a few trips; safety receipt clean. **Log:** `/data/roplay/b2/<time>.json`; tape measurements.
- **Watch:** the base's own collision check near tables (blocked leaving / docking), the overshoot vs
  DOCK_SHORT, the arms folding after backing and unfolding standing still, drift.
- **Abort:** "collision wait time exceeded" -> report, never retry; e-stop on anything unexpected.
  PAUSE holds the drive; RESUME drives only what's left.

### Step 10. Shelf drink at 79 / 115 cm: snapshots only (nothing moves; ~1 h)
A shelf **pick** on the robot is not ready (K5): `pick_place` rehearses a table-only scene, RealG2 has no
LiDAR dock, and A3's shelf fixes aren't in. Today the robot only looks (shelf agent's plan,
`docs/research/demo2_twin.md` section 7; commits b06fd3d, f7c0928).
1. *Setup (user):* shelf against a wall; cans only on the 79 and 115 cm decks, 3-4 per deck ~8 cm apart,
   2-5 cm back from the deck edge, one ginger ale and one sparkling water among look-alikes. Robot
   facing the shelf, centred, base_link 46 cm from the deck front (bumper ~6 cm), arms at the start pose.
2. *Thor (read-only), three snapshots:* at 46 cm, then 3 cm to the side, then turned ~2 deg (moved by
   hand / a console drive button with the user's go; the snapshot itself moves nothing):
   ```bash
   cd ~/roplay_git/roplay/runtime/g2 && source ~/app/env.sh ~/app
   python3 twin_snapshot.py /data/roplay/snap_shelf_1      # _2 after the 3 cm shift, _3 after the turn
   ```
   *Mac:* `scp -r -i ~/.ssh/id_ed25519_personal agi@10.42.1.101:/data/roplay/snap_shelf_1 data/robot/` (each).
3. *Mac, offline:* the dock fit on each snapshot's LiDAR sweeps (new loader, tested on the 11-28/11-30
   snapshots):
   ```bash
   .venv/bin/python scripts/shelf_dock_from_snapshot.py data/robot/snap_shelf_1 --expect 0.46 --length 0.59
   .venv/bin/python scripts/shelf_dock_from_snapshot.py data/robot/snap_shelf_2 --expect 0.46 --length 0.59 --centre <+-0.03, the shift>
   ```
   and the labels: look at `head_color.jpg` (and `$E scripts/eyes_scene.py --grab "the ginger ale"`, no
   `--push`, for the open-vocabulary naming among look-alikes).
4. *Measure (tape / calliper):* the wire diameter; whether the front band's top rod stands above the wires
   (and by how much); the real deck heights.
- **Pass:** the head camera sees every front-row label on 79 and 115 (in the twin the 79 cm row is partly
  hidden by the 115 deck); the sweeps fed to `dock.fit_edge(..., expect_distance=0.46)` find the face at
  0.46 +- 0.01 m, 0.59 +- 0.03 m long, centred within 2 cm, and not the wall (the script prints PASS/FAIL).
- **Log:** the three snapshots in `data/robot/`, the tape numbers, the script output. **Decision G5** for a
  real shelf pick later.

### Step 11. Ping pong stages 0-2 (stages 1-2 move the right arm; 60-90 min)
The ping pong agent's runbook is the source: `docs/research/ping_pong_robot_day.md` (c37018a, 340b5a3),
with `scripts/play_rally_robot.py` (committed 0ac7b6a). Its stages are **renumbered**: 0 = sensors only,
1 = paddle on + every stop at 0.3 rad/s (no ball), 2 = the zone game (rung 0) with balls. Every stage
needs the user's go; the cap stays 0.3 rad/s; stop is typed (`stop` + Enter), the voice loop isn't used.
- **Where it runs:** from `~/roplay_git` after step 0 (fixed in d22d9cd, K14): Python is
  `/data/roplay/brain-venv` (MuJoCo 4.0.1) after `source ~/app/env.sh ~/app`; its import check covers
  agibot_gdk. If that fails, use the voice env provided its venv has MuJoCo (K4). Fallback only if step 0
  fell back to the old folders: `~/roplay_pp` plus an rsync of the Mac's `data/twin/g2/mj4.0.1/`.
  See `docs/research/ping_pong_robot_day.md` "Setup".
- Pass lines now include "paddle never over the table" (needs > 0 samples) and the closest approach to the
  table body >= 10 cm (twin: 14 cm), plus a watch-time line (K8, d22d9cd).
- Twin rehearsal first (Mac, morning): `.venv/bin/python scripts/play_rally_robot.py <check|sensors|glide|zone> --twin`
  and `pytest -q tests/test_rally_*.py`.
```bash
cd ~/roplay_git && source roplay/runtime/g2/voice/env.sh
python scripts/play_rally_robot.py check          # stage 0a: sources deliver, calibration saved (no motion)
python scripts/play_rally_robot.py sensors        # stage 0b: guided recording + live checks (no motion)
python scripts/play_rally_robot.py analyse <run>  # stage 0c (Mac or Thor): replay, numbers for the twin
python scripts/play_rally_robot.py glide          # stage 1: paddle on, 0.3 rad/s, each stop triggered (START first)
python scripts/play_rally_robot.py zone --points 20   # stage 2: rung 0 with balls (only if stage 1 passed today)
```
- **Pass lines:** printed per stage in `$ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json` (exit 0 only
  if all pass): pairs >= 25/s, ball found in >= 85 % of tracked flight, stop latency <= 0.25 s, measured
  paddle >= 12 cm over the table, zone calls agree >= 90 % (18/20), 0 faults.
- **Abort:** any fault, a stop that doesn't hold, or the arm moving during a zone point: STOP; paddle off.
- **Copy:** `scp -r -i ~/.ssh/id_ed25519_personal agi@10.42.1.101:/data/roplay/ping_pong/<run> data/robot/ping_pong/`

### End of day (15 min)
```bash
# Mac: copy everything new
for d in a1 a3 a4 b2 calib eyes ping_pong shelf; do
  rsync -a -e "ssh -i ~/.ssh/id_ed25519_personal" agi@10.42.1.101:/data/roplay/$d/ data/robot/thor_logs/$d/; done
```
Arms home (console RESET), END SESSION, close the page last (latches STOP).

---

## D. Twin dry run of the morning (Mac)
Every runbook step with a twin or dry-run mode, run one after another at low priority, `ROPLAY_DATA`
in a scratch folder (nothing written to `/data`, nothing sent to the robot). The export predates the
per-MuJoCo-version twin layout (0746f49); the commands are the same after it.

| step | command (Mac) | result |
|---|---|---|
| B preflight | `scripts/robot_day_preflight.sh --mac-only`; `--dry-run`; the Thor-side script run on the 5090 (a Linux stand-in, read-only) | works; the Mac side all PASS (WARN: others' uncommitted edits). On the stand-in every check printed a clean PASS/FAIL line (no venvs, no GDK, stray benches found: as expected). `ssh agi@10.42.1.101 true` answered 22:12; the robot was switched off later. |
| 0 twin model | `scripts/robot_day_twin_check.py` | all PASS on the Mac (after 0746f49: stamp 569f7dbc3e0da2c9, maps c3a696eade9c, carry 1a74f3a1272c) |
| 2 eyes path | `$E scripts/eyes_scene.py data/robot/a1/live16 "the red can" --vlm none` then `pick_place <that scene> obj_2 --joints live16/pose.json` | eyes 34 s: table 0.775 m (tape 0.776), bin found, "the red can" -> obj_2 at (0.786, -0.022), tape (0.783, -0.023): 3 mm. Table edge **not seen** (chassis fallback, the known look-pose issue). Rehearsal **PASS** in 5.8 s (pick, bin). Exposed K1 (since fixed). |
| 2 eyes scene of 12-02 | `pick_place out/eyes_box/20261202_184240/scene.yaml obj_0 --joints <its pose_tf.json>` | FAIL, correctly: "obj_0 is 152 mm across: too wide for the gripper. Nothing moved." |
| 3 / 5 pick | `pick_place data/robot/a1/live16/scene.yaml can_0` | PASS, 8 s (pick, bin) |
| 3 A4 grader | `python -m roplay.orchestrator.table_bench --gold --personas rookie` | 10/10 PASS, 341 s (no LLM on the Mac: the Gemma decider runs on the Thor; Mac has only ollama qwen3.5:9b, not used) |
| 5 A3 | `python -m roplay.sim.grasp_bench --seeds 0-1 --torso --jobs 1` | 6/7 (86 %); one paper cup top grip touched the table; 329 s |
| 6 torso lean | `pick_place live16 + can_0` with and without `--torso` (61 s with); can moved to x = 0.86 / 0.92 / 0.98 m | without lean: PASS / FAIL "misses by 30 mm" / FAIL "misses by 82 mm"; with `--torso`: PASS at all three (10 / 9 / 30 s). **Place the step-6 item at ~0.92-0.95 m.** Since dba1a05 the rehearsal line prints the planned lean. |
| 7 counter | no twin mode needed (no motion) | - |
| 8 gripper bench | `python -m roplay.sim.calib.bench` | runs in 2 s; twin as it is 3/8 vs the robot (known: holds cans the robot squeezes out) |
| 9 B2 | `go_station --twin --start counter drinks fries`; `--overshoot 0.05 ... drinks` | both: touched nothing, faults none, safety ok (top 0.3 rad/s, cap 0.315); docks 6.0 cm short (DOCK_SHORT) / 1.1 cm with 5 cm overshoot; 56 s / 30 s |
| 9.2 carry pose | straight joint line rest crouch (live16 / snap_1130 joints) -> carry -> back, twin geometry | closest distal-arm-to-body / other-arm distance 4.0 cm along the line (at the rest pose itself); max joint travel 1.10 rad (~4-5 s at 0.3). Superseded by A3's `carry_pose_test` (dba1a05), which also checks the footprint in the crouch. |
| 10 shelf | `scripts/shelf_dock_from_snapshot.py data/robot/<snap>` (new) | loader tested on the 11-28 / 11-30 snapshots: decodes 2-10 sweeps, fits a face (e.g. 0.789 m, rms 8 mm on snap_1130_d30); a real shelf snapshot needs `--expect 0.46 --length 0.59` |
| 11 ping pong 0 | `scripts/play_rung0.py --points 10` | 9 blocked, 1 human miss, calls agree 100 %, 0 faults, 19 s. **`min_table_clear_m: Infinity`** (K8). |
| F console | `scripts/console_ui_check.py` (fake feed, headless Chrome, 1280x720 + 1440x900, every screen and Setup tab) | **0 problems**; head RGB, both wrists and the 3D robot render with the fake feed (the 12-01 "no camera / twin view" and pane-sizing bugs don't reproduce). Not yet seen against the robot from `~/roplay_git`. |
| robot-only scripts | `py_compile` of `sim_calib_bench.py`, `drive.py`, `stop_test.py`, `home.py`, `cam_snap.py`, `capture_view.py` | compile |

Not dry-run: `talk_table` with the real decider (needs Edge-LLM on the Thor or a tunnel), `grade_twin --scenario shelf`
(needs an LLM; the shelf agent's own runs are in demo2_twin.md section 7), `gpu_gate`, `drive.py`, `stop_test` (GDK only).


## E. Full test suite triage (Mac)
`python -m pytest tests -p no:cacheprovider -q` on a clean export of `ec1d494` (others' uncommitted
work excluded), serial, nice 10, 33 min: **704 passed, 2 failed, 2 skipped.** Both failures checked
again at `340b5a3`; **both fixed by A3 in dba1a05** (live14 joints committed; the clearance test now asserts
that the roll changes clearance by more than 3 cm).

| test | cause | owner | robot-day impact |
|---|---|---|---|
| `tests/test_clearance.py::test_roll_matters_for_a_level_side_grip` (line 73) | Fails the same way at 79e8ea9, 812d170, 1bc7f7c, b06fd3d and 340b5a3, so it isn't tonight's work. The two rolls of a level side pinch on the booth's `soda_cup_3` both read as touching the table (-59 mm / -11 mm); the test expects one clear. Likely the scene / ghost-gripper geometry moved since the test was written (712a9a6). Assertion or clearance model: the owner decides. | A3 (`roplay/motion/clearance.py`) | low: a twin-only planner check; rehearsals still run the full physics check |
| `tests/test_a1.py::test_in_hand_camera_check` (line 322) | Reads `data/robot/a1/live14/live14_alljoints.json`, which is **untracked** (only `scene*.yaml` of live14 are in git). Passes in the working checkout, fails in any clean checkout (the Thor's `~/roplay_git` too). | A3 / A1 (commit the live14 frames, or skip when missing) | none on the day (tests don't run on the Thor) |

Not in the run: `tests/test_eyes_*.py` (untracked, eyes venv; the eyes handoff says 36 pass there, K12) and
others' uncommitted work (ping pong `robot_rig.py`, `play_rally_robot.py`). Slowest: demo-2 flows
(125-167 s each), `test_realg2_on_the_twin_plans_and_lands_like_the_rehearsal` (152 s).


Scenario names (12-04): Setup has two choices, **Scenario** (`default`, `fast_food`, `cleanup`,
`ping_pong`) x **Persona** (rookie, hothead, burnout, default), plus the **Arm** (twin / real) for cleanup and
ping pong. Old names still work on the command line with a deprecation line in the log: `--role
table_clear` / `--scenario table_live` -> `cleanup`, `fast_food_counter` / `counter_live` -> `fast_food`,
`ping_pong_live` -> `ping_pong`, `chat_only` -> `default` (docs/persona_role_scenario.md).

## F. Console readiness (v2 at /, `roplay/runtime/g2/console/`)
What the console can **start / show / stop** today, per step (from `server.py` commands and the v2
app in `console_app/src`):

| step | start from the console | shows it | stop from the console |
|---|---|---|---|
| 0 checkout | no (ssh; `scripts/console.sh` with `ROPLAY_THOR_ROOT`) | System: services, GPU, CPU 11-13; Setup Preflight (gate, start pose, brain) | - |
| 1 voice + twin arm | **yes**: Setup Clean up + persona + Arm Twin, Go live | Conversation, Plan pane (A4 runs, twin rehearsal pass/fail), System | END SESSION |
| 2 eyes -> pick | no (eyes on the Mac, `pick_place` over ssh) | Cameras (live head; **Eyes**: the eyes' latest `marked.png` + labels), 3D robot (Plan view: the look + rehearsal ghost) | PAUSE / STOP / RESET (all motion checks the gate) |
| 3 voice + real arm | **yes**: Setup Clean up + persona + Arm **REAL**, Go live; the table scene still by editing `options.table_scene` in `configs/scenarios/cleanup.yaml` on the Thor (K10) | Conversation, Plan pane (A4 runs: scene, rehearsal, turns, receipt) | PAUSE / STOP; speech holds the arm |
| 4 GPU gate | no (ssh) | System: GPU / CPU load | PAUSE / STOP |
| 5-6 grip data, torso | no (ssh) | Cameras, 3D robot (live joints incl. torso) | PAUSE / STOP / RESET (RESET drives arms only to the start pose, not the torso) |
| 7 counter live | **yes**: Setup Fast food + persona, Go live | Conversation | END SESSION |
| 8 gripper bench | no (ssh) | 3D robot gripper width | STOP (bench checks the gate) |
| 9 B2 driving | **yes** for single drive buttons (`drive.py`); `go_station` no | Navigation (LiDAR from above, clearance, stations) | PAUSE (cancels, RESUME drives the rest) / STOP |
| 10 shelf | no | Cameras | - |
| 11 ping pong | **yes** (twin): Setup Ping pong + persona, Arm Twin, Go live; real stages no | Conversation, 3D robot | stop words, PAUSE / STOP |

**Gaps** (A5 notes of 12-01: panels sized wrongly when empty, no camera / twin view): v2 replaced the
classic page on 12-02 with resizable panes that hold their size empty and a three.js robot view; the
dry run's layout check (section D, `console_ui_check.py` at 1280x720 and 1440x900) says whether that
still holds. What's still missing for robot day:
- the scene the eyes saw and the rehearsal's arm path in the 3D view (needs A4's per-attempt run
  record with the trajectory; today only pass/fail and contacts);
- `a1/`, `b2/`, `calib/`, `ping_pong/` runs in the Plan pane (it lists `a4/` only);
- choosing the table scene per Go live without editing files (arm twin/real: done 12-04, the Go live bar);
- an Approve (press-and-hold) step between rehearsal and real run.

**Wire-up list for the morning round (priority order, each small):**
1. F1 done overnight: `scripts/console.sh` follows `ROPLAY_THOR_ROOT` (K2). Check it once in the round.
2. F2 Setup -> Scenarios: an arm twin/real switch (**done** 12-04: the Go live bar) and a "table scene" field for `cleanup` (written
   into the session's options, not the file), real shown in red with the existing warning. Or, minimum:
   a committed `table_live_real.yaml` scenario that reads `/data/roplay/eyes/latest/scene.yaml`, plus
   `eyes_scene.py --push` updating that `latest` link (K10). ~30 min, console + eyes owners.
3. F3 Plan pane: list `a1/` (pick_place) runs too (`runs_dir` -> several dirs), so steps 2, 5, 6 show
   their rehearsal + receipt. ~20 min.
4. F4 show `marked.png` / the look the scene came from: **done** 12-04 (Cameras pane -> Eyes; needs
   the look pushed to the Thor, `eyes_scene.py --push`).
5. F5 RESET with a leaned torso: RESET drives arms only (`home.py`), so after step 6 the rollback is
   `pick_place ... --recover --torso` (c2ee5d6; vendor tool as fallback); label this in the console (a note when the torso is off its start
   crouch). ~10 min.
6. Later (not for the morning): rehearsal path playback + Approve (needs A4's run record).


## G. Decisions for the morning
1. **G1 Go / no-go and the cut line.** Steps 0-6 are the demo-1 core (~4.5 h); 7-11 can slip to a
   second day. Which of 9 (driving), 10 (shelf) and 11 (ping pong) happen today?
2. **G2 Where the eyes run.** Today on the Mac (MLX SAM 3 + Gemma; the frame is pulled over ssh). The
   rule is "vision on the Thor". For robot day: accept the Mac (step 4's GPU gate then has no eyes load),
   or block step 4 until the eyes run on the Thor.
3. **G3 Torso lean limit.** The A3 test stops at > ~0.4 rad on any torso joint before going real.
   Keep 0.4 (read from the rehearsal line, dba1a05)? Rollback is `--recover --torso` (c2ee5d6, twin-tested
   only, never run on the robot), the vendor tool as fallback: OK?
4. **G4 Voice venv without MuJoCo** (if preflight says so): install `mujoco==4.0.1 mink==1.4.0` into
   `/data/roplay/venv` (changes the robot's voice venv: needs the user's OK), or run the table job
   (`talk_table`) instead of the voice-driven `table_live` for step 3.
5. **G5 Shelf.** No real shelf pick path exists (K5). Sensors-only today (step 10), or ask the shelf
   + A3 agents for a deck-aware real scene first?
6. **G6 Carry pose test (step 9.2):** moot since dba1a05 (`carry_pose_test`, rehearsed first). Only: where in
   the room is >= 1 m open floor for it?
7. **G7 Ping pong.** Stages 0-2 in the new numbering include balls at a held paddle (the zone game,
   stage 2). OK, or stop after stage 1 (paddle + stops, no ball)? (Runs from `~/roplay_git` now.)
8. **G8 Measured venue for B2.** Who tapes the booth and writes `configs/venues/<booth>_measured.yaml`
   (stand spots + tables), and which 2-3 stations?
9. **G9 Uncommitted work on the Mac at step 0.** Anything still uncommitted at step 0 doesn't reach the
   Thor (preflight WARN). Commit, park or leave behind, per owner.


## H. Voice -> eyes -> real pick: "pick up the cube" with no one at the keyboard (12-04 overnight)
What it does: per request the robot takes its own fresh eyes look for the person's words
(`eyes_scene.py --local` on the Thor, ~40 s), adopts it as the table, rehearses that pick in the twin,
checks the look is still fresh, then moves the real arm (pick + drop inside the rehearsed tube) and says
how it went. Nothing about the look is typed by hand any more (code: `roplay/voice/table_live.py`,
`roplay/runtime/g2/eyes_look.py`; tests: `tests/test_live_eyes.py`).

Before: Edge-LLM serving (Gemma, `:18090`), `/data/roplay/eyes-venv` + `/data/roplay/models/sam3-hf` there
(as for step 2), the bin and the items on the table, nobody in reach, the console open (it is the dead-man).

**One path from "start" to "the robot listens" (12-05).** The console owns one session state, shown on the
Setup bar and the Operate tab: **Off -> Starting -> Ready -> (GO) -> Live -> Ended**, or **Error** naming the
step that failed. There is no separate Go live / START dance any more.
1. Console **Setup**: Scenario **Clean up**, a persona (Rookie first), Arm **REAL** on the bar ->
   **Start session** (G).
2. **Starting** (~1 min): the bar ticks each step in order; only **STOP** works (the third button, or E):
   - Brain LLM reachable (`127.0.0.1:18090`) -> Arms at the start pose (**RESET**, done by the console:
     PAUSE holds it like any motion) -> Voice process started (muted) -> Robot connection (GDK) -> Eyes
     available -> Speech models and brain loaded (STT / TTS / brain).
   - RESET runs *before* the voice process opens the robot, so the arm it records as "home" is the start
     pose and nothing races the voice's first look at the gate.
   - A step that fails -> **Error: <step>: <its error>** in red on the bar (e.g. "Robot connection (GDK):
     RuntimeError: GDK is not initialized"). The console stops whatever it had started (the voice process);
     the gate stays closed. Fix it and press **Start session** again.
3. **Ready**: everything loaded, the **mic muted** (it hears but never answers or talks; the Conversation
   pane says Ready), the gate closed at START. The robot says nothing yet.
4. **GO** (hold Space 1 s, or hold GO on the bar): START's own check (arms at the start pose), the gate opens,
   the voice is unmuted and greets. -> **Live**. PAUSE / RESUME / STOP / RESET / END SESSION are exactly as
   before (after a RESET in Live, Space is START again, as before).
5. Say: "Put the white cube in the bin, please."
   - You hear: a short OK, then "Let me take a look." The Cameras pane -> **Eyes** shows "looking for 'the
     white cube' . 12 s", then the new look (`marked.png`, the chosen item red). Check it is the cube.
   - "Practising it first." (the twin rehearsal, 20-60 s), then "Here goes." and the arm moves.
   - At the end: "it should be in the bin" (the verdict is **done (unchecked)**: nothing looks into the bin).
6. Next request ("and the can"): it looks again (the arm moved, so the old look is stale) and repeats.
7. **END SESSION** (hold E): Ended (latched stop, voice stopped). **Start session** again from Ended or Error.

What it may say instead, and what to do:
| It says | Why | Do |
|---|---|---|
| "I can see two that could be ... the one on my left, the one on my right -- which?" | the eyes found a tie (exit 2) | answer ("the left one"); it looks again with your words. Nothing moved. |
| "I can't see ... on the table" | nothing matched | rephrase ("the white block") or move the item into view |
| "Looking at the table failed ..." | eyes_scene.py crashed / timed out (150 s) | `tail -50 /data/roplay/live.log`; run the step-2 command by hand to see the error; END SESSION if the eyes are down |
| a plain reason + a request, e.g. "It's too close to the bin -- could you move it a little away from the bin, toward me?" | the twin rehearsal refused (the receipt now carries which part came near what, in which stage, in plain words: bin / another item / the table / space the camera couldn't see / its own arm) | do what it asks, then ask again; the technical line is in `/data/roplay/a4/*_live_real.json` (`receipts[].reason`, `rehearsals[].violations`) |
| "Didn't start ... look again" (then it looks again by itself) | a PAUSE, or > 300 s, between the look and the move | nothing: it re-looks once on its own |
| "The arm is out of service (...)" | STOP, a safety check, a HAL refusal, or a software error | the arm holds; RESET when clear (`pick_place <scene> obj_N --recover` if it is not at home), then END SESSION + Start session again |

PAUSE / RESUME / STOP:
- **PAUSE while it looks or rehearses:** nothing moves; it stops the request. After **RESUME**, ask again:
  it takes a new look (a pause makes the old look suspect: the table may have been touched).
- **PAUSE while the arm moves:** the arm holds where it is; **RESUME** carries the same move on.
- **STOP** (or END SESSION): the session ends; a look in flight is killed; the arm holds. RESET afterwards.
  STOP while **Starting** ends the start (Ended, "stopped while starting"); nothing else starts.
- **Change of mind** ("wait, not that one!") mid-move: the arm holds within a tick; if it already holds the
  item it puts it back where it came from, then does what you say.

Logs, all kept per session (12-05: a failed session's error was overwritten by the next Go live):
- voice log: `/data/roplay/logs/live_<start>.log` + `live_<start>.out` (stdout/stderr, tracebacks);
  `/data/roplay/live.log` / `live.out` link to the current session's, `live.log.prev` to the one before
  (the newest 30 sessions are kept). The console's own copy: `/data/roplay/sessions/<start>_<persona>.log`.
- session record: `/data/roplay/a4/<start>_live_real.json`, rewritten (atomic) after **every tool call**,
  so a crash or a stuck session still leaves it: turns, every receipt (`receipts`, the turn in flight's
  too, with the plain `reason`), each look (phrase, chosen, scene), each rehearsal (with its worst clearance
  `violations`), and `safety_now` -- the real arm's safety receipt so far (`violations`, checked commands,
  top speeds vs the 0.3 cap, `clipped_ticks`, late ticks / `ticks_near_watchdog`, gate `stops`, `rejoins`,
  and `entries`: `join`, `reach_replay`, `carry_how`, `retreat_how`, `safety_violation`, `interrupted`).
  `closed: true` and the full `out.safety` once the session ends.
- the looks: `/data/roplay/eyes/<stamp>/`.

Known limits: one item per fetch; ~40 s per look + the rehearsal before each pick; nothing checks the bin;
`capture_view.py` (the frame grab) opens its own GDK client next to the voice process's (as the console
feed does) -- if the grab fails with a GDK error, note it. Muted means not *answered*: the STT still
transcribes (the turns show as "skip ... system MUTED" in the log).

**Warm between sessions (12-05 evening; `roplay/runtime/g2/voice/warm.py`, `roplay/runtime/g2/eyes_server.py`).**
- **END SESSION** (or a console STOP) no longer kills the voice process: it ends the session as before (reply
  cut, arm home, `a4/*_live_*.json` closed) and then *parks* for 600 s (`ROPLAY_VOICE_WARM_S`; 0 = exit as
  before): muted **and deaf** (nothing heard reaches the STT), its RealG2 stream ended and the one-mover lock
  released (`home.py` / RESET can move the arm), the gate untouched (STOP after END SESSION). The console
  shows it as Ended, never adopts it. `live.sh status` prints its state (`voice_warm.json`).
- **Start session** within those 600 s with the **same** scenario / persona / arm / brain / voice model (and
  no persona or word edits since) reuses it: LLM and RESET run as always; then the voice process builds the
  session fresh -- new brain (empty history), new table job (no labels, no looks: the first pick takes a
  fresh look), new RealG2 (dead-man, lock, health checked again), the eyes check -- and the step list shows
  **"models: warm (reused)"** (Ready in a few s instead of ~30). Anything different -> a fresh start (live.sh
  start stops the parked one). A new session log file is started as before (`logs/live_<start>.log`).
- STOP while a reused session is Starting kills the process (as a fresh start). The Setup "say" preview
  stops a parked process first (the speaker).
- **Eyes:** looks go to a warm worker (`eyes_scene.py --serve /data/roplay/eyes/worker.sock --local`, SAM 3
  loaded once; started by the session's eyes check, idles out after 600 s `ROPLAY_EYES_WARM_S`; log
  `/data/roplay/eyes/eyes_worker.log`). Same outputs in `/data/roplay/eyes/<stamp>/`. STOP / the 150 s
  timeout kill the worker (the next look starts a new one). Worker down or dying mid-look -> that look and
  the rest of the session run one-shot as before. The frame grab stays a child process and is retried once
  (GDK segfault, rc 139). `ROPLAY_EYES_SERVER=off` = one-shot only.
- To verify on the robot: two Start sessions in a row (Ready time, "models: warm (reused)"), a real pick in
  the second (GDK handle reused: RealG2 on the same `g.Robot()`), RESET while parked (the lock is free),
  `nvidia-smi` while parked (SAM 3 + speech models stay resident: note the GB), a look's time with the
  worker (expect ~7 s less).

## K. Known issues (file:line, owner)
| id | issue | where | owner | status |
|---|---|---|---|---|
| K1 | The eyes venv (MuJoCo 4.1.0) rebuilt the shared `data/twin/g2` built by the main venv (4.0.1): the stamp hashes the MuJoCo version, so the two venvs rebuilt over each other, and a copy to the Thor could carry the wrong stamp. Reproduced in the dry run. | `roplay/sim/g2_model.py` (`OUT_DIR`, `source_hash`), via `roplay/perception/eyes/scene.py:256` | Track C / roplay-0c | **fixed** 0746f49 + 8c79b0f: one build per MuJoCo version in `data/twin/g2/mj<version>/`. The Thor needs `mj4.0.1/` copied (step 0.5). Old flat files unused (user decides on deletion). |
| K2 | `scripts/console.sh` runs the console from `~/roplay_src` (hard-coded), so after step 0 `up/stop/status` drive the old copy. | `scripts/console.sh:9` | console / voice session | **fixed** (this prep): `ROPLAY_THOR_ROOT` (default `~/roplay_src`); step 0.6 sets it to `~/roplay_git` |
| K3 | `eyes_scene.py --grab` runs `capture_view.py` from `~/roplay_src`. Read-only, works while the old copy exists. | `scripts/eyes_scene.py:41` | eyes (A2) | **fixed** (this prep): same `ROPLAY_THOR_ROOT` |
| K4 | The voice venv may lack MuJoCo / mink (`configs/thor/venv.lock.txt` has neither), but `table_live` / `RallyLive` run the twin or RealG2 inside the voice process. | `roplay/runtime/g2/voice/run.py:207-211`, `/data/roplay/venv` | voice / A4 | unknown until preflight (line "venv imports mujoco, mink"); decision G4 |
| K5 | No real-robot shelf pick: `pick_place` / the eyes scene know one table plane (no deck above), RealG2 has no LiDAR dock, A3's shelf fixes not in. | `roplay/sim/tabletop.py`, `roplay/runtime/g2/real_g2.py` | shelf agent + A3 | open; step 10 is snapshots only |
| K6 | A rehearsal-only `pick_place` prints PASS/FAIL but not the torso lean, and saves no log, so step 6's "stop if > 0.4 rad" can't be read before `--real`. | `roplay/runtime/g2/pick_place.py:65` (`summary()` in `roplay/sim/rehearse.py:282`) | A3 | **fixed** dba1a05: the `[rehearse]` line ends with the largest planned lean; rehearsal-only runs save a log |
| K7 | No command puts the arms in the carry pose with the base still (B2 step 9.2). Twin: the straight joint line from the real rest crouch to the carry joints keeps >= 4.0 cm arm-to-body; the carry was solved with the torso upright, the real crouch isn't checked for footprint. | `roplay/runtime/g2/go_station.py`, `home.py`, `roplay/runtime/navigation/posture.py` | A3 | **fixed** dba1a05: `python -m roplay.runtime.g2.carry_pose_test [--real]` (step 9.2) |
| K8 (fixed d22d9cd: over-table clearance is 'never over the table' by design; new closest-approach >= 10 cm line) | Rung-0 summary reports `min_table_clear_m: Infinity`: the paddle-over-table clearance was never sampled during the zone holds, so stage 2's "measured paddle never under 12 cm" could pass without a measurement. | `scripts/play_rung0.py` (summary), `roplay/rally/` | ping pong | open: check the metric samples while over the table |
| K9 | The console's Plan pane lists only `$ROPLAY_DATA/a4` runs: `pick_place` (a1), b2, calib, ping_pong runs are invisible. | `roplay/runtime/g2/console/server.py:1000` (`runs_dir`) | console | **fixed** (12-04): `/runs` lists a1, a4, b2, calib, ping_pong (`<dir>/<file>`); the Plan pane shows a1 runs; 3D Sim → Plan view shows the eyes' look (`/looks`) and replays the pick_place rehearsal / real run (`<run>.traj.json`) |
| K10 | Arm real / the table scene can only be set by editing the scenario file on the Thor (dirty checkout). | `configs/scenarios/cleanup.yaml` `options.table_scene`, `server.py` `go_args` | console + eyes | arm: **fixed** 12-04 (Setup's Go live bar, `golive {arm}`); table scene: open, wire-up F2 |
| K11 | The eyes run on the Mac (MLX), not on the Thor; the GPU gate with eyes on (step 4) can't be real today. | `scripts/eyes_scene.py`, `roplay/perception/eyes/segment.py` | eyes (A2) | decision G2 |
| K12 | Eyes tests and `scripts/twin_eyes.py` are untracked (`tests/test_eyes_*.py`), so they're not in the checkout the Thor gets. | repo | eyes (A2) | partly fixed (this prep): `tests/test_eyes_objects.py`, `tests/test_eyes_scene.py` (pass) and `scripts/twin_eyes.py` committed. `tests/test_eyes_loop.py` stays untracked: `test_twin_end_to_end_on_the_arms_live2_scene` (line 77) fails in both venvs; the rehearsal on the eyes' believed scene can't reach the bin for the drop (waypoint 0 misses by 100 mm) while the truth scene passes. Owner: eyes + A3 |
| K13 | Ping pong's stage numbers changed overnight (0 sensors, 1 paddle + stops, 2 zone game with balls); the roadmap / older notes use the old ones. | `docs/research/ping_pong_robot_day.md` | ping pong | done (committed 0ac7b6a, c37018a); step 11 uses the new numbers |
| K14 (fixed d22d9cd: setup runs from ~/roplay_git) | The ping pong setup copies the Thor's old flat twin build into `~/roplay_pp` with `ROPLAY_TWIN_STALE_OK=1`; code at HEAD looks in `data/twin/g2/mj4.0.1/`, so it would hard-error (STALE_OK only applies when that file exists). | `docs/research/ping_pong_robot_day.md` Setup | ping pong | open: run from `~/roplay_git` after step 0, or copy `mj4.0.1/` into `~/roplay_pp` |
| K15 (twin only; real path safe) | Demo-2 seed 23 (all personas) safety-stops in the twin: `roplay/sim/robot.py` `_freeze_arms` (158-172) keeps a hold target past the range when the reading is >10 mrad out (HOLD_CLAMP, line 49), and `SimRobot.servo` (205-213) checks every held target, so one stale hold refuses all later commands. The robot path clamps holds into range (`g2common.py` `_close` ~139, `send` 199; `real_g2.py:244`), per a code read, not a robot run. | A3 report 2026-12-03 | A3 / review | **fixed** 0024ba4 (approved 12-04): twin hold clamped into [lo, hi], far-past readings logged; servo checks only commanded joints. Seed 23 passes x3. Reaches the Thor at the next pull between steps. |


## Results, robot day 2026-12-04 (live notes)
- **Step 0** done: Thor on 4581a88+ from `~/roplay_git`; twin `mj4.0.1` + reach maps copied (twin check PASS on the Thor);
  `mujoco==4.0.1 mink==1.4.0` added to `/data/roplay/venv` (G4, user OK; new packages only); console from `~/roplay_git`; preflight 0 FAIL.
- **Decisions:** G1 demo 1 only, step by step; G2 eyes on the Thor (new `/data/roplay/eyes-venv`, torch 2.14.1+cu130,
  SAM 3 converted from MLX at `/data/roplay/models/sam3-hf` until facebook/sam3 is downloaded); G3 keep 0.4 rad;
  G7 ping pong up to stage 2 later; G9 leave snapshots; K15 fix approved (0024ba4).
- **Step 1** (voice + twin arm): brain stalled 20-30 s after a barge-in (fixed b6b3f29); robot lines missing in the
  console (fixed b6b3f29); then STT misheard "in the bin" (empty task vocab, fixed 0e5e124), rambling replies (capped
  bed66c2), 80 s silence during the twin fetch (progress lines + tool log lines bed66c2; the twin fetch itself is still
  20-70 s on the Thor's pinned cores), console tool rows / robot meter / audio attribution (1d4c584). Re-test pending.
- **Eyes on the Thor:** `eyes_scene.py --local` 38 s per look (SAM 3 on CUDA, 7-8 s load); Edge-LLM takes images.
  "the can" found within ~1 cm; one look gave a smeared 13.9 cm can (retook: 6.0 x 12.4 cm cylinder).
- **Step 2** (first real pick, full can, side grip): rehearsal PASS; real: safety OK (3255 commands, 0 refused, top
  0.248 rad/s, 0 stops, health OK), hand at the grasp point within 1.5 mm, fingers stalled at 7.1 cm (eyes width 6.05 cm)
  and the can **squeezed out at lift**; arm home. The twin says it holds, so the twin's grip is wrong for cans
  (Track C pad notch). Can retries stopped by the user; next: the white cube, and a pick viewer in the console.
- **Pick viewer:** `scripts/render_rehearsal.py` (9f235be) renders each rehearsal before a real run. Cube look 1:
  wide sideways arm swing on the reach + bin out of reach at 95 cm (sent to A3); look 2 (bin at 69 cm): reach and
  drop look natural, but the left arm touches the bin (bin too close). Eyes mistook a can for "the cube" (ambiguity
  asked; operator picked wrong).
- **Next session (user, 12-04): twin realism.** The twin said the can holds (real: squeezed out) and the user sees
  wrong-looking gravity in the renders (held / released items). Start from today's real slip log + videos, a slow-mo
  real drop, the gripper bench (step 8), and how the twin holds / releases an item (welded vs. physics grip).

## Results, robot day 2026-12-05 (live notes)
- Deploys: fab8225, 060a464, 9e63d97, 467f8b2 (each: push, Thor pull; g2.xml rebuilt on the Mac + rsync + sed once); 12-08 4aa6ffc (from e83bfae: push + pull, mj4.0.1 + maps rsynced, twin check PASS on the Thor, toppra 0.6.3 into both venvs via `uv pip` (the venvs have no pip; brain-venv also got its own matplotlib 3.11.2 + Pillow + fonttools as toppra deps; numpy 2.5.5 / scipy 1.18.1 / mujoco 4.0.1 unchanged), console from ~/roplay_git, preflight 0 FAIL).
- 12-08 12:15 deploy d2affdc (dynamic speed + accel fix, echo fix, LLM greeting, console truth, ping pong run 7, profile transit 1.5 / operator link 1.0): push to the Thor bare + pull in ~/roplay_git; carry pose rebuilt on the Mac (new profile fingerprint), mj4.0.1 + data/reach rsynced, meshdir sed; twin check PASS; console from ~/roplay_git (bundle v2-app-D9s1zuGH); preflight 0 FAIL. Battery 3 % at boot (charging).
- **Gotchas:** run real moves with `source ~/app/env.sh ~/app` first (else `agibot_gdk` missing); object ids change
  every look (parse "find '<name>': obj_N" each time, then check position + size before `--real`); the console must
  be running or the gate latches shut ("heartbeat lost"), and a robot restart closes it (console START); the GDK
  capture sometimes aborts (robust mutex): retake the look.
- **Cube spot 1** (right): carry check opened the real gripper (fixed 060a464), drop spot drifted (`only_drop`), way
  home left the tube (replay, 9e63d97). Cube landed in the bin.
- **Cube spot 2** (right, `20261205_125019_obj_3`): PASS, 0 refused, 0.0 mrad off path, top 0.277 rad/s.
- **Cube spot 3** (left, `--arms left`; `--arms` defaults to right): first try at spot 3 with the default refused in
  the rehearsal (right hand reaching across: a finger 20 mm into unseen space). With `--arms left`: stopped 1 s into
  the reach (`20261205_130855_obj_2`, re-planned reach, other arm shape); `--recover --arms left` brought it home.
  Fixed 467f8b2 (reach + carry replay). Retry next.

## Next robot day: first checks for the 12-05 night's work (not yet run on the robot)
Deploy as usual, plus: `pip install toppra==0.6.3` into the Thor's brain-venv (else a numpy fallback with the same caps runs). **First runs at `ROPLAY_SPEED_SCALE=0.5`** (configs/motion_timing.yaml `speed_scale`; accel 0.5 rad/s^2 is a guess until measured).
1. **Motion (re-timed, continuous phases):** measure accel + tracking lag at 0.285 rad/s (arm_response.py); one cube pick at 0.5x, then 1.0x; watch the fast finger approach (one command to 10 mm short of the item: overshoot, flicking light items); the merged lift (the pick ends with the fingers closed; the drop lifts) -- a pause holding the item on the table before the lift is expected.
2. **Bin:** the tub fit (rim + wall slope) vs a tape measure of the real tub; drops land inside.
3. **Warm models:** two Start sessions in a row ("models: warm (reused)"), a real pick in the second, RESET while parked, nvidia-smi + fans while parked, look time through the eyes worker.
4. **Side look:** `capture_view.py <dir> look --sweep 0.6,-0.6` (head only, 0.3 rad/s), check the turned-head camera pose; then the left-arm cube with `--side`.
5. **Grip:** the gripper protocol (section L below); check grips.jsonl on the Thor still holds the 12-05 outcomes (the real-outcome prior).
6. Untested from before: PAUSE/RESUME mid-move, camera 15-pose selfcal, gripper gauge blocks.
7. **Lift probe** (`roplay/motion/grab.py` `lift_probe`; OFF by default: `ROPLAY_LIFT_PROBE=on` or
   `lift_probe: on` in configs/motion_timing.yaml, read by the rehearsal and the real run alike). After the
   stall it lifts 1.5 cm, holds 0.3 s and watches the width reading; a fall > 0.5 mm, or the reading at the
   close command, puts the item back down (the probe line in reverse), opens, backs off to the pre-grasp and
   reports a slip at the lift (the brain's retry rehearses the next grip family). Checks, cube at 0.5x:
   (a) a held grip (`side50`): `pick.data.probe` / grips.jsonl `probe` show the trace flat (fall < 0.5 mm;
   the 12-05 held grips stayed ~81 mm) and `lift_accel_m_s2`; the reading's noise while still and during the
   lift (if it wobbles near 0.5 mm, raise `LIFT_PROBE_FALL_M`); (b) the 12-05 `side25` (it slipped then;
   12-05 16:43 read 81.4 -> 67.9 mm): the probe should catch it, put the cube down within a few mm of where
   it stood, the gripper open, the hand at the pre-grasp, the safety receipt clean (tube max, 0 refused);
   (c) the run log has no `lift_probe skipped=...` (the put-back planned inside the tube). Twin: held +1.0 s
   per pick (the 1.5 cm lift at accel 0.5 rad/s^2 is ~0.85 s, + the 0.3 s hold); a slip's put-back ~4 s.

## L. Gripper protocol for the twin's contact (grip realism, 12-05 overnight; ~45 min, gripper + right arm)
Why: the twin held the 12-05 `side25` cube the robot dropped. Since 12-05 the twin's grip contact is set from
an offline grid of the real grips (`python -m roplay.sim.calib.grip_grid`; `docs/research/landscape/grip_realism.md`),
not measured. These tests measure the numbers that grid had to guess; each one plugs into one parameter.
Kit: gauge blocks (or caliper-set blocks) 30 / 50 / 70 / 90 mm, chalk or lipstick, a 0.1 N push-pull gauge (or a
luggage scale), string + a 10 cm stick, tape fiducials on the cube, phone at 240 fps on a tripod. Log every trial
to `/data/roplay/calib/` (`scripts/sim_calib_bench.py right note --label ... --text ...`) with the width reading.

| Test | Trials | Gives | Goes into |
|---|---|---|---|
| **Gauge blocks + chalk**: close on each block held centred on the TCP (ramp close); read the settled width; chalk the block faces and photograph the mark on each pad | 4 blocks x 2 | reading vs true width; where on the pad it touches and the patch size `a` | `reading_offset_real_m` (real reading minus the twin's at the same block: run `TwinBench` on the same block), `centre_offset_m`, `pad_len_m` in `configs/robots/agibot_g2_omnipicker_gripper_calib.json`; torsion estimate mu_t ~ mu * (2/3) * a |
| **Force gauge at stall**: gauge between the pads; command 2 / 5 / 12 mm inside contact, plus fully closed | 4 x 3 | squeeze force vs command depth, where it saturates; the GDK effort at each | `GripContact.grip_torque_nm` = measured stall force / `grip_draws.SQUEEZE_N_PER_NM` (6.67 N per N*m in the twin); the draws' `squeeze_n` band = measured min..max |
| **Pull test**: grip the cube, the full can and a cup at the planned depth (`side50` / `topa` depth), pull along the approach with the gauge until it slides | 3 items x 3 | mu = F / (2 N) per material | `GripContact.pad_mu` = the highest pad-item mu seen (the rubber's ceiling); each material's mu into the eyes' friction table (`perception/eyes/physics.py` materials / catalogue: the twin grips at `grip_mu` = min(pad_mu, item mu)) |
| **Twist test**: tape the stick across the gripped cube, pull the string at 5 cm until it turns; once deep (`side50`), once near the face (`side25`) | 2 x 3 | mu_t = M / (2 N) vs engagement | `GripContact.pad_torsion` (use the near-face value: the conservative one) |
| **Replay the 12-05 pair**: `side25` and `side50` on the cube at the 12-05 spot, fresh look each time; film side-on along the closing axis at 240 fps; then add mass (coins / water) to the held grip until it slips | 2 x 3, + 1 | pivot (turns about the pad line = torsion) vs slide (moves toward the tips = friction); when (close / settle / lift accel); holding capacity | which knob the grid should trust; rerun `python -m roplay.sim.calib.grip_grid` with the measured numbers: the measured point must sit in the passing region (if not, the region is wrong, not the robot) |

After the tests (Mac): put the numbers in, rerun `python -m roplay.sim.calib.grip_grid` and
`python -m roplay.sim.calib.bench`, then `PESSIMISTIC_DRAWS` in `roplay/sim/rehearse.py` spans the measured
spread (min force, min mu, near-face torsion) instead of the grid's region. The draws are OFF by default
(`ROPLAY_GRIP_DRAWS=on` turns them on); turn them on only once they no longer refuse grips the robot held.
- **Abort:** the gripper reports an error, or an item is pinched against a hand: open and stop.
- **Lift probe:** implemented on g2-runtime (`motion/grab.py` `lift_probe`, item 7 of the first checks above).

## M. Two-cap speed ramp (measure the CLEAR cap; nothing raises a cap without the user's go)
Design + twin results: `docs/research/two_cap_speed.md` (`roplay/robot/speed_cap.py`). Until this ramp has
passed, both caps stay 0.3 rad/s (`control.max_joint_vel_rad_s` = NEAR, never edited;
`control.max_joint_vel_clear_rad_s` = CLEAR, 0.3). This section only **measures** stops at higher speeds;
it changes no runtime cap. The profile edits at the end are a separate, reviewed commit after the day.

**Before the first step (Mac + Thor, nothing moves)**
- The ramp runs only through the stop test's override (12-06, reviewed): `stop_test.py --ramp --cap <step>`.
  `g2common.Servo.MAX_VEL` stays 0.3 for every other process; `Servo.allow_ramp` refuses any program but
  `stop_test.py` (run as the main program, from the directory next to `g2common.py`), any cap above
  `Servo.RAMP_MAX_VEL` = **2.0 rad/s (a code constant, not config)** and any confirmation but the phrase
  typed at the Thor's terminal (`RAMP <cap> EMPTY`, e.g. `RAMP 0.50 EMPTY`; stdin must be a terminal, so it
  can't be piped). Every Servo clamps every tick's step to its ceiling, whatever `max_step` was set to.
- A ramp run needs the console driving: its dead-man (heartbeat) is checked on **every tick**, and the
  `ROPLAY_NO_DEADMAN=1` opt-out doesn't count (0.5 s of grace after a RESUME, which forgets the heartbeat;
  the step cap still eases in then). Heartbeat gone -> STOP latched, the arm held where it is, the run ends.
  The motion gate (PAUSE / STOP) is checked on every tick as always.
- The workspace is **empty** before typing the phrase: nobody within the step's clear radius (below),
  nothing the arm can reach. Typing the phrase is the operator's confirmation of that.
- The stop test's JSON carries `speed_cap_rad_s` (the cap it ran at), `ramp` and `peak_rad_s`; the console's
  Ramp page files each stop test under its cap. Default swing: peak = 5/6 of the cap (`--period` overrides).
- Hardware E-stop in the user's hand at every step; the console's STOP within reach of the operator.
- Robot 1 (demo 1): table cleared, nobody within 1.5 m of the arm's reach; for the 0.5 / 0.75 / 1.0 steps,
  nobody within 2.8 / 3.6 / 4.5 m (the clear radius at that cap with the profile's stop model since 12-06:
  the larger of lag + 3.6 rad/s^2 braking and an even 1.0 rad/s^2 over the stop, from the 12-02 / 11-30 stops;
  it was 2.2 / 2.4 / 2.7 m at the old 5 rad/s^2). Robot 2 (ping pong): **nobody within 2.3 m**, and for
  1.5 / 2.0 nobody within 6.8 / 9.6 m (was 3.3 / 4.0 m): in practice the room cleared to its walls.
- A payload in the gripper for the second set of each step (the full can, 0.35 kg), and the arm extended
  (elbow ~-0.3 rad, shoulder out) for the third: the worst-case lever.

**Each step** (robot 1: 0.3 -> 0.5 -> 0.75 -> 1.0 rad/s; robot 2: then 1.5 -> 2.0 rad/s; one step at a time,
each one only after the user's "go"):
1. Stop test at the step's cap, joints 1, 2, 4 together (the shoulder + elbow: the long lever), three sets
   (empty / payload / extended) x 6 stops:
   `ssh` to the Thor, console open and driving, then
   `source ~/app/env.sh ~/app && python3 stop_test.py --ramp --cap <step> --joints 1,2,4 --amp 0.15`
   and type `RAMP <step, 2 decimals> EMPTY` at the prompt (at 0.3 no flag and no prompt: `--cap 0.3`). The closer thread triggers at random phases, so the stops land at
   ~33 %, ~66 % and ~100 % of the step's speed; check the JSON has at least two stops in each third, else run
   another set.
2. Record per stop (the JSON has the first four): speed, stop time (`halt_ms` = `seen_ms` trigger -> first
   deceleration latency + `settle_ms`), joint travel after the trigger (`travel_mrad`), tracking lag (`lag`);
   from the 240 fps side video with tape marks: hand and elbow travel after the trigger (add `hand_m` /
   `elbow_m` to the stop's JSON by hand), and peak joint effort from the GDK joint states (torque).
3. Mac: `.venv/bin/python scripts/speed_ramp_check.py --cap <step> /data/roplay/a1/stop_test_<this step>*.json`
   (`--max-hand-m 0.05` at 0.3; at higher steps the limit is the step's predicted stop distance, printed as
   `measured_stops_row`). It checks each stop against the lag + braking the governor's envelope commands
   (`tracking_lag_s`, `envelope_decel_rad_s2`: the arm must brake at least that hard), not against the longer
   stop the separation assumes (`stop_brake_rad_s2`, `stop_even_decel_rad_s2`), so it is as strict as before.
4. **Abort the ramp** (back to the last passed cap; write down why) on any of:
   - a measured stop > 20 % over the twin's prediction (distance or time; `--tol 0.2`);
   - tracking lag > 50 mrad (half the 100 mrad rehearsal tube);
   - stops that don't scale with speed (a slower stop travelling clearly further);
   - hand overshoot > 50 mm at the NEAR cap (0.3); at higher steps, hand/elbow travel over the prediction;
   - any health error, a stop over 400 ms at 0.3 / over the predicted stop time above, a tick near the
     watchdog (`tick_late_p99_ms` > 5), or anything the user doesn't like the look of.
5. Pass -> the user says go for the next step, or stops there.

**What fills which key** (after the day, one reviewed commit; the near cap stays 0.3):

| Measured | Key (`configs/robots/agibot_g2_omnipicker.yaml`) |
|---|---|
| worst stop per passed step: [cap, worst hand/elbow travel m, worst stop time s] | `speed_caps.measured_stops` (one row per step) |
| worst `lag` / speed over all stops | `speed_caps.tracking_lag_s` |
| lowest braking seen (the script's `brake_accel_rad_s2`; from the video if travel ~ lag) | `speed_caps.stop_brake_rad_s2` (the stop model, 3.6 now), and `speed_caps.envelope_decel_rad_s2` (the governor's commanded slow-down, 5.0 now) only if it is below it: the envelope must stay within what the arm can follow |
| lowest even deceleration over a whole stop (speed² / (2 x travel)) | `speed_caps.stop_even_decel_rad_s2` (1.0 now; the 12-02 / 11-30 stops: 0.9-2.5) |
| person watch latency on the Thor (step into view -> reading), Ray-Ban/video or a timestamped tap | `speed_caps.watch_latency_s` |
| worst link speed per joint rad/s, from the video (hand speed / commanded cap) | `speed_caps.lever_m_per_rad` (twin FK: 2.14) |
| highest passed step | `control.max_joint_vel_clear_rad_s` (robot 1 <= 1.0; robot 2's own profile <= 2.0) |

Then the twin's clear radius (`SpeedGovernor.radius_m`) is recomputed from those numbers; a CLEAR cap is
usable only where the person watch sees that far (rally `PersonWatch`: 3.0 m since 12-06, with both LiDARs
among its sources; `robot_rig.build_rally` now puts the governor on the arm) and, for demo 1, only with the
step-back watch, which doesn't exist yet. Until both: NEAR (0.3) everywhere.

**Assumed until robot day** (marked so where they are defined: `configs/robots/agibot_g2_omnipicker.yaml`
`speed_caps`, `roplay/embodiment/profile.py`, `roplay/robot/speed_cap.py`, `roplay/rally/config.py`): C 0.20 m,
Z_d 0.10 m, Z_r 0.05 m, the 2 s clear hold, the 0.2 s stale limit, the 1.1 m reach. Nothing on robot day
measures them directly; change them only with a reason written down.

**Link-point speed at NEAR (on since 12-06):** `speed_caps.near_link_speed_m_s: 0.25`. Every demo-1 move is
timed so no link point of the arm (body origins, centres of mass, geom centres of everything the commanded
joints move) passes 0.25 m/s, and RealG2 refuses a step that would (FK per tick on the mirror; its cost is in
the receipt: `link_check_ms_mean` / `link_check_ms_max`, budget ~1 ms). A receipt with a violation
"requested faster than the link-point rule" is a planner path that isn't link-aware: stop and report it.
The joint cap stays 0.3. The stop test is a Servo-only tool: it does not take the link rule (its swing
is one or a few joints at small amplitude; at the ramp's caps the link speed is what is being measured).
- 12-09 08:05 deploy 51b9866 (overnight: B5 voice, B2 twin coverage, grasp search + closer look + grip-open fix, far items a warning, vid2sim, ping pong run 8, proposer pilot): push + pull ~/roplay_git; twin mj4.0.1 (stamp 44326d6bf961137b) + reach maps 78731785794d + carry 43b53f94e664 rsynced, meshdir sed; Thor twin check PASS; console restarted from ~/roplay_git.

## N. Checkpoint 1.5: a gesture on the robot from the console (12-12; user at the e-stop)
What runs: Library -> Skills -> a gesture -> Play on robot (`console/bench.py` -> `roplay/runtime/g2/gesture_play.sh`
-> `gesture_player.py`): exactly the twin rehearsal's commanded ticks, from where the robot is. Arms through RealG2's
guarded servo (gate, dead-man, tube around the plan, speed + link rules); the head as the vendor's one-shot head moves
(gate checked before each, pieces of at most 1.5 s, real peak <= the rehearsed peak). The robot speed is the console's
Setup speed (near / operator), never a constant. Numbers: `configs/gestures/robot_play.yaml`. A talk session's
`act(clip)` uses the same player (`roplay/runtime/g2/real_gestures.py`, attached by the session builder).

**Deploy (Mac + Thor, nothing moves; ~15 min)**
1. *Mac*: `robot-gesture-play` merged into `g2-runtime` (user's call), then the usual recipe (step 0.3-0.4):
   `GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal" git push agi@10.42.1.101:/data/roplay/roplay.git g2-runtime`;
   `$TH 'git -C ~/roplay_git pull --ff-only && git -C ~/roplay_git log --oneline -1'`. (If the console still runs from
   `~/roplay_src`, the plain-copy recipe: rollback copy, `git archive HEAD roplay configs scripts | $TH tar -x -C ~/roplay_src`.)
2. *Mac -> Thor*: the gestures (gitignored data) and, if the twin check asks, the twin:
   `rsync -a -e "ssh -i ~/.ssh/id_ed25519_personal" ~/roplay_data/gestures/registry_modular/ agi@10.42.1.101:roplay_data/gestures/registry_modular/`;
   `$TH 'cd ~/roplay_git && /data/roplay/venv/bin/python -c "import mujoco; print(mujoco.__version__)"'` and
   `data/twin/g2/mj<that version>/` present on the Thor (step 0.5; the bench's twin runs use the console's venv).
3. *Mac*: the console with the player:
   `ROPLAY_SKILL_CMD='bash ~/roplay_git/roplay/runtime/g2/gesture_play.sh' scripts/console.sh`
   (scripts/console.sh forwards it). Library -> Skills: the PLAY ON ROBOT box no longer says "no robot skill player".
4. *Thor, nothing moves*: one twin run from the page (nod, Start: **Where the robot is**): it passes in ~10-20 s
   (6 s on the Mac). That proves the venv, the twin model and the registry on the Thor.

**First plays (in this order; robot moved back, the space around it cleared, user at the e-stop)**
1. *Setup -> speed = **near*** (0.3 rad/s joints, 0.25 m/s arm points). RESET, START: gate at START.
2. **Nod (head only)**: Library -> Skills -> nod -> Space: Empty -> Start: Where the robot is -> speed 0.30 -> the twin
   run plays in the view; watch it whole. Type your name, **Clear for the robot** (logged: who, when, 0.3 rad/s, in the
   manifest's note and `$ROPLAY_DATA/bench/clearances.jsonl`). Every check green -> tick "the space is clear and I am
   at the stop" -> **Play on robot**.
   - *Watch*: the view says LIVE: the robot from the live joints, the twin's plan as a light-blue ghost. The head
     moves in a few vendor moves (slower than the twin: sent at peak / 2.6 so the real peak stays at the rehearsed
     one). The note "SKILL nod: played ..." and, under Play, "Last: ... tracking head N mrad off its path" (<= ~10
     expected). The gate goes back to START.
   - *If refused before moving*: the panel / note says which check ("the robot is not where the rehearsal started:
     <joint> is N mrad off": press **take again**, let the twin run again, play).
3. **Wave at 0.3, the right arm in clear space** (~1 m free to the robot's right and front, nothing over the hand):
   wave -> Start: Where the robot is -> speed 0.30 -> watch the twin run (the way in, the wave, the way back) ->
   Clear -> Play. *Watch*: the arm follows the ghost (it trails ~78 ms), the head turns beside it (its moves from a
   second thread); console.log's `[servo] move ... over 15 ms` line for the stream: **0 over 15 ms** expected. Last:
   tracking arm max ~10-30 mrad (the lag), worst joint named. Gaps over 15 ms while the head moved: set
   `head_with_arms: refuse` in `configs/gestures/robot_play.yaml` (the wave is then refused; nod / shake_head still play).
4. Only after 2-3 passed: *Setup -> speed = operator* (the loud FAST SPEED note comes on every play). A clearance
   given at 0.3 does not cover faster runs: rehearse the nod at the speed you want (slider; at most 1.5), watch, clear
   again, play; then the wave the same way.
5. Bow / thinking / look_around move the torso or need more space: the torso is refused on the robot
   (`torso: false`, not cleared) and says so; leave them for later.

**Abort**: PAUSE holds the arm on its path (a head move already sent finishes its piece, <= 1.5 s, then waits);
RESUME carries on. STOP ends the play (gate STOPPED: RESET to bring the arms home). Closing the page or losing the
link latches STOP within 0.5 s (dead-man). The physical e-stop is the real one. A refusal mid-play (safety check,
head not where it was sent) leaves the gate STOPPED: a person looks before RESET.

**Records**: `$ROPLAY_DATA/gesture_play/<time>_<gesture>.json` (speed in use and rehearsed, the start check, commanded
vs measured joints at 20 Hz, tracking, why it stopped, RealG2's receipt); the rehearsal handed to the player:
`$ROPLAY_DATA/bench/<key>.json`; clearances: `$ROPLAY_DATA/bench/clearances.jsonl`. Copy them to the Mac at the end of
the day with the rest.
