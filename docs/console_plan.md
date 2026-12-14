# Operator console: stages

Rule for every stage: **the robot only hands over bytes it already has; the Mac does the work.**
No decoding, re-encoding, FK, colour maps or drawing on the Thor. Nothing is read from the GDK
unless a page is open and looking at it. The safety path (gate, heartbeat on `/ws`) never shares a
socket with bulk data.

## Current local setup

From the repository root with the project virtual environment active:

```bash
pip install -e ".[console,sim-cpu]"
bash scripts/console_fake.sh 8799
```

Open `http://127.0.0.1:8799/` to use the checked-in console build with fake robot data. For frontend edits, keep the fake server running and run `npm ci` followed by `npm run dev` in `console_app/`. Vite serves the app at `http://localhost:5175/next.html` and proxies data to port 8799.

Run `npm run build` in `console_app/` to rebuild `roplay/runtime/g2/console/static/next.html` and its assets. The console server serves that build at `/`, with `/next` as an alias. The `/v3/*` endpoints serve world data. The UI has Setup, Operate, System, and Factory. Operate contains the minimap and drive pad. System contains the speed ramp.

For the robot checkout and rollback procedure, use the [robot-day runbook](robot_day_runbook.md). The dated sections below document earlier versions of the console.

## Measured on the Thor (2026-11-30, cores 11-13 at load ~26)

| what | cost |
|---|---|
| a process with `gdk_init()` only | 0.4 % of a core |
| + `Robot()` (DDS subscriptions) | +6-7 % -- the floor of any GDK reader, paid while it exists |
| + `TF()` | +5-6 % (only needed for odometry) |
| + `Camera([head color, head depth, both wrists])` | +2 % |
| each call (`get_joint_states`, `get_end_state`, `get_whole_body_status`, `get_latest_image`, `.tobytes()`) | 0.00-0.03 ms |
| poll loop: joints 20 Hz + head 15 fps + wrists 5 fps | +2 % |
| ssh tunnel at 5 MB/s | 1.5 % (chacha20), 0.9 % (aes128-gcm) |

Frames arrive already compressed: head color JPEG 640x400 ~72 KB, wrist JPEG 1280x1056 350-450 KB,
head depth raw Z16 640x400 512 KB. The head JPEG is ~300 ms old when read (depth ~30 ms).

## Shape

```
Thor                                                     Mac (browser)
 feed.py (system python + GDK) --stdout pipe--> server.py --/ws  (gate, heartbeat, status 1 Hz)
   opens Robot / Camera / TF only when wanted      |       --/feed (robot state, JPEG + depth bytes)
   sends bytes as the GDK gives them               |         decode JPEG, colour depth, FK, three.js
 <--stdin: what the pages want (cams, fps, hz)-----+
```

- `feed.py` runs only while a page is connected (started on the first client, stopped 15 s after
  the last), exits when its pipe closes (console gone), and never touches the motion gate.
- Pages say what they can see (`want`: cameras + fps, depth, state Hz, odometry). Hidden tab,
  collapsed or hidden pane -> nothing is read for it. The console merges the wants of all pages.
- Slow link: a frame is dropped for a client whose socket already has >1 MB queued (latest wins).

## Stage 1 -- robot feed + status (no motion)
- `feed.py`: `Robot()` while running; joints + grippers at 2 Hz (30 Hz when the 3D pane is
  visible); health (motion control / arm / joint errors, arm e-stops) at 2 Hz; power (battery
  SoC, voltage, charger plug, pedal) every 2 s.
- Console: spawns / restarts it (backoff), forwards a robot summary in the 1 Hz health message.
  Status pill + System cards: Robot (errors / e-stop), Battery (SoC, charging / plugged), feed
  state. Fix: LLM address from the server (not hard-coded :18080); Setup word counts per role.
- `feed.py --fake` (no GDK) for the Mac: moving joints + snapshot JPEGs, used by tests and dev.
- Test: values match `probe.py`; killing the feed shows "robot data lost" and changes nothing on
  the gate; CPU of feed + console with one page open; page closed -> feed gone after 15 s.

## Stage 2 -- cameras
- Head color + both wrists as the GDK's own JPEGs, sent only while the Cameras pane is visible:
  Low 10/2, Std 15/5 (default), High 30/10 fps head/wrists; wrists off when their tiles are hidden.
- Depth toggle: Z16 halved to 320x200 on the Thor (a strided copy, no maths), coloured on the Mac.
  Shown instead of the colour view (depth and colour aren't registered yet).
- Each tile: fps and age (camera stamp -> on screen, robot clock). Click a wrist to swap it in.
- Test: fps and age per quality; feed + console + sshd CPU at each quality; 100 Hz loop warning
  counters during `home.py go` with all feeds open; hidden tab / collapsed pane stops reads.

## Stage 3 -- 3D robot view
- `scripts/console_model.py` (Mac, once): bakes the twin URDF + official meshes into
  `static/g2_model.{json,bin}` (link tree, joints, mimic, decimated quantised meshes).
- Browser: three.js (vendored, pinned) + our own URDF FK, posed from the 30 Hz joints with
  smoothing, render on demand; base trail from odometry (TF opened only while the pane is
  visible); during RESET a ghost of the start pose it is driving to.
- Assets cached by the browser (immutable, versioned): sent over the tunnel once.
- Test: FK vs the robot's TF snapshot (`data/robot/g2_2026-11-28/pose_tf.json`) to < 1 mm;
  pose follows the arm live; no Thor cost beyond the 30 Hz state.

## Stages 1-3 built (2026-11-30)

`feed.py` (GDK side), `feedlink.py` (console side), `/feed` socket, Cameras and 3D Sim panes,
`scripts/console_model.py` + `static/` (three.js 0.160 pinned, model g2_model-<hash>, .gz copies
served as is). On the robot through the tunnel, one page, measured by `/proc` (feed) and
`getrusage` (console), 15 s per row:

| page shows | feed | console | delivered |
|---|---|---|---|
| status only (Setup / System, or panes hidden) | 7.0 % | 3.0 % | health 2 Hz, power 0.5 Hz |
| 3D Sim | 8.1 % | 3.7 % | joints 30 Hz |
| 3D Sim + Cameras Std | 9.6 % | 4.3 % | head 15 fps, wrists 5 fps, 4.9 MB/s, 40-68 ms camera stamp -> laptop |
| 3D Sim + Cameras High | 9.9 % | 4.8 % | head 20 fps (asked 30), wrists 10 fps, 9.1 MB/s, 34-47 ms |
| 3D Sim + Odometry | 12.3 % | 3.8 % | + odometry 10 Hz |

Found on the way:
- The GDK prints "Init glog..." to stdout: the feed keeps a private copy of fd 1 for its messages
  and points fd 1 at stderr (-> `$ROPLAY_DATA/feed/feed.err`). The console drops a stream that
  doesn't parse instead of waiting for a 1 GB "message".
- **A dropped `TF()` keeps costing ~4 %** (the GDK doesn't release it). Odometry is off by default
  (3D pane toggle); 10 s after it is turned off the feed asks for a fresh process (~2 s gap).
- Battery packs are `ChassisPowerState.battery_states` (a GDK vector).
- The console's own idle cost: no thread hand-off for the 10 Hz gate poll, 2 Hz with no page,
  LLM / GPU / CPU polled only while a page is open, `nvidia-smi` every 10 s instead of 5.
- FK of the baked model vs the robot's TF snapshot: 55 links, worst 1e-12 m (`tests/test_console_model.py`).

Not yet checked (needs someone at the e-stop): the 3D pose following a real arm move, the RESET
ghost during a real RESET, and the 100 Hz loop's warning counters during `home.py go` with all
camera feeds open.

After stages 1-3 (2026-11-30): pane focus / collapse buttons removed (layouts still use those
states); the head view can show head stereo L / R too (`kHeadStereoLeft/Right`, 1920x1536 JPEG
~520 KB, own `Camera` object opened only while shown: +0.6 % feed, +0.7 % console at 10 fps,
5 MB/s). The other GDK camera types (fisheyes, wrist depth, upper/lower hand cams) publish
nothing on this robot. The 3D model's body meshes are no longer decimated (they are coarse
already; decimating tore the base) and sharp edges get split normals: 125k faces, 0.95 MB gz,
once per browser.

## Stage 4 -- Setup

Settings the operator changes between sessions, kept on the robot in `$ROPLAY_DATA/console.json`
(start pose, brain, volume) and `$ROPLAY_DATA/words.json` (word list edits). They apply at the
next Go live (or the next START / RESET for the start pose); none of them can move the robot.
Setup tabs:
- **Preflight** (first): one list, worst first, each row with what to do. Link, robot data,
  robot errors, arm e-stops, pedal, battery, start pose saved, **arms at the start pose**
  (computed on the laptop from the 2 Hz joint states vs the pose, same 0.03 rad as `home.py`),
  LLM for the chosen brain, TTS, voice loop, GPU temperature, disk free on `$ROPLAY_DATA`.
  Robot cost: the 2 Hz state the feed already sends (asked for only while Preflight or Start pose
  is shown) and one `statvfs` a second.
- **Start pose**: the saved poses (name, when, worst joint off from now -- on the laptop); pick
  the active one (refused while RESET / START is checking); save the arms' pose now under a name
  (`home.py save`, a one-shot GDK process ~3 s); delete one that isn't active.
- **LLM**: brain for the next Go live: local Qwen3-4B (:18080, Go live starts it), Edge-LLM
  (:18090, started by hand with `edgellm_llm.sh`), or Echo (no LLM). Each shows up / model /
  ms; the chosen one is polled each second while a page is open, the others every 10 s.
  `live.sh` starts llama.cpp only when the loop uses it.
- **Voice & audio**: speaker volume (`--volume`), voice model size (as before).
- **Personas**: boost words become editable: add a word, remove one (x). Edits are per role (the
  menu is the role's), stored in `words.json`, applied by `Vocab.for_session` at Go live.
- Test: each setting survives a console restart; Go live uses the chosen brain / volume / words
  (the loop's command line and its vocab line); pose save / pick / delete on the robot; preflight
  turns "arms at start pose" red when an arm is moved off it by hand (needs someone at the robot).

### Stage 4 built (2026-11-30)
Settings / poses / word edits as planned (`Console.setup_cmd`, `Vocab.for_session(edits=)`,
`load_edits` / `edit_words` in `roplay/voice/vocab.py`; `live.sh` starts llama.cpp only for the
local brain). On the robot: Preflight all green (arms at 'default', worst 0 mrad), LLM tab sees
local up / Edge-LLM not running. Setup open: feed 7.3 %, console 2.9 % -- the same as no page
wanting anything (the 2 Hz joints are free next to `Robot()`'s floor).
Not yet checked on the robot: saving / deleting a pose from the page (`home.py save` itself is
the same as by hand), a Go live with Edge-LLM, echo or another volume (unit tests check the
command line Go live builds), word edits reaching the loop's `vocab` line.

## Stage 5 -- Navigation view (no motion)

- Feed: `Lidar()` opened only while the Navigation pane is visible (~1 % of a core while it
  exists; a read is 0.003 ms). A sweep is ~20k points x 22 B (440 KB); the robot sends every
  n-th point's x y z (12 B), a strided copy: Low 2 Hz 1/4, Std 5 Hz 1/2, High 10 Hz all
  (frames cam 6/7, enc 2). The console merges pages' rates (max) and strides (min).
- Laptop: places the points in `base_link` with this unit's factory LiDAR mounts (baked into the
  model file from `data/robot/g2_2026-11-28/sensor_extrinsics.json`, floor at z -0.03 m from
  both), keeps 0.08-1.9 m high, drops the chassis footprint (from the base_link mesh) and the
  robot's own arms / torso / head (each posed link's box from the 3D model, +5 cm; the pane asks
  for 5 Hz joints for this). Top-down canvas, robot centred, 3 / 6 / 12 m, coloured by height;
  nearest obstacle ahead / behind / left / right of the footprint.
- Stations: odometry poses saved from the pane (`$ROPLAY_DATA/stations.json`, with the boot id:
  odometry starts from zero at each boot, so older ones show as stale). Drawn with heading and
  distance while Odometry is on. Not a map: until map localisation they are a sketch.
- Layout "Nav" (Shift+5): Cameras, 3D Sim, Navigation.

### Stage 5 built (2026-11-30)
On the robot through the tunnel, one page:

| page shows | feed | console | delivered |
|---|---|---|---|
| Nav Low | 8.1 % | 3.4 % | 2 Hz x2, 0.24 MB/s |
| Nav Std | 8.3 % | 3.3 % | 5 Hz x2, 1.2 MB/s, sweep stamp -> laptop ~150 ms |
| Nav High | 8.2 % | 3.6 % | 10 Hz x2, 4.8 MB/s |
| Nav Std + Odometry | 14.3 % | 4.1 % | + odometry 10 Hz (TF) |

Live: table 0.08 m ahead, a person 0.08 m to the left, 0.85 m right, 2 m behind (all seen in
the head camera too); ~50 points a sweep fall on the robot's own body and are dropped.
Also fixed: the laptop's estimate of the robot clock took the latest gate message, so a busy
page read camera ages as negative (-147 ms); it now takes the best of the last 30 s.
Not checked: stations while the base moves (needs stage 6 or pushing the robot), the self
filter with the arms out wide.

## Stage 6 -- driving the base (moves the robot)

- `runtime/g2/drive.py check | move DX DY [DYAW] | to X Y YAW` (like `home.py`: last line
  `RESULT {json}`): the vendor `Pnc.relative_move`, translation then turn, each a task. Limits
  0.5 m / 90 deg a step, 2 m to a station. Refuses: charger plugged in, robot errors, no odometry,
  a base task already running. Gate every 50 ms: PAUSE cancels the task and RESUME drives what is
  left (odometry, never further than asked); STOP / dead-man / robot error cancel for good.
  "collision wait time exceeded" -> "base blocked", never retried. Reports what odometry moved.
- Console `drive {dx, dy, dyaw} | {station}`: only from START with nothing running; opens the
  gate for the move (so Space = PAUSE, the dead-man and STOP act on it) and back to START after;
  a robot error or a drive.py failure it can't read leaves it STOPPED.
- Navigation pane: step 5 / 10 / 25 cm, ahead / back / sideways / turn 15 deg, and "go" on a
  station, each a 1 s hold. Refused on the laptop when its LiDAR view isn't fresh (no driving
  blind) or the side it moves to has less than step + 15 cm clear (turns: 20 cm all round).
- No docking API in the GDK (no charger / dock calls): "docking" here is driving to a station.
- Test (someone at the e-stop, charger unplugged, ~1 m clear): 10 cm back; 10 cm back with a
  PAUSE mid-way then RESUME; turn 15 deg and back; save a station, step away, go back to it;
  STOP mid-move. Each: odometry vs asked, what the vendor log says.

### Stage 6 tried on the robot (2026-11-30, operator at the e-stop, from the page)
| asked | got (odometry) | notes |
|---|---|---|
| 10 cm back x3 (against the table, arms over it) | 0 | the base's own check: "collision detected" at once, 5 s, 350004; reported "base blocked", back to READY |
| 10 cm back (iPad task still running) | -- | refused by drive.py: "the base is already running a task" |
| 10 cm back / ahead (after a new map on the iPad, pulled clear of the table) | 16.1 / 14.3 / 15.0 / 16.1 cm | straight (<= 0.1 cm sideways); overshoot +4-6 cm as on 11-28 |
| 10 cm back, PAUSE, RESUME | 10.9 cm | cancelled at once, the rest sent from odometry |
| 10 cm back, PAUSE/RESUME twice | 8.4 cm | a "collision detected / resolved" flicker in between |
| turn -15 / +15 / -15 deg | -13.3 / +17.0 / -14.3 deg | in place (<= 0.2 cm drift); first relative_move turn on this robot |
| 25 cm back | 29.1 cm | three detect/resolve flickers on the way |
| to station 'base' (~0.2 m, then a turn) | 0 | the base's check blocked it ("collision wait time exceeded"); the operator found an ethernet cable lying by the base |

- The map made on the iPad: the nav log stopped failing "base_link to map" lookups; moves ran
  from there on. With the robot against the table its own check still refuses (arms over it).
- Paused moves end closer (the short resend overshoots less): next, drive ~70 % of a step then
  the measured rest as a second short move.
- Hold -> wheels ~3.5 s (drive.py starts the GDK each time); a resident driver would cost ~13 %.
- Page fixes from the test: the Navigation pane had no flex share (it resized the Cameras pane
  with its own text); "go" on the tiny chip lost its hold on re-render and hid why it was
  blocked: a station is now selected by click and driven from a hold button in the drive bar,
  with the reason shown.
- Not tested: STOP / e-stop mid-move (STOP takes the same cancel path as PAUSE, without the resume).

## Layout pass (2026-11-30)
- The pane bar and the banner row are gone. The gate's reason now sits in the state pill; hover it for the instructions.
- The panes fill the screen in columns:
  - drag a title onto another pane's edge to move it;
  - drag a gap to resize, double-click a gap to even them out;
  - the Panes menu or keys 1-4 show and hide panes, and 0 resets the layout;
  - the layout is kept per browser.
- Labels that change no longer change button widths: the top buttons, the pills, the session tag and the drive "go".
- System's 10 cards are 5 per row.

## Stage 7 -- Setup (2026-11-30)
- **Session bar** under every Setup tab:
  - persona;
  - role;
  - brain (with the model that runs);
  - voice (model, volume, end of turn);
  - the worst preflight item;
  - Go live.
- **Personas: a character select.**
  - Cards: built-in voices plus configs/voices.yaml plus profile-only personas (slacker) plus the operator's copies.
  - Stars count what a persona has: a profile, a locked voice, a prompt.
  - The detail panel holds:
    - the greeting;
    - stat bars from the behaviour profile;
    - Preview voice (run.py say on the robot's speaker; refused while a voice loop runs);
    - Edit (name, prompt, voice text);
    - Duplicate, and Delete copy / Revert edits;
    - the role's boost words.
  - Edits and copies live in $ROPLAY_DATA/persona_edits.json, so a deploy never overwrites them. At Go live they become voices_live.yaml (run.py --voices) and persona_prompts/<id>.txt (run.py --persona-prompt, new).
  - A locked voice (configs/voices/refs) ignores its description: the page says so.
- **Preflight** has a fix button on fixable rows:
  - hold RESET;
  - open the Start pose tab;
  - start the brain's server.
- **Start pose** puts the 3D view in the tab: the saved pose is the ghost, the arms now are solid. It lists the 5 joints furthest off.
- **LLM:**
  - pick a model per server (GGUFs; Edge-LLM folders, paired with an EAGLE draft when one is there);
  - Start/Restart/Stop, run detached ($ROPLAY_DATA/llm_job.log);
  - a test prompt with the persona's and role's system prompt (0.9 s for a Qwen3-4B reply).
- **Voice & audio:**
  - speaker test;
  - voice model preview;
  - end of turn (Smart Turn / silence, run.py --endpoint);
  - mic level while a session is live.
  - Barge-in sensitivity is on the voice board (front_board.py) and isn't exposed yet.
- **configs/roles/default.yaml:** the blank role (no menu, rules or word lists; core words stay on), as a template.

## Later
Docking to the charger (needs a vendor API or our own approach). Optional: the same feed from the MuJoCo twin.

## Layout fixes (2026-12-01, current page)

Seen at a 1280x720 laptop window (headless Chrome, `--fake-feed` and no-feed): the top bar ran
past the edge (System tab, `?` cut off), **Go live fell off the Setup bar**, the Cameras pane's
buttons clipped, and the wrist views' name and fps tags overlapped. Fixed in `index.html` (CSS
only): laptop breakpoint at 1366 (shorter safety buttons, key hints only in the `?` sheet), Setup
bar chips shrink, wrist rate tags move to the bottom corner, a narrow Cameras pane drops its title
before its controls. Cameras and the 3D Sim did render with the fake feed and with the feed down
(overlay says why); the Thor's feed was running, so "no camera or twin view" on 12-01 was most likely
this overflow or a saved layout (Panes -> Reset layout, key 0), not the feed.

## Stage 4 -- rebuild + "what the robot thinks" (plan, not started)

Why rebuild: one 1.5k-line HTML file with hand-rolled docking, string-built DOM and per-pane
overlays. Every new view (scene, rehearsal, approve) costs more than the last, and empty panes
size by their content.

**Stack.** React + TypeScript, built with Vite on the Mac; the built bundle is committed under
`console/static/app-<hash>/` so the Thor serves files and never needs node (console rule).
- Layout: `react-resizable-panels` (sizes are fractions, held when a pane is empty; saved per
  laptop). Menus / popovers / dialogs: Radix primitives, styled with our tokens.
- 3-D: react-three-fiber on the vendored three 0.160 and the baked `g2_model`; one renderer
  shared by the live robot and the twin.
- Data: one store fed by `/ws` (gate, health) and `/feed` (state, frames). Same sockets and
  messages as today: server.py, feed.py and feedlink.py don't change in step 1.
- Look: keep `design-rules.md` (light, Inter + JetBrains Mono, size scale, safety colours). The
  safety bar and its keys behave exactly as now; the rebuild is not a redesign.

**New view: Plan (the robot's belief, before it moves).** One pane, three parts side by side:
1. *Seen*: the head frame the scene came from, table edge and items drawn on it (what
   `see_table.py` makes as `seen.png`, drawn on the laptop from the numbers instead).
2. *Scene*: the twin's table, bin and items (the scene YAML, e.g. `data/robot/a1/live10/scene.yaml`)
   in the 3-D view, with the live robot.
3. *Rehearsal*: the planned grip, arm path played back on a scrubber, contacts marked,
   pass / fail. Then **Approve** (press-and-hold, like START) runs that plan for real, and the live
   arm plays beside the ghost.

Needed from the robot side (owner: A4 / table job): `pick_place.py` writes per attempt a run
record: scene, chosen grip, joint trajectory (the rehearsal's, ~50 Hz), contacts, result, and the
safety receipt. Today it keeps only the log and the receipt. Approve needs a "wait for approval"
step before the real run; agree that with the table job before building it.

**Order.**
1. Shell: new app at `/v2` beside the old page (old stays at `/` until v2 does everything):
   safety bar, Cameras, 3D Sim, Conversation, Setup, System on the same sockets. Test: the 21
   `test_console_server.py` tests plus a headless-Chrome screenshot test at 1280x720 and 1440x900,
   with the feed up and down.
2. Plan pane read-only from saved run records (works on the Mac with `data/robot/a1/live*`).
3. Live: the robot sends the run record as it is made; Approve once the table job has the step.
4. Remove the old page.

### Stage 4 step 1 built (2026-12-01): `/v2` beside the classic page

- Source `console_app/` (React 18 + TypeScript, Vite 5, react-resizable-panels, Radix popover,
  zustand, three 0.160 bundled). `npm run build` writes `static/v2.html` + `static/v2-app-*.{js,css}`
  (+ `.gz`, served as is); old build files are removed, three.js and the model are left alone. The
  bundle is committed, so the Thor needs no node: sync the repo, restart the console, open `/v2`.
  Dev: `npm run dev` (port 5173) against a console on :8799, sockets proxied.
- Server: one new route, `/v2`. Same `/ws` and `/feed` messages; the server can't tell the pages apart.
- In v2: safety bar (slot table, 1 s holds, Space/R/E, page frame, LINK LOST: line-for-line port),
  status pill, Operate (Cameras, 3D Sim, Conversation; resizable, sizes kept per laptop, hidden
  panes read nothing on the robot), System (cards, logs), Setup (Preflight + Go live bar: persona,
  scenario, voice). Persona / role / pose / LLM / audio editors and Navigation: still the classic page
  (linked from v2's top bar and Setup).
- Checked on the Mac with the fake feed: tap PAUSE / hold RESUME / short START ignored / hold START
  sent once (refused: no pose) / STOPPED frame / LINK LOST within 1 s of the server dying.
  `scripts/console_ui_check.py`: headless Chrome at 1280x720 and 1440x900 (any size with --size), all
  three screens of /v2 and the classic page; fails on a top-bar control off screen, Go live off screen,
  a collapsed pane, a header button clipped by its pane, or a page error.
- Not yet run on the robot.

Same day, v2 reaches the classic page: Setup's Scenarios, Personas (settings editor, duplicate,
delete / revert, accent), Roles (boost words), Start pose (save, make start, delete, 3D ghost of the
pose vs the arms now), LLM (pick, model, start / stop, test prompt), Voice & audio (volume, speaker
test, voice model + preview, end of turn, mic); Operate's Navigation (key 4: LiDAR from above with the
robot's own arms filtered out, clearance, stations, the drive bar with the classic page's checks
re-run at the press). Checked with the fake feed (recorded sweeps): a persona edit saved and reset
through the server; `console_ui_check.py` now also visits every Setup tab and Operate with Navigation
(1024, 1280, 1440 wide: all pass). Next: one session on the robot through /v2, then make /v2 the
page at / and remove the classic page; then step 2 (Plan pane from saved run records).

### Stage 4 step 2, first half (2026-12-01): Plan pane, read-only

- Server: `/runs` (the table job's logs in `$ROPLAY_DATA/a4`, newest first) and `/runs/<name>` (the
  file as written). Nothing else is readable through it.
- v2, Operate key 5 (under Conversation): pick a run (newest by default; a new run shows up by
  itself); what it believed (table, bin, items with place and size), each pick's twin rehearsal
  (PASS / FAIL, what it touched), each turn (heard, interruptions, tool calls with status and
  result, what it said), the safety receipt. "Scene in 3D" draws the believed table, bin and items
  in the 3D Sim around the live robot. Checked with A4's real run of 12-02 11:48.
- Still needs A4: the planned arm path per attempt (to play back and ghost), the camera frame the
  scene came from, and a wait-for-approval step before the real run (the Approve button).
- Also: v2's safety and driving rules are pure functions (`console_app/src/rules.ts`) with Vitest
  tests, run from pytest (`tests/test_console_app.py`).

### v2 is the console (2026-12-02)
After the 12-02 live sessions on /v2 (Go live, a tool-brain session, Plan pane on A4's run), `/` serves
v2 (`static/v2.html`); `/v2` stays as an alias for old links. The classic single-file page
(`index.html`) is deleted, with its "Classic" link in the top bar. v2 keeps the classic page's
localStorage keys, so operators' picks carry over. `scripts/console_ui_check.py` checks `/` only.

## Robot-day additions (2026-12-06): look timing, speed pill, Ramp screen

None of these can move the robot. They read logs and config. The only thing they write is the operator's
ramp notes. What arms the dead-man, the motion gate, `real_g2` and the safety keys are unchanged. The Ramp
screen has no socket and sends no command (a test checks its imports and fetches).

**Look timing.** Each look's time, stage by stage: capture, scene, segment, find, fit (the eyes), then
plan and rehearse (the twin rehearsal after it).
- *Eyes.* The stages come from what the eyes already write: result.json `stages`, or look.json
  `timings` for looks before 12-05's timing commit. `eyes/timing.look_times` groups them:
  - capture: `capture`;
  - scene: `frames`, `scene_*`, `side_looks`;
  - segment: `seg_load`, `objects_encode`, `objects_masks`;
  - find: `vlm_check`, `find`, `vlm_physics`;
  - fit: other `objects_*`, `tabletop_*`, `fail_safe`;
  - write: `write_*`;
  - other: the rest of the wall time.
- *Rehearsal.* It had no timing, so two things were added, both observation only:
  - `rehearse()` writes `timing` ({wall_s, plan_s, plan_n, rehearse_s}). plan is the grip planner's
    `gp.plan` calls, timed through an instance wrapper. `rehearse_grips` adds the tries up. A pick_place
    run's a1 log carries it as `rehearsal.timing`.
  - `RehearsedSkills.rehearse_pick` puts the split in the session's `rehearsals[].timing`.
- *Log lines.* The voice loop logs two new lines, so the session log has the timing:
  - `[voice] eyes    stages capture=… total=… look=<stamp>` (`eyes_look.log_stages`, after every
    look: one-shot, warm worker and twin);
  - `[voice] arm     rehearsal <item> PASS|FAIL plan=… rehearse=… total=… tries=n`.

  `voicelog` parses them into `look_times` and `rehearse_times` events.
- *Where it shows:*
  - Conversation: a "timing" row per look, with the rehearsal joined onto it (chat and trace modes);
  - Cameras → Eyes: under the image, for the selected look (`/looks` and `/looks/<stamp>` now carry
    `times`; each a1 run carries `timing`);
  - Replay's pick view: the "The look" section.

  The 12-05 looks show scene / segment / fit and "other" (no capture or find split then).

**Speed pill** (top bar, beside the health pill). It shows the active joint-speed cap. It is read only
while a page is open: `ramp.Speed.status` runs in the 1 Hz health message as `speed`.
- Today the cap comes from the profile: `control.max_joint_vel_rad_s` (0.3). The hover adds:
  - the plans' share of it: `vel_margin` x `speed_scale`, with the `ROPLAY_*` env, as
    `roplay/motion/timing.py` reads them;
  - accel;
  - the last real run's receipt: top speed, cap, tube max, clipped ticks, stops (from the a1 and a4 logs).
- **Contract for the near / clear two-cap mode** (being built on another branch). Write
  `$ROPLAY_DATA/speed_status.json` as
  `{"mode": "near"|"clear", "cap_rad_s": <active cap>, "person": {"state": "near"|"clear"|"unknown", ...} | "<state>", "t": <epoch s of the last update>}`.
  With that file, the pill shows:
  - the mode's cap (source "speed status");
  - the mode and the person watch's state;
  - the age of `t`, counting live in the page.

  It turns amber when the update is older than 2 s, or when the person is near and the mode says clear.
  Without the file it shows the profile's cap.

**Ramp screen** (top-bar tab "Ramp", key D; in replay a "Runs / Ramp" switch). It is the runbook's ramp,
one row per step. Each row shows what the logs say, the operator's result, and the tables behind both.
It covers one robot day (picker; default: the newest day with any log). `GET /ramp?day=` serves it.
- **Deploy check:** the console's own checkout (git HEAD, uncommitted edits under roplay/ configs/
  scripts/) and a twin model built for it (`data/twin/g2/mj*/g2.xml.source`). In replay it is
  "no log": the copy has no checkout.
- **Speed 0.30 / 0.50 / 0.75 / 1.00 rad/s: braking + lag** (robot 1's ramp, `docs/robot_day_runbook.md` section M;
  12-08: was 0.3 / 0.4 / 0.5 from `demo1_cap_sweep.md`; robot 2's 1.5 / 2.0 and other caps the logs show are added).
  - Braking: `a1/stop_test_*.json`, where every stop must halt under its `limit_ms`. A stop test names
    no cap, so it counts at 0.3 (stop_test.py asserts ≤ 0.3 rad/s) unless it writes
    `speed_cap_rad_s`.
  - Lag: the real runs' receipts at that cap (a1 `real.safety`, a4 `safety_now`): tube max, clipped
    ticks, violations, stops. A run over 50 mrad (half the tube) shows "check".
- **Drop-check frames:** the a4 sessions' `out.drops`: where the check says the item went, and whether
  both frames were saved (`a4/drops/*.npz`).
- **Grip tries:** `a3/grips.jsonl`, source robot: held / slipped / missed.
- **Notes:** per step, pass / fail / skip / "from logs" plus a line of text, through `POST /ramp/note`
  (origin-checked) into `$ROPLAY_DATA/ramp_notes.json`, with earlier notes kept as history. The
  operator's verdict shows over the logs' verdict. In replay, notes are read-only (403).

**Checked (Mac, no robot).**
- `tests/test_console_ramp.py`: 15 tests. Grouping; old and new looks; both log lines round-trip
  through `voicelog`; the plan timer leaves answers unchanged; the speed status file, its staleness
  and the env scale; every ramp step on a synthetic day; notes and history; the server routes, with
  the motion gate unchanged; replay notes refused; the Ramp page's imports and fetches.
- Vitest: `timing`, `speed` and `ramp` tests.
- `scripts/console_ui_check.py` now also visits Ramp. It counts console.error and failed requests as
  page errors. With `--replay <dir>` it opens the replay server's Runs view (first pick opened) and
  Ramp (every step opened). Run at 1024 / 1280 / 1440 against the fake feed and against the 12-05
  replay.

**Not yet checked (needs the robot).**
- The two timing log lines from a live session on the Thor: a warm-worker look's `stages`, and the
  real rehearsal's plan / rehearse split under the Thor's pinned cores.
- The speed pill with the real near / clear status file, once that branch lands (field names per the
  contract above; adjust `ramp.Speed.status` if they differ).
- The Ramp's deploy row from `~/roplay_git` on the Thor (git is run at most every 30 s while the page
  polls).
- Braking and lag rows filling up across a real 0.3 → 0.4 → 0.5 ramp. stop_test.py should write the
  cap it ran under once caps above 0.3 exist.
- Drop rows from a real session with the bin in view.

## One console (2026-12-09)

There is one console page, the merged app (`console_app/`, built with `npm run build` into `static/next.html` +
`next-*`), served at `/` (and `/next` for old links). Removed on the user's review (12-08): the v2 and v3 pages,
their bundles, entry files and build configs; the replay server (`server.py --replay`, `replay.py`) with its Replay
and Details pages; the Runs page; the plan column of Operate. Operate is now the 3D world with the items, the arm
and the safety read-outs drawn inside it (key `I` folds them), the conversation beside it, the pipeline strip above
and the camera strip below. Pages: Operate, Setup, Navigation, System, Ramp (the speed-ramp checklist: stop / brake
/ lag results per speed step, from the logs). The safety link is unchanged (`console_app/src/link.ts`: the Worker's
100 ms `hb` on `/ws`, the dead-man; `safety.ts`; `components/TopBar.tsx`). **The Thor gets this with the next deploy
+ console restart, and there is no old page to go back to short of a git checkout**: the first robot-day check is
the dead-man from the page at `/` (close the page -> STOP latches), `robot_day_checklist.md` 2.1.
The `/v3/*` data routes keep their name. See [current local setup](#current-local-setup) for the latest layout and commands.

## The simplified console (branch console-simple, 2026-12-09)

Three pages, in this order: **Setup | Operate | System** (`console_app/src/App.tsx`, the `PAGES` list: a row adds a tab).

- **Operate.** The pipeline strip; the 3D world; the conversation with the **drive pad** under it; the camera strip
  (head, left wrist, right wrist). In the world: one **Layers** menu (layers, point colours, camera) in place of the
  22-button toolbar -- the stage pills are the view control (`world3d.STAGE_VIEW`), a double click goes back to the
  table view; the **read-outs** as one line (item chips, speed / cap, tube / radius, refused), `I` or a click opens
  the gauges, hand and safety history; **one badge**, only when the picture may mislead (no live data, the head moved
  since the look, an aged look on show: `worldBadge` in `world/live.ts`); the **minimap** in the corner (both LiDARs
  from above, 3 m), `M` or a click opens the map (range, clearance, the drive step, odometry, stations, go to station).
- **Driving** is the Navigation pane's, moved: the same checks (`lib/rules.ts` through `lib/nav.ts`), the same 1 s
  hold that a release anywhere cancels (`lib/drive.ts`, `ui/HoldBtn.tsx`), the same commands (`lib/drivelogic.ts`).
  New for the operator: the pad is on Operate all the time, so the LiDARs are read (5 Hz, every 2nd point: the
  Navigation pane's Std) whenever Operate is open, not only on a Navigation page; the step (5 / 10 / 25 cm) and the
  stations are in the map; there is no LiDAR Low / Std / High choice.
- **System.** Health cards; under them the logs beside the **speed ramp** checklist (the Ramp page, as a pane).
- **Setup.** Scenario, Persona, Preflight; Start pose, LLM and Voice & audio under **Advanced** (a bar chip that
  leads to one of them opens it). Same settings, same commands, same Start session bar.
- **Top bar.** The three safety buttons (untouched); one **status pill** (the gate's state, its reason or the worst
  health issue, a count; `H` or a click: every status row); the speed pill; the tabs; the key sheet.
- **Code.** `src/lib/` (state, sockets, rules and other plain logic, each with its test), `src/ui/` (shared
  components and hooks: top bar, hold button, key sheet, pane, seg, stage bar), `src/world/` (the 3D world and what
  is drawn over it), `src/pages/{operate,setup,system}/` (a page = a small module composed from those), `App.tsx`.
  `lib/link.ts` and `lib/safety.ts` are the files they were (moved, not edited). Three stylesheets with a test that
  keeps them off each other's classes (`tests/test_console_css.py`).
- Checked on the Mac with fake robot data (`scripts/console_fake.sh`, port 8801): `scripts/console_ui_check.py`
  (three pages, the overlays open, nothing over the world outside it or over another read-out).
  Not checked on a robot: the dead-man from this page, and a real drive from the pad.
