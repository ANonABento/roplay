# Console redesign: inventory, journeys, references, plan and questions (12-13)

This is a planning document; no code was changed. The console is the web UI for operating the G2. Today it lives in
`console_app/` (React) and `roplay/runtime/g2/console/` (aiohttp on the Thor). This plan is the "proper overhaul" in
`docs/roadmap.md:901-920` (user 12-12) and the old A5 console item (`docs/roadmap.md:763-786`). Section (j) holds the
questions for the user interview.

## (a) tl;dr

1. The console already has most of the data it needs. It hides that data in three ways:
   - Refusals go into a log the operator isn't looking at. `server.py:1917` `refuse()` sends a `log` line to the one socket that asked, and the page shows it only in System → Logs or Operate → Full trace. Elsewhere, `skill_play` and `skill_clear` results land in the store and nothing reads them (`store.ts:46-48`).
   - Vendor faults sit in a popover row, and only while a page is open. `feed.py:145-163` runs only while a page wants data, and `TopBar.tsx:48` puts the gate's reason in front of any health issue.
   - Two settings the robot runs with have no control: `speed` and `ready_plans` (`server.py:127-129`, `806`; no `key: 'speed'` in `console_app/src`).
2. The plan is to evolve the stack, not rewrite it. Keep React, Vite, zustand, three.js, Radix and the safety link (`link.ts`, `safety.ts`, `rules.ts`, unchanged). Add one server-side **event spine**: typed `refusal`, `fault`, `command`, `owner` and `state` events, sent to every page and kept on disk. Build three things on it: an always-visible **safety and state bar**, toasts that say the reason and the fix, and an Activity drawer.
3. The new layout has one primary action per robot state, shown beside STOP; a Cmd-K command palette; and seven places instead of four tabs:
   - **Live**
   - **Session** (setup that ends in Start)
   - **Skills** (gestures to robot, one path)
   - **Places** (navigation)
   - **Runs** (review on one shared time cursor)
   - **Factory**
   - **Robot** (health, faults, every setting the robot runs with)
4. Vendor faults follow ISA-18.2 alarm states: active, acknowledged, cleared-but-unseen. A guided **Clear fault** runs `clear_hal_error`, then `clear_motion_control_error`, with interlocks enforced on the server.
5. **Skill sets** replace the removed clearance (user ask 12-13; see f8). A scenario allowlist ∩ a persona style list becomes the brain's tool and gesture enum, enforced on the server, and is picked in a Session drawer with a sim preview. There are 13 shippable milestones (M0-M11 plus M6b), each tested on the fake console (`server.py --fake-feed`, on a free port, never 8811), plus 50 questions for the user in (j).

---

## (b) Inventory

The legend for the "Moves the robot" column:
- **Y**: it sends motion.
- **G**: it opens or closes the motion gate.
- **N**: read-only, or a setting that applies later.

### b1. Pages and panels today

The pages are listed in `console_app/src/App.tsx:18-27`.

| Page / panel | Source | What it does | Who / when | How often | Moves the robot |
|---|---|---|---|---|---|
| **Top bar**: 3 safety buttons A/B/C (Space / R / E) | `ui/TopBar.tsx:13-29`, `lib/safety.ts:1-13,24-43`, `lib/rules.ts` | PAUSE (tap); GO / START / RESUME (1 s hold); RESET (hold); END SESSION (hold); STOP while starting | Operator, every session | Constant | **G**, and RESET is **Y** (drives the arms home) |
| Top bar: status pill and popover (H) | `TopBar.tsx:42-71`, `lib/status.ts:12-46` | Gate state with its reason. Worst health row as a sub-line, but only when the gate has no reason (`TopBar.tsx:48`). The popover lists every row and links to System | Operator | Constant | N |
| Top bar: speed pill | `TopBar.tsx:75-84`, `lib/speed.ts`, `ramp.py` Speed.status | The joint cap in force, read from the arm process. Read-only | Operator, robot day | Glance | N |
| Top bar: session tag | `TopBar.tsx:86-99` | Persona, plus starting / ready / paused / ending | Operator | Glance | N |
| Page frame tint | `TopBar.tsx:32-38` | Amber when paused; red when stopped or the link is lost | Everyone | Ambient | N |
| Key sheet (?) | `ui/KeySheet.tsx`, `App.tsx:29-33` | Lists the shortcuts | New operator | Rare | N |
| **Setup → Scenario** | `pages/setup/Scenarios.tsx` | Picks a scenario. Its job, boost words (editable) and scripted tests | Setup | Per session | N |
| Setup → Persona | `pages/setup/Personas.tsx` | Roster; edit, duplicate or remove a persona; voice preview on the speaker | Setup, demo prep | Weekly | N (speaker) |
| Setup → Preflight | `pages/setup/Preflight.tsx`, `status.ts:74-93`, `FIX` `status.ts:95-101` | Rows with a fix text. One button per fixable row (RESET hold, start LLM) | Setup | Per session | RESET **Y** |
| Setup → Advanced → Start pose | `pages/setup/Pose.tsx` | Save, delete or pick a start pose. A ghost of the pose over the live arms | Setup | Rare | N (reads the joints) |
| Setup → Advanced → LLM | `pages/setup/Llm.tsx` | Pick the brain or model; start or stop llama.cpp / Edge-LLM; a test prompt | Setup, debugging | Rare | N |
| Setup → Advanced → Voice & audio | `pages/setup/Audio.tsx` | Volume, TTS model, end-of-turn mode, speaker test | Setup | Rare | N |
| Setup → GoBar (Start session bar) | `pages/setup/GoBar.tsx:19-78` | Persona, scenario, **Arm twin/REAL**, brain, voice and preflight chips; Start session (G); start steps; GO hold | Operator | Per session | **G** (GO opens the gate) |
| **Operate → pipeline strip** | `world/StageStrip.tsx` | Stages capture → segment → 3D → fit → twin → rehearse → replay, each with a time. Clicking a stage sets the view. **LOOK NOW** (`StageStrip.tsx:43-50`) | Operator, debugging | Per pick | N (the head stays still, no sweep) |
| Operate → 3-D world | `world/WorldPane.tsx`, `world3d.ts`, `lib/robot3d.ts` | Live robot, depth cloud, look shapes, twin, ghost, grips, LiDAR, places. Layers menu; one badge | Operator, debugging | Constant | N |
| Operate → HUD read-outs (I) | `world/Hud.tsx:31-44,127-134` | Item chips, speed against the cap, tube, **N refused**; it opens to gauges, the hand and safety so far | Operator | Constant | N |
| Operate → minimap and map (M) | `pages/operate/Minimap.tsx`, `lib/nav.ts` | LiDAR from above, stations (odometry), save a station, **go to station** (hold) | Operator | Rare (navigation was parked) | **Y** |
| Operate → drive pad | `pages/operate/DrivePad.tsx`, `ui/HoldBtn.tsx`, `lib/drive.ts`, `drivelogic.ts` | Six hold-to-step buttons (5 / 10 / 25 cm) | Operator | Rare | **Y** |
| Operate → conversation (T) | `pages/operate/Conversation.tsx:50-91`, `lib/conv.ts` | Chat / Full trace / Sight. Tool rows, timings, reply audio | Operator, debugging | Constant | N |
| Operate → Sight list | `pages/operate/Sight.tsx`, `lib/sight.ts` | Each glance: its frames, answer and time; the skipped ones with the reason | Debugging | Rare | N |
| Operate → camera strip (C) | `world/CamStrip.tsx`, `lib/feed.ts` | Head (with the look projected live), left wrist, right wrist | Operator | Constant | N |
| **System → health cards** | `pages/system/System.tsx:9-46` | 10 cards with 60 s sparklines | Debugging | Rare | N |
| System → logs (F / L / X) | `System.tsx:48-84` | The console and voice log; level filter, follow, export. **Every refusal ends up here** | Debugging | Rare | N |
| System → Ramp | `pages/system/Ramp.tsx`, `lib/ramp.ts`, `ramp.py` | Robot-day speed-ramp checklist and the operator's notes | Robot day | Rare | N |
| **Factory → Jobs** | `pages/factory/Jobs.tsx`, `Cards.tsx`, `Blocks.tsx` | Skill-factory jobs stage by stage; work in progress (drafts, packages, video verbs). Read-only | Factory work | Daily (dev) | N |
| Factory → Library → Skills | `pages/factory/bench/Skills.tsx`, `Panels.tsx` | Skill list; 3-D tape or twin run; Space / Speed / Params boxes; obstacles; **Play on robot** (checks, a "space is clear" tick, play); ClearBox (still drawn, `Panels.tsx:181-198`, though the clear step was removed in `48c998b`) | Gestures, demo prep | Per gesture | **Y** (`skill_play`) |
| Factory → Library → Objects | `pages/factory/objects/Objects.tsx` | Each object at real size, with mass, friction and grip notes | Factory | Rare | N |
| Factory → Library → Safety | `pages/factory/safety/Safety.tsx` | Speed limits and guards, and what each applies to | Factory, safety review | Rare | N |

### b2. Endpoints

**HTTP** (`server.py:2090-2113`; `v3.py:247-249`; `browse.py:3-10`; `bench.py:489-495`)

| Endpoint | Purpose | Used by the page today |
|---|---|---|
| `GET /`, `/next`, `/static/{name}` | The app bundle, three.js, the robot model | yes |
| `GET /runs`, `/runs/{name}`, `/runs/{dir}/{name}` | Saved run logs and sidecars (`run_history.py`) | only the trajectory replay (`lib/planview.ts:90`); **the Runs page was removed 12-08** (`d8c32f8`) |
| `GET /looks`, `/looks/now`, `/looks/{stamp}`, `/looks/{stamp}/marked.png` | Eyes looks | `/looks` list: **no UI** (the Eyes view is gone) |
| `GET /v3/rig`, `/v3/look/{stamp}[/{what}]`, `WS /v3/ws` | Rig intrinsics; one look as data; world subscription | yes (`world/store3.ts:68-97`) |
| `GET /replies/{name}` | Reply WAVs | conversation |
| `GET /sight/{dir}/{name}` | Glance frames | Sight |
| `GET /ramp`, `POST /ramp/note` | Ramp checklist and notes | System |
| `GET /factory/jobs`, `/factory/job/{job}`, `/file/…`, `/preview/…`, `/factory/wip` | Factory read models | Factory |
| `GET /library/objects`, `/library/mesh/…`, `/library/safety` | Library read models | Library |
| `GET /bench/skills`, `/bench/skill/{id}`, `/bench/tape/{id}`, `POST /bench/runs`, `GET /bench/runs/{id}`, `POST /bench/runs/{id}/stop`, `GET /bench/play/{id}` | Twin runs and play checks. **Runs are kept in memory only**, so a restart forgets them (`roadmap.md:912-913`) | Skills |

**WebSocket `/ws`**: the safety link. It runs in a Worker with a 100 ms heartbeat (`lib/link.ts:7-13`); the dead-man trips after 0.5 s.
- **Commands** (`server.py:1923-2072`): `hb`, `stop`, `pause`, `resume`, `start`, `go`, `reset`, `end`, `golive`, `drive`, `look_now`, `skill_play`, `skill_clear`, and the setup commands `set{start_pose|brain|volume|endpoint|speed|ready_plans|local_model|edge_model}`, `pose_save/delete`, `station_save/delete`, `persona_edit/copy/remove`, `llm`, `llm_test`, `say`, `words`.
- **Server messages** (`link.ts:28-46`): `hello`, `gate` (10 Hz with a page open, `server.py:513`), `health` (1 Hz, `:534`), `arm` (4 Hz, `:529`), `session`, `setup`, `personas`, `log` (also carries **notes and refusals**), `llm_test`, `drive`, `said`, `skill_progress`, `skill_play`, `skill_clear`.

**WebSocket `/feed`**: robot data (`lib/feed.ts`, `feedlink.py`, `feed.py`). The page sends `want {hz, cams, depth, odom, lidar, zdepth}`.
- What comes back: joints `q` (up to 30 Hz), `names`, `odom` (10 Hz), JPEG frames, RZ16 depth and LiDAR points.
- Health (errors, arm e-stops) arrives every 0.5 s and power every 2 s (`feed.py:43`).
- Feed only runs **while a page is connected** (`console_plan.md:47-48`).

### b3. Robot state and safety items

| Item | Where it lives | Shown today | Gap |
|---|---|---|---|
| Motion gate (start / pause / stop / open) and why | `motion_gate`, `gate_msg` `server.py:95` | Safety buttons, pill, frame tint | Good. The "who opened it" part is a free-text `active` field |
| Dead-man (page heartbeat) | `link.ts:12`, `server.py:1931-1935`, `hb_stats` | "Link" row (rtt) and a LINK LOST tint | Nothing shows how many pages are beating, or which one is "the" operator |
| Session flow Off → Starting → Ready → Live → Ended / Error | `flow.py`, `session_msg` `server.py:989` | GoBar steps (Setup page only), session tag | The steps are visible only on Setup |
| Who moves the robot (session voice, `skill_play`, drive, RESET, rally script, teleop) | `server.py` `homing` field ("playing X on the robot", "checking the pose"), `motion_gate.activity()` | One text line in the pill | No owner model; scripts run from ssh are invisible |
| Vendor faults (MC error code, `*_error` in whole-body status, joint error codes, gripper errors, arm e-stops) | `feed.py:145-163` | "Robot" row in the popover; first error only (`status.ts:22-23`) | Not live without a page; no history; no ack; no clear action. 12-12: a trip went unseen for 40 min (`roadmap.md:916-919`) |
| Vendor contact detection (on/off, sensitivity) | `vendor_safety.py:1-50` (CLI only) | **none** | Needs a read-back, plus on/off (?) |
| Payload binding (12-13) | `pick_guard`, `ROPLAY_PICK_TRIP=payload` | none | Show the kg bound and when it was zeroed |
| E-stop pedal and fault | `lib/pedal.ts` | Status row | OK |
| Base readiness | `lib/base.ts`, `feed.py` `base()` | Status row; drive-pad blocks | OK, but the FIX text is a paragraph |
| Battery | `status.ts:24-26` | Row | OK |
| Speed mode (`operator` / `near`) | `server.py:127,806`, used at Go live (`:756-761`) and by `skill_play` (`bench.py:730`) | **No control.** PlayBox says "the console's speed setting (Setup)" (`Panels.tsx:157`), and that setting doesn't exist | Hidden state |
| `ready_plans` on/off | `server.py:128` | **No control** | Hidden state |
| `require_clearance` (robot_play.yaml) | `48c998b` | ClearBox still drawn | Remove it, or show the setting |
| Vendor joint limits, operator caps, near caps | `bench.py:364-377`, Library → Safety | Read-only page | Not tied to "what will this play run at" |
| Start pose | Setup → Advanced | Preflight row | Fine, but it is buried |
| Nav speed `ceiling` / `vendor` (`$ROPLAY_NAV_SPEED`) | `navigation_plan_1212.md:213` | none | New setting |

### b4. Robot work with no console surface yet

| Work | Code / doc | What exists in the console | Proposed surface |
|---|---|---|---|
| Navigation "go to X" / "follow me" / "remember place" | `roplay/runtime/navigation/` (`places.py`, `follow.py`, `dock.py`, `person_tracker.py`, `table_eyes.py`), `navigation_plan_1212.md` §1, §5, §11 (N1-N9 twin) | An odometry-station minimap and a 5-25 cm step pad (from the 11-30 Navigation pane) | **Places** page: the vendor SLAM map, PlaceMap places (taught / table / venue), `loc_state` and confidence. **Live** panel: the active body job (go_to:shelf / follow) with progress, the tracked person, STOP; refusals ("unknown place: known are …") as toasts |
| Ping pong rally | `roplay/rally/` (`live.py` RallyLive, `rally_play.py`, `safety_gate.py`), `ping_pong_robot_day.md`, `scripts/play_rally_robot.py` | The scenario `ping_pong_live` (twin) in Setup | A **Rally** task panel in Live: the person watch (head depth plus both LiDARs, any source silent for 0.2 s), paddle-to-table clearance, ball track, the stage's pass lines as a live checklist. Runs land in Runs (`$ROPLAY_DATA/ping_pong/*/summary.json`). Robot 2 has its own console (two robots split) |
| Character controller (act, rest, idle layer, vendor clips) | `character_controller_plan_1212.md` §3-4 | Library plays a gesture; nothing for `rest`, the idle layer, or which library the talk session uses | Skills: a "Library in use" chip for each consumer (talk session, twin lanes, vendor). Live: the current body job and its way in / clip / way out, the idle layer on/off, "rest" as a palette action |
| Skill factory and ingest | `roplay/factory/` (job, runner, teleop/intake, episodes), `skill_factory_runner.md` | Read-only Jobs | Factory: a jobs table with status like Vercel deploys; intake verdicts; the episode sim view (`roadmap.md:274-280`, blocked on data) |
| Teleop recording | `teleop_plan_1211.md` §4 | none | Factory → Teleop session (as planned there): Success / Fail / Discard keys, coverage, review |
| Contact detection / payload / vendor safety CLI | `vendor_safety.py` | none | Robot → Safety: read-back cards; on/off (?) |

---

## (c) Journeys and pain points

| # | Journey (today's clicks) | Where state hides, extra clicks, dead ends |
|---|---|---|
| 1 | **Power on → healthy → start pose → session.** Open the page, then: Setup → Scenario → Persona → Preflight → (Advanced → Start pose) → GoBar Start session (G) → watch the steps → GO hold (Space) → Operate | The Preflight count is a chip; the fix for each row is tooltip text (`status.ts:95-101`). Health errors are hidden behind the gate reason (`TopBar.tsx:48`). The start steps show **only on Setup**; on Operate the operator sees "starting…". Speed mode and ready_plans apply silently (no control). The REAL / Twin toggle sits mid-bar and isn't remembered (`283d6c4`) |
| 2 | **Talk / social demo.** Session as in 1 → Operate conversation | Gestures the brain refused or that failed show only as tool rows in Full trace (`bcf7a61`). The library the session uses isn't shown. Whether the eyes look is fresh is a note at Go live (`server.py:2054-2065`) that scrolls away |
| 3 | **Play a gesture on the robot.** Factory tab → Library switch → Skills → pick a gesture → wait for the twin run → (start: "where the robot is") → speed slider → open the checks → tick "space clear" → Play | 6 levels deep. Rehearsals live 15 min in memory, so a clearance or rehearsal "disappears" after a restart (`roadmap.md:912`). A clearance shows only with the exact version, space and speed (`4f00c8a`). A refused play goes to the log (`bench.py:718` → `server.py:1917`) and the Library page doesn't show it. `skill_play` and `skill_clear` replies go unread (`store.ts:46-48`). The speed shown can disagree with what runs (vendor_limits rewrite, `6352182`, `de3f85c`). The clear step was removed but its box is still drawn |
| 4 | **Pick and place (demo 1).** Session (cleanup, REAL) → voice → Operate world, HUD, pipeline | "N refused" is a number; the why lives in the arm's last_refused (`lib/arm.ts:12`), hover only. The rehearsal refusal text (`roplay.sim.explain`) reaches the brain and speech, not a UI card. Fresh-look state is a badge |
| 5 | **Navigation "go to X" / "follow me."** Today only drive-pad steps and odometry stations | No map frame, no places, no follow state. Stations reset on a robot restart (`nav.ts:1-5`) |
| 6 | **Ping pong rally.** ssh, then `play_rally_robot.py`, with the console only as dead-man and PAUSE | Pass lines print in a terminal; the console doesn't know a script holds the arm |
| 7 | **Fault and recovery.** The vendor trips the arms → (no alert) → the next Start refuses → ssh → `vendor_safety clear` / `clear_hal_error` | No live alert, no history, no in-console clear. 40 minutes lost (12-12). There is no "fault was cleared" record |
| 8 | **Reviewing a past run.** Not possible in the UI since 12-08 (Runs and Replay removed, `d8c32f8`) | Sessions are saved as `.log` (`server.py:1439`) and picks as a4 JSON plus traj, served by `/runs` but not browsable |
| 9 | **Factory and ingest work.** Factory → Jobs (read-only); terminal for everything else | No start or retry; no intake verdicts; no episode viewer |

**Bugs and complaints found in git and docs:**
- 12-12: "Library's Clear kept refusing with no visible reason" (`roadmap.md:901`). The cause was that the spec was rewritten to vendor_limits (`48c998b`).
- 12-12: a CLEAR refusal showed only on the page, not in the log (`d36c162`). That is the opposite problem; together they show refusals have no home.
- 12-12: "rehearsed at 4.7 rad/s; the robot runs at most 1.5" blocked play (`6352182`). The slider's robot mark jumped to 4.7 (`de3f85c`).
- 12-12: an idle arm trip went unseen for 40 min (`bbe5df8`, `roadmap.md:916`).
- 12-11: one frozen page held every broadcast, and the driving page's dead-man tripped (`outbox.py` doc, `76bfcb6`).
- 12-10: LOOK NOW held that page's heartbeats and its STOP unread (`ab1ea64`). A killed LOOK NOW showed as "looking" for 5 min (`6690e23`).
- 12-08: the speed pill read the console's env and showed 0.3 while the arm could run 1.0 (`ramp.py` doc).
- 12-01: no camera or twin view appeared; panels sized wrongly when empty (`roadmap.md:775-779`).
- 12-08: Operate and Factory are dark, Setup and System light; the theme isn't settled (`roadmap.md:281-282`).

---

## (d) Reference patterns

The URLs below were checked by a research pass on 12-13. "→" says what each pattern means for this console.

| Product | Pattern → for this console | URL |
|---|---|---|
| Foxglove | **Problems panel**: one place where every degraded stream or error collects, with a count → our Activity drawer and fault list | https://docs.foxglove.dev/docs/visualization/introduction |
| Foxglove | **Layouts**: personal vs shared, an "unsaved" marker, revert, JSON export; camera orbit doesn't dirty a layout → named layouts per task (Pick, Nav, Gesture, Rally) | https://docs.foxglove.dev/docs/visualization/layouts |
| Foxglove | **User scripts that run only when a panel shows their output** → our `want` model already does this; keep it for any derived signal | https://docs.foxglove.dev/docs/visualization/user-scripts |
| Foxglove | One **message-path syntax** for every panel → a later "plot any field" panel in Runs | https://docs.foxglove.dev/docs/visualization/message-path-syntax |
| Rerun | **One shared time cursor** across 3-D, cameras, plots and logs; range select, loop, share a link to it; step event to event → the Runs page | https://rerun.com/docs/reference/viewer/timeline |
| Rerun | **Several timelines** (wall clock, tick, sequence); static data → wall clock vs plan time vs skill phase | https://rerun.com/docs/concepts/timelines |
| Rerun | **Blueprint apart from data**; code can push a layout when a mode starts → Live re-arranges itself when a rally or nav job starts | https://rerun.com/docs/concepts/blueprint |
| Formant | **Intervention requests** (pick one of N; draw a box) → "Which item did you mean?" cards instead of a silent refusal | https://docs.formant.io/docs/intervention-requests |
| Formant | **Events on the device timeline**, from thresholds or state → faults and refusals as timeline marks in Runs | https://docs.formant.io/docs/incident-management |
| RViz / rqt (to avoid) | A bad config crashes the tool and the fix is deleting `~/.rviz` → validate saved layouts and fall back to the default | https://discourse.openrobotics.org/t/rviz-crashes-on-loading-default-rviz/5019 , https://answers.ros.org/question/417874/rviz2-crashing-in-iron/ |
| RViz / rqt | "Poor visibility of notifications"; scattered tools with no shared time → one problems area, one time cursor | https://discourse.ros.org/t/ros-2-tooling-working-group-announcement/10970 , https://discourse.openrobotics.org/t/current-state-of-web-and-mobile-monitoring-and-teleoperation/18816 |
| Viam | **One card per component** (arm, base pad, camera, gripper) with its own test controls; **"Preview in 3-D" beside Execute**; a Stop labelled "not an emergency stop" → Robot page cards; "Rehearse" next to every Play; say what STOP does | https://docs.viam.com/monitor/default-interface/ |
| Boston Dynamics Spot | **E-stop endpoints as a keep-alive**; any one can cut; motors stay off until all are clear; settle-then-cut → our dead-man; show every beating page | https://dev.bostondynamics.com/docs/concepts/robot_services |
| Boston Dynamics Spot | **Lease = exclusive control**; released on disconnect; force-take is explicit → "who moves the robot" owner chip, with a take-over that needs confirming | https://docs-automate.dronedeploy.com/robotics-toolkit/agent-plugins/spot/lease |
| Boston Dynamics Orbit | Site view, visual history, anomaly alerts on a map → Places page, Runs | https://bostondynamics.com/products/orbit/ |
| Tesla Optimus | Nothing public on its operator UI (only reports of VR / mocap teleop) | https://www.tweaktown.com/news/100014/tesla-hires-optimus-robot-trainers-pays-48-an-hour-to-wear-motion-capture-suit-vr-headset/index.html |
| ISA-101 HMI | **Grey first; colour only for abnormal**; a colour means one thing everywhere → red and amber only for fault or alarm, never for "selected" | https://control.com/technical-articles/going-gray/ , https://blog.isa.org/the-high-performance-hmi |
| ISA-18.2 alarms | States **Unacknowledged / Acknowledged / Return-to-normal-unacknowledged**; **shelve with expiry**, logged → a fault that flickered and cleared stays visible until seen | https://pyautomation.readthedocs.io/en/latest/Developments_Guide/API/alarms/ , https://documentation.iconics.com/v10.97.3/Content/Alarming/Alarm%20Server/Alarm%20References/alarm-state-transition-diagram.htm |
| Linear | **Cmd-K command menu** runs any action or jumps anywhere; G-chords; a `?` overlay → palette actions such as "play wave", "go to drink shelf", "open last run" | https://linear.app/changelog/2019-12-18-new-command-menu , https://linear.app/changelog/2021-03-25-keyboard-shortcuts-help |
| Linear | **Optimistic local-first updates** → only for UI state (layouts, notes); **never** for robot state, which shows sent → acked → running | https://linear.app/blog/scaling-the-linear-sync-engine |
| Vercel | **Deployment states** Queued / Building / Ready / Error; log lines with deep links (`#L6-L9`) → task lifecycle chips; a permanent page per run with linkable lines | https://vercel.com/docs/deployments/logs , https://vercel.com/docs/deployments/troubleshoot-a-build |
| Grafana | Alert states **Normal / Pending / Alerting / NoData / Error**, with a state reason → "no data" is never shown as OK (a stopped feed ≠ healthy) | https://grafana.com/docs/grafana/latest/alerting/fundamentals/alert-rules/state-and-health/ |
| Grafana | **Annotations** drawn on every time series → faults, refusals, notes and skill phases as bands in Runs | https://grafana.com/docs/grafana/latest/dashboards/annotations/ |
| Figma | **Presence avatars**, follow, request-and-accept Spotlight → show which pages are open and which one is driving | https://help.figma.com/hc/en-us/articles/360040322673 |
| Raycast | **Action panel**: first action on Enter, second on Cmd-Enter, all on Cmd-K, a separate **danger zone** → each selected thing (gesture, fault, run) has one primary action; motion actions sit apart | https://developers.raycast.com/api-reference/user-interface/action-panel |
| Sentry | **Breadcrumbs**: the trail of events before an error → every refusal or fault card shows the last N events before it | https://docs.sentry.io/product/issues/issue-details/breadcrumbs/ |
| PagerDuty | **Acknowledge vs resolve**; escalate if nobody acknowledges → a fault gets louder if nobody acknowledges it | https://support.pagerduty.com/docs/incidents |
| GitHub Actions | **Re-run failed jobs only**; attempts kept side by side → "retry from the failed step" for Start session; keep each attempt | https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs |
| NN/g | Error messages: **next to the source**, not colour alone, prominence that matches severity, plain words, a **constructive fix** → the refusal toast shape | https://www.nngroup.com/articles/error-message-guidelines/ |
| Carbon / Aura | **One primary button per screen** ("two primaries means one is wrong") → one primary action per robot state | https://carbondesignsystem.com/components/button/usage , https://docs.cognite.com/aura-design-system/primitives/button |
| LiveKit teleop | Commands carry an expiry, a sequence number and a lease id; input resets on blur; dropped frames are never re-sent; the browser is never the only safety layer → already true for holds (`safety.ts:43`); add seq and owner to motion commands | https://docs.livekit.io/robotics/teleop/operator/ |

Arc gave nothing specific enough to cite. No public standard exists for web e-stop latency, so we keep our own: 0.5 s dead-man, 100 ms heartbeat.

**The patterns worth borrowing, ranked for us:**
1. A server-side event spine, plus a toast with the reason and fix and a breadcrumb trail.
2. ISA-18.2 fault lifecycle, with a guided clear.
3. An always-visible state bar showing the owner (lease) and the one primary action.
4. A NoData-aware status, so a silent feed is never "OK".
5. One shared time cursor in Runs, with event annotations.
6. A Cmd-K palette and an action panel per selected object.
7. Grey-first visuals with colour reserved for abnormal.
8. Task layouts the mode can push, with a safe fallback.
9. Intervention cards for questions the robot can't settle.
10. Request-and-accept control handoff between pages.

---

## (e) Proposed information architecture

### e1. Always-visible chrome (every page, never covered)

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ [■ STOP]  [▶ PRIMARY: Hold GO ␣]  │ READY · at 'default' 0:42   OWNER: none   │ ⚠ 2 faults │ ♥ 38ms 1 page │
│  Esc*                               │ (state word · reason · since)  (who moves) │ (unack red)│ (dead-man)    │
│                                    │ Running with: REAL · operator 1.5 rad/s · contact ON · social/mateo    ⌘K │
└─────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
 Live  Session  Skills  Places  Runs  Factory  Robot                                       Activity (`)  ?
```

- **STOP / PAUSE.** One big red control. A tap pauses; what a hold or a second key does is question Q1. It is never disabled; while stopped it reads "STOPPED" and stays red.
- **Primary action** (one per state; see e3). The same button on every page, with the key shown on it. This replaces the three A/B/C slots, whose meaning changes by state (`safety.ts:1-13`).
- **State line.** The gate state, its reason and the held-for clock. **Health issues never hide behind the gate reason**; they get their own chip.
- **Owner chip.** Who moves the robot now: `session (voice)`, `skill: wave`, `drive`, `RESET`, `nav: go_to shelf`, `rally script (ssh)`, `teleop`, `none`. The server derives it (see g6).
- **Faults chip.** A count of active and unacknowledged faults; red flashes only while unacknowledged. A click opens the fault list.
- **Dead-man chip.** RTT, how many pages are beating, and which one is the operator's.
- **"Running with" strip.** Every setting the current or next session uses: arm mode, speed mode with its cap, contact detection, persona/scenario, gesture library, nav speed. Each chip links to its control on Robot → Settings. This answers "the settings the robot runs with, shown in one place".
- **Activity drawer** (backtick key). One feed of refusals, faults, commands, state changes and owner changes, filterable, and kept on disk per day. Toasts appear bottom-right and link into it.
- **Frame tint** is kept (amber when paused; red when stopped, faulted or the link is lost).

### e2. Pages (modes)

| Page | Key | Replaces | Purpose |
|---|---|---|---|
| **Live** | L (O kept as an alias) | Operate | Watch and steer what the robot is doing now. Task panel per kind (talk, pick, gesture, nav, rally) |
| **Session** | S | Setup (Scenario, Persona, Preflight, GoBar) | One path from nothing to Ready: a checklist that ends in the primary action |
| **Skills** | K | Factory → Library → Skills | The gesture/action library, its status matrix, rehearse → play |
| **Places** | P | Minimap and map, drive pad (manual moves) | Map, places, localisation, go to, follow; manual base steps |
| **Runs** | U | (removed Runs / Replay) | Review sessions, picks, plays and rallies on one time cursor |
| **Factory** | F | Factory → Jobs, Objects | Jobs, ingest, teleop episodes, objects |
| **Robot** | Y | System, Setup → Advanced, Library → Safety | Health, faults and Clear, every setting, limits and safety, logs, Ramp |

Pages are deep-linkable (`#skills/wave`, `#runs/20261212_1328`), extending `store.ts:74-77`.

### e3. One primary action per state

This is derived in `rules.ts`, which stays pure and tested.

| State (server truth) | Primary action (label · input) | Also allowed | STOP control |
|---|---|---|---|
| Link lost | — ("Reconnecting…") | — | shows LINK LOST |
| Fault active (vendor or ours) | **Clear fault** · hold, opens the guided clear | Acknowledge | STOPPED |
| Stopped (latched) | **Reset to start pose** · hold R | End session | STOPPED |
| No session, at start (START) | **Start session** · G (opens Session if picks are missing) | Play a skill, drive, LOOK NOW | PAUSE (no-op) |
| Starting | — (progress shown in the bar) | — | **Stop start** |
| Ready | **GO** · hold Space | End | STOP |
| Live, moving or idle | **Pause** · Space tap | — | STOP |
| Paused | **Resume** · hold Space | Reset, End | STOP |
| Skill / drive / nav playing | **Pause** | — | STOP |
| Ended / Error | **Retry from the failed step** or **New session** | — | — |

---

## (f) Page by page

### f1. Live (was Operate)

```
┌ pipeline / task strip: [talk ●] [pick: rehearse 1.2s ✓ → reach …] [LOOK NOW]                 layout: Pick ▾ ┐
├─────────────────────────────── 3-D world (live, ghost, look, LiDAR) ───────┬── Task panel ────────────────────┤
│                                                                         │ Now: pick "red cup" · step 3/5   │
│   HUD: items · speed 0.42/1.5 · tube 6mm · refused 1 (why ▸)             │ Last refusal: "no grip has a     │
│                                                          [minimap]       │  clear approach" [Look again]     │
├───────────────────────────────────────────────────────────────────────┤ Conversation (chat/trace/sight)   │
│ cameras: head (projected look) · left wrist · right wrist                │ …                                 │
└───────────────────────────────────────────────────────────────────────┴──────────────────────────────────┘
```

- **Purpose:** what the robot is doing, what it thinks, and why it refused.
- **Task panel by kind:**
  - Talk: last turn latency, the gesture library.
  - Pick: item, step, rehearsal verdict, the explain text.
  - Gesture: way in / clip / way out progress.
  - Nav: target, distance, the tracked person.
  - Rally: person watch, clearances, pass lines.
- **States:**
  - Idle: a "no task" card offering palette actions.
  - Running: a progress card.
  - Refused: the card turns amber with the reason and a fix button, plus a toast.
  - Faulted: the world dims and a fault card shows.
- **Layouts** are named per task and pushed by the task kind (Rerun blueprint), with a schema-checked fallback.

### f2. Session (was Setup)

```
① Robot ready      ✓ link · ✓ feed · ✗ arms not at 'default' (12 mrad) [Hold R: Reset]  · ✓ no faults · ✓ battery 81%
② What & who       Scenario [social ▾]   Persona [mateo ▾]   Arm [Twin | REAL]   (preview line, voice sample ▶)
③ Runs with        speed operator 1.5 rad/s · contact ON · library: vendor+factory · brain edge 180ms   [change ▸]
④ Start            [ Start session  G ]   → steps: brain ✓ · reset ✓ · voice … · eyes · models   (retry failed)
```

- **Purpose:** one path. Each row says what's wrong and offers its fix as a button (the FIX text becomes actions).
- **States:**
  - Off: the steps unchecked.
  - Starting: the steps tick live, and this also shows in the chrome.
  - Ready: GO in the chrome.
  - Error: the failed step is red, with **Retry from here**.
  - Live: a summary card with "End session".
- Persona editing and scenario details open as side sheets, so they don't break the path.

### f3. Skills (was Library → Skills)

```
┌ filter / ⌘K ───────┬──────── 3-D (tape · twin run · LIVE robot + ghost) ─────────┬─ Wave ─────────────────────┐
│ wave   ● ready     │                                                             │ Status for the robot NOW:   │
│ nod    ◐ rehearse  │                                                             │  ✓ rehearsed here, 1.5 rad/s │
│ bow    ✗ refused   │                                                             │  ✓ contact detection ON      │
│ point  — twin only │  [▶ Play  ⟲  ─────●──── 2.1/4.7 s  | in · clip · out ]      │  ✓ in talk session library   │
│                    │                                                             │ [Rehearse] [▶ Play on robot] │
│                    │                                                             │ Last: ok 12:41 · track 9mrad │
└────────────────────┴─────────────────────────────────────────────────────────────┴─ Advanced: space/speed/params┘
```

- **Purpose:** one path from a gesture to the robot, at the speed the robot will actually use. The status matrix is per gesture × use (robot now, talk session, twin lanes).
- **The default settings are "what the robot will use now"** (where the robot is, the current speed mode, the vendor limits). The space, speed and parameter boxes move under Advanced, and changing them shows "custom: not what the session uses".
- Rehearsals **persist on disk**, keyed by spec plus manifest hash, so "rehearsed" survives a restart. Freshness ("rehearsed from where the robot stood 3 min ago; it has moved") is shown apart from pass/fail.
- **States:**
  - Ready: Play enabled.
  - Rehearsing: progress.
  - Refused: the exact check, with a fix ("Robot moved: Rehearse again").
  - Playing: LIVE overlay, with Pause in the chrome.
  - Faulted: the fault card.
- The ClearBox is removed (`require_clearance: false`), with a toggle on Robot → Settings if it ever comes back.

### f4. Places (navigation; new)

- The map (vendor SLAM occupancy plus LiDAR), places (taught, table-derived, venue), the robot pose, and `loc_state` with confidence.
- The actions are Go to (hold), Follow me (start/stop), Remember here, Dock, and the manual step pad (kept).
- **States:**
  - Not localised (primary: "Relocalise at the home mark").
  - Idle.
  - Driving (progress, path).
  - Following (person track, range).
  - Refused (readiness `why[]` as fix rows: "charger plugged in → unplug"; "nav task stuck in 6 → power-cycle guide").

### f5. Runs (review; new, restores what `d8c32f8` removed)

```
┌ list: sessions · picks · plays · rallies · faults (filter, search) ┐
│ 12-12 13:28  social/mateo  REAL   ⚠ vendor fault  3 gestures        │
└─────────────────────────────────────────────────────────────────────┘
┌ 3-D replay (measured + plan ghost) │ cameras/frames │ conversation ┐
├── timeline: ───|talk|──|wave|──⚠fault──|reset|────●──── (loop range, share link #runs/…?t=…) ──────────┤
└ plots: joint speed vs cap, tube, effort  (annotations: refusals, faults, notes) ───────────────────────┘
```

- **Sources:** `sessions/*.log` (`server.py:1439`), a4 picks plus `.traj.json`/`.gate.json` (`planview.ts`), gesture play records (`bench.py` `last.record`), `ping_pong/*/summary.json`, and the event spine's day file.
- **States:** loading, incomplete (missing streams listed, NoData), and playing.
- The read path is laptop-side or GET-only, and it never touches the gate.

### f6. Factory

- **Jobs:** a table with status chips (queued / running / passed / failed / stub, Vercel-style) and stage timelines. Whether the console can start or retry jobs is a question (Q35).
- **Ingest / Teleop:** the teleop plan §4 session bar (Success / Fail / Discard), intake verdicts, a coverage grid, episode review on the Runs time cursor (the sim view of `roadmap.md:274`).
- **Objects:** as today.

### f7. Robot (was System, plus Advanced and Safety)

- **Health:** component cards (arms, hands, head, waist, base, battery, voice, LLM, TTS, Thor), Viam-style, each with Grafana states: OK / Pending / Alert / **NoData** / Error.
- **Faults:** the list with ISA-18.2 states, raw codes (for example 0xFF57), time first seen and time cleared; Acknowledge, Shelve (with expiry, logged) and **Clear fault** (guided; see g7).
- **Settings:** one form for every setting the robot runs with: speed mode, ready_plans, start pose, brain and models, voice and volume and end-of-turn, nav speed, gesture library per consumer, contact detection (read-back), payload trip, require_clearance. Each shows "applies: now / next session / next START".
- **Limits & safety:** the Library → Safety content, plus "what this means for the next play".
- **Logs** (search, level, follow, export) and **Ramp**.

### f8. Skill sets per persona and scenario (user ask 12-13, replaces "clearing")

**What the user asked.** Personas and scenarios get a skill setup (an allowlist or blocklist) instead of the removed
clearance. You pick which gestures a persona has and which skills a scenario needs, and that becomes the brain's tool
list. The user isn't sure about four things: the flow (a dropdown in Setup, a modal, or a jump to the Factory sim
view to watch and "clear" there), gesture → persona plus action → scenario vs one generic set, the defaults, and
whether watching is required.

**How it works today.**
- **Personas** (`configs/personas/*.yaml`, edits in `$ROPLAY_DATA/persona_edits.json` via `setup_tools.py`) have no skill or gesture field.
- **Scenarios** (`configs/scenarios/*.yaml`) choose the brain (`options.brain: tools`, `social.yaml:23`). The social session's tools come from `configs/social/session.yaml:12` `tools: [act]`, the same for every persona.
- **Gestures.** `act`'s `clip` argument is an enum of what the player can play. `offer_gestures` (`roplay/social/session_live.py:326-335`) sets `tb.clips` and rewrites the system prompt with that list. The list is every gesture in the registry (`session.yaml:46-48`), with the vendor clips swapped in by name from `configs/gestures/character.yaml` `library:` (wave, nod, thinking, bow), plus `rest` when a start pose is saved (`real_gestures.py:196-212`).
- **The removed clearance** was a per-manifest, per-embodiment `real_ok` flag set in the Library's ClearBox (`bench.py:630-655`). `RealGestures.is_cleared` (`real_gestures.py:234-241`) offered only cleared gestures. Since 12-12, `configs/gestures/robot_play.yaml:79` `require_clearance: false` makes every registry gesture count as cleared. The twin rehearsal, the per-tick checks and the vendor contact detection still gate each play.
- **So today the brain sees every gesture in the registry for every persona.** It was a robot-safety gate; it was never a character choice.
- **Nav places** reach `go_to` as an enum too (`session_live.py:65-77`), and `remember_place` grows that enum mid-session.

**Design.**
- **One generic concept, a skill set.** A list of skill ids of any kind (gesture clip, action such as `pick`/`fetch`, `go_to`/`follow`, place names, rally), each with an optional parameter limit (for example, wave at most 2 cycles). This is generic because the brain's ToolBox already treats gestures, actions and nav the same way (tools plus enums), and the Skills page lists all kinds in one catalogue (`/bench/skills`).
- **The two sides get different roles, not different kinds:**
  - **Scenario = what the situation needs and allows** (the capability allowlist). Social: `act` + gestures + `go_to`; cleanup: `look`/`pick`/`place` + a few gestures; ping pong: rally + stop words.
  - **Persona = the character's style** (an allowlist of expressive things, or a blocklist: "formal: no gangnam, no big wave"). A persona does not add capabilities the scenario lacks.
- **The effective list** = scenario allowlist ∩ (persona allowlist, or everything minus its blocklist) ∩ what can run now: the robot can play it (registry, real player present), its twin rehearsal can pass, the place is known.
  - The Session page shows the result as chips in three states: in, removed by persona, and unavailable now (with why).
  - The "Running with" strip shows the count; a click lists it.
- **Server enforcement.**
  - The voice session builds its tool and enum list only from the effective set (extending `offer_gestures` and the nav lane).
  - The runtime refuses any call outside it (`act` already checks against the enum). The refusal is a visible event, kind `refusal`, source `brain`, fix "add X to the persona/scenario skill set".
  - The bench's Play on robot stays allowed for skills outside any set: it is an operator action, not the brain's.
- **Defaults.**
  - Scenarios ship their sets in YAML; that is the code-reviewed baseline.
  - New personas start from a **safe default set**: nod, wave, thinking, bow, rest.
  - A new skill joins no set until someone adds it (opt-in), except where a scenario says `all_gestures: true`.
  - Edits go in `$ROPLAY_DATA` (as persona edits do today), so a deploy never overwrites them, and are shown as a diff from the config.
- **Flow (recommended).**
  - On the Session page, the "② What & who" row gets a **Skills** chip per persona and per scenario ("Mateo: 7 gestures · social: act, go_to").
  - A click opens a **side drawer**: the catalogue as thumbnail cards, with filter and kind chips.
  - **Preview** plays the skill in the drawer's 3-D view (the Skills page's tape or twin view, reused, at the speed the session will use).
  - **Add** sits under the preview, so the operator watches, then adds, without leaving Setup.
  - The Skills page gets the reverse: "in sets: social, Mateo · [Add to…]".
  - A modal would block the live chrome; a redirect to Factory breaks the one path.
- **Speed (the "speed above all" rule).**
  - On the Thor, Edge-LLM prefill is about 0.26 ms a token (284 tokens in 73.8 ms, `docs/research/brain_skills_design.md:969-970`).
  - A gesture name in the enum plus its prompt-line mention is about 5-15 tokens, roughly 1-4 ms each when not cached. A whole extra tool spec is about 60-150 tokens, roughly 15-40 ms.
  - The tool list is part of the system prefix the server reuses, so the per-turn cost after the first turn is near zero. It is paid again whenever the list changes mid-session (for example `remember_place`).
  - **The bigger win is decision quality.** Fewer clips means fewer wrong picks; the 12-12 robot day saw `rest` played as a filler (`session_live.py:313-316`).
  - This is an estimate, not a measurement. Measure prefill and the first-token time with 4 vs 12 vs 25 clips on the Thor before claiming numbers (milestone M6b).
- **Milestone M6b** (after M6): the data model (`skills:` in scenario YAML, `skills.allow` / `skills.block` persona fields through `roplay.persona.fields`), the effective-set function (pure, tested), `offer_gestures` and the nav lane fed from it, the refusal event, the Session drawer, and the Thor prefill measurement. Tests:
  - pytest: the effective set for a persona × scenario matrix;
  - pytest: a call outside the set is refused, with an event to every page;
  - twin social session: the brain is offered only the set;
  - UI check: drawer preview and add on the fake console.

---

## (g) Cross-cutting rules

### g1. Every refusal is visible, with the reason and the fix
- The server sends `{"t":"event","kind":"refusal","cmd","why","fix":{"label","cmd"?,"page"?},"source","at","seq","by_page"}` to **all** pages, writes it to the log, and keeps it in a per-day JSONL file.
  - Today `refuse()` posts only to the asking socket (`server.py:1917-1921`).
  - START's refusal uses `send_all(note)` (`server.py:1986`).
  - Bench refusals use `refuse` (`bench.py:639-653,718,724`).
- The other refusal sources feed the same event:
  - voice tool refusals (`voicelog.py`);
  - arm `last_refused` (`lib/arm.ts:12`);
  - rehearsal explain (`roplay.sim.explain`);
  - nav ("unknown place");
  - base readiness;
  - rally gate.
- **On the page:** the button that was pressed shows the reason inline. A toast (amber) appears with the fix button, and the event lands in Activity with a breadcrumb trail of the last 10 events.

### g2. No hidden state
- Every setting has a control and appears in the chrome's "Running with" strip.
- Data shows its age (as Source.tsx does today) and NoData differs from OK.
- A health issue is never hidden behind the gate reason.
- Store fields that nothing reads are a lint failure (a test).

### g3. One obvious path per state
- One primary action (e3); the others are secondary or live in the palette.
- Each page has at most one primary button.

### g4. Keyboard first
- Cmd-K palette with every action, each with a scope and danger flag; the robot-motion group sits apart (Raycast's "danger zone").
- Page keys and `?` stay. The safety keys (Space / R / E) stay hold-based and blur-safe (`safety.ts:43,82-107`).
- Typing never moves the robot (`safety.ts:83-86`).

### g5. Latency: the console never slows the robot
The Thor only sends data; the laptop decodes and draws. Budgets:

| Stream | Rate today | Budget |
|---|---|---|
| Heartbeat page→robot | 10 Hz (`link.ts:12`) | unchanged; dead-man 0.5 s |
| Gate | 10 Hz with a page open (`server.py:513`) | unchanged; a gate change reaches the screen in < 150 ms |
| Events (refusal, fault, owner) | — | pushed on change; on screen < 300 ms after the server knows |
| Arm status | 4 Hz (`server.py:529`) | unchanged |
| Health | 1 Hz (`:534`); feed health 2 Hz (`feed.py:43`) | fault watch 2 Hz; see Q16 for the no-page case |
| Joints | 2-30 Hz by want | 30 Hz only while a 3-D view shows live |
| Cameras | head 10, wrists by want, depth 5 Hz | unchanged; drop-latest (`feedlink.py`) |
| UI text re-render | ad hoc (`useTick(500/1000)`) | ≤ 10 Hz for text panels; 3-D at the display rate on the laptop |

- **Thor cost cap:** console plus feed stays under the existing 25 % of one core warning (`status.ts:41-44`). Each new reader is timed on the Thor before it merges (`robot_compute_minimal`, `optimize-as-we-go`).
- **Event loop:** every new file read goes to an executor (lessons `4c45d3b`, `ab1ea64`). Every send goes through `outbox.py`.

### g6. Safety interlocks stay server-side
- The page only offers; the server decides (as `rules.ts:1-3` already says).
- New: the **owner** is computed on the server from the gate's `active`, `homing`, the motion lock owner (`603a19f` owner probe) and the running jobs. A motion command whose page is not the owner is refused, unless "take over" is confirmed (Q4).
- Motion commands carry a `seq`, and the server drops stale ones.

### g7. Faults
- A server-side **FaultWatch** reads the same getters as `feed.py:145-163` (MC status, whole-body `*_error`, joint and gripper error codes, e-stops). It keeps ISA-18.2 states and a day file.
- **Guided clear:**
  1. Precondition: the gate is at STOP, no process holds the motion lock, and the cause is gone (the e-stop is released).
  2. `clear_hal_error()`.
  3. Wait 1 s and read back.
  4. `clear_motion_control_error()`.
  5. Read back.
  6. Write a record.
- The steps come from `vendor_safety.py:20,36,347` and the `agibot_self_answers_1208` recipe. Each step shows its read-back. Nothing moves; RESET is still a separate, explicit primary action afterwards.

---

## (h) Tech stack

- **Keep:**
  - React 18, Vite, TypeScript and zustand: one store, small pages, 2.7k lines of `lib/` with tests.
  - three.js: the 3-D world is a real asset (`world3d.ts`, `robot3d.ts`).
  - react-resizable-panels and Radix Popover.
  - `link.ts`, `safety.ts` and `rules.ts`, unchanged, because they carry the dead-man.
- **Add:**
  - **Radix primitives** for toast, dialog, tooltip, dropdown and tabs: the same family already in use.
  - **`cmdk`** for the palette: small, unstyled, built for Cmd-K.
  - **shadcn/ui-style copied components**, owned in `src/ui/` with no runtime dependency, for consistent buttons, chips and sheets.
  - **Design tokens** in CSS variables (ISA-101 grey base; colour only for abnormal) to settle the dark/light split.
- **Consider:**
  - **dockview** if user-arranged tabbed docking is wanted (Q8). It is a bigger change than resizable panels.
  - **The Rerun web viewer** for deep run review only (Q31). It suits review, not live control.
- **Don't:**
  - Rewrite in another framework.
  - Adopt a heavy kit (MUI, Ant): it fights the dense HMI look.
  - Use Foxglove: proprietary seats (`teleop_plan_1211.md:144`).
- The evidence favours evolving the stack: the problems are information architecture and the event plumbing, not the framework.

---

## (i) Milestones

Each milestone ships on its own and is tested on Mac fake data. Run the fake console on a free port, for example:

```
bash scripts/console_fake.sh 8823
# or
.venv/bin/python -m roplay.runtime.g2.console.server --port 8823 --fake-feed --log $W/live.log --data $W/data
```

Set `ROPLAY_GATE_DIR` and `ROPLAY_ARM_STATUS` to a work dir. **Never use port 8811** (another instance runs there).

Every milestone also runs `npm test` and `npm run build` in `console_app/` and `pytest tests/test_console*.py`. Checked 12-13: the fake server starts on 8823, and `/` and `/bench/skills` answer.

| M | Ships | Test |
|---|---|---|
| M0 | **Event spine.** `event` messages (refusal / command / state) to all pages, plus a day JSONL; `refuse()` and the bench and START paths moved onto it | pytest: each refusal path emits one event to every client (extend `test_console_server.py`, `test_console_bench.py`); vitest reducer |
| M1 | **Chrome v2.** State line, health chip apart from the gate, owner chip (from `homing` / `active` at first), dead-man chip, primary action from `rules.ts`, toasts, Activity drawer | vitest: the `rules.ts` state→primary table (extend `rules.test.ts`); `scripts/console_ui_check.py` screenshots in each gate state (write the fake gate dir) |
| M2 | **Settings in one place** and the "Running with" strip: speed, ready_plans, nav speed, read-backs | pytest `set` for each key; UI check: each chip links to its control |
| M3 | **FaultWatch plus the fault list** (ISA states, ack, shelve) | fake feed fault injection (new `--fake-fault` schedule in `feed.py --fake`); pytest state transitions; UI check that a red chip appears within 1 s |
| M4 | **Guided Clear fault** (server-side interlocks) | pytest with a stub robot (as `tests/test_vendor_safety.py:302`); refused unless the gate is at STOP and the lock is free; **robot-day check** |
| M5 | **Session page** (stepper, fix buttons, retry from the failed step) | pytest flow retry; UI check of each flow state through the fake voice log |
| M6 | **Skills v2** (status matrix, defaults = what the robot uses, rehearsals persisted, ClearBox gone) | pytest the bench cache survives a server restart; vitest status logic; screenshots |
| M6b | **Skill sets** per persona and scenario (f8): data model, effective set, brain enum, refusal event, Session drawer with preview | pytest effective-set matrix and an out-of-set refusal; twin social session offered only the set; Thor prefill measured at 4 / 12 / 25 clips |
| M7 | **Cmd-K palette and keymap** | vitest action registry (no motion action without a danger flag and server round trip); a Playwright key test |
| M8 | **Live task panels** (talk / pick / gesture) with refusal cards | `fake_live.py` refused pick plus tool lines; UI check |
| M9 | **Runs** (list plus shared time cursor plus annotations) | fixtures from `scripts/console_v3_fixtures.py` and a saved robot day; vitest timeline maths |
| M10 | **Places plus the nav task panel** (twin nav lane, N1) | twin session with `$ROPLAY_NAV`; pytest place refusal events |
| M11 | **Rally panel, Factory ingest / teleop, one theme** | rally twin (`play_rally_robot.py --twin` summary); teleop synthetic client; CSS test (`test_console_css.py`) |

All of this is twin and fake-data work. The robot checks (dead-man from the new page, a real fault and clear, a real drive) go into the batched robot day (`robot-testing-batched`).

**Done 12-13 (chain step m0, branch `console-v2`; report `~/roplay_agents/console_m0_REPORT.md`):**
- **M0** `11c4958`: event spine (`console/events.py`): refusal / command / state / owner / lease events to every page,
  the last 200 in the hello, `$ROPLAY_DATA/events/YYYYMMDD.jsonl` on one writer thread. `refuse()`, START / GO, base
  DRIVE, bench PLAY / CLEAR and a failed play are on it. Lease with force-take (STOP / PAUSE / END from any page).
- **M1** `9c1102b`: chrome v2 (`ui/Chrome.tsx`, `ui/chrome.css`, `lib/chrome.ts`, `rules.ts` primaryAction /
  escStops / pauseOn): STOP (Esc) + PAUSE (Space) + one primary, state line, health / owner / control chips, REAL in
  violet (remembered), toasts with the fix, Activity drawer (`). System is labelled Robot.
- **M2** `adbb72c`: Robot → Settings (speed mode, ready_plans, nav_speed, contact read-back, start pose, brain,
  voice; Setup → Advanced removed) and the Running-with strip; `nav_speed` reaches the session as `$ROPLAY_NAV_SPEED`.
- Not yet: the other g1 refusal sources (voice tools, arm `last_refused`, rehearsal explain, nav, rally), `seq` on
  motion commands (g6), the pressed button's inline reason, contact on/off (Q20, needs the robot).

**Done 12-13 (chain step m3, branch `console-v2`; report `~/roplay_agents/console_m3_REPORT.md`):**
- **M3** `baf5677`: FaultWatch (`console/faults.py`, `faultdesk.py`): the robot's faults (`g2/vendor_faults.py`, one
  structured reader shared by the feed, the console and the clear) as ISA-18.2 alarms (new / acked / gone-not-seen /
  normal), ack and shelve (15/60/240 min) from any page, NoData after 3 s; pushed as each feed report arrives (no
  polling); the vendor's glog tail (fault_manager, mc_hal_app, hal_lowerlimb) read when the first page opens after a
  gap (Q16). Faults chip (flashing while new, louder after 2 min), WebAudio chime (Q6), fault toasts, the fault drawer
  and the list on Robot → Health. Fake-fault injection: `feed.py --fake --fake-fault` / `$ROPLAY_FAKE_FAULT`.
- **M4** `21fe83b`: the guided Clear fault (`g2/fault_clear.py`: clear_hal_error → read back → clear_motion_control_error
  → read back, its own interlocks, the motion lock held for the clear) behind the console's interlocks (gate at STOP,
  nothing holds the arm, fresh report, no e-stop pressed, page has control), its steps live on every page; contact
  detection ON / OFF from Robot → Settings (Q20: `vendor_safety on | off`, read back, logged, only at START / STOPPED).
- Not yet: the robot-day checks of both (the vendor log's names and line shapes, a real trip cleared from the
  console), a debounce for a chattering fault, the fault list kept across a console restart (the day file has it).

**Done 12-14 (chain step m5, branch `console-v2`; report `~/roplay_agents/console_m5_REPORT.md`):**
- **M5** `3055f2a`: the Session stepper (`pages/setup/Setup.tsx`, `lib/session.ts`): ① Robot ready ② What & who ③ Runs
  with ④ Start, a fix per row (a command that moves nothing / a held safety key / a page / the fault list / a side
  sheet), "Fix all safe items" (only fixes that move nothing), scenario and persona as side sheets; GoBar and Preflight
  gone (Start is the chrome's one primary). Retry from the failed step (`flow.py`, `golive {retry}`): the failed
  attempt's own picks, RESET kept when the gate stayed at START (GO checks the pose again), the failed attempts kept
  beside it; the primary reads "Retry from <step>". Pages load on a plain state update (React.lazy's Suspense never
  committed on a page opened straight from its link). `server.py --fake-voice` + `console_ui_check --session`.
- **M6** `09fdb93`: Skills v2: a skill opens at what the robot uses now (its speed setting, from where it stands, its
  latest look; a change reads "custom: not what the session uses"); rehearsals persist (`$ROPLAY_DATA/bench/runs/`,
  read back at start; Play's checks unchanged: same spec, same manifest bytes, at most 15 min); the status matrix
  (`GET /bench/status`: newest rehearsal with its age apart from pass/fail, last play); Play on robot is a 1 s hold;
  the ClearBox and the "space is clear" tick are gone. `console_ui_check --skills` (incl. a console restart).
- **M6b** `e0fbc33`: skill sets (`roplay/skillsets.py`, `console/skillview.py`, `pages/setup/SkillSets.tsx`): ids
  `<kind>:<name>`, scenario allow ∩ persona allowlist (default nod, wave, thinking, bow, rest) ∩ what can run now; the
  social session offers ONLY that set (act enum, nav tools, places) and refuses a call outside it as a refusal event
  (source brain, fix "add X to the … skill set"); the set is handed to the voice process at Start (`--skill-set`);
  Session drawer with cards, inline tape preview, Add / Remove, "not watched"; reverse link on Skills.
  `console_ui_check --skillsets`.
- **Prefill measured** (`scripts/brain_prefill_bench.py`, the social brain's real prompt and tools, Qwen3-4B-Instruct
  bf16 on this desk's RTX 5090, median of 30): 4 / 12 / 25 clips with `act` = 349 / 438 / 567 tokens, 22.8 / 26.0 /
  32.3 ms; +3 nav tools = +216 tokens, +9.5 ms. **Per extra gesture: 10.4 tokens, 0.45-0.49 ms here, ~2.7 ms on the
  Thor; per extra tool: 72 tokens, 3.2-3.4 ms here, ~18.7 ms on the Thor** (Thor = tokens × 0.26 ms, its measured
  Edge-LLM rate; paid when the prefix is not cached: the session's first turn and after the list changes).

**Done 12-14 (chain step m7, branch `console-v2`; report `~/roplay_agents/console_m7_REPORT.md`):**
- **M7** `3fc2b5b`: the Cmd-K / Ctrl-K palette (`cmdk` 1.1.1, `ui/Palette.tsx`, its own chunk loaded on first open; not a
  modal: the chrome stays clickable, Esc is still STOP whenever something moves) from a pure action registry
  (`lib/actions.ts`): pages, settings (each opens its one control), views, safe robot actions (STOP never blocked, PAUSE,
  LOOK NOW, Clear fault, control) and a danger zone of motion holds (the safety keys' own slots, Start session / Retry,
  Play a rehearsed skill as a held `skill_play` the bench checks). One keymap table (`lib/keymap.ts`) draws the `?`
  sheet and is tested for clashes: L = Live (O kept), K = Skills, Robot's log level moved L → V.
  `console_ui_check --palette` drives it with real key presses.
- **M8** `3d490df`: task-driven Live (`lib/task.ts`, `lib/layouts.ts`, `pages/operate/Operate.tsx`, `TaskCard.tsx`): talk /
  pick / gesture layouts set by the task (a voice tool, a skill play, the session's scenario; idle = the next
  session's), a pushed layout held 6 s, pinnable (shown as pinned, with what the task would show); the task card with a
  sticky refusal card (until this page's next command or Dismiss); refused / failed voice tools are refusal events
  (`console/taskdesk.py`, source `tool`); the camera strip asks only for the layout's cameras; Live is `#live`.
  `console_ui_check --live` with `fake_live`.
- Not yet: arm `last_refused` and the rehearsal explain as spine events (they show on the pick card only), the gesture
  card's way in / clip / way out (no phase data in `skill_progress`), nav and rally layouts (M10, M11).
- Not yet: skill sets enforced in the table / counter / rally sessions (only the social session reads them), places in
  the drawer (the session knows its map only once it runs), the twin-run preview at the session's speed in the drawer
  (it plays the saved tape), the robot-day checks.

**Done 12-14 (chain step m10, branch `console-v2`; report `~/roplay_agents/console_m10_REPORT.md`):**
- **M10** `49d0cf1`: Places (P) + the Nav Live layout. The twin nav lane and the console talk through a status file and a
  command inbox on tmpfs (`navigation/nav_link.py`: 5 Hz while driving, 1 Hz idle; a closed gate stops the base below the
  tools; a command from before the lane or older than 2 s never runs); `console/navdesk.py` (`GET /nav/map` = the twin
  venue until relocalisation is checked, Q34; `nav_go` / `nav_follow` leased, `nav_stop` from any page, `place_teach` /
  `place_forget`; refused with why and fix: real arm has no driver, no lane, busy, gate, unknown place; the lane's own no
  and a blocked drive are refusals too; owner chip `nav: …`); places taught by clicking the map (drag to aim) or by voice,
  kept per map in `$ROPLAY_DATA/places/`; hold-to-go, Follow me, Stop base, the step pad kept (Q35-37); Robot → Settings →
  Navigation on / off. A base job pushes the Nav layout (the map over the world). `console_ui_check --places` (real twin lane).
- **M11a** `f9b4d27`: the Rally Live layout (stages started by script, Q39): from above and the side, the ball's flight,
  its prediction, the planned stroke, the paddle; the person watch, the clearances, the pass lines live then the newest
  runs (`summary.json`, read only); `g2/rally_status.py` is the publisher contract (the stage-script hook is a proposal in
  the report: rally code not edited); NOT PASSED / a rally-gate refusal is a refusal event. `--rally` with `fake_rally`.
- **M11b** `687d409`: Factory Run / Retry from the failed stage / Re-run a stage / Cancel (Q40;
  `console/factorydesk.py`: the factory's own CLI at nice 10, one at a time, SIGTERM then SIGKILL, refused on the Thor).
  `--factory`.
- **M11c** `065db74`: one calm dark-grey theme on every page (Q43, ISA-101); Navigation's control on Robot → Settings.
- Not yet: the vendor map / relocalisation / dock (robot), Follow in sessions (no person source), the rally hook in the
  stage scripts and console-started stages, factory new-job / intake / teleop / episodes, `seq` on motion commands, M9 Runs.

**Done 12-14 (chain step m9, the last; branch `console-v2`; reports `~/roplay_agents/console_m9_REPORT.md` and
`~/roplay_agents/console_FINAL_REPORT.md`):**
- **M9** `fef18ba`: Runs (U), minimal (Q30-33). Every saved run of the last N days by the console's day: sessions
  (`sessions/*.log`, a4 table records), picks (a1, a4/picks + `.traj.json`), plays on the robot (`bench/plays.jsonl`), rally
  stages (`ping_pong/*/summary.json`), faults (the event day files) and other run logs; listed stat-only. One run on one
  time cursor: our three.js replay (the measured arm, else the rehearsal; the flange's path, the plan's beside a real run;
  the scene), the timeline's marks (events, warning lines, notes), drag / play / ← → mark to mark, what was said and done
  around the cursor, the run's own record. Notes at the cursor in `$ROPLAY_DATA/review/notes.jsonl` (no lease: they move
  nothing). `console/runsdesk.py`: `GET /review/list`, `GET /review/run`, `POST /review/note`; read only, nothing polls.
  `console_ui_check --runs`.
- Not yet: the 1 Hz health record per session (Q33 b: nothing records it), the episode view on the cursor (Q42: no
  episodes yet), plots (joint speed against the cap), several timelines (wall clock vs the arm's own clock: a pick's events
  are placed by wall clock from the log's start, the arm by its own), a link to a time (`?t=`).

**Done 12-14 (chain step polish: the Mac's dogfood findings; report `~/roplay_agents/console_polish_REPORT.md`):**
- `090c7b3` items 1-8: chips never cut a word (whole-word forms per chip + a priority, `lib/fit.ts` / `ui/useFit.tsx`;
  Running-with on its own row; the UI check fails on a cut chip at every size); "Setup" / "Go live" wording; a stale fault
  report is NO DATA (the last report rides the 1 Hz health message as `faults_at`); one refusal in one place (no toast
  for what Live's sticky card shows); toasts docked where no control is (the world's top-left on Live, bottom-left
  elsewhere; a refusal toast closes on this page's next command or after 8 s); plain labels with units, "—" for unknown;
  skill cards unavailable in context grey with their real reason (`rest` needs a saved start pose; the catalog follows
  the console's Navigation setting); Rally counts (this rally's hits, best today, returns / balls today, last miss) from
  summary.json `points`, a live `score` proposed in the publisher contract; no stage named by the console.
- `d48a44e` item 9, dogfood: NOT READY on a robot fault at START; MOVING while the base drives; a live session's Session
  page not "to fix"; the session tag whole; persona names; "cap now"; a link to one setting scrolls to it; the chrome is
  checked in every journey screenshot of every UI check mode.

---

## (j) Questions for the user

Each question has 2-4 options and **R** = my recommendation.

### Chrome and safety (always visible)
1. **STOP semantics on the page.**
   - (a) One red button: tap = PAUSE (resumable), hold E = STOP (latched). This is today's model, relabelled.
   - (b) Two buttons, PAUSE (amber) and STOP (red, latched).
   - (c) Tap = STOP (latched) always; pause only by voice or the palette.
   - Trade-offs: (b) is the clearest, (c) is the safest but costs a RESET every time.
   - **R: (b)**, with Space = PAUSE and Esc = STOP.
2. **The three A/B/C slots whose meaning changes by state vs one primary action plus STOP.**
   - (a) Keep the three slots.
   - (b) STOP plus one primary button (e3), with the rest in the palette.
   - **R: (b)**: one obvious path. RESET and END stay on keys R and E.
3. **What the "Running with" strip shows.**
   - (a) Always: arm, speed, contact, persona/scenario, library.
   - (b) Only while a session is live.
   - (c) Collapsed to icons, expanding on hover.
   - **R: (a)**: no hidden state, one line.
4. **Several pages open (two laptops).**
   - (a) Any page may command; show the count (today).
   - (b) Lease: one operator page commands, others watch and can request control (request-and-accept); STOP works from any page.
   - (c) Lease with force-take.
   - **R: (c)**, with STOP and PAUSE allowed from every page.
5. **Should scripts run over ssh (rally, vendor_safety) show as the owner?**
   - (a) Yes, by reading the motion lock owner.
   - (b) Only console-started work.
   - **R: (a)**.
6. **Sound.**
   - (a) None.
   - (b) A chime for unacknowledged faults and refusals.
   - (c) Spoken alerts through the laptop.
   - **R: (b)**, faults only.

### Live (Operate)
7. **The default Live layout.**
   - (a) Today's: world, conversation, cameras.
   - (b) Task-driven layouts the mode pushes (talk, pick, nav, rally).
   - (c) A fixed layout plus a task panel.
   - **R: (c)** first, then (b).
8. **User-arranged panels.**
   - (a) Resizable splits only (today).
   - (b) Full docking (dockview), with named layouts saved per laptop.
   - (c) Named layouts shared in the repo.
   - Trade-off: (b) is flexible but adds clutter risk.
   - **R: (a)** plus a few named presets.
9. **The refusal card in Live.**
   - (a) Toast only.
   - (b) Toast plus a sticky card in the task panel until the next action.
   - (c) A modal.
   - **R: (b)**.
10. **Intervention cards** ("Which item did you mean? [A] [B]").
    - (a) Yes, the operator can answer for the robot.
    - (b) No, the voice handles it.
    - (c) Later.
    - **R: (c)**: needs brain hooks.
11. **Cameras.**
    - (a) The strip under the world (today).
    - (b) Picture-in-picture inside the world.
    - (c) A tab beside the conversation.
    - **R: (a)**.
12. **The "demo" density** (big buttons, few panes) for audiences vs an engineer view.
    - (a) One density.
    - (b) A toggle.
    - **R: (b)**, if demos are driven from a visible screen.

### Session (Setup)
13. **Session flow.**
    - (a) A stepper page (Robot ready → What & who → Runs with → Start).
    - (b) Keep the tabs plus GoBar.
    - (c) A one-screen card with everything.
    - **R: (a)**.
14. **REAL vs Twin.**
    - (a) A toggle on the Session page that resets on reload (today).
    - (b) Remembered, but the chrome shows REAL in red at all times.
    - (c) A separate "REAL" confirm at GO.
    - **R: (b)**.
15. **Auto-fix in preflight.**
    - (a) Buttons per row; the operator clicks each.
    - (b) One "Fix all safe items" (start the LLM, etc.); motion items (RESET) still held separately.
    - **R: (b)**.

### Faults and recovery (Robot)
16. **Watching faults with no page open.**
    - (a) Only while a page is open (feed.py; free).
    - (b) An always-on tiny reader on the Thor (about +7 % of a core for `Robot()`, `console_plan.md:27-28`).
    - (c) On page open, read the vendor's fault log for what happened while closed.
    - **R: (c)** now, and (b) if (c) can't see past faults.
17. **The in-console Clear fault.**
    - (a) A guided two-step clear with read-backs, interlocked (gate at STOP, no lock holder).
    - (b) A single button that runs both.
    - (c) Show the command to run over ssh.
    - **R: (a)**.
18. **Fault lifecycle.**
    - (a) ISA-18.2: unacknowledged / acknowledged / cleared-unseen, plus shelve with expiry.
    - (b) Simple active/cleared list.
    - **R: (a)**.
19. **Escalation.** An unacknowledged fault for more than N minutes:
    - (a) Nothing more.
    - (b) Louder in the UI.
    - (c) A message to Slack or phone.
    - **R: (b)**, (c) later.
20. **Vendor contact detection on the console.**
    - (a) Read-back only.
    - (b) Read-back plus on/off (MEDIUM) from Robot → Safety, logged.
    - **R: (b)**: it is the vendor's own layer and a precondition for vendor-limit plays.

### Settings (Robot)
21. **Where settings live.**
    - (a) All on Robot → Settings, with chips linking there.
    - (b) Each next to where it's used (speed on Skills, etc.).
    - (c) Both: one source, mirrored controls.
    - **R: (c)**.
22. **Speed mode control.**
    - (a) A setting (operator / near) changed any time between sessions.
    - (b) Chosen at each session start.
    - (c) Plus a per-play override on Skills.
    - **R: (a) + (c)** (an override shown as "custom").
23. **Apply timing.**
    - (a) Settings apply at the next session only.
    - (b) Some live (volume, speed for the next motion).
    - **R: (b)**, each labelled with when it applies.

### Skills (gestures → robot)
24. **Skills default view.**
    - (a) Exactly "what the robot will use now" (where it stands, current speed mode, vendor limits); custom settings under Advanced.
    - (b) Today's free sliders.
    - **R: (a)**.
25. **Rehearsal persistence.**
    - (a) On disk, keyed by spec plus manifest hash; valid until the robot moves or the manifest changes.
    - (b) In memory (today).
    - **R: (a)**.
26. **Versions per gesture.**
    - (a) Show only the one each consumer uses, with older versions hidden under About.
    - (b) Show every version as its own row.
    - **R: (a)**.
27. **The "space is clear and I am at the stop" tick before Play.**
    - (a) Keep it on every play.
    - (b) Once per session.
    - (c) Drop it; the 1 s hold is the confirmation.
    - **R: (b)**.
28. **Gesture libraries per use** (talk session, twin lanes, vendor clips).
    - (a) One shared library with per-use flags.
    - (b) Separate named libraries.
    - **R: (a)**.
29. **Remove ClearBox entirely**, or keep it behind `require_clearance`?
    - (a) Remove the UI.
    - (b) Keep it hidden unless the setting is on.
    - **R: (b)**.

### Runs (review)
30. **What counts as a run in the list.**
    - (a) Sessions only.
    - (b) Sessions, picks, plays, rallies, faults as separate kinds.
    - (c) A day timeline.
    - **R: (b)**, grouped by day.
31. **Replay engine.**
    - (a) Our three.js world with a shared time cursor.
    - (b) Embed the Rerun web viewer for deep dives.
    - (c) Both: ours first, "open in Rerun" for depth.
    - **R: (c)**.
32. **Annotations.**
    - (a) The operator can add notes on the timeline (saved on the Thor).
    - (b) Read-only.
    - **R: (a)**.
33. **Data kept.**
    - (a) What exists today (logs, picks, traj).
    - (b) Also record the event spine plus 1 Hz health per session.
    - (c) Also low-rate camera frames.
    - **R: (b)**; (c) costs disk and Thor CPU.

### Places (navigation)
34. **The map source in the UI.**
    - (a) Vendor SLAM map plus our places.
    - (b) LiDAR-only local view (today) until reloc works.
    - **R: (a)** once relocalisation is checked on the robot, (b) until then.
35. **Where "go to place" lives.**
    - (a) Voice only, with the console showing state.
    - (b) Voice plus console buttons (hold to go).
    - **R: (b)**.
36. **Teaching places.**
    - (a) Voice "remember this".
    - (b) Click on the map.
    - (c) Both.
    - **R: (c)**.
37. **Is the manual step pad still needed** once go_to exists?
    - (a) Keep it under Places.
    - (b) Remove it.
    - **R: (a)**.

### Rally (ping pong)
38. **Where the rally console lives.**
    - (a) A Rally task panel in this console, which robot 2's console also runs.
    - (b) A separate rally page.
    - (c) Leave it in the terminal.
    - **R: (a)**.
39. **Robot-day stages (`play_rally_robot.py`).**
    - (a) Started from the console with pass lines live.
    - (b) Script-started, with the console only showing.
    - **R: (b)** first (no new motion path), (a) later.

### Factory and ingest
40. **Factory actions.**
    - (a) Read-only (today).
    - (b) Start, retry and cancel jobs from the console (runs on the Mac or desktop, never the Thor).
    - **R: (b)** for twin and GPU jobs.
41. **Teleop session page** (teleop plan §4).
    - (a) Build it in Factory now.
    - (b) Wait for the first collection day.
    - **R: (b)**.
42. **Episode sim view.**
    - (a) Build it on the Runs time cursor once episodes exist.
    - (b) A separate viewer.
    - **R: (a)**.

### Skill sets per persona and scenario (f8)
45. **Generic or split?**
    - (a) One generic skill set (gestures, actions, places, rally) on both persona and scenario, with different roles: scenario = capability, persona = style.
    - (b) Split: gestures → persona, actions → scenario.
    - (c) Scenario only; personas have no say.
    - Trade-offs: (b) is simplest to explain but breaks for an expressive action (a "show off" spin) or a scenario that needs a gesture (point at the bin). (a) costs a little more UI.
    - **R: (a)**.
46. **How the two combine.**
    - (a) Intersection (the scenario allows, the persona can only narrow).
    - (b) The persona overrides the scenario.
    - (c) Union.
    - Trade-off: (a) can never give the brain a tool the situation can't support, for example `pick` with no table.
    - **R: (a)**, with the Session page showing what each side removed.
47. **Allowlist or blocklist on personas.**
    - (a) Allowlist (explicit, safe, new skills stay out until added).
    - (b) Blocklist (new skills flow in automatically).
    - (c) Either, per persona.
    - **R: (a)**, plus a "start from default set" button.
48. **Where it's picked.**
    - (a) A side drawer on the Session page with preview and Add.
    - (b) A dropdown or multi-select in Setup (fast, no preview).
    - (c) A modal.
    - (d) The Factory / Skills page, with "Add to persona/scenario".
    - **R: (a)** as the main path and (d) as the reverse link. No modal (it hides the chrome); no redirect (it breaks the one path).
49. **Defaults for a new skill and a new persona.**
    - (a) A new skill is in no set (opt-in); a new persona gets the safe default set (nod, wave, thinking, bow, rest).
    - (b) A new skill joins every set.
    - (c) A new persona copies its base persona's set.
    - **R: (a)**, with (c) for duplicated personas.
50. **Must the operator watch a preview before adding?**
    - (a) Required: Add is enabled only after the preview has played once at the session's speed.
    - (b) Optional.
    - (c) Required only for skills that move the arms or torso (head-only nods are free).
    - Trade-off: this is a soft "clear by watching". It is not a safety gate, because every play is still rehearsed and checked.
    - **R: (b)**, with the card marked "not watched".

### Look and feel
43. **Theme.**
    - (a) ISA-101 grey (calm, colour only for abnormal), one theme.
    - (b) Dark everywhere.
    - (c) Light / dark toggle.
    - **R: (a)**, in a dark-grey variant.
44. **Command palette scope.**
    - (a) Navigation and settings only.
    - (b) Also robot actions (play wave, go to shelf), each still a server-checked hold.
    - **R: (b)**.

**Done 12-14 night (chain step r3, robot-day hardening; branch `console-v3`; report `~/roplay_agents/console_r3_REPORT.md`):**
- Item 1 `de4921c`: the dead-man's health before START. `console/hbwatch.py`: heartbeat gaps per page, the helper, as the
  gate counts them, and the console's loop lag (last + worst of the last minute, on the 1 Hz lease message); the control
  chip (♥ "worst 100 ms", amber > 250 ms, red >= 500 ms) and the Session page's Robot ready show it with its cause and
  fix. Measured in headless Chrome (`scripts/console_hb_probe.py`): hidden / minimised / long task / 6x CPU / hidden 330 s
  all <= 104 ms; a frozen tab stops the worker and closes its socket (1.3 s). The helper counts while a page was heard
  within 3 s, also one whose socket just closed (a frozen tab's reconnect: 256 -> 101 ms). The page holds a Web Lock.
- Items 2-4 `2c2f19e`: dogfood fixes (Start session in the Session page's sticky title line; compact safety
  buttons under 1300 px; "3 issues"; START not bright during a robot fault; every UI-check mode follows the restored
  A / B / C bar); speed (Live and three.js out of the first load: app chunk 972 -> 301 kB, 292 -> 105 kB gz, the Session
  page interactive 382 -> 273 ms cold over 20 Mbit / 50 ms; LiDAR as int16 mm on request, 586 -> 293 KB/s each; camera
  frames acked by the page, at most 256 KB in flight; `scripts/console_speed.py`); errors (the link banner: gone /
  restarting / restarted / a page from before a deploy, which reloads itself once when nothing moves; the console says
  `bye` on shutdown and its boot + bundle in the hello; `--errors`).
- Not yet: the server-side START refusal on a robot fault (a proposal in the report), the robot model's 1 MB on a cold
  Live, coalescing the 1 Hz /ws messages (8 msg/s: not worth it).

---

## (k) User decisions (12-13 grill)

These are the user's answers. Where a question wasn't asked, the recommendation (R) stands, with the overrides listed below. The plan above is read through this section: where they disagree, this section wins.

**Asked:**

| Q | Decision |
|---|---|
| 45 Skill model | **Generic**: one skill list (gestures, actions, places, rally) on personas and scenarios; scenario = capability, persona = style |
| 46 Combine | **Intersection**: the scenario allows, the persona narrows; the Session page shows what each side removed |
| 48 Where picked | **Session drawer** with chips, an inline sim preview and Add; reverse link "Add to persona/scenario" on Skills |
| 50 Watch first | **Optional**; the card is marked "not watched" (not a safety gate: plays are still rehearsed and checked) |
| 1 STOP | **Two buttons**: PAUSE (amber, Space) and STOP (red, latched, Esc) |
| 2 Primary | **STOP + one primary action per state** (e3); the rest in the Cmd-K palette |
| 4 Two pages | **Lease with force-take** (logged); STOP and PAUSE from every page |
| 43 Theme | **Calm dark grey** (ISA-101): colour only for abnormal states |
| 13 Session | **Stepper**: Robot ready → What & who → Runs with → Start, a fix per missing item |
| 14 REAL/Twin | **Remembered across reloads; NOT shown in red.** The user: red mixes up with the stopped / paused / fault states. Use a distinct non-alarm indicator (for example a "REAL ROBOT" label or icon in a neutral or other accent that no state colour uses) |
| 7 Live | **Task-driven layouts** now: the task (talk, pick, gesture, nav, rally) sets the whole Live layout, not a fixed layout plus a panel |
| 12 Density | **One density**: no demo mode |
| 17 Clear fault | **Guided two-step** with read-backs; server interlocks (gate at STOP, lock free) |
| 16 Fault watch | **Read the vendor fault log on page open**; an always-on reader only if the log can't show past faults |
| 21 Settings | **All in one place** (Robot → Settings), no mirrored controls; the "Running with" strip links there |
| 27 Play tick | **Drop it**: the 1 s hold is the confirmation |
| 30 Runs list | All kinds, grouped by day. **The Runs page is low priority** (the user doesn't use review much yet): build it last, minimal. Its purpose: debugging what happened (a fault, a refusal, a bad pick), and the record that turns real runs into twin and data improvements |
| 31 Replay | **Ours only** (our three.js world plus a time cursor); no Rerun for now |
| 38/39 Rally | **A task layout in Live, stages started by script** at first; console starting later |
| 40 Factory | **Start, retry and cancel** twin / GPU jobs (Mac or desktop, never the Thor) |

**Not asked (R stands, with these overrides):**
- **Q8:** no docking (task-driven layouts cover it).
- **Q22:** the speed mode is a Robot → Settings setting only (no per-play override, since settings live in one place).
- **Q29:** remove the ClearBox UI entirely (the user removed the clear system; skill sets replace it).
- **Q3:** "Running with" is always shown.
- **Q5:** ssh scripts appear as owner.
- **Q6:** a chime for unacknowledged faults only.
- **Q9:** a toast plus a sticky refusal card.
- **Q10:** intervention cards later.
- **Q11:** a camera strip.
- **Q15:** "Fix all safe items".
- **Q18:** ISA-18.2 fault lifecycle.
- **Q19:** louder in the UI.
- **Q20:** contact detection read-back plus on/off, logged.
- **Q23:** live settings labelled with when they apply.
- **Q25:** rehearsals persisted on disk.
- **Q26:** one version per consumer shown.
- **Q28:** one library with per-use flags.
- **Q32:** annotations.
- **Q33:** event spine plus 1 Hz health.
- **Q34:** vendor map once relocalisation is checked.
- **Q35:** voice plus hold-to-go buttons.
- **Q36:** teach places by voice and by clicking the map.
- **Q37:** keep the step pad.
- **Q41:** teleop page waits.
- **Q42:** episode view on the Runs cursor.
- **Q44:** the palette includes robot actions (server-checked holds).
- **Q47:** persona allowlist.
- **Q49:** a new skill is in no set; a new persona gets the safe default set; a duplicated persona copies its base.

**Milestone order after these decisions:**
1. M0–M2
2. M3–M4
3. M5, M6, M6b
4. M7–M8 (task-driven Live)
5. M10–M11
6. M9 Runs last, minimal

**Decided 12-14 (the user did not object to what was built; recorded by chain step r3):**
- m3 1-7: the clear needs the gate at STOP; Clear fault and contact on/off need control, ack and shelve don't; a shelved
  fault silences but Clear fault stays offered while reported; the chime every 30 s, louder every 10 s after 2 min, no
  mute; contact ON/OFF a 1 s hold at START / STOPPED, OFF without a second confirm; the first vendor-log look back 1 h;
  the health chip leaves the robot's faults to the faults chip.
- m5 1-7: the safe default set narrows every persona until one ships its own; persona lists cover tools and places too;
  social = every gesture, cleanup / fast_food / ping_pong their tools and places; Retry uses the failed attempt's picks;
  "Fix all safe items" only runs what moves nothing; Add from Skills targets the next session's persona, "not watched";
  skillset_edit needs no control.
- Polish: `rest` needs a saved start pose; refusal toasts close on the next action or after 8 s; Running-with keeps its
  own row.
