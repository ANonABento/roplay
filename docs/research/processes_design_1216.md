# Processes for the brain, and one set of words (design, 2026-12-16)

Branch `processes-design` (off `g2-runtime` 037c7d5). Docs only: no code changed, nothing ran on the robot or the
Thor. Every claim about today's code cites file:line on that commit. Numbers come from docs already in the repo;
anything nobody measured says "not measured".

The words agreed with the user on 12-16:

| word | what it is | ends how | today's examples |
|---|---|---|---|
| **call** | starts, finishes, returns a receipt | by itself, with a receipt | `fetch`, `pick`, `order`, `act(wave)` |
| **process** | starts, keeps running until stopped or done | stop, done or failed; then one receipt | follow, the glance, a ping-pong rally |
| **routine** | a script of calls and processes, kept as data | when its last step ends | `configs/routines/fetch.yaml` |

A process is a **watch** (it only senses) or a **control** (it moves body parts).

---

## 1. Summary

1. The brain today only knows **calls**. A tool call blocks the turn until its receipt comes back
   (`brain.py:498-502`). Long-running things exist, but each one is wired by hand. They include the glance thread,
   nav jobs, the gesture runner, the idle breath, and the rally point loop (section 2b).
2. Two pieces of today's code already behave like processes. `NavTools` runs a job on its own thread with a cancel
   event, returns a receipt at once, and says its end line off the turn (`nav_tools.py:1-12`, `:307-343`). The
   social state block shows one line for a running drive (`session_live.py:184-194`). The design generalises
   these two.
3. **Process interface.** It has a kind (watch or control), parts held, a budget, start(args), stop(reason), a
   one-line status, and events. Each event carries a **wake** flag. When the process ends it gives one receipt.
4. **Process manager, one per session.** It keeps the table of running processes and does start, stop and status.
   It hands out body-part locks, reusing the one-mover lock, the head owner and the body lane's
   substitute/defer rules. It keeps a CPU/GPU/rate budget for each process. It switches between two modes,
   **conversation** and **control**. Proposal (flagged): at most one controller at a time, plus watches that fit
   the budget.
5. **Brain integration.** The state block gets one line per running process. A wake event starts a brain turn,
   built like today's sight turn (`sight.py:159-200`). Other events wait for the next turn. The brain gets three
   new tools: `start`, `stop` and `status`.
6. **Safety.** Nothing gets weaker. Controllers cannot be rehearsed, so they run under the registry's per-tick
   guard (`GuardedRobot`, `registry.py:117-145`) plus the backend's gate, dead-man and one-mover lock. Stop words
   and console STOP kill controllers directly, with no LLM involved. Today's stop path already works this way
   (section 3.6).
7. **Talking during control** is possible but costs GPU. Our side of the Thor is 3 CPU cores
   (`pp6_thor_cores.md:8-11`). Ping pong alone is estimated at 2.5-3.5 of them (`pp6_thor_cores.md:47-49`, from Mac
   numbers). Control mode therefore drops the glance, shortens replies and keeps only ASR, the stop path and the
   brain's wake turns.
8. **Vocabulary:** tool / skill / action / gesture -> **call** (an action is a call with a success check; a gesture is
   a call with no goal); sense / lane -> **process**; skill set -> **allow list**; manifest `kind: scripted|policy`
   -> `how: planned|learned`. Old names keep working through aliases, as `load_persona("slacker")` does
   (`persona/__init__.py:16`, `:25`).
9. **Migration.** M0 wraps today's long-running things as processes with no change in behaviour. Later
   milestones add the state lines, the stop routing, the brain tools, controllers, and then the renames. Each
   milestone ships alone and is gated by the scorecard plus the benches that match it.
10. Some things I found in the code bear on the design. The interrupt sorter (`orchestrator/next/sorter.py`) is
    twin-only and not wired live. The live stop-without-LLM path is `loop.is_stop` / `job_interrupt` and the
    reflexes. GuardedRobot refuses base commands and caps any run at 600 s. TripWatch only runs inside pick spans
    and gestures. Details are in section 8.

### Target plumbing (one screen)

```
 mic -> VAD -> streaming ASR --+--> STOP PATH (no LLM): is_stop / job_interrupt ------------+
                               |      (always on, every mode)                               |
                               v                                                            v
                         speech turn                                            ProcessManager.stop_controllers()
                               |                                                + RealG2 reflex / gate STOP
                               v                                                            ^
  +----------------------- BRAIN (decider) ------------------------+     console STOP ------+  (motion_gate.stop,
  | state block: world, to-do, + one line per running process      |                          read every tick)
  | tools: today's calls  +  start(p, args) / stop(p) / status(p)  |
  +---------^-----------------------------+------------------------+
            | wake event -> a wake turn    | calls / start / stop
            | (like a sight turn)          v
  +---------+------------- PROCESS MANAGER (per session) -----------------------------------+
  | table: name | kind | parts held | budget | status line | started | events              |
  | locks: arms / head / torso / base / grippers  (one-mover lock, HeadOwner, body lane)   |
  | mode: CONVERSATION  <->  CONTROL (controller first; brain = wake turns + short replies)|
  +-----+--------------------+--------------------+--------------------+-------------------+
        | watch              | watch              | control (<= 1)     | calls still run
        v                    v                    v                    v (if their parts are free)
   glance / ball eye    "watch for X"        rally / RLDX wipe /   fetch, act(wave) ...
   pose watcher         person watch         follow / explore
                                                  |
                                                  v
                              GuardedRobot (monitor) -> RealG2.servo (range, speed, link, gate,
                              dead-man, one-mover lock, reflex) -> robot
```

---

## 2. Today, as built

### 2a. Every call (what the brain can call by name)

| call | defined | runs | kind by the new words |
|---|---|---|---|
| `look`, `go_to`, `pick`, `place`, `discard`, `hand_over`, `recall`, `order`, `fetch`, `say`, `act` | `TOOLS`, `orchestrator/tools.py:103-123` | `ToolBox._call` (`tools.py:255-`) on the `Skills` backend (`tools.py:63-86`) | `fetch` is a routine in code (`tools.py:119` "Routine: ..."). `act` is a gesture call (cosmetic: `COSMETIC_TOOLS`, `tools.py:52-54`). `order`, `recall`, `say` are bookkeeping calls. The rest are action calls |
| the job's own no-argument actions | scenario `job.actions` (`persona_role_scenario.md:46`), added at `tools.py:155-156` | `skills.do(name)` (`tools.py:269-273`) | action calls |
| `go_to`, `follow`, `remember_place`, `come_back`, (`find`, `pass_me`, `go_around` behind switches) | `nav_specs`, `runtime/navigation/nav_tools.py:68-99` | `NavTools.call` (`nav_tools.py:162-178`); all but `remember_place` return at once and run off the turn | **already processes**: `go_to`, `follow`, `find`, `come_back`, `pass_me`, `go_around` |
| `play_point`, `play_rally`, `rest` | `rally/toolbox.py:129-134` | `RallySkills` (`toolbox.py:37-`); the 100 Hz point loop runs **inside** the call on the brain thread (`rally/live.py`, no thread of its own) | `play_rally` is a control process run as a blocking call |
| registered gestures (wave, nod, bow, ...) | manifests in a folder outside the repo: `~/roplay_data/gestures/registry_modular_core*` (`configs/social/sight.yaml:13`, `configs/social/session.yaml:48`) | through `act(clip)`; real robot: `RealGestures` (`runtime/g2/real_gestures.py:119`) via `GestureRunner` off the turn (`social/gesture_runner.py:1-22`) | gesture calls (short-lived, played off the turn) |
| manifest skills `planner_pick`, `planner_place`, `pick_rldx` | `configs/skill_manifests/*.yaml`; schema `skills/manifest.py:162-199` | `SkillRegistry.run` (`skills/registry.py:624-699`), used by the factory gate and twin code only, not by a live session | action calls (`pick_rldx` is `kind: policy`, `safety.mode: monitor`) |

### 2b. Every continuously running thing

"Brain today" says how the thing reaches the decider now.

| # | thing | file | started by / session | owns | stops | brain today |
|---|---|---|---|---|---|---|
| 1 | **Glance (sight lane)**, thread "sight", 10 Hz tick, at most one glance per 2 s | `voice/sight_live.py:58-94`; tick `orchestrator/sight.py:442-490`; gate `social/near_gate.py:273-303` | `sight_live.attach` (`sight_live.py:134-136`) from social `session_live.py:452-453` (on by default, `configs/social/session.yaml:17`); table only with `ROPLAY_SIGHT=1` (`table_live.py:493-495`) | head camera reads (`runtime/g2/head_feed.py:107-167`); the head **only when free** (`head_owner.py:180-211`); shares Edge-LLM with the decider, about 36 % of GPU at K=3 every 2 s, estimated (`glance_policy.yaml:9-10`) | `SightLive.stop`, join 2 s (`sight_live.py:90-94`) | a **sight turn**: `Brain.see` -> `sight.see` (`sight.py:159-200`): state + frames, at most 1 call, `act` only (`sight.yaml:36-37`), one text line kept in history. A lock keeps sight and speech turns apart (`sight_live.py:63-75`) |
| 2 | **Gesture runner**, thread "gesture-runner", alive while its queue has work | `social/gesture_runner.py:37-185` | `defer_gestures` (`session_live.py:272-278`), `submit` (`gesture_runner.py:77-93`) | whole body per the gesture's parts; one gesture at a time | `stop(why)` (`gesture_runner.py:105-117`); `close` (`:128-134`) | receipt "started / queued" at once (`session_live.py:253-261`); end hook may say an apology (`session_live.py:139-171`); state line "moving (a gesture is playing)" (`session.yaml:146-148`) |
| 3 | **Gesture pre-rehearsal**, nice 10 | `social/gesture_seam.py:67-157` | `gesture_seam.attach` (`:189-192`) from `session_live.py:455-456`; table `voice/table_gestures.py:95-96` | CPU (twin rehearsals) | `stop()` (`gesture_seam.py:104-108`) | none (warms a cache) |
| 4 | **Idle breath**, thread "idle-layer", 0.1 s poll, nice 10 | `social/idle_layer.py:62-341` | `idle_layer.attach` (`:344-384`) from `session_live.py:479-481`, real player only | torso + head; claims the head as "idle" (`idle_layer.py:275`) | `close` (`:167-172`) | none; yields the body to gestures (`idle_layer.py:135-159`) |
| 5 | **Nav job**, thread "nav <name>" per go_to / follow / find / come_back / pass_me | `runtime/navigation/nav_tools.py:307-343` | `NavTools.call` from `SocialToolBox._call` (`session_live.py:91-97`); wired by `social/nav_lane.py:184-247` (`ROPLAY_NAV`; real also `ROPLAY_NAV_REAL=1`) | the base. On the real arm `base_busy` blocks arm and torso moves (`nav_lane.py:238-239`, `real_g2.py:775-777`). `find` uses SAM 3 on the GPU (`nav_lane.py:156`) | `NavTools.stop` -> cancel event (`nav_tools.py:144-152`); the real loop wakes within 50 ms (`real_nav.py:718-723`) | receipt "On my way..." at once (`nav_tools.py:192`); end line said off the turn (`nav_tools.py:331-333` -> `say_aside`, `session_live.py:156-171`); state line `body_driving` (`session_live.py:186-190`, `session.yaml:110`); counted as a job for barge-in (`session_live.py:130-137`) |
| 6 | Nav pose watch "nav-pose", 10 Hz | `real_nav.py:167-203` | `RealNavDriver.__init__` (`real_nav.py:503-516`) | GDK pose reads | `driver.close` (`real_nav.py:538-542`) | indirect (the pose) |
| 7 | Twist watchdog "nav-twist-watchdog" | `real_nav.py:312-356` | per drive / follow | base velocity: sends zero if our loop stalls 0.15 s | `close` (`:353-356`) | none (a safety net) |
| 8 | Nav console link "nav-link", 10 Hz | `runtime/navigation/nav_link.py:180-200` | `nav_lane.py:218-220` with `ROPLAY_NAV_LINK=1` | can start go_to / follow from the console | `close` (`nav_link.py:185-188`) | none: console drives bypass the brain and the allow list (`nav_link.py` ~229-239) |
| 9 | Follow head (on the follow thread) | `runtime/navigation/follow_head.py:90-161` | `ROPLAY_FOLLOW_HEAD=1`, `nav_lane.py:241` | head yaw via the vendor servo (`follow_head.py:138`): **not** through `RealG2.servo` and not through `HeadOwner` (`follow_head.py:11-15`) | recentre at follow end (`:172-176`) | none |
| 10 | **Rally point loop**, 100 Hz | `rally/routine.py` (`Rally.play_point`) | inside the `play_point` / `play_rally` call, on the brain thread (`rally/live.py:1-15`; no thread) | right arm only (`rally/routine.py:9-12`); twin only, real refused (`rally/live.py:10-14`) | the rally's own stop-word reflex (`rally/routine.py:85-95`), fed partials and finals by `RallyVoice` (`rally/live.py:50-60`) | the receipt at the end of the point; the brain is blocked meanwhile |
| 11 | Robot-day rally sensors: `WatchProc`, `TrackerProc` (processes, nice 3), plan worker + plan pool | `rally/sense_procs.py:254-266`, `rally/plan_async.py:100-103`, `rally/plan_pool.py:153-162` | `scripts/play_rally_robot.py` only, **not a brain session** | stereo cameras, head depth, CPU (cores 11-13) | `sense_procs.py:328-333` | none |
| 12 | Table session helpers: "prelook", "early-rehearsal", "readback-seen", before/after frames, ready plans (off by default) | `table_live.py:1560-1581`, `:1694`, `orchestrator/readback.py:270`, `table_live.py:1064, 1127, 1156`, `runtime/g2/ready_plans.py:558-569` | `TableLive` (cleanup) | eyes (SAM 3), CPU twin rehearsals | each ends by itself; ready plans stop at close (`table_live.py:2163-2166`) | none directly (they feed `fetch`) |
| 13 | Eyes warm worker (a subprocess, own session, idles out after 600 s) | `runtime/g2/eyes_look.py:379-398`, `eyes_server.py:60-79` | `make_eyes` (`table_live.py:486-488`) | GPU (SAM 3) | `cancel()` at close (`table_live.py:2177-2179`) | through `look` / `fetch` receipts |
| 14 | **Motion thread**, nice 0 | `runtime/g2/servo_rt.py:80-127` | `servo_rt.boot()` (`voice/run.py:186`) | real-arm table tools are marshalled here (`table_live.py:654-667`); gesture and idle streams are **not** (they run on their own threads) | tests only | none |
| 15 | Voice core: audio in/out, streaming ASR (`streaming.py:53`, endless loop), barge judge, system-state watcher (`system_state.py:193-201`) | `roplay/voice/*` | every session | CPU ~5 % of a core while talking, GPU for ASR and TTS (`voice_models.md:231-233`) | process exit | speech turns; stop phrases (section 3.6) |
| 16 | **Per-tick checks** (not threads): ContactWatch (logs only, `contact_watch.py:1-2`, `:208`); TripWatch (`vendor_safety.py:108-155`) inside pick spans (`pick_guard.py:284-353`) and gestures (`gesture_player.py:880-892`) | `runtime/g2/` | `RealG2` (`real_g2.py:255-258`, `:305-329`) | nothing (they read) | n/a | none (a trip latches gate STOP, `real_g2.py:374-386`) |

Bench or twin only, **not live**: the pose watcher (`social/watcher.py`, `pose_source.py`, `senses.py`), the
interrupt sorter + soft pause (`orchestrator/next/sorter.py`, `interrupts.py`, `soft_pause.py`: wired only in the
twin `live_session.py:186-195`), the glance workers (`social/glance.py:440-458`). `SightNotes`
(`sight.py:204-221`) is read by the state block (`brain.py:181`, `session_live.py:192`) but nothing builds one
live: that state line is dead today.

### 2c. Where today's words are used (counts)

Counts are occurrences, plurals included, also inside snake_case and CamelCase names (e.g. `run_tool`,
`ToolBox`). Command: `grep -rIoP '(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))(?:W|Cap|UPPER)(?:s|S)?(?![a-z])' <area>`.
`console static` is the minified build, so it is noisy. The real UI source is `console_app/src`.

| word | orchestrator | social | voice | skills + skillsets.py | console py | console_app/src | other roplay | configs | tests | docs |
|---|---|---|---|---|---|---|---|---|---|---|
| tool | 468 | 219 | 166 | 46 | 88 | 217 | 800 | 90 | 1117 | 576 |
| skill | 237 | 84 | 105 | 139 | 137 | 478 | 1258 | 116 | 930 | 948 |
| action | 58 | 8 | 8 | 18 | 27 | 176 | 357 | 15 | 131 | 329 |
| gesture | 168 | 476 | 142 | 24 | 61 | 190 | 992 | 207 | 714 | 672 |
| sense | 0 | 25 | 2 | 0 | 0 | 0 | 49 | 0 | 37 | 40 |
| lane | 105 | 174 | 26 | 0 | 73 | 43 | 69 | 25 | 241 | 119 |
| routine | 87 | 0 | 0 | 0 | 0 | 2 | 19 | 10 | 51 | 48 |
| skill set (any spelling) | 0 | 30 | 19 | 9 | 38 | 50 | 12 | 8 | 38 | 17 |
| `kind: scripted\|policy` | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3 | 0 | 9 |

Where the words are identifiers, config keys or labels (the ones a rename touches):

| word | identifiers (first few) | config keys | console screens |
|---|---|---|---|
| tool | `ToolSpec` / `ToolBox` (`tools.py:97`, `:126`), `TableToolBox`, `SocialToolBox` (`session_live.py:48`), `RallyToolBox` (`rally/toolbox.py:125`), `NavTools` (`nav_tools.py:117`), `tool_running` (`brain_link.py:202`) | `fetch.yaml` step key `tool:`; allow-list ids `tool:<name>`; scenario `options.brain: tools` | Session -> Skills filter "Tools"; Live "tools" row (`TaskCard.tsx:75-77`); "brain tool" (`bench/Skills.tsx:29`) |
| skill | `Skills` protocol (`tools.py:63`), `SkillManifest` (`manifest.py:162`), `SkillRegistry` (`registry.py:485`), `SimSkills`, `RehearsedSkills`, `RallySkills`, `skill_id` (60 uses) | `configs/skill_manifests/`, `configs/skills/`, `skill_drafts/`, `skills: {allow}` | Session -> "Skills" drawer (`SkillSets.tsx:33`); Factory -> Library -> "Skills" (`Library.tsx:12-16`) |
| skill set | module `roplay/skillsets.py`, `SessionSet` (`:159`), `$ROPLAY_DATA/skill_sets.json`, `skill_set_session.json` (`:39-40`), `apply_skill_set` (`session_live.py:344`) | `skills: {allow: [...]}` in 5 scenarios (`cleanup.yaml:44`, `social.yaml:25`, ...); no persona file uses it yet | "<persona> ∩ <scenario>: the brain is offered exactly the cards marked in" (`SkillSets.tsx:38`); "in sets / in no skill set" (`bench/Skills.tsx:270-280`) |
| gesture | `RealGestures` (`real_gestures.py:119`), `GestureRunner`, `GestureActs` (`sight.py:225`), `gesture_job` (`session_live.py:130`) | `configs/gestures/`, ids `gesture:<name>`, `ROPLAY_GESTURE_REGISTRY` | "Gestures" filter, "Gesture" card (`TaskCard.tsx:103`), "A recorded motion with no goal" (`bench/logic.ts:9-15`) |
| action | `Action` / `load_actions` (`library/__init__.py:243`, `:270`), `ActionChunk` (`manifest.py:265`) | `configs/library/actions/`, manifest `action:` | "planned action / learned action" (`bench/Skills.tsx:29`); "Its own actions" (`Scenarios.tsx:44`) |
| lane | `SightLane` (`sight.py:296`), `BodyLane` (`next/body_lane.py:127`), `InterruptLane` (`next/interrupts.py:94`), `SenseLane` (`senses.py:107`), `nav_lane.py`, nav_link `Lane` | `configs/social/*.yaml` (22) | "no nav lane is running" (`navdesk.py:159`, `:328`); "motion lane" (`Personas.tsx:10-12`) |
| sense | `Sense`, `PoseSense`, `GlanceSense`, `SenseLane` (`senses.py:45-107`), `rally/sense_procs.py`, `SenseLoop` | none | none |
| routine | `Routine`, `RoutineRunner`, `RoutineToolBox` (`next/routine.py:82`, `:269`, `:322`); **also** `rally/routine.py` (the `Rally` point class: a different meaning) | `configs/routines/` | none |
| scripted / policy | `kind: Literal["scripted","policy"]` (`manifest.py:167`), `PolicySpec` | `kind:` in the 3 manifests | "Planned / Learned" chips (`bench/logic.ts:9-15`): the UI already uses the new-style words |

---

## 3. The design

### 3.1 The Process interface

```python
class Process(Protocol):
    name: str                     # "ball_watch", "rally", "wipe_table"
    kind: Literal["watch", "control"]
    parts: frozenset[str]         # control only: {"r_arm"}, {"base","head"}; watch: {} (cameras are reads)
    budget: Budget                # cpu_cores, gpu_share, rate_hz, gpu_mem_gb (section 3.7)

    def start(self, args: dict) -> Receipt        # "started" at once, or "refused" with why (nothing moved)
    def stop(self, reason: str) -> None           # idempotent; must return within its stop_ms (default 50 ms)
    def status(self) -> str                       # one line, <= 80 chars: "point 7, 4-3 to you"
    def events(self) -> list[Event]               # drained by the manager; Event(t, text, wake: bool, data)
    outcome: Optional[Receipt]                    # None while running; done / failed / stopped at the end
```

| field | why | today's equivalent |
|---|---|---|
| `kind` | a watch never needs a body lock; a control does | none (each lane is wired by hand) |
| `parts` | body-part locks | `body_language.yaml:3-13` (torso, head, l_arm, r_arm by activity); manifest `commands.joints` (`manifest.py:60-67`). **New: `base`, grippers** |
| `budget` | admission and modes | scattered: nice levels (`servo_rt.py:139-157`, `idle_layer.py:179-183`), `glance_policy.yaml`, `rally/budget.py:27-41` |
| `start` returns at once | the turn never waits | `NavTools.go_to` returns "On my way" (`nav_tools.py:192`) |
| `stop(reason)` | stop words, console, replacement | `NavTools.stop` (`nav_tools.py:144-152`), `GestureRunner.stop` |
| `status` | the state line | `body_driving` line (`session.yaml:110`) |
| `events` + `wake` | wake turns vs notes | sight turn (`sight.py:159-200`) vs `SightNotes` (`sight.py:204-221`) |
| `outcome` | one receipt at the end | `NavTools` end line via `on_done` (`nav_tools.py:331-333`) |

A process gets its robot the way a manifest skill does. A control gets a `GuardedRobot` limited to its parts
(3.5). A watch gets reads only.

### 3.2 The manager

```
ProcessManager (one per voice session; built where the session's toolbox is built)
  table: {name -> Running(proc, args, started_t, parts, last_status, events_q)}
  start(name, args) -> Receipt      1. in the allow list?   2. parts free?   3. budget fits the mode?
                                    4. proc.start(args)      5. lock parts  6. "started" receipt
  stop(name, reason) -> Receipt     proc.stop(reason); wait for outcome (<= stop_ms); unlock; receipt
  stop_controllers(reason)          the stop path and console STOP call this (no LLM)
  stop_all(reason)                  session end
  status(name) / lines()            the state block's lines
  poll()                            ~10 Hz on its own thread: drain events, end finished processes,
                                    post wake events to the brain's queue, check budgets
  mode: "conversation" | "control"  control while any control process runs (3.7)
```

**Locks reuse what exists. Nothing new decides who moves.**

| part | today's owner rule | in the manager |
|---|---|---|
| arms, torso, grippers (whole process) | one-mover flock: `own_motion` refuses at once, never queues (`motion_gate.py:450-466`) | unchanged; the manager also keeps an in-process part table so a refusal comes back as a receipt before anything tries to move |
| arms vs base | `base_busy` refuses arm and torso moves while the base drives (`real_g2.py:775-777`) | the same rule as part data: a base controller holds `base` and blocks arm calls, unless a later decision allows both |
| head | `HeadOwner` claims + `HeadArbiter` (`head_owner.py:52-106`, `:180-211`); the glance only reads a free head | a control holding `head` claims it in `HeadOwner`; the glance sees "head in use: rally" and waits, as it does for gestures today |
| gestures vs a busy body | body lane: play / layer (head) / substitute / defer / drop (`next/body_lane.py:63-92`, `body_language.yaml:20-34`) | unchanged; a controller's parts count as "busy" (a new `busy:` row per process) |

**A call that needs a held part:**

| call | parts held by a controller | result |
|---|---|---|
| gesture (`act(wave)`) | arms | body lane: substitute (`nod` if the head is free), else defer up to 20 s, else drop (`body_language.yaml:20-27`) |
| gesture | head too | dropped, and the brain is told why |
| action (`fetch`) | any it needs | **refused** with a receipt: "The rally holds your right arm. Stop it first (stop rally)." The brain can call `stop(rally)` and then the action |
| bookkeeping (`order`, `recall`) | n/a | runs |

A call never pre-empts a controller by itself. Only `stop(...)`, a stop word or the console stop one.

### 3.3 Brain integration

**State block.** `Brain._state` (`brain.py:177-187`) and `SocialBrain._state` (`session_live.py:184-194`) get the
manager's lines, one per running process. If nothing is running the block is unchanged byte for byte, the same
rule `SightNotes` follows (`sight.py:205-206`).

```
[state]
Your body: busy (the rally holds your right arm)
Running:
- rally (control, 2 min): point 7, 4-3 to you
- ball_watch (watch): ball seen 0.4 s ago
- watch_for (watch, 40 s): looking for "red cup"
```

**Tools.** There are three new tools next to today's calls. In each one, `process` is an enum of the allow list's
processes, the same way `act`'s clips are an enum today (`tools.py:179-180`).

| tool | args | receipt |
|---|---|---|
| `start` | `process` (enum), `args` (one text field, checked by the process; refused with the valid form, as `plan.validate` does in the prototype `next/plan.py`) | "Started rally." / "Refused: the base is driving (follow)." |
| `stop` | `process` (enum of running ones) | "Stopped rally: 4-3 to you after 9 points." |
| `status` | `process` | the status line plus the last 3 events |

**Wake events -> a wake turn.** A wake turn copies the sight turn (`sight.py:159-200`):

```
manager.poll() --(event.wake)--> wake queue --> session thread takes the brain lock (as sight_live.py:63-75)
   --> brain.notice(event): one request = state block + "[process] watch_for: a red cup is on the counter"
   --> answer: a line and/or at most one call, or nothing (history untouched on nothing)
```

| question | answer | why |
|---|---|---|
| Which events wake? | each process decides: an outcome (done / failed), a "found" in a watch, a safety stop | the brain is told what changed; noise stays out |
| What do other events do? | kept as notes; the next turn's state block shows the last 3, at most 60 s old (the `SightNotes` rules, `sight.yaml` `notes_kept`, `notes_max_age_s`) | cheap |
| What if the person is talking? | a wake turn waits, like a glance (`glance_policy.yaml:11-16` skip_when) | conversation first |
| What does a finished process do? | its outcome receipt becomes a wake event. The history gets `[process] rally ended: done. 11-7 to you.` as a user message, so no tool call id is left open | the brain can sum up in character |
| What does a wake turn speak through? | the off-turn speaker (`BrainVoice.say_now` / `set_off_turn_speaker`, `brain_link.py:88-94`, `:262-277`), **not** `brain.speech` | `brain.speech` points at the last turn's queue (`brain_link.py:376-381`), so a sight line may never be spoken live (section 8) |

For the M0 rule of no change in behaviour, nav keeps saying its own end lines (`nav_tools.py:331-333`). Routing nav
ends through the brain is a separate choice.

### 3.4 Routines

A routine stays data, as in `configs/routines/fetch.yaml` and `next/routine.py`. It gains two step types,
`start:` and `stop:`, plus `until:` (wait for a process's outcome or a named event). The existing names cannot
change meaning. For example, a step's `tool:` key becomes `call:` with `tool:` kept as an alias. The prototype is
not wired live: only its tests use `RoutineToolBox` (`brain_skills_design.md:113-119`). The first live routine is
a milestone of its own.

### 3.5 Safety

**Rule: no existing check gets weaker. A controller adds checks on top of what a call goes through.**

| layer | what it checks | for calls today | for a controller |
|---|---|---|---|
| allow list | in the scenario ∩ persona set (`skillsets.py:179-191`) | yes (social, table) | yes (`process:<name>` ids) |
| registry `check` | verified on this robot, cameras, health; `monitor` needs `real_ok` (`registry.py:580-622`) | factory and twin only | **yes, with `real=True`**. No live caller passes `real=True` today, and with `real=False` both mode checks are skipped (`registry.py:616-619`) |
| GuardedRobot (monitor) | time limit, health every 10 ticks, manifest joints only, finite targets, safe ranges, speed cap, watches; no base moves (`registry.py:95-145`) | factory gate | **every tick**, joints = the process's parts |
| rally SafetyGate etc. | each pose along the glide; no motion with a person in reach (`rally/routine.py:4-8`) | rally | kept for the rally controller |
| RealG2 `servo` | range, speed rule, link speed, tube if set, gate, dead-man at start, one-mover lock, reflex (`real_g2.py:775-863`) | yes | yes, unchanged |
| motion gate + dead-man | STOP file read every tick; heartbeat 0.5 s (`motion_gate.py:89`, `:322-350`) | yes | yes |
| TripWatch | vendor contact / error change -> gate STOP (`vendor_safety.py:130-151`) | pick spans and gestures only (`pick_guard.py:338-339`) | **add**: every control process opens a trip span |
| rehearsal | twin first, then the tube (`real_g2.py:1093-1107`) | picks, gestures | **cannot** apply (closed loop), which is why monitor mode exists (`manifest.py:197-198`) |

Three gaps that need a decision before any controller runs on the real robot (open questions 2-3):

1. **GuardedRobot forbids the base** (`registry.py:98-102`). Base controllers (follow, explore) keep their driver's
   checks: LiDAR / floor watch, vendor guard, twist watchdog (`real_nav.py:312-356`). That is what they have
   today, and it is not monitor mode. A `GuardedBase` with a speed cap and a time limit would be new code.
2. **`commands.timeout_s <= 600`** (`manifest.py:64`). "Wipe until clean" or a long game can pass 10 minutes.
   Proposal: keep the cap per run. A process may be restarted by the brain, but it is never extended silently.
3. **GuardedRobot is a first line, not a wall.** A skill can reach `ctx.robot._r` (`registry.py:71`). The backend
   is the real wall, which the registry docstring already says (`registry.py:18-20`).

**Stops, without the LLM:**

```
stop word (partial or final)                  console STOP (any page)
   | loop.is_stop / job_interrupt               | /ws "stop" -> motion_gate.stop("console STOP")
   | (loop.py:802-817, 1272-1280)               |    (server.py:2294-2297, motion_gate.py:175-202)
   v                                            v
BrainVoice._cut_running / reflex.trip      every mover's next tick: Servo.send raises MotionStopped
   (brain_link.py:223-255, table_live.py:258)  (g2common.py:465-471); RealG2 lets go (real_g2.py:1071-1075)
   v                                            |
brain.stop_gesture = stop_all                   |   NEW: manager.on_gate_stop() -> stop_controllers()
   (nav_lane.py:277-281: nav + gestures)        |   (so loops exit cleanly and give a receipt)
   v                                            v
NEW: manager.stop_controllers(reason)  ----> each controller.stop(); outcome "stopped"
```

The manager adds a second path. It never replaces the gate. If a controller ignores `stop()`, the gate STOP still
stops the robot on the next tick. For the rally, `RallyVoice` already hands every partial transcript to its
stop-word reflex (`rally/live.py:50-60`). As a process, that reflex is wired to `stop_controllers`.

### 3.6 Where "stop without the LLM" lives today (correcting one premise)

The brief says "the interrupt sorter already does stop without the LLM". The sorter in
`orchestrator/next/sorter.py` is a twin prototype that nothing live imports. The live path is:

| case | path | file:line |
|---|---|---|
| a reply in flight, a job running | barge judge -> `job_interrupt` -> `Interrupt.hold` -> `LiveReflex.trip` -> `RealG2.servo` raises `Interrupted` | `barge.py:116-142`, `loop.py:500-509`, `table_live.py:258-265`, `real_g2.py:859-863` |
| nothing in flight (an off-turn gesture or drive) | final transcript `is_stop` -> `stop_heard` -> `_cut_running` -> `stop_all` | `loop.py:1272-1280`, `brain_link.py:223-260`, `nav_lane.py:277-281` |
| rally | partials -> `StopWordReflex.heard`, read every tick | `rally/live.py:50-60`, `rally/routine.py:85-95` |

Two weak spots matter for processes:

- With no reply in flight, a stop acts only on the **final** transcript (`loop.py:426-427`, `:1272`).
- The idle breath is not counted as a job (`session_live.py:130-137`), so a stop during silence does not hold it.

A controller usually runs with no reply in flight, so M2 makes the manager listen to **partial** words for stop
phrases, as the rally already does.

### 3.7 Compute: budget and modes

**What the Thor gives us** (measured unless marked):

| resource | value | source |
|---|---|---|
| CPU cores for our processes | 3 (cores 11-13, `user.slice AllowedCPUs`), ~0.9 of them already used by the vendor at idle | `pp6_thor_cores.md:8-13` |
| widening | possible by hand (cores 1, 3-8; never 0, 2, 9, 10) | `pp6_thor_cores.md:46-73` |
| GPU memory | 123 GB RAM shared; Edge-LLM capped at 60 GB | `docs/g2_robot.md:215`, `docs/plan.md:594-597` |
| memory bandwidth | ~270 GB/s | `voice_models.md:156` |

**What each piece costs**:

| piece | cost | source | measured where |
|---|---|---|---|
| decider: Gemma 4 26B-A4B NVFP4, Edge-LLM | decode step ~125 ms (~20 tok/s), first token ~160 ms; decision median / p90 0.46 / 0.94 s | `voice_models.md:283-286`; `plan.md:576-587` | Thor |
| decider GPU memory | 3.2 GB (11-30 snapshot) | `voice_models.md:233` | Thor |
| voice while talking | GPU 71 % mean / 97 % peak (LLM + TTS); CPU ~5 % of a core | `voice_models.md:231-232` | Thor |
| ASR Nemotron 0.6B streaming | 45-96 ms GPU per 560 ms chunk; 142 ms after end of speech | `docs/g2_robot.md:270`; `voice_models.md:23` | Thor |
| TTS Qwen3-TTS 1.7B 8-bit | 250-260 ms first audio, RTF 0.40, 0.38 GPU-s per spoken second; Kokoro 90-130 ms, RTF 0.02 | `voice_models.md:76-79`, `:235-236` | Thor |
| voice loop + TTS GPU memory | 4.6 GB + 3.5 GB | `voice_models.md:233` | Thor |
| glance (sight turn) | ~36 % of the GPU at K=3 every 2 s | `glance_policy.yaml:9-10` | **estimate** |
| eyes (SAM 3 look) | encode 0.83 s + masks 0.47 s; full look ~38 s | `docs/research/vision_run1.md:70-81`; `docs/robot_day_runbook.md:679` | Thor |
| pose worker | MediaPipe heavy 29 ms / frame on a Mac CPU; Thor **not measured** (est. 30-50 ms CPU, or 2-5 ms TensorRT GPU) | `brain_skills_design.md:628-645` | Mac / estimate |
| rally play load | ~2.5-3.5 cores (watch ~1, tracker ~0.6, planner 0.5-1.7, control 0.3) | `pp6_thor_cores.md:47-49` | **Mac numbers** |
| rally ball eye | 6.5 ms decode + 6.7 ms net per stereo pair | `ping_pong_ball_eye.md:158-176` | 5090; Thor **not measured** (est. 15-25 ms) |
| rally bars on the robot | tracker p90 <= 25 ms, plan p90 <= 50 ms, 0 ticks over 15 ms, cores 11-13 <= 90 % | `ping_pong_robot_day.md:137-142`, `rally/budget.py:27-41` | bars, not results |
| RLDX-1.1 policy | **not measured on the Thor**; the manifest guesses 60 ms; RLDX docs say ~86 ms at 4-bit | `configs/skill_manifests/pick_rldx.yaml` (`latency_s`), `teleop_plan_1211.md:117` | guess |
| servo loop | 100 Hz, 15 ms HAL watchdog; a GPU burn beside it kept p99 lateness at 0 ms | `ping_pong_mvp_plan.md:288-290`; `g2_robot.md:152-165` | Thor |

**Modes.**

| | conversation (today) | control (a controller runs) |
|---|---|---|
| always on | VAD, streaming ASR, stop path, gate, dead-man | the same, plus partial-word stop phrases into `stop_controllers` |
| glance | on (social) | **off**; watches that the controller needs stay on |
| brain | speech turns + sight turns | speech turns + wake turns, replies capped short (`SAY_CAP["short"]`, `brain.py:57`) |
| CPU priority | voice nice; motion thread nice 0 (`servo_rt.py:139-157`) | the controller's loop first; brain, TTS and helpers at a lower nice; ready plans and pre-rehearsal paused |
| admission | any watch within budget | a controller starts only if its declared budget fits; otherwise refused with why |

The budget per process is **declared** in its manifest. The manager checks the sum against the mode's limit. M0
only **logs** the measured use. Enforcing it waits until the numbers are measured on the Thor; the rally numbers
above are from a Mac.

### 3.8 Talking while a controller runs

| option | what it costs | what it saves | risk |
|---|---|---|---|
| A. as today: full brain, any reply | a decode step every ~125 ms on the GPU; TTS 0.38 GPU-s per spoken second | nothing | GPU contention with a GPU controller (ball eye, RLDX): **not measured** |
| B. wake turns only + replies capped at 1 sentence | fewer, shorter decodes | most of the GPU time | the robot sounds terse |
| C. canned lines for process events ("Nice shot!", from a per-persona list like `lines.working`, `brain_link.py:133-134`) | ~0 GPU with cached audio | all LLM time for routine events | repetitive |
| D. a smaller model in control mode | a second model in memory; Edge-LLM reload ~10 min (`docs/ping_pong_session_1214.md:231`), so it must stay loaded | decode time | two models to keep in step; ties to the fewer-models track |
| E. Kokoro instead of Qwen3-TTS in control mode | voice quality | ~0.36 GPU-s per spoken second (RTF 0.40 -> 0.02) | the persona's voice changes mid-session |
| must stay on in every option | VAD + streaming ASR + stop phrases + the gate | | |

Recommendation: B + C first (no new model), with E as a switch. D belongs to the fewer-models research
(`docs/research/fewer_models_1216.md` on branch `research-fewer-models`). This design does not depend on it.

### 3.9 One controller at a time (proposal)

**Proposal, not decided:** at most one control process at a time, plus any watches that fit the budget. Reasons:

- The one-mover lock already allows only one moving process (`motion_gate.py:450-466`).
- `base_busy` already keeps arms and wheels apart (`real_g2.py:775-777`).
- Two closed loops sharing 3 cores is not measured.

A second controller is refused with "stop X first". Exception to decide: a head-only controller beside an arm
controller (the body lane already layers head gestures, `body_language.yaml:32-34`).

---

## 4. Worked examples

### 4a. Ping pong as a routine

```yaml
# configs/routines/ping_pong.yaml (proposed)
name: ping_pong
steps:
  - {id: cal,   call: calibrate_table}                  # a call: table frame from the stereo look (rally/table_cal.py)
  - {id: ball,  start: ball_watch}                      # watch: stereo ball tracker (rally/tracker.py)
  - {id: pose,  start: person_watch}                    # watch: the person / reach watch the rally gate needs
  - {id: play,  start: rally, args: {mode: zone}}       # control: r_arm; mode zone | rally
  - {id: wait,  until: {process: rally, outcome: any}}  # game over, stopped, or failed
  - {id: end,   stop: [ball_watch, person_watch]}
  - {id: rest,  call: rest}                             # paddle back to the tuck
```

| time | what happens | brain sees | robot can say |
|---|---|---|---|
| "Let's play!" | the brain calls `start(ping_pong)` -> routine | receipt "Started ping_pong." | its own line |
| cal | a call, about seconds | nothing new | the progress line |
| ball, pose | watches start; mode stays conversation | `- ball_watch (watch): no ball yet` | |
| play | the rally holds `r_arm`; mode -> **control**; glance off | `- rally (control, 0:10): point 1, 0-0` | short lines (3.8 B) |
| each point | event "point: blocked, 1-0", **not** wake | the next turn's state shows it | if the person speaks: one short reply |
| "nice shot!" | speech turn, answered short; the arm keeps playing | | "Thanks!" |
| "stop" | the stop path -> `stop_controllers` -> rally stopped (no LLM); the arm holds | wake: "rally stopped by the person at point 7" | "Okay, holding." |
| game over | rally outcome done -> wake | `[process] rally ended: done, 11-7 to you` | sums up in character |

Today the same game is `play_point(zone)`, one blocking call per point (`rally/toolbox.py:129-134`), and the brain
is frozen during each point. As a process, the brain stays free between and during points. Real-arm play is
still refused until robot day clears it (`rally/live.py:10-14`). Nothing here changes that.

### 4b. "Watch for the red cup and tell me"

```
person: "Tell me when you see a red cup."
brain:  "Sure, I'll keep an eye out."  start(watch_for, args="red cup")
manager: watch_for (watch, parts {}): every N s, one eyes query for "red cup" on the head frame
         (budget: GPU, 1 query per 5 s in conversation mode; refused in control mode if over budget)
state:  - watch_for (watch, 0:40): looking for "red cup", 8 looks, nothing yet
event:  found (wake) -> wake turn: "[process] watch_for: a red cup on the counter, 1.2 m left"
brain:  "There's a red cup on the counter, to my left."   (process ends: outcome done)
```

The head is not claimed. If someone else holds it (`HeadOwner`), the watch skips that look and says so in its
status, as the glance does today (`sight.py:13`). The detector is not decided: SAM 3 by words (`find` already uses
it, `nav_lane.py:156`) or the decider's own frame question. Each SAM 3 look costs about 1.3 s of GPU
(`vision_run1.md:70-81`), so the rate matters.

### 4c. RLDX policy: "wipe the table until clean"

```
brain: start(wipe_table, args="until clean")
manager: control, parts {l_arm, r_arm, torso, grippers} from the manifest's commands.joints
  check: allow list; registry.check(real=True) -> manifest real_ok must be true (registry.py:618-619)
  run:  run_policy under GuardedRobot (registry.py:238-, 656); TripWatch span; RealG2 checks
  judge "until clean": a separate watch, clean_check (eyes on the table region, every K s),
        NOT the policy's own claim. RLDX has no "done" (pick_rldx.yaml params.episode_s comment)
  end:  clean_check says clean (wake) -> manager stops wipe_table -> outcome done
        or timeout_s (<= 600, manifest.py:64) -> outcome failed "not clean after 10 min"
        or GuardedRobot refuses a tick -> failed, stage monitor (registry.py:680-682)
```

| question | answer |
|---|---|
| who decides "clean"? | a watch process with its own check, so the controller does not grade itself |
| what if the policy is late? | `PolicyLate` -> failed, stage latency (`registry.py:683-686`) |
| can the brain talk? | yes, in control mode (3.8) |
| today | no wipe skill exists. `pick_rldx` is an example manifest with no checkpoint (`pick_rldx.yaml` header) |

### 4d. Today's cleanup session, re-expressed

| piece | today | after M0 | visible change |
|---|---|---|---|
| `fetch` | a call (code routine), blocks the turn | still a call | none |
| eyes warm worker | subprocess (`eyes_look.py:379-398`) | a watch process "eyes", status only | none |
| ready plans, pre-rehearsal, early rehearsal | helper threads | helper processes in the table (helper = never offered to the brain) | none |
| sight lane (if on) | thread | watch process "glance" | none |
| gestures (`act`) | gesture calls through `table_gestures` | still calls | none |
| stop words | `LiveReflex` | unchanged; the manager also logs the stop | none |
| console | Live tab as now | a read-only "Running" list (M1) | the list only |

---

## 5. Vocabulary cleanup

### 5.1 Old -> new

| old | new | note |
|---|---|---|
| tool (what the LLM calls) | **call** | the brain's list is "calls"; `start` / `stop` / `status` are calls too |
| skill (registry entry) | **call** (with a manifest) | `SkillManifest` -> `CallManifest`; process manifests use the same schema plus `process:` |
| action | **action call**: a call with a success check | stays as a sub-kind; `configs/library/actions/` keeps its name |
| gesture | **gesture call**: a call with no goal | stays as a sub-kind; ids `gesture:<n>` read as `call:<n>` |
| sense (`senses.py`, `sense_procs.py`) | **watch** (a process) | |
| lane (sight lane, nav lane, body lane, interrupt lane) | **process** (sight, nav) or **rules** (body lane -> "body rules"; interrupt lane -> "stop path") | not every lane is a process: see 5.3 |
| routine | **routine** | kept. `rally/routine.py` (the `Rally` point class) is renamed `rally/point.py` so the word has one meaning; the `fetch` description drops "Routine:" until it is one |
| skill set | **allow list** | ids `call:`, `process:`, `routine:`, `place:`; `gesture:` and `tool:` stay as aliases |
| manifest `kind: scripted \| policy` | `how: planned \| learned` | the UI already says Planned / Learned (`bench/logic.ts:9-15`); `kind:` is read as an alias |
| new | manifest `form: call \| process` (+ `process: {kind: watch \| control, parts, budget}`) | |

### 5.2 What a rename touches

| area | files (main ones) | old names kept by |
|---|---|---|
| brain | `orchestrator/tools.py` (`ToolSpec`, `ToolBox`, `TOOLS`), `brain.py`, `table_job.py`, `session_live.py`, `rally/toolbox.py`, `nav_tools.py` | Python aliases (`ToolBox = CallBox`), as `role/__init__.py` keeps `RoleProfile = Job` |
| registry | `skills/manifest.py`, `skills/registry.py`, `factory/gate.py`, `factory/planner/*` | `kind:` read as `how:` in a `mode="before"` validator, as `rehearsed` is read as `rehearse` today (`manifest.py:179-184`) |
| allow lists | `roplay/skillsets.py`, 5 scenario files, `$ROPLAY_DATA/skill_sets.json`, `skill_set_session.json` | `norm()` (`skillsets.py:46-54`) maps `gesture:` / `tool:` -> `call:`; operator edits on the robot are read as they are and never rewritten by a deploy (`skillsets.py:15`) |
| configs | `configs/routines/fetch.yaml` (`tool:` keys), `configs/skill_manifests/*`, `configs/social/*` comments | YAML aliases in the loaders |
| console | `SkillSets.tsx`, `lib/skills.ts` (`KIND_WORDS`), `TaskCard.tsx`, `bench/Skills.tsx`, `Library.tsx`, `navdesk.py` texts, routes `/skillsets`, cmd `skillset_edit` | old routes and commands answered as before; labels change |
| logs | `[voice] skillset`, `[voice] tool ...` lines the console parses (`taskdesk.py`, `voicelog.py`) | the console reads both tags for one release |
| tests | ~1117 "tool" and ~930 "skill" hits in `tests/` | renamed with the code; alias tests like `tests/test_personas_skills.py:27` (`load_persona("slacker")`) |
| docs | `docs/library.md:3-13` (the words table), `brain_skills_design.md`, `persona_role_scenario.md` | `docs/library.md` gets the new table and an old -> new line |
| LLM-facing names | the call names (`fetch`, `pick`, `act`, ...) **do not change**: the decider and the bake-off depend on them | |

### 5.3 What is not a process

These run all the time but are never offered to the brain and never stopped by it:

| always-on | why not a process |
|---|---|
| VAD, streaming ASR, barge judge, stop path | they are how a process gets stopped |
| motion gate, dead-man, one-mover lock, TripWatch, ContactWatch, twist watchdog | safety; the brain must never be able to turn them off |
| motion thread | plumbing |

The manager may list these as "core" in the console, read-only.

---

## 6. Migration

Every milestone ships alone. The merge gate is the scorecard (`scripts/scorecard.py`; rule: no kind worse beyond
noise, `docs/research/scorecard_1212.md:52`) plus the benches for what the milestone touches. The scorecard only
covers the pick (eyes, rehearsal, outcomes), so each milestone names its own extra bench.

| M | scope | tested by | gate | user sees | size |
|---|---|---|---|---|---|
| **M0** wrap, no change | `Process` + `ProcessManager` (observe only). Adapters for: glance, nav jobs, gesture runner, idle, pre-rehearsal, ready plans, eyes worker. Each adapter only reports start, stop, status and parts. No locks enforced, no budget enforced, the brain is not told. Budget logged | unit tests; table_bench, interrupt_bench, nav_stop_bench, twin social dry run (`social/session_dryrun.py`); logs show the same events | scorecard + those benches unchanged; prompts byte-identical (a test) | nothing (a log line per process) | ~2-3 days |
| **M1** see it | the state block gets "Running:" lines (behind a switch); console Live gets a read-only Running list | bake-off + jobbench with the lines on vs off | no category worse | the Running list; the brain mentions a running drive correctly | ~2 days |
| **M2** one stop | the stop path and console STOP call `manager.stop_controllers` as well as today's hooks; stop phrases from **partial** words when no reply is in flight; idle counted as a job | nav_stop_bench, interrupt_bench, a new "stop during silence" twin test (stop latency) | stop latency equal or better; no stop missed | "stop" in silence holds everything | ~2 days |
| **M3** watches for the brain | `start` / `stop` / `status` tools for watch processes; wake turns (off-turn speaker); first watch: `watch_for` | a new watch bench (twin, scripted objects appearing); bake-off with the 3 tools added | bake-off no worse; wake turn latency logged | "Tell me when you see X" works | ~1 week |
| **M4** a controller in the twin | the rally as a control process (twin); part locks enforced; at most one controller; modes; budget admission from declared numbers | rally scorecard (`scripts/rally_scorecard.sh`), twin talk-during-play test, CPU use on 3 cores (rally `cpu_budget`) | rally scorecard no worse; stop latency no worse | ping pong where the robot talks between and during points (twin) | ~1-2 weeks |
| **M5** a controller on the robot | GuardedRobot with `real=True`; TripWatch span for controllers; Thor measurements fill the budget table | robot day (batched, per the robot-testing rule) | user's OK on robot day | the first real controller | robot day |
| **M6** words | renames with aliases (5.2); console labels; `docs/library.md` table | full test suite; the alias tests | all green; the console reads old and new log tags | new words on screens | ~3-4 days, mostly mechanical |
| **M7** routines live | `start:` / `stop:` / `until:` steps; ping_pong as a routine | the routine prototype's 32-case comparison (`brain_skills_design.md:113-119`) plus a ping_pong routine test | equal receipts | "Let's play" runs the whole routine | ~1 week |

M6 can move earlier if the user wants the new words on screen first. It has no dependency on M3-M5.

### M0 as built (2026-12-16, branch `processes-m0`)

**What exists.** `roplay/processes/`: `process.py` (the 3.1 interface: `Process`, `Budget`, `Event`), `manager.py`
(`ProcessManager`), `adapters.py` (one `observe_*` per wrapped thing), `__init__.py` (`observe_session`, the switch).
`roplay/runtime/g2/voice/run.py` calls `observe_session(table, scenario)` once per session (cleanup, social,
ping_pong), before `_close_on_exit`, so the session's close also closes the manager. Tests: `tests/test_processes_m0.py`.

**How the manager stays out of the way.**

| rule | how |
|---|---|
| a hook never waits | `began` / `note` / `ended` append one tuple to a deque: no lock, no logging, no object built. Measured on the Mac: 1.0 us per began + ended pair; the wrappers add 1.6 us per gesture, 2.9 us per rally point, 6.7 us per nav job, 0.24 us per other rally call |
| nothing on a 100 Hz path | the glance tick, the idle poll, a gesture's or a point's stream are not wrapped. Their progress is read from their own logs and counters (lane `results`, idle `log` / `breaths`, rally `points` / `score`) by the writer thread |
| no stop path touched | `GestureRunner.stop`, `NavTools.stop`, the reflexes, the gate, the dead-man are not wrapped. A stop reaches the thing as before; the manager sees its effect at the thing's end |
| the writer | thread "processes", nice 10 on Linux, every 0.5 s: drains the deque, builds the receipts, reads status lines (attribute reads only, no lock a mover holds), logs `[voice] process start / event / status / end ...` and a one-line session summary at close |
| failure | every adapter, the manager and `observe_session` catch their own errors and log them; the session starts and runs without the manager |

**What is wrapped, and where it is seen** (all from outside: no line changed in `roplay/rally/` or the nav files).

| process | kind | parts (recorded only) | one run is | start / end seen at |
|---|---|---|---|---|
| glance | watch | - | the sight lane's life | attach / after `SightLive.stop` |
| gesture | control | torso, head, l_arm, r_arm | one played gesture | around `GestureRunner.play` (instance attribute), on the runner's thread |
| idle | control (yields) | torso, head | the idle layer's life | attach / after `IdleLayer.close` |
| nav | control | base | one job (go_to, follow, find, come_back, pass_me, go_around; brain or console link) | around the job's `run`, on the job's thread (`NavTools._start` wrapped on the instance) |
| rally | control | r_arm | one `play_point` / `play_rally` call | around `brain.tb.call` for those two names (outside `RallyLive.call`) |
| senses | watch | - | a `SenseLane`'s life | attach / after `SenseLane.close` |

**Changed from the plan.**

- The M0 row above listed pre-rehearsal, ready plans and the eyes worker. They are not wrapped yet (the brief for
  this build named the six above instead). Each would be a ~30-line adapter of the same kind.
- The pose watcher / senses lane is not live in any session (2b). Its adapter exists and is tested; `observe_session`
  picks up a `session.senses` once one is built. The rally's robot-day `WatchProc` runs outside a brain session
  (`play_rally_robot.py`), so it has no manager to report to.
- Ownership is recorded, not enforced: the snapshot carries `parts` (who holds each) and `overlaps` (e.g.
  `"head: gesture over idle (it yields)"`). The one-mover lock, `HeadOwner` and the body lane still decide.
- No poll thread at 10 Hz as in 3.2. The writer runs at 2 Hz and only logs; wake events (M3) will need the faster loop.
- `manager.start` / `manager.stop` exist for processes the manager starts itself. No live caller in M0;
  `stop` on an observed process is refused ("observed only (M0): its own code stops it").
- Budget: declared per adapter and logged at start. Measured CPU per run (its threads' `/proc/self/task/<tid>/stat`)
  is logged at the end on Linux only, so the Thor will give the first real numbers.

**Off switch.** `$ROPLAY_PROCESSES=0`. Default **on**: the tests show the same outputs with it on and off for every
adapter, the prompt and the decider's messages are byte-identical in a live twin social session, and nav stop latency
is unchanged (below). The cost is a log line per start / end and one extra thread at nice 10.

**Results.**

| check | off | on |
|---|---|---|
| `tests/test_processes_m0.py` (16 tests: interface, manager, each adapter on vs off, social prompts byte-identical) | | 16 passed |
| nav stop bench (`nav_stop_bench.drive_then_stop`, twin, ceiling, 2 x 10 runs each, interleaved) | stopped 20/20; transcript-to-brake median 3.0 / 0.6 ms, max 5.6 / 13.2 ms | stopped 20/20; median 1.8 / 0.4 ms, max 14.5 / 5.5 ms; manager saw 20 "stopped" |
| rally point, twin (`test_rally_same_with_the_manager_on_and_off`) | same receipt, same score | same; one "rally" run with the point's receipt |
| scorecard `m0_98e85a4` vs `deployed_b9e6104` (l1, l2, agree, quick; `results/scorecard/diff_deployed_vs_m0.md`) | | merge rule passes: no kind worse or better beyond noise, no flips. Wall times ~2x (look_s, rehearse_s) from Mac load (other sessions' sweeps + a quick_test beside it); the pick path does not import `roplay.processes` |
| existing suites for what is wrapped (rally_live, nav_session incl. the stop-within-bar test, social_session, charctl_m0, social_glance, head_owner) + M0 tests | | 97 passed |
| `scripts/quick_test.sh --pre-deploy` (changed files) | | 300 passed, 4 failed under that load: 3 x `test_a1` twin-vs-rehearsal and the `test_real_g2` "check is cheap" timing (8 ms vs a 1 ms bar). Rerun: 3 of 4 pass, the 4th passes alone; the same 4 pass on the base commit. None imports the changed code |

**For M1+.**

- M1 can read `manager.lines()` straight into the state block; the status lines are already <= 80 chars.
- The idle breath, the glance and gestures overlap on head / torso all the time by design. Part locks (M4) need the
  "yields" idea as data, not as an exception.
- A nav job's end line is still said by `NavTools` itself (decision 5 moves it through the brain: M3).
- The writer's 2 Hz is enough for logs; wake turns (M3) want events within ~0.1 s, so the hook should also set an
  Event the loop waits on (still no lock).
- `RallyLive` keeps the point loop on the brain thread; as a process (M4) it needs its own thread.

---

## 7. Open questions for the user

1. **One controller at a time** (3.9): agree? And may a head-only controller run beside an arm controller?
2. **Base controllers and monitor mode:** GuardedRobot forbids base commands (`registry.py:98-102`). Should follow
   and explore keep their driver's checks only (what they have today), or should we build a base guard (speed cap
   + time limit) first?
3. **Long processes vs the 600 s limit** (`manifest.py:64`): keep the cap per run, with a restart by the brain
   being visible, or allow a longer cap for named processes?
4. **Talking during control** (3.8): start with B + C (short replies, canned event lines), or try a smaller model
   (D) now?
5. **Wake turns for nav ends:** keep nav saying its own end line ("I'm at the shelf."), or route ends through the
   brain so it can answer in character (costs one decision, ~0.46 s)?
6. **`start(process, args)` as one tool with an enum**, or one tool per process (`start_rally`, typed args)? One
   generic tool keeps the list short for the small model; per-process tools give clearer arguments. Measure both
   on the bake-off?
7. **Name for "skill set":** "allow list" (proposed), or keep "skill set" on screens?

### Decided (user, 2026-12-16)

1. **One arm controller at a time: yes. A head-only controller beside it: yes.**
2. **Base: build our own base guard** (speed cap, time limit, our own obstacle watch) for base processes; the user finds
   the vendor's navigation checks too harsh (12-15: refuses within ~0.6 m of furniture, stops 0.40 m short). The
   vendor's obstacle stop itself stays on unless the user OKs turning it off, each time (standing rule).
3. **Keep the 600 s cap per run; a long process restarts visibly** (the brain or the manager starts the next run and
   the status line says so).
4. **Talking during control: a much bigger library of prepared lines, picked by a very light intent / mood check**
   (not the LLM): what the person is talking about and its tone decide which lines are allowed, so the robot never
   laughs while someone talks about something sad. A classifier on the transcript (CPU, a few ms), tags per line
   (intent, mood, persona), "say nothing" as a valid choice. The LLM stays for real questions when compute allows.
5. **Nav ends (and other process results) go through the brain**, so it answers in character, and the brain checks the
   result with pictures: the Edge-LLM takes up to 2 images per request (configs/social/glance.yaml: 2 x 640x400 ok,
   3 refused), so a wake turn can carry e.g. the head view at arrival (+ one more) and the brain confirms "at the
   shelf" or says what's wrong -- the LLM as a verifier, not only a speaker.
6. **One generic `start` tool vs one tool per process: measure first** (bake-off) before choosing.
7. **"Allow list"** replaces "skill set" on screens and in code (alias kept).

---

## 8. Found in the code (conflicts and surprises)

| # | finding | where | effect on this design |
|---|---|---|---|
| 1 | the interrupt sorter and soft pause are twin-only; the live stop-without-LLM path is `is_stop` / `job_interrupt` + reflexes | `next/live_session.py:186-195` only; `loop.py:802-817`, `:1272-1280` | M2 builds on the live path, not the sorter |
| 2 | with no reply in flight, a stop acts on the final transcript only; idle is not a job | `loop.py:426-427`; `session_live.py:130-137` | M2 |
| 3 | a sight turn speaks through `brain.speech`, which points at the last turn's queue; its line may never be spoken live (**needs live check**) | `sight.py:186`; `brain_link.py:376-381` | wake turns use the off-turn speaker |
| 4 | `SightNotes` is never built live; its state line is dead | `sight.py:204-221`; no constructor call in `roplay/` | M1 reuses the slot for process notes |
| 5 | no live caller passes `real=True` to `SkillRegistry.run`; without it the rehearse / `real_ok` checks are skipped | `registry.py:616-619`, `:625` | M5 must pass it |
| 6 | GuardedRobot forbids base moves; time cap 600 s; `_r` is reachable | `registry.py:71`, `:95-102`; `manifest.py:64` | open questions 2-3 |
| 7 | TripWatch only inside pick spans and gestures | `real_g2.py:364-367`; `pick_guard.py:338-339` | controllers must open a span |
| 8 | the tube is optional: a stream with no tube is tied to no rehearsal (other checks remain) | `real_g2.py:851-854`, `:1093-1107` | monitor mode is the controller's line, not the tube |
| 9 | several things drive the head; `follow_head` bypasses `RealG2.servo` and `HeadOwner`; head arbitration exists only when the sight lane is attached | `follow_head.py:11-15`; `sight_live.py:129` | the manager must own the head claim, not the sight lane |
| 10 | console nav commands bypass the brain and the allow list | `nav_link.py` ~229-239; `session_live.py:81-90` | a console start goes through `manager.start` too |
| 11 | gesture and idle 100 Hz streams run on their own threads (idle at nice 10), not the motion thread | `idle_layer.py:179-183`; `table_live.py:654-667` | controller loops need a priority rule (3.7) |
| 12 | the idle layer does not check the base; it likely re-plans every 0.1 s while driving (**not verified**) | `idle_layer.py:92-120`; `real_g2.py:775-777` | part locks fix it |
| 13 | the dead-man is any open console tab, with no human input involved; CLI `rearm` sends no heartbeat, so a running stream has no dead-man until one appears | `console_app/src/lib/link.ts:8-14`; `motion_gate.py:240`, `:332-334` | unchanged here; worth its own review |
| 14 | "routine" means two things (`next/routine.py` vs `rally/routine.py`), and `fetch` calls itself "Routine:" | `rally/routine.py:1-16`; `tools.py:119` | renamed in M6 |
| 15 | the stale-answer rule `stale_after_s` is enforced only in the archived scheduler | `glance_policy.yaml:25`; `glance.py:259` | a wake turn must drop stale events |
