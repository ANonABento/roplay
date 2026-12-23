# Scenario switch: one general start, the robot swaps scenarios by voice (design + build, 2026-12-17)

Branch `scenario-switch` (off `g2-runtime` 526a2b0f). Builds on the processes M0 (`roplay/processes/`, merged
58fc564; `processes_design_1216.md`) without forking it. Words: `scenario_vs_tasks.md` (scenario = mode bundle,
task = one goal inside it, call = one action). Nothing ran on the robot or the Thor. **Off by default.**

User goal (12-17): "everything runs locally on the robot, one general start; 'hey, let's play ping pong' swaps to the
ping pong scenario (a tool call that loads the models, swaps properly and executes). Persona stays human-run. Demo 1:
'finish cleaning up the table, and then follow me' -> it finishes, stashes that scenario, loads follow-me and does it."

## 1. What a scenario is (the registry)

`configs/scenarios/switch/<id>.yaml`, one file per mode (`roplay/switch/registry.py`). Each points at a job file in
`configs/scenarios/` (`session:`), so the prompt, menu, tests and the console's scenario list stay exactly as they are.

| field | what | demo1_tabletop | follow | find / go_to | ping_pong | social |
|---|---|---|---|---|---|---|
| `session`, `kind` | the job file and the live session that runs it | cleanup, TableLive | social+nav, SocialLive | social+nav | ping_pong, RallyLive | social+nav |
| `allow` | the calls the brain sees (skill-set ids) | the job's own | follow, come_back, remember_place | find / go_to, come_back, places | the job's own | act, gestures |
| `context` | one `[mode]` line on top of the job prompt | "at the table..." | "following; short replies" | ... | "rally runs by itself; one short line" | "just chatting" |
| `models` | loaded / kept warm / evicted (section 4) | SAM 3 eyes (keep warm), grasp rehearsal | person track | SAM 3 (the same one: warm across) | ball eye, plan pool, swing library, person watch (owned by the stack's process) | - |
| `posture` | the body's start pose (est. s) | table_ready 2.5 | drive 1.5 | drive 1.5 | rally_stance 4.0 | neutral 2.0 |
| `processes` | started on entry (control, via the manager) | - (the work is the brain's calls) | follow (NavTools job, holds base) | - | the rally stack: setup -> stance -> returns -> rally (holds r_arm, head, torso) | - |
| `done_when` | when "finish X, then Y" may start Y | todo (nothing ordered is left) | processes | processes | processes | never (= when idle) |
| `on_stop` | what a stop word does (no LLM) | stay | back | back | back | stay |
| `switch_to` | where it may switch | all | all | all | demo1, follow, social | all |

`follow`, `find`, `go_to` and `social` share **one** live session (`session_key` social+nav): switching between them
only changes the allow list, the context line and the processes. That is why those switches take milliseconds.

## 2. Pinned vs auto (the selector)

`$ROPLAY_SCENARIO_SWITCH` on the voice process (`roplay/switch/live.py:mode`), read at the top of
`run.py:_build_brain` (an additive 6-line hook):

| value | what runs |
|---|---|
| unset / `off` (default) | today's start, byte for byte: the console's scenario |
| a registry id (`ping_pong`, `follow`, ...) | pinned: only that mode's calls, prompt line, models and default process; no switch tool |
| `auto` | starts in `social` (or `$ROPLAY_SWITCH_FIRST`); every mode's brain also gets `switch_scenario(to, when)` + a short list (id + one line) of where it may go |

The console is left alone (overhaul later); its selector needs one more value, `auto`.

## 3. How a switch runs (`roplay/switch/switcher.py`)

```
brain: switch_scenario(to=ping_pong, when=now)  -> receipt at once ("Switching to playing ping pong now.")
switch thread:
  1 check   target known, allowed from here, its models fit the budget      (else refused, nothing changed)
  2 wait    for the turn that asked to end (its reply is being spoken)       <= 15 s
  3 leave   stop what the current mode started (manager.stop, wait <= 2 s); push it on the stash (max 3)
            pool.leave(its models): keep_warm ones stay
  4 models  pool.ensure(target): load missing, evict cold unneeded ones only for room
  5 posture the target's (dry: est. reported; a posture hook moves it where one is given)
  6 session the target's live session: built once (run.py's own _build_brain for that scenario), then reused
  7 brain   allow list + [mode] line + switch tool on that brain; the voice proxy now talks to it
  8 start   the target's processes through ControlManager (one controller, part locks)
  -> one `[voice] switch {...}` JSON line: every step's time, models, RSS before / after
```

- **Stash / back.** Every switch pushes the mode it left (its note: "2 left: cube, can"). `switch_scenario(to=back)`
  or a stop word in an `on_stop: back` mode returns to the top. The stashed live session is not closed: demo 1's
  order, world and what is binned are intact when it comes back.
- **Queue ("finish X, then Y").** `switch_scenario(follow, when=after)` queues it. A 10 Hz check runs it once the
  current mode is **settled**: no turn running, no call running, and its `done_when` holds (demo 1: nothing ordered
  is left, `ToolBox._missing()`). A queued switch older than 15 min is dropped (logged). A stop word drops the queue.
- **Stop words (no LLM).** `SwitchingVoice` sees a final stop phrase (`stop_heard`, the loop's path for a bare
  "stop") and, while a managed controller runs, a stop phrase in a **partial** transcript (M2's gap closed for
  managed controllers). Both call `ControlManager.stop_controllers` directly, then today's paths run unchanged
  (BrainVoice's cut, the reflexes, the gate). Console PAUSE / STOP: `SwitchingBrain.on_system` stops the
  controllers too (and the queue is dropped). The gate STOP stays the wall: a controller that ignores stop() is
  still held by the robot's next tick.
- **One controller, part locks.** `roplay/processes/control.py:ControlManager(ProcessManager)`: one arm/base
  controller at a time, a head-only one beside it (user 12-16); a call that needs a held part is refused with a
  receipt ("Not now: rally holds your r arm: stop rally first") — e.g. `play_point` while the rally stack plays.
- **The voice loop** holds `SwitchingVoice` / `SwitchingTable` (run.py's `respond` / `table`): reads go to the
  active mode's BrainVoice / session; writes (`blocked`, `on_receipt`, `known_words`, ...) are kept and applied to
  every session, now and later. `close()` closes every live session built.

## 4. Models and budgets (`roplay/switch/models.py`, `configs/scenarios/switch/_budget.yaml`)

| budget | value | source |
|---|---|---|
| GPU memory for scenario models | 40 GB | 123 GB unified (`g2_robot.md:215`) - Edge-LLM 60 cap - voice 8.1 (`voice_models.md:233`) - OS/vendor ~15 (est.) |
| CPU | 2.1 cores | cores 11-13 minus ~0.9 vendor (`pp6_thor_cores.md:8-11`) |
| resident (never unloaded) | decider 3.2, ASR loop 4.6, TTS 3.5 GB | `voice_models.md:233` |

Rules: resident models are counted, never touched; `keep_warm` models stay after their mode is left (evicted least
recently used, only for room); a target that cannot fit is refused before anything changed; `owner: process` models
(the rally stack's) live inside that process and are counted while it runs. A model with a `loader` is really
loaded and measured; the rest are **declared** (their est. load time is reported as `models_est_thor`).

Thor estimate per scenario (all sizes est. except the resident ones): demo1 +3.5 GB GPU (SAM 3) + 1 core while
picking; ping pong +0.4 GB GPU + ~2.5-3.5 cores (pp6: over the 2.1 free; the stack's own CPU plan widens to cores
1, 3-8 by hand, `pp6_thor_cores.md:46-73`); follow +0.3 core. Peak scenario GPU stays under 5 GB of the 40 GB.

## 5. Flags (all default off until the robot test)

| flag | default | what |
|---|---|---|
| `ROPLAY_SCENARIO_SWITCH` | off | `auto` or a registry id (section 2) |
| `ROPLAY_SWITCH_FIRST` | social | auto's first mode |
| `ROPLAY_SWITCH_RALLY_MODE` | the yaml's `dry` | dry / twin / real for the rally stack |
| `ROPLAY_SWITCH_RALLY_REAL` | unset | must be 1 for mode real (else refused, nothing moves) |
| `ROPLAY_NAV`, `ROPLAY_NAV_REAL` | as today | follow on the robot still needs the nav lane's own switches |

## 6. Rehearsal (Mac, no robot)

`scripts/rehearse_scenario_switch.py`: the real live sessions (TableLive twin arm + twin eyes, SocialLive + nav lane,
RallyLive twin), the real BrainVoice, switcher and manager; a rule-based stand-in for the LLM (it makes the calls a
good model makes, so the run measures switching, not the model); text in place of the mic. Results:
`results/scenario_switch/rehearsal_1217_*.json`. One process, shared Mac (load ~30).

Script: auto start (social) -> "Hey, let's play ping pong" -> "stop" -> "Can you clean up the table?" ->
"Finish cleaning up the table, and then follow me" -> "stop".

| switch | why | twin picks run: total | session built | notes |
|---|---|---|---|---|
| - -> social | session start | 2.23 s | yes (2.22 s) | SocialLive + twin nav lane |
| social -> ping_pong | brain `switch_scenario` | 2.35 s | yes (2.33 s) | RallyTwin built; the rally stack (dry) started, holding r_arm/head/torso |
| ping_pong -> social | **stop word, no LLM** | 0.07 s | reused | `stop_controllers` 0.03 ms; rally ended "stopped in stance"; back in 0.05 s from the word |
| social -> demo1_tabletop | brain | 0.61 s | yes (0.56 s) | SAM 3 + rehearsal declared (est. 21.5 s cold on the Thor) |
| (table work) | order(everything), switch(follow, after), fetch(everything) | 150.6 s | | the twin's own picks: 2 of 2 things in the bin; queued meanwhile |
| demo1_tabletop -> follow | **queue: table settled** | 0.03 s | reused (shared social session) | started 0.11 s after the turn ended; follow on the twin walker: "Following you." |
| follow -> demo1_tabletop | **stop word, no LLM** | 0.04 s | reused | follow stopped (base cancel) in 0.08 ms call, ended "cancelled"; back to the stashed table |

Whole run: CPU 92 s (almost all the twin picks), peak RSS 1.37 GB with all three live sessions built. With stand-in
picks: 17.6 s CPU, 1.47 GB, same switch times (2.0 / 2.0 / 0.04 / 0.57 / 0.02 / 0.04 s).

Also run:
- **fake nav** (`ROPLAY_NAV_DRIVER=fake`, real_nav on the fake vendor GDK): the switch and queue work; the follow is
  refused by the driver ("I can't follow anyone yet: I have no way to keep track of you here." — the fake vendor has
  no person source) and that line is now said off the turn. Twin walker used for the table above.
- **rally twin** (`--rally twin`): the stack ran `play_rally_robot.py setup --twin --yes` as its own subprocess; the
  stage's own pass lines failed in the twin's default placement (placement 15 cm / 30 cm off the spot, reach 0
  zones: the twin is wheeled elsewhere unless `--twin-standoff/--twin-y` are given) and the stack ended `failed` with
  that line in its receipt. The switch plumbing, the receipt and going back on "stop" worked; the twin's stage
  arguments need the setup's placement (`proc_kw` `extra_args`), not done tonight.

**Thor estimate** for a switch (not measured): Mac session build x ~2 (Thor CPU, 3 cores) + declared model loads +
posture: ping pong ~4.7 s build + 4 s stance (its models load inside the stack's stages); demo 1 ~1.1 s + up to 20 s
for a cold SAM 3 (0 when kept warm: it is, after the first time) + 2.5 s posture; follow / find / go_to / social
between themselves: < 0.1 s + 1.5-2 s posture. Memory: the three live sessions ~1.4 GB RSS on the Mac (the twin
MuJoCo models dominate; on the robot the social session has no twin scene).

## 7. Morning robot test (10 min, after the user's OK; console open = dead-man, operator at the e-stop)

1. Deploy the branch to the Thor (roplay_src recipe). Start the voice session from the console as usual (scenario
   `social`, arm real), with `ROPLAY_SCENARIO_SWITCH=auto` in the voice env. Rally stays `dry`; nav as today
   (`ROPLAY_NAV=1`, `ROPLAY_NAV_REAL=1` only if N2/N3 are cleared). (1 min)
2. Log shows `[voice] switch  auto: started in social` and one `[voice] switch {...}` line. (30 s)
3. "Hey, let's play ping pong" -> `switch {... "to": "ping_pong"}`, `process start rally#.. (control: head, r_arm,
   torso)`, status `setup (1/4, dry)`. Nothing moves (dry). Ask "what's the score?" -> one short reply. (2 min)
4. "Stop" -> `stop_controllers` + back to social within ~0.1 s; no LLM turn in between (check the log order). (1 min)
5. "Can you clean up the table?" -> demo1_tabletop (eyes come up: note the SAM 3 time); then "Put the can in the bin,
   then follow me" -> the pick runs as today; `queued follow after demo1_tabletop`; after the bin, follow starts
   (or is refused with its line if the nav lane is off: that is a pass for the switch). "Stop" -> back. (4 min)
6. Note from the log: each switch's `steps_s`, first-turn TTFT after a switch vs a later turn (the brain's own
   timing lines), `tegrastats` GPU memory before / after, the voice process RSS. (1 min)
7. Off again: unset `ROPLAY_SCENARIO_SWITCH`. (30 s)

## 8. Gaps and next

- Posture moves are dry (declared est.): no posture hook is wired to RealG2 yet (on the robot the target session's
  own first move goes through RealG2's checks as today).
- Models are declared except where a loader exists; SAM 3 warm-up on a switch is the eyes worker's own (`make_eyes`
  at session build). Measured load times on the Thor are the robot test's.
- The STT boost words are the first session's: a switch does not re-boost the new mode's words yet (run.py's
  `on_vocab` hook is internal; next: an `on_switch` callback).
- Wake turns (M3) are not built: a process's end is logged and its refusal is in the switch report; the brain hears
  of it on its next turn's receipts only through the stash note / state. Nav end lines are still said by NavTools.
- The persona side of the skill set is still the one computed at start (nothing widened).
