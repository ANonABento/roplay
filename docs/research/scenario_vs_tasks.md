# Scenario, task, call: where the lines are (2026-12-17)

Branch `scenario-switch` (off `g2-runtime` 526a2b0f). Checks the user's proposal (12-17) against the code: the
processes M0 (`roplay/processes/`, `docs/research/processes_design_1216.md`), the console's skill sets
(`roplay/skillsets.py`), the scenario files (`configs/scenarios/*.yaml`, `roplay/scenario/__init__.py`). Numbers in
section 4 come from `scripts/brain_input_size.py` (run on this Mac, tokenizer = the decider's Gemma 4 tokenizer).

## 1. The three words

| word | what it is | who picks it | lifetime | examples |
|---|---|---|---|---|
| **scenario** | a **mode bundle**: which calls the brain sees (the allow list), the prompt chunk, the models kept loaded, the safety / speed profile, the body posture and the default process | a human (the console's selector) or, in **auto**, the brain through `switch_scenario` | minutes; switched, stashed, restored | `demo1_tabletop`, `follow`, `find`, `go_to`, `ping_pong`, `social` |
| **task** | one goal carried out inside a scenario | the person's words; the brain writes it down | until it is done, changed or called off | "put the can in the bin", "follow me to the kitchen", "play to 11" |
| **call** (tool / skill) | one action with a receipt | the brain, one per step | seconds | `fetch(can)`, `go_to(shelf)`, `act(wave)`, `switch_scenario(follow)` |
| process | a call that keeps running until stopped or done (processes_design_1216.md) | the brain or the scenario's entry | until stopped / done | the follow, the rally stack |
| routine | a script of calls and processes kept as data | the brain or a scenario | until its last step | `configs/routines/fetch.yaml` |

**A scenario is not a task list.** It decides what the brain *can* do (and what is loaded to do it), not what it
*should* do next. The tasks are the person's; the scenario is the room they are said in.

## 2. Checked against the code

| proposal | today's code | verdict |
|---|---|---|
| scenario = the tools / skills exposed | `skills: {allow: [...]}` in each `configs/scenarios/*.yaml`; `roplay/skillsets.py`: effective set = scenario allow ∩ persona allow ∩ what can run (enforced in the social session, `session_live.py:SocialToolBox._call`) | **holds**. The switch registry's `allow:` reuses the same ids (`tool:*`, `gesture:*`, `place:*`) |
| scenario = the prompt chunk | `job.system_prompt` + `job.rules` per scenario (`roplay/scenario/__init__.py:Job`), composed by `orchestrator/brain.system_prompt` | **holds**. A switch adds a short `[mode]` line on top (`roplay/switch/live.py:activate`) |
| scenario = models kept on the GPU | nowhere today: each start loads what its session needs (`run.py:_build_brain`: eyes only for cleanup, the rally twin for ping pong) | **new**: `models:` in `configs/scenarios/switch/*.yaml`, `roplay/switch/models.py` (budget, keep-warm, evict for room) |
| scenario = safety / speed profile | per session flags (`--speed`, `ROPLAY_OPERATOR_ONLY`, the rally's own cap, nav speed `configs/social/session.yaml nav.speed`) | **holds in part**: still per session, not yet one field. The registry does not change any cap (all caps stay 0.3 until measured) |
| scenario = default process | none: processes are started by calls (nav jobs) or wired by hand (M0 observes them) | **new**: `processes:` (follow -> NavTools.follow as a control process; ping_pong -> the rally stack), started by the switcher through `ControlManager` (`roplay/processes/control.py`, a subclass of M0's manager) |
| task = one goal inside a scenario | the table job's order (`world.order`, `ToolBox.order` / `todo` / `_missing`), a nav job's goal | **holds**: a task lives in a scenario's world state; it survives a stash (demo 1's order is kept while following) |
| tool / skill = one action | `ToolSpec` (tools.py), manifests (`skills/manifest.py`) | **holds**; the 12-16 word for it is **call** |

Two clashes found:

1. **Two meanings of "scenario" today.** `configs/scenarios/<id>.yaml` is the *job* (prompt, menu, tests, venue) and
   the allow list. The mode bundle needs more (models, posture, processes, done_when, on_stop). Rather than widen
   that schema (the console and benches read it), the bundle lives in `configs/scenarios/switch/<id>.yaml` and
   points at the job file with `session:`. Several modes share one job and session (`follow`, `find`, `go_to`,
   `social` all run on the social session; each has its own allow list and context line).
2. **"Skill set" is per scenario x persona**, chosen at Start session. In auto mode the scenario changes inside a
   session, so the scenario side of the set changes with it; the persona side stays (persona stays human-run, user
   12-17). Built: the registry's `allow:` narrows the session's offered calls on each switch. Not yet built: the
   persona intersection is still the one computed at start (the social session's `skill_set` keeps refusing what the
   persona does not allow, so nothing is widened).

## 3. Pinned vs auto

| | pinned (a human picks the scenario: today's path) | auto (`ROPLAY_SCENARIO_SWITCH=auto`, default off) |
|---|---|---|
| what the brain sees | only that scenario's calls and prompt | the current scenario's calls and prompt **+** `switch_scenario(to, when)` **+** a short list (id + one line) of the scenarios it may switch to |
| who changes the scenario | a human (console Setup; a new session) | the brain: "let's play ping pong" -> `switch_scenario(ping_pong)`; "finish cleaning the table, then follow me" -> `switch_scenario(follow, when=after)` queued behind the table's work |
| code | unchanged (`run.py:_build_brain`) | `roplay/switch/live.py:build_switching`, called at the top of `_build_brain` only when the switch is on |

The console is left alone (it gets its overhaul later). The selector it needs is one more value, `auto`, beside
today's scenario list; until then `ROPLAY_SCENARIO_SWITCH=auto` on the voice process is the switch.

## 4. Brain input size and time to first token: auto vs pinned

`scripts/brain_input_size.py` (results/scenario_switch/brain_input_1217.json). Tokens: the decider's own Gemma 4
tokenizer on the exact `system` message plus the tool schemas the decider is sent on a turn (the twin sessions,
built as their starts build them). **pinned (today)** = what the console's scenario offers now; **specific** = the
selector set to one mode (its allow list + `[mode]` line, no switch tool); **auto** = specific + `switch_scenario` +
the list of modes it may switch to.

| scenario | mode | tools | system tok | tools tok | total tok | TTFT cold (est.) | TTFT warm (est.) |
|---|---|---|---|---|---|---|---|
| cleanup | pinned (today) | 5 | 586 | 439 | 1025 | 0.426 s | 0.165 s |
| demo1_tabletop | specific | 5 | 609 | 439 | 1048 | 0.432 s | 0.165 s |
| demo1_tabletop | auto | 6 | 654 | 582 | 1236 | 0.481 s | 0.165 s |
| social | pinned (today) | 5 | 240 | 381 | 621 | 0.321 s | 0.165 s |
| social | specific | 1 | 258 | 73 | 331 | 0.246 s | 0.165 s |
| social | auto | 2 | 310 | 220 | 530 | 0.298 s | 0.165 s |
| follow | specific | 3 | 278 | 198 | 476 | 0.284 s | 0.165 s |
| follow | auto | 4 | 329 | 345 | 674 | 0.335 s | 0.165 s |
| find | specific | 2 | 268 | 180 | 448 | 0.276 s | 0.165 s |
| find | auto | 3 | 318 | 327 | 645 | 0.328 s | 0.165 s |
| go_to | specific | 3 | 265 | 257 | 522 | 0.296 s | 0.165 s |
| go_to | auto | 4 | 314 | 402 | 716 | 0.346 s | 0.165 s |
| ping_pong | pinned (today) | 4 | 476 | 278 | 754 | 0.356 s | 0.165 s |
| ping_pong | specific | 4 | 513 | 278 | 791 | 0.366 s | 0.165 s |
| ping_pong | auto | 5 | 546 | 415 | 961 | 0.410 s | 0.165 s |

What it says:

- **auto costs ~150-200 tokens over specific** (the switch tool's schema ~140, the mode list ~50): **~+50 ms on the
  first turn after a switch** (cold prefix), **0 ms on later turns** (the prefix is cached; only the new line is
  prefilled). The decision itself (~0.46 s median, decode-bound at ~20 tok/s) dominates either way.
- **specific is smaller than today's pinned social** (331 vs 621 tokens): the social session today offers every nav
  tool; a mode offers only its own. Splitting by mode pays for auto's overhead in the nav modes.
- The table and rally prompts are mostly the job's own rules (system ~500-600 tokens): a mode cannot shrink those
  without editing the job text.
- Estimated, not measured: a real TTFT needs the Edge-LLM on the Thor (morning test step 6 logs it per turn).
  An earlier "one prompt with every scenario's tools" was not built; by the same model it would be ~1.6-2k tokens
  (+0.2-0.3 s cold), plus a harder choice for a small model.

TTFT on the Thor is **estimated**, not measured (no robot tonight; the Mac's 24 GB cannot hold the 26B decider next
to the other sessions): first token = 160 ms measured with a warm prefix (`voice_models.md:285`, 896 of 1016 tokens
cached) + 0.26 ms per uncached prompt token (Edge-LLM published prefill, 284 tokens in 73.8 ms,
`brain_skills_design.md:969-970`). A switch changes the system message, so the first turn after it pays the whole
prompt once (cold); later turns hit the prefix cache (warm: only the new user line).
