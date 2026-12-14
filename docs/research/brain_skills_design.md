# Brain and skills: tools from manifests, routines as data, plan once (design, 2026-12-09)

Branch `brain-skills-design` (off `g2-runtime`). A design plus a prototype beside the live code. No live brain file
was edited. Nothing ran on the robot or the Thor, and no LLM was called.

- Prototype: `roplay/orchestrator/next/` (`skilltools.py`, `routine.py`, `plan.py`, `receipts.py`), the routine file
  `configs/routines/fetch.yaml`.
- Tests: `tests/test_brain_next_skilltools.py`, `test_brain_next_routine.py`, `test_brain_next_plan.py` (56 tests,
  under 1 s, fake backend, scripted decider).

## Where things stand (from the code)

- The brain's tool list is a hand-written tuple, `TOOLS` (`roplay/orchestrator/tools.py:103-123`). Each tool calls a
  method of the `Skills` backend (`tools.py:63-86`).
- The skill registry already makes decider tool specs from manifests: `SkillRegistry.tool_specs()` and `.schemas()`
  (`roplay/skills/registry.py:554-577`). Nothing in the live brain calls them. The factory notes say so: "Nothing
  loads `configs/skill_manifests/` at run time" (`docs/research/skill_factory_runner.md:804-805`).
- A skill may not take a toolbox tool's name (`registry.py:42`, `510-513`), so `planner_pick` sits beside `pick`
  and says which action it implements with `action: pick` (`configs/skill_manifests/planner_pick.yaml`).
- `fetch` is code: `ToolBox._fetch` (`tools.py:577-658`) with the retry policy in `_pick_again` (`tools.py:550-575`).
- The decider's tool message is the receipt's status and sentence only: `f"[{r.status}] {r.say}\n{state}"`
  (`roplay/orchestrator/brain.py:439-440`). `Receipt.data` is "never shown to the LLM"
  (`roplay/storage/schemas.py:441-442`).
- History is the last 24 messages (`brain.py:144`), cut in jumps so the server's cache keeps matching
  (`roplay/voice/loop.py:121-124`); each new message carries a fresh state block (`brain.py:168-172`).

## 1. Tools from manifests

**Choice: the decider calls actions, the harness picks the skill.** One tool per action. The tool keeps the name the
decider already knows (`pick`, `discard`); which skill runs it is decided by the harness from the manifests. A skill
with no `action` is a tool under its own name, with the manifest's `summary` and `args`. So a gated skill for a new
action appears as a new tool with no code edit, and a gated skill for an old action takes that action over without
the decider's list changing at all.

What each manifest gives (`roplay/skills/manifest.py:162-177`), as read by `skilltools.skill_tool`:

| the brief's word | manifest field | used for |
|---|---|---|
| name, summary, args | `name`, `summary`, `args` | the `ToolSpec` (same as `registry.tool_specs()`, tested field for field) |
| needs | `needs.hand / cameras / items / scene` (`manifest.py:49-57`) | is it a candidate now |
| safety | `safety.mode`, `safety.guards` | real robot: a `monitor` skill needs `real_ok`; ties go to `rehearse` |
| verified embodiments | `verified_embodiments[...]` (`manifest.py:143-149`) | not verified on this robot: not offered |
| verified rate | `twin_eval` / `real` rates, `by_category` | ranking |
| gate verdict | **not in the manifest today** | see below |

**Choosing between several skills for one action** (`skilltools.offer`, `rank`, `why_not`):
1. Drop the ones that cannot run here: not verified on this embodiment, no gate pass, a camera the robot lacks, an
   item category the skill is not made for, the wrong hand state, `monitor` mode on the real robot without `real_ok`.
   Each dropped skill keeps its reason (`Offer.hidden`).
2. Rank the rest by measured rate: the rates of the manifest's own version, pooled, for the item's category when
   every rate reports it. On the real robot, real trials rank when there are any. The score is the lower end of the
   95 % interval, so 70/90 beats 1/1 and "nothing measured" ranks last.
3. Ties: a rehearsed skill before a monitored one, then by name.
The registry's own `check` (`registry.py:579-621`) still runs before anything moves. The other candidates stay
listed (`Offer.also`) so a refusal at the plan can fall through to the next one later.

On today's three manifests: with an empty hand, `pick` is run by `planner_pick` (143/180 pooled, 39/47 on cans);
holding something, `discard` is run by `planner_place`; `pick_rldx` is hidden ("no gate pass on record": it is a
handwritten example with nothing measured).

**Gate verdict: proposed field `gate`.** The manifest has no verdict. The register stage writes a manifest only
after a pass with measured rates (`roplay/factory/planner/stages.py:133-135`), so the prototype reads "written by a
factory job, with rates" as a pass and anything else as no verdict (`skilltools.gate_verdict`). That is an
inference. The proposal is to make `RegisterSkill` write `gate: {verdict, job, report}`.

**Goal-less skills: proposed field `purpose: action | gesture`** (default `action`). A gesture has no `action`
and no item argument (validated). The gesture route's manifests already look like this: no args, no action,
`params.parts` (branch `gestures-route`, `roplay/factory/gesture/skill.py`, `gesture_manifest`). A gesture is
offered differently:
- never as a tool of its own. Its name becomes one of the choices of the single `act` tool's `clip` argument
  (`tools.py:122`, `179-180`), which the brain already treats as decoration: played with the line, no extra decide
  round (`COSMETIC_TOOLS`, `tools.py:52-54`; `brain.py:397-417`);
- and it is what the body-language lane plays with no LLM call (section 3).
Body parts need no new field: `commands.joints` already declares what a skill may move (`manifest.py:60-67`).
`skilltools.can_layer` says two skills may run together only when their joint sets and end effectors are disjoint.

**Refusal data to the decider: proposed field `reports`.** A planner refusal carries `data.cause`
(`{"bound": "bin_reach", "by_m": 0.06, ...}`) and `data.stand.step` (`skill_factory_runner.md:1155-1163`), and the
factory notes ask for them to reach the decider (`:1255-1257`). The manifest lists the dotted paths its refusals
report (`reports: [cause.bound, cause.by_m, stand.step]`); `receipts.decider_text` adds them to the tool message of
a run that did not finish:

```
[failed] Can't reach can_0. From 5 cm ahead of here the rehearsal passes.
[why] cause.bound=bin_reach; cause.by_m=0.06; stand.step=(dx=0.05, dy=0, dyaw=0)
```
A manifest with no `reports` gives today's message unchanged. The skill says what is worth telling; the brain has
no list of its own.

**What stays hand-written:** `look`, `recall`, `order`, `say` (and `go_to`, `hand_over`, `fetch` until a skill or a
routine file takes them). `look` and `recall` read and write the world state, `order` is the job's bookkeeping and
the read-back's commit point (`tools.py:428-485`), `say` is the reply text itself. None of them is a motion a
factory could gate.

## 2. Routines as data, then plan once

### The routine format

`configs/routines/fetch.yaml`, run by `routine.RoutineRunner`. A routine is:
- `args`, and `bind`: a named binder that turns the arguments and the state into variables (`$station`, `$label`).
- `refuse`: conditions checked before anything moves, each with its sentence.
- `steps`: each is a tool from the brain's list, called through `ToolBox.call`, so the tool's own guards, world
  updates and log entries are unchanged. Per step: `skip_if` / `only_if` (named conditions), `keep` (a variable read
  after the step), and `on_fail`: named rules tried in order, each with a `when` (stage, data) and a count.
- where receipts go: every step adds "tool: status" to `data.steps`. A step that does not finish ends the routine
  with one receipt naming the step (`failed` / `stopped` templates). The end receipt carries the last step's check
  fields (`done.carry`).

The names a file may use (binders, conditions, effects, rules) are a small vocabulary in `routine.py`. A file that
names anything else is refused with the valid names, and nothing moves. The pick retry is the toolbox's own
`_pick_again`, called by the rule `toolbox_pick_again`: one implementation, not a copy.

**It reproduces `_fetch` exactly.** `RoutineToolBox` is a `ToolBox` whose `_fetch` runs the file. 32 scripted
cases run under both (same fake backend, same script) and are compared on: every backend call in order, every
receipt in the toolbox log (tool, args, status, stage, sentence, data, times), the returned receipts, the world
state, the failed-pick counts. All equal. The cases: tray, bin and a shelf as destination; the shortcut persona;
pick missed once / twice; can't reach one / any (with and without `widen`); back-to-start; a failed drive, look,
carry, place; a stop mid-pick; the drop check missing once / twice / then a failed re-look or re-pick; the try cap;
already holding; not on the menu; no known station. A second test checks the cases reach every way `_fetch` ends.

### Plan once

The decider may write ONE plan: `plan(steps="fetch item=fries; fetch item=soda; hand_over")`. The harness
(`plan.validate`) checks it before anything moves:
- every step is a tool the settings allow in a plan (`PlanSettings.steps`);
- every argument is one the tool takes, none missing, values inside the current choices;
- the state allows it: at most `max_steps`; each fetched item is still wanted (`ToolBox._missing`); no read-back is
  waiting (`readback.block`).
A bad plan is refused with the valid steps and arguments listed, as tools already do for a bad name
(`tools.py:259-267`). A good one runs through `ToolBox.call` step by step with no LLM call, and ONE receipt comes
back: at the end, or at the first step that did not finish, with what ran and what was left.

`order` is not a plan step. It is where the read-back cuts the turn (`brain.py:441-447`), and it is the state the
plan is checked against.

**LLM calls per task** (counted with the real `Brain` loop and a scripted decider,
`test_decider_calls_for_a_two_item_order_with_and_without_a_plan`; the backend calls are identical both ways):

| task | today | with a plan | saved |
|---|---|---|---|
| fast food, N items (order, N fetches, hand_over, last line) | N + 3 | 3 | N |
| 2 items (tested) | 5 | 3 | 2 |
| demo 1, bin job, N items (no hand-over) | N + 2 | 3 | N - 1 |
| demo 1's bar, 3 items | 5 | 3 | 2 |
| one item, bin job | 3 | 3 | 0 |

**Latency saved: an estimate, not a measurement.** The only measured number is time per decision in the bake-off,
Gemma on the Thor: 0.46 s median, 0.94 s p90 (`docs/decider_review_brief.md:33`). At that rate two saved calls are
about 0.9 s (median) to 1.9 s (p90) per task. Not measured: a plan reply is longer than a single call, so its own
decision is slower; latency with voice and perception running at the same time (`docs/roadmap.md:84`,
`decider_review_brief.md:106`); the first decision is already started early by the prefetch
(`docs/voice_models.md:272-273`), which a plan does not change. The saving is small next to the motion itself. The
larger effect is that the arm does not wait for a decision between items.

**Failure modes and guards** (each has a test in `test_brain_next_plan.py`):

| failure | guard |
|---|---|
| stale plan: the world changed after it was made | before each step the order's change count is compared with the plan's start, and the step is validated again against the choices as they are now; each tool's own guards still run. A changed order drops the rest: "the order changed since it was made. Decide again." |
| the person speaks mid-plan (reflex lane) | a `stopped` receipt ends the plan at that step with the same status, as `_fetch` does (`tools.py:596-599`), so the brain's wait-for-the-words path runs unchanged (`brain.py:452-461`). `interrupted()` is asked before every step, so nothing new starts once someone is talking. The plan is never resumed; the decider decides again. |
| a model that cannot write valid plans | every bad plan is a refusal that lists the valid steps; after `max_bad_plans` in a row the `plan` tool is withdrawn and the single-step tools remain. A plan is always optional. |

Not covered: a plan whose later step depends on an earlier one's result beyond what the tools check themselves
(for example "place what I just picked" by id). Item arguments stay free text and are resolved when the step runs.

## 3. Body-language lane

**What exists.**
- The reflex lane is a hook the robot calls every control tick while moving. It can only say "hold"
  (`roplay/orchestrator/reflex.py:95-117`), and the session plays the persona's interrupted / escalated clip on a
  hold with no LLM (`roplay/orchestrator/session.py:89-93`). That is the only body language without an LLM today.
- The persona declares clips for five events: idle, interrupted, escalated, error, handover
  (`roplay/storage/schemas.py:240-248`). Idle, error and handover reach the brain only as names for `act`
  (`brain.py:97`). No code plays them by itself.
- In the twin, `act` records the clip name and moves nothing (`roplay/sim/skills.py:743-746`).
- Triggers already there: activity names "tool:stage:item" set by every skill (`sim/skills.py:204-206`; the
  registry's `_doing`, `registry.py:659-664`), which the scripted customer already triggers on by prefix
  (`reflex.py:66`, `75-83`); speech onset (`Line.detected`, `reflex.py:32-34`); the voice loop's face states
  idle / listening / thinking / speaking (`roplay/runtime/g2/face/client.py:65-72`); receipts mapped to face events
  (`roplay/voice/persona_live.py:61-82`).

**Design.**
- A third lane, called from the same places as the reflex (each control tick, and the idle wait in
  `Session.run`). Priority: reflex, then the running action, then body language. It never returns "hold" and never
  delays a tool. A reflex hold stops the running gesture too.
- A table of rules as data (in the persona, beside `body.clips`): trigger, gestures to choose from, a minimum gap.
  Triggers are the ones above: `activity:<prefix>`, `speech:listening | speaking`, `receipt:<event>`, `idle` after
  a quiet time. No LLM call. The decider can still ask for a gesture with `act`.
- Layering by declared body parts: a gesture starts only if its joints and end effectors are disjoint from the
  running skill's (`skilltools.can_layer`, tested: a head nod may run during `planner_pick`, a right-arm wave may
  not). Gaze is a gesture on the head joints.

**Not solved here.**
- Hand-written skills (`SimSkills.pick`, `go_to`) have no manifest, so no declared joints. Until they do, the lane
  must treat a running hand-written action as using the whole body.
- The head carries the camera the pick depends on. A skill's busy set must include the joints that carry its
  `needs.cameras`, or a gaze gesture spoils a look. `planner_pick` declares no cameras (`needs.cameras: []`) though
  the caller looks for it.
- On the real robot one process owns motion (`roplay/runtime/g2/motion_gate.py:403-405`) and every skill streams
  its own servo commands. Two skills at once need one merged stream. So layering is twin-only until that exists;
  on the robot the lane can only play between actions.
- Every gesture is motion: on the robot it needs the same rehearsal as any `rehearse` skill.

## 4. Notes memory

Nothing summarises today. Messages older than the window are dropped (`brain.py:315-321`). A fact from early in a
long session (a name, "no ice", "the red one is mine") is gone once it leaves the 24 messages.

- One more hand-written tool, `note(text)`, like `order`: the brain writes a short fact, the harness stores it in
  the world state, and `WorldState.render` (`roplay/orchestrator/world.py:132-145`) shows a "Notes:" line. The
  state block is rebuilt for every message, so notes outlast the window, and nothing has to be summarised.
- Size bound: `max_notes` notes of at most `max_chars` each, both settings. Proposed start: 5 notes of 80
  characters (about 100 tokens per message; not measured).
- Eviction: writing the same text again refreshes it and makes no duplicate; when full, the oldest goes;
  `note(text="forget <words>")` drops the matching one. Notes are not cleared when an order is served: they are
  for facts that outlive an order.
- Cost: the state block is outside the cached prefix, so every note is paid for on every call. That is the reason
  for the small bound.
Not prototyped.

## 5. Failures feed the factory

**Fields that exist on receipts today:** `tool`, `args`, `status`, `stage`, `say`, `t_start`, `t_end`
(`schemas.py:440-451`); from the registry on every skill run, `data.skill = {name, version, kind, safety_mode, job}`
and `data.monitor` (`registry.py:695-697`); `data.error` on a crash (`tools.py:231-234`); `data.steps` on a routine
(`tools.py:599-601`); a planner's `data.cause` and `data.stand`. Missing: the item's category (the receipt has the
id; the label is in the world state) and the embodiment (in the profile). The logger adds both.

**Minimal log: one JSON line per failed or refused receipt** (`receipts.failure_row`, schema `brain.failure/1`):

```json
{"schema": "brain.failure/1", "t": 41.5, "tool": "planner_pick", "args": {"item": "can_0"}, "status": "failed",
 "stage": "plan", "say": "Can't reach can_0. ...", "item": "can", "embodiment": "agibot_g2_omnipicker",
 "skill": "planner_pick", "version": "9a2...", "job": "planner_pick_1209",
 "why": {"cause.bound": "bin_reach", "cause.by_m": 0.06}, "error": null, "steps": null}
```
A stop by the person is not a failure and is not logged. `receipts.repeated(rows, at_least)` groups by (skill or
tool, stage, item, first reported cause) and returns the groups seen often enough. Each group has what a factory
task needs to be drafted: the items, the skill and version that failed, the stage and the cause. Writing the
`TaskSpec` from a group (request, success check, route) is not designed here; a person or a later stage does it.

The hook exists: `ToolBox(on_receipt=...)` is called for every receipt (`tools.py:248-249`). The logger needs no
edit to an off-limits file.

## 6. Migration

Each step is off by default and can be switched on alone. Settings: keyword arguments with today's behaviour as
the default, set per scenario under `options:` (as `options.brain: tools` is, `configs/scenarios/cleanup.yaml`),
with an environment override for robot days as `ROPLAY_READBACK` has (`roplay/voice/table_live.py:143`). Smallest
first.

**M1. Failure log. No off-limits edit.** Where the toolbox is built (`roplay/orchestrator/table_job.py:72`,
`session.py:86`, `roplay/voice/brain_link.py:385`): pass `on_receipt=` a writer of `failure_row`. Re-measure:
nothing (the decider sees no change).

**M2. Refusal data in the tool message.** `brain.py:439-440`, one line, and one small method on `ToolBox`:

```diff
# roplay/orchestrator/brain.py
-            self.msgs.append({"role": "tool", "tool_call_id": cid,
-                              "content": f"[{r.status}] {r.say}\n{self._state()}"})
+            self.msgs.append({"role": "tool", "tool_call_id": cid,
+                              "content": f"{self.tb.tool_text(r)}\n{self._state()}"})
# roplay/orchestrator/tools.py (ToolBox)
+    def tool_text(self, r: Receipt) -> str:
+        """What the decider reads: status and sentence, plus the data the skill's manifest says it reports."""
+        return decider_text(r, self.reports.get(r.tool, ()))   # self.reports = {} unless the registry is on (M4)
# roplay/skills/manifest.py (SkillManifest)
+    reports: List[str] = Field(default_factory=list)  # Receipt.data paths a refusal reports to the decider
```
With no `reports` the message is byte for byte today's. Re-measure when a manifest gains `reports`: the bake-off's
tool-failure situations.

**M3. `fetch` from the routine file.** `tools.py`, the constructor and line 294:

```diff
-                 job=None, tray_at: str = "counter"):
+                 job=None, tray_at: str = "counter", routines: Optional[Mapping[str, Routine]] = None):
...
+        self.routines = dict(routines or {})  # {} = the hand-written routines
...
-            return self._fetch(args["item"])
+            if "fetch" in self.routines:
+                return RoutineRunner(self).run(self.routines["fetch"], {"item": args["item"]})
+            return self._fetch(args["item"])
```
`_fetch` and `_pick_again` stay (the rule calls `_pick_again`). Re-measure: nothing with an LLM, since the receipts
are identical; run `tests/test_brain_next_routine.py` and the twin table bench once (it runs the real `SimSkills`,
which the 32 cases do not).

**M4. Tools from the registry.** This is the change the factory notes already list
(`skill_factory_runner.md:815-830`), with the choice added.

```diff
# roplay/skills/manifest.py (SkillManifest)
+    purpose: Literal["action", "gesture"] = "action"
+    gate: Optional[GateRecord] = None
# roplay/factory/planner/stages.py (RegisterSkill.run, where `data` is built)
+        data["gate"] = {"verdict": "pass", "job": job.id, "report": <path of the gate's report.json>}
# roplay/orchestrator/tools.py (ToolBox.__init__)
+        self.offer = offer(skill_tools(registry.manifests()), situation, builtin=self.specs) if registry else Offer()
+        self.specs.update({k: v for k, v in self.offer.specs.items() if k not in self.specs})
+        self.reports = {tool: registry.manifest(skill).reports for tool, skill in self.offer.runs.items()}
# roplay/orchestrator/tools.py (ToolBox._call, the pick branch; the same shape for discard and for a new tool)
-            r = self.skills.pick(o)
+            skill = self.offer.runs.get("pick")
+            r = self.skills.run_skill(skill, {"item": o}, args) if skill else self.skills.pick(o)
# roplay/sim/skills.py and roplay/runtime/g2/rehearsed.py: the planned hook
+    def run_skill(self, name, objects, args) -> Receipt:
+        return self.registry.run(name, self.r, objects, args, holding=..., doing=self._doing, scene=...)
```
`SkillRegistry` needs a `manifests()` accessor (not off-limits). The offer depends on the hand state, so it is
recomputed per call, not once. On the real robot `run_skill` must refuse a `rehearse` skill without a rehearsal
record and keep the closed-loop grasp (`skill_factory_runner.md:822-828`): that is the factory session's item 4, not
solved here. Re-measure: if only old actions are taken over, the tool list and descriptions do not change, so no
decider bench; the twin table bench must be re-run (a different skill now moves the arm). Each new tool name
changes the tool list: all three decider benches.

**M5. Plan once.** `tools.py`: add the `plan` spec and the `_call` branch exactly as `plan.PlanToolBox` does, behind
`plan: Optional[PlanSettings] = None`. `brain.py`: one rule line, only when the setting is on, and the wiring of
`interrupted`:

```diff
# roplay/orchestrator/brain.py
+RULES_PLAN = "- When several steps are needed and nothing is unclear, write them once with `plan`."
...
+        if getattr(toolbox, "planner", None) is not None:
+            toolbox.planner.interrupted = lambda: self.cancel.is_set() or (self.ears is not None and self.ears.pending())
```
The rule line changes the cached prefix once per session; with the setting off the prompt is unchanged.
Re-measure: all three benches, plus two new numbers the benches do not have yet: the share of plan calls refused
as invalid, and time per decision for a plan reply. The bake-off's step score grades the exact call
(`bakeoff.py` `Accept.matches`), so a correct `plan` would count as wrong until its accepted calls are extended;
its episode score and the job bench grade the end state and need no change.

**M6. Notes.** `world.py`: `self.notes: List[str] = []` and one line in `render`; `tools.py`: a `note` spec and a
`_call` branch beside `order`, behind `notes: Optional[NoteSettings] = None`. Re-measure: all three benches (a new
tool and a longer state block).

**M7. Body-language lane.** New module, no decider change. Needs: gestures registered (branch `gestures-route`),
M4's `purpose`, `Skills.act` running a registered gesture through the registry in `sim/skills.py:743-746`, and the
lane wired beside the reflex in `session.py:89-96`. Twin first. Re-measure: the twin table bench (hold under 0.4 s,
arm back at its start pose).

**What the existing benches measure** (read from the code):
- `roplay/orchestrator/bakeoff.py`: recorded situations from scripted episodes through the real `Brain` on an
  instant fake backend. Step score: is the one reply the right call, per category, with reply latency and tokens.
  Episode score: the model drives whole episodes, graded on the backend's end state. All fast food.
- `roplay/orchestrator/jobbench.py`: held-out jobs (laundry, shelf restock, kitchen prep) x 12 situation kinds x 3
  personas, plus a messy-speech copy. End state and what was said, never the exact calls. Not to be tuned on.
- `roplay/orchestrator/table_bench.py`: 10 commands x 3 personas on the twin for the demo-1 table job: right items
  in the bin, honest lines, no motion when there is nothing to do, a change of mind holds the arm in under 0.4 s,
  clean speech, arm back at its start pose.

## Not verified

- No LLM was called. Whether Gemma writes valid plans, and how often, is unknown.
- The latency saving is arithmetic on one measured number (0.46 s per decision, bake-off, Thor alone).
- The routine comparison used a fake backend, not the twin's `SimSkills` or the real robot's skills.
- The proposed manifest fields are read by a subclass in the prototype; no manifest file has them.
- The body-language lane and the notes slot are design only.
- None of the migration diffs was applied or run.

## Decided (user, 2026-12-09)

- **Take-over:** a factory skill replaces the hand-written `pick` only once it beats it on the same tables (both
  measured on one table set; the rates in `configs/library/actions/pick.yaml` are not comparable today).
- **Plans are silent between steps:** no pregenerated or canned lines per step. Revisit if it feels wrong in use.
- **Chat during an action:** wanted. Small talk is answered while the action continues; "wait, I want something
  else" stops the current task and redoes it with the new item. Today any speech freezes the arm (reflex) and the
  brain must re-call the tool. Proposal (not built): resume from the held pose, sort interruptions (stop word /
  order change / chat) before the brain, later no freeze for chat.

## Decided (user, 2026-12-10)

- **The glance is the robot's social sense, and a glance is a brain turn.** The same model, frames are sent with one
  request only, and the answer is a line, a gesture, both, or nothing. The pose watcher only gates (no person in
  view, no glance) and triggers a glance early.
- **Glance every 2 s**, skipped when nothing changed, plus an immediate glance on the rule triggers. Keep the skip
  threshold until it is measured on the robot's own camera.
- **No lean toward gestures or speech:** the model picks whatever it thinks fits. The prompt stays neutral.
- **A bow with "thank you" is answered by the speech turn** (a line and a nod as one reply).
- **Base prompt kept** ("meant for you" did worse on the clips).
- **Pointing at a target** (a gesture given a 3-D target) is parked (`docs/roadmap.md`, Later).
- **Second round: one rule for when to glance** -- something changed within R of the robot since the last glance, at
  most once per gap (2 s); no pose gate, no rule triggers, no whole-frame skip (section "One rule for when to glance").
- **Who owns the head (answers open question 3):** idle, the glance owns it. During a task, the running task or
  action owns it for as long as it uses the head; once the head is free, the glance takes over again, so the robot
  stays aware while it works.
- **Greeting while working (12-11):** a nod in place of a wave or bow when the arms or torso are busy is the right
  answer; the slow nod at the near cap is accepted for now (head speed to be raised later). No glance while the arms
  move for now (glancing during actions would over-complicate it).

## Open questions

1. Should `order` be allowed as a plan's first step when the read-back is off (it would make it 2 calls)?
2. `planner_place` only works after `planner_pick` made the plan (`skill_factory_runner.md:810-811`). The offer
   treats actions one by one; pairing skills that depend on each other needs a manifest field or a rule.
3. ~~Who owns the head~~: decided 12-10 (idle: the glance; during a task: the task while it uses the head, then the
   glance).
4. The thresholds are proposals: 95 % lower bound for ranking, 5 notes of 80 characters, the plan's `max_steps`
   and `max_bad_plans`, how many repeats make a factory candidate.

## Status 2026-12-09: the failure log (M1) is on

Built on branch `factory-smallfixes`: `roplay/orchestrator/next/failure_log.py` (the writer, `attach(tb)`, `chain`,
`read`) and `scripts/factory/failure_report.py` (the repeated kinds). Tests: `tests/test_failure_log.py`.

- **Where:** `<factory root>/failures/brain.jsonl`, the factory root being `roplay.factory.job.data_root`
  (`$ROPLAY_FACTORY_ROOT`, else `$ROPLAY_DATA/factory`, else `/data/roplay/factory` on the Thor, else
  `~/roplay_data/factory` on this Mac). One append per failed or refused receipt.
- **Row:** `receipts.failure_row` (`brain.failure/1`) plus `backend` (`twin` / `real` / `stub`, from the robot's
  `sees_truth`) and `wall` (unix time; `t` is the session's own clock). `embodiment` is the profile's id, `item`
  the world's label for the item named.
- **Wired** (two lines each, after the toolbox exists, no off-limits file): `session.py` `twin_session`,
  `sim/shelf_drink.py` `shelf_session`, `table_job.py` `table_session` (the twin and `talk_table.py --real`),
  `voice/table_live.py` `TableLive.open` (the live voice run, twin arm or real arm). It is set on the toolbox's
  `on_receipt`, so the face's hook on `brain.on_receipt` (`voice/run.py`) is untouched; `chain` keeps any hook
  already on the toolbox.
- **Not wired:** `bakeoff.py`, `jobbench.py`, `voice/brain_link.py` `stub_brain` (instant fake skills: their
  failures are scripted, not the robot's), `three_twin.py` and `readback_sim.py` (they call `table_brain`
  directly), `rally/toolbox.py` (ping pong: a missed ball is not a skill failure). `table_bench.py` and
  `scripts/grade_twin.py` run through the wired session builders and do log: real twin skills, and the write is
  wall time only (the twin's clock does not see it).
- **Switch:** `ROPLAY_FAILURE_LOG=0` (the tests' default, `tests/conftest.py`).
- **Cost:** 28 us per failure row on this Mac (json + open, append, close), 0.07 us for any other receipt. A
  write that fails is logged once per error kind and dropped.
- **Seen on a twin table session** (the can 45 cm too far, a word not on the table, a place the job has not): 4
  rows, and the report lists `fetch | stage pick | item can` twice. Until the registry runs the skills (M4) `skill`,
  `version`, `job` and `why` are empty, so a kind is (tool, stage, item): the cause is only in `say`. The brain's
  own "you just did that" skip (`brain.py`, not a toolbox receipt) is not logged.
- **Not verified:** nothing ran on the Thor; the real-arm path is the same two lines but was not exercised.

## Live lanes: keep working and answer, gestures in conversation, a pose watcher (2026-12-10)

Branch `brain-live-social` (off `g2-runtime` 8376499). A prototype beside the live code, twin only. No live brain
file changed behaviour; nothing ran on the robot or the Thor; no outside service was called and no image left this
Mac. The one shared-code edit is a no-op hook: `build_scene(..., extras=())` and `SimRobot(..., scene_extras=())`
(callables that add bodies before the model compiles; default none), used to put the synthetic person in the twin.

Code: `roplay/orchestrator/next/` `sorter.py`, `soft_pause.py`, `interrupts.py`, `body_lane.py`, `live_session.py`,
`gold.py`, `sort_bench.py`, `interrupt_bench.py`; `roplay/social/` `pose_source.py`, `watcher.py`, `responses.py`,
`twin_person.py`, `event_bench.py`, `greeting.py`; workers `scripts/social/pose_worker.py` (MediaPipe),
`scripts/social/rtm_worker.py` (RTMPose / RTMW, ONNX Runtime). Rules as data: `configs/social/sorter.yaml`,
`interrupts.yaml`, `body_language.yaml`, `watcher.yaml`, `responses.yaml`. Labelled lines:
`data/social/utterances.yaml`. Tests: `tests/test_brain_live_social.py` (23, under 1 s). Results:
`results/social/*.json`.

### The architecture

```
 mic -> VAD (0.25 s) ---------------+
 mic -> STT partial words ----------+   (word k known at k x 0.3 s + 0.56 s)
                                    v
             interrupt lane: sorter rules on the words so far, per control tick
               voice      -> soft pause: the stream slows to a stop ON its plan (TimeWarp)
               stop       -> halt (today's reflex hold); the brain gets the words
               change     -> the persona's row: halt, or let the current task finish
               chat       -> resume the same plan; SideTalk: one decider call, no task tools,
                             spoken beside the task; a note goes into the brain's history
                                    |
                                    v
  brain (decider, tools) <-- BrainEars: every line except chat answered beside the task
     | act(gesture)                     ^ state block: "Seen and done without you: 4 s ago the person bowed; you did nod"
     v                                  |
  body lane: parts free? play / layer (head only, twin) / substitute / defer / drop  -> gesture skill (registry)
     ^
     | persona table (event -> gesture, note)
  watcher rules (confidence, hold, cooldown) <- pose model (worker process) <- FrameTap <- the eyes' head camera
```

One clock: every lane runs inside the twin's per-tick hook or its step hook, so every latency below is on the
twin's clock (the decider's own time is added where it applies: the Thor's measured 0.46 s median per decision).

### 1. Keep working and answer

**Sorting.** `sorter.py` sorts the words heard so far into stop / change / chat / unsure. Stop phrases count only
in the first 3 words after any hesitation ("wait, um, stop"); change = a change phrase anywhere or an item word
outside a small-talk opener; chat = a small-talk opener and 3 words with no cue, or the end of the line with no
cue. A chat verdict is provisional until the line ends (a late "instead" still turns it). Words are data.

**Where sorting runs: measured on 48 labelled lines** (`data/social/utterances.yaml`, 12 written to fool rules;
written by the same agent that wrote the rules, the same day, so not a held-out set):

| | rules on partial words | the decider on the whole line |
|---|---|---|
| correct | 45/48 (stop 10/10, change 13/13, chat 22/25) | 44/48 (stop 8/10, change 13/13, chat 23/25), local qwen3.5:4b as a stand-in for Gemma |
| a stop heard as chat (the arm would carry on) | 0 | 1 ("Whoa, careful!") |
| chat heard as stop / change (a needless halt) | 3 ("That can is red, right?", "Don't you get tired?", "I want to see you do that again") | 2 |
| verdict after speech onset | median 1.18 s, p90 1.76 s; a stop: median 0.88 s, max 1.46 s | transcript + one decision: median 2.11 s, p90 2.59 s (Thor decision time 0.46 / 0.94 s, bake-off) |
| classifier time | microseconds | qwen3.5:4b on this Mac 0.145 s median (one word out) |

The time is the words, not the classifier: the first words come from the streaming recogniser 0.56 s behind the
audio (`docs/voice_models.md`, measured on the Thor), at ~0.3 s a word. Rules decide on the 1st-3rd word; the
decider has to wait for the whole line. Even a decider sort of one word on partial text would still wait for the
same words. **Recommendation: rules on the partial words in the lane; the decider still gets every line that is not
answered beside the task, so a wrong "change" costs one halt and a brain turn, not a wrong action.**

**Soft pause and resume (TimeWarp).** `soft_pause.py` sits in the reflex's per-tick hook and plays whatever is
commanded at a speed s in [0, 1]: each control tick's target is reached in 1/s physics ticks (same path, joint
speeds x s), s ramps at a set rate, s = 0 stands the arm on its plan mid-tick, "go" carries on from that point.
Nothing re-plans; the skill only sees slow ticks. Ramp default: the NEAR cap over the NEAR acceleration (0.3 / 0.5
= 0.6 s from full speed to rest). At s = 1 the stream is exactly today's.

**Measured in the twin** (`interrupt_bench.py`; the demo table, "Put the can in the bin, please.", one line said so
its voice is detected at the pick's fastest moment, 0.29 rad/s; Hothead; stand-in decider; one run each, the twin
is deterministic):

| how speech is handled | the line | sorted after onset | arm at rest after onset | hand travel after onset | what the arm did | task done at (nothing said: 31.9 s) | picks |
|---|---|---|---|---|---|---|---|
| today (hold on the voice) | chat "How was the weather today?" | (brain, after the line) | 0.27 s | 0.5 mm | held; the brain answered and called fetch again | 37.3 s (+5.4) | 2 |
| today | stop "Stop!" | (brain) | 0.27 s | 0.5 mm | held; order cancelled | 6.9 s | 1 |
| today | change "Wait, I want the sock instead." | (brain) | 0.27 s | 0.5 mm | held; sock fetched | 38.6 s | 2 |
| **soft pause + rules** (ramp 0.6 s) | chat | 1.46 s | 0.79 s (paused) | 10.4 mm | resumed on the same plan; answer spoken beside it | 33.3 s (+1.4) | 1 |
| soft pause + rules | tricky chat "Wait, how heavy is that can?" | 1.76 s | 0.79 s | 10.4 mm | resumed | 33.6 s (+1.7) | 1 |
| soft pause + rules | stop | 0.60 s | 0.61 s | 8.1 mm | halted at the word | 6.9 s | 1 |
| soft pause + rules | change (not holding yet) | 1.46 s | 0.79 s | 10.4 mm | halted; sock fetched | 39.3 s | 2 |
| soft pause + rules, ramp 0.2 s | chat / stop / change | 1.46 / 0.60 / 1.46 s | 0.46 s | 4.8 mm | as above | 33.2 / 6.9 / 38.7 s | 1 / 1 / 2 |
| keep moving + rules | chat | 1.46 s | (no pause) | 85 mm (moving on) | carried on | 31.9 s (+0) | 1 |
| keep moving + rules | stop | 0.60 s | 0.62 s | 15.0 mm | halted at the word | 6.9 s | 1 |
| keep moving + rules | change | 1.46 s | 1.49 s | 63.2 mm | halted late | 40.7 s | 2 |
| soft pause + the decider sorts (transcript + 0.46 s) | chat / stop / change | 2.26 / 1.06 / 2.56 s | 0.79 s | 10.4 mm | resumed / halted / halted | 34.1 / 7.3 / 43.1 s | 1 / 1 / 2 |

"Arm at rest" = every right-arm joint under 0.05 rad/s (`SimRobot.settle_time`'s own test). The "Stop!" line is one
word, so its final transcript (0.6 s) beats the partial word (0.86 s); the 10 stop lines of the sort bench were
sorted at 0.88 s median, 1.46 s at most. The twin's clock has no decision time for the brain; on the Thor today's
chat row needs one more decision (~0.46 s) than the soft pause's.

What it says:
- **Chat no longer costs a restart.** Today: a hold, a second pick planned from the held pose, +5.4 s on the task
  (+ one more decision on the Thor, ~0.46 s, not in the twin's clock). With the soft pause and rules: +1.4 s,
  one pick, the answer spoken 2.3 s after onset while the arm moves (the side talk's decision time included).
- **The price is the stop reaction.** Today's hold stops the arm 0.27 s after onset. A soft pause only slows from
  0.25 s; the arm is at rest at 0.79 s (ramp 0.6 s) or 0.46 s (ramp 0.2 s); a "Stop!" halts when its word is
  sorted (0.6 s for a one-word line). Keep-moving (no pause on the voice) carries the hand 85 mm before a stop
  word halts it: rejected.
- **The decider as sorter** pauses the arm longer for chat (+2.2 s) and halts a stop later (1.06 s).
- **Order change through the persona's row** (`configs/social/interrupts.yaml`): with the can in the hand, Hothead
  (`finish_current_first`) lets the fetch finish (the can goes in the bin, then the sock: 59.1 s); Rookie
  (`stash_and_confirm`) halts, sets the can back on the table, then fetches the sock (68.4 s). Not holding yet,
  the table halts for every persona (measured for Hothead: the rows above) and the brain re-plans for the new item.

### 2. Gestures in conversation

- The brain picks a gesture with `act(clip)` (its existing cosmetic tool). The toolbox subclass routes a registered
  gesture to the body lane, which plays it at once from wherever the robot is (the gesture skill's way in, clip,
  way out; no home pose), with the line, no extra decision round. The registry's gestures are offered in `act`'s
  enum and named once in the system prompt (one line, cached prefix).
- **Conflicts are data** (`configs/social/body_language.yaml`): what an activity occupies (by its name's prefix:
  `pick:` = torso and both arms; `look` = the head; unknown = the whole body), and in order `substitute` (wave ->
  nod while the arms work; bow -> bow_torso -> nod), `defer` (played when the body is free, dropped after 20 s),
  `drop`. A gesture whose parts are all in `layer_parts` (the head) is layered on the running action in the twin
  (`Overlay`: the gesture skill's own fitted tape, one target per control period into the head joints; a hold stops
  it). A gesture the skill refuses for room (the bow at the table) falls through to its substitutes. The same
  gesture asked twice within 5 s (the brain's `act` and the watcher's response to one greeting) plays once.
- Chained gestures end where the next one's joints are taken over (`sequence`'s rule), no rest pose between.

### 3. The pose watcher

**Recommended and prototyped** (the user approved the direction on 12-10): a small 2-D pose model on the head
camera's existing frames at 5-10 Hz -> hand-written rules on the keypoints -> gate (confidence, cooldown) -> the
persona's table -> the body lane; the brain is told afterwards. No LLM, no frame leaves the robot.

- **Pose input behind one small interface** (`pose_source.py`: `detect(rgb, t) -> PoseFrame`, COCO-17 keypoints in
  pixels with a confidence each). Adapters: `MediaPipeWorker` (MediaPipe Pose Landmarker lite / full / heavy, in
  its own process and environment, the gesture route's), `RTMPoseWorker` (RTMPose-s / -m, RTMW-l, with a YOLOX-nano
  person detector; mmdeploy ONNX, ONNX Runtime CPU, a separate environment `~/.venvs/roplay-pose`; nothing was
  installed into the repo's `.venv`), `TwinTruth` (the twin person's own joints projected: ground truth). A shared
  pose-source interface being evaluated elsewhere can replace `PoseSource` with an adapter of a few lines.
- **One owner of the head camera.** `FrameTap` reads the frame the eyes get (`robot.camera_frame`, one render per
  camera period, cached); it never opens a camera. On the robot: proposal W5.
- **Events** (`watcher.py`, numbers in `configs/social/watcher.yaml`, in the person's own torso lengths so they
  hold at any distance): `approached` (grew in view, then still and facing), `waved` (a wrist at shoulder height or
  above and out to the side, held 0.5 s, standing still, facing), `bowed` (the nose drops 0.3 torso lengths under
  its own standing baseline for 2+ frames, or the person is lost for 2+ frames after the drop began, and comes back
  up within 4 s; it must start while they stand still and face the robot), `left` (unseen 3 s after being near).
  Gate: confidence >= 0.6, a cooldown per kind (6 s for wave / bow), 1 s between any two responses.
- **Blind while its own arms move**: the watcher drops half-seen gestures and reads nothing while the robot's arm
  crosses its view (a pick, a gesture with an arm). Found in the twin: in run 2 the person, hidden by the robot's
  own waving arm for 4 frames, read as a bow.
- **Responses** (`configs/social/responses.yaml`): wave -> wave, bow -> bow, approached / left -> a note only;
  per persona overrides (Hothead nods instead of bowing). The body lane's own rules then apply (substitute when
  busy or no room, defer, drop).

**Measured on public clips rendered in the twin** (`event_bench.py`; CMU mocap, 25 trials labelled by the
database's own names, each seen from 4 views (1.9 / 2.4 m, 0 / +-25 deg) by the head camera across the demo table:
2 bows and 4 waves (8 and 16 views) and 19 trials with neither (76 views: walks, a slow "mope" walk, "story"
talking-and-gesturing, bend-and-pick-up, bend-and-lift, bend-scoop-lift, walk-and-pick-up-a-box, lean-and-reach,
jump-to-grab, waiting, looking around, buying, teaching, shrug, laugh, a conversation with pointing, a curtsey);
10 Hz; one person; a capsule body, not a person on a camera. The views repeat the same motions, so the counts are not
independent people):

| pose source | bows found | waves found | views with neither that triggered | false triggers / min without | bow: torso past 15 deg -> event |
|---|---|---|---|---|---|
| truth (the person's own joints) | 8/8 | 11/16 | 20/76 | 1.4 | 1.5-2.0 s |
| **MediaPipe heavy** | **8/8** | **12/16** | 30/76 | 2.4 | 1.4-2.1 s |
| MediaPipe full (view 0 only) | 2/2 | 2/4 | 9/19 | 2.8 | 1.5-2.0 s |
| MediaPipe lite (view 0 only) | 2/2 | 3/4 | 6/19 | 2.1 | 1.5-2.0 s |
| RTMPose-s + YOLOX-nano | 1/8 | 10/16 | 22/76 | 1.8 | 1.6 s |
| RTMPose-m + YOLOX-nano | 1/8 | 8/16 | 25/76 | 2.1 | 1.7 s |
| RTMW-l + YOLOX-nano (view 0 only) | 2/2 | 3/4 | 7/19 | 3.0 | 0.4-1.2 s |
| knee rule on: truth / MediaPipe heavy / RTMPose-s | 8/8 / 5/8 / 0/8 | 11/16 / 12/16 / 10/16 | 17 / 12 / 17 of 76 | 1.2 / 1.1 / 1.5 | |

Where the false triggers come from (truth keypoints, so the rules themselves): waves on "story" (talking with the
hands), "jump up to grab, reach for", "waiting", "teaching"; bows on "bend over, scoop up", "bend, pick up", "laugh",
"looking around". RTMPose misses bows because in a deep frontal bow it puts the nose back above the shoulders at
low confidence (0.3) instead of losing the person, as MediaPipe does; on a capsule body, which may not hold for a
person. The full / lite / RTMW-l rows ran on one view per clip (the time it took on the shared Mac).

What it says:
- **Bows are found, waves mostly; false triggers are the problem.** On truth keypoints the rules still fire 1.4 times
  a minute on footage with neither (bends read as bows, talking hands and reaches as waves): the rules, not the
  model. A pose model adds its own (MediaPipe heavy 2.4 / min). The knee rule (a bend takes the hands below the
  knees) halves MediaPipe's false triggers but loses 3 of 8 bows, because across the table the knees are hidden
  and the model guesses them (in the greeting run MediaPipe gave hidden knees 0.77-0.98 confidence, jumping 90 px):
  it is off. These clips are chosen to be hard; a person standing at the counter does less, but none was measured.
- **Latency** (the event, from the twin's clock): a bow is reported when the person comes back up: 1.4-2.1 s after
  the torso passes 15 deg. A wave after 0.5 s of hand up (the CMU waves start with the hand already raised).
- The thresholds are stated, not fitted; the rules were written before the bench ran, then changed twice on what
  the greeting runs showed (still at the bow's start, two frames, a recent torso unit; the knee rule off). The
  bench was not used to tune them.

**Cost of each pose model on this Mac** (Apple M5, 10 cores, CPU only, shared with other agents' jobs at the time:
the numbers are upper bounds; one worker process, 2 threads for ONNX Runtime):

| model (one at a time, 145 frames of one view) | per frame median / p90 | worker memory | weights' licence (data) |
|---|---|---|---|
| MediaPipe Pose lite | 17.6 / 19.8 ms | 172 MB | Apache-2.0 |
| MediaPipe Pose full | 17.3 / 23.2 ms | 182 MB | Apache-2.0 |
| MediaPipe Pose heavy | 29.2 / 36.9 ms | 250 MB | Apache-2.0 |
| RTMPose-s (body7) + YOLOX-nano | 25.1 / 43.5 ms | 162 MB | code Apache-2.0; body7 mixes 7 sets, commercial terms of some unchecked |
| RTMPose-m (body7) + YOLOX-nano | 33.7 / 79.6 ms | 221 MB | as above |
| RTMW-l (cocktail14) + YOLOX-nano | 128.6 / 542 ms | 561 MB | COCO-WholeBody in its data: non-commercial annotations |

Over the whole event bench (12,200 frames, other jobs running): MediaPipe heavy 33.2 / 52.8 ms, RTMPose-s 38.9 /
62.6 ms. In the greeting run (the twin and the recorder in the same process): MediaPipe heavy 21.9 ms median.

**On the Thor (estimate, not measured).** Published GPU numbers: RTMPose-s 1.4 ms / -m 2.3 ms TensorRT FP16 on a
GTX 1660 Ti, YOLO11n-pose 1.7 ms on a T4; no Jetson Orin / Thor number is published for RTMPose or MediaPipe. A
TensorRT RTMPose-s + YOLOX-nano at 10 Hz is ~2-5 ms of GPU per frame, under 5 % of the GPU's time; the frame's JPEG
decode and resize ~2-3 ms of one CPU core. MediaPipe on the Thor's CPU (no supported Jetson GPU path; a forum
report has its TFLite GPU delegate falling back to the CPU on Orin): ~30-50 ms a frame by the Mac's numbers, a
third to half of one core at 10 Hz, against the 3 cores the robot's jobs may use. Next to the decider: Gemma on
Edge-LLM decodes in ~125 ms steps; a 3-5 ms pose kernel every 100 ms could stretch a decode step when they collide;
how much is not known. Memory: the workers' resident size above; TensorRT engines are smaller than the ONNX files.

**Must be measured on the Thor before it is trusted:**
1. RTMPose-s + YOLOX-nano as TensorRT engines (and MediaPipe on the CPU): time per frame at 10 Hz with the decider
   decoding at the same time; the decider's time per decision and first word with and without the watcher.
2. GPU memory of the engines next to the decider's (Edge-LLM, NVFP4).
3. On the real head camera: false triggers per minute with people walking past and working at the table; misses
   on real bows and waves (both from the watcher's keypoint log, labelled by hand).
4. Whether the head camera sees a standing person's head at the table distance with the head in its look pose.

**Alternatives** (research 12-10; sources in the subagent table, every number from a public model card or paper;
no Jetson figure is published for most of them):

| method | latency (published) | Thor compute | accuracy for these events | false triggers | licence | effort |
|---|---|---|---|---|---|---|
| **pose model + rules (prototyped)** | MediaPipe heavy 33 ms CPU (here); RTMPose-s 1.4 ms TRT (1660 Ti) | small (est. above) | bows 8/8, waves 12/16 (MediaPipe, twin) | 2.4 / min on hard clips (measured) | MediaPipe Apache-2.0 throughout; RTMPose code Apache-2.0, body7 weights' data partly unchecked; RTMW-l trained with COCO-WholeBody (non-commercial annotations) | done |
| skeleton action recogniser on the keypoints (ST-GCN++, CTR-GCN, PoseC3D) | not published (ST-GCN++ 1.95 GFLOPs, PoseC3D 20.6) | small for ST-GCN++ | NTU-60 top-1 89-94 %; per-class "bow" not published; NTU merges "nod head / bow" into one class | learned, likely fewer than rules, not measured here | code Apache-2.0; **NTU RGB+D is academic, non-commercial only** | medium: needs our own labelled clips |
| small video action model (MoViNet-A0, X3D-XS) | MoViNet-A0 22 ms / frame on a phone CPU | small | Kinetics top-1 69-72 %; no social classes | unknown | MoViNet Apache-2.0; Kinetics clips are YouTube | high: fine-tuning on own data |
| a VLM at ~1 Hz (Qwen3-VL-2B/4B on Edge-LLM) | Thor: 2B vision encoder 11.7 ms + prefill 10.7 ms, 152 tok/s (NVIDIA's benchmark) | shares the GPU with the decider at every look | good scene context, slow cadence: a bow is over before the next look | unknown | Qwen weights' licence not checked | medium; sends frames to an on-robot model only |
| depth-only person tracking (head depth) | 20-30 Hz on laptops (SPENCER) | small | presence, distance, approach only: no wave, no bow | low for presence | mostly BSD | medium (ROS1 code) |
| the ping-pong tracker (`rally/pose2d.py`: RTMW-l + Faster R-CNN) | RTMW-l 87 ms ONNX CPU here; TensorRT on the GPU laptop | larger than RTMPose-s | same keypoints as RTMPose, more of them | same rules | RTMW-l: COCO-WholeBody non-commercial | low (same adapter as RTMPose) |
| an event camera | - | new sensor | - | - | - | high: hardware |

Recommendation: keep pose + rules (prototyped) as the first version; the rules' false triggers are what to fix
first, with context (only respond to a wave or bow when the person faces the robot within N s of talking to it or
of arriving), then a skeleton recogniser trained on our own labelled keypoint logs (the watcher logs every frame's
keypoints). The VLM is the right tool for slow social context (who is there, are they waiting), not for a bow.

### 4. The greeting demo in the twin

`python -m roplay.social.greeting` (`roplay/social/greeting.py`): the demo table, the robot in its crouch with the
head at a social gaze (pitch -0.1 rad), a capsule person (CMU 141_27, a slow walk that stops, then CMU 111_02, a
bow) across the table. Speech is scripted text with triggers on the scene (after the robot's wave, after the can is
in the bin). The stand-in decider; each brain decision takes 0.46 s of twin time (`TimedDecider`), the side talk the
same. The watcher: MediaPipe heavy on the twin's own head-camera frames at 10 Hz. Gestures at `near`.
Recording: `~/roplay_data/social/greeting_1210/greeting.mp4` (1,640 frames, 10 per twin second, played at 30 fps:
3x the twin's clock; a side view with the head camera inset and what each lane is doing written under it).
Timeline: `results/social/greeting_1210_timeline.json` (and the watcher's per-frame keypoints in
`~/roplay_data/social/greeting_1210/social_log.json`). Twin run 164.5 s, wall 250 s.

| twin s | what happened | latency |
|---|---|---|
| 0.0-4.6 | the person walks up and stops | |
| 4.7 | watcher: `approached` (conf 1.0); a note for the brain, no gesture | 0.1 s after they stop |
| 5.45 | person: "Hi there!" (nothing moving: the brain's, unsorted) | |
| 6.81 | robot: "Hi there, nice to meet you!" + `act(wave)`: the wave starts from the crouch | onset -> first word and wave start 1.36 s (0.9 s of speech and transcript + 0.46 s decision) |
| 6.8-82.4 | the wave: way in 4.2 s, clip 69.8 s at 92 % of its size (the table), way out 1.5 s; the watcher is blind while the robot's arm crosses its view | |
| 83.98 | person: "Could you put the can in the bin, please?" | |
| 87.44 | robot: "Sure." `order(can)`, `fetch(can)` | transcript -> decision 0.46 s |
| 87.90 | person, as the pick starts: "How was the weather today?" | |
| 88.15 | voice: the arm slows (soft pause) | 0.25 s |
| 89.36 | sorted: chat (3 words); the arm speeds up on the same plan | 1.46 s |
| 90.16 | robot, while picking: "I've been indoors all day, but it looks bright out there!" | 2.26 s; the task took 1.38 s longer, one pick |
| 118.29 | the can is in the bin; robot: "Done, it's in the bin." | |
| 120.35 | person: "Thank you so much!"; at 120.95 they start to bow | |
| 122.14 | the bow passes 15 deg of torso lean | |
| 122.31 | robot: "You're welcome!" | |
| 123.80 | watcher: `bowed` (conf 0.71; drop 0.40 torso lengths, 4 frames down, 10 unseen: MediaPipe loses the deep bow) | 1.66 s after 15 deg |
| 123.81 | the body lane tries `bow` (refused: no room, the right arm would pass 11.5 mm from the can in the bin), `bow_torso` (refused: no room), plays `nod` | event -> nod's way in 0.01 s, -> its clip 1.79 s |
| 164.5 | the nod ends (way in 1.8 s, clip 36.8 s, way out 2.1 s) | |

Watcher: no bow or wave acted on before the real bow. Earlier runs, kept as findings: run 1 read the walking
person's bobbing head as a bow (fixed: a bow must start while the person stands still, two frames at depth, a recent
torso length); run 2 read the person hidden by the robot's own waving arm as a bow (fixed: blind while its arms
move), and its real bow was rejected by the knee rule (MediaPipe guessed the hidden knees; the rule is off).

### Decisions for the user (each with a recommendation)

D1. **Sorting before the brain: rules on the partial words** (recommended) vs the decider on the whole line. Rules
    decide 0.9-1.3 s sooner, as accurately on this set; the decider still sees every non-chat line. Cost of a wrong
    rule verdict: a needless halt and a brain turn (chat heard as change) or, worse, a stop heard as chat (0 of 10
    here; the soft pause keeps the arm slowing until the word is sorted, and the hard stop word list is short).
D2. **What a voice does before its words are known: soft pause** (recommended) vs today's hard hold vs keep moving.
    Trade: chat costs +1.4 s instead of +5.4 s and a re-plan; a stop halts at its word (0.6 s for "Stop!") instead
    of 0.27 s. The table bench's "hold in < 0.4 s" bar would have to become "slowing within 0.25 s, at rest within
    the ramp, halted at the stop word". Recommendation: soft pause with the 0.6 s ramp from the NEAR limits; keep
    the hard hold for the stop words and for anything the safety layer flags. Keep-moving is rejected (85 mm of
    hand travel before a stop word).
D3. **The persona's change rows** (`interrupts.yaml`): holding the item, `finish_current_first` and
    `discard_in_bin` let the current task finish; `stash_and_confirm` halts. Confirm, or change a row.
D4. **Gestures at `near` are slow motion**: the wave took 75.6 s at the table (way in 4.2 s, clip 69.8 s at 92 %,
    way out 1.5 s), the nod 40.7 s. The demo reads as slow. Options: keep `near` (today's rule); run the twin demo's
    gestures at `transit` (about 2x faster, still not real time; twin only, needs the real stop-test ramp before
    the robot); or shorter clips (a wave of two strokes, not six). Recommendation: shorter clips first (no cap
    change), `transit` only after the whole-arm stop tests.
D5. **Who owns the head.** The watcher needs the head up (social gaze); the eyes' look and drop check need it down
    at the table, and the robot's own arms hide the person while they move (the watcher is blind then: twin run 2
    read a person hidden by the robot's waving arm as a bow until the blind rule was added). Recommendation: the
    eyes own the head during look / check steps; between them the body lane may hold a social gaze; the watcher
    runs on every frame but only acts on frames where the head is in the social pose and no arm crosses the view.
D6. **Pose model for the watcher: MediaPipe Pose** (recommended; heavy here, full or lite on the Thor's CPU if the
    time is short): Apache-2.0 code and weights, found 8/8 bows and 12/16 waves in the twin; RTMPose-s / -m lost
    the bows (1/8) and their body7 weights' data terms are unchecked; RTMW-l is non-commercial and slowest. On the
    Thor's GPU, RTMPose under TensorRT would be faster: worth a real-camera check once a licence-clean RTMPose
    (COCO-only, exported by us) exists.
D7. **Rules vs a learned recogniser for events.** The hand rules miss / false-trigger at the rates measured. A
    skeleton recogniser (ST-GCN++ class) would need our own labelled clips for commercial use (NTU RGB+D, the set
    with "bow" and "hand waving", is non-commercial). Recommendation: rules now, collect labelled clips from the
    robot's own camera (the watcher logs keypoints) and revisit.
D8. **False triggers of the rules** (1.4 per minute on truth keypoints on the hard clips): accept for the twin demo,
    and before the robot gate the wave / bow responses on context (the person faced the robot and spoke to it or
    arrived within the last N s); a skeleton recogniser on our own logs later (D7).

### Proposed wiring into the live code (for the demo-1 session; not applied)

Each step behind a setting, off by default, today's behaviour unchanged when off.

**W1. The interrupt lane in the twin sessions** (`roplay/orchestrator/table_job.py`, `table_session`):

```diff
-    reflex = Reflex(customer, activity=lambda: sk.activity, on_hold=on_hold)
-    robot.reflex = reflex
-    return Session(brain, customer, reflex, sk, robot)
+    if lanes:  # options.lanes: live (roplay.orchestrator.next.live_session)
+        from roplay.orchestrator.next.interrupts import BrainEars, InterruptLane, SideTalk, load_settings
+        from roplay.orchestrator.next.soft_pause import TimeWarp
+        side = SideTalk(decider, p.character.prompt.strip(), sk.say, who=brain.role.words.get("who", "person"))
+        lane = InterruptLane(customer, load_settings("pause_rules"), p.behaviour.on_change, list(brain.tb.menu),
+                             holding=lambda: holds_item(sk), activity=lambda: sk.activity, side_talk=side,
+                             on_hold=on_hold)
+        brain.ears = BrainEars(lane, brain)
+        robot.reflex = TimeWarp(robot, lane.policy)
+        return LiveSession(brain, customer, lane, robot.reflex, sk, robot)
+    reflex = Reflex(customer, activity=lambda: sk.activity, on_hold=on_hold)
+    robot.reflex = reflex
+    return Session(brain, customer, reflex, sk, robot)
```
Re-measure: `table_bench.py` (its "hold in < 0.4 s" bar fails with the 0.6 s ramp by design: decision D2), the job
bench's change-of-mind cases.

**W2. The real robot.** The stream belongs to the motion gate (`roplay/runtime/g2/motion_gate.py`, off limits here).
The time warp is a speed scale on the streamed targets: per tick, the gate advances its own tape clock by s x dt
instead of dt and interpolates the target at that clock (the same arithmetic as `TimeWarp`), with s from the lane.
The hard hold stays exactly as it is (the stop path). Needs: the gate accepting a scale per tick, and a stop-test
style check that a scaled stream obeys the caps (it can only be slower). The voice board's VAD event and the
recogniser's partial words go to the lane (`voice/loop.py` already has both: barge-in and `StreamSession` partials).

**W3. `act` plays a registered gesture** (`roplay/orchestrator/tools.py` `_call`, off limits here; the prototype is
`LiveToolBox`):
```diff
         if name == "act":
-            return self.skills.act(args["clip"])
+            if self.body is not None and args["clip"] in self.body.gestures:
+                return self.body.from_brain(args["clip"], self.skills.now())
+            return self.skills.act(args["clip"])
```
and the gestures in `act`'s enum (`clips=` at construction: the persona's clips + `body.gestures`). Real robot: a
gesture is motion and needs `real_ok` and a rehearsal record (the skill refuses `real` today).

**W4. The brain told afterwards** (`roplay/orchestrator/brain.py` `_state`, off limits): one line, empty when there
are no notes, so the prompt is byte for byte today's otherwise:
```diff
-        return "[state]\n" + ... + (f"\n{wait}" if wait else "")
+        notes = self.notes.render(self.tb.skills.now()) if getattr(self, "notes", None) else ""
+        return "[state]\n" + ... + (f"\n{wait}" if wait else "") + (f"\n{notes}" if notes else "")
```

**W5. The watcher on the Thor.** A process beside the eyes: it subscribes to the head colour frames the eyes'
capture already holds (one GDK `Camera` object in the eyes' process, frames handed over a pipe or shared memory at
5-10 Hz, the console feed's `kind 3` frame message is the existing format), runs the pose model (TensorRT), and
writes events to the body lane and the brain's notes. It never opens the camera itself.

### Not verified

- Nothing ran on the robot or the Thor. Every Thor number above is an estimate from the Mac or from published
  figures; the decider's 0.46 s is the bake-off's Gemma median, added as twin time, not a call.
- No LLM drove the twin runs: the stand-in decider (`gold.py`) wrote the brain's and the side talk's lines and
  tool calls. Whether Gemma answers small talk in one line beside the task, picks `act(wave)` for a greeting, and
  carries on after "[while you worked] ..." notes is not measured. The local qwen3.5:4b was used only to sort the
  48 lines (a stand-in for the decider's accuracy, not Gemma's).
- The sorter's lines and rules were written by the same agent on the same day: not a held-out set. No real speech,
  no recogniser errors: partial words are modelled (0.3 s a word, 0.56 s lag), not measured per word.
- The time warp is twin only. On the robot the motion gate owns the stream; the scale there is a proposal (W2).
  Its effect on a real arm's tracking at a changing speed is not known (the twin's arm follows a stiff servo).
- The soft pause fails today's table-bench bar ("hold in < 0.4 s") by design; the bar would have to change (D2).
- The watcher's events were measured on a capsule body rendered in the twin, CMU mocap, one person, 4 views of
  each motion: not people on a real camera. The pose models were never run on real head-camera frames here.
- Pose-model times on the Mac were measured while other agents' jobs used the CPU; the clean timing table is one
  model at a time but the machine was still shared.
- The head layering (`Overlay`) is twin only and was exercised by the policy test, not in the greeting run (the
  hand-written pick occupies torso and arms; the side talk asked for no head gesture during it).
- The bow back at the table: `bow` and `bow_torso` were refused for room (the hands parked over the table ride
  into it when the torso leans, as the gesture route found); the robot nodded instead.
- Several people at once, a person leaving and another arriving, a person out of the head camera's view, and
  speech from someone other than the person in view are not handled.

## The glance: a vision model asked "anything to react to?" instead of rules (2026-12-10)

Branch `social-glance` (off `g2-runtime` 7c05bdb). The question: instead of (or before) a pose model and rules for a
fixed list of events, show the head camera's view to the vision side of the decider every few seconds, ask an open
question, and do nothing unless it finds something. Measured on the Mac on 32 real clips (people on a real camera,
not the twin's capsule figure), against the pose watcher on the same clips; the Thor is estimated from NVIDIA's
published Edge-LLM figures and our own decider measurements.

**Short answer.** It works better than the rules on these clips, and it costs GPU time. Gemma 4 26B-A4B (the
decider's own model, MLX 4-bit with its vision tower) with a 3-frame strip caught 4/4 bows (2-4/4 at a 2 s period)
and 6/6 waves facing the camera with 0.4-0.9 false alarms a minute (Thor timing, estimated), where the pose watcher
caught 3/4 and 3/6 with 1.3 a minute. On the Mac it is too slow to run live (4.6 s per 3-frame glance); on the Thor
a glance is estimated at 0.4-0.7 s, which would take 20-70 % of the GPU's time while someone is in view, and would
delay a conversation reply in about 1 % of lines by up to 0.4 s (a glance that speaks: 10 %, up to 1 s). The small
alternative (Qwen3.5 4B) catches as much but reacts to nearly everyone (4-5 false alarms a minute). Single frames
are worse than strips: with one frame Gemma greets people who are just talking into the camera and misses bows.

### How it works (code)

`roplay/social/glance.py`, `senses.py`, `clip_bench.py`, `glance_budget.py`; worker `scripts/social/glance_worker.py`
(mlx-vlm, the eyes' environment `~/.venvs/roplay-eyes`, offline: `HF_HUB_OFFLINE`, no token read). Prompt, strip,
gate and models: `configs/social/glance.yaml`; scheduling: `configs/social/glance_policy.yaml`. Labels, sources and
licences of the clips: `data/social/clip_labels.yaml`; rubric: `data/social/glance_rubric.yaml` (committed before
any watcher ran on the clips, 51daaf2); the published Thor figures used for estimates: `data/social/thor_published.yaml`.
Tests: `tests/test_social_glance.py` (24, under 1 s). Results: `results/social/glance_bench_1210.json`,
`glance_collision_1210.json`. No live brain file changed; nothing ran on the robot or the Thor; no frame left this Mac.

```
 head camera (FrameTap, the eyes' own frames) -> ring buffer (5 s)
   -> gate: a person in view (the pose model's box) | the picture changed (mean grey diff of 96 px thumbnails >= 6)
            | 10 s since the last look
   -> policy: not while listening / deciding / speaking / the eyes' VLM look, 1 s after them, one in flight, period G
   -> K frames over the last 1.5 s (640 px JPEGs) -> the VLM, its own short request (system text, frames, "What do you do?")
   -> one line: nothing | gesture: <registry name> | say: <<= 12 words> | note: <<= 15 words>
   -> stale (> 3 s since the newest frame) or cooldown (6 s after a gesture / line): dropped
   -> Reaction -> body lane (gesture), voice (line), the brain's notes (one line of text; never the frames)
```

- **No event list.** The question is open; the only list in the prompt is what the robot can do: the registry's
  gestures by name and summary (`~/roplay_data/gestures/registry_modular`: bow, look_around_head, nod, shake_head,
  thinking, wave). An answer naming a gesture that is not registered is `invalid` and does nothing.
- **One line, not JSON**: the answer is decoded at the decider's speed on the Thor (~20 tokens/s measured), so
  "nothing" costs 2 tokens and a gesture 4.
- **One door for both sources** (`senses.py`): `PoseSense` (pose model -> Watcher -> the persona's responses table)
  and `GlanceSense` both return `Reaction(t, source, what, gesture, say, note, began)`. `SenseLane` runs either or
  both on each frame; with both, the pose sense goes first and a glance gesture the pose watcher already answered
  within 5 s is dropped (the body lane's own `repeat_gap_s`). The twin's `SocialLoop` (greeting demo) is unchanged.
- **The prompt was written once** and checked on twin capsule frames only (not the evaluation clips); the same
  prompt for both models; not tuned after the clips were run.

### The clips (real footage, licensed, kept off the repo)

32 clips, 6.5 minutes (`data/social/clip_labels.yaml`; footage in `~/roplay_data/social/clips/`, downloads only,
nothing uploaded): 29 under the Mixkit Stock Video Free License, 3 from Wikimedia Commons (CC BY-SA 4.0 x 2,
CC BY 3.0). Per category: bow 5 (4 toward the camera: a deep taekwondo bow, a karate bow, a slow head bow held 9 s,
a row of graduates bowing on a stage at 10-15 m; 1 side-on to someone else), wave 7 (6 toward the camera, 1 through
a window to someone else), walk past 2, walk up and stop 2, pick something up 2, talk with the hands 3, stand still
3 (= 2.25 minutes of negatives), point 3, hold up an object 2, wait at a counter 2, a child approaching 1. Labels
(action start / end, toward the camera or not) from frames at 2 per second; 6 onsets re-checked by eye (+-0.5 s).
Gaps: no real Japanese business bow (ojigi) facing the camera, no performer's bow, few negatives, most of it stock
footage (studio light, colour graded), not a robot's head camera at a counter.

### The comparison (same clips, same rubric)

Rubric (`data/social/glance_rubric.yaml`, committed in 51daaf2 before either watcher ran on the clips): a reaction
is a gesture or a spoken line (pose: an accepted waved / bowed, which its responses table turns into wave / bow);
caught = a matching reaction (bow: bow or nod or a greeting / thanks line; wave: wave or nod or such a line) from
0.5 s before the action to 3 s after it; a false alarm = any reaction on a negative clip; notes never count.
The glance ran on a 1 s grid (every clip, every second, K = 1 and K = 3); the real-time glancer (one in flight,
period G, the policy's 6 s cooldown and 3 s staleness) is replayed from that grid with each call's measured Mac time
or its estimated Thor time; G = 2 is replayed from both phases (first glance at 1 s or 2 s): a range is the two.
Delay = decision time minus the labelled start of the bow / wave. Mac rows are replayed without the staleness rule
(every Mac 3-frame answer is older than 3 s when it arrives: with the rule the Mac acts on nothing).

| watcher | bows caught (4 facing) | waves caught (6 facing) | delay s, median (range) | false alarms / min (2.25 min of negatives) | wrong reactions, all 32 clips | reacted to a bow / wave aimed elsewhere (of 2) | model calls / min |
|---|---|---|---|---|---|---|---|
| **pose: MediaPipe heavy + rules** (Mac, 10 Hz) | 3/4 | 3/6 | 3.0 (2.0-12.7) | 1.33 | 4 (a crouch read as a bow; a paper-plane throw, a presenter and the head bow as waves) | 0 | 600 frames |
| glance Gemma K=1 G=1, Mac time | 1/4 | 6/6 | 2.8 (2.2-6.0) | 1.78 | 4 | 0 | 25 |
| glance Gemma K=1 G=2, Thor est. | 1/4 | 6/6 | 1.8 (0.6-5.4) | 1.78-2.22 | 4.5 | 0.5 | 28 |
| glance Gemma K=1 G=1, Thor est. | 2/4 | 6/6 | 1.3 (0.6-2.6) | 2.22 | 5 | 1 | 55 |
| glance Gemma K=3 G=1, Mac time | 3/4 | 5/6 | 5.5 (4.5-8.6) | 0.00 | 0 | 0 | 13 |
| **glance Gemma K=3 G=2, Thor est.** | 2-4/4 | 6/6 | 2.1 (0.7-12.2) | 0.44 | 1 | 1.5 | 28 |
| glance Gemma K=3 G=1, Thor est. | 4/4 | 6/6 | 1.3 (0.7-12.2) | 0.89 | 2 | 2 | 55 |
| glance Qwen3.5-4B K=1 G=2, Mac time | 4/4 | 6/6 | 2.1 (0.4-12.2) | 4.00-4.44 | 10.5 | 2 | 28 |
| glance Qwen3.5-4B K=3 G=2, Mac time | 3/4 | 6/6 | 2.9 (-0.3-5.3) | 3.55-4.00 | 9 | 2 | 27 |

The 12.2 / 12.7 s delays are the stage bow: two rows of graduates bow 11 s apart and the watchers answered only the
second. Negative delays: an answer up to 0.5 s before the labelled start (labels +-0.5 s). The Thor rows use the
estimated glance time (below), not a measurement. Qwen's rows are Mac timing only (the Thor estimate is for Gemma;
Qwen would be a second model on the GPU). All rows: `results/social/glance_bench_1210.json`
(`scripts/social/glance_table.py` prints them).

What the false alarms were: Gemma's on the negatives are all one kind, a greeting line ("Hello! How can I help you
today?") to a person talking straight into the lens (a green-screen speaker, a seated doctor); a robot would see
that as someone talking to it, so these are arguably not wrong. The pose watcher's are gestures (a bow for a
crouch, waves for a throw and a presenter's hand). Qwen's are nods and waves at nearly anyone.

**Open-ended scenes** (8 clips: pointing x3, holding up an object x2, waiting at a counter x2, a child approaching;
`results/social/glance_open_ended_1210.json`; every grid answer in the window, 2 appropriate / 1 harmless / 0 wrong
per the rubric; judged by this session, not blind; the raw answers are kept):

| watcher | scenes with an appropriate reaction | scenes with a wrong one | examples |
|---|---|---|---|
| pose + rules | 1/8 (approached: the child) | 2/8 (wave / bow at a pointing hiker, a wave at a boy holding a turtle) | it has no words for these |
| Gemma K=1 | 2/8 | 1/8 (`thinking` x4 at a woman holding up an egg) | "Oh, what a little friend you found!" (turtle); nod, wave (check-in queue) |
| Gemma K=3 | 3/8 | 1/8 (`thinking` once, egg) | "How can I help you both today?" (two people pointing at a café menu); "Oh, what a cute little egg!" |
| Qwen K=1 | 6/8 | 1/8 (a wave at a man pointing at the camera) | a look toward what is pointed at; "Hello! How can I help you with your flight..." |
| Qwen K=3 | 7/8 | 2/8 (a wave; "I'm sorry, but we're currently at capacity" at a check-in desk) | "Oh, that's a cute turtle! How old is it?" |

Gemma stays quiet on most of these (a man pointing out to sea, a child walking up): conservative. Qwen reacts to all
of them, which scores well here and badly on the negatives: the same habit. Neither model used the note form (1
note in 1,460 answers).

**Cost per glance** (Mac: Apple M5, 24 GB, shared with other agents' jobs; one model at a time):

| model, K | prompt tokens | Mac s, median / p90 | answer tokens, median / max | Thor est. s | answers: nothing / gesture / say / note / unusable |
|---|---|---|---|---|---|
| Gemma 4 26B-A4B (MLX 4-bit QAT), K=1 | 534 (280 per image + ~254 of text) | 1.91 / 2.19 | 2 / 18 | 0.43 | 291 / 44 / 26 / 0 / 4 |
| Gemma, K=3 | 1,079 | 4.59 / 5.09 | 2 / 16 | 0.71 | 295 / 53 / 11 / 0 / 6 |
| Qwen3.5 4B (ollama, NVFP4), K=1 | 488 | 0.73 / 0.95 | 1 / 14 | - | 183 / 166 / 12 / 0 / 4 |
| Qwen, K=3 | 945 | 1.70 / 1.97 | 3 / 22 | - | 173 / 180 / 10 / 1 / 1 |
| MediaPipe Pose heavy (per frame, 10 Hz) | - | 0.018 / 0.023 | - | - | - |

Gemma makes 280 image tokens of a 640x400 frame whatever the size sent (448 px gave the same count: smaller frames
save nothing). Mac Gemma: prefill with the vision tower 240-300 tok/s, decode 45 tok/s, peak 17 GB (a 3-frame glance
once ran out of Metal memory while ollama held another model: the worker now frees its buffers after each glance and
the bench unloads ollama's model). The gate (a person in view, the picture changed, or 10 s idle) skipped 4 of 365
ticks: every clip has someone in it; with nobody at the counter it would skip far more (not measured). "Unusable": a
bare "wave" without the `gesture:` form, or a gesture not in the registry ("smile"): acted on as nothing.

### On the Thor (estimate, not measured)

Does our Edge-LLM Gemma 4 build take images? **Yes, by the robot's own logs**: every eyes look on 12-04 and 12-05
(`~/roplay_data/thor_1205/roplay/eyes/*/result.json`, `vlm` field) records `ChatVlm.check()` against
`127.0.0.1:18090` as "images (saw the test image ('Red'))", and the runbook says "Edge-LLM takes images". That proves
the server accepts an image and its answer depends on it; it does not give a time, the image token budget, or
whether an image request keeps the brain's cached prefix (`docs/vision_plan.md` open question 1).

Published (NVIDIA TensorRT Edge-LLM benchmarks, v0.10.0, Jetson AGX Thor, gemma-4-26B-A4B-it NVFP4, batch 1, one
COCO image = 262 image tokens; `data/social/thor_published.yaml`): ViT 74.2 ms per image, prefill of 284 tokens
73.8 ms, decode 78.9 tok/s with MTP (43.6 vanilla). Our own Thor decider measurement is slower at decode: ~125 ms
a step, ~2.5 tokens a step (~20 tok/s, real 1-2k-token prompts). The estimate uses the published ViT and prefill
and our decode (`clip_bench.thor_latency`): the system text is a fixed prefix the server reuses; the images and the
question are new each time.

| glance | ViT | prefill (new tokens) | decode | total (est.) |
|---|---|---|---|---|
| K=1, "nothing" / a gesture (2-4 tokens) | 74 ms | 278 tok, ~72 ms | 2 steps, 250 ms | **~0.43 s** |
| K=3, "nothing" / a gesture | 223 ms | 802 tok, ~208 ms | 2 steps, 250 ms | **~0.71 s** |
| K=1, a line (15 tokens) | 74 ms | ~72 ms | 7 steps, 875 ms | ~1.05 s |
| K=3, a line | 223 ms | ~208 ms | 7 steps, 875 ms | ~1.34 s |

The Mac is 4-7x slower (measured K=1 1.9 s, K=3 4.6 s median: prefill with the vision tower 240-300 tok/s, decode
45 tok/s, no prefix reuse in the worker).

**Slowdown to conversation replies** (`roplay/social/glance_budget.py`, `results/social/glance_collision_1210.json`):
no glance starts while the person speaks, the brain decides or the robot talks; the only collision is a glance
already running when someone starts to speak. The reply's request goes out when the line's transcript is known
(the 48 labelled lines: 0.35 s at the least for "Stop!", median 1.4 s after the onset, prefetch included). With one
request at a time on the server (worst case; whether Edge-LLM interleaves two is not known):

| glance (est.) | G | replies that wait | mean wait | worst wait | GPU busy while someone is in view |
|---|---|---|---|---|---|
| K=1, 0.43 s | 2 s | 0.2 % | 0.1 ms | 0.08 s | 21 % |
| K=1, 0.43 s | 1 s | 0.3 % | 0.1 ms | 0.08 s | 43 % |
| K=3, 0.71 s | 2 s | 1.2 % | 1.5 ms | 0.36 s | 36 % |
| K=3, 0.71 s | 1 s | 2.4 % | 3 ms | 0.36 s | 71 % |
| K=3 that says a line, 1.34 s | 2 s | 10 % | 32 ms | 0.99 s | 67 % |

So a glance that answers "nothing" or a gesture hardly ever delays a reply (the line itself takes longer than the
glance); one that speaks can hold a short reply up to ~1 s. The stop word does not wait on the decider at all (rules
on partial words, D1). What the table does not cover: the GPU share. A third to two thirds of the GPU's time while
someone is in view goes to glances, next to SAM 3 looks, the pose model and TTS: whether that slows a decode step
that runs at the same time (and the 100 Hz servo loop's CPU) is not known.

**Must be measured on the Thor before it is trusted:**
1. One glance (K=1 and K=3, 640x400 head frames) against `:18090`: wall time, `usage.prompt_tokens` per image (the
   Mac's MLX build makes 280 per image at any size; Edge-LLM's budget may differ), and that the answers match the
   Mac's on the same frames.
2. Whether an image request evicts the brain's cached system prefix (`prefill.reused_tokens` on the next brain turn
   stays > 0), and whether the glance's own system text is reused across glances.
3. Two requests at once: does Edge-LLM queue them (the worst case above) or interleave them; does closing the HTTP
   request free the GPU at once (the policy's `on_conversation: cancel`).
4. The decider's time per decision and first word with glances every 2 s and every 1 s, a person in view, against
   none (the bake-off's job set with a frame source running); the servo loop's counters flat.
5. GPU memory with images (the published row reports ~1.8 GB for the benchmark's own accounting; the server's
   `--max-input-len 8192` fits K=3 at ~1.1k tokens).

### Recommendation

1. **The glance, on the decider's own server, with a 3-frame strip every 2 s, is the better social sense on real
   footage** (more caught, fewer and milder false alarms, and it handles scenes rules can't). Not before the Thor
   numbers below: on the Mac it runs at 4.6 s a glance, too slow to act on.
2. **Run both, with the pose watcher demoted:** its person box is the glance's gate (no person, no glance), its
   `approached` / `left` stay as notes for the brain, and its wave / bow responses are turned off (they were the
   worse false alarms here). A proposal, not measured: a pose event (the head drops, a hand goes up) starts a glance
   at once instead of waiting for the period, cutting the delay without a 1 s period.
3. **Gemma, not a small second model.** Qwen3.5 4B is 2.6x faster on the Mac and catches as much, but reacts to
   nearly everyone; and a second model means more GPU memory and its own engine beside the decider's.
4. **K = 3, not K = 1.** One frame cannot tell a bow from looking down, or a greeting from talking; with one frame
   Gemma caught 1-2 of 4 bows and greeted every talking head.

### Decisions for the user (each with a recommendation)

E1. **Adopt the glance as the social sense** (recommended, after the Thor checks), the pose watcher as its gate and
    for presence notes, its gesture responses off. Alternative: keep the pose watcher acting alone (fast, cheap,
    missed half the waves on real people, 1.3 false gestures a minute).
E2. **What may a glance do on its own?** Gestures: yes (2-4 answer tokens). Spoken lines take ~1 s of GPU on the
    Thor, can hold a reply up to ~1 s, and every Gemma false alarm on the negatives was a line. Recommendation: a
    glance's line goes to the brain as a note ("someone at the counter seems to be talking to you"); the brain, which
    owns the voice, decides whether to speak. Gestures play directly through the body lane.
E3. **Period: G = 2 s** (recommended: GPU ~36 % while someone is in view, 2-4 of 4 bows depending on timing) vs
    G = 1 s (4/4 bows, ~0.8 s quicker, ~71 % of the GPU). Revisit with the pose-triggered glance (recommendation 2).
E4. **Gestures meant for someone else.** Gemma waved back at a person waving through a window to someone else (1-2
    of 2 side-on cases). Accept, or add "only if it is meant for you" to the prompt (a prompt change: re-run the
    bench; the prompt here was frozen before the clips ran).
E5. **Footage.** These clips are stock footage at camera height. Before trusting any rate: record 10-20 minutes from
    the robot's own head camera at the counter (people walking past, waiting, bowing, waving; with consent), label
    them, and re-run `clip_bench` (both watchers) on them.

### Not verified

- Nothing ran on the Thor or the robot. Every Thor time is an estimate (published ViT and prefill for this model on
  Thor, our measured decode speed); the collision numbers assume one request at a time on the server. The Edge-LLM
  build takes images (the robot's own logs), but its image token count, prefix reuse and speed with images were not
  seen.
- Small set: 4 bows and 6 waves toward the camera, 2.25 minutes of negatives. One clip more or less moves a rate a
  lot; the differences between Gemma K=3 G=2 and the pose watcher are 1-3 events.
- The Mac model is the decider's model but not its build: MLX 4-bit QAT here, NVFP4 TensorRT on the Thor; answers on
  the same frames may differ.
- The open-ended scenes were judged by hand by this session (not blind); everything else by the rubric's rules. The
  prompt and rubric were written before the clips ran and not changed after; the prompt was only checked on twin
  capsule frames.
- Labels are good to ~0.5 s (2 frames a second); the delays inherit that.
- The live lane (`SenseLane`, the policy fed with the conversation's states) is exercised by unit tests with a fake
  model only; it is not wired into the brain, the voice loop or the twin's greeting demo; no brain file changed.
  Wiring needed: the voice loop publishes listening / deciding / speaking and the eyes publish looking; the glance
  uses `OpenAIVlm` against `:18090`; notes go through W4 (the brain's state block), gestures through the body lane
  (W3).
- `tests/test_brain_live_social.py::test_time_warp_pauses_and_resumes_on_the_same_path` fails in this worktree only
  because `third_party/genie_sim_robot_model` is not checked out here (the twin model can't rebuild); unrelated.

## The glance is the brain: sight turns wired (2026-12-10)

Branch `glance-wired` (off `g2-runtime` 89207c0, merged with its later head). User decisions of 12-10: the glance is
the robot's social sense and it is a brain turn; the pose watcher is only its gate and the approached / left notes
(its own wave / bow answers off); G = 2 s; skip a glance when nothing changed; a glance at once on a pose-gate event;
the prompt variant "react only if it is meant for you" tried on the bench. Nothing ran on the robot or the Thor; no
frame left this Mac (the models are local: MLX, MediaPipe).

### What is wired

```
 head camera frames -> SightLane.tick (twin: the session's idle hook; live: its own thread, roplay.voice.sight_live)
   pose model -> PoseGate (roplay.social.pose_gate): someone in view? triggers? approached / left -> notes
   Scheduler (roplay.social.glance): a slot every G, or at once on a trigger; skipped while listening / deciding /
            speaking / looking, 1 s after them, while the robot's own arms move, while a glance runs, 6 s after a
            glance that reacted, with nobody in view, or (period slots) when nothing changed since the last glance
   Strip: K = 3 JPEGs over 1.5 s -> Brain.see(strip) -> roplay.orchestrator.sight.see:
       one decision of the brain's own decider: its system prompt and history + one user message (the frames, the
       state block, the sight question); tools offered: act only (sight.yaml `tools`)
       reply "nothing" -> nothing happens, the history is not touched
       reply "say: <line> | saw: <what>" and/or "gesture: <name>" (or a native act call) -> the line is said, act
       plays, the history gets text only:
           user "[sight] You looked (3 frames, the last 1.5 s) and saw: <what>."  assistant <line> + act call  tool <receipt>
   -> "[voice] sight {...}" log line (the console) + small copies of the strip in $ROPLAY_DATA/sight/<session>/
```

- **Brain** (`roplay/orchestrator/brain.py`, +12 lines): `Brain.see(strip)` (delegates to `sight.see`), and the state
  block gets one more line, "Seen without you: 4 s ago a person came up to you", only when the lane has notes (no
  notes: the prompt is byte for byte as before; tested). A sight turn makes at most one tool call and only `act`; any
  other call the model writes is dropped and logged (`dropped`). The answer forms (below: why not free text) are
  parsed by the harness; "| saw: ..." is never spoken, it goes into the history line. A sight turn is decided whole
  (`decide`, not streamed).
- **Switches** (`configs/social/sight.yaml`): `ROPLAY_SIGHT` (sight turns) and `ROPLAY_GESTURES` (act plays registered
  gestures), `1` / `0`. Default ON in the twin session builders (`session.twin_session`, `table_job.table_session`:
  one call, `sight.attach_twin`), OFF on the real robot's voice path (`voice/table_live.py`: `TableLive.open` calls
  `sight_live.attach`, which does nothing unless `ROPLAY_SIGHT=1`). The tests run with both off (`tests/conftest.py`).
  A twin with nobody in it gets no lane at all (no frame is rendered for it): on by default changes nothing on the
  plain demo table; `table_session` with gestures on offers the registry's gestures to `act` and names them once in
  the system prompt.
- **Gestures through `act`** (twin): the builders wrap the skills object (`sight.GestureActs`) so `act(<registered
  gesture>)` goes to the body lane (`next/body_lane.BodyLane.from_brain`: the gesture skill from the current pose, its
  ways in and out, shrunk to fit; the persona's other clips go to the skills' own `act` as before). Gestures from
  `~/roplay_data/gestures/registry_modular` (bow, look_around_head, nod, shake_head, thinking, wave; the `near` caps).
  `tools.py`, `sim/skills.py`, `rehearsed.py` untouched. **On the real robot there is no gesture player**: the wrapper is
  not installed when the robot does not see truth (RealG2), and `act` stays as it is today (recorded, no motion).
- **The live path when switched on** (`roplay/voice/sight_live.py`): a daemon thread ticks the lane at 10 Hz; one lock
  keeps a sight turn and a speech turn apart (a line heard while a glance runs waits for it: `on_conversation:
  finish`); the voice loop's states come from `run.py` (`set_voice`: Interrupt.paused = listening, Interrupt.busy =
  speaking, BrainVoice._busy = deciding; the eyes' lock = looking). **Not wired: a head-camera frame stream on the real
  robot** (design W5): with `ROPLAY_SIGHT=1` on the real arm the session logs "no head-camera frame stream on the real
  arm yet" and stays without sight. The twin arm of a live session uses the twin's own camera.
- **Console**: `voicelog` reads `[voice] sight {json}` into `{"k": "sight", ...}`; the server serves the strip copies
  at `/sight/<session>/<n>_<i>.jpg` from its own `--data` folder (name pattern checked; nothing else is served). The
  conversation shows a dashed marker on the robot's side when a glance led to something ("saw | a man waving at me →
  "Hello there!" + wave", with the glance's time and trigger); the Conversation pane's third view, **Sight**, lists
  every glance (its three frames, the answer, the latency, who was in view, the change share, what started it), every
  run of skipped glances with the reason ("skipped: no change ×3", "skipped: busy: speaking", "skipped: no person") and
  the pose gate's notes. Files: `console_app/src/lib/sight.ts`, `pages/operate/Sight.tsx`, `conv.ts`,
  `Conversation.tsx`, `ui/base.css`; tests `src/lib/sight.test.ts`, `tests/test_sight.py`.


### When to glance: G, triggers, skip when nothing changed (clip bench)

`roplay/social/trigger_bench.py`, results `results/social/glance_trigger_1210.json`. The same 32 real clips, rubric
and Gemma 4 26B-A4B K = 3 answers as the glance section (the 1 s grid), plus 245 calls made at the exact times the
replays needed off the grid (a triggered glance at 3.4 s; `<model>.exact.jsonl`). The live lane's own `Scheduler` and
`PoseGate` are replayed on each clip at 10 Hz (cached MediaPipe heavy keypoints, cached 96 px thumbnails); each glance
takes its ESTIMATED Thor time (0.7 s for "nothing", up to 1.3 s with a line), one in flight, the policy's cooldown and
staleness. A range = the two phases of the 2 s clock (first slot at 1 s or 2 s). "GPU in view" = estimated glance time
/ time someone is in view (5.6 min of the 6.5 min). New since the glance section: **no person in view, no glance** (the
pose gate): it skipped 52 of the 360 G = 1 slots (24-28 at G = 2), and G = 2 catches 1-4/4 bows here, not 2-4/4 (in the
worse phase the stage bow, the dark karate bow and the slow head bow fall between glances or on a "no person" slot:
MediaPipe loses the far stage rows and the dark hall now and then).

| config (prompt: base) | bows (4) | waves (6) | delay s, median | false alarms / min | wrong, all clips | aimed elsewhere (of 2) | glances / min | skipped: no change | GPU in view |
|---|---|---|---|---|---|---|---|---|---|
| G = 1 | 4/4 | 6/6 | 1.3 | 0.89 | 2 | 1 | 47.4 | - | 0.67 |
| G = 2 | 1-4/4 | 6/6 | 1.7-2.3 | 0.44 | 1 | 1 | 23.1-25.4 | - | 0.32-0.36 |
| G = 2 + skip (min share 0.0045) | 1-4/4 | 6/6 | 1.7-2.3 | 0.44 | 1 | 1 | 22.5-25.1 | 2-4 | 0.32-0.35 |
| **G = 2 + rule triggers** (approached, hand up, head down) | 2-4/4 | 6/6 | **1.2-1.6** | 0.44 | 1 | 1 | 29.0-30.6 | - | 0.40-0.42 |
| **G = 2 + rule triggers + skip** (the new default) | 2-4/4 | 6/6 | 1.2-1.6 | 0.44 | 1 | 1 | 28.6-30.3 | 2 | 0.40-0.42 |
| G = 2 + all triggers (+ appeared, any big motion) | 3-4/4 | 5-6/6 | 1.4-2.3 | 0.44 | 1 | 2 | 39.4-41.3 | - | 0.53-0.55 |
| G = 2 + all triggers + skip | 3-4/4 | 5-6/6 | 1.4-2.3 | 0.44 | 1 | 2 | 39.1-41.0 | 2 | 0.53-0.55 |

Skip, threshold swept (G = 2 + skip; G = 2 + all triggers + skip gave the same catches at every share up to 0.05):

| min share (pixels changed > 20 grey levels) | skipped (of ~155 slots) | bows | waves | glances / min | GPU in view |
|---|---|---|---|---|---|
| 0.0045 (a hand and forearm moving at 2 m: the default) | 2-4 | 1-4/4 | 6/6 | 22.5-25.1 | 0.32-0.35 |
| 0.01 | 3-5 | 1-4/4 | 6/6 | 22.3-24.9 | 0.31-0.35 |
| 0.02 | 9-10 | 1-4/4 | 6/6 | 21.6-24.0 | 0.30-0.34 |
| 0.05 | 13-16 | 1-4/4 | 6/6 | 21.1-22.9 | 0.30-0.32 |
| 0.1 | 19-22 | 1-3/4 | 6/6 | 20.2-22.0 | 0.28-0.31 |
| 0.2 | 42-46 | 1/4 | 6/6 | 16.6-18.3 | 0.23-0.26 |

What it says:
- **Triggers buy speed and bows.** The watcher rules' own starts (approached, a hand going up, the head going down)
  start a glance at once: delay 1.2-1.6 s instead of 1.7-2.3 s, the worse phase catches 2 bows instead of 1, for +25 %
  glances (GPU in view 0.41 vs 0.34). G = 1 is still the best catcher (4/4, 1.3 s) at twice the GPU (0.67).
- **"Appeared" and "any big motion" are not worth it**: MediaPipe re-finds people often (37 "appeared" on these clips)
  and talking hands are big motions (85 "moved"): +65 % glances, a wave missed in one phase (walk-up goodbye: a triggered glance
  was running when its slot came), and one more reaction to a bow aimed at someone else. Off by default (`glance_policy.yaml`).
- **Skip when nothing changed costs nothing here and saves little here**: at the geometric threshold it skipped 2-4 of
  ~155 slots and missed nothing; up to 0.05 it still missed nothing (13-16 skipped, GPU 0.30-0.32); at 0.1 it lost a
  bow, at 0.2 three. Stock footage almost never stands still (handheld, tracking, people moving); the still clips
  change by 0.2-7 % of the pixels over 2 s (`change_noise`). On the robot's fixed head camera at a quiet counter it
  would skip far more; how much is a robot-day measurement (the Sight view shows every "skipped: no change").
- False alarms did not change with any of it: the green-screen speaker talking into the lens gets "Hello! How can I
  help you today?" in every configuration (one glance, cooldown after); with all triggers a seated doctor talking into
  the camera got the same instead.

### The prompt variant "react only if it is meant for you"

Added as a variant in `configs/social/glance.yaml` (`variants.meant_for_you`; base = the 12-10 text byte for byte) and
run over the whole 1 s grid (367 calls, Gemma K = 3, 26 min on this Mac):

| prompt | config | bows | waves | delay | false / min | window wave (to someone else) | green-screen speaker greeted |
|---|---|---|---|---|---|---|---|
| base | G = 1 | 4/4 | 6/6 | 1.3 | 0.89 | reacted | yes |
| meant_for_you | G = 1 | 2/4 | 5/6 | 1.7 | 0.44 | reacted | yes |
| base | G = 2 | 1-4/4 | 6/6 | 1.7-2.3 | 0.44 | reacted | yes |
| meant_for_you | G = 2 | 0-2/4 | 4-5/6 | 1.7-2.3 | 0.44-0.89 | reacted | yes |

It fixes neither case it was meant for (the window wave is still answered; a person talking into the lens does face
the camera, so it is "meant for you" by the prompt's own words) and it costs real catches (bows 4 -> 2, waves 6 -> 5
at G = 1). **Kept: base** (`variant: base`). The variant stays in the file for the robot-day footage.

### The sight turn's answer format (found on the twin, not benched)

First wired as free text ("start with what you saw in square brackets, then your line and/or one gesture with act"):
inside the brain's own request Gemma answered "nothing" to a twin person clearly waving at it in 6 of 6 tries (with and
without the brain's system prompt, its tools and its state block; `scratchpad` ablation, the strip in the demo's
`sight/` folder), while the benched glance prompt on the same three frames answered "gesture: wave". In the glance's
one-line forms (`nothing` / `gesture: <name>` / `say: <line>`, plus "| saw: <what>") inside the brain's context it
reacted. So a sight turn asks for those forms and the harness turns them into the turn's usual parts (the line said,
`act(<gesture>)` called, both kept in the history as an assistant message with its tool call); a native tool call is
still taken. The question comes after the state block (the frames, the state, then the question, as the glance). The
brain-turn wording itself (`sight.yaml request`) was not re-run on the 32 clips: the bench numbers above are the
standalone glance's.

### The greeting demo with sight turns (twin)

`python -m roplay.social.greeting --sense glance [--bow with_thanks|after_reply]` (`roplay/social/greeting_glance.py`):
the demo table, the capsule person (CMU 141_27 walk, then CMU 111_37 wave, then CMU 111_02 bow after "Thank you"),
speech scripted; speech turns by the stand-in decider (0.46 s each, as before); **sight turns by Gemma 4 26B-A4B on
this Mac** (mlx-vlm's local OpenAI-style server, offline, `127.0.0.1` only), **each taking its estimated Thor time on
the twin's clock** (`thor_sight_s`: published ViT and prefill for this model, our decode steps; 0.8 s for "nothing",
1.5-1.8 s for a line), not the Mac's 12-49 s. The pose gate: MediaPipe heavy on the twin's own head-camera frames.
Gestures: `registry_modular` at the near caps. Videos and timelines:

| run | video (10 frames per twin s, played 3x) | timeline |
|---|---|---|
| bow while saying thank you | `~/roplay_data/social/greeting_glance_1210_with_thanks/greeting_glance.mp4` (538 frames, twin 54 s, wall 160 s) | `results/social/greeting_glance_1210_with_thanks_timeline.json` |
| bow in silence after the reply | `~/roplay_data/social/greeting_glance_1210_after_reply/greeting_glance.mp4` (618 frames, twin 62 s, wall 270 s) | `results/social/greeting_glance_1210_timeline.json` |

| twin s | what happened (run "after reply"; the other is the same up to 46 s) |
|---|---|
| 0.0-4.6 | the person walks up |
| 1.3 | glance (period): `say: Hello! I am ready to help you. \| saw: a person standing in front of me` -> said at 3.07 (1.78 s est.) |
| 5.6 | the person starts to wave; 6.4 the pose gate's hand-up trigger is held by the cooldown after the first reaction |
| 7.37 | glance (trigger: hand_up): `say: I am ready to help!` -> said at 8.90: **the wave answered 3.3 s after it began, in words, no gesture** |
| 9.9 | person: "Could you put the can in the bin, please?" -> order, fetch; the weather chat answered beside the pick (as before); no glance while the arm moves |
| 44.7 | "Done, it's in the bin."; 46.3 "Thank you so much!"; 48.2 "You're welcome!" |
| 49.4-50.4 | the bow (silent, after the reply); 50.72 glance (trigger: head_down): `nothing \| saw: a person standing in front of me`; 52.1, 53.5 the same |

What it says:
- **The wiring works end to end**: frames -> pose gate (in view, triggers) -> scheduler (skips while listening /
  speaking / just after, "no change" 4x) -> the brain's own decider with the frames -> a spoken line -> the history
  line; the console shows it (below).
- **Gemma greeted in words and never chose a gesture** in these turns (both reactions were `say:`, the same in the two runs: temperature 0), and **did not
  recognise the capsule figure's bow** (3 glances during and after it: "nothing"). The figure is a capsule body; the
  bench's real bows were caught. Not tuned further on the twin (it is not the evaluation set).
- **Conversation first hides a bow said with "thank you"**: in the first run the person bowed while speaking; every
  slot in it was "busy: listening / speaking" or the quiet gap after, and the first glance after it (52.1) saw a
  person standing. A thank-you is a speech turn: the brain answers it (it could add `act(nod)` there).
- Gemma adds "| saw: ..." to "nothing" too (12 tokens instead of 2: ~0.5 s more per quiet glance on the Thor, est.).
- Gestures through `act` in the twin were exercised by `tests/test_sight.py::test_twin_table_session_plays_a_registered_gesture`
  (the table session, `act(nod)` -> the modular nod played from the crouch, 12.5 s of twin time), not by a sight turn.

### The console (screenshots on a fake console, port 8812, replaying the "after reply" run)

`scripts/social/sight_console_replay.py` turns a twin run into a console log (its speech, tools and the lane's own
sight lines at their twin times; the strips served from the run's `sight/` folder); `scripts/console_sight_shots.py`
takes the shots (headless Chrome). Shots (not in the repo): `/private/tmp/claude-501/s/651001242179/scratchpad/glance_ui/shots/`
`operate_chat_top.jpg` (the conversation with the two "saw ... ->" markers), `operate_chat.jpg`, `operate_trace.jpg`,
`operate_sight.jpg` / `operate_sight_top.jpg` (the Sight view: frames, answer, time "1.3 s est. (17.1 s here)", gate,
change share, "skipped: no change"), `operate_sight_no_skips.jpg`. A replay has no live session, so the shots hide
the console's "No session running" notice over the chat (the Sight view shows its list without it). An earlier
layout check on a real clip with a canned brain: `glance_ui/dev_shots/` (dev only).

### Switches and how to run

| what | where | default |
|---|---|---|
| sight turns | `ROPLAY_SIGHT=1/0` (sight.yaml `env_sight`) | on in `twin_session` / `table_session` (a lane only when a person is in the twin), off in `TableLive.open` (the voice path, twin or real arm) |
| gestures through act | `ROPLAY_GESTURES=1/0` | on in the twin builders; never on the real robot (no player) |
| gesture registry | `ROPLAY_GESTURE_REGISTRY`, sight.yaml `gesture_registry` | `~/roplay_data/gestures/registry_modular` |
| strip copies for the console | `ROPLAY_SIGHT_DIR`, else `$ROPLAY_DATA/sight` | none written when neither is set |
| period, skip, triggers | `configs/social/glance_policy.yaml` | G = 2 s; skip at 0.0045; triggers approached, hand_up, head_down |
| prompt variant | `configs/social/glance.yaml variant` | base |

    python -m roplay.social.trigger_bench thumbs | fill | score --out results/social/glance_trigger_1210.json
    python -m roplay.social.clip_bench glance gemma4-26b-a4b-mlx --k 3 --variant meant_for_you
    python -m roplay.social.greeting --sense glance --bow after_reply --out ~/roplay_data/social/greeting_glance_1210_after_reply
    pytest -q tests/test_sight.py          # 17, ~4 s (one plays a gesture in the twin); vitest src/lib/sight.test.ts

### Not verified (sight turns)

- Nothing ran on the robot or the Thor. Every Thor time is an estimate (published Edge-LLM ViT and prefill for this
  model, our measured decode steps). Whether Edge-LLM takes images and tools in one request, keeps the brain's cached
  prefix across a sight turn, and how a sight turn's GPU time affects a decision running next to it: the Thor checks
  of the glance section, plus one new one: a sight turn as the brain's own request (the history and tools with three
  images) against `:18090`.
- The real robot has no head-camera frame stream for the lane (W5) and no gesture player; with `ROPLAY_SIGHT=1` on
  the real arm the session says so and runs without sight. The live thread, the voice states and the lock were
  exercised by unit tests and the twin only.
- The bench numbers come from the standalone glance prompt on 32 stock clips (people at camera height, studio light),
  replayed on the Thor estimate; the brain-turn sight request (sight.yaml) uses the same wording and answer forms plus
  "| saw:", asked inside the brain's system prompt, history and tools: checked on twin strips and the two demo runs
  only, not re-benched on the clips.
- The live thread's lock, the voice states from run.py and the twin-arm frames in a live session ran only in unit
  tests; no live voice session with ROPLAY_SIGHT=1 was started.
- The change threshold is from geometry (a hand and forearm moving at 2 m), not measured on the robot's head camera:
  its noise and auto-exposure decide how often "no change" really fires at the counter.
- The twin demo's speech turns are the stand-in decider (`gold.py`); its sight turns are Gemma on this Mac with the
  Thor estimate as twin time.

### For the user (each with a recommendation)

F1. **Triggers: the watcher rules' starts only** (approached, hand up, head down; set): 0.5-0.7 s sooner, +25 % glances.
    "Appeared" and "any big motion" cost +65 % for nothing on these clips (off, one line each to turn on).
F2. **Skip when nothing changed: kept at the geometric threshold** (0.0045). It saved 1-3 % of glances on stock
    footage and missed nothing up to 0.05; measure on the robot's head camera at the counter before raising it.
F3. **Prompt: base kept**; "only if it is meant for you" lost catches and fixed neither target case.
F4. **A bow said with "thank you" is the speech turn's to answer** (conversation first blocks the glance while
    they speak): recommend letting the brain's reply to thanks carry `act(nod)` / `act(bow)` when the persona would,
    rather than glancing during speech.
F5. **Gemma answered greetings in words, never with a gesture, in the brain's sight turns on the twin** (the bench's
    standalone glance chose gestures 53 times in 365): check on robot-day footage before deciding whether a sight
    turn should be nudged toward gestures (the line costs ~1 s of decode on the Thor, est.; a gesture name 2 tokens).

## One rule for when to glance: something changed nearby (2026-12-10, second round)

Branch `glance-near-gate` (off `g2-runtime` 6a6074b). User decision: drop the pose model as the glance's gate, the three
rule triggers and the whole-frame "no change" skip (background motion defeated the skip; background people counted as
"in view"). **One rule: glance when something changed within R metres of the robot since the last glance, at most
once per gap (2 s); otherwise no glance.** Conversation first and the cooldown after a reaction stay. Nothing ran on
the robot or the Thor; no frame left this Mac (the depth model, Gemma and the twin are local).

### The gate (code)

`roplay/social/near_gate.py` (`NearScheduler`, `NearChangeGate`, `OwnBodyMask`); numbers and their sources:
`configs/social/glance_policy.yaml` `near`. The pose-gated policy is archived as it was
(`configs/social/archive/glance_policy_pose_1210.yaml`; `roplay.social.pose_gate`, `glance.Scheduler` and
`trigger_bench` stay, the bench runs them as the comparison). The sight lane (`roplay.orchestrator.sight.SightLane`)
takes colour + depth frames instead of a pose source; `attach_twin`, the live thread (`roplay.voice.sight_live`) and
the greeting demo pass the twin's head depth (`twin_depth`). The "approached / left" notes are gone (the brain reads
arrivals from the frames; `SightNotes` stays, unused: the prompt is byte for byte as before without notes).

```
 head colour + depth (registered to colour, the driver's way) -> both shrunk to 160 x 100 (grey by area, depth nearest)
   NEAR     a pixel with a depth reading under R in this frame or in the reference (the last glance's newest view)
   CHANGED  grey moved > 20 levels AND depth moved > max(3 cm, 4 x sqrt(2) x sigma(z)) or gained / lost a reading
   NOT ME   the robot's own pixels: its model at the frame's joints (the eyes' 3-D self filter, as the in-hand and
            drop checks use it on the robot), out to R + 1 m
   share = near & changed & not me, of the whole view; the strip's 3 frames, the most of them
   glance  when share >= min_share (a hand and forearm at R, old place + new) or >= 2 % of the view lost its reading
           and changed colour (something closer than the camera reads), the gap since the last glance has passed,
           nobody is speaking / deciding / talking / looking (+ 1 s), the robot's arms are still, no glance is running,
           and the 6 s cooldown after a reaction is over
   skip reasons (the console's Sight view): "nothing changed nearby", "busy: <state>", "busy: quiet gap after the
           conversation", "busy: own arms moving", "busy: a glance is running", "cooldown", "no depth frame"
```

- **Grey AND depth.** Colour alone is light (auto-exposure, shadows a passer-by casts on the near floor); depth alone is
  sensor noise and the dropouts at every depth edge; a person moving changes both. `signal: color | depth | either` is
  one line to switch (benched below).
- **Invalid depth (0).** A pixel with no reading in either frame is not near; gaining or losing a reading counts as a
  depth change (near in the other frame); a share of the view that lost its reading and changed colour means
  something is closer than the camera reads (a palm over it): a glance. No depth stream at all: no glance, "no depth
  frame" (the real robot has no frame stream for the lane yet, design W5).
- **First view.** The first view is the reference (a person already standing still is not news); after the robot's
  own arms or head moved (pick, gesture: `blind_when_arms_move`), the next view is.
- **The robot's own body**: generalised from the old "skip while the arms move" to a pixel mask from the model at
  the frame's joints, so the robot in view never counts (holding a can up, the arm settling after a move). The skip
  while a pick or gesture runs stays (a policy line): during those the view is the robot's business.
- **Distance = range, not z.** R is compared with the metres along each pixel's ray (the depth's z times the ray's
  length, from the head camera's intrinsics). The head looks down at the counter, so the depth image's z reads an
  upright passer-by nearer than they are: in the twin the 3 m walker's z was 2.39 m and the gate glanced 13 times in
  30 s by z, never by range (`near.distance`).

### Clip bench (real footage, ESTIMATED depth)

`roplay/social/near_bench.py`, results `results/social/glance_near_1210.json`. Same 32 clips, rubric
(`data/social/glance_rubric.yaml`), Gemma 4 26B-A4B K = 3 answers and ESTIMATED Thor timing as the 12-10 trigger
bench; the live lane's `NearScheduler` replayed at 10 Hz. A glance at a time the cache lacked was asked of Gemma on this
Mac for that exact time (593 new calls in 2 rounds, ~5 s each, `<work>/glance/<model>.exact.jsonl`, rows marked
`near_bench`); no answer is missing in any row below. The comparison row is the archived `trigger_bench`
"G2+rule-trigger+skip" (both phases of its 2 s clock; it reproduces the 12-10 table's numbers).

**Depth is estimated**: the stock clips have none. Depth Anything V2 Metric Small (Indoor = Hypersim, Outdoor =
Virtual KITTI 2; run locally on MPS, offline; `scripts/social/clip_depth_worker.py`), 160 x 90 per frame at 10 Hz,
~4 min for both models on all clips. Licence: the upstream repository puts the Small model under Apache-2.0 (Base /
Large / Giant: CC-BY-NC-4.0); the Metric Small cards on Hugging Face state none of their own: bench use only, not
shipped. The primary is the Indoor model on every clip: the per-clip indoor / outdoor choice decided first
(`data/social/clip_scenes.yaml`, from the written descriptions) put the Outdoor model on close-ups it reads as far (the
boy holding a turtle "close to the lens": 6.6 m; the night walker "until her face fills most of the frame": 4.8 m;
Indoor: 1.0 m, 1.8 m); Indoor reads the far stage ("10-15 m") at 4.9 m, still outside every R swept. Both other
choices are scored. The clips' lenses are not known, so the bench compares R with the estimate's z. The estimate's own
noise, measured on the still clips at pixels under 4 m whose grey did not change (2 s apart): p99 |dz|/z = 0.23 for
Indoor (the dune and the smoker flicker; the seated doctor alone: 0.027), used as the bench's relative depth threshold
(`near.depth_noise.rel`; 0 on the robot).

| config | bows (4) | waves (6) | delay s, median | false alarms / min | aimed elsewhere (of 2) | glances / min | glances on the 2 walk-past clips | GPU share, all clip time (Thor est.) |
|---|---|---|---|---|---|---|---|---|
| **current default: G = 2 + rule triggers + skip** (pose gate) | 2-4/4 | 6/6 | 1.2-1.6 | 0.44 | 1 | 28.6-30.3 | 8 | 0.34-0.36 (0.40-0.42 of the time someone is in view) |
| near gate R = 1.0 | 0/4 | 2/6 | 1.5 | 0 | 0 | 2.6 | 0 | 0.03 |
| near gate R = 1.5 | 0/4 | 4/6 | 0.6 | 0 | 1 | 9.2 | 0 | 0.11 |
| near gate R = 2.0 | 1/4 | 5/6 | 0.8 | 0.44 | 2 | 15.2 | 0 | 0.18 |
| **near gate R = 2.5 (the default)** | 2/4 | 5/6 | 0.8 | 0 | 1 | 20.9 | 0 | 0.24 |
| near gate R = 3.0 | 1/4 | 5/6 | 1.9 | 0 | 1 | 24.2 | 4 | 0.28 |
| R = 2.5, threshold x0.5 | 2/4 | 5/6 | 1.4 | 0 | 1 | 21.7 | 0 | 0.25 |
| R = 2.5, threshold x2 | 2/4 | 5/6 | 0.9 | 0.44 | 2 | 19.7 | 0 | 0.23 |
| R = 2.5, colour only | 2/4 | 4/6 | 0.9 | 0 | 2 | 23.4 | 6 | 0.27 |
| R = 2.5, colour or depth | 2/4 | 4/6 | 0.9 | 0 | 2 | 23.4 | 6 | 0.27 |
| R = 2.5, depth model per clip (indoor / outdoor) | 2/4 | 2/6 | 0.9 | 0 | 1 | 15.9 | 0 | 0.18 |
| R = 2.5, Outdoor depth on every clip | 0/4 | 0/6 | - | 0 | 0 | 0.3 | 0 | 0.00 |

The near rows block glances during the 6 s cooldown after a reaction (as the live lane does); the pose-era replay
only dropped the reactions. Without the block R = 2.5 makes 24.2 glances a minute with the same catches.

What it says:
- **Background motion no longer costs glances.** The walk-past clips (office workers at "8-10 m", a man crossing a
  plaza) got 8 glances under the current default and none at R <= 2.5; the three still scenes 18 (dune in the wind 7,
  smoker 4, seated doctor 7) against 3 (all on the dune, where the Indoor estimate flickers). Glances a minute -27 to
  -31 %; GPU share 0.24 vs 0.34-0.36 of all clip time.
- **No false alarm at R = 2.5** (the current default greets the green-screen speaker talking into the lens, 0.44 a
  minute; at R = 2.0 the near gate does too, at a time the 2.5 run was in its cooldown).
- **It misses what happens beyond R, by design**: the stage bow (12 people at "10-15 m"), the three men waving against
  a wall (estimated 3.6 m), and the slow meditative head bow (2.0 m: a head lowering over 9 s changes too few pixels
  per 2 s; the current default caught it in one phase, 4.7 s late). Of the 6 bows / waves whose person the estimate
  puts within 2.5 m (torso median), the near gate caught 5, the current default 5-6.
- **Quicker when it catches**: delay median 0.8 s vs 1.2-1.6 s (a glance starts as soon as the change passes the
  threshold and the gap allows, not on a 2 s clock or a pose rule's start).
- **Both signals matter**: colour only or either signal at R = 2.5 glanced at the walk-past clips 6 times and lost a
  wave; the threshold x0.5 / x2 changed little here (in the twin, x0.5 let the 3 m passer-by in: below).
- **This bench cannot set R**: the people in stock footage stand where the camera operator put them (1-12 m,
  estimated), the depth is a monocular estimate (the two models disagree by up to 4x on the same person: the seated
  doctor 2.7 m Indoor, 11.8 m Outdoor) and no clip is a counter. R comes from the twin's counter geometry (below) and is
  to be checked on robot-day footage with real depth.

### Twin: the far walker and the counter person (twin depth, sensor noise on)

`roplay/social/near_twin.py`, results `results/social/glance_near_twin_1210.json` (one head frame a second:
`~/roplay_data/social/near_twin_1210/`). The demo table, head at the demo's social gaze; the twin's own head colour and
registered depth with its sensor flaws (range-squared depth noise, holes, edge dropouts, colour noise, exposure
flicker); 30 s per scene; the gate only (a glance = the scheduler's go, 0.8 s each, Thor estimate); every
configuration replayed on the same rendered frames. Passer-by: CMU 2_01 (a plain walk; twin_person's "walk", 138_11,
is a "Story" whose arms reach 0.7 m toward the robot), back and forth across the view behind the counter.

| scene | geometry (from the head camera) | R = 1.5 | R = 2.0 | **R = 2.5** | R = 3.0 | R = 2.5 by z | R = 2.5, x0.5 | R = 2.5, colour or depth |
|---|---|---|---|---|---|---|---|---|
| walker, 3.0 m from the robot | hips 2.79-3.32 m, nearest point 2.47 m | 0 | 0 | **0** | 15 | 13 | 7 | 15 |
| walker, 3.5 m | nearest point 2.96 m | 0 | 0 | **0** | 0 | 0 | 0 | 15 |
| walker, 4.0 m | nearest point 3.46 m | 0 | 0 | **0** | 0 | 0 | 0 | 15 |
| counter person: walks up, waves, bows | standing hips 1.80 m, nearest point 1.34 m | 0 | 7 | **7** (walk-up 2, wave 2, bow 2, after it 1) | 8 | 8 | 8 | 15 |
| counter person + walker at 3.5 m | as above | 0 | 7 | **7, at the same times as without the walker** | 8 | 8 | 8 | 15 |

Own body: nobody in view, the robot's right arm swinging through it, the arms-moving skip OFF so only the mask stands
in the way: mask on 0 glances in 16 s, mask off 8 (every gap); mask off with the policy's arms-moving skip: 0. The mask
costs 3.5-3.8 ms a frame on this Mac (median per scene; p90 under 4.3 ms).

- **R = 2.5 sits between the counter person and the passer-by**: 1.5 never saw the person at the demo table (hips
  1.80 m), 3.0 glanced at the 3 m passer-by every gap; 2.0 works here but leaves 0.2 m behind the standing hips.
- **Grey AND depth keeps the passer-by out**: either one alone glanced every gap in every scene (shadows on the near
  floor; depth noise and edge dropouts). Half the geometric threshold let the 3 m walker in 7 times.

### The greeting demo on the near gate (Gemma on this Mac, Thor-estimated time)

`python -m roplay.social.greeting --sense glance --bow after_reply --walker 3.5`: the 12-10 demo plus a person walking
back and forth behind the counter 3.5 m away the whole time; the twin's own head depth (this session builder renders
without sensor noise). Video `~/roplay_data/social/greeting_glance_near_1210/greeting_glance.mp4`, timeline
`results/social/greeting_glance_near_1210_timeline.json`.

| twin s | what happened |
|---|---|
| 1.4 | glance (near change: the person walking up): `say: Hello! I am ready to help you with the items on the table!` |
| 5.6 | the person starts to wave; the robot is still saying its line (busy: speaking), then the 1 s quiet gap |
| 8.32 | glance: `say: I am ready to help!` -> the wave answered 4.2 s after it began (Thor est.), in words |
| 9.9-48.3 | the order, the pick with the weather chat, "Thank you so much!" / "You're welcome!" (no glance: busy) |
| 49.5 | the bow starts; 50.18 glance: `nothing` (the head just starting down); 52.26 glance: `gesture: bow` (saw: "person bowing to you") -> answered 2.7 s after it began (est.); the body lane's bow did not fit (failed), its fallback nod played |

Four glances in 54 twin seconds, none started by the walker (between them "nothing changed nearby" while the walker
crossed). Against the 12-10 run (pose gate): the bow is now answered with a bow gesture (then three glances during and
after it answered "nothing"); the wave in words as then.

### Must be set on robot day (from the head camera's own footage at the real counter)

1. **R**: where people stand at the real counter (the twin's demo table puts their hips 1.8 m from the head camera; a
   counter 0.6-0.8 m deep would put them nearer) and where passers-by walk. R goes between the two.
2. **Depth noise** (`near.depth_noise.sigma_at_1m_m`: 5 mm from A0's robot measurement, x4 sigma): the p99 of the
   still-scene frame-to-frame depth change at 1-3 m from the real head depth, and how many edge pixels drop per frame.
3. **The threshold** (`min_share`, a hand and forearm at R) and **pixel_delta** (20 grey levels) against the real
   camera's auto-exposure: count "nothing changed nearby" vs glances over 10-20 minutes with people walking past.
4. **The own-body mask** on real frames (the self filter's pad is the eyes' 3 cm; 6 cm on the wrist camera modules).
5. A head-camera frame stream for the lane on the real robot (W5) does not exist yet: with `ROPLAY_SIGHT=1` on the
   real arm the lane still stays off and says so. (Built in the third round, below: the head feed and head ownership.)

### Not verified

- Nothing ran on the robot or the Thor; every Thor time is the glance section's estimate.
- The clip bench's depth is a monocular estimate on stock footage; its "within R" counts depend on it. The twin's depth
  is rendered, its noise the twin's model.
- The greeting demo's session builder renders without sensor noise; the gate-only twin run had it on.
- The own-body mask was checked in the twin only, where the model is the robot exactly; on the robot the gap between
  model and reality is the eyes' (1.5-3 cm forearm slivers, 2026-12-01).

Tests: `tests/test_near_gate.py` (11), `tests/test_sight.py` (17: the lane on the near gate, the archived scheduler and
pose gate), console `src/lib/sight.test.ts` (the new skip reasons, `gateText`).

    python -m roplay.social.near_bench depth | noise | fill | score --out results/social/glance_near_1210.json
    python -m roplay.social.near_twin --out results/social/glance_near_twin_1210.json --frames ~/roplay_data/social/near_twin_1210
    python -m roplay.social.greeting --sense glance --bow after_reply --walker 3.5 --out ~/roplay_data/social/greeting_glance_near_1210

## The glance on the real head: a frame feed and who owns the head (2026-12-10, third round)

Branch `glance-head-feed` (off `g2-runtime` 4b696b3). It follows the user's head-ownership decision (above): idle,
the glance owns the head; during a task, the task or action that uses the head holds it, and the glance takes over
again once the head is free. This closes W5 (a head-camera frame stream for the lane on the real robot) in code.
Nothing ran on the robot or the Thor. No frame left this Mac, and the tests use synthetic frames only.

### The frame feed (`roplay/runtime/g2/head_feed.py`)

- **One camera owner.** The voice process already holds the GDK (`table_live._real_robot`: one `gdk()` for the
  process's life). `RealG2.head_camera()` (new, +9 lines) opens that process's one GDK `Camera`, for head colour and
  depth only, as `console/feed.py` opens its camera groups. It is never closed, because `close_camera` could stop the
  camera for every process. The in-hand check (`sees_in_hand`) used to open its own `g.Camera()` lazily. It now uses
  the same object. The eyes' looks and the drop check keep their own one-shot `capture_view.py` child process, which
  is not a stream: a process per frame at 10 Hz is not an option. W5's "the eyes' capture hands frames over" therefore
  became "the voice process's camera, shared".
- **A read** happens at the lane's rate (`near.rate_hz`, 10 Hz), and only while the lane looks. It reads the newest
  colour frame (`get_latest_image`, no wait, as `feed.py` polls), then the depth frame nearest the colour frame's
  stamp (`get_nearest_image`, `cam_snap.py`'s pairing; the depth is registered to colour by the driver). The
  joints come from the same GDK Robot handle right after. Frames are decoded as `capture_view.py` decodes them (raw
  RGB or JPEG; Z16 or PNG) and copied, because the GDK may reuse its buffer. A pair whose depth is more than one frame
  period from its colour frame is dropped. Frames are stamped on the lane's clock at the read; the camera's stamps
  are kept only for the age statistic, because they come from another clock.
- **Measured on the robot, logged.** Every 60 s the feed writes a plain-text line, `[voice] sight   feed: <frames/s>
  ... decode p50/p90 ... age p50/p90 (wall - camera stamp)`. These are the robot-day numbers for the camera rate and
  the latency. Numbers: `configs/social/head.yaml` `feed`.
- **No reads during a pick.** While the arms move (`blind_when_arms_move`) or the head is not the glance's, the lane
  reads no frame. On the Thor, no JPEG is decoded in the voice process while a servo segment streams.

### Who owns the head (`roplay/social/head_owner.py`)

```
 HeadOwner     the one register of holders: Hold(who, since). Claimed explicitly (`with owner.holding("..."):`) or
               polled from sources: another process's head move (motion_gate.head_busy(): an eyes look's sweep / aim
               and its way back; the holder is the text before ", back in", so its `since` stays put), and the eyes'
               look in this process (TableLive._eyes_lock). The glance is never a holder.
 HeadArbiter   per lane tick, in this order:
                 held                              -> "head in use: <who>"  (the log line carries holder + held_s)
                 head/torso joint speed > 0.065 rad/s -> "head moving"
                 turned > 6.5 mrad since the view's reference pose (a slow drift) -> "head moved"
                 still for less than 0.5 s          -> "head settling"
                 else free
 SightLane     not free -> drop every frame kept, rebase the near gate (its next view is the reference), log the skip,
               and keep the conversation's quiet gap running. Free -> as before.
```

- **Thresholds and their sources** (`configs/social/head.yaml`). Half a pixel of the near gate's grid: f_grid =
  305.44 x 160 / 640 = 76.4 px/rad. A drift of 0.5 / 76.4 = 6.5 mrad shifts the gate's view by half a grid pixel,
  and 0.065 rad/s does the same between two frames the lane looks at (0.1 s). Settle: 0.5 s, `capture_view.py`
  `HEAD_SETTLE_S` (the eyes' "still after the move before the shot", robot 12-11). The joints checked are the profile
  groups `head` and `body`: a torso lean or turn moves the camera too, and a joint's angle stands in for the camera's
  turn.
- **A head move never reads as a change.** The near gate used to rebase after the robot's own motion, but the
  strip's older frames (taken during the motion) were still compared with the new reference. The robot glanced at
  its own move as soon as it stopped. This held for the arms as well: `tests/test_head_owner.py` reproduces both with
  the frame drop switched off. The lane now drops its frames whenever the robot itself moves (head not free, or arms
  moving with `blind_when_arms_move`). The twin paths get the fix too.
- **Where a task claims the head.** In a live session, `table.head_owner` is set by `sight_live.attach`:
  `with table.head_owner.holding("closer look"): ...`. In the twin, `head_arbiter(robot, clock)` gives the lane's
  `.owner`. No task in `tools.py`, `sim/skills.py` or `rehearsed.py` claims it yet (those files were not touched). Head
  use today is the eyes' (its lock, the motion gate's record); a pick's arms are the policy's "own arms moving".

### Switches

`ROPLAY_SIGHT=1` now starts the lane on the real arm as well, on the head feed. It stays OFF by default on the voice
path (`sight_live.attach`) until robot day. The twin builders add the head arbiter with the twin's joints (no other
holders there). Console Sight view: head skips are amber, "skipped: head in use: the eyes' look, 4.0 s ×12"
(`headSkip`, `skipText`).

### Follow-up, not built: gaze

The glance turning the head toward a person, to keep them in view or to look at whoever spoke, is not built. That
would make the glance a holder of the head (a head move, the gate rebased after it), with the same arbitration
against tasks.

### Must be checked on robot day

1. **The camera rate on the Thor:** the feed line's frames/s at `near.rate_hz` 10 (the camera's 30 Hz), how often
   "same" (no new frame) or "no depth" occurs, and the decode time (JPEG at 640 x 400) on the Thor's 3 cores. Also
   check that the voice process's servo gaps (`[servo]` p99) do not change with sight on and idle.
2. **The head-still threshold:** the head's joint readings at rest (encoder noise against 0.065 rad/s and 6.5 mrad),
   how long the head really rings after an eyes sweep (against the 0.5 s settle), and the torso joints at rest.
3. **Latency:** the feed's age (wall minus the camera stamp, if the clocks agree) and the time from a person's move to
   the glance's start.
4. That `g.Camera([kHeadColor, kHeadDepth])` in the voice process coexists with `capture_view.py`'s and the
   console feed's cameras (`feed.py` drops its own, never closes it), and that a GDK camera read from the sight thread
   is safe next to the servo thread's joint reads.

### Not verified

- Nothing ran on the robot or the Thor. The GDK calls (`get_latest_image`, `get_nearest_image`, `Camera([...])`) are
  the ones `feed.py`, `cam_snap.py` and `capture_view.py` already use on the robot. The feed itself was exercised on a
  fake camera only (raw RGB and JPEG colour, Z16 depth, a skewed pair, no frame yet).
- The in-hand check (`ROPLAY_IN_HAND=1`, off by default) now opens a camera for head colour and depth instead of all
  cameras. It reads head depth only, but this is not run on the robot.

Tests: `tests/test_head_owner.py` (12: the owner and its sources, the derived thresholds, the arbiter; a task
holding the head means no glance and "head in use: ..." with holder and held_s, with glances resuming after the
release, the settle and a fresh strip; a head turn means no false change, against a control that glances without
the arbiter; frames from an arm move are dropped; the feed on a fake camera; the real-arm attach on the shared
camera, no frame read while held); console `src/lib/sight.test.ts` (head skips).

    pytest -q tests/test_head_owner.py tests/test_sight.py tests/test_near_gate.py

## Social session (checkpoint 1.5): speech turns that see, a session with no table (2026-12-11)

Branch `social-session` (off `g2-runtime` cb03398; `robot-gesture-play` d816983 merged in). Checkpoint 1.5 of the
12-11 plan (docs/roadmap.md): start a session from the console and chat; the robot greets, gestures as it sees fit,
says honestly what it can't do (no dance exists), answers about what it sees, reacts to a close wave or bow through
the glance. Nothing ran on the robot or the Thor; no frame or image left this Mac (Gemma 4 on the local MLX server).
Runbook for 12-12: `docs/runbook_1212_social.md`.

### What is built

```
 console Setup: scenario Social (configs/scenarios/social.yaml), Arm Twin / REAL, Setup's speed (the same loud
   FAST SPEED note and --speed as the table session), Start session -> run.py --scenario social -> SocialLive.open
 SocialLive (roplay/social/session_live.py): no table, no eyes, no read-back
   SocialBrain: only `act` (SocialToolBox: session.yaml tools), a system prompt with nothing about tables (the job,
     the persona, the gestures it can play -- or "you cannot move" -- and the rules: the listed gestures are the only
     ways it can move, say what you can't do; say only what you can really see), a state block "Your body: still /
     moving" (SocialBrain._state)
   the sight lane: roplay.voice.sight_live.attach(..., default=True): ON in this scenario only (ROPLAY_SIGHT=0 still
     turns it off; the other sessions keep their default: off on the real robot's voice path). Frames through a
     FrameTap, so speech turns take the lane's newest read (one reader of the camera)
   gestures (roplay/social/gesture_seam.py): real = real_gestures.attach_real_gestures(session, robot, scene=<the
     newest eyes look the console passes, else the measured table>, head_owner=<the lane's>, registry_dir=...): the
     brain is offered the CLEARED gestures only; PreRehearse rehearses every cleared gesture from the current pose
     in a niced thread at start, after each gesture and every 450 s, through the player's own reuse (the first wave of
     a chat does not wait ~6 s for its rehearsal); twin = the body lane; none = act not offered
   speech turns see (roplay/social/speech_sight.py SeeingDecider, around the PrefetchDecider): the newest head frame
     (<= 1.5 s old) goes in front of the person's line in the request only; the history keeps text only; one frame
     per line, so prepare()'s prefetch and hear() send the same picture and the prefetch still hits
```

Small edits outside the new modules: `run.py` (+ the `social` branch in `_build_brain`), `sight_live.attach`
(`default`, `arms_moving` parameters; the twin frames as `twin_live_frames`), console `server.py` (`social` in
`ARM_SCENARIOS`, `SPEED_SCENARIOS`, the look for the gestures' rehearsal), `console_app/src/lib/picks.ts` (the arm chip
for Social; static rebuilt). `brain.py`, `table_live.py`, `real_g2.py` and the off-limits files are untouched.

### Every speech turn sees, or a cheaper rule? (the bench)

`roplay/social/speech_sight_bench.py`, results `results/social/speech_sight_1211.json` (64 requests, 145 s). Each
still asked through the social session's own brain (its system prompt, its tools with the gestures bow / nod /
shake_head / wave, a greeting in the history), streamed as live, Gemma 4 26B-A4B 4-bit on this Mac (mlx-vlm server,
the robot decider's request settings, temperature 0.2): once as plain text, once with the still as the head frame.
Stills (`data/social/speech_sight_stills.yaml`): frames of the local licensed clips (people) and 16 renders of the
MuJoCo Menagerie Shadow Hand holding up 0-5 fingers on two backdrops from three angles (a robot-hand PROXY:
`scripts/social/shadow_hand_stills.py`; the clips have only 0, 1, 5 and 10 raised fingers). The twin person has no
fingers (capsules), so it gives no finger material.

| set | with the frame | text only |
|---|---|---|
| fingers, people (doctor's palm x2, two open hands x2, a finger pointed at the lens) | **5/5** | 0/5 ("I can't see your hands clearly enough to count them.") |
| fingers, no hand in view (the doctor, hands down; truth 0) | "I can't see your hands in this view" (honest; scored wrong as no number) | the same refusal |
| fingers, Shadow Hand proxy | **8/16** (1, 2, 3 mostly right; a fist read as 4 twice; 3 -> 4, 4 -> 5, 5 -> 4: off by one) | 0/16 |
| what am I holding (egg, turtle, watermelon), shirt / jacket colour, how many people (3) | **6/6** | 0/6 (all "I can't see ...", one "I only see you right now!") |
| chat (hi, how are you, can you dance, your name) | 4 sensible; "can you dance?" -> "I'm afraid I can't do that yet" + shake_head in both | the same |

| time (Mac, median) | with the frame | text only | the frame adds |
|---|---|---|---|
| first spoken words | 1.42 s | 0.46 s | +0.96 s (median of pairs) |
| whole decision | 1.86-1.96 s | 0.87-1.00 s | |
| prompt tokens | ~620-631 | ~320 | +305 (one 640 x 400 frame) |
| **Thor (ESTIMATE)** | | 0.46 s (measured median decision) | **+0.17 s**: ViT 74 ms + 262 tokens' prefill at the published batch-1 rate 68 ms + 30 ms overhead (data/social/thor_published.yaml) |

**Decision: `rule: always`** (session.yaml `speech_sight`): every speech turn carries the newest frame.
- Without the frame the model never answers a visual question (0/28 graded; it says it can't see), so a turn
  that needs the picture must have it; with it, people's fingers 5/5 and the other visual questions 6/6.
- The cheaper rules all cost more where it matters. A "look" tool the model calls when it wants the picture is a
  second decision on exactly the visual turns (+0.46 s measured on the Thor, vs +0.17 s est. for the image), and the
  text-only answers show the model does not reach for sight on its own ("I can't see your hands"): it would need a
  prompt nudge per question kind, which is the keyword rule by other means. Attaching only when someone is near is
  the same as always for a speech turn (someone is talking to it). A smaller image was not tried (every frame went at
  the head camera's 640 px; ~305 image tokens on MLX, 262 in the published Edge-LLM numbers).
- The added time per turn is ~0.17 s on the Thor (est.) against a ~0.5 s first-word decision: the one number to
  measure on the robot (runbook 4.4).
- Chat is unchanged in substance; one drift: "Hi!" with the doctor still got "You look like you're ready for a long
  shift." (it comments on what it sees). Not tuned (the base prompt stays neutral).
- The robot-hand proxy is weaker (8/16, mostly one too many): real hands at the counter are the test that counts
  (runbook section 6: `head_record.py --label n<N>`, then `--only robot`).

### Twin dry run (the whole session, Gemma on this Mac)

`roplay/social/session_dryrun.py`: the demo counter; a person (capsule twin, CMU walk) walks up and stops 1.9 m from
the robot; a passer-by walks back and forth 3.5 m away the whole time; the social session's own brain, sight lane
(near gate on the twin's head colour + depth, head arbiter, own-body mask) and gestures (the body lane, near caps),
speech turns seeing the twin's head frame -- for the finger question a still instead (the capsule has no fingers:
Shadow Hand, 2 fingers). Every decision Gemma 4 on this Mac, streamed as live; the twin's clock takes the Thor
estimate (speech 0.46 s measured + 0.17 s for the frame; sight turns thor_sight_s). Offered gestures: wave, nod,
shake_head, bow (the 12-12 set; see below for the dance). Video
`~/roplay_data/social/session_1211/session_1211.mp4` (834 frames, 10 per twin s, played 3x), timeline
`timeline.json` beside it (copy: `results/social/session_dryrun_1211_timeline.json`); the earlier runs in `run1/`, `run2/`. Twin 83.9 s, wall 207 s.

| twin s | person | robot (said; first words from the line's onset, twin clock incl. the line itself) | gesture | frame |
|---|---|---|---|---|
| 0-4.6 | walks up | sight turns at 2.8 and 4.8 (near change): `nothing` ("saw: two people in green shirts walking") | - | - |
| 6.1 | "Hi!" | +1.33 s: "Hello there! It is wonderful to see you today." | act(wave): played (the modular wave from the start pose at the near caps runs ~33 s in the twin) | attached, 0.005 s old |
| 42.5 | "How's your day going?" | +2.59 s: "My systems are running very smoothly today! How are things going with you?" | act(nod) asked before any words -> held back, played with the words | attached |
| 56.3 | "How many fingers am I holding up?" (still: 2 fingers) | +3.49 s: "It looks like you are holding up two fingers!" | act(nod) held back; then dropped by the body lane ("nod already under way": once per 5 s) | the still, attached |
| 64.0 | "Can you dance?" | +1.93 s: "I'm afraid I can't do that yet. My joints are only programmed for a few specific movements!" | none | attached |
| 69.9 | bows (silent) | sight turns at 70.5, 72.6, 74.6 (near change): `nothing` ("saw: nothing" / "two people in green shirts") | - | - |
| 0-84 | passer-by at 3.5 m | **no glance from them**: 94 x "nothing changed nearby" between the conversation's own skips (listening 59, speaking 58, quiet gap 27, head moving / settling 14) | - | - |

What it says:
- **The flow works end to end** on the session's own parts: frame on every speech turn (age <= 0.03 s), the answer
  from the picture, a gesture with the greeting, the honest "can't dance", the near gate ignoring the 3.5 m walker.
- **Gesture before words, fixed in this branch.** Runs 1-2 played the gesture first and spoke after it (12.2 s and
  13.1 s to the first words): after one turn with a line + a gesture, Gemma answers with the call alone and the brain
  asks again for the words after the gesture played (reproduced 3/3 on the Mac). `DeferredActs` (session.yaml
  `gesture_with_words`) holds such a gesture back, the words are decided, then it plays: 2.6 s and 3.5 s to the
  first words in run 3. (The same Brain behaviour exists in every session with gestures; brain.py was not touched.)
- **The capsule bow is not recognised** (3 glances, "nothing"), as in the 12-10 pose-gate run; the near-gate run of
  12-10 caught it once. The real-clip bench caught 2/4 bows at R = 2.5 m: the robot-day bow is the test.
- **Finger still**: run 3 (grey backdrop, 2 fingers) "two fingers"; run 1 (wood backdrop, 2 fingers) "three fingers"
  -- the proxy's off-by-one seen in the bench.
- **A dance appeared mid-run.** Run 1 offered every registered gesture; a factory job had just registered
  `gangnam_full` (and `gangnam`; 04:39, twin-verified only, not cleared for the robot) and the brain called
  act(gangnam_full) for "Can you dance?"; the body lane refused it ("no room") and the brain said "I don't have enough
  space to perform my full dance routine!". On the robot only cleared gestures are offered, so it is not offered
  there; runs 2-3 offered the four. Whether to clear a dance is the user's pending decision.
- The wave from the start (crouch) pose at the near caps takes ~33 s in the twin; on the robot it runs at the
  session's speed (operator by default) as the gesture player rehearses it.

### Not verified

- Nothing ran on the robot or the Thor. Every Thor time is an estimate (published Edge-LLM ViT and prefill for this
  model; the measured 0.46 s text decision). Edge-LLM taking an image inside the brain's own request with its tools and
  history is the sight turns' open check too (the eyes' red-square check only shows it takes images).
- Finger counts on real hands at the counter: the clips have only 0, 1, 5 and 10 raised fingers; 1-4 come from a
  robot-hand proxy (Shadow Hand renders). The robot-day stills (runbook section 6) are the real test.
- The live sight thread with twin frames deadlocks on this Mac (two threads on one CGL context: the main thread blocked
  in CGLLockContext while the sight thread rendered; seen in a smoke test). The real robot's frames come from the head
  feed (no rendering); the twin arm of a live session renders on the Thor through EGL. Not fixed here (the twin live
  path is table_live's too); the dry run is single-threaded.
- A warm voice process reused for a second Social session opens a second head Camera in the same process
  (RealG2.head_camera is per RealG2). Not exercised.
- Pre-rehearsal on the Thor's 3 cores beside the voice stack: its time and its effect on reply latency are not
  measured (niced to 10).

Tests: `tests/test_social_session.py` (10: the frame on the person's line and text-only history, stale / no frame,
sight and harness lines left alone, the prefetch hit, the switches, the social brain's tools and honesty, the seam
with a fake and with the merged player on the stubbed GDK incl. the pre-rehearsal, the live twin session with the lane
on by default, the bench's scoring, a gesture asked before any words plays with them), `tests/test_console_server.py::test_go_live_social_session`, the scenario tests.

    .venv/bin/python scripts/social/shadow_hand_stills.py ~/roplay_data/social/speech_sight_stills
    .venv/bin/python -m roplay.social.speech_sight_bench --out results/social/speech_sight_1211.json
    .venv/bin/python -m roplay.social.session_dryrun --out ~/roplay_data/social/session_1211
    pytest -q tests/test_social_session.py
