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

## Open questions

1. Should `order` be allowed as a plan's first step when the read-back is off (it would make it 2 calls)?
2. `planner_place` only works after `planner_pick` made the plan (`skill_factory_runner.md:810-811`). The offer
   treats actions one by one; pairing skills that depend on each other needs a manifest field or a rule.
3. Who owns the head: the eyes or a gaze gesture? Needed before any gaze runs during an action.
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
