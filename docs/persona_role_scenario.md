# Persona, role, scenario: what they are and every setting

Status 2026-12-01. Definitions first, then every setting with what it does, then what's left.
The console (Setup) edits exactly these settings; nothing else is configurable per run.

**Built (step 1 + this lane's part of step 2):** one persona file per persona with its voice
(`configs/personas/`, schema `roplay/storage/schemas.py` `PersonaProfile`; the old format still loads,
`slacker` is now `burnout`); every editable setting listed once in `roplay/persona/fields.py` (label,
kind, limits, help, where it acts) for the console; operator edits for any setting
(`setup_tools.edit` with `set` / `reset`); Go live passes the edited persona as `--persona-file`;
scenarios (`configs/scenarios/`, `roplay/scenario`). Live in the voice loop now: prompt, reply
length, greeting, fillers (pre-rendered with the persona's fixed lines), barge-in style, resting face
and the talked-over face. The brain's prompt also gets the persona's one-word mood. Its canned lines are not given to the brain:
as examples Gemma copied them instead of acting (bake-off 2026-12-02: single decisions 95.3 % -> 92.2 % with
them, 96.1 % with the mood alone; `brain.LINE_EXAMPLES`).

**Console (Setup), built:** a *Run* group -- Scenarios (cards + detail: role, persona, venue, run options,
what's on the tables, the script, the checks; "Use for Go live"; scripted ones are sim only),
Personas (every setting, grouped Character / Behaviour / Memory / Voice / Body, edit + save, ↺ per
setting, a badge on each setting that doesn't act live: tools brain / motion · not yet / sim only /
off), Roles (the job, the item list, rules, actions, boost words; "Go live with this role, no
scenario"). The Go-live bar shows the scenario; Go live sends it and the server turns its options
into the voice loop's flags (`--brain tools --decider-url ...`, `--greet`, `--filler-after`,
`--scenario`). With no scenario, Edge-LLM picked means the tool brain. The conversation shows the tool
brain's calls per turn.

**The face (how an animation is picked).** Two layers on the head-screen eyes (`face/eyes.py` on the
voice board, driven over UDP by `face/client.py`):
1. *State*, from the voice loop: idle; listening (the customer's voice starts; cyan ear bars follow their
   level); thinking (at the first end-of-turn check, 250 ms of silence; dots, eyes glance up);
   speaking (each chunk of reply audio as it plays; the eyes bob with its loudness).
2. *Emotion*, held a few seconds then back to the persona's resting face (`body.face.idle`, sent as
   `rest`): the chat brain tags each reply (`[annoyed] ...`, MOOD_STYLE); the tool brain doesn't, so its
   tool results pick one (`persona_live.receipt_face`: a change of order -> `interrupted` /
   `escalated`, a failure -> `error`, a hand-over -> `handover`); a barge-in -> `interrupted`; the
   greeting -> `greet`. Each persona maps those events to an emotion (`body.face`).

Emotions: neutral, happy, smile, sorry, surprised, confused, and (2026-12-01, for the personas)
annoyed (a scowl), tired (heavy lids, slow blinks, few glances), excited (bigger, a small hop, quicker
blinks), flat (level half-lids, a stare). Also: a blink hides each change of expression, a loud
syllable widens the eyes a touch while speaking, and after 25 s idle the eyes look around wider and more
often. Installed on the voice board 2026-12-02.

## The four things

| | answers | changes when you... | file |
|---|---|---|---|
| **Persona** | *who* the robot is: character, voice, how it behaves, how it moves | swap the character | `configs/personas/<id>.yaml` |
| **Role** | *what job* it does: items, stations, how a request is done, rules, words | swap the job | `configs/roles/<id>.yaml` |
| **Venue** | *where*: tables, stations, bin, sizes | move the robot | `configs/venues/<id>.yaml` |
| **Scenario** | *a ready-to-run setup*: role + persona + venue + what's on the tables (+ optional scripted customer + success checks + run options) | run a different demo or test | `configs/scenarios/<id>.yaml` |

Plus **session settings** (`$ROPLAY_DATA/console.json`): the hardware and operator side (LLM
server and model, TTS engine, volume, endpointing, start pose). They belong to the robot, not to any
of the four.

Rule of thumb for a new setting: if it changes when the character changes it is persona; when the job
changes it is role; when the room changes it is venue; per demo run it is scenario; per machine it is
session.

Every persona works in every role (the Hothead can work the counter or tidy up), so **a persona never
names the job** (no "fast-food worker" in its prompt) and **a role never names a character**.

### Where values come from (later wins)

1. `configs/` -- the repo's defaults (a deploy updates them).
2. `$ROPLAY_DATA/persona_edits.json`, `words.json`, ... -- the operator's edits and copies, sparse
   (only what was changed; a deploy never touches them).
3. The scenario's overrides (`options`, and `persona_overrides` for one-off tweaks).
4. Command-line flags (`run.py ... --filler-after 0`), for debugging.

## Persona

One file per persona holds everything about the character, including its voice (today the voice is in
`configs/voices.yaml` / `roplay/voice/voices.py` under different ids -- see Gaps).

```yaml
persona_id: hothead
display_name: The Hothead
summary: Proud, sassy, short fuse. Argues back but always does the job.   # the roster card
character:
  prompt: >-        # how it talks and behaves; added after the role's prompt. Job-neutral.
  mood: annoyed     # resting face emotion
  verbosity: short  # short | normal | chatty
  lines: {greet: [...], interrupted: [...], interrupted_escalated: [...], error: [...], handover: [...], stashed: [...]}
behaviour:
  on_change: finish_current_first   # | stash_and_confirm | discard_in_bin
  argues_back: true
  confirms_changes: false
  double_checks: false
  takes_shortcuts: false
  escalation_threshold: 2
  greets_first: true
memory: {half_life_s: 600, forget_threshold: 0.4, track_grudge: true}
voice:
  qwen3: {design: ..., clone: hothead, quant: Q8_0, speaker: ryan, instruct: ...}
  kokoro: {voice: am_fenrir, speed: 1.15}
  fillers: ["Yeah.", "Hold on."]
  barge_in: yield   # yield (stop at once) | finish_clause (finish the words in flight, then stop)
body:
  speed: 1.1          # x the skill's speed; the motion gate still caps absolute speed
  accel: 1.2
  pause_before_move_s: 0.0
  place_style: firm   # neat | firm
  handover_style: assertive   # gentle | assertive
  clips: {idle: impatient_tap, interrupted: hmph_head_snap, escalated: arms_crossed_glare, error: blame_glare, handover: hands_on_hips_stare}
  face: {emotions: {greet: smile, interrupted: confused, escalated: sorry, error: sorry, handover: smile}}
  led_rgb: [255, 40, 0]
```

### Every persona setting, and what it does today

Status: **live** = changes the robot's behaviour in the voice loop now; **brain** = works through the
tool brain (`--brain tools` / the twin), not the chat-only `--brain llm` that Go live runs today;
**bench** = only the bake-off / twin grader reads it; **shown** = Setup shows it, nothing reads it;
**dead** = nothing reads it.

| setting (today's name) | what it does | status | plan |
|---|---|---|---|
| `display_name` | roster card name | live (Setup) | keep |
| *new* `summary` | one line under the name | -- | add |
| `orchestrator.system_prompt_addon` -> `character.prompt` | personality text after the role's prompt | live (both brains), editable in Setup | make job-neutral; rename |
| `character.default_mood` -> `character.mood` | resting emotion | shown | drive the face's resting emotion |
| *new* `character.verbosity` | reply length: one prompt line + the brain's `soft_chars` cut | -- | add (short = 80 chars, normal = 160, chatty = 280) |
| `character.lines.greet` | first words when a session starts | dead outside the demo script | say it at Go live (role greeting when the persona has none) |
| `character.lines.interrupted / _escalated / error / handover / stashed` | canned in-character lines | dead (the LLM writes its own) | use as prompt examples ("you say things like ...") and as instant lines for the reflex lane (barge-in, error) from the phrase cache |
| `character.lines.working` | said while a tool runs long (> 4 s, then every ~7 s of quiet) | live (`roplay.voice.brain_link.BrainVoice`; default lines when missing) | -- |
| `orchestrator.interruption_strategy` -> `behaviour.on_change` | what happens to the item in hand when the order changes | brain (prompt rule + tools) | keep |
| `orchestrator.argues_back` | pushes back verbally | brain (prompt line), bench-graded | keep |
| `orchestrator.confirms_changes` | repeats the new order back | brain (prompt line), bench-graded | keep |
| `orchestrator.double_checks` | looks again and retries a failed pick | brain (`fetch` tool) | keep |
| `orchestrator.takes_shortcuts` | skips the look when it remembers, nearest item | brain (`fetch` tool, prompt) | keep |
| `orchestrator.escalation_threshold` | changes before it escalates | twin reflex clip only | also: an "escalated" prompt note in the state once reached |
| *new* `behaviour.greets_first` | speaks first when someone arrives | -- | add (needs presence; Go live greeting meanwhile) |
| `memory.spatial_decay_half_life_sec` -> `half_life_s` | how fast it forgets where things are | brain (world state) | keep |
| `memory.forget_threshold` | confidence below which it looks again | brain | keep |
| `memory.track_grudge` | brings up past changes | dead | prompt note with the change count, or drop |
| `execution.velocity_scale` -> `body.speed` | arm / base speed factor | shown | contract for the motion agent: skills read it, the gate caps it |
| `execution.accel_scale` -> `body.accel` | acceleration factor | dead | same contract |
| `execution.pre_motion_pause_sec` -> `body.pause_before_move_s` | a beat before moving | shown | same contract (easy: sleep before a skill) |
| `execution.preferred_place_skill` -> `body.place_style` | neat vs firm drop | brain (`place` default) | keep, as a style word instead of a skill id |
| `execution.preferred_handover_skill` -> `body.handover_style` | gentle vs assertive tray slide | brain (`hand_over`) | keep, as a style word |
| `character.*_clip` -> `body.clips` | body gestures per event | twin / bench only (no clip player on the G2) | keep; the G2 plays them once the motion side has gestures |
| `character.face_theme` -> `body.face` | eyes look | dead (the eyes have emotions, not themes) | replace with an event -> emotion map (`happy, smile, sorry, surprised, confused`) the voice loop sends |
| `character.led_rgb` -> `body.led_rgb` | the head LED colour | dead, on purpose | while we hold the LED strips the robot can't show its own fault / e-stop / low-battery warnings on them (`face/leds.py`). Kept as a setting; at most a short flash at Go live, then released |
| voice `qwen3.*` (in `voices.yaml`) | TTS voice: design text, locked clone, speaker + style | live, voice text editable in Setup | move into the persona file |
| voice `kokoro.*` | fallback TTS voice and speed | live | move |
| voice `fillers` | "Mm-hm." etc. while a reply is late | live (`--filler-after`) | move; Setup edits the list |
| *new* `voice.barge_in` | stop at once, or finish the clause in flight | -- | add (the Hothead finishes its sentence) |

### Personas

| id | who | change of order |
|---|---|---|
| `default` | neutral helper, no personality text: the template | stash_and_confirm |
| `rookie` | eager, polite, nervous, double-checks | stash_and_confirm |
| `burnout` | tired, end of shift, shortcuts (was `slacker`) | discard_in_bin |
| `hothead` | proud, sassy, argues back, always does it | finish_current_first |
| `synthetic` | cold, precise, sardonic AI | finish_current_first |

## Role

Already one file per job and mostly live (through the tool brain). Settings:

| setting | what it does | status |
|---|---|---|
| `display_name` | Setup's role list | live |
| `system_prompt` | the job and the setting, first in the brain's prompt | live |
| `greeting` | first words at Go live when the persona has no greet line | dead -> say it at Go live |
| `menu` | word -> perception label: what can be asked for; the order tool only takes these | brain |
| `deliver` | where asked-for items go: `tray` / `bin` / a station / `none` | brain |
| `finish` | what completes a request: `hand_over` / `none` | brain |
| `stations` | station -> item kept there | brain, sim scene |
| `home`, `bin_at` | where the robot works / the bin | brain |
| `actions` | the job's own simple tools (`put_lid`) | brain |
| `words` | what the job calls a request / the items / the person | brain prompt + tool texts |
| `rules` | the job's working rules for the brain | brain |
| `vocab`, `hotwords` | words speech-to-text favours | live (Setup edits them per role) |

The venue and the items on the tables are the scenario's (default `demo_booth` and the ranges in
`configs/venues/roles.yaml`), not the role's.

Roles today: `default` (blank template), `fast_food_counter` (MVP), `cafe_counter`, `tidy_up`,
`kitchen_prep`, `shelf_restock`, `laundry_washer`. Missing: **demo 1's role** -- "put the X on/in the
Y" with any object on the table. It needs an *open* menu (any label perception reports, not a fixed
word list) and a `place` that takes a target named in speech. Proposed `table_helper` with `menu: open`;
needs the vision side's open-vocabulary labels.

## Scenario

A scenario is what Go live starts and what a sim / bench run plays. Picking a persona and a role in
Setup without a scenario is the ad-hoc scenario `live` (that role and persona, the role's venue and
scene, a real person talking, no checks).

```yaml
scenario_id: counter_change_of_mind
display_name: Counter: change of mind
summary: A burger, then "actually, a soda" while the burger is in hand. Shows each persona's way.
role: fast_food_counter
persona: hothead           # the default; Setup can swap it
venue: demo_booth          # default: the role's
scene:                     # what's on the tables; default: the role's ranges
  burgers: {burger_box: 1}
  drinks: {soda_cup: 2}
  seed: 7
customer:                  # optional: none = a real person talks (live demos)
  - {at: 0.0, say: "A burger on a tray, please."}
  - {at: "pick:lift", say: "Actually, a soda instead!"}
checks:                    # what success means: the sim grader / bench, and Setup's after-run card
  served: [[soda]]
  first_words_s: 1.5       # each reply's first audio within this
  persona_way: true        # the held burger ended up where this persona puts it
options:                   # this scenario's session settings (over console.json)
  brain: tools
  filler_after_s: 1.5
  greet: true
persona_overrides: {}      # one-off tweaks for this run (e.g. body.speed: 0.6 for a cautious demo)
```

| setting | what it does |
|---|---|
| `role`, `persona`, `venue` | the three ids |
| `scene` | items per station (+ seed); sim builds it, on the robot it's the setup checklist Setup shows |
| `customer` | scripted lines with a time or an event (`tool:stage`) trigger -- `reflex.ScriptedCustomer`'s format |
| `checks` | served items, latency bound, persona-specific outcome; graded by `sim/grader` and the bench |
| `options` | brain (`tools` / `llm` / `echo`), TTS, filler, greeting, endpointing |
| `persona_overrides` | sparse persona settings for this scenario only |

Starting set:

| id | role | customer | for |
|---|---|---|---|
| `counter_live` | fast_food_counter | live | demo 2 at the booth |
| `counter_change_of_mind` | fast_food_counter | scripted | the persona showcase (today's `demo_script.py`) |
| `counter_rush` | fast_food_counter | scripted, 3 orders back to back | load / latency |
| `tidy_live` | tidy_up | live | the "same stack, other job" check |
| `table_helper_live` | table_helper (not yet: needs the open menu) | live | demo 1 |
| `chat_only` | default | live | voice checks, no moving |

## Session settings (console.json)

`brain` (local / edge / echo), `local_model`, `edge_model`, `tts` (qwen3fast / kokoro), `volume`,
`endpoint` (smart / silence), `start_pose`, plus voice-loop knobs worth a switch: `filler_after_s`,
`speculative_start` (peek prefetch on/off).

## Gaps (what has to change to make all of the above true)

1. **Persona ids disagree.** Behaviour: hothead, rookie, slacker. Voice: default, rookie, burnout,
   hothead, synthetic. So the burnout voice has no behaviour, the slacker behaviour has no voice, and
   `default` / `synthetic` fall back to nothing. -> one file per persona with a `voice:` section;
   `slacker` becomes `burnout`; add `default` and `synthetic` behaviour.
2. **`persona_id` is a fixed list** in the schema (`Literal["hothead", "rookie", "slacker"]`), so a
   new persona needs a code change. -> any id.
3. **Persona prompts name the job** ("fast-food worker") -> job-neutral.
4. **Go live runs the chat-only brain** (`--brain llm`): no tools, so every *brain* setting above does
   nothing live. -> the scenario's `options.brain: tools` (Edge-LLM Gemma; the stub backend until the
   robot's skills are plugged in).
5. **Operator edits cover name / prompt / voice text only.** -> any persona setting, same sparse file.
6. **Dead settings** (`track_grudge`, `face_theme`, `led_rgb`, `accel_scale`, greet lines): wire
   (face, LED, greeting are voice-board side -- this lane) or drop.
7. **Motion settings** (`body.speed`, `accel`, `pause_before_move_s`) are a contract for the motion
   lane: the skills read them, the gate caps them. Nothing on the robot reads them yet.
8. **No scenario file exists**; `demo_script.py`, the bake-off episodes and `venues/roles.yaml` each
   hold a piece. -> `configs/scenarios/` + a loader; the bench can be expressed as scenarios later.

## Order of work

1. Schema + files: unified persona (with voice), open ids, scenario schema + loader + the starting
   set, edits for every persona setting. Old field names still load (one release).
2. Wire this lane's settings: greeting at Go live, mood / event emotions and LED on the face,
   verbosity, fillers, barge-in style, brain = tools from the scenario.
3. Console: scenario picker; persona editor grouped Character / Behaviour / Voice / Body; role
   viewer (menu, rules, words); session settings. Then the cleanup / prettifying pass.

## Demo 1 live: the table job behind the voice loop

Scenario `table_live` (role `table_clear`, brain `tools`) runs the A4 table job from a live voice session
(`roplay/voice/table_live.py`, wired in `voice/run.py` with `--arm twin|real --table-scene <scene.yaml>`):

- **Arm.** `options.arm: twin` (the default) = a simulated robot on the measured table: real voice and
  decisions, nothing moves. `real` = the G2's arm through `RealG2` + `RehearsedSkills`, as
  `talk_table --real` runs it: motion gate open (console START) or the session doesn't start; every
  pick rehearsed in a fresh twin first. Re-capture `options.table_scene` before every real run.
- **Speech holds the arm.** The voice loop's barge-in *hold* (a real word over the robot, while it talks
  or moves) trips `LiveReflex`: the arm holds on its next control tick, the tool says `stopped`, and the
  brain decides nothing more until the person's words arrive as the next turn. A trip while nothing
  moves is dropped after 0.5 s.
- **Safety.** An operator stop or safety violation leaves the arm where it is (`pick_place --recover`
  brings it home) and refuses every later tool, so the brain can only say so. A software error on the
  real arm retreats up, then home, then the same.
- **The end.** Loop exit, Ctrl-C or the console's SIGTERM: hold, wait for the brain, home, log to
  `$ROPLAY_DATA/a4/<time>_live_<twin|real>.json` (turns, holds, rehearsals, safety receipt).
- **Known gap.** A hold that turns out to be a stray word (judged "not worth cutting" once final) has
  already stopped the arm: the robot waits until the person says something ("go on").
