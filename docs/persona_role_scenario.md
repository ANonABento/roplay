# Scenario x persona: the two choices, and every setting's home

Status 2026-12-04 ("keep it simple and modular"). A run is **two independent choices**:

| | answers | file | code |
|---|---|---|---|
| **Scenario** | *what the robot does*: the job (prompt, items, rules, tools, boosted words), where (venue), what's on the tables, run options, scripted tests | `configs/scenarios/<id>.yaml` | `roplay/scenario` |
| **Persona** | *who it is*: character, behaviour, memory, voice, body | `configs/personas/<id>.yaml` | `roplay/persona`, schema `roplay/storage/schemas.py` `PersonaProfile` |

Any persona works with any scenario: a scenario never names a persona, a persona never names the job.
Plus, per Go live, the **arm** (twin / real) for a scenario that moves one.

**Scenarios (4):** `default` (chat only, no arm, no tools), `fast_food` (the counter: burger, fries,
soda, plus the shelf drink; demo 2), `cleanup` (put what's named on the table in the bin; demo 1, the A4
table job), `ping_pong` (call a zone, hold the paddle there; twin only until robot day clears the arm).

**Personas (6 + 1):** `rookie`, `hothead`, `burnout`, `mateo` (warm, easygoing, Mexican accent with Spanish
words mixed in; 12-12), `glagios` (a cool, dry, quietly unimpressed AI; synthetic's locked voice; 12-15),
`default` (neutral; the template). `synthetic` is kept for the voice tests and TTS
benches (`hidden: true`: the console doesn't list it). What a persona's voice does with its accent, words and
sounds: `scripts/voice/tts_persona_bench.py <persona>` (a page of lines x TTS engines to listen to).

**Console (Setup):** pick Scenario, pick Persona, pick Arm (the Go live bar, cleanup / ping_pong
only; back to Twin on every page load), Go live. The server turns that into
`live.sh start loop --persona <p> --scenario <s> [--arm twin|real --table-scene ...]` plus the
scenario's run options as flags.

## A scenario file

```yaml
scenario_id: cleanup
display_name: Clean up
summary: Name what's on the table; the robot puts it in the bin.
venue: demo_booth            # configs/venues/<id>.yaml: the measured room (tables, stations, bin)
scene: {}                    # station -> {item kind: count} for the sim; empty = the venue's ranges
job:                         # the brain's half (was a role file until 12-04)
  system_prompt: ...         # the job and setting, second person
  greeting: ...              # when the persona has none
  menu: {}                   # word -> label the eyes report; the order tool takes only these words
  deliver: bin               # tray | bin | a station: where asked-for items go
  finish: none               # hand_over | none: what ends a request
  stations: {}               # station -> item label kept there
  home: table                # where the robot works; bin_at: where the bin is
  words: {request: job, items: things on the table, who: person}
  rules: ...                 # the job's working rules for the tool brain
  actions: {}                # job-only no-argument tools: name -> what it does
  vocab: []                  # boosted word lists (configs/vocab/<name>.yaml; core is always on)
  hotwords: [...]            # extra boosted words
options:                     # run settings over the console's session settings
  brain: tools               # tools (Edge-LLM decider) | llm (chat only) | echo
  greet: auto                # auto (the persona's greets_first) | on | off
  filler_after_s: 0.8
  arm: twin                  # Go live's default; Setup's pick wins
  table_scene: data/robot/a4/demo_table.yaml   # cleanup: what's on the table (re-capture before a real run)
tests:                       # scripted customers for the sim / bench, never Go live
  - test_id: change_of_mind
    persona: hothead         # the persona it was written for (optional)
    scene: {...}             # over the scenario's
    customer: [{at: 0.0, say: "..."}, {at: "pick:lift", say: "..."}]
    checks: {served: [[soda]], persona_way: true, first_words_s: 1.5}
persona_overrides: {}        # sparse persona settings for this scenario only (rare)
```

The loader validates every reference (venue, scene stations and item kinds against
`configs/venues/roles.yaml`, a test's persona and served words). `load_job(<scenario>)` (alias
`roplay.role.load_role`) gives the brain its job; `ScenarioProfile.test(id).script()` gives a sim
runner its `ScriptedCustomer` lines.

## Every setting's home (later wins)

| setting | home |
|---|---|
| the job: prompt, greeting, items, stations, rules, actions, boosted lists | scenario `job:` |
| room layout: tables, stations, bin, sizes | `configs/venues/<venue>.yaml` (scenario `venue:`) |
| what's on the tables (sim) | scenario `scene:` / a test's `scene:`; cleanup live: `options.table_scene` (the eyes' measured scene) |
| brain kind, greeting on/off, fillers, end of turn, speculative start | scenario `options:` |
| arm twin / real | console Setup per Go live (`golive {arm}`); default `options.arm` |
| scripted customers + success checks | scenario `tests:` |
| character, behaviour, memory, voice, body (every field listed with help in `roplay/persona/fields.py`) | `configs/personas/<id>.yaml` |
| operator's persona edits and copies | `$ROPLAY_DATA/persona_edits.json` (Setup -> Persona) |
| operator's boosted-word edits, per scenario | `$ROPLAY_DATA/words.json` (Setup -> Scenario; old role keys read as their scenario) |
| LLM server + model, TTS, volume, endpointing, start pose | session settings `$ROPLAY_DATA/console.json` (Setup -> LLM / Voice / Start pose) |
| debugging | `run.py` flags (`--filler-after 0`, ...) |

Rule of thumb for a new setting: it changes with the character -> persona; with the job -> scenario
`job:`; with the room -> venue; per run -> scenario `options:` or Setup; per machine -> session.

## Old names (back-compat)

`--role` / `--scenario` and old console messages still take the pre-12-04 names, mapped with a
deprecation line in the log (`roplay.scenario.ROLE_ALIASES`, `SCENARIO_ALIASES`):

| old | now |
|---|---|
| role `fast_food_counter`; scenarios `counter_live`, `counter_rush`, `counter_change_of_mind` | `fast_food` (rush / change of mind are its `tests:`) |
| role `table_clear`; scenarios `table_live`, `tidy_live` | `cleanup` |
| role `ping_pong`; scenario `ping_pong_live` | `ping_pong` |
| role `default`; scenario `chat_only` | `default` |

`cleanup` + rookie gives the voice brain exactly what `table_live` + rookie did (prompt, tools, boosted
words incl. 0e5e124's job words, greeting): `tests/test_scenarios.py` checks it against a fixture
written from the old role file.

## Parked

Roles nobody runs, kept for the decider benchmarks (`roplay/orchestrator/jobbench.py`, the bake-off's
generality check) and loaded only by name there: `configs/_parked/roles/` -- `cafe_counter`,
`kitchen_prep`, `laundry_washer`, `shelf_restock`, `tidy_up`. Nothing lists them; to bring one back,
make it a scenario (its fields go under `job:`).

## The face, in one paragraph

Head-screen eyes (`face/eyes.py` on the voice board, over UDP from `face/client.py`): a *state* from the
voice loop (idle, listening, thinking, speaking) and an *emotion* held a few seconds then back to the
persona's resting face (`body.face.idle`). The chat brain tags each reply's mood; the tool brain's
receipts pick one (`persona_live.receipt_face`: a change -> `interrupted` / `escalated`, a failure ->
`error`, a hand-over -> `handover`); a barge-in -> `interrupted`; the greeting -> `greet`. Each persona
maps those events to an emotion (`body.face`).

## cleanup live (demo 1)

`roplay/voice/table_live.py`, wired in `voice/run.py` for scenario `cleanup` (`--arm twin|real
--table-scene`): twin = a simulated robot on the measured table; real = the G2's arm (`RealG2` +
`RehearsedSkills`: motion gate open, every pick rehearsed in a fresh twin first). Speech over the robot
holds the arm (`LiveReflex`); an operator stop or safety violation leaves the arm where it is and
refuses every later tool; the session's end homes the arm and logs `$ROPLAY_DATA/a4/<time>_live_<arm>.json`.
