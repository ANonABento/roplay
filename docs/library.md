# Object library and action library

Two libraries under `configs/library/`, read through `roplay/library` (pydantic-validated;
`tests/test_library.py` checks every file). Built on 2026-12-03 from what already existed. Nothing
new was learned for them: no distributions were fitted and no bands are updated automatically
(that is Track D, later).

## The boundary

| | object library `configs/library/objects/` | action library `configs/library/actions/` |
|---|---|---|
| says | what the thing **is** | what the robot **does** with it, on this hardware |
| keyed by | category (+ state: can empty / full) | action, then implementation (id@version, gripper profile) |
| hardware | none: no gripper, no robot, no pad friction | everything gripper-specific, incl. grasp rules keyed by (action, gripper profile, object category) |
| read by | the eyes' physics tiers (`roplay/perception/eyes/physics.py`) | nothing yet (it describes the code). Tests check it matches the code. |

If a number only makes sense with our gripper (for example "the can's centre must be 30 mm behind
the OmniPicker's tips"), it goes in the action library. If it is true of the thing everywhere (for
example "a full 355 ml can weighs ~385 g"), it goes in the object library.

`configs/venues/props.yaml` is neither library. It is the twin's **answer key**: the twin is built
and graded from it, and no robot code path reads it. `test_loader_never_reads_the_answer_key` spies
on every file the loader and the eyes' tiers open, and the loader refuses a `venues/` directory.

## Object library

- `categories.yaml`: one entry per everyday category.
  - `names`: synonyms. Words shared by two categories are told apart by size.
  - `geometry`: primitive, nominal dims, optional mesh.
  - `mass_kg`, `friction`: bands, each `{value | range, std?, provenance, source?}`.
  - `rigidity`, `contents`: tags, each with a provenance.
  - `states`, `affordances`.
- `materials.yaml`: material class -> friction and density (for the VLM tier).
- `estimation.yaml`: the eyes' tier settings (catalogue / vlm / default spreads and fallbacks).

Bimodal categories stay bimodal. A can is `states: {empty, full}` plus the full range. Cube (foam ..
wood) is a wide range. Nothing narrows them automatically.

The old `configs/item_physics.yaml` was migrated here with the same numbers and then removed.
`ROPLAY_ITEM_PHYSICS` can still point the eyes at a what-if copy of the library directory, or at an
old-style yaml file. Two changes came with the migration:
- Drink words (drink, beverage, soft drink, seltzer, sparkling / tonic water, beer, ale, cider, ...)
  were added as can synonyms, and some as bottle / soda-cup synonyms (size separates them). These
  are category words, not a brand list.
- The default tier now uses density 300 kg/m^3 with a relative std of 1.2 (was 150 / 0.8). A full
  can named only by brand ("sprite") was 6 std off before; now every prop in
  `score_priors_on_props()` is covered within 2 std.

## Action library

One file per action: `pick`, `place`, `discard` (drop in the bin), `hand_over` (in code: slide the
tray to the customer), `home` (after a run / recover / console RESET), `go_to`, `look`. `say` and
`act` are left out: they don't move anything physical. Ping-pong's `RallySkills` is also left out,
as a side track. Each file has:

- `inputs` / `outputs`, `preconditions` / `postconditions`.
- `success_check`: twin and real, as the code checks today. The real place / drop checks are "none
  yet": the item is believed to be where it was let go.
- `safety.mode`:
  - `rehearse`: the whole motion runs in the twin first (fail-safe physics) and only a pass runs on
    the robot. This is what every planner action does today.
  - `monitor`: runtime guards only. This is for closed-loop policies that can't be rehearsed.
- `safety.guards`: names from `_guards.yaml`. These are the guards that exist in code: twin
  rehearsal, fail-safe physics, planner clearance, motion gate (+ heartbeat), 0.3 rad/s cap, joint
  limits, safety receipt, stop test.
- `implementations`: each has `id`, `version` (commit), `gripper_profile`, `code` (file:qualname,
  checked by a test), `skill_packages`, `pre_check`, `twin_eval: [Rate]`, `real: [Rate]`. An
  implementation may override the safety mode (`safety_mode`, `safety_guards`); `pre_check` must
  be true exactly when its mode is `rehearse`.
- `grasp_rules`: keyed by gripper profile and object categories, with provenance and source. One
  example is the OmniPicker round-item rule from `docs/research/sim_realism.md` sections 4-5.

Every `Rate` is `successes / n` with the version it was measured on, what was counted (`scope`), and
the file it came from. Numbers come only from existing records. Unknown means null or an empty list,
never a guess.

## Provenance

`literature` (a spec or standard), `vlm` (a model's guess), `bench` (a controlled robot or gripper
bench), `robot_log` (real runs), `estimate` (a person's or agent's prior). Most physics bands are
`estimate` today. The can mass and the two ball masses are `literature`. The grasp rules are
`bench` / `robot_log`.

## How values change later (promotion, never online)

1. Runs append evidence to logs: robot run JSONs, twin batch evals, eyes scene files. Append-only.
2. An offline job (Track D) proposes a change, e.g. a category's friction band from N real lifts,
   or a new implementation rate. Each proposal carries its evidence and provenance.
3. A person reviews it and commits the change to the library file. The commit is the version, and
   rates name the commit they were measured on.
4. Robot code never writes the library and never overwrites a value online. A run may *use* a
   tighter per-item estimate it measured itself (touch, a fresh look), but that stays in its own run
   log until it is promoted.

## A VLA / WAM as another implementation

A learned policy is one more entry under the action it performs, for example:

```yaml
- id: vla_rldx1
  version: <checkpoint hash>
  gripper_profile: agibot_g2_omnipicker
  code: ["roplay/.../policy.py:VlaPick.run"]
  pre_check: false           # a closed-loop policy can't be rehearsed step-for-step
  safety_mode: monitor
  safety_guards: [motion_gate, speed_cap, joint_limits, safety_receipt, stop_test]
  twin_eval: [{successes: .., n: .., version: <checkpoint>, scope: "batch twin runs, seeds ..", source: ..}]
  real: []
```

Its evidence comes from batch twin runs (`twin_eval`) and then real runs, scored with the same
`success_check` as the planner, so the two can be compared row by row. Choosing between
implementations from these rates is future work. Today the skills code doesn't read the action
library.
