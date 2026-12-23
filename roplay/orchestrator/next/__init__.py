"""Prototypes beside the live brain (docs/research/brain_skills_design.md). Nothing here is imported by the
live orchestrator; each module is what one migration step would switch on behind a setting.

- `skilltools`: the brain's tool list from the skill registry's manifests (which skill runs an action, what a
  gesture is, what a refusal tells the decider).
- `routine`: routines as data (configs/routines/*.yaml) and the executor that runs one through a `ToolBox`.
- `plan`: one short plan from the decider, checked against the allowed steps and the state, run without it.
- `receipts`: what a receipt tells the decider beyond its sentence, and the row a failure leaves for the factory.
"""
