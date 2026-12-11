# Handoff: demo 2 in the twin (B0/B1: mobile fast food)

Read `docs/handoffs/_common.md` first.

## Why
Demo 2: the G2 at a fast-food counter takes a spoken order, drives between stations, picks the
burger box / fry carton / cup, places them on a tray, handles a change of mind, in persona. The
voice, brain, personas and counter job (`configs/roles/fast_food_counter.yaml`, the bake-off) exist
and work; the twin's motion still fails too often: tray placing, bin drops, tipping, blocked carries
(roadmap B1). The props are also guessed (a 9-11 cm burger box caused 14 of 19 twin failures).

## Phase 1: research + review (write `docs/research/demo2_twin.md`)
- How the best do long-horizon mobile pick-and-place in sim and on real robots in 2024-2026
  (task-and-motion planning, placement on trays / in containers, stable placement checks, BEHAVIOR /
  HomeRobot / ManiSkill-style benchmarks), and which ideas fit our planner (`roplay/motion`).
- Run the current twin sweep (`scripts/grade_twin.py`, `roplay/orchestrator/bakeoff.py`, the counter
  scenarios in `configs/scenarios/`) and sort the failures by cause, with counts.
- What to buy or make for real props (B0) and the measurements the twin needs; write the list for
  the user.

## Phase 2: build
Fix failures by cause, biggest first, without hand-tuning per item (grasps come from data: see the
rules). **Test:** the full order with a change of mind passes the twin grader in >= 80 % of seeds,
for all 3 personas (rookie, hothead, burnout).

## You own
The counter job's sim pieces: `roplay/sim/venue.py`, `roplay/sim/scene.py`, `roplay/sim/grader.py`,
`scripts/grade_twin.py`, `configs/venues/`, new tests. Shared with the arm session:
`roplay/motion/` and `roplay/sim/skills.py` (placing, carrying): agree changes with them first, or
put the fix in a new module the skill calls. The brain / tools / personas belong to others.
