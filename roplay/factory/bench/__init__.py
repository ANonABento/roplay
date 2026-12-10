"""The skill bench: one registered skill, one scene, one twin run, on demand (the console's Library -> Bench).

A person picks a skill (a gesture or a planned action), a scene (as data: the gesture worlds, the factory's table
kinds), moves a slider or an obstacle, and rehearses that exact run in the MuJoCo twin. The run comes back as joint
frames to replay in the page's 3-D view and as the numbers the skill and the gate would give: a gesture's scale
(shrink-to-fit) or its refusal and what was in the way, contacts and clearance violations, what binds the speed,
the timings; an action's planner verdict, its refusal cause and suggested stance, the task's state check.

    spec.py      what one run is (RunSpec), its key, the skill-declared parameters (the `params` contract)
    catalog.py   the skills (registry folders), scenes, start poses and speed classes the bench offers
    run.py       one run in a fresh twin, frames recorded; `python -m roplay.factory.bench.run` (spec on stdin,
                 JSON lines on stdout: the console runs it as a subprocess, one at a time)

Twin only. Nothing here reaches a robot: the console's "Play on robot" is the console's own robot path
(roplay/runtime/g2/console/bench.py), which asks for a passing rehearsal of exactly the run first.
"""
