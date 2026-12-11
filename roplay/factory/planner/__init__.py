"""The factory's `planner` route: the planner itself is registered as the skill; nothing is trained.

Rigid pick and place is what the planner (contact points, torso, IK, a twin rehearsal under the clearance gate)
already does. Distilling it into a learned policy lost it (five students, 0/10 at the gate: compounding error), so
on this route the teacher is the product:

    intake / evidence / sim_build   as on the sim route (TakesEvidence, TwinSimBuild)
    teacher    PlannerTeacher: the planner's episodes on the job's tables, kept as evidence and as a dataset
    student    stages.PlannerSkillStage: no training; writes the manifest whose entry is the planner (skill.py)
    gate       gate.PlannerGate: that manifest through SkillRegistry.run + GuardedRobot on held-out seeds, on demo
               and stationary tables, judged on absolute success (there is no teacher to compare the teacher with)
    register   stages.RegisterSkill: the manifest into the registry folder, verified for the twin only

    tape.py    the planner's commands written down in its rehearsal twin and given again through the guard
    tasks.py   the tasks a job may ask for (pick, place, pick_place): the part of the rehearsed run, the check
    skill.py   PlannerSkill (the registry entry) and planner_manifest
    stand.py   a refusal as data: which limit bound, and the base step from which the rehearsal passes (a stance
               is scene data; nothing here moves the base)

docs/research/skill_factory_runner.md, "Planner route".
"""
