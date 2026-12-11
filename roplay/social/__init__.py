"""Social lane prototype (twin only, 2026-12-10, branch brain-live-social): seeing people without the LLM.

    pose_source.py  the small interface the watcher reads poses through (MediaPipe worker, twin truth, ...)
    frames.py       subscribing to the head camera's frames (one owner: the eyes), never opening a second camera
    watcher.py      poses -> events (approached, waved, bowed, left) with confidence, hold and cooldown rules
    responses.py    the persona's table: event -> gesture response, and what the brain is told afterwards
    twin_person.py  a synthetic person (CMU mocap) walking and gesturing in the twin, in front of the robot
    greeting.py     the greeting demo, end to end in the twin

docs/research/brain_skills_design.md, "Live social lane (2026-12-10)".
"""
