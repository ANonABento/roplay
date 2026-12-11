"""The teleop route: human teleoperation of the real robot as the teacher of a learned skill (route human_data).

    recording.py  the raw recording a recorder on the robot writes (roplay_teleop/1): streams with their own clocks
    validate.py   the checks a recording must pass (drops, sync, idle, ranges and the speed cap) and their limits
    intake.py     recordings -> checked episodes in the factory's episode format (the twin teacher's writer)
    tasks.py      learned tasks as data: task line, twin world, state check (close_box)
    twin.py       synthetic teleop from the twin: a scripted operator + a tap that records raw streams
    stages.py     the factory stages: TeleopDemos (teacher), RldxTrainJob (student), LearnedGate (gate)

docs/research/skill_factory_runner.md, section "Teleop route"; docs/teleop_collection_day.md for the operator.
"""
