"""Episode logging for the skill factory (Track E, Phase 2 step 2): the planner as teacher in the twin.

    adapter.py   G2Adapter: joint targets + gripper commands <-> the 21-d G2 vector (AgiBot World's layout)
    recorder.py  EpisodeRecorder: hooks one SimRobot instance, samples state / commands / cameras at a fixed rate
    dataset.py   EpisodeWriter / EpisodeDataset: the on-disk format (roplay_episodes/1, LeRobot v3 feature names)
    teacher.py   record_teacher_episodes + the PlannerTeacher factory stage
    replay.py    replay_episode: the actions open-loop in a fresh twin, end state against the recording
    lerobot21.py roplay_episodes/1 -> LeRobot v2.1 for RLDX-1.1 (convert, check_dataset); see roplay/factory/rldx/

docs/research/skill_factory_runner.md, section "Episode logging".
"""
