"""The factory's gesture route: video (or mocap) of a person -> a body pose track -> retargeted to the robot ->
a checked command tape -> a registered scripted skill. No items, no contact.

    track.py     PoseTrack, the PoseTrackSource door, saved tracks
    mocap.py     ASF/AMC mocap as a source (CMU)
    video.py     a monocular clip as a source (MediaPipe Pose, run in its own environment)
    body.py      what the person does, relative to their own body: chest, head, arms, hands; which parts move
    retarget.py  that motion on the robot's joints (general: the robot model, limits, collisions)
    timing.py    one time scale for the whole gesture under the robot's caps; the motion measures (jerk, fidelity)
    skill.py     the registry skill that plays the tape, and its manifest
    gate.py      the absolute gate: replays through the registry in the twin
    stages.py    the factory stages (PIPELINES["gesture"])

docs/research/skill_factory_runner.md, "Gesture route".
"""
