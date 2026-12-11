"""Teleoperation capture: an operator's hand drives a robot arm through the Robot interface, and it is recorded.

    pose.py        the device-independent input: PoseSample / PoseSource, a scripted source, a replayer, a pose log
    webxr.py       the headset source: a WebXR page (Quest and Pico browsers) streaming controller poses over a
                   WebSocket; the only module that knows WebXR's frame and button layout
    controller.py  ArmTeleop: clutch-relative hand -> TCP mapping, the repo's streaming IK (roplay.motion.ik), the
                   speed limits of the robot profile applied BEFORE a command is sent, the skill guard, a watchdog
    recorder.py    RawRecorder: joint states, commands and cameras of whatever Robot is driven -> roplay_teleop/1
    rig.py         what is driven: the twin of a learned task (TwinRig); the real robot is one setting away and
                   refuses until what is missing exists (docs/teleop_headset_run_sheet.md)
    session.py     TeleopSession: the tick loop and the episode state machine (start / stop / ok / not ok / layout)
    close_box.py   a scripted operator's hand for the close_box task (the twin's stand-in for a person)

Nothing here imports a headset SDK or the GDK. docs/teleop_headset_run_sheet.md is the operator's sheet;
docs/research/skill_factory_runner.md ("Teleop capture") has the choices and the measurements.
"""
