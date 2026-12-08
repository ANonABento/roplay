"""Select the tabletop backend at the process boundary."""

from roplay.embodiment import load_profile


def open_table(session, scene_path, persona, decider, *, profile, arm, arms, eyes, real_robot, save_home, torso):
    setup = load_profile(profile)
    if setup.embodiment_id == "agibot_g2_omnipicker" and setup.robot_model == "agibot_g2":
        # G2 startup and rehearsal are wired to this calibration. Refuse a replacement.
        if setup != load_profile("agibot_g2_omnipicker"):
            raise ValueError("G2 tabletop requires the stock agibot_g2_omnipicker profile")
        from roplay.runtime.g2.table_session import open_table as open_g2

        return open_g2(session, scene_path, persona, decider, arm=arm, arms=arms, eyes=eyes,
                       real_robot=real_robot, save_home=save_home, torso=torso)
    if setup.robot_model != "roplay_bench_arm":
        raise ValueError(f"no tabletop backend for {setup.embodiment_id}")
    if arm != "twin" or eyes is not None:
        raise ValueError(f"{setup.embodiment_id} supports only a simulated tabletop with model observations")

    from roplay.sim.bench_arm_skills import BenchArmSkills
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    meas = load(scene_path)
    robot = SimRobot(profile=setup, scene=to_scene(meas), sensor_noise=False)
    return session.from_backend(meas, persona, decider, robot=robot, skills=BenchArmSkills(robot), scene_path=scene_path)
