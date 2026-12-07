"""Replay a recorded episode's actions open-loop in a fresh twin of the same table and compare the end state.

The actions are streamed the way a student's would be (roplay.skills.registry.run_policy): action k is a
straight line from the last target to `action[k]` over the servo ticks of one action step (100 Hz / fps),
then the gripper command if it changed. Actions 0 .. T-2 are replayed, which lands on the time of the last
recorded sample, so the replay's end state is compared with `observation.state[-1]` and
`privileged.item_pose[-1]`, and the item's in-the-bin outcome with the recorded one.

What can differ, by construction: inside one action step the teacher's targets followed its own (eased) path,
the replay's a straight line; and a gripper command lands at the end of its step (up to 1/fps late). The twin
itself is deterministic (same scene, same start, same physics steps), so the gap measures what the dataset's
rate loses, nothing else.

    from roplay.factory.episodes.replay import replay_episode
    rep = replay_episode(EpisodeDataset(root), 0)   # {"joint_err_end_rad", "item_err_m", "same_outcome", ...}
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from roplay.factory.episodes.adapter import ARM_SLICE, GRIP_SLICE, GRIPPERS, WAIST_SLICE, G2Adapter

# the stated tolerance for "replays to the same end state" (tests/test_factory_episodes_twin.py)
JOINT_TOL_RAD = 0.02
ITEM_TOL_M = 0.02


def _joint_err(a: np.ndarray, b: np.ndarray) -> float:
    idx = np.r_[np.arange(21)[ARM_SLICE], np.arange(21)[WAIST_SLICE]]
    return float(np.abs(a[idx] - b[idx]).max())


def replay_episode(ds, i: int) -> Dict[str, Any]:
    from roplay.factory.episodes.teacher import in_bin, tables_for
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    e = ds.episodes[i]
    ep = ds.load(i, images=False)
    meas, start, _ = tables_for(int(e["seed"]), e.get("tables", "random"), e.get("kinds") or None)
    item = e["item"]
    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
    ad = G2Adapter(r.profile)
    fps = float(ds.fps)
    sub = int(round(r.profile.control.joint_servo_rate_hz / fps))
    if abs(sub * fps - r.profile.control.joint_servo_rate_hz) > 1e-6:
        raise ValueError(f"fps {fps:g} does not divide the servo rate")
    cmd0 = ad.to_vector(dict(zip(ad.joints, r.commanded_positions(ad.joints), strict=True)),
                        {g: float(r.ee_cmd[g]) for g in GRIPPERS})
    start_gap = float(np.abs(cmd0 - ep["observation.commanded"][0]).max())
    names = list(ad.joints)
    last = np.asarray(r.commanded_positions(names), np.float64)
    grip = {g: float(u) for g, u in zip(GRIPPERS, ep["observation.commanded"][0][GRIP_SLICE], strict=True)}
    A, S = ep["action"], ep["observation.state"]
    T = len(A)
    track = []
    body = r.m.body(item).id
    for k in range(T - 1):
        j, ee = ad.from_vector(A[k])
        q = np.asarray([j[n] for n in names], np.float64)
        for s in range(1, sub + 1):
            r.servo(names, list(last + (q - last) * s / sub))
        last = q
        for g, u in zip(GRIPPERS, A[k][GRIP_SLICE], strict=True):
            if abs(float(u) - grip[g]) > 1e-6:
                r.command_end_effector(g, ee[g])
                grip[g] = float(u)
        track.append(_joint_err(ad.read_state(r), S[k + 1]))
    r.end_servo()
    end = ad.read_state(r)
    pos = np.asarray(r.d.xpos[body], np.float64)
    rec_pos = np.asarray(ep["privileged.item_pose"][-1][:3], np.float64)
    drop = ((e.get("receipt") or {}).get("data") or {}).get("drop") or {}
    rec_in = drop.get("status") == "done"
    rep_in = in_bin(r, item)
    out = {"episode": i, "item": item, "seed": e["seed"], "frames": T, "start_cmd_gap": round(start_gap, 6),
           "joint_err_end_rad": round(_joint_err(end, S[-1]), 4),
           "joint_err_max_rad": round(max(track) if track else 0.0, 4),
           "grip_err_end": round(float(np.abs(end[GRIP_SLICE] - S[-1][GRIP_SLICE]).max()), 4),
           "item_err_m": round(float(np.linalg.norm(pos - rec_pos)), 4),
           "recorded_in_bin": rec_in, "replay_in_bin": rep_in, "same_outcome": rec_in == rep_in,
           "t_replay_s": round(r.now(), 3), "t_recorded_s": float(ep["timestamp"][-1])}
    out["within_tol"] = bool(out["joint_err_end_rad"] <= JOINT_TOL_RAD and out["item_err_m"] <= ITEM_TOL_M
                             and out["same_outcome"])
    return out
