"""Can the twin's torso and head follow what the robot maker's own motions ask? (12-12)

    python scripts/analysis/twin_body_follow.py [waveOneHand bow_v1 ...]   # default: every local vendor file

Plays each vendor gesture file (roplay.factory.gesture.vendor: AgiBot's G2 factory gestures, local copy) on the twin's
MuJoCo model at the file's own timing: every row is the position command of its joints for one servo period, physics
in between (no speed caps: this asks what the MODEL can follow, not what the robot is allowed). Per part it reports the
worst tracking error (command - joint, rad) and the joint's top speed over a servo period, twice: with the twin as
built and fed as SimRobot feeds it (the servo's velocity feedforward on the torso's and head's passive dampers:
roplay.sim.g2_model.DamperFeedforward) and without the feedforward (the twin before 12-12: the damper brakes the joint
at its own speed), to show what the change did.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DAMPED = ("torso", "head")  # the parts whose joints carry a passive damper in the twin



def replay(m, d0, traj, parts, feed=True):
    import mujoco

    from roplay.sim.g2_model import DamperFeedforward

    m2 = m
    d = mujoco.MjData(m2)
    d.qpos[:] = d0.qpos
    acts = {m2.actuator(i).name: i for i in range(m2.nu)}
    cols = [k for k, n in enumerate(traj.names) if n in acts]
    for k in cols:
        d.qpos[m2.jnt_qposadr[m2.joint(traj.names[k]).id]] = traj.Q[0, k]
        d.ctrl[acts[traj.names[k]]] = traj.Q[0, k]
    mujoco.mj_forward(m2, d)
    ff = DamperFeedforward(m2, d, traj.dt, traj.names) if feed else None  # (the servo's velocity feedforward, as SimRobot)
    sub = int(round(traj.dt / m2.opt.timestep))
    err = {p: 0.0 for p in set(parts.values())}
    top = {p: 0.0 for p in set(parts.values())}
    prev = {k: traj.Q[0, k] for k in cols}
    for row in traj.Q:
        for k in cols:
            d.ctrl[acts[traj.names[k]]] = row[k]
        for _ in range(sub):
            if ff is not None:
                ff.update(d.time)
            mujoco.mj_step(m2, d)
        for k in cols:
            n = traj.names[k]
            if n not in parts:
                continue
            j = m2.joint(n).id
            p = parts[n]
            err[p] = max(err[p], abs(row[k] - d.qpos[m2.jnt_qposadr[j]]))
            q = d.qpos[m2.jnt_qposadr[j]]
            top[p] = max(top[p], abs(q - prev[k]) / traj.dt)  # (per servo period: the staircase's own bursts not counted)
            prev[k] = q
    return err, top


def main(argv) -> int:
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import vendor
    from roplay.factory.gesture import worlds as W
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    cfg = vendor.load_config()
    twin = W.build(W.RETARGET_WORLD, W.REFERENCE)
    trajs, _ = vendor.read_all(P, cfg)
    if argv:
        trajs = [t for t in trajs if t.name in argv]
    for t in trajs:
        parts = {n: P.envelope_part(n) for n in t.moving(float(cfg["moving_rad"])) if P.envelope_part(n) in DAMPED}
        if not parts:
            continue
        new_e, new_v = replay(twin.m, twin.d, t, parts)
        old_e, old_v = replay(twin.m, twin.d, t, parts, feed=False)
        peaks = vendor.robust_peaks(t, cfg)
        ask = {p: max(peaks[n]["vel_max"] for n in parts if parts[n] == p) for p in set(parts.values())}
        print(f"{t.name:32s} " + "; ".join(
            f"{p}: asks {ask[p]:.2f} rad/s | now err {new_e[p] * 1e3:.0f} mrad, top {new_v[p]:.2f} | before err "
            f"{old_e[p] * 1e3:.0f} mrad, top {old_v[p]:.2f}" for p in sorted(ask)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
