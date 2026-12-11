"""Start poses: save one, check the arms are at it, drive them there (run ON the robot's Thor).

    source ~/app/env.sh ~/app && python3 home.py save [name]    # the arms' pose now -> name
    source ~/app/env.sh ~/app && python3 home.py check [name]   # exit 0 when at it
    source ~/app/env.sh ~/app && python3 home.py go [name]      # drive both arms there

The console runs `check` before START and `go` for RESET. A start pose depends on the task and the
scene, so poses are named; "default" is AgiBot's own rest pose, the one the arms come up in at
power-on. Its joint angles were never written down, so save it once from the robot: right after
boot, before anything has moved the arms, run `home.py save default`. Until a pose is saved,
START stays locked and RESET refuses (it won't drive to a guessed pose).

Poses live in $ROPLAY_DATA/poses.json. Arms only for now (the body, head and grippers stay where
they are). `go` is a straight joint-space move, min-jerk timed with Servo.clock(), at no more than
GO_VEL rad/s on any joint; it checks the motion gate every tick like every other motion, so PAUSE
holds it, RESUME carries on and STOP ends it. The last line printed is `RESULT {json}`.
"""

from __future__ import annotations

import json
import os
import sys
import time

POSES = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "poses.json")
AT_TOL = 0.03  # rad, worst joint: within this the arms are "at" the pose
try:  # standalone on the Thor (run from this directory) or imported as roplay.runtime.g2.home
    from g2math import NEAR_VEL
except ImportError:
    from roplay.runtime.g2.g2math import NEAR_VEL
GO_VEL = NEAR_VEL  # rad/s peak on the joint that moves furthest: the profile's NEAR cap (g2math mirrors it)
MIN_S = 1.5


def load(name: str, path: str = POSES) -> dict[str, float] | None:
    try:
        with open(path) as f:
            p = json.load(f).get(name)
    except (OSError, ValueError):
        return None
    return dict(p["joints"]) if p and p.get("joints") else None


def save(name: str, joints: dict[str, float], path: str = POSES) -> None:
    try:
        with open(path) as f:
            all_ = json.load(f)
    except (OSError, ValueError):
        all_ = {}
    all_[name] = {"joints": {k: round(v, 5) for k, v in joints.items()}, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(all_, f, indent=1)
    os.replace(tmp, path)


def worst(now: dict[str, float], pose: dict[str, float]) -> tuple[str, float]:
    """The joint furthest from the pose and how far (rad)."""
    return max(((n, abs(now[n] - q)) for n, q in pose.items()), key=lambda x: x[1])


def duration(dist: float, vel: float = GO_VEL) -> float:
    """Min-jerk peaks at 1.875x the mean speed."""
    return max(MIN_S, 1.875 * dist / vel)


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def result(**kw) -> None:
    print("RESULT " + json.dumps(kw), flush=True)


def main(argv) -> int:
    if len(argv) < 2 or argv[1] not in ("save", "check", "go"):
        print(__doc__)
        return 2
    cmd, name = argv[1], (argv[2] if len(argv) > 2 else "default")
    pose = load(name)
    if cmd != "save" and pose is None:
        result(ok=False, why=f"no start pose '{name}' saved: put the arms there and run home.py save {name}")
        return 1
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # g2common, as the other tools
    from g2common import ARM_L, ARM_R, MotionStopped, Servo, gdk, health, positions

    names = ARM_L + ARM_R
    with gdk() as g:
        robot = g.Robot()
        now = dict(zip(names, positions(robot, names), strict=True))
        if cmd == "save":
            save(name, now)
            result(ok=True, why=f"saved '{name}' to {POSES}")
            return 0
        j, err = worst(now, pose)
        if cmd == "check" or err < AT_TOL / 2:
            ok = err < AT_TOL
            # every joint the robot reports, for the console's check of the straight way home (home_line.py)
            every = {s["name"]: round(float(s["position"]), 5) for s in robot.get_joint_states()["states"]
                     if s.get("position") is not None}
            result(ok=ok, err=round(err, 4), joint=j, why="at the start pose" if ok else
                   f"{j} is {err * 1e3:.0f} mrad from start pose '{name}': RESET", now=every, pose=pose)
            return 0 if ok else 1
        if (bad := health(robot)):
            result(ok=False, why="robot not healthy: " + "; ".join(bad))
            return 1
        servo = Servo(robot, names, max_vel=GO_VEL * 2)  # the profile sets the speed; this is a cap
        q0, q1 = [now[n] for n in names], [pose[n] for n in names]
        dur = duration(err)
        print(f"[home] to '{name}': worst {j} {err * 1e3:.0f} mrad, {dur:.1f} s", flush=True)
        try:
            t0 = servo.clock()
            while (t := servo.clock() - t0) < dur + 0.5:
                a = minjerk(t / dur)
                servo.send([x + (y - x) * a for x, y in zip(q0, q1, strict=True)])
        except MotionStopped as e:
            result(ok=False, why=f"stopped on the way: {e}")
            return 1
        now = dict(zip(names, positions(robot, names), strict=True))
        j, err = worst(now, pose)
        ok = err < AT_TOL
        result(ok=ok, err=round(err, 4), joint=j, why="at the start pose" if ok else f"ended {err * 1e3:.0f} mrad off at {j}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
