"""Start poses: save one, check the arms are at it, drive them there (run ON the robot's Thor).

    source ~/app/env.sh ~/app && python3 home.py save [name]    # the arms' pose now -> name
    source ~/app/env.sh ~/app && python3 home.py check [name]   # exit 0 when at it
    source ~/app/env.sh ~/app && python3 home.py go [name]      # drive both arms there

The console runs `check` before START and `go` for RESET. A start pose depends on the task and the
scene, so poses are named; "default" is AgiBot's own rest pose, the one the arms come up in at
power-on. Its joint angles were never written down, so save it once from the robot: right after
boot, before anything has moved the arms, run `home.py save default`. Until a pose is saved,
START stays locked and RESET refuses (it won't drive to a guessed pose).

Poses live in $ROPLAY_DATA/poses.json. RESET brings back everything but the base (user, 12-12: a nod
that ended off left the head at yaw 0.127 / pitch 0.387 through every RESET, so each look after it was
outside the head calibration): the arms, the head, the torso and the grippers. A pose saved before
12-12 holds the arms only; the rest comes from REST (the head calibration's pose, the torso as it stands
after boot: both read from the 12-11 capture's looks) and GRIPPER_REST (closed, as the start pose has
them). `save` records the arms, torso, head and grippers.

`go`, in order: the head (the vendor's one-shot head move at HEAD_VEL, gate + dead-man checked first,
waited out); the arms and, only when a torso joint is off, the torso in one straight joint-space line,
min-jerk timed with Servo.clock(), at no more than GO_VEL rad/s on any joint, the gate checked every
tick (PAUSE holds it, RESUME carries on, STOP ends it); then each gripper that is off, unless it is
holding something (it would squeeze it: said in the result, left for the operator). `check` compares the
arms, torso and head (START needs all three at the pose). The last line printed is `RESULT {json}`.
"""

from __future__ import annotations

import json
import os
import sys
import time

POSES = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "poses.json")
AT_TOL = 0.03  # rad, worst joint: within this the arms are "at" the pose
try:  # standalone on the Thor (run from this directory) or imported as roplay.runtime.g2.home
    from g2math import GRIPPER, NEAR_VEL
except ImportError:
    from roplay.runtime.g2.g2math import GRIPPER, NEAR_VEL
GO_VEL = NEAR_VEL  # rad/s peak on the joint that moves furthest: the profile's NEAR cap (g2math mirrors it)
MIN_S = 1.5
# The rest of the robot at the start pose when a saved pose doesn't say (poses saved before 12-12: arms only).
# Head: the pose the head calibration was fitted at (every 12-11 capture look: 0, 0, 0.3535). Torso: as it stands
# after boot (the same looks; nothing has moved it since). Base: never (navigation is not RESET's).
REST = {"idx01_body_joint1": -0.6899, "idx02_body_joint2": 1.5603, "idx03_body_joint3": -0.8642,
        "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0,
        "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.3535}
GRIPPER_REST = 0.0  # rad, closed: as the start pose has them (12-12 read: both 0.0)
GRIPPER_NAMES = dict(GRIPPER)  # side -> the gripper joint (g2math)
HEAD_VEL = 0.3  # rad/s real peak (= capture_view.HEAD_VEL: the robot-wide 0.3 rule applies to the head)
HEAD_TOL = 0.01  # rad: the head is there (= capture_view.HEAD_TOL)
TORSO_STILL = 0.002  # rad: a torso joint closer than this to the pose isn't streamed (= real_g2.TORSO_HOLD_TOL)
GRIP_TOL = 0.05  # rad: a gripper this close to its rest is left alone
HOLDING_EFFORT = 3.0  # a gripper short of closed pushing harder than this holds something (rest reads 0.2-1.3)
GRIP_WAIT_S = 1.5  # s a gripper command keeps the fingers moving (= real_g2.GRIPPER_MOVE_S)


def is_head(j: str) -> bool:
    return "_head_" in j


def is_body(j: str) -> bool:
    return "_body_" in j


def full_pose(pose: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """(joint targets: the saved pose with REST filling in the torso and head it doesn't hold, gripper targets by side:
    the saved angle, else GRIPPER_REST)."""
    joints = {**REST, **{k: v for k, v in pose.items() if k not in GRIPPER_NAMES.values()}}
    grips = {s: float(pose.get(n, GRIPPER_REST)) for s, n in GRIPPER_NAMES.items()}
    return joints, grips


def gripper_step(pos: float, effort: float, target: float) -> str:
    """What RESET does with one gripper: 'leave' (there), 'holding' (short of closed and pushing: it holds
    something, and closing on it would squeeze it) or 'move'."""
    if abs(pos - target) < GRIP_TOL:
        return "leave"
    if pos < GRIPPER_REST - GRIP_TOL and effort > HOLDING_EFFORT:
        return "holding"
    return "move"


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
    import motion_gate
    from g2common import ARM_L, ARM_R, BODY, HEAD, MotionStopped, Servo, gdk, health, positions
    from g2math import HEAD_PEAK_RATIO, head_command_vel

    names = ARM_L + ARM_R + BODY + HEAD

    def read_grippers(robot) -> dict[str, tuple[float, float]]:
        st = robot.get_end_state()
        out = {}
        for s in GRIPPER_NAMES:
            e = st[f"{s}_end_state"]["end_states"][0]
            out[s] = (float(e["position"]), float(e["effort"]))
        return out

    with gdk() as g:
        robot = g.Robot()
        now = dict(zip(names, positions(robot, names), strict=True))
        if cmd == "save":
            grips = read_grippers(robot)
            save(name, {**now, **{GRIPPER_NAMES[s]: p for s, (p, _) in grips.items()}})
            result(ok=True, why=f"saved '{name}' (arms, torso, head, grippers) to {POSES}")
            return 0
        if cmd == "go":  # RESET: the vendor payload back to 0 kg (pick_guard, 12-13; nothing unless its payload is on)
            try:
                from roplay.runtime.g2 import pick_guard
            except ImportError:  # (standalone without the package: the payload half can't be on either)
                pick_guard = None
            if pick_guard is not None:
                pick_guard.reset_payload(robot, log=lambda m: print(m, flush=True), gdk_module=g)
        target, grip_target = full_pose(pose)
        j, err = worst(now, target)
        grips = read_grippers(robot)
        steps = {s: gripper_step(p, e, grip_target[s]) for s, (p, e) in grips.items()}
        grips_ok = all(v == "leave" for v in steps.values())
        if cmd == "check" or (err < AT_TOL / 2 and grips_ok):
            ok = err < AT_TOL
            # every joint the robot reports, for the console's check of the straight way home (home_line.py)
            every = {s["name"]: round(float(s["position"]), 5) for s in robot.get_joint_states()["states"]
                     if s.get("position") is not None}
            result(ok=ok, err=round(err, 4), joint=j, why="at the start pose" if ok else
                   f"{j} is {err * 1e3:.0f} mrad from start pose '{name}': RESET", now=every, pose=target)
            return 0 if ok else 1
        if (bad := health(robot)):
            result(ok=False, why="robot not healthy: " + "; ".join(bad))
            return 1
        done = []
        try:
            # 1) the head: the vendor's one-shot move (once sent it runs to the end), gate + dead-man first
            h1 = [target[n] for n in HEAD]
            h0 = [now[n] for n in HEAD]
            dh = max(abs(a - b) for a, b in zip(h0, h1, strict=True))
            if dh > HEAD_TOL:
                print(f"[home] head to {[round(x, 4) for x in h1]}: {dh * 1e3:.0f} mrad", flush=True)
                motion_gate.check()
                motion_gate.require_deadman()
                motion_gate.wait_head(gate=True)
                bound = 2.0 + 1.5 * HEAD_PEAK_RATIO * dh / HEAD_VEL
                motion_gate.head_moving("home.py head", time.time() + bound)
                try:
                    motion_gate.active("home.py", force=True, until=time.time() + bound)
                    robot.move_head_joint(h1, [head_command_vel(HEAD_VEL)] * 3)
                    t_end = time.time() + bound
                    while max(abs(a - b) for a, b in zip(positions(robot, HEAD), h1, strict=True)) >= HEAD_TOL:
                        if time.time() > t_end:
                            result(ok=False, why=f"head not at the start pose after {bound:.0f} s: at "
                                                 f"{[round(x, 3) for x in positions(robot, HEAD)]}")
                            return 1
                        time.sleep(0.05)
                finally:
                    motion_gate.head_still()
                done.append("head")
            # 2) the arms, and the torso only when it is off: one straight joint line
            body_off = [n for n in BODY if abs(now[n] - target[n]) > TORSO_STILL]
            stream = ARM_L + ARM_R + (BODY if body_off else [])
            now = dict(zip(names, positions(robot, names), strict=True))
            js, es = worst({n: now[n] for n in stream}, {n: target[n] for n in stream})
            if es >= AT_TOL / 2 or body_off:
                servo = Servo(robot, stream, max_vel=GO_VEL * 2)  # the profile sets the speed; this is a cap
                q0, q1 = [now[n] for n in stream], [target[n] for n in stream]
                dur = duration(es)
                print(f"[home] to '{name}': worst {js} {es * 1e3:.0f} mrad, {dur:.1f} s"
                      + (f" (torso too: {', '.join(body_off)})" if body_off else ""), flush=True)
                t0 = servo.clock()
                while (t := servo.clock() - t0) < dur + 0.5:
                    a = minjerk(t / dur)
                    servo.send([x + (y - x) * a for x, y in zip(q0, q1, strict=True)])
                done.append("arms + torso" if body_off else "arms")
            # 3) the grippers that are off, unless one holds something
            for s, step in steps.items():
                if step != "move":
                    continue
                motion_gate.check()
                motion_gate.require_deadman()
                motion_gate.active("home.py", force=True, until=time.time() + GRIP_WAIT_S)
                robot.move_end_effector_joint([grip_target[s]], [0.0], f"{s}_tool")
                done.append(f"{s} gripper")
            if any(v == "move" for v in steps.values()):
                time.sleep(GRIP_WAIT_S)
        except MotionStopped as e:
            result(ok=False, why=f"stopped on the way ({', '.join(done) or 'nothing'} done): {e}")
            return 1
        now = dict(zip(names, positions(robot, names), strict=True))
        j, err = worst(now, target)
        ok = err < AT_TOL
        held = [s for s, v in steps.items() if v == "holding"]
        why = "at the start pose" if ok else f"ended {err * 1e3:.0f} mrad off at {j}"
        if held:
            why += f"; the {' and '.join(held)} gripper holds something: left as it is (open it from the console)"
        result(ok=ok, err=round(err, 4), joint=j, why=why, moved=done)
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
