"""One small Cartesian move with the vendor's end_effector_pose_control (built-in whole-body IK).

Docs (GDK 4.1.5): stream at 50 Hz, no step inputs, no collision checking, no planning, small
moves only, avoid singularities. In control_mode 1/3 the pose is the flange `arm_*_end_link`
in base_link; the IK is whole-body, so this also watches the waist and aborts if it moves.

    python3 ee_nudge.py right --dz 0.02        # up 2 cm and back, 0.5 mm per tick (2.5 cm/s)
"""

import argparse
import time

import motion_gate
from g2common import BODY, gdk, health, positions

ap = argparse.ArgumentParser()
ap.add_argument("side", choices=["left", "right"])
ap.add_argument("--dx", type=float, default=0.0)
ap.add_argument("--dy", type=float, default=0.0)
ap.add_argument("--dz", type=float, default=0.02)
ap.add_argument("--step", type=float, default=0.0005, help="m per 50 Hz tick")
ap.add_argument("--body-tol", type=float, default=0.03, help="rad; abort if any waist joint moves more")
args = ap.parse_args()
d = (args.dx, args.dy, args.dz)
assert max(abs(x) for x in d) <= 0.05, "nudges only (<= 5 cm per axis)"

FRAME = {"left": "arm_l_end_link", "right": "arm_r_end_link"}[args.side]
RATE = 50.0

with gdk() as g:
    robot = g.Robot()
    bad = health(robot)
    assert not bad, bad
    groups = [n for n in dir(g.EndEffectorControlGroup) if n.startswith("k")]
    gname = next((n for n in groups if args.side in n.lower() and "both" not in n.lower()), None)
    assert gname, f"no single-arm group in {groups}"
    group = getattr(g.EndEffectorControlGroup, gname)

    def cur():
        m = robot.get_motion_control_status()
        for n, p in zip(m.frame_names, m.frame_poses, strict=False):
            if n == FRAME:
                return ([p.position.x, p.position.y, p.position.z],
                        [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
        raise RuntimeError(f"{FRAME} not in {list(m.frame_names)}")

    p0, q0 = cur()
    body0 = positions(robot, BODY)
    print(f"{FRAME} start p={[round(x, 4) for x in p0]} q={[round(x, 4) for x in q0]} group={gname}", flush=True)

    def send(p):
        req = g.EndEffectorPose()
        req.life_time = 1.0 / RATE
        req.group = group
        pose = req.left_end_effector_pose if args.side == "left" else req.right_end_effector_pose
        pose.position.x, pose.position.y, pose.position.z = p
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q0
        motion_gate.check()
        if robot.end_effector_pose_control(req) != 0:
            raise RuntimeError("end_effector_pose_control returned non-zero")

    dist = sum(x * x for x in d) ** 0.5
    n = max(1, int(dist / args.step))
    path = [[p0[i] + d[i] * k / n for i in range(3)] for k in range(n + 1)]
    path = path + [path[-1]] * int(RATE) + path[::-1] + [p0] * int(RATE)  # out, hold 1 s, back, hold 1 s
    try:
        t_next = time.perf_counter()
        for k, p in enumerate(path):
            send(p)
            if k % 10 == 0:
                bad = health(robot)
                drift = max(abs(a - b) for a, b in zip(positions(robot, BODY), body0, strict=False))
                if bad or drift > args.body_tol:
                    raise RuntimeError(f"tick {k}: health={bad} body drift={drift:.3f} rad")
            if k == n:
                time.sleep(0.3)
                pm, _ = cur()
                print(f"  at target: cmd={[round(x, 4) for x in p]} meas={[round(x, 4) for x in pm]}", flush=True)
            t_next += 1.0 / RATE
            time.sleep(max(0.0, t_next - time.perf_counter()))
    except Exception as ex:
        print("ABORT:", ex, flush=True)
    time.sleep(0.5)
    pe, _ = cur()
    print(f"end p={[round(x, 4) for x in pe]} (start {[round(x, 4) for x in p0]}); "
          f"body drift {max(abs(a - b) for a, b in zip(positions(robot, BODY), body0, strict=False))*1e3:.1f} mrad")
    print("health:", health(robot) or "OK")
