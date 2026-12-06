"""Probe: the paddle's distance to the table's body along the glide routes (tuck -> ready -> zones -> ready
-> tuck), planned (dense joint-space samples between waypoints) and as glided by the twin (measured
joints, every tick). Prints the minimum per leg and where it happens. Twin only, no robot.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/route_clearance_probe.py
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from roplay.rally.geometry import paddle_corners, table_distance  # noqa: E402


def corners_t(rally, q):
    p, R = rally.kin.fk(q)
    return np.array([rally.table.to_table(c) for c in paddle_corners(p, R, rally.cfg)])


def planned_min(rally, q0, path, step=0.005):
    nodes = [q0] + list(path)
    best = (np.inf, None, None)
    for a, b in zip(nodes, nodes[1:]):
        span = max(abs(b[j] - a[j]) for j in b)
        n = max(2, int(np.ceil(span / step)))
        for k in range(n + 1):
            u = k / n
            q = {j: a[j] + u * (b[j] - a[j]) for j in b}
            c = corners_t(rally, q)
            d = table_distance(c)
            if d < best[0]:
                best = (d, c[np.argmin(c[:, 2])].round(3).tolist(), rally.table.to_table(rally.kin.fk(q)[0]).round(3).tolist())
    return best


def main():
    import roplay.rally.rally_play as rp
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, stand_name="rally_stand", contact="published")
    rally = tw.rally
    q_tuck = rally._q_cmd()
    meas = {"d": np.inf}

    def tick(now):
        tw.tick(now)
        q = dict(zip(rally.names, rally.robot.joint_positions(rally.names)))
        meas["d"] = min(meas["d"], table_distance(corners_t(rally, q)))

    rally.on_tick = tick
    legs = [("tuck->ready", lambda: rp.ready_pose(rally), "middle")]
    legs += [(f"->{z}", (lambda z=z: rally.zone_q(z)), z) for z in rally.zones]
    legs += [("->ready", lambda: rp.ready_pose(rally), "middle")]
    for name, qf, zone in legs:
        q0 = rally._q_cmd()
        q_t = qf()
        path, why = rally.route(q_t, zone)
        if path is None:
            print(f"{name}: REFUSED {why.detail}")
            continue
        d, low, blade = planned_min(rally, q0, path)
        meas["d"] = np.inf
        rally.glide(path)
        print(f"{name}: {len(path)} waypoints; planned min {d * 100:.1f} cm (lowest corner {low}, blade {blade}); "
              f"glided min {meas['d'] * 100:.1f} cm")
    # the way back: ready -> tuck, straight joint line (toolbox.rest's route before 12-06) and route_home
    q0 = rp.ready_pose(rally)
    d, low, blade = planned_min(rally, q0, [q_tuck])
    print(f"ready->tuck straight: planned min {d * 100:.1f} cm (lowest corner {low}, blade {blade})")
    if hasattr(rally, "route_home"):
        path, why = rally.route_home(q_tuck)
        if path is None:
            print("ready->tuck route_home: REFUSED", why.detail)
        else:
            d, low, blade = planned_min(rally, rally._q_cmd(), path)
            meas["d"] = np.inf
            rally.glide(path)
            print(f"ready->tuck route_home: {len(path)} waypoints; planned min {d * 100:.1f} cm (lowest corner {low}); "
                  f"glided min {meas['d'] * 100:.1f} cm; tuck reached err "
                  f"{max(abs(rally._q_cmd()[j] - q_tuck[j]) for j in q_tuck):.4f} rad")
    print("tuck blade:", rally.table.to_table(rally.kin.fk(q_tuck)[0]).round(3).tolist(),
          "dist", round(table_distance(corners_t(rally, q_tuck)) * 100, 1), "cm")


if __name__ == "__main__":
    main()
