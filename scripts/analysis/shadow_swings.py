"""Run 8, stage 3: the real shadow-swing test, planned in the twin (DATA ONLY: nothing here talks to a robot).

From a twin rally's recorded strokes (rally_eval --record DIR: every incoming ball's next servo commands, 100 Hz), pick
a short list of real stroke shapes the planner made with the chosen grip, and for each: the command (joint angles,
100 Hz, from the ready pose through the swing and back), its peak joint speed / acceleration, its clearances (the
paddle's corners to the table's body -- at the twin's placement and with the table's front edge 1.14 m from the head
camera, as at the robot --, the self-body check's gap to the torso / head / other arm, the rally gate), the grip load
along it (kinematic: from the command's own tool motion, gravity included; no ball) through the grip's slip model,
and the approach from the robot's start pose (right arm hanging at the side, as read from the robot 12-08) to the ready
pose, checked as one glide leg (the gate, ROUTE_CLEAR_M from the table's body, the body gap).

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/shadow_swings.py --records DIR --ready READY.json --cap 1.0 \\
        --mount 0 90 0 --paddle-grip in_hand --out OUT.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

# the robot's start pose, read from the robot 12-08 (data/robot/a1/live1/live1_alljoints.json): right arm hanging
START_ARM = {"idx61_arm_r_joint1": -1.385, "idx62_arm_r_joint2": -1.547, "idx63_arm_r_joint3": 1.566,
             "idx64_arm_r_joint4": -1.565, "idx65_arm_r_joint5": 0.001, "idx66_arm_r_joint6": 0.001,
             "idx67_arm_r_joint7": 0.05}
REAL_EDGE_FROM_HEAD_M = 1.14  # the table's front edge from the head camera (the user, 12-08)


def build_twin(a):
    from roplay.embodiment.profile import load_profile
    from roplay.rally.natural import stance_posture
    from roplay.rally.twin import RallyTwin

    posture = stance_posture(load_profile("agibot_g2_omnipicker"))
    from roplay.rally.mount import MEASURED_HANDLE_M

    mount = {"tilt": a.mount[0], "twist": a.mount[1], "offset": a.mount[2], "model": "body", "grip": a.paddle_grip,
             "handle_box": MEASURED_HANDLE_M}
    tw = RallyTwin(seed=0, vel_override=a.cap, stand_name="rally_stand", contact="published", posture=posture,
                   standoff=0.764, mount=mount)
    return tw, posture


def tool_motion_load(tw, names, Q, dt):
    """The grip's load along a joint path (kinematic): tool pose from FK of each command, its angular velocity /
    acceleration and the payload's centre-of-mass acceleration by finite differences; tau (tool frame) = I alpha +
    w x I w + r x M (a_com - g). Same terms as roplay.rally.grip_load (there from the twin's dynamics)."""
    from roplay.rally import mount as mnt

    cfg = tw.cfg
    R_tool_b, tcp_b = mnt.tool_in_blade(cfg)
    M, com_b, I_b = mnt.inertia_about(cfg, np.zeros(3))
    T = R_tool_b.T
    com_t = T @ (com_b - tcp_b)
    I_t = T @ (I_b - M * (com_b @ com_b * np.eye(3) - np.outer(com_b, com_b))) @ T.T
    Rs, ps = [], []
    for q in Q:
        pos, Rb = tw.kin.fk(dict(zip(names, q)))  # blade, base frame (z up)
        Rt = Rb @ R_tool_b
        Rs.append(Rt)
        ps.append(pos + Rb @ tcp_b + Rt @ com_t)
    Rs, ps = np.array(Rs), np.array(ps)
    n = len(Q)
    w = np.zeros((n, 3))
    for k in range(1, n - 1):  # body angular velocity from R(k-1) -> R(k+1), world frame
        dR = Rs[k + 1] @ Rs[k - 1].T
        ang = math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        if ang > 1e-9:
            ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * math.sin(ang))
            w[k] = ax * ang / (2 * dt)
    al = np.gradient(w, dt, axis=0)
    a_com = np.gradient(np.gradient(ps, dt, axis=0), dt, axis=0)
    g = np.array([0, 0, -9.81])
    tau = np.zeros((n, 3))
    for k in range(n):
        R = Rs[k]
        I = R @ I_t @ R.T
        r = R @ com_t
        F = M * (a_com[k] - g)
        tau[k] = R.T @ (I @ al[k] + np.cross(w[k], I @ w[k]) + np.cross(r, F))
    return tau


def slip_on(tw, tau, t, contact, mu_t=None):
    from roplay.rally.grip_slip import grip_axes, replay

    ax = grip_axes(tw.cfg, contact=contact, mu_t=mu_t)
    tr = {"t": t, "tau": tau.astype(np.float32), "hit_t": np.zeros(0), "hit_L": np.zeros((0, 3)),
          "I": np.array([0.0] * len(ax)), "names": np.array([x["name"] for x in ax]), "a": np.array([x["a"] for x in ax]),
          "kind": np.array([x["kind"] for x in ax]), "cap": np.array([x["cap"] for x in ax]),
          "backlash": np.array([x.get("backlash", 0.0) for x in ax]), "reseat": np.array([x.get("reseat", True) for x in ax])}
    from roplay.rally import mount as mnt  # the payload's inertia about each axis at the TCP, as GripSlip has it

    R_tool_b, tcp_b = mnt.tool_in_blade(tw.cfg)
    Mm, com_b, I_b = mnt.inertia_about(tw.cfg, tcp_b)
    It = R_tool_b.T @ I_b @ R_tool_b
    tr["I"] = np.array([float(x["a"] @ It @ x["a"]) for x in ax])
    out = replay(tr, 1.0)
    out["peak_tau_tool_Nm"] = np.round(np.abs(tau).max(0), 3).tolist()
    out["caps_Nm"] = {x["name"]: round(x["cap"], 3) for x in ax}
    out["peak_over_cap"] = {x["name"]: round(float(np.abs(tau @ x["a"]).max() / x["cap"]), 2) for x in ax}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--ready", required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--mount", type=float, nargs=3, default=(0.0, 90.0, 0.0))
    ap.add_argument("--paddle-grip", default="in_hand")
    ap.add_argument("--contact", default="vtip")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    from roplay.rally.ballistics import TABLE_X
    from roplay.rally.geometry import TableFrame, paddle_corners, table_distance
    from roplay.rally.routine import ROUTE_CLEAR_M

    tw, posture = build_twin(a)
    r = tw.rally
    names = list(tw.kin.joints)
    q_ready = {k: float(v) for k, v in json.loads(Path(a.ready).read_text())["q"].items()}
    # the head (head_link3) in the table frame, as the twin's tracker is placed
    bx, by, _ = tw.robot.base_pose()
    hb = tw.robot.d.body("head_link3").xpos - np.array([bx, by, tw.robot.d.body(tw.robot.profile.base_frame).xpos[2]])
    head = tw.table.to_table(hb)
    edge_twin = float(-TABLE_X - head[0])
    stand_real = 0.764 + (REAL_EDGE_FROM_HEAD_M - edge_twin)
    t_real = TableFrame.behind_end(standoff=stand_real, y=float(tw.table.t[1]), base_z=float(tw.table.t[2]))

    def clear(q):
        pos, Rb = tw.kin.fk(q)
        out = []
        for tb in (tw.table, t_real):
            cs = paddle_corners(tb.to_table(pos), tb.rot_to_table(Rb), tw.cfg)
            out.append(table_distance(cs))
        return out

    strokes = []
    for f in sorted(glob.glob(str(Path(a.records) / "*.pkl"))):
        rec = pickle.load(open(f, "rb"))
        for i, b in enumerate(rec["balls"]):
            if not b["cpu"]["returned"]:
                continue
            t, C = np.asarray(b["t"]), np.asarray(b["cmd"], float)
            # from the last tick at rest (the ready pose) through contact until back at rest
            v = np.abs(np.diff(C, axis=0)).max(1) / 0.01
            moving = np.where(v > 0.02)[0]
            if not len(moving):
                continue
            k0, k1 = max(0, moving[0] - 5), min(len(C) - 1, moving[-1] + 6)
            Q, T = C[k0:k1 + 1], t[k0:k1 + 1]
            strokes.append({"file": Path(f).name, "ball": i, "t": T - T[0], "Q": Q, "contact_t": b["cpu"]["contact_t"] - T[0],
                            "kind": b["kind"], "end_at_rest": bool(moving[-1] + 6 < len(C) - 1)})
    print(f"{len(strokes)} returned strokes", flush=True)
    rows = []
    for s in strokes:
        Q, T = s["Q"], s["t"]
        dt = 0.01
        qd = np.gradient(Q, dt, axis=0)
        qdd = np.gradient(qd, dt, axis=0)
        kc = int(np.argmin(np.abs(T - s["contact_t"])))
        pc, _ = tw.kin.fk(dict(zip(names, Q[kc])))
        pct = tw.table.to_table(pc)
        cl = np.array([clear(dict(zip(names, q))) for q in Q[::2]])
        gaps = [r.body_gap(dict(zip(names, q))) for q in Q[::3]]
        gate_ok = all(r.gate.pose(dict(zip(names, q))).ok for q in Q[::2])
        tau = tool_motion_load(tw, names, Q, dt)
        sl = slip_on(tw, tau, T, a.contact)
        rows.append({"file": s["file"], "ball": s["ball"], "kind": s["kind"], "duration_s": round(float(T[-1]), 2),
                     "contact_s": round(float(s["contact_t"]), 3), "contact_blade_table_m": np.round(pct, 3).tolist(),
                     "peak_qd_rad_s": np.round(np.abs(qd).max(0), 3).tolist(), "peak_qdd_rad_s2": np.round(np.abs(qdd).max(0), 2).tolist(),
                     "min_table_distance_twin_m": round(float(cl[:, 0].min()), 3), "min_table_distance_real_m": round(float(cl[:, 1].min()), 3),
                     "min_body_gap_m": round(float(min(gaps)), 3), "gate_ok": gate_ok, "end_at_rest": s["end_at_rest"],
                     "grip": sl, "q": np.round(Q, 4).tolist()})
    # the short list: across the contact's sideways spread (wide forehand .. backhand side) + the fastest
    ok = [x for x in rows if x["gate_ok"] and x["end_at_rest"]]
    ok.sort(key=lambda x: x["contact_blade_table_m"][1])
    pick = []
    if ok:
        for qq in np.linspace(0, len(ok) - 1, max(1, a.n - 1)).round().astype(int):
            if ok[qq] not in pick:
                pick.append(ok[qq])
        fast = max(ok, key=lambda x: max(x["peak_qd_rad_s"]))
        if fast not in pick:
            pick.append(fast)
    # the approach: the start pose (arm hanging) -> the ready pose, one straight joint-space leg
    leg = r.leg(START_ARM, q_ready, ROUTE_CLEAR_M)
    span = max(abs(q_ready[j] - START_ARM[j]) for j in names)
    out = {"cap_rad_s": a.cap, "grip": {"mount": list(a.mount), "paddle_grip": a.paddle_grip, "contact": a.contact},
           "joints": names, "dt_s": 0.01, "start_pose_arm": START_ARM, "stance_body": posture, "ready_q": q_ready,
           "approach": {"gate_ok": bool(leg.ok), "why": f"{leg.reason}: {leg.detail}" if not leg.ok else None, "max_joint_span_rad": round(span, 3),
                        "min_body_gap_m": round(min(r.body_gap({j: START_ARM[j] + k / 20 * (q_ready[j] - START_ARM[j]) for j in names}) for k in range(21)), 3)},
           "table": {"twin_edge_from_head_m": round(edge_twin, 3), "real_edge_from_head_m": REAL_EDGE_FROM_HEAD_M,
                     "real_standoff_m": round(stand_real, 3)},
           "returned_strokes": len(rows), "all_gate_ok": sum(x["gate_ok"] for x in rows),
           "summary_all": {"peak_qd_max": round(max(max(x["peak_qd_rad_s"]) for x in rows), 3) if rows else None,
                           "min_table_distance_real_m": round(min(x["min_table_distance_real_m"] for x in rows), 3) if rows else None,
                           "min_body_gap_m": round(min(x["min_body_gap_m"] for x in rows), 3) if rows else None,
                           "grip_lost": sum(1 for x in rows if x["grip"]["lost_t"] is not None),
                           "grip_turn_max_deg": round(max(x["grip"]["turn_max_deg"] for x in rows), 2) if rows else None},
           "picked": pick, "wall_s": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("picked", "stance_body", "ready_q", "start_pose_arm")}, indent=1, default=float))
    for x in pick:
        print({k: v for k, v in x.items() if k not in ("q",)})


if __name__ == "__main__":
    main()
