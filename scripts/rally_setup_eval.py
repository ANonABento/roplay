"""Twin test of the setup stage (roplay.rally.table_setup, 12-13): random table + placement -> self-calibration.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/rally_setup_eval.py --seeds 2 7 11 13 17 19 23 29 31 37 \
        --out results/pingpong/setup_1213.json --session-dir out/ping_pong/setup_cal

Per seed: a standard table (2.74 x 1.525 m) with its top TABLE_H +- TABLE_H_VAR over the floor, a top colour from
COLOURS, the robot placed +-PLACE_Y along the end line from the target spot, 0-PLACE_BACK further back, turned
+-PLACE_YAW_DEG. The setup looks (rendered head depth at the looks' joints), fits, advises; a person rolls it as told
with ROLL_ERR_M / ROLL_ERR_DEG of their own error (ASSUMED: a person pushing a 60 kg base by eye); repeat until the
setup is happy (at most MAX_ROUNDS). Reports the table pose error (the fit vs the truth), the stance error (where it
ends vs the target spot; the torso height vs the table), the head / view / reach checks and the time. Writes, per seed,
the session file the scorecard reads (`rally_eval --session-dir`): the belief, the true placement and the stance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLE_H, TABLE_H_VAR = 0.76, 0.03  # m: ITTF 0.76; the brief's +-3 cm
COLOURS = {"blue": ".05 .2 .45 1", "green": ".05 .35 .15 1", "black": ".07 .07 .08 1", "grey_cloth": ".45 .45 .43 1"}
PLACE_Y, PLACE_BACK, PLACE_YAW_DEG = 0.40, 0.40, 20.0  # the brief's placement spread
ROLL_ERR_M, ROLL_ERR_DEG = 0.02, 1.0  # a person's error rolling the robot as told (ASSUMED)
MAX_ROUNDS = 4


class TwinLook:
    """The setup's sensors on the twin: head depth rendered from the true table at the robot's joints now (the head
    where the setup put it), the table top at its height and colour."""

    def __init__(self, tw, truth, table_h, rgba, seed):
        from roplay.rally.stereo_sim import HeadDepthRenderer

        self.tw, self.truth = tw, truth
        self.names = list(tw.robot.profile.joints)
        self.q = dict(zip(self.names, tw.robot.joint_positions(self.names)))
        self.r = HeadDepthRenderer(truth, self.q, seed=seed, table_h=table_h, table_rgba=rgba)
        self.t = 0.0

    def joints(self):
        return dict(self.q)

    def head_to(self, q):
        self.q.update(q)
        self.r.set_view(self.truth, self.q)

    def head_depth(self):
        self.t += 1.0 / 30
        return self.t, self.r.render()


def place(standoff, y, yaw, base_z):
    from roplay.rally.geometry import TableFrame

    return TableFrame.behind_end(standoff=standoff, y=y, base_z=base_z, yaw=yaw)


def pose_errors(fit_table, truth, base_z, table_h, net_h):
    from roplay.rally.table_setup import robot_pose, table_height

    pf, pt = robot_pose(fit_table), robot_pose(truth)
    corners = np.array([[-1.37, -0.7625, 0], [-1.37, 0.7625, 0], [1.37, 0.7625, 0], [1.37, -0.7625, 0]])
    cerr = max(float(np.linalg.norm(fit_table.to_base(c) - truth.to_base(c))) for c in corners)
    tilt = math.degrees(math.acos(float(np.clip(fit_table.R[2] @ truth.R[2], -1, 1))))
    return {"pos_err_m": round(math.hypot(pf["x"] - pt["x"], pf["y"] - pt["y"]), 4),
            "along_err_m": round(pf["x"] - pt["x"], 4), "across_err_m": round(pf["y"] - pt["y"], 4),
            "yaw_err_deg": round(math.degrees(pf["yaw"] - pt["yaw"]), 3), "tilt_err_deg": round(tilt, 3),
            "height_err_m": round(table_height(fit_table, base_z) - table_h, 4),
            "corner_err_max_m": round(cerr, 4),
            "net_h_err_m": None if net_h is None else round(net_h - 0.1525, 4)}


def trial(seed, tw, a):
    from roplay.embodiment.profile import load_profile
    from roplay.rally.head_depth import _robot
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.safety_gate import SafetyGate
    from roplay.rally.stereo_sim import sim_rig
    from roplay.rally import table_setup as ts
    import roplay.rally.rally_play as rp

    rng = np.random.default_rng(10_000 + seed)
    tgt = ts.target_stand()
    h = float(TABLE_H + rng.uniform(-TABLE_H_VAR, TABLE_H_VAR))
    colour = list(COLOURS)[int(rng.integers(len(COLOURS)))]
    standoff = tgt["standoff"] + float(rng.uniform(0.0, PLACE_BACK))
    y = tgt["y"] + float(rng.uniform(-PLACE_Y, PLACE_Y))
    yaw = math.radians(float(rng.uniform(-PLACE_YAW_DEG, PLACE_YAW_DEG)))
    R = _robot()
    base_z_floor = float(R.base_z)  # base_link over the floor
    prof = load_profile("agibot_g2_omnipicker")
    rig = sim_rig()
    q_ready = rp.ready_pose(tw.rally)
    contact_x = float(tw.table.to_table(tw.kin.fk(q_ready)[0])[0])
    zone_ys = [float(z[1]) for z in tw.rally.zones.values()]
    seed_q = tw.rally.zone_q("middle")
    home_pitch = float(tw.robot.joint_positions([ts.HEAD_PITCH])[0])
    cfg = tw.cfg
    body_names = prof.groups["body"] + prof.groups["head"] + [j for s_, a_ in prof.arms.items() if s_ != cfg.arm for j in a_.joints]

    def reach(table, posture):
        q = {**dict(zip(body_names, tw.robot.joint_positions(body_names))), **posture}
        kin = PaddleKin(prof, cfg, {n: q[n] for n in body_names})
        return ts.reach_check(kin, SafetyGate(cfg, kin, table), table, seed_q)

    rounds = []
    start = {"standoff": standoff, "y": y, "yaw_deg": math.degrees(yaw)}
    res = None
    wall0 = time.perf_counter()
    for k in range(MAX_ROUNDS):
        truth = place(standoff, y, yaw, base_z_floor - h)
        look = TwinLook(tw, truth, h, COLOURS[colour], seed * 10 + k)
        res = ts.run_setup(look, look.head_to, prof, base_z_floor, rig,
                           lambda q, table: head_pose_table({**look.joints(), **q}, table), home_pitch,
                           reach=reach if a.reach else None, contact_x=contact_x, zone_ys=zone_ys, target=tgt,
                           wait=lambda dt: None)
        row = {"round": k, "true": {"standoff": round(standoff, 3), "y": round(y, 3), "yaw_deg": round(math.degrees(yaw), 2)},
               "found": res.table is not None, "say": res.say, "timing": res.timing, "looks": res.looks}
        if res.table is not None:
            row["err"] = pose_errors(res.table, truth, base_z_floor, h, res.net_h)
            row["move"] = {k_: round(v, 3) for k_, v in res.move.items()}
        rounds.append(row)
        if res.table is None or res.placement_ok:
            break
        # the person rolls it as told (+ their own error), in the robot's frame
        fwd = res.move["fwd"] + rng.normal(0, ROLL_ERR_M)
        left = res.move["left"] + rng.normal(0, ROLL_ERR_M)
        turn = math.radians(res.move["turn_left_deg"] + rng.normal(0, ROLL_ERR_DEG))
        x0 = -1.37 - standoff
        c, s = math.cos(yaw), math.sin(yaw)
        x1, y = x0 + c * fwd - s * left, y + s * fwd + c * left
        standoff, yaw = -1.37 - x1, yaw + turn
    out = {"seed": seed, "table_h": round(h, 4), "colour": colour, "start": start, "rounds": rounds,
           "wall_s": round(time.perf_counter() - wall0, 1)}
    if res is not None and res.table is not None:
        final = {"standoff": standoff, "y": y, "yaw": yaw, "table_h": h}
        want_x_shift = res.shoulder_dx
        out["final"] = {"placement_ok": res.placement_ok, "reach": res.reach, "head": res.head,
                        "view_blind": [k_ for k_, m in res.view.items() if m < 0],
                        "crouch_dz_m": round(res.crouch_dz, 4), "height_match_err_m": round(res.crouch_dz - (h - TABLE_H), 4),
                        "stance_err": {"along_m": round(standoff - (tgt["standoff"] + want_x_shift), 4),
                                       "across_m": round(y - tgt["y"], 4), "yaw_deg": round(math.degrees(yaw), 2)},
                        "err": rounds[-1]["err"], "posture": res.posture}
        if a.session_dir:
            Path(a.session_dir).mkdir(parents=True, exist_ok=True)
            ts.write_session(Path(a.session_dir) / f"cal_s{seed}.json", res,
                             extra={"truth": {k_: float(v) for k_, v in final.items()}, "seed": seed, "colour": colour})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 7, 11, 13, 17, 19, 23, 29, 31, 37])
    ap.add_argument("--out", default="results/pingpong/setup_1213.json")
    ap.add_argument("--session-dir", default=None)
    ap.add_argument("--no-reach", dest="reach", action="store_false")
    a = ap.parse_args(argv)
    from roplay.embodiment.profile import load_profile
    from roplay.rally.natural import stance_posture
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, stand_name="rally_stand", contact="published", standoff=0.764,
                   posture={**stance_posture(load_profile("agibot_g2_omnipicker")), "idx11_head_joint1": -0.20})
    rows = []
    for s in a.seeds:
        r = trial(s, tw, a)
        rows.append(r)
        f = r.get("final", {})
        print(f"seed {s}: h {r['table_h']:.3f} {r['colour']:10s} rounds {len(r['rounds'])} "
              f"err {f.get('err')} stance {f.get('stance_err')} reach {f.get('reach', {}).get('n')} "
              f"t {[x['timing'].get('total_s') for x in r['rounds']]}", flush=True)
    found = [r for r in rows if "final" in r]

    def med(get):
        v = [abs(get(r)) for r in found if get(r) is not None]
        return {"median": round(float(np.median(v)), 4), "max": round(float(np.max(v)), 4)} if v else None

    summary = {"trials": len(rows), "found": len(found), "placed_ok": sum(r["final"]["placement_ok"] for r in found),
               "rounds_median": float(np.median([len(r["rounds"]) for r in rows])),
               "table_pos_err_m": med(lambda r: r["final"]["err"]["pos_err_m"]),
               "table_yaw_err_deg": med(lambda r: r["final"]["err"]["yaw_err_deg"]),
               "table_height_err_m": med(lambda r: r["final"]["err"]["height_err_m"]),
               "corner_err_max_m": med(lambda r: r["final"]["err"]["corner_err_max_m"]),
               "net_h_err_m": med(lambda r: r["final"]["err"]["net_h_err_m"]),
               "first_look_pos_err_m": med(lambda r: r["rounds"][0].get("err", {}).get("pos_err_m")),
               "first_look_yaw_err_deg": med(lambda r: r["rounds"][0].get("err", {}).get("yaw_err_deg")),
               "stance_along_m": med(lambda r: r["final"]["stance_err"]["along_m"]),
               "stance_across_m": med(lambda r: r["final"]["stance_err"]["across_m"]),
               "stance_yaw_deg": med(lambda r: r["final"]["stance_err"]["yaw_deg"]),
               "height_match_err_m": med(lambda r: r["final"]["height_match_err_m"]),
               "reach_ok": sum(bool(r["final"]["reach"].get("ok")) for r in found if r["final"]["reach"]),
               "setup_s_per_round": med(lambda r: r["rounds"][-1]["timing"]["total_s"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "trials": rows}, indent=1, default=float))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
