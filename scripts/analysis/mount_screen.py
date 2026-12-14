"""Run 6, stage 1: a kinematic screen of paddle mounts (roplay.rally.mount) before any library / rally.

For one mount (tilt about the pads' normal, twist about the handle, bend offset; the rigid paddle + adapter in
every check) and one stance (natural = run 5's stance + stand-back 0.764 + IK posture prior; upright = run 4's,
no prior, the venue's standoff):
* zones: does the rally's own zone finder (FACE along +x at the end line) hold the face at all (the rally needs it);
* ready: the most natural gate-cleared ready pose (natural_ready.library_seed: blade positions x faces near
  READY_FACE x IK seeds) -> U, wrist_dev (forearm vs the wrist->blade line: what a viewer sees), wrist_bend (forearm
  vs the gripper's approach axis: the robot's own wrist), upper arm elevation, elbow under the shoulder;
* contact window: CONTACT_PTS blade points x CONTACT_FACES faces in front of the shoulder (where the low-cap
  stroke meets gentle balls), each solved from the ready pose: the share reached (IK + position rules + gate with
  FAST_MARGIN + body gap incl. the paddle), and the median contact U / wrist_dev / wrist_bend / elbow drop.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/mount_screen.py --mount 30 0 0.03 --stance natural --out x.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/analysis")

CONTACT_PTS = [(f, dy, u) for f in (0.40, 0.55) for dy in (-0.25, 0.0, 0.25) for u in (0.20, 0.38)]
CONTACT_FACES = [(10, 0), (25, 0), (10, -20), (10, 20)]  # (pitch up, yaw toward +y) deg, swing_lib.face


def finger_gap(kin) -> float:
    """Buildability: the closest the blade / neck boxes come to the gripper's own geoms (fingers, palm) -- rigid
    with the mount, so a fixed number; < 0: the part would pass through the fingers. The grip block is meant to be
    between the fingers and is left out."""
    import mujoco

    m = kin.ik.m
    kin.ik.cfg.update(kin.q0_full)
    d = kin.ik.cfg.data
    mujoco.mj_kinematics(m, d)
    pg = [m.geom(n).id for n in kin.paddle_geoms if not n.endswith("grip")]
    side = "r" if kin.cfg.arm == "right" else "l"
    gg = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(f"gripper_{side}_")
          and g not in [m.geom(n).id for n in kin.paddle_geoms]]
    ft = np.zeros(6)
    return round(min(mujoco.mj_geomDistance(m, d, a, b, 0.2, ft) for a in pg for b in gg), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    ap.add_argument("--stance", choices=["natural", "upright"], default="natural")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import roplay.rally.rally_play as rp
    from natural_ready import library_seed, natural_twin
    from roplay.rally.mount import summary as msum
    from roplay.rally.natural import CONTACT_BANDS, READY_BANDS, RobotSkeleton, features, unnaturalness
    from roplay.rally.swing import FAST_MARGIN
    from roplay.rally.swing_lib import face
    from roplay.robot.safety import position_violations

    t0 = time.time()
    mount = {"tilt": a.mount[0], "twist": a.mount[1], "offset": a.mount[2], "model": "body"}
    nat = a.stance == "natural"
    tw = natural_twin(5, 1.0, stance=nat, kin_prior=nat, standoff=0.764 if nat else None, mount=mount)
    r, prof = tw.rally, tw.kin.profile
    out = {"mount": list(a.mount), "stance": a.stance, "zones": {k: np.round(v, 3).tolist() for k, v in r.zones.items()},
           "part": msum(tw.cfg), "payload": tw.mount_info}
    if "middle" not in r.zones:
        out["ok"] = False
        out["why"] = "no zones: the rally's zone face is out of reach with this mount"
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out, default=float))
        return
    out["finger_gap_m"] = finger_gap(tw.kin)
    sk = RobotSkeleton(tw.kin, tw.table)
    rows = library_seed(tw, log=lambda *x: None)
    out["ready_solves"] = len(rows)
    if not rows:
        out["ok"] = False
        out["why"] = "no gate-cleared ready pose near READY_FACE"
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out, default=float))
        return
    U, info, q = rows[0]
    ft = features(sk.points(q))
    out["ready"] = {"U": round(U, 3), "where": info, **{k: round(ft[k], 3) for k in
                    ("wrist_dev", "wrist_bend", "upper_arm_elev", "elbow_drop", "elbow_flex", "tip_elev", "forearm_pitch")},
                    "q": q}
    # spread of the best few (the ready pick later trades U for reach)
    out["ready_U_top5"] = [round(x[0], 3) for x in rows[:5]]
    sx, y0 = float(tw.gate.shoulder_table[0]), float(r.zones["middle"][1])
    hits = []
    for (f, dy, u), (pitch, yaw) in itertools.product(CONTACT_PTS, CONTACT_FACES):
        p = np.array([sx + f, y0 + dy, u])
        ok, qc, *_ = tw.kin.solve(tw.table.to_base(p), tw.table.dir_to_base(face(pitch, yaw)), q, rounds=2, posture=q)
        if not ok or position_violations(prof, qc) or not tw.gate.pose(qc, FAST_MARGIN).ok or r.body_gap(qc) < 0.01:
            hits.append(None)
            continue
        fc = features(sk.points(qc))
        Uc, _ = unnaturalness(fc, CONTACT_BANDS)
        dq = max(abs(qc[j] - q[j]) for j in q)
        hits.append({"U": Uc, "wrist_dev": fc["wrist_dev"], "wrist_bend": fc["wrist_bend"], "elbow_drop": fc["elbow_drop"],
                     "upper_arm_elev": fc["upper_arm_elev"], "dq_max": dq})
    good = [h for h in hits if h]

    def med(k):
        return round(float(np.median([h[k] for h in good])), 3) if good else None

    out["contact"] = {"reached": round(len(good) / len(hits), 3), "n": len(hits),
                      **{k: med(k) for k in ("U", "wrist_dev", "wrist_bend", "elbow_drop", "upper_arm_elev", "dq_max")}}
    out["ok"] = True
    out["wall_s"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("payload", "part")}, default=float))


if __name__ == "__main__":
    main()
