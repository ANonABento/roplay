"""Twin before / after for the phase-based speed (docs/research/dynamic_speed.md). TWIN ONLY: nothing touches a robot.

Runs the optimistic demo-1 bench (roplay.orchestrator.three_twin, mode after, the kept 12-06 scenes) in one of:

    --speed near                  today's default (NEAR: 0.3 rad/s, 0.25 m/s link points, 0.5 rad/s^2)
    --speed operator --operator-link 0.5
                                  ROPLAY_OPERATOR_ONLY=1 with a TWIN-ONLY operator link limit (m/s; the profile file
                                  is not touched and keeps it unset: the user picks the robot's value)
    --operator-link none          the same with no link-point limit at all (the class speeds bound only by joints)

and, from every timed stream (roplay.motion.timing.TRACE: the rehearsals' streams), per speed class: the peak joint
speed the peak per-tick acceleration and the peak link-point speed (FK of every tick on the robot model, every body the
moving joints carry). A tick's class: the timing's own (the segment its path position is in).

    .venv/bin/python scripts/analysis/dynamic_speed_twin.py --speed near --tables cube_right demo_table \
        --seeds 0 1 2 3 4 --out results/dynamic_speed/near
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _patch_operator_link(link):
    """TWIN ONLY: every profile this process loads gets `link` as speed_caps.operator_link_speed_m_s (None: no
    link-point limit under the flag: a huge one)."""
    from roplay.embodiment import profile as P

    orig = P.load_profile
    lv = 1e6 if link is None else float(link)

    def load(name_or_path):
        p = orig(name_or_path)
        return p.model_copy(update={"speed_caps": p.speed_caps.model_copy(update={"operator_link_speed_m_s": lv})})

    P.load_profile = load
    import roplay.embodiment as E

    E.load_profile = load


def class_stats(trace, profile):
    """{class: {peak_joint_rad_s, peak_link_m_s, ticks, s}} over the traced streams (each tick's class: the class of
    the segment its plan position is in)."""
    import mujoco

    from roplay.robot.speed_cap import LinkSpeed
    from roplay.sim.g2_model import load_model

    m = load_model().compile()  # the robot alone (the bodies the moving joints carry are all the robot's)
    ls = LinkSpeed(m)
    qpos0 = mujoco.MjData(m).qpos.copy()
    del profile
    out = {}
    for tr in trace:
        Q, S, dt, segc = tr["Q"], tr["samples"], tr["dt"], tr["seg_classes"]
        if len(S) < 2 or not segc:
            continue
        full = np.vstack([Q[:1], S])
        v = np.abs(np.diff(full, axis=0)).max(axis=1) / dt
        lead = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(Q, axis=0)).max(axis=1))])
        prog = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(full, axis=0)).max(axis=1))])
        # each tick's class: the segment its (lead-joint) path position falls in, close enough for a stats split
        seg = np.clip(np.searchsorted(lead, prog[1:] * lead[-1] / max(prog[-1], 1e-12), side="right") - 1, 0,
                      len(segc) - 1)
        link = None
        if ls is not None:
            try:
                link = ls.path_steps(tr["names"], full, qpos0) / dt
            except Exception:  # noqa: BLE001 -- a joint the model lacks: joints only
                link = None
        tc = tr.get("tick_class")
        if tc is not None and len(tc) == len(S):  # the timing's own: the class of the segment each tick's position is in
            names_t = np.array(tc)
        else:
            names_t = np.array([segc[i] for i in seg])
        V = np.diff(np.vstack([Q[:1], Q[:1], S, S[-1:]]), axis=0) / dt  # from rest to rest
        A = np.abs(np.diff(V, axis=0)).max(axis=1) / dt
        acc = np.maximum(A[:-1], A[1:])  # per tick: the change of step into it and out of it
        for c in set(names_t.tolist()):
            k = names_t == c
            if not k.any():
                continue
            r = out.setdefault(c, {"peak_joint_rad_s": 0.0, "peak_acc_rad_s2": 0.0, "peak_link_m_s": 0.0, "ticks": 0})
            r["peak_joint_rad_s"] = max(r["peak_joint_rad_s"], float(v[k].max()))
            r["peak_acc_rad_s2"] = max(r["peak_acc_rad_s2"], float(acc[k].max()))
            if link is not None:
                r["peak_link_m_s"] = max(r["peak_link_m_s"], float(link[k].max()))
            r["ticks"] += int(k.sum())
    for r in out.values():
        r["s"] = round(r["ticks"] * 0.01, 1)
        r["peak_joint_rad_s"] = round(r["peak_joint_rad_s"], 3)
        r["peak_acc_rad_s2"] = round(r["peak_acc_rad_s2"], 3)
        r["peak_link_m_s"] = round(r["peak_link_m_s"], 3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", choices=("near", "operator"), default="near")
    ap.add_argument("--operator-link", default="0.5", help="m/s, or 'none' (TWIN ONLY)")
    ap.add_argument("--tables", nargs="+", default=["cube_right", "demo_table"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["ROPLAY_DATA"] = str(out / "data")  # (the lead estimate, if lookahead runs, writes here)
    if a.speed == "operator":
        os.environ["ROPLAY_OPERATOR_ONLY"] = "1"
        _patch_operator_link(None if a.operator_link == "none" else float(a.operator_link))
    else:
        os.environ.pop("ROPLAY_OPERATOR_ONLY", None)
    from roplay.motion import timing
    from roplay.orchestrator import three_twin

    rows = []
    for table in a.tables:
        three_twin.seed_kept(out, table, a.seeds, three_twin.KEPT_SCENES)
        for seed in a.seeds:
            timing.TRACE = []
            t0 = time.time()
            r = three_twin.run(table, seed, "after", out)
            from roplay.embodiment.profile import load_profile

            cs = class_stats(timing.TRACE, load_profile("agibot_g2_omnipicker"))
            timing.TRACE = None
            row = {"table": table, "seed": seed, "in_bin": len(r["in_bin"]), "three": r["three"],
                   "motion_total_s": r["motion_total_s"], "wall_s": round(time.time() - t0, 1),
                   "per_item_motion_s": {k: v.get("motion_s") for k, v in r["stats"].items()},
                   "safety_ok": r["safety"].get("ok"), "violations": r["safety"].get("violations"),
                   "tube_max_mrad": r["safety"].get("tube_max_mrad"), "speed_mode": r["safety"].get("speed_mode"),
                   "peak_cmd_speed_rad_s": r["speed"].get("peak_cmd_speed_rad_s"),
                   "peak_cmd_acc_rad_s2": r["speed"].get("peak_cmd_acc_rad_s2"),
                   "p99_cmd_acc_rad_s2": r["speed"].get("p99_cmd_acc_rad_s2"), "classes": cs,
                   "lookahead": r["safety"].get("lookahead")}
            rows.append(row)
            print(json.dumps(row), flush=True)
            (out / "summary.json").write_text(json.dumps(rows, indent=1))
    n3 = sum(r["three"] for r in rows)
    nb = sum(r["in_bin"] for r in rows)
    print(f"{a.speed}: {n3}/{len(rows)} three in a row, {nb}/{3 * len(rows)} in the bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
