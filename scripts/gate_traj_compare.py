"""Does the gate as a trajectory function (roplay.sim.gate_traj) give the stepped rehearsal's verdict on
the free-space legs? Runs the golden 12-05 looks (tests/test_rehearsal_speed.py::LOOKS) stepped (today's
rehearsal, flag off), recording at every gate check the twin's state, the commanded joints, the stage and
what's in the hand, then checks three ways:

  A  replay:   every recorded check state through the trajectory gate's check, at the stepped cadence
               -> must equal the stepped gate's report (verdict, per-stage minima, violations) exactly
               but for the physics-only touch checks (on_step's contact list), which a replay doesn't have.
  B  measured: the free-space legs only (reach, carry, retreat, home), each from its own start state, at
               the measured states, unseen space at every sample -> per free stage vs stepped.
  C  planned:  the free-space legs' COMMANDED joints (what a planner hands over), each from the leg's
               start state, held item carried rigidly -> per free stage vs stepped (differences = the
               twin's tracking lag / the item moving in the hand).
  S  split:    the whole rehearsal with the flag on (roplay.sim.split): verdict, grip, wall time vs stepped.

    .venv/bin/python scripts/gate_traj_compare.py [look ...] [--json out.json] [--no-split]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roplay.sim.split import CARRY_STAGES, FREE_STAGES  # noqa: E402

CHECKED = FREE_STAGES + CARRY_STAGES  # B / C check the carry too (S runs it both ways)


def _stage_name(activity: str, any_stage: bool) -> str:
    if activity:
        parts = activity.split(":")
        return ":".join(parts[:2]) if len(parts) >= 3 else activity
    return "home" if any_stage else "start"


def run_look(look: str, split=False):
    """rehearse_grips on a golden look with every gate check recorded. Returns (out, records, gate, meas, wall_s)."""
    import os

    from roplay.sim import gate as G
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load
    from tests.test_a1 import _snap_joints
    from tests.test_rehearsal_speed import LOOKS

    a1 = ROOT / "data" / "robot" / "a1"
    sf, item, jf, arm, probe = LOOKS[look]
    os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
    meas = load(a1 / sf)
    joints = (_snap_joints() if jf == "snap" else json.loads((a1 / jf).read_text()) if jf else dict(meas.views[0].joints))
    recs, gates, skills = [], [], []
    from roplay.embodiment.profile import load_profile

    P = load_profile("agibot_g2_omnipicker")
    drivers = [P.end_effectors[a.end_effector].joint for a in P.arms.values()]
    orig_check, orig_init, orig_sk = G.ClearanceGate.check, G.ClearanceGate.__init__, SimSkills.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        gates.append(self)
        recs.append([])

    def sk_init(self, *a, **k):
        orig_sk(self, *a, **k)
        skills.append(self)

    def check(self, clear=False):
        r = self.r
        sk = skills[-1] if skills else None
        held = self.held_fn()
        recs[gates.index(self)].append({
            "t": r.now(), "clear": clear, "activity": getattr(sk, "activity", "") or "",
            "held_fn": held, "held": (sk.held.item, sk.held.arm) if sk is not None and sk.held is not None else None,
            "lift_pending": getattr(sk, "_lift_pending", None) is not None,
            "qpos": r.d.qpos.copy(), "mocap": (r.d.mocap_pos.copy(), r.d.mocap_quat.copy()),
            "target": {**r._target, **({} if sk is None or sk.held is not None else
                                        {j: float(r.d.ctrl[r._act[j]]) for j in drivers})}, "ko": self.keepout is not None and (clear or (self.n_checks + 1) % G.KEEPOUT_EVERY == 0),
            "phase": {"grasp_seen": self.grasp_seen, "released": self.released}})
        return orig_check(self, clear)

    G.ClearanceGate.check, G.ClearanceGate.__init__, SimSkills.__init__ = check, init, sk_init
    try:
        t0 = time.perf_counter()
        out = rehearse_grips(meas, item, joints, arms=[arm], record=True, prior=False, split=split)
        wall = time.perf_counter() - t0
    finally:
        G.ClearanceGate.check, G.ClearanceGate.__init__, SimSkills.__init__ = orig_check, orig_init, orig_sk
    return out, recs[-1], gates[-1], meas, item, wall


def _fresh_gate(gate, recs, keepout_every=1):
    from roplay.sim.gate_traj import TrajectoryGate

    r0 = recs[0]
    return TrajectoryGate(gate.r.m, item=gate.body_name[gate.item_body] if gate.item_body >= 0 else None,
                          keepout=gate.keepout, start_qpos=r0["qpos"], start_mocap=r0["mocap"],
                          keepout_every=keepout_every)


def replay_all(gate, recs):
    """A: every recorded state, at the stepped cadence (unseen space where the stepped gate looked)."""
    from roplay.sim.gate_traj import _Pose

    tg = _fresh_gate(gate, recs)
    g = tg.gate
    pose = _Pose(g.r.m, g.r.d)
    cur = {"stage": "", "held": None}
    g.r, g.stage_fn, g.held_fn = pose, (lambda: cur["stage"]), (lambda: cur["held"])
    import mujoco

    for k, rc in enumerate(recs[1:]):
        pose.d.qpos[:] = rc["qpos"]
        pose.d.mocap_pos[:], pose.d.mocap_quat[:] = rc["mocap"]
        pose.t, cur["stage"], cur["held"] = rc["t"], rc["activity"], rc["held_fn"]
        gd = g.gd
        gd.qpos[:] = pose.d.qpos
        if g.gm.nmocap:
            gd.mocap_pos[:], gd.mocap_quat[:] = pose.d.mocap_pos, pose.d.mocap_quat
        mujoco.mj_kinematics(g.gm, gd)
        mujoco.mj_collision(g.gm, gd)
        g.n_checks += 1
        if gd.ncon:
            g._classify(gd.contact.geom[: gd.ncon].copy(), gd.contact.dist[: gd.ncon].copy())
        if g.keepout is not None and rc["ko"]:
            g._check_keepout()
    return g.report()


def free_legs(recs):
    """The records split into legs: [(stage, free, [records])], free as roplay.sim.split decides it."""
    legs, any_stage = [], False
    for rc in recs:
        any_stage |= bool(rc["activity"])
        name = _stage_name(rc["activity"], any_stage)
        if name.endswith(":carry"):
            free = rc["held"] is not None
        elif name == "home":
            free = name in CHECKED and rc["held"] is None and not rc["lift_pending"]
        else:
            free = name in CHECKED and rc["held"] is None
        if legs and legs[-1][0] == name and legs[-1][1] == free:
            legs[-1][2].append(rc)
        else:
            legs.append((name, free, [rc]))
    return legs


def check_free(gate, recs, planned: bool):
    """B (planned False: measured states) / C (planned True: commanded joints + the item carried rigidly)."""
    tg = _fresh_gate(gate, recs, keepout_every=1)
    per = {}
    for name, free, rs in free_legs(recs):
        if not free:
            continue
        if planned:
            samples = [(rc["t"], rc["target"], rc["activity"]) for rc in rs]
            held = rs[0]["held"]
        else:
            samples = [(rc["t"], _qdict(gate, rc["qpos"]), rc["activity"]) for rc in rs]
            held = None  # (the measured item pose is in qpos already)
        if planned:
            leg = tg.check_leg(rs[0]["qpos"], samples, held=held, mocap=rs[0]["mocap"], phase=rs[0]["phase"])
        else:
            leg = _check_states(tg, rs, rs[0]["phase"])
        p = per.setdefault(name, {"violations": [], "min_world_m": None, "min_self_m": None, "min_unseen_m": None, "n": 0})
        p["n"] += len(rs)
        p["violations"] += leg["violations"]
        for key in ("min_world_m", "min_self_m", "min_unseen_m"):
            v = leg[key].get(name)
            if v is not None and (p[key] is None or v["m"] < p[key]["m"]):
                p[key] = v
    return per


_QN = {}


def _qdict(gate, qpos):
    m = gate.r.m
    if not _QN:
        import mujoco

        for j in range(m.njnt):
            if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                _QN[m.joint(j).name] = int(m.jnt_qposadr[j])
    return {n: float(qpos[a]) for n, a in _QN.items()}


def _check_states(tg, rs, phase):
    """The measured full states (items included) through the trajectory gate, unseen space every sample."""
    samples = [(rc["t"], {}, rc["activity"]) for rc in rs]
    # full states: run sample by sample with qpos0 = that state
    out = {"violations": [], "min_world_m": {}, "min_self_m": {}, "min_unseen_m": {}}
    for k, (rc, s) in enumerate(zip(rs, samples)):
        leg = tg.check_leg(rc["qpos"], [s], held=rc["held"], carry=False, mocap=rc["mocap"],
                           phase=phase if k == 0 else None)
        out["violations"] += leg["violations"]
        for key in ("min_world_m", "min_self_m", "min_unseen_m"):
            for st, v in leg[key].items():
                if st not in out[key] or v["m"] < out[key][st]["m"]:
                    out[key][st] = v
    return out


def compare(look: str, split: bool = True) -> dict:
    out, recs, gate, meas, item, wall = run_look(look, split=False)
    rep = out["clearance"]
    res = {"look": look, "stepped": {"ok": out.get("ok"), "why": out.get("why"), "wall_s": round(wall, 2),
                                     "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"),
                                     "checks": rep["checks"], "steps": rep["steps"]}}
    # A
    a = replay_all(gate, recs)
    keys = ("min_world_m", "min_self_m", "min_unseen_m")
    touch_only = [v for v in rep["violations"] if v not in a["violations"]]
    res["A_replay"] = {"same_minima": all(a[k] == rep[k] for k in keys),
                       "minima_diff": {k: _diff(rep[k], a[k]) for k in keys if a[k] != rep[k]},
                       "same_violations": a["violations"] == rep["violations"],
                       "stepped_only_violations (physics touch checks)": touch_only,
                       "replay_only_violations": [v for v in a["violations"] if v not in rep["violations"]],
                       "same_verdict": (not a["violations"]) == rep["ok"] or bool(touch_only)}
    # B, C
    stepped_free = {}
    for name, free, rs in free_legs(recs):
        if free:
            stepped_free.setdefault(name, 0)
            stepped_free[name] += len(rs)
    for tag, planned in (("B_measured", False), ("C_planned", True)):
        per = check_free(gate, recs, planned)
        rows = {}
        for st, p in per.items():
            sv = [v for v in rep["violations"] if v["stage"] == st]
            rows[st] = {"checks": p["n"], "ok": not p["violations"], "stepped_ok": not sv,
                        "violations": [(v["pair"], v["dist_m"], v["need_m"]) for v in p["violations"]][:5],
                        "stepped_violations": [(v["pair"], v["dist_m"], v["need_m"]) for v in sv][:5]}
            for k in keys:
                s = (rep[k] or {}).get(st)
                rows[st][k] = {"stepped": s, "traj": p[k],
                               "diff_mm": None if not s or not p[k] else round((p[k]["m"] - s["m"]) * 1e3, 2)}
        res[tag] = {"free_stages": rows, "same_verdict_all": all(r["ok"] == r["stepped_ok"] for r in rows.values())}
    for mode in (("on", "carry") if split else ()):
        o2, _, g2, _, _, w2 = run_look(look, split=mode)
        res[f"S_split_{mode}"] = {"ok": o2.get("ok"), "why": o2.get("why"), "wall_s": round(w2, 2),
                          "grip": ((o2.get("pick") or {}).get("data") or {}).get("grip"),
                          "tries": [(t["grip"], t["ok"]) for t in o2.get("tries") or []],
                          "same_verdict": bool(o2.get("ok")) == bool(out.get("ok")),
                          "same_grip": res["stepped"]["grip"] == ((o2.get("pick") or {}).get("data") or {}).get("grip"),
                          "kin_steps": (o2.get("split") or {}).get("kin_steps"),
                          "phys_steps": (o2.get("split") or {}).get("phys_steps"),
                          "legs": [(x["stage"], x["samples"], x["ok"]) for x in (o2.get("split") or {}).get("legs", [])],
                          "violations": [(v["stage"], v["pair"], v["dist_m"]) for v in o2["clearance"]["violations"]]}
    return res


def _diff(a, b):
    out = {}
    for st in set(a) | set(b):
        x, y = a.get(st), b.get(st)
        if x != y:
            out[st] = {"stepped": x, "replay": y}
    return out


def main():
    from tests.test_rehearsal_speed import LOOKS

    ap = argparse.ArgumentParser()
    ap.add_argument("looks", nargs="*", default=list(LOOKS))
    ap.add_argument("--json")
    ap.add_argument("--no-split", action="store_true")
    a = ap.parse_args()
    allres = []
    for look in a.looks:
        r = compare(look, split=not a.no_split)
        allres.append(r)
        print(json.dumps(r, default=str, indent=1), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(allres, default=str, indent=1))


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
