"""Twin check of the payload weighing (roplay.motion.payload): known masses in the gripper -> estimate error.

    python -m roplay.sim.payload_bench                       # the default looks x masses, JSON to stdout
    python -m roplay.sim.payload_bench --masses 0.05 0.2 --looks cube_1205 --out results/payload_bench.json

Each case is a full rehearsal (the cube / can scene the robot saw, the twin at the start joints the robot
had), with the lift probe on: the grab's close hold is the reference window and the probe's hold the loaded
one, exactly as on the robot. The item's mass is set to the case's (no fail-safe spread), its friction high
(1.0) so the heavier ones stay in the hand (a slip says nothing about weighing). The twin's joint efforts
include its joint friction (g2_model.ARM_FRICTION_FIT: the fitted real-arm stiction), which is what limits
the estimate.

Noise sensitivity: the same windows again with Gaussian noise of sigma N*m added to every effort reading
(DRAWS draws each), and with a per-joint torque offset (an uncalibrated bias): the differential estimate
cancels an offset; the absolute one ("model": loaded window vs the raw twin model) does not.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A1 = ROOT / "data" / "robot" / "a1"
SNAP = ROOT / "data" / "robot" / "snap_1130" / "pose_tf.json"
# look -> (scene file, item, start joints: "snap" = the 11-30 snapshot pose, a file, or None = the look's own)
LOOKS = {"cube_1205": ("cube_1205/scene.yaml", "obj_4", "snap"),
         "cube_right_1641": ("cube_right_1641/scene.yaml", "obj_2", "cube_right_1641/start_joints.json"),
         "can_live16": ("live16/scene.yaml", "can_0", "live16/live16_alljoints.json")}
MASSES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
NOISE_NM = (0.0, 0.05, 0.1, 0.2, 0.5)
OFFSET_NM = 0.5
DRAWS = 40


def _joints(spec: Optional[str], meas) -> Dict[str, float]:
    if spec == "snap":
        j = json.loads(SNAP.read_text())["joints"]
    elif spec:
        j = json.loads((A1 / spec).read_text())
        j = j.get("joints", j)
    else:
        j = dict(meas.views[0].joints)
    return {k: float(v) for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def run_case(look: str, mass: float, friction: float = 1.0, hold_s: float = 0.0) -> Dict:
    """One rehearsal with the item at `mass`: the estimate, and the weigher (its windows) for the noise study.
    hold_s > 0: the lift probe off and the weighing's own hold at the top of the lift instead (weigh_hold_s)."""
    from roplay.motion import payload
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import load

    sf, item, js = LOOKS[look]
    meas = load(A1 / sf)
    it = next(i for i in meas.items if i.name == item)
    it.mass, it.mass_std, it.friction, it.friction_std = float(mass), None, float(friction), None
    caught: List = []
    real = payload.Weigher.estimate

    def est(self, *a, **kw):
        caught.append(self)
        return real(self, *a, **kw)

    payload.Weigher.estimate = est
    keys = ("ROPLAY_LIFT_PROBE", "ROPLAY_WEIGH", "ROPLAY_WEIGH_HOLD_S")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update({"ROPLAY_LIFT_PROBE": "off" if hold_s > 0 else "on", "ROPLAY_WEIGH": "twin",
                       "ROPLAY_WEIGH_HOLD_S": str(hold_s)})
    try:
        out = rehearse(meas, item, _joints(js, meas), arms=["right"] if "left" not in look else ["left"],
                       prior=False, merge_lift=False)
    finally:
        payload.Weigher.estimate = real
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    d = (out.get("pick") or {}).get("data") or {}
    p = d.get("payload")
    row = {"look": look, "mass_kg": mass, "pick_ok": (out.get("pick") or {}).get("status") == "done",
           "grip": d.get("grip"), "est_kg": None if p is None else p["mass_kg"],
           "std_kg": None if p is None else p["std_kg"], "chi2": None if p is None else p["chi2"],
           "how": None if p is None else p["how"], "width_check": d.get("width_check")}
    if p is not None:
        row["err_kg"] = round(p["mass_kg"] - mass, 4)
        row["z"] = round((p["mass_kg"] - mass) / p["std_kg"], 2) if p["std_kg"] else None
    return {"row": row, "weigher": caught[-1] if caught and p is not None and row["pick_ok"] else None}


def _perturbed(w, sigma: float, offset: Optional[np.ndarray], rng) -> object:
    """A copy of a weigher's samples with reading noise (and a constant per-joint offset) added."""
    import copy

    c = copy.copy(w)
    c.samples = {}
    for k, ss in w.samples.items():
        c.samples[k] = [(t, q, list(np.asarray(tau) + (offset if offset is not None else 0.0)
                                    + rng.normal(0.0, sigma, len(tau)))) for t, q, tau in ss]
    return c


def noise_study(cases: Sequence[Dict], noise: Sequence[float] = NOISE_NM, draws: int = DRAWS, seed: int = 0) -> Dict:
    """RMS error of the estimate vs effort noise (differential), and the effect of an uncalibrated offset on the
    differential vs the absolute (raw model) estimate."""
    from roplay.motion import payload

    rng = np.random.default_rng(seed)
    out: Dict = {"noise": [], "offset": {}}
    good = [c for c in cases if c["weigher"] is not None]
    for s in noise:
        errs, stds = [], []
        for c in good:
            for _ in range(draws if s > 0 else 1):
                e = payload.Weigher.estimate(_perturbed(c["weigher"], s, None, rng))
                errs.append(e.mass_kg - c["row"]["mass_kg"])
                stds.append(e.std_kg)
        out["noise"].append({"sigma_nm": s, "rms_err_kg": round(float(np.sqrt(np.mean(np.square(errs)))), 4),
                             "mean_err_kg": round(float(np.mean(errs)), 4),
                             "mean_std_kg": round(float(np.mean(stds)), 4), "n": len(errs)})
    off = np.full(7, OFFSET_NM)
    d_ref, d_abs, d_abs0 = [], [], []
    for c in good:
        w = c["weigher"]
        e1 = payload.Weigher.estimate(_perturbed(w, 0.0, off, rng))
        d_ref.append(e1.mass_kg - c["row"]["mass_kg"])
        for o, acc in ((off, d_abs), (None, d_abs0)):
            wa = _perturbed(w, 0.0, o, rng)
            wa.samples["ref"] = []  # no reference window: the loaded one against the raw twin model
            ea = payload.Weigher.estimate(wa)
            acc.append(ea.mass_kg - c["row"]["mass_kg"])
    out["offset"] = {"offset_nm": OFFSET_NM,
                     "ref_rms_err_kg": round(float(np.sqrt(np.mean(np.square(d_ref)))), 4) if d_ref else None,
                     "model_rms_err_kg_no_offset": round(float(np.sqrt(np.mean(np.square(d_abs0)))), 4) if d_abs0 else None,
                     "model_rms_err_kg_with_offset": round(float(np.sqrt(np.mean(np.square(d_abs)))), 4) if d_abs else None}
    return out


def summarize(rows: Sequence[Dict]) -> Dict:
    ok = [r for r in rows if r.get("err_kg") is not None]
    if not ok:
        return {"n": 0}
    err = np.array([r["err_kg"] for r in ok])
    z = np.array([r["z"] for r in ok if r.get("z") is not None])
    by_mass = {}
    for r in ok:
        by_mass.setdefault(r["mass_kg"], []).append(r["err_kg"])
    return {"n": len(ok), "rms_err_kg": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mean_err_kg": round(float(err.mean()), 4), "max_abs_err_kg": round(float(np.abs(err).max()), 4),
            "within_2std": round(float(np.mean(np.abs(z) <= 2.0)), 3) if len(z) else None,
            "mean_std_kg": round(float(np.mean([r["std_kg"] for r in ok])), 4),
            "by_mass": {str(m): {"n": len(v), "mean_err_kg": round(float(np.mean(v)), 4),
                                 "rms_err_kg": round(float(np.sqrt(np.mean(np.square(v)))), 4)}
                        for m, v in sorted(by_mass.items())}}


def run_rest_case(look: str, mass: float, friction: float = 1.0, pause_s: float = 0.5) -> Dict:
    """The robot's defaults today (lift probe off, no weigh hold): the pick lifts, the arm rests `pause_s` (the
    brain's turn), then grab.weigh_at_rest's quick readings (RehearsedSkills.discard's start) are the loaded window."""
    from roplay.motion.grab import weigh_at_rest
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    sf, item, js = LOOKS[look]
    meas = load(A1 / sf)
    it = next(i for i in meas.items if i.name == item)
    it.mass, it.mass_std, it.friction, it.friction_std = float(mass), None, float(friction), None
    keys = ("ROPLAY_LIFT_PROBE", "ROPLAY_WEIGH", "ROPLAY_WEIGH_HOLD_S")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update({"ROPLAY_LIFT_PROBE": "off", "ROPLAY_WEIGH": "twin", "ROPLAY_WEIGH_HOLD_S": "0"})
    got: Dict = {}
    try:
        r = SimRobot(scene=to_scene(meas), start_joints=_joints(js, meas), sensor_noise=False)
        sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
        names = [j for a in r.profile.arms.values() for j in a.joints]
        home = dict(zip(names, r.joint_positions(names), strict=True))
        real = sk.discard

        def discard(obj):
            r.advance(pause_s)
            got["rec"] = weigh_at_rest(r, obj.object_id)
            return real(obj)

        sk.discard = discard
        out = run_pick_place(r, sk, item, home, merge_lift=False)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    p = got.get("rec")
    row = {"look": look, "mass_kg": mass, "at": "rest", "pick_ok": bool((out.get("pick") or {}).get("status") == "done"),
           "est_kg": None if p is None else p["mass_kg"], "std_kg": None if p is None else p["std_kg"],
           "how": None if p is None else p["how"], "ok": None if p is None else p["ok"]}
    if p is not None and p.get("std_kg"):
        row["err_kg"] = round(p["mass_kg"] - mass, 4)
        row["z"] = round((p["mass_kg"] - mass) / p["std_kg"], 2)
    return {"row": row, "weigher": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--looks", nargs="*", default=list(LOOKS))
    ap.add_argument("--masses", nargs="*", type=float, default=list(MASSES))
    ap.add_argument("--friction", type=float, default=1.0)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--rest", action="store_true", help="probe off: weigh at rest before the drop (weigh_at_rest)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    cases = []
    for look in a.looks:
        for m in a.masses:
            c = run_rest_case(look, m, a.friction) if a.rest else run_case(look, m, a.friction)
            cases.append(c)
            print(json.dumps(c["row"]), flush=True)
    res = {"rows": [c["row"] for c in cases], "summary": summarize([c["row"] for c in cases]),
           "noise": None if a.rest else noise_study(cases, draws=a.draws)}
    print(json.dumps({k: res[k] for k in ("summary", "noise")}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
