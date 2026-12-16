"""The paddle handover's checks in the twin (roplay.rally.handover; `play_rally_robot.py take`): how well the wrist camera
estimates the paddle in the hand, how often each wrong grip is caught (and by which gate), the hold check's noise and
what slip it catches. One process, the offer pose, rendered wrist frames through the profile's lens.

    PYTHONPATH=. python scripts/analysis/take_paddle_twin.py --out /tmp/take_twin.json [--n 40]

Twin limits (say them with the numbers): the twin's paddle is the repo's boxes (a real blade is oval and its rubber's
colour must be set from a robot frame), the background is empty (red clutter is painted in, D), the gripper reading is
SleeveHand's model (the sleeve's geometry + run 8's stall offset), not the drive.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from roplay.embodiment.end_effector import ParallelGripper
from roplay.embodiment.profile import load_profile
from roplay.rally import handover as H
from roplay.rally.config import load_rally
from roplay.sim.sensors import noisy_color

MOUNT_POS_SIGMA_M, MOUNT_ROT_SIGMA_DEG = 0.001, 0.5  # the wrist camera's factory mount error (assumed)
JITTER = {"out_m": 0.001, "twist_deg": 1.0, "tilt_deg": 1.0, "flap_deg": 1.0}  # a seated grip's spread (uniform +-)
RANDOM = {"out_m": 0.005, "twist_deg": 3.0, "tilt_deg": 3.0, "flap_deg": 3.0}  # accuracy trials' true offsets (+-)
SLIPS = ({"tilt_deg": 2.0}, {"tilt_deg": 4.0}, {"tilt_deg": 6.0}, {"twist_deg": 4.0}, {"twist_deg": 8.0},
         {"flap_deg": 5.0}, {"out_m": 0.005})


def uniform(rng, spread):
    return {k: float(rng.uniform(-v, v)) for k, v in spread.items()}


def add(a, b):
    return {k: a.get(k, 0.0) + b.get(k, 0.0) for k in H.DELTA_KEYS}


def err(k, got, want):
    e = got - want
    return H._fold(e) if k == "twist_deg" else e  # the blade looks alike half a turn about the handle


def stats(x):
    x = np.abs(np.asarray(x, float))
    return {"med": round(float(np.median(x)), 4), "p90": round(float(np.percentile(x, 90)), 4), "max": round(float(x.max()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    prof, cfg = load_profile("agibot_g2_omnipicker"), load_rally()
    wr = H.WristRender(prof, cfg)
    kin = wr.kin
    ok, q, problems = H.offer_pose(kin, {n: 0.0 for n in kin.joints})
    assert ok, problems
    est = H.PoseEstimator(kin, finger_mask=wr.finger_mask(q))
    rng = np.random.default_rng(a.seed)
    out: dict = {"n": a.n, "assumed": {"mount_sigma": [MOUNT_POS_SIGMA_M, MOUNT_ROT_SIGMA_DEG], "jitter": JITTER,
                                       "random": RANDOM, "reading_sigma_m": H.SleeveHand.READING_SIGMA_M}}

    def shot(delta, mount=True, seen=True, paint=None):
        wr.set_mount_error(rng.normal(0, MOUNT_POS_SIGMA_M, 3) if mount else np.zeros(3),
                           rng.normal(0, MOUNT_ROT_SIGMA_DEG, 3) if mount else np.zeros(3))
        wr.set_paddle(delta)
        wr.show_paddle(seen)
        img = noisy_color(wr.render(q), 1.0, np.ones(3), rng)
        if paint is not None:
            img = paint(img)
        return img

    # A. accuracy
    for mount in (False, True):
        errs = {k: [] for k in H.DELTA_KEYS}
        ms = []
        for _ in range(a.n):
            true = uniform(rng, RANDOM)
            r = est.estimate(shot(true, mount))
            ms.append(r["ms"])
            for k in H.DELTA_KEYS:
                errs[k].append(np.nan if r["delta"] is None else err(k, r["delta"][k], true[k]))
        out[f"A_accuracy_mount_err_{mount}"] = {k: stats(v) for k, v in errs.items()}
        out[f"A_ms_mount_err_{mount}"] = {"p50": round(float(np.median(ms)), 1), "p90": round(float(np.percentile(ms, 90)), 1)}

    # B. detection, both gates, per case
    det = {}
    for case, (section, delta, seen) in H.TWIN_CASES.items():
        rows = []
        for i in range(max(10, a.n // 2)):
            sh = H.SleeveHand(prof, prof.arms[cfg.arm].end_effector, H.section_extra(section), seed=int(rng.integers(1 << 30)),
                              start_width=H.open_width())
            wv = H.width_verdict(*H.close_sleeve(ParallelGripper(sh, sh.tool, sh.spec)), H.TWIN_HELD_ANGLE_RAD)
            pv = H.pose_verdict(est.estimate(shot(add(delta, uniform(rng, JITTER)), True, seen)))
            rows.append((wv.ok, pv.ok, round(sh.t, 2)))
        n = len(rows)
        det[case] = {"n": n, "width_flags": sum(not r[0] for r in rows), "camera_flags": sum(not r[1] for r in rows),
                     "either_flags": sum(not (r[0] and r[1]) for r in rows), "close_s_med": float(np.median([r[2] for r in rows])),
                     "should_pass": case in H.SHOULD_PASS}
    out["B_detection"] = det

    # C. hold check: the estimate's repeat noise (same paddle, same camera, fresh noise) and the slips it catches
    rep = {k: [] for k in H.DELTA_KEYS}
    false_alarms = 0
    for _ in range(a.n):
        true = uniform(rng, JITTER)
        dpos, drot = rng.normal(0, MOUNT_POS_SIGMA_M, 3), rng.normal(0, MOUNT_ROT_SIGMA_DEG, 3)
        r = []
        for _k in range(2):
            wr.set_mount_error(dpos, drot)
            wr.set_paddle(true)
            wr.show_paddle(True)
            r.append(est.estimate(noisy_color(wr.render(q), 1.0, np.ones(3), rng)))
        for k in H.DELTA_KEYS:
            rep[k].append(err(k, r[1]["delta"][k], r[0]["delta"][k]))
        false_alarms += not H.hold_verdict(r[0], r[1]).ok
    out["C_repeat"] = {k: {"sigma": round(float(np.std(v)), 4), "3sigma": round(3 * float(np.std(v)), 4),
                           "max": round(float(np.max(np.abs(v))), 4)} for k, v in rep.items()}
    out["C_hold_false_alarms"] = f"{false_alarms}/{a.n}"
    slips = {}
    for s in SLIPS:
        caught = 0
        for _ in range(max(10, a.n // 4)):
            true = uniform(rng, JITTER)
            dpos, drot = rng.normal(0, MOUNT_POS_SIGMA_M, 3), rng.normal(0, MOUNT_ROT_SIGMA_DEG, 3)
            wr.set_mount_error(dpos, drot)
            wr.set_paddle(true)
            r0 = est.estimate(noisy_color(wr.render(q), 1.0, np.ones(3), rng))
            wr.set_paddle(add(true, s))
            r1 = est.estimate(noisy_color(wr.render(q), 1.0, np.ones(3), rng))
            caught += not H.hold_verdict(r0, r1).ok
        slips[json.dumps(s)] = f"{caught}/{max(10, a.n // 4)}"
    out["C_slip_caught"] = slips

    # D. red clutter painted in (a red shirt behind the hand): outside the region of interest, and inside it
    def painter(inside: bool):
        def p(img):
            h, w = img.shape[:2]
            roi = np.asarray(est.roi)
            big = np.kron(roi, np.ones((2, 2), bool))[:h, :w]
            ys, xs = np.nonzero(big if inside else ~big)
            k = rng.integers(len(ys))
            y0, x0 = ys[k], xs[k]
            img = img.copy()
            blob = np.zeros((h, w), bool)
            blob[max(0, y0 - 40):y0 + 40, max(0, x0 - 60):x0 + 60] = True
            if not inside:
                blob &= ~big
            img[blob] = (200, 30, 30)
            return img
        return p

    for inside in (False, True):
        errs, wrong = {k: [] for k in H.DELTA_KEYS}, 0
        for _ in range(max(10, a.n // 2)):
            true = uniform(rng, JITTER)
            r = est.estimate(shot(true, True, True, painter(inside)))
            wrong += not H.pose_verdict(r).ok
            for k in H.DELTA_KEYS:
                errs[k].append(np.nan if r["delta"] is None else err(k, r["delta"][k], true[k]))
        out[f"D_clutter_{'inside' if inside else 'outside'}_roi"] = {"seated_flagged": f"{wrong}/{max(10, a.n // 2)}",
                                                                     **{k: stats(v) for k, v in errs.items()}}
    out["wall_s"] = round(time.process_time(), 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
