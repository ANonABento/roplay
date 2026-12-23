"""Run 7 (twin, read-only): where the planner's contact prediction error comes from.

Installed by `scripts/rally_eval.py --pred-log PATH`. It changes nothing the rally does; it records, per seed:

- every tracker frame: capture stamp, the noisy position the planner gets, the true ball state (p, v, w) at that
  instant (the eyes' noise, exactly);
- the true ball every ball-scene chunk (2 ms) while a ball is in play;
- every shot launch (twin time, p, v, w): a ball-only replay gives the uninterrupted flight past the paddle;
- every accepted plan / re-plan: when, the plan's contact time and predicted ball position, the face normal, and
  the predictor's own state (the spin fit's frames and fitted p0 / v0 / spin; the EKF's x / P), so the prediction
  can be re-made offline with variants (noise-free frames, no latency, the true spin, another bounce model, a later
  plan time) -- `scripts/analysis/pred_error.py`;
- every refused plan attempt (when and why: "when was the last plan made").

    log = PredLog(tw).install()      # after the planner is installed (wraps rally.planner / rally.refine)
    ... rallies ...
    log.save(path)                   # pickle
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np


class PredLog:
    def __init__(self, tw):
        self.tw = tw
        self.frames: List[tuple] = []  # (ball index, stamp, obs pos (3), true p, v, w)
        self.truth: List[tuple] = []  # (ball index, t, p, v, w)
        self.launches: List[tuple] = []  # (ball index, t, p, v, w)
        self.plans: List[Dict] = []
        self.refused: List[tuple] = []  # (ball index, now, why)

    def _k(self) -> int:
        return len(self.tw.truths) - 1

    def install(self) -> "PredLog":
        tw, r = self.tw, self.tw.rally
        tr = tw.tracker
        cap0 = tr.capture

        def capture(now):
            n0 = len(tr.pending)
            cap0(now)
            k = self._k()
            if k < 0:
                return
            p, v, w = tw.scene.ball_pos(), tw.scene.ball_vel(), tw.scene.ball_spin()
            if p[2] > -0.3:  # in play (a parked ball sits at -0.5)
                self.truth.append((k, float(now), p, v, w))
            for o in tr.pending[n0:]:
                self.frames.append((k, float(o.stamp_s), np.asarray(o.pos_table_m, float).copy(), p, v, w))

        tr.capture = capture
        launch0 = tw.scene.launch

        def launch(pos, vel, spin=None):
            launch0(pos, vel, spin)
            if np.asarray(pos, float)[2] > -0.3:  # not park_ball
                self.launches.append((len(tw.truths), float(tw.scene.now() + tw.offset), np.array(pos, float),
                                      np.array(vel, float), np.zeros(3) if spin is None else np.array(spin, float)))

        tw.scene.launch = launch
        planner0, refine0 = r.planner, getattr(r, "refine", None)

        def planner(rally, ekf, now, lim, lag, bounced=False, q0=None):
            plan, why = planner0(rally, ekf, now, lim, lag, bounced=bounced, q0=q0)
            self._event(ekf, now, plan, why, replan=False)
            return plan, why

        stats = getattr(planner0, "stats", None)

        def refused_count():
            return {k: v for k, v in (stats or {}).items() if k.startswith("re-plan refused")}

        def refine(rally, ekf, now, lim, plan, off):
            before = refused_count()
            new = refine0(rally, ekf, now, lim, plan, off)
            if new is not None:
                self._event(ekf, now, new, "", replan=True)
            else:
                after = refused_count()
                for k, v in after.items():
                    if v > before.get(k, 0):
                        self.refused.append((self._k(), float(now), k[:60]))
            return new

        r.planner = planner
        if refine0 is not None:
            r.refine = refine
        return self

    def _event(self, ekf, now, plan, why, replan):
        k = self._k()
        if plan is None:
            self.refused.append((k, float(now), str(why)[:60]))
            return
        st = {"kind": type(ekf).__name__, "t": float(ekf.t), "x": np.array(ekf.x, float), "P": np.array(ekf.P, float),
              "n_updates": int(ekf.n_updates)}
        obs = getattr(ekf, "obs", None)
        if obs is not None:
            st["obs"] = [(float(t), np.array(p, float), float(s)) for t, p, s in obs]
            f = ekf.fit
            if f is not None:
                st["fit"] = {"t0": f.t0, "p0": np.array(f.p0), "v0": np.array(f.v0), "spin": np.array(f.spin),
                             "rms": f.rms, "n": f.n}
            st["prior"] = (getattr(ekf, "prior", None), getattr(ekf, "spin_sigma", None),
                           None if getattr(ekf, "spin_mean", None) is None else np.array(ekf.spin_mean))
        self.plans.append({"ball": k, "now": float(now), "replan": replan, "t_contact": float(plan.t_contact),
                           "p": np.array(plan.p, float), "n": np.array(plan.n, float), "kind": plan.kind,
                           "t_start": float(plan.t_start), "pred": st})

    def contacts(self) -> List[Dict]:
        out = []
        for i, tr in enumerate(self.tw.truths):
            out.append({"ball": i, "kind": None if tr.shot is None else tr.shot.kind,
                        "contact_t": float(tr.contact_t) if tr.paddle_contact is not None else None,
                        "paddle_contact": None if tr.paddle_contact is None else np.array(tr.paddle_contact),
                        "blade_centre": None if getattr(tr, "blade_centre", None) is None else np.array(tr.blade_centre),
                        "paddle_speed": float(getattr(tr, "paddle_speed", 0.0)),
                        "touch_x": list(tr.touch_x)})
        return out

    def save(self, path, extra=None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tw = self.tw
        d = {"frames": self.frames, "truth": self.truth, "launches": self.launches, "plans": self.plans,
             "refused": self.refused, "contacts": self.contacts(),
             "tracker": {"latency": tw.tracker.latency, "period": tw.tracker.period, "sigma0": tw.tracker.sigma0,
                         "k": tw.tracker.k, "head": np.array(tw.tracker.head)},
             "air": None if tw.scene.air is None else tw.scene.air.__dict__.copy(),
             "ball_prm": None if getattr(tw.rally, "ball_prm", None) is None else tw.rally.ball_prm.__dict__.copy(),
             "extra": extra or {}}
        with open(path, "wb") as f:
            pickle.dump(d, f)
