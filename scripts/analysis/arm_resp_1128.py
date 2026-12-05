"""Offline: how the real arm followed arm_response.py (2026-11-28) vs the twin replaying the same
command stream. Per joint: sine gain + time lag at 0.25 Hz and 0.5 Hz, step rise / overshoot /
steady-state error, and a friction fit from the measured effort.

    .venv/bin/python scripts/analysis/arm_resp_1128.py -> data/robot/g2_2026-11-28/arm_resp_analysis.json
"""

import json
from pathlib import Path

import mujoco
import numpy as np

from roplay.sim.g2_model import load_model

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "data" / "robot" / "g2_2026-11-28"
BODY = json.load(open(ROOT / "data" / "robot" / "props_1128" / "can_01.json"))["joints"]
SEGS = [(0.0, 1.0, None), (1.0, 9.0, 4.0), (9.0, 13.0, 2.0), (13.0, 14.5, "step"), (14.5, 16.0, "back")]
m = load_model().compile()


def sine_fit(t, y, period):
    """y ~ a sin + b cos + c; returns amplitude, phase (rad)."""
    w = 2 * np.pi / period
    A = np.c_[np.sin(w * t), np.cos(w * t), np.ones_like(t)]
    (a, b, _), *_ = np.linalg.lstsq(A, y, rcond=None)
    return np.hypot(a, b), np.arctan2(b, a)


def metrics(t, cmd, q, qd=None, eff=None):
    q0 = cmd[0]
    out = {}
    for t0, t1, kind in SEGS:
        s = (t >= t0 + 0.3) & (t < t1) if kind in (4.0, 2.0) else (t >= t0) & (t < t1)
        if kind in (4.0, 2.0):
            ac, pc = sine_fit(t[s] - t0, cmd[s] - q0, kind)
            aq, pq = sine_fit(t[s] - t0, q[s] - q0, kind)
            lag = ((pc - pq + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi / kind)
            out[f"gain_{kind:g}s"] = float(aq / ac)
            out[f"lag_ms_{kind:g}s"] = float(lag * 1e3)
            out[f"rms_err_mrad_{kind:g}s"] = float(np.sqrt(np.mean((q[s] - cmd[s]) ** 2)) * 1e3)
        if kind == "step":
            qs, cs, ts = q[s] - q0, cmd[s] - q0, t[s] - t0
            S = cs.max()
            q_pre = np.median((q - q0)[(t > 12.6) & (t < 13.0)]) if np.any((t > 12.6) & (t < 13.0)) else 0
            r = (qs - q_pre) / (S - q_pre)
            i10 = np.argmax(r > 0.1)
            i90 = np.argmax(r > 0.9) if np.any(r > 0.9) else len(r) - 1
            out["rise_ms"] = float((ts[i90] - ts[i10]) * 1e3)
            out["overshoot_pct"] = float(max(0.0, (qs.max() - S) / S * 100))
            out["ss_err_mrad"] = float((S - np.mean(qs[ts > 1.1])) * 1e3)
    if eff is not None:  # friction: eff = c0 + k (q-q0) + b qd + Fc tanh(qd/0.01) + I*qdd, sine part
        s = (t > 1.3) & (t < 13.0)
        qdd = np.gradient(qd, t)
        A = np.c_[np.ones(s.sum()), q[s] - q0, qd[s], np.tanh(qd[s] / 0.01), qdd[s]]
        c, *_ = np.linalg.lstsq(A, eff[s], rcond=None)
        pred = A @ c
        out.update(fric_coulomb_Nm=float(abs(c[3])), fric_viscous_Nms=float(c[2]),
                   eff_fit_r2=float(1 - np.var(eff[s] - pred) / np.var(eff[s])),
                   eff_p2p_Nm=float(np.ptp(eff[s])))
    return out


def replay(side_joints, j, rows):
    """Twin replays the commanded target; returns q of that joint at the sample times."""
    d = mujoco.MjData(m)
    for n, v in BODY.items():
        try:
            d.joint(n).qpos[0] = v
        except KeyError:
            pass
    for k, n in enumerate(side_joints):
        d.joint(n).qpos[0] = rows[0, 2 + k]
    mujoco.mj_forward(m, d)
    for a in range(m.nu):
        d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    aid = m.actuator(side_joints[j]).id
    jadr = m.jnt_qposadr[m.joint(side_joints[j]).id]
    t_s, cmd_s = rows[:, 0] - rows[0, 0], rows[:, 1]
    out, k, t = [], 0, 0.0
    while k < len(t_s):
        d.ctrl[aid] = np.interp(t, t_s, cmd_s)
        mujoco.mj_step(m, d)
        t += m.opt.timestep
        while k < len(t_s) and t >= t_s[k]:
            out.append(d.qpos[jadr])
            k += 1
    return np.array(out)


if __name__ == "__main__":
    res = {}
    for side in ("right", "left"):
        z = np.load(SNAP / f"arm_resp_1128_{side}.npz")
        names = [k for k in z.files if k != "columns"]
        for j, n in enumerate(names):
            r = z[n]
            t = r[:, 0] - r[0, 0]
            real = metrics(t, r[:, 1], r[:, 2 + j], r[:, 9 + j], r[:, 16 + j])
            twin = metrics(t, r[:, 1], replay(names, j, r))
            # coupling: how much the other joints of this arm moved (mrad p2p)
            others = [np.ptp(r[:, 2 + k]) * 1e3 for k in range(7) if k != j]
            res[n] = dict(real=real, twin=twin, others_max_p2p_mrad=float(max(others)))
            print(f"{n}: lag4s real {real['lag_ms_4s']:5.0f} twin {twin['lag_ms_4s']:5.0f} ms | "
                  f"lag2s {real['lag_ms_2s']:5.0f}/{twin['lag_ms_2s']:5.0f} | gain2s {real['gain_2s']:.2f}/"
                  f"{twin['gain_2s']:.2f} | rise {real['rise_ms']:4.0f}/{twin['rise_ms']:4.0f} ms | "
                  f"ss {real['ss_err_mrad']:4.1f}/{twin['ss_err_mrad']:4.1f} mrad | Fc {real['fric_coulomb_Nm']:.2f} "
                  f"b {real['fric_viscous_Nms']:.2f} r2 {real['eff_fit_r2']:.2f}", flush=True)
    json.dump(res, open(SNAP / "arm_resp_analysis.json", "w"), indent=1)


def fit_damping(side="right"):
    """Per joint: scale the twin's arm controller damping (kv) so its sine lags match the real arm's."""
    z = np.load(SNAP / f"arm_resp_1128_{side}.npz")
    names = [k for k in z.files if k != "columns"]
    out = {}
    for j, n in enumerate(names):
        r = z[n]
        t = r[:, 0] - r[0, 0]
        real = metrics(t, r[:, 1], r[:, 2 + j])
        a = m.actuator(n).id  # kv is the position controller's D term (biasprm[2] = -kv), not a joint damper
        kv0 = -float(m.actuator_biasprm[a, 2])
        best = None
        for s in np.arange(0.3, 2.01, 0.05):
            m.actuator_biasprm[a, 2] = -kv0 * s
            tw = metrics(t, r[:, 1], replay(names, j, r))
            cost = (tw["lag_ms_4s"] - real["lag_ms_4s"]) ** 2 + (tw["lag_ms_2s"] - real["lag_ms_2s"]) ** 2
            if best is None or cost < best[0]:
                best = (cost, s, tw)
        m.actuator_biasprm[a, 2] = -kv0
        out[n] = dict(kv_now=kv0, kv_fit=round(kv0 * best[1], 1), lag4_fit=best[2]["lag_ms_4s"],
                      lag2_fit=best[2]["lag_ms_2s"], rise_fit=best[2]["rise_ms"])
        print(n, out[n], flush=True)
    return out
