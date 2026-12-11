"""Offline: fit the real G2 arm's command -> measured response per joint, from every real run on the
Mac that logged both (docs/research/arm_lag_fit.md). Nothing here touches a robot.

    .venv/bin/python scripts/analysis/arm_lag_fit.py          # -> docs/research/arm_lag_fit.json
    .venv/bin/python scripts/analysis/arm_lag_fit.py --resp <arm_response.py npz ...> --stops <stop_test.py json ...> \
        [--out file.json]                                     # any records (12-08: docs/research/arm_lookahead.md)

Sources (both kept in the main checkout / ~/roplay_data; read only):
- arm_resp_1128_{left,right}.npz (data/robot/g2_2026-11-28): every arm joint, 100 Hz command logged at 50 Hz
  with the measured q / qd / effort: hold, sine +-0.04 rad at 4 s and 2 s, a 0.03 rad step out and back.
- arm_{stop,stop_cmd,lid,end,resp_gate,resp_gate2}_1130.npz (~/roplay_data/thor_1205/roplay): right joint 7,
  the same plan at +-0.06 rad, some with console pauses / stops in the middle.
- stop_test_20261202_071945.json (data/robot/a1): 6 holds of right joints 4 + 7 at 0.12-0.25 rad/s (summary).
- the 12-04 / 12-05 pick runs with a measured block (~/roplay_data/thor_1205/roplay/a1/*.traj.json): the
  measured joints at 20 Hz next to the twin's rehearsal of the same commands at 25 Hz. The command itself
  was not logged, so these give achieved speed / acceleration and the real-minus-twin lag, not an absolute lag.

Models fitted per joint on the logged command (simulated at 1 kHz):
- FO+D: tau q' = c(t - d) - q
- SO+D: q'' = wn^2 (c(t - d) - q) - 2 zeta wn q'
Fit quality: RMS of the model's residual, and the share of the tracking error (c - q) it explains.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter, savgol_filter

MAIN = Path("/Users/bentomac/roplay")
SNAP = MAIN / "data" / "robot" / "g2_2026-11-28"
THOR = Path.home() / "roplay_data" / "thor_1205" / "roplay"
STOP_JSON = MAIN / "data" / "robot" / "a1" / "stop_test_20261202_071945.json"
OUT = Path(__file__).resolve().parents[2] / "docs" / "research" / "arm_lag_fit.json"
FILES_1130 = ["arm_stop_1130", "arm_stop_cmd_1130", "arm_lid_1130", "arm_end_1130", "arm_resp_gate_1130",
              "arm_resp_gate2_1130"]
DT = 1e-3


def sim(t, c, q0, model, p):
    """Model response at the sample times t to the command c (linear between samples)."""
    tt = np.arange(t[0], t[-1] + DT / 2, DT)
    d = p[-1]
    cc = np.interp(tt - d, t, c, left=c[0])
    u = cc - q0
    if model == "fo":  # q[k+1] = q[k] + a (c[k] - q[k])
        a = DT / max(p[0], 1e-3)
        x = lfilter([0.0, a], [1.0, a - 1.0], u)
    else:  # semi-implicit Euler of the second-order model, as a filter
        wn, z = p[0], p[1]
        h, b = (DT * wn) ** 2, 2 * z * wn * DT
        x = lfilter([0.0, h], [1.0, b - 2.0 + h, 1.0 - b], u)
    out = x + q0
    return np.interp(t, tt, out)


def fit(t, c, q, model, mask=None):
    m = np.ones_like(t, bool) if mask is None else mask
    q0 = q[0]

    def cost(p):
        if model == "fo" and not (0.005 < p[0] < 0.5 and 0 <= p[1] < 0.15):
            return 1e3
        if model == "so" and not (3 < p[0] < 80 and 0.1 < p[1] < 3 and 0 <= p[2] < 0.15):
            return 1e3
        return float(np.mean((sim(t, c, q0, model, p) - q)[m] ** 2))

    x0s = [[0.07, 0.01], [0.04, 0.03]] if model == "fo" else [[15.0, 0.7, 0.01], [25.0, 0.5, 0.03]]
    best = min((minimize(cost, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-12, "maxiter": 600})
                for x0 in x0s), key=lambda r: r.fun)
    pred = sim(t, c, q0, model, best.x)
    res = (q - pred)[m]
    trk = (c - q)[m]
    return {"params": [float(x) for x in best.x], "rms_mrad": float(np.sqrt(np.mean(res ** 2)) * 1e3),
            "track_rms_mrad": float(np.sqrt(np.mean((trk - trk.mean()) ** 2)) * 1e3),
            "explained": float(1 - np.var(res) / np.var(trk)), "pred": pred}


def describe(model, p):
    if model == "fo":
        return {"tau_ms": round(p[0] * 1e3, 1), "dead_ms": round(p[1] * 1e3, 1),
                "lag_ms_at_low_freq": round((p[0] + p[1]) * 1e3, 1)}
    wn, z, d = p
    return {"wn_rad_s": round(wn, 2), "zeta": round(z, 3), "dead_ms": round(d * 1e3, 1),
            "lag_ms_at_low_freq": round((2 * z / wn + d) * 1e3, 1)}


def deriv(t, x, win=0.12, order=2):
    dt = float(np.median(np.diff(t)))
    n = max(5, int(round(win / dt)) | 1)
    return savgol_filter(x, n, order, deriv=1, delta=dt), savgol_filter(x, n, order, deriv=2, delta=dt)


def bench_joint(t, c, q, qd):
    """One joint's bench record: both fits, speeds / accels seen, and the 0.03 rad step's detail."""
    out = {}
    for model in ("fo", "so"):
        f = fit(t, c, q, model)
        out[model] = {**describe(model, f["params"]), "rms_mrad": round(f["rms_mrad"], 2),
                      "explained": round(f["explained"], 3)}
        out[model]["_pred"] = f["pred"]
        out["track_rms_mrad"] = round(f["track_rms_mrad"], 2)
    cv = np.gradient(c, t)
    _, qdd = deriv(t, q, win=0.08)
    qdd_v = np.gradient(savgol_filter(qd, 5, 2), t)  # from the robot's own velocity reading
    out["cmd_vel_max"] = round(float(np.percentile(np.abs(cv), 99.5)), 3)
    out["meas_vel_max"] = round(float(np.max(np.abs(qd))), 3)
    out["meas_acc_p99"] = round(float(np.percentile(np.abs(qdd), 99)), 2)
    out["meas_acc_max_from_qd"] = round(float(np.max(np.abs(qdd_v))), 2)
    # rate limiting: does the measured speed fall short of the linear model's where the model is fastest?
    pv = np.gradient(out["so"]["_pred"], t)
    k = np.abs(pv) > 0.6 * np.abs(pv).max()
    out["speed_ratio_fast"] = round(float(np.median(np.abs(qd[k]) / np.abs(pv[k]))), 3) if k.any() else None
    return out


def bench_runs():
    res = {}
    for side in ("right", "left"):
        z = np.load(SNAP / f"arm_resp_1128_{side}.npz")
        names = [k for k in z.files if k != "columns"]
        for j, n in enumerate(names):
            r = z[n]
            t = r[:, 0] - r[0, 0]
            res[n] = {"1128": bench_joint(t, r[:, 1], r[:, 2 + j], r[:, 9 + j])}
    j7 = "idx67_arm_r_joint7"
    for f in FILES_1130:
        z = np.load(THOR / f"{f}.npz")
        r = z[j7]
        t = r[:, 0] - r[0, 0]
        # pauses hold the command where the arm is: keep them, they are command + response too
        res[j7][f] = bench_joint(t, r[:, 1], r[:, 2 + 6], r[:, 9 + 6])
    return res


def _seg(stages, name, t_end):
    out = []
    for k, (t0, st) in enumerate(stages):
        if st.startswith(name):
            t1 = stages[k + 1][0] if k + 1 < len(stages) else t_end
            out.append((t0, t1))
    return out


def pick_runs():
    """Real pick runs: per moving joint, achieved speed / accel, and real-minus-twin lag on the replayed
    segments (reach, carry, retreat: the real run streamed the rehearsal's own commands there)."""
    out = {}
    for f in sorted((THOR / "a1").glob("*.traj.json")):
        d = json.loads(f.read_text())
        if "real" not in d or len(d["real"]["t"]) < 100:
            continue
        R, H = d["real"], d["rehearsal"]
        tr, qr = np.array(R["t"]), np.array(R["q"], float)
        th, qh = np.array(H["t"]), np.array(H["q"], float)
        run = {"samples": len(tr), "dur_s": round(float(tr[-1]), 1), "joints": {}, "segments": []}
        for j, n in enumerate(R["names"]):
            if "gripper" in n or "arm" not in n:
                continue
            x = qr[:, j]
            if np.ptp(x) < 0.05:
                continue
            ok = np.isfinite(x)
            v, a = deriv(tr[ok], x[ok], win=0.25)
            run["joints"][n] = {"range_rad": round(float(np.ptp(x)), 3), "vel_max": round(float(np.abs(v).max()), 3),
                                "vel_p95": round(float(np.percentile(np.abs(v), 95)), 3),
                                "acc_p99": round(float(np.percentile(np.abs(a), 99)), 3),
                                "acc_max": round(float(np.abs(a).max()), 3)}
        for seg in ("pick:reach", "discard:carry", "discard:retreat"):
            sr, sh = _seg(R["stages"], seg, tr[-1]), _seg(H["stages"], seg, th[-1])
            if not sr or not sh:
                continue
            (a0, a1), (b0, b1) = sr[0], sh[0]
            dur = min(a1 - a0, b1 - b0)
            if dur < 2.0:
                continue
            g = np.arange(0, dur, 0.01)
            rec = {"seg": seg, "dur_s": round(float(dur), 1), "joints": {}}
            for j, n in enumerate(R["names"]):
                if n not in H["names"] or "arm" not in n:
                    continue
                jh = H["names"].index(n)
                xr = np.interp(a0 + g, tr, qr[:, j])
                xh = np.interp(b0 + g, th, qh[:, jh])
                if np.ptp(xh) < 0.05:
                    continue
                vr, _ = deriv(g, xr, win=0.25)
                vh, _ = deriv(g, xh, win=0.25)
                shifts = np.arange(-0.4, 0.401, 0.005)
                core = (g > 0.5) & (g < dur - 0.5)
                cost = [np.mean((np.interp(g[core] - s, g, vh) - vr[core]) ** 2) for s in shifts]
                k = int(np.argmin(cost))
                s = shifts[k]
                sh_v = np.interp(g[core] - s, g, vh)
                gain = float(np.dot(vr[core], sh_v) / max(np.dot(sh_v, sh_v), 1e-12))
                rec["joints"][n] = {"real_minus_twin_ms": round(s * 1e3, 0), "vel_gain": round(gain, 3),
                                    "vmax_real": round(float(np.abs(vr).max()), 3),
                                    "vmax_twin": round(float(np.abs(vh).max()), 3),
                                    "fit_r2": round(1 - float(cost[k]) / float(np.var(vr[core])), 3)}
            run["segments"].append(rec)
        out[f.name] = run
    return out


def stop_test():
    d = json.loads(STOP_JSON.read_text())
    rows = []
    for s in d["stops"]:
        v, lag = s["speed"], s["lag"]
        rows.append({"kind": s["kind"], "cmd_speed": round(v, 3), "lag_mrad": round(lag * 1e3, 1),
                     "lag_ms": round(lag / v * 1e3, 1), "travel_mrad": round(s["travel_mrad"], 1),
                     "settle_ms": round(s["settle_ms"], 0),
                     # travel at an even deceleration from v: a = v^2 / (2 x)
                     "decel_rad_s2_even": round(v * v / (2 * s["travel_mrad"] / 1e3), 2)})
    for f in ("arm_stop_1130", "arm_resp_gate_1130", "arm_end_1130"):
        for s in json.loads(str(np.load(THOR / f"{f}.npz")["stops"])) if "stops" in np.load(THOR / f"{f}.npz").files else []:
            v = s["speed"]
            if v < 0.02:
                continue
            rows.append({"kind": f"{s['kind']} ({f})", "cmd_speed": round(v, 3), "lag_mrad": round(s["lag"] * 1e3, 1),
                         "lag_ms": round(s["lag"] / v * 1e3, 1), "travel_mrad": round(s["travel_mrad"], 1),
                         "settle_ms": round(s["settle_ms"], 0),
                         "decel_rad_s2_even": round(v * v / (2 * s["travel_mrad"] / 1e3), 2)})
    return rows


def stop_events_1130():
    """The 11-30 holds as a time series: after the hold the command freezes where the arm was; the
    measured deceleration (from the robot's velocity reading) is the arm's braking at that speed."""
    out = []
    for f in ("arm_stop_1130", "arm_resp_gate_1130"):
        r = np.load(THOR / f"{f}.npz")["idx67_arm_r_joint7"]
        t, c, qd = r[:, 0] - r[0, 0], r[:, 1], r[:, 9 + 6]
        cv = np.gradient(c, t)
        moving = np.abs(cv) > 0.02
        for k in range(1, len(t)):
            if moving[k - 1] and not moving[k] and np.all(np.abs(cv[k:k + 10]) < 1e-3) and abs(qd[k]) > 0.03:
                w = (t >= t[k] - 0.02) & (t <= t[k] + 0.2)
                a = np.gradient(qd[w], t[w])
                out.append({"file": f, "t": round(float(t[k]), 2), "qd_at_hold": round(float(qd[k]), 3),
                            "decel_peak": round(float(np.abs(a).max()), 2),
                            "time_to_rest_ms": round(float((t[w][np.argmax(np.abs(qd[w]) < 0.01)] - t[k]) * 1e3), 0)})
    return out


def main():
    bench = bench_runs()
    picks = pick_runs()
    stops = stop_test()
    holds = stop_events_1130()
    for n in bench:
        for k in bench[n]:
            for m in ("fo", "so"):
                bench[n][k][m].pop("_pred", None)
    OUT.write_text(json.dumps({"bench": bench, "picks": picks, "stops": stops, "holds_1130": holds}, indent=1))
    print("joint                fo tau/dead ms  rms  expl |  so wn  zeta dead  rms  expl | track  vcmd  vmeas acc99 accqd  vratio")
    for n, v in bench.items():
        b = v["1128"]
        fo, so = b["fo"], b["so"]
        print(f"{n:20s} {fo['tau_ms']:5.1f}/{fo['dead_ms']:4.1f} {fo['rms_mrad']:5.2f} {fo['explained']:.3f} | "
              f"{so['wn_rad_s']:5.1f} {so['zeta']:.2f} {so['dead_ms']:4.1f} {so['rms_mrad']:5.2f} {so['explained']:.3f} | "
              f"{b['track_rms_mrad']:5.2f} {b['cmd_vel_max']:.3f} {b['meas_vel_max']:.3f} {b['meas_acc_p99']:5.2f} "
              f"{b['meas_acc_max_from_qd']:5.2f} {b['speed_ratio_fast']}")
    for k, b in bench["idx67_arm_r_joint7"].items():
        if k == "1128":
            continue
        fo, so = b["fo"], b["so"]
        print(f"  j7 {k:20s} fo {fo['tau_ms']:5.1f}/{fo['dead_ms']:4.1f} {fo['explained']:.3f} | so {so['wn_rad_s']:5.1f} "
              f"{so['zeta']:.2f} {so['dead_ms']:4.1f} {so['explained']:.3f} | vmeas {b['meas_vel_max']:.3f}")
    for f, r in picks.items():
        print(f, r["samples"], r["dur_s"])
        for n, j in r["joints"].items():
            print("   ", n, j)
        for s in r["segments"]:
            print("   seg", s["seg"], s["dur_s"], s["joints"])
    for s in stops:
        print("stop", s)
    for h in holds:
        print("hold", h)


# --- the twin: a command dead time + a lower controller D term (opt-in hardware response) -------------------
def _twin_replay(m, body, names, j, rows, d):
    """The twin replays one joint's command delayed by d (the rest of the arm holds); q at the sample times."""
    import mujoco

    dd = mujoco.MjData(m)
    for n, v in body.items():
        try:
            dd.joint(n).qpos[0] = v
        except KeyError:
            pass
    for k, n in enumerate(names):
        dd.joint(n).qpos[0] = rows[0, 2 + k]
    mujoco.mj_forward(m, dd)
    for a in range(m.nu):
        dd.ctrl[a] = dd.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    aid, jadr = m.actuator(names[j]).id, m.jnt_qposadr[m.joint(names[j]).id]
    ts, cs = rows[:, 0] - rows[0, 0], rows[:, 1]
    out, k, t = [], 0, 0.0
    while k < len(ts):
        dd.ctrl[aid] = np.interp(t - d, ts, cs)
        mujoco.mj_step(m, dd)
        t += m.opt.timestep
        while k < len(ts) and t >= ts[k]:
            out.append(dd.qpos[jadr])
            k += 1
    return np.array(out)


def twin_fit():
    """Per arm joint: the (dead time, kv) that make the twin replay the 11-28 record closest (RMS), and that
    pair checked on the held-out 11-30 joint-7 records (+-0.06 rad, up to 0.35 rad/s)."""
    from roplay.sim.g2_model import load_model

    m = load_model().compile()
    body = json.loads((MAIN / "data" / "robot" / "props_1128" / "can_01.json").read_text())["joints"]
    out = {}
    for side in ("right", "left"):
        z = np.load(SNAP / f"arm_resp_1128_{side}.npz")
        names = [k for k in z.files if k != "columns"]
        for j, n in enumerate(names):
            r = z[n]
            qr = r[:, 2 + j]
            a = m.actuator(n).id
            kv0, kp = -float(m.actuator_biasprm[a, 2]), float(m.actuator_gainprm[a, 0])

            def rms(d, rows=r, q=qr, jj=j, nn=names):
                return float(np.sqrt(np.mean((_twin_replay(m, body, nn, jj, rows, d) - q) ** 2)) * 1e3)

            now = rms(0.0)
            best = None
            seen = {}

            def try_(d, kv):
                nonlocal best
                d, kv = round(float(d), 3), round(float(kv), 1)
                if (d, kv) in seen or not (0 <= d <= 0.06 and 1.0 <= kv <= kv0 + 1e-9):
                    return
                m.actuator_biasprm[a, 2] = -kv
                seen[(d, kv)] = e = rms(d)
                if best is None or e < best[0]:
                    best = (e, d, kv)

            for d in np.arange(0.0, 0.0501, 0.01):  # coarse: 10 ms x 4 N*m*s/rad, then the best's neighbours
                for kv in np.arange(kv0, 1.0, -4.0):
                    try_(d, kv)
            for _ in range(3):
                d0, kv0_ = best[1], best[2]
                for dd in (-0.005, 0.0, 0.005):
                    for dk in (-2.0, -1.0, 0.0, 1.0, 2.0):
                        try_(d0 + dd, kv0_ + dk)
            rec = {"kp": kp, "kv_now": kv0, "rms_now_mrad": round(now, 2), "dead_ms": round(best[1] * 1e3),
                   "kv": best[2], "rms_mrad": round(best[0], 2)}
            if n == "idx67_arm_r_joint7":
                hold = {}
                for f in FILES_1130[:3]:
                    rr = np.load(THOR / f"{f}.npz")[n]
                    m.actuator_biasprm[a, 2] = -kv0
                    e0 = rms(0.0, rr, rr[:, 2 + 6])
                    m.actuator_biasprm[a, 2] = -best[2]
                    e1 = rms(best[1], rr, rr[:, 2 + 6])
                    hold[f] = {"rms_now_mrad": round(e0, 2), "rms_fit_mrad": round(e1, 2)}
                rec["holdout_1130"] = hold
            m.actuator_biasprm[a, 2] = -kv0
            out[n] = rec
            print(n, rec, flush=True)
    return out


# --- any record files (12-08 on): arm_response.py npz + stop_test.py json -------------------------------------
def _stop_sim(d, p, T=8.0):
    """The stop test's swing (stop_test.py: q0 + ease x amp x sin, ease over 1 s) through the SO+D model p:
    (t, |command - joint|, commanded speed) at 100 Hz."""
    t = np.arange(0, T, 0.01)
    c = np.minimum(1.0, t) * d["amp"] * np.sin(2 * np.pi * t / d["period"])
    q = sim(t, c, 0.0, "so", list(p))
    return t, np.abs(c - q), np.r_[0.0, np.abs(np.diff(c)) * 100]


def stop_interval(d, fits, v):
    """The lag (rad) a stop at commanded speed v can show under the per-joint models `fits` (the worst joint, as
    the Servo records it), over the swing's steady part: (lo, hi) across the swing's phases at that speed."""
    lags = None
    for p in fits:
        t, lag, sp = _stop_sim(d, p)
        lags = lag if lags is None else np.maximum(lags, lag)
    k = (t > 2.5) & (np.abs(sp - v) < 0.03 * max(v, 0.1))
    return (float(lags[k].min()), float(lags[k].max())) if k.any() else (None, None)


def fit_stops(docs, min_speed=0.2):
    """One shared SO+D model whose lag interval at each stop's speed holds the measured lag (stops at >=
    min_speed: slower ones are turnaround noise); grid search, RMS of the miss in seconds of lag."""
    import itertools

    def cost(p):
        e = []
        for d in docs:
            for s in d["stops"]:
                if s["speed"] < min_speed:
                    continue
                lo, hi = stop_interval(d, [p], s["speed"])
                if lo is None:
                    continue
                e.append(max(0.0, lo - s["lag"], s["lag"] - hi) / s["speed"])
        return float(np.sqrt(np.mean(np.square(e)))) if e else float("inf")

    grid = [(cost((wn, z, dd)), wn, z, dd) for wn, z, dd in
            itertools.product(np.arange(12.0, 50.0, 2.0), np.arange(0.4, 1.21, 0.1), np.arange(0.0, 0.08, 0.01))]
    grid.sort()
    best = [{"miss_rms_ms": round(c * 1e3, 1), "wn_rad_s": float(wn), "zeta": round(float(z), 2),
             "dead_ms": round(float(dd) * 1e3), "lag_ms_at_low_freq": round(float(dd + 2 * z / wn) * 1e3, 1)}
            for c, wn, z, dd in grid[:8]]
    return best, cost


def fit_files(resp: list, stops: list) -> dict:
    """Per joint fits of each arm_response.py record (FO+D, SO+D) and the stop tests checked against them."""
    out = {"resp": {}, "stops": [], "stop_fit": None}
    so = {}
    for f in resp:
        z = np.load(f)
        names = [k for k in z.files if k not in ("columns", "stops")]
        cols = [str(c) for c in z["columns"]]
        for n in names:
            r = z[n]
            t = r[:, 0] - r[0, 0]
            b = bench_joint(t, r[:, 1], r[:, cols.index(f"q_{n}")], r[:, cols.index(f"qd_{n}")])
            for m in ("fo", "so"):
                b[m].pop("_pred", None)
            out["resp"][f"{Path(f).name}:{n}"] = b
            so[n] = (b["so"]["wn_rad_s"], b["so"]["zeta"], b["so"]["dead_ms"] / 1e3)
    docs = [json.loads(Path(f).read_text()) for f in stops]
    for f, d in zip(stops, docs):
        fits = [so[n] for n in d["joints"] if n in so]
        for s in d["stops"]:
            v = s["speed"]
            lo, hi = stop_interval(d, fits, v) if fits else (None, None)
            out["stops"].append({"file": Path(f).name, "cap": d.get("speed_cap_rad_s"), "kind": s["kind"],
                                 "speed": round(v, 3), "lag_mrad": round(s["lag"] * 1e3, 1),
                                 "lag_ms": round(s["lag"] / v * 1e3, 1) if v > 0.05 else None,
                                 "model_lo_mrad": None if lo is None else round(lo * 1e3, 1),
                                 "model_hi_mrad": None if hi is None else round(hi * 1e3, 1),
                                 "travel_mrad": round(s["travel_mrad"], 1), "halt_ms": round(s.get("halt_ms", 0.0))})
    if docs:
        best, cost = fit_stops(docs)
        out["stop_fit"] = {"best": best, "per_joint_fits_miss_rms_ms": {n: round(cost(p) * 1e3, 1)
                                                                         for n, p in so.items()}}
    return out


def main_files(argv):
    import argparse

    ap = argparse.ArgumentParser(description="fit arm_response.py records and check stop tests against them")
    ap.add_argument("--resp", nargs="*", default=[], help="arm_response.py npz files")
    ap.add_argument("--stops", nargs="*", default=[], help="stop_test.py json files")
    ap.add_argument("--out", default=None, help="json out (default: print only)")
    a = ap.parse_args(argv)
    res = fit_files(a.resp, a.stops)
    print("joint                     fo tau/dead ms  rms  expl |  so wn  zeta dead  lag  rms  expl | track vmeas")
    for n, b in res["resp"].items():
        fo, so = b["fo"], b["so"]
        print(f"{n.split(':')[-1]:24s} {fo['tau_ms']:5.1f}/{fo['dead_ms']:4.1f} {fo['rms_mrad']:5.2f} {fo['explained']:.3f} | "
              f"{so['wn_rad_s']:5.1f} {so['zeta']:.2f} {so['dead_ms']:4.1f} {so['lag_ms_at_low_freq']:4.0f} "
              f"{so['rms_mrad']:5.2f} {so['explained']:.3f} | {b['track_rms_mrad']:5.2f} {b['meas_vel_max']:.3f}")
    for s in res["stops"]:
        rng = "" if s["model_lo_mrad"] is None else f"model {s['model_lo_mrad']:6.1f}..{s['model_hi_mrad']:6.1f}"
        print(f"stop {s['file'][-20:-5]} cap {s['cap']} {s['kind']:5s} v {s['speed']:.3f} lag {s['lag_mrad']:6.1f} mrad "
              f"({s['lag_ms']} ms)  {rng}")
    if res["stop_fit"]:
        for b in res["stop_fit"]["best"][:5]:
            print("stop fit", b)
        print("per-joint fits on the stops, miss rms ms:", res["stop_fit"]["per_joint_fits_miss_rms_ms"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("->", a.out)


if __name__ == "__main__":
    import sys

    if "--resp" in sys.argv or "--stops" in sys.argv:
        main_files(sys.argv[1:])
    elif "--twin" in sys.argv:
        res = json.loads(OUT.read_text())
        res["twin"] = twin_fit()
        OUT.write_text(json.dumps(res, indent=1))
    else:
        main()
