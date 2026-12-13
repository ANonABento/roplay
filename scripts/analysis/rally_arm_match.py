"""P1 (docs/ping_pong_mvp_plan.md): does the twin's arm answer like the real arm AT SPEED? Offline, no robot.

    PYTHONPATH=. ~/roplay_agents/.venv/bin/python scripts/analysis/rally_arm_match.py [--out results/ping_pong_p1/arm_match.json]

The 12-08 stop-test traces (data/robot/a1/stop_test_20261208_*_trace.json: right joints 1 + 4 swung together, +-0.15
rad, peaks 5/6 of caps 1.0 / 1.5 / 2.0, with and without command lookahead) give the command the robot was sent
(`cmd_*`, ~85 Hz) and the arm's measured position (`q_*`). Each trace's command is replayed in the MuJoCo twin
(both joints, the rest of the arm held at the 11-28 can_01 pose, which the stop test's start pose is close to) under
two arm models:
  default   what the rally twin uses today (SimRobot as built: no dead time, ARM_DAMPING_FIT)
  measured  g2_model.ARM_RESPONSE_MEASURED (per-joint dead time + lower D term, fitted at <= 0.35 rad/s)
and, as a fit at speed, the (dead, kv) per joint that replays the fast traces best (`--fit`).
Per trace and joint: RMS of twin - real (mrad), the lag (s) that best aligns command and position (real vs twin), and
the peak speed (real vs twin). The "held" rows (the stop's hold) are included: braking is part of the answer.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "robot" / "props_1128" / "can_01.json"


def load_trace(path: str):
    d = json.loads(Path(path).read_text())
    s = json.loads(Path(path.replace("_trace", "")).read_text())
    cols = d["columns"]
    r = np.array([[float(x) for x in row] for row in d["rows"]])
    t = r[:, 0] - r[0, 0]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])  # duplicate stamps (a late tick logged twice)
    r, t = r[keep], t[keep]
    names = d["joints"]
    cmd = np.stack([r[:, cols.index(f"cmd_{n}")] for n in names], 1)
    q = np.stack([r[:, cols.index(f"q_{n}")] for n in names], 1)
    return {"file": Path(path).name, "cap": s["speed_cap_rad_s"], "lookahead": bool(s.get("lookahead")),
            "names": names, "t": t, "cmd": cmd, "q": q}


def replay(m, base, tr, dead, kv):
    """Twin q at the trace's sample times for its command, each joint's command delayed by dead[j], D term kv[j]."""
    d = mujoco.MjData(m)
    for n, v in base.items():
        try:
            d.joint(n).qpos[0] = v
        except KeyError:
            pass
    for j, n in enumerate(tr["names"]):
        d.joint(n).qpos[0] = tr["q"][0, j]
    mujoco.mj_forward(m, d)
    for a in range(m.nu):
        d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    aids = [m.actuator(n).id for n in tr["names"]]
    jadr = [m.jnt_qposadr[m.joint(n).id] for n in tr["names"]]
    kv_save = [float(m.actuator_biasprm[a, 2]) for a in aids]
    for a, k in zip(aids, kv):
        if k is not None:
            m.actuator_biasprm[a, 2] = -k
    ts = tr["t"]
    out, k, t = [], 0, 0.0
    try:
        while k < len(ts):
            for j, a in enumerate(aids):
                d.ctrl[a] = np.interp(t - dead[j], ts, tr["cmd"][:, j])
            mujoco.mj_step(m, d)
            t += m.opt.timestep
            while k < len(ts) and t >= ts[k]:
                out.append([d.qpos[x] for x in jadr])
                k += 1
    finally:
        for a, k0 in zip(aids, kv_save):
            m.actuator_biasprm[a, 2] = k0
    return np.array(out)


def lag_s(t, c, q, max_s=0.25):
    """The shift of the command that best explains the position (s)."""
    tu = np.arange(0, t[-1], 0.002)
    cu, qu = np.interp(tu, t, c), np.interp(tu, t, q)
    best = (1e9, 0.0)
    for s in range(0, int(max_s / 0.002)):
        e = np.mean((cu[: len(cu) - s] - qu[s:]) ** 2)
        best = min(best, (e, s * 0.002))
    return best[1]


def peak_speed(t, q):
    tu = np.arange(0, t[-1], 0.01)
    qu = np.interp(tu, t, q)
    v = np.gradient(qu, 0.01)
    return float(np.percentile(np.abs(v), 99.5))


def score(tr, qt):
    res = {}
    for j, n in enumerate(tr["names"]):
        qr = tr["q"][:, j]
        res[n] = {"rms_mrad": round(float(np.sqrt(np.mean((qt[:, j] - qr) ** 2))) * 1e3, 1),
                  "max_mrad": round(float(np.max(np.abs(qt[:, j] - qr))) * 1e3, 1),
                  "lag_real_ms": round(lag_s(tr["t"], tr["cmd"][:, j], qr) * 1e3),
                  "lag_twin_ms": round(lag_s(tr["t"], tr["cmd"][:, j], qt[:, j]) * 1e3),
                  "peak_real": round(peak_speed(tr["t"], qr), 2), "peak_twin": round(peak_speed(tr["t"], qt[:, j]), 2)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="*", default=sorted(glob.glob(str(ROOT / "data/robot/a1/stop_test_20261208_*_trace.json"))))
    ap.add_argument("--fit", action="store_true", help="search (dead, kv) per joint on the traces at cap >= 1.5")
    ap.add_argument("--out")
    a = ap.parse_args()
    from roplay.sim.g2_model import ARM_RESPONSE_MEASURED, load_model

    m = load_model().compile()
    base = json.loads(BASE.read_text())["joints"]
    traces = [load_trace(p) for p in a.traces]
    models = {"default": lambda tr: ([0.0] * len(tr["names"]), [None] * len(tr["names"])),
              "measured": lambda tr: ([ARM_RESPONSE_MEASURED[n][0] for n in tr["names"]],
                                      [ARM_RESPONSE_MEASURED[n][1] for n in tr["names"]])}
    if a.fit:
        fast = [tr for tr in traces if tr["cap"] >= 1.5]
        names = fast[0]["names"]
        best = {}
        for j, n in enumerate(names):
            cands = []
            for dead in np.arange(0.0, 0.081, 0.01):
                for kv in (2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0):
                    dl = [ARM_RESPONSE_MEASURED[x][0] for x in names]
                    kl = [ARM_RESPONSE_MEASURED[x][1] for x in names]
                    dl[j], kl[j] = float(dead), kv
                    e = np.mean([np.sqrt(np.mean((replay(m, base, tr, dl, kl)[:, j] - tr["q"][:, j]) ** 2)) for tr in fast])
                    cands.append((e, float(dead), kv))
            best[n] = min(cands)
            print("fit", n, "rms %.1f mrad dead %.0f ms kv %.0f" % (best[n][0] * 1e3, best[n][1] * 1e3, best[n][2]), flush=True)
        models["fit_fast"] = lambda tr: ([best[n][1] for n in tr["names"]], [best[n][2] for n in tr["names"]])
    out = {"traces": []}
    for tr in traces:
        row = {"file": tr["file"], "cap": tr["cap"], "lookahead": tr["lookahead"]}
        for name, fn in models.items():
            dead, kv = fn(tr)
            row[name] = score(tr, replay(m, base, tr, dead, kv))
        out["traces"].append(row)
        j1, j4 = tr["names"]
        print(f"{tr['file'][10:25]} cap {tr['cap']} la {int(tr['lookahead'])}: " + " | ".join(
            f"{k} rms {row[k][j1]['rms_mrad']}/{row[k][j4]['rms_mrad']} lag {row[k][j1]['lag_twin_ms']}/{row[k][j4]['lag_twin_ms']}"
            for k in models) + f" | real lag {row['default'][j1]['lag_real_ms']}/{row['default'][j4]['lag_real_ms']} "
            f"peak real {row['default'][j1]['peak_real']}/{row['default'][j4]['peak_real']}", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
