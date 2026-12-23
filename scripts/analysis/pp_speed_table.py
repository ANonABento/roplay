"""pp-speed (12-18): read the twin returns runs of scripts/analysis/pp_speed_sweep.py -> per cell: returns (twin truth,
the clean rule) with its binomial SE, misses by kind, what stopped each aborted / late swing (the check, its file and
threshold, and the margin the swing had), peak joint speed / acceleration / torque against the vendor's limits, the
predicted real-arm tracking error (the measured lag model, docs/research/arm_lag_fit.json, read-only), and the paddle's
closest approach to the table and to the robot's own body (measured joints). Read-only.

    PYTHONPATH=. .venv/bin/python scripts/analysis/pp_speed_table.py ROOT [--cells ...] [--json OUT.json] [--no-geom]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = [f"idx6{k}_arm_r_joint{k}" for k in range(1, 8)]
# the maker's per-joint planning limits (profile gesture_envelope.joints; motion-control model files) and its servo
# bound (1.2 x the acceleration, mc_hal_app), the URDF effort (twin actuatorfrcrange)
VENDOR_V = np.array([3.9, 3.9, 3.6, 3.6, 4.7, 4.7, 4.7])
VENDOR_A = np.array([17.44, 17.44, 17.44, 20.0, 17.44, 17.44, 17.44])
SERVO_A = 1.2 * VENDOR_A
EFFORT = np.array([108, 108, 35, 35, 18, 18, 18], float)
LEAD_S = 0.085  # robot_play.LEAD_S: the command leads its plan by this (no feedforward on the robot)
MOVING = 0.2  # rad/s (worst joint): a swing tick for the tracking statistics

# --- the checks: which function / file / threshold says each refusal (miss kinds read from notes) ------------------
CHECKS = {
    "fast-ball rule": ("lowcap.LowCapStroke.__call__ / rally_play._one_ball_loop", "roplay/rally/lowcap.py:861",
                       "profile rally.max_safe_ball_speed_ms 6.5 m/s on SettledSpeed (rally_play.SPEED_*: >= 4 sightings, "
                       "median of 3)"),
    "in-swing table watch": ("rally_play._check_stop (TABLE_WATCH window)", "roplay/rally/rally_play.py:398",
                             "measured paddle < table_clearance 0.12 + WATCH_M 0.02 m and dropping, or > WATCH_LAG_M 0.03 m "
                             "under the plan's lowest of the last WINDOW_S 0.12 s"),
    "in-swing net watch": ("rally_play._check_stop", "roplay/rally/rally_play.py:398",
                           "net_clearance 0.15 + 0.02 m, or 0.03 m under the plan window"),
    "plan gate: table": ("swing.check_plan -> SafetyGate.pose", "roplay/rally/swing.py:536",
                         "every 5 ms of the plan: paddle >= table_clearance 0.12 + FAST_MARGIN 0.05 m over the table, "
                         ">= SWING_EDGE_M 0.11 m from its body; and the stop-from-contact pose"),
    "plan gate: net": ("swing.check_plan -> SafetyGate.pose", "roplay/rally/swing.py:536", "net_clearance 0.15 + 0.05 m"),
    "plan gate: joint limit": ("swing.check_plan -> safety.position_violations", "roplay/robot/safety.py:18",
                               "profile safe ranges (limit_margin 0.035 rad) and sum|j6|+|j7| rules"),
    "plan gate: body": ("swing.check_plan -> Rally.body_gap", "roplay/rally/swing.py:541",
                        "SWING_BODY_GAP 0.01 (self-collision: never relaxed)"),
    "person reach": ("lowcap._plan -> plan_reach", "roplay/rally/lowcap.py:797",
                     "paddle within person_reach 1.10 - REACH_MARGIN 0.05 m of the shoulder (person rule: never relaxed)"),
    "late: no time": ("lowcap._build / _candidates", "roplay/rally/lowcap.py:651",
                      "run-up over the plan limits (cap x PLAN_FRAC 0.93, acc), MIN_LEAD_S 0.12 s, plan budget 0.05 s"),
    "out of reach": ("lowcap._candidates / _options", "roplay/rally/lowcap.py:338",
                     "contact window FWD 0.15-0.62 m from the shoulder; a face / push that lands it at this cap"),
    "prediction / perception": ("lowcap._candidates / rally_play", "roplay/rally/lowcap.py:345",
                                "no bounce on our half predicted / seen"),
    "swung, missed": ("-", "-", "a stroke ran and missed (prediction, timing, arm tracking)"),
    "touched, not returned": ("-", "-", "net / long / own half (contact model, face)"),
    "robot refused (servo)": ("SimRobot.servo -> safety.step_violations / speed_cap.link_violation",
                              "roplay/robot/safety.py:38", "joint step > cap / rate; link point > link limit / rate"),
    "other": ("-", "-", ""),
}


def no_plan_kind(pn: dict) -> str:
    """Why no stroke was planned for a ball, from the planner's notes in that point (lowcap.LowCapStroke.stats deltas):
    the fast-ball rule wins outright (it refuses every plan); else the category with the most refused plan CALLS --
    option-level notes (one per option tried, up to MAX_EXACT 12 per call) are divided by 12."""
    if pn.get("ball too fast"):
        return "fast-ball rule"
    score = Counter()
    for k, v in pn.items():
        if k.startswith("re-plan") or k in ("planned", "re-planned") or "stroke" in k:
            continue
        if "run-up" in k or "no time to stage" in k or "ramp over the limits" in k:
            score["late: run-up at this cap"] += v / 12
        elif "gate:" in k:
            score["plan gate: " + ("table" if "table" in k else "net" if "net" in k else
                                   "joint limit" if "out_of_reach" in k else "body" if "refused" in k else k)] += v / 12
        elif "reach: the paddle past" in k:
            score["person reach"] += v / 12
        elif "push" in k or "no face" in k:
            score["out of reach"] += v / (12 if "exact" in k or "contact pose" in k else 1)
        elif k.startswith("no candidate"):
            score["late: seen too late" if "too soon" in k and "low" not in k else "out of reach"] += v
        elif "no bounce on our half predicted" in k:
            score["prediction / perception"] += v
    if not score:
        return "other"
    return score.most_common(1)[0][0]


def kind_of(pt: dict) -> str:
    """One miss kind per point (first match)."""
    out, notes, ab = pt.get("outcome"), pt.get("notes") or "", pt.get("abort") or "none"
    pn = pt.get("planner_notes") or {}
    if out == "aborted":
        if ab == "too_close_to_table":
            return "in-swing table watch"
        if ab == "too_close_to_net":
            return "in-swing net watch"
        if ab == "robot_refused":
            return "robot refused (servo)"
        return f"aborted: {ab}"
    if pt.get("swung"):  # a stroke was planned for this ball
        return "touched, not returned" if pt.get("touched") else "swung, missed"
    if out == "human_missed" and "no bounce" in notes and not pn:
        return "prediction / perception"
    k = no_plan_kind(pn)
    if k != "other":
        return k
    if "ball too fast" in notes:
        return "fast-ball rule"
    if "swung and missed" in notes:
        return "swung, missed"
    if "gate:" in notes:
        if "joint limit" in notes:
            return "plan gate: joint limit"
        if "net" in notes:
            return "plan gate: net"
        if "body" in notes:
            return "plan gate: body"
        return "plan gate: table"
    if "reach: the paddle past" in notes:
        return "person reach"
    if any(w in notes for w in ("not enough time", "no time to stage", "after its start", "latency", "run-up")):
        return "late: no time"
    if "no contact point in reach" in notes:
        soon = sum(v for k, v in pn.items() if "too soon" in k)
        other = sum(v for k, v in pn.items() if k.startswith("no candidate") and "too soon" not in k)
        return "late: no time" if soon >= other and soon > 0 else "out of reach"
    if "no face / push" in notes or "contact pose / push off" in notes:
        return "out of reach"
    if "no bounce on our half" in notes or "dead ball" in notes:
        return "prediction / perception"
    return "other"


# --- the measured arm's lag model (SO + dead time per joint, the 11-28 bench fits) -----------------------------------
def so_params():
    d = json.loads((ROOT / "docs" / "research" / "arm_lag_fit.json").read_text())["bench"]
    out = []
    for n in NAMES:
        s = d[n]["1128"]["so"]
        out.append((s["wn_rad_s"], s["zeta"], s["dead_ms"] / 1e3))
    return out


SO = so_params()


def so_track(t, cmd):
    """The real arm's joints for this command stream (per joint q'' = wn^2 (c(t - d) - q) - 2 zeta wn q', 1 kHz)."""
    if len(t) < 3:
        return cmd.copy()
    tt = np.arange(t[0], t[-1], 0.001)
    out = np.zeros_like(cmd)
    for j, (wn, z, dead) in enumerate(SO):
        c = np.interp(tt - dead, t, cmd[:, j])
        q, v = c[0], 0.0
        qs = np.empty_like(tt)
        for i in range(len(tt)):
            a = wn * wn * (c[i] - q) - 2 * z * wn * v
            v += a * 0.001
            q += v * 0.001
            qs[i] = q
        out[:, j] = np.interp(t, tt, qs)
    return out


def point_arm(z, eff_ok=True):
    """Peaks and tracking for one point's arrays."""
    t, cmd, meas = z["t"], z["cmd"], z["meas"]
    if len(t) < 10:
        return None
    dt = np.diff(t)
    dt[dt <= 0] = 0.01
    v = np.diff(cmd, axis=0) / dt[:, None]
    # vendor method: 5-row (50 ms) centred moving average before differencing for acceleration (a 10 ms second
    # difference of a 0.1 mrad grid is noise)
    k = 5
    cs = np.vstack([np.convolve(cmd[:, j], np.ones(k) / k, mode="same") for j in range(cmd.shape[1])]).T
    vs = np.diff(cs, axis=0) / dt[:, None]
    a = np.diff(vs, axis=0) / dt[1:, None]
    a = a[k:-k] if len(a) > 2 * k else a
    vm = np.diff(meas, axis=0) / dt[:, None]
    plan = np.vstack([np.interp(t - LEAD_S, t, cmd[:, j]) for j in range(cmd.shape[1])]).T
    moving = np.r_[False, np.abs(v).max(1) > MOVING]
    moving &= t >= t[0] + LEAD_S
    # play ticks only (READY / POINT / POST): the SETTING route glides run at the rally's vel, which the twin sets to its
    # cap -- on the robot they run at the NEAR cap (Rally.vel = control.max_joint_vel_rad_s 0.3), so not a swing number
    play = np.ones(len(t), bool)
    if "phase" in z.files and len(z["phase"]) == len(t):
        play = np.array(["SETTING" not in str(p) for p in z["phase"]])
    moving &= play
    real = so_track(t, cmd)
    vp, vmp = (v[play[1:]] if play[1:].any() else v), (vm[play[1:]] if play[1:].any() else vm)
    ap_mask = play[1:-1][k:-k] if len(a) and len(play) > 2 * k + 2 else None
    ap = a[ap_mask] if ap_mask is not None and ap_mask.any() and len(ap_mask) == len(a) else a
    out = {"v_cmd": np.abs(vp).max(0), "a_cmd_p99": np.percentile(np.abs(ap), 99, axis=0) if len(ap) else np.zeros(7),
           "a_cmd_max": np.abs(ap).max(0) if len(ap) else np.zeros(7),
           "v_meas": np.abs(vmp).max(0), "moving": int(moving.sum()), "phase_known": "phase" in z.files}
    if moving.any():
        e_real = np.abs(real - plan)[moving]
        e_twin = np.abs(meas - plan)[moving]
        out.update(err_real_max=e_real.max(0), err_real_p95=np.percentile(e_real, 95, axis=0),
                   err_twin_max=e_twin.max(0))
    if eff_ok and "eff" in z.files and len(z["eff"]):
        e = np.abs(z["eff"])
        out["tau"] = (e[play] if len(e) == len(play) and play.any() else e).max(0)
    return out


# --- geometry: the measured paddle vs the table and the robot's own body ---------------------------------------------
class Geom:
    def __init__(self, run: Path):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        import play_rally_robot as PR

        from roplay.rally.geometry import TableFrame

        tb = json.loads((run / "table.json").read_text())
        table = TableFrame(np.array(tb["R"]), np.array(tb["t"]))
        joints = json.loads((run / "joints.json").read_text())
        self.cfg, self.kin, self.gate = PR.geometry(joints, table)
        self.table = table

    def at(self, q):
        from roplay.rally.geometry import clearances, paddle_corners, table_distance
        from roplay.rally.routine import arm_body_gap

        pos, R = self.kin.fk(q)
        c = paddle_corners(pos, R, self.cfg) @ self.table.R.T + self.table.t
        tc, nc = clearances(c)
        return tc, nc, table_distance(c), arm_body_gap(self.kin, q)


def point_geom(geo: Geom, z, every: int = 3):
    t, meas, cmd = z["t"], z["meas"], z["cmd"]
    if len(t) < 3:
        return None
    v = np.r_[0.0, np.abs(np.diff(cmd, axis=0)).max(1) * 100]
    idx = [i for i in range(0, len(t), every) if v[i] > MOVING] or list(range(0, len(t), 10))
    tc = nc = td = bg = math.inf
    for i in idx:
        q = dict(zip(NAMES, meas[i]))
        a, b, c, d = geo.at(q)
        tc, nc, td, bg = min(tc, a), min(nc, b), min(td, c), min(bg, d)
    return {"table_clear": tc, "net_clear": nc, "table_dist": td, "body_gap": bg}


def abort_margin(geo: Geom, z, notes: str):
    """For a stopped swing: the paddle's measured table clearance where it stopped, the plan's own lowest clearance
    over the whole planned stroke (= what the swing would have had if the arm had followed), from the commands."""
    m = re.search(r"paddle ([0-9.]+) cm", notes or "")
    at_stop = float(m.group(1)) / 100 if m else None
    t, cmd = z["t"], z["cmd"]
    plan_min = math.inf
    for i in range(0, len(t), 2):
        tc, *_ = geo.at(dict(zip(NAMES, cmd[i])))
        plan_min = min(plan_min, tc)
    return at_stop, plan_min


def runs_of(cell_dir: Path):
    return sorted(cell_dir.glob("s*/ping_pong/*_returns"))


def cell_rows(cell_dir: Path, geom: bool = True):
    pts = []
    for run in runs_of(cell_dir):
        sj = run / "summary.json"
        if not sj.exists():
            continue
        s = json.loads(sj.read_text())
        geo = None
        if geom:
            try:
                geo = Geom(run)
            except Exception as e:  # noqa: BLE001
                print(f"  (no geometry for {run}: {e})")
        for js in sorted((run / "points").glob("p*.json")):
            p = json.loads(js.read_text())
            z = np.load(js.with_suffix(".npz"))
            tt = p.get("twin_truth")
            rec = p["receipt"]
            row = {"run": run.parent.parent.name, "point": p["point"], "outcome": rec["outcome"],
                   "abort": rec["abort_reason"], "notes": rec["notes"], "planner_notes": p.get("planner_notes") or {},
                   "correct_notes": p.get("correct_notes") or {},
                   "balls": len(tt) if tt is not None else None,
                   "returned": bool(tt and any(b["returned"] for b in tt)),
                   "touched": bool(tt and any(b["touched"] for b in tt)), "peak_ball": rec.get("peak_ball_speed_ms"),
                   "swung": bool(p.get("decisions")) or "swung and missed" in (rec["notes"] or ""),
                   "paddle_peak": max([b.get("paddle_peak") or 0.0 for b in (tt or [])] or [0.0])}
            row["kind"] = "returned" if row["returned"] else kind_of(row)
            row["arm"] = point_arm(z)
            if geo is not None:
                row["geom"] = point_geom(geo, z)
                if rec["outcome"] == "aborted" and rec["abort_reason"] in ("too_close_to_table", "too_close_to_net"):
                    row["margin"] = abort_margin(geo, z, rec["notes"])
            pts.append(row)
        if s.get("ended"):
            pts.append({"run": run.name, "ended": s["ended"]})
    return pts


def summarise(pts):
    pts_ok = [p for p in pts if "kind" in p and p["balls"]]  # a feed that brought an incoming ball (truth)
    n = len(pts_ok)
    ret = sum(p["returned"] for p in pts_ok)
    r = ret / max(1, n)
    se = math.sqrt(max(r * (1 - r), 1e-9) / max(1, n))
    kinds = Counter(p["kind"] for p in pts_ok if not p["returned"])
    arm = [p["arm"] for p in pts_ok if p.get("arm")]
    out = {"balls": n, "returned": ret, "rate": r, "se": se, "kinds": dict(kinds.most_common()),
           "ended": [p["ended"] for p in pts if "ended" in p],
           "no_incoming": sum(1 for p in pts if "kind" in p and not p["balls"])}

    def agg(key, fn=np.max):
        v = [x[key] for x in arm if key in x]
        return fn(np.array(v), axis=0) if v else None

    out["v_cmd"] = agg("v_cmd")
    out["a_cmd_p99"] = agg("a_cmd_p99")
    out["v_meas"] = agg("v_meas")
    out["tau"] = agg("tau")
    out["err_real_max"] = agg("err_real_max")
    out["err_real_p95_med"] = agg("err_real_p95", np.median)
    out["err_twin_max"] = agg("err_twin_max")
    g = [p["geom"] for p in pts_ok if p.get("geom")]
    if g:
        out["geom"] = {k: min(x[k] for x in g) for k in g[0]}
        out["geom_p05"] = {k: float(np.percentile([x[k] for x in g if np.isfinite(x[k])] or [math.inf], 5)) for k in g[0]}
    pn = Counter()
    for p in pts_ok:
        pn.update(p["planner_notes"])
    out["planner_notes"] = dict(pn.most_common(25))
    cn = Counter()
    for p in pts_ok:
        cn.update(p["correct_notes"])
    out["correct_notes"] = dict(cn.most_common(10))
    out["margins"] = [p["margin"] for p in pts_ok if p.get("margin")]
    out["abort_notes"] = [p["notes"] for p in pts_ok if p["outcome"] == "aborted"][:20]
    out["seeds"] = sorted({p["run"] for p in pts_ok})
    per_seed = defaultdict(lambda: [0, 0])
    for p in pts_ok:
        per_seed[p["run"]][0] += p["returned"]
        per_seed[p["run"]][1] += 1
    out["per_seed"] = {k: v for k, v in sorted(per_seed.items())}
    return out


MISS_COLS = (("late: run-up at this cap", "late (cap)"), ("late: seen too late", "late (seen)"),
             ("out of reach", "reach"), ("aborted", "aborted"), ("fast-ball rule", "fast-ball"),
             ("plan gate", "plan gate"), ("swung, missed", "swung-miss"), ("touched, not returned", "touched-out"),
             ("prediction / perception", "perception"))


def md_table(res) -> str:
    """One row per cell: returns +- SE, misses by kind (% of balls), arm peaks vs the vendor, tracking, clearances."""
    head = ["cell", "balls", "returns % (SE)", "seed spread"] + [h for _, h in MISS_COLS] + [
        "v max rad/s (j)", "a p99 max (j)", "tau max % effort (j)", "track err real max / p95 mrad", "twin err max",
        "table clear min m", "table dist min m", "body gap min m"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c, s in res.items():
        n = max(1, s["balls"])
        k = s["kinds"]

        def cnt(prefix):
            v = sum(x for name, x in k.items() if name.startswith(prefix) or
                    (prefix == "aborted" and (name.startswith("in-swing") or name.startswith("aborted") or "refused" in name)))
            return f"{100 * v / n:.0f}"

        ps = [v[0] / max(1, v[1]) for v in s["per_seed"].values()]
        spread = f"{100 * min(ps):.0f}-{100 * max(ps):.0f}" if ps else "-"

        def jmax(x, scale=1.0, d=1):
            if x is None:
                return "-"
            x = np.asarray(x) * scale
            j = int(np.argmax(x))
            return f"{x[j]:.{d}f} (j{j + 1})"

        tau = None if s["tau"] is None else np.asarray(s["tau"]) / EFFORT * 100
        g = s.get("geom") or {}
        er = s["err_real_max"]
        e95 = s["err_real_p95_med"]
        rows.append("| " + " | ".join([
            c, str(s["balls"]), f"{100 * s['rate']:.1f} ({100 * s['se']:.1f})", spread] +
            [cnt(p) for p, _ in MISS_COLS] + [
            jmax(s["v_cmd"], d=2), jmax(s["a_cmd_p99"], d=0), jmax(tau, d=0),
            "-" if er is None else f"{1e3 * np.max(er):.0f} / {1e3 * np.max(e95):.0f}",
            "-" if s["err_twin_max"] is None else f"{1e3 * np.max(s['err_twin_max']):.0f}",
            f"{g.get('table_clear', float('nan')):.3f}", f"{g.get('table_dist', float('nan')):.3f}",
            f"{g.get('body_gap', float('nan')):.3f}"]) + " |")
    return "\n".join(rows)


def _f(x, d=2):
    return "-" if x is None else ("[" + " ".join(f"{v:.{d}f}" for v in x) + "]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-geom", action="store_true")
    ap.add_argument("--md", action="store_true", help="also print the sweep table (markdown)")
    a = ap.parse_args()
    root = Path(a.root)
    cells = a.cells or sorted(p.name for p in root.iterdir() if p.is_dir())
    res = {}
    for c in cells:
        pts = cell_rows(root / c, geom=not a.no_geom)
        if not pts:
            continue
        s = summarise(pts)
        res[c] = s
        print(f"\n== {c}: {s['returned']}/{s['balls']} = {100 * s['rate']:.1f} % (SE {100 * s['se']:.1f}); "
              f"no incoming {s['no_incoming']}; ended {s['ended']}")
        print("   misses:", s["kinds"])
        print("   v_cmd", _f(s["v_cmd"]), " vendor", _f(VENDOR_V, 1))
        print("   a_cmd_p99", _f(s["a_cmd_p99"], 1), " servo bound", _f(SERVO_A, 1))
        print("   tau", _f(s["tau"], 1), " effort", _f(EFFORT, 0))
        print("   err_real_max mrad", _f(None if s["err_real_max"] is None else s["err_real_max"] * 1e3, 0),
              " p95 med", _f(None if s["err_real_p95_med"] is None else s["err_real_p95_med"] * 1e3, 0),
              " twin max", _f(None if s["err_twin_max"] is None else s["err_twin_max"] * 1e3, 0))
        if s.get("geom"):
            print("   geom min", {k: round(v, 3) for k, v in s["geom"].items()})
        print("   planner notes", s["planner_notes"])
        if s["margins"]:
            print("   abort margins (at stop, plan min)", s["margins"][:10])
    if a.md:
        print(md_table(res))
    if a.json:
        def conv(o):
            if isinstance(o, np.ndarray):
                return [round(float(x), 4) for x in o]
            if isinstance(o, float) and not math.isfinite(o):
                return str(o)
            return o

        Path(a.json).write_text(json.dumps(res, default=conv, indent=1))


if __name__ == "__main__":
    main()
