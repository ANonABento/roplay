"""Run 6: the mount sweep / stage-3 matrix table (rally_eval JSONs from scripts/rally_tilt_matrix.sh) as markdown, plus a
compact JSON of every row.

    python scripts/analysis/tilt_table.py out/ping_pong/tilt_1208/matrix [--json docs/research/ping_pong_tilt_1208/matrix.json]
"""

import argparse
import glob
import json
import re
from pathlib import Path


def row(path):
    d = json.loads(Path(path).read_text())
    s = d["summary"]
    name = Path(path).stem
    m = re.match(r"(.+)_(gentle|dm)_c([0-9.]+)$", name)
    cfg, shots, cap = m.group(1), m.group(2), float(m.group(3))
    nat = s.get("natural") or {}
    med = nat.get("median") or {}
    rf = nat.get("ready_features") or {}
    ad = s.get("arm_dyn") or {}
    gl = s.get("grip_load") or {}
    tm = ad.get("tau_motor_frac_urdf") or []
    why = s.get("why_not_returned") or {}
    return {
        "config": cfg, "shots": shots, "cap": cap, "returns": s["return_rate"], "worst_seed": min(s["per_seed"].values()),
        "faults": len(s["faults"]), "aborts": sum(s["aborts"].values()), "min_table_clear": s["min_table_clear_m"],
        "reach_margin_m": ad.get("reach_margin_m"), "ready_U": nat.get("ready_U"), "ready_wrist_dev": rf.get("wrist_dev"),
        "ready_wrist_bend": rf.get("wrist_bend"), "ready_upper_arm": rf.get("upper_arm_elev"), "ready_elbow_drop": rf.get("elbow_drop"),
        "contact_U": med.get("contact_U"), "c_wrist_dev": med.get("c_wrist_dev"), "c_wrist_bend": med.get("c_wrist_bend"),
        "c_upper_arm": med.get("c_upper_arm_elev"), "c_elbow_drop": med.get("c_elbow_drop"), "stroke_U": med.get("stroke_U"),
        "backswing": med.get("backswing"), "follow": med.get("follow"), "chain_order": med.get("chain_order"),
        "j4_torque_frac": tm[3] if len(tm) > 3 else None, "tau_max_frac": max(tm) if tm else None,
        "lag_max_mrad": ad.get("lag_max_mrad"),
        "grip_tau_y_max": (gl.get("inertial_tau_max_tool_Nm") or [None, None])[1],
        "grip_tau_p99": gl.get("inertial_tau_p99_tool_Nm"),
        "hit_peak_y_med": (gl.get("hit_peak_torque_med_tool_Nm") or [None, None])[1],
        "hit_peak_y_max": (gl.get("hit_peak_torque_max_tool_Nm") or [None, None])[1],
        "hit_L_y_max": (gl.get("hit_ang_impulse_max_tool_Nms") or [None, None])[1],
        "payload_kg": gl.get("payload_kg"),
        "why": why, "split": s.get("split_step"), "touched": s.get("touched"),
        "no_time": s.get("planner_stats", {}).get("run-up: not enough time at this cap"),
    }


def f(x, k=2):
    return "-" if x is None else (f"{x:.{k}f}" if isinstance(x, float) else str(x))


def _rng(vals, k=2, pct=False):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    lo, hi = min(vals), max(vals)
    fmt = (lambda v: f"{v * 100:.{k}f}") if pct else (lambda v: f"{v:.{k}f}")
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}-{fmt(hi)}"


def compact(rows, configs):
    """Per config: gentle / DeepMind returns at 1.0 and 2.0, the mean of the four, ready / contact U, contact wrist
    deviation / bend, contact upper arm, worst motor torque share, person-rule margin (worst), min table clearance."""
    print("| config | cap 1.0 | cap 2.0 | mean | ready U | contact U | contact wrist dev / bend (deg) | contact upper arm (deg) | "
          "worst motor torque (URDF share) | person-rule margin, worst (m) | min table clearance (m) | aborts |")
    print("|" + "---|" * 12)
    for c in configs:
        R = {(r["cap"], r["shots"]): r for r in rows if r["config"] == c}
        if not R:
            continue
        cell = lambda cap: " / ".join("-" if (cap, s) not in R else f"{R[(cap, s)]['returns'] * 100:.1f}" for s in ("gentle", "dm")) + "%"  # noqa: E731
        rs = list(R.values())
        mean = f"{sum(r['returns'] for r in rs) / len(rs) * 100:.1f}%" + ("" if len(rs) == 4 else f" ({len(rs)} of 4)")
        rm = [r["reach_margin_m"] for r in rs if r["reach_margin_m"] is not None]
        print(f"| {c} | {cell(1.0)} | {cell(2.0)} | {mean} | {_rng([r['ready_U'] for r in rs])} | {_rng([r['contact_U'] for r in rs])} | "
              f"{_rng([r['c_wrist_dev'] for r in rs], 0)} / {_rng([r['c_wrist_bend'] for r in rs], 0)} | {_rng([r['c_upper_arm'] for r in rs], 0)} | "
              f"{_rng([r['tau_max_frac'] for r in rs])} | {min(rm):+.3f} | {min(r['min_table_clear'] for r in rs):.3f} | "
              f"{sum(r['aborts'] for r in rs)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="configs to include (default all)")
    ap.add_argument("--compact", nargs="*", default=None, help="one row per config (these, in order): the report's table")
    a = ap.parse_args()
    rows = [row(p) for p in sorted(glob.glob(str(Path(a.dir) / "*.json")))]
    if a.compact is not None:
        compact(rows, a.compact)
        return
    if a.only:
        rows = [r for r in rows if r["config"] in a.only]
    rows.sort(key=lambda r: (r["cap"], r["shots"], r["config"]))
    print("| config | shots | cap | returns | worst seed | faults | aborts | min table clear (m) | person-rule margin (m) | ready U | "
          "ready wrist dev / bend (deg) | ready upper arm (deg) | ready elbow drop (m) | contact U | contact wrist dev / bend | "
          "contact elbow drop (m) | stroke U | backswing / follow (m) | worst motor torque (share) | lag max (mrad) | "
          "grip: inertial tau_y max (N*m) | grip: hit peak tau_y median / max (N*m, 1 ms) | why not returned (top 3) |")
    print("|" + "---|" * 23)
    for r in rows:
        why = ", ".join(f"{k} {v}" for k, v in list(r["why"].items())[:3])
        print(f"| {r['config']} | {r['shots']} | {r['cap']:.1f} | **{r['returns'] * 100:.1f}%** | {r['worst_seed'] * 100:.0f}% | {r['faults']} | "
              f"{r['aborts']} | {f(r['min_table_clear'], 3)} | {f(r['reach_margin_m'], 3)} | {f(r['ready_U'])} | "
              f"{f(r['ready_wrist_dev'], 0)} / {f(r['ready_wrist_bend'], 0)} | {f(r['ready_upper_arm'], 0)} | {f(r['ready_elbow_drop'])} | "
              f"{f(r['contact_U'])} | {f(r['c_wrist_dev'], 0)} / {f(r['c_wrist_bend'], 0)} | {f(r['c_elbow_drop'])} | {f(r['stroke_U'])} | "
              f"{f(r['backswing'])} / {f(r['follow'])} | {f(r['tau_max_frac'])} | {f(r['lag_max_mrad'], 0)} | {f(r['grip_tau_y_max'])} | "
              f"{f(r['hit_peak_y_med'])} / {f(r['hit_peak_y_max'])} | {why} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
