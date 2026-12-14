"""Run 7 stage 3: the grip comparison from rally_run7_matrix.sh outputs with --grip-load / --grip-slip.

    python scripts/analysis/grip7_table.py DIR
Per run: payload, the inertial torque about each tool axis (max / p99), the hit peak torque (1 ms contact,
assumed), and with --grip-slip the paddle's turn in the grip: the worst seed's total, whether it passed LOST_DEG
(and after how many hits), and the largest single-hit slip per grip axis."""
import glob
import json
import sys
from pathlib import Path

print("| run | grip | payload (g) | inertial tau max x/y/z (N*m) | p99 x/y/z | hit peak max x/y/z | turn at the end, worst seed (deg) | lost (seeds; first after hits) | largest hit slip per axis (deg) | max excursion per axis (deg) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for p in sorted(glob.glob(str(Path(sys.argv[1]) / "*.json"))):
    s = json.loads(Path(p).read_text())["summary"]
    g = s.get("grip_load")
    if not g:
        continue
    f = lambda v: "/".join(f"{x:.2f}" for x in v)  # noqa: E731
    sl = [x for x in g.get("slip_per_seed") or [] if x]
    grip = (s.get("mount") or {}).get("grip") if isinstance(s.get("mount"), dict) else None
    if sl:
        grip = sl[0]["grip"]
        turn = max(x["total_turn_deg"] for x in sl)
        lost = [x["lost"] for x in sl if x.get("lost")]
        lost_s = f"{len(lost)}/{len(sl)}" + (f"; {min(x['hits'] for x in lost)}" if lost else "")
        axes = list(sl[0]["axes"])
        hit = " / ".join(f"{k} {max(x['per_hit_abs_max_deg'].get(k, 0) for x in sl):.2f}" for k in axes)
        exc = " / ".join(f"{k} {max(x['axes'][k]['max_deg'] for x in sl):.1f}" for k in axes)
        row = f"{turn:.1f} | {lost_s} | {hit} | {exc}"
    else:
        row = "- | - | - | -"
    print(f"| {Path(p).stem} | {grip or 'handle'} | {1000 * g['payload_kg']:.0f} | {f(g['inertial_tau_max_tool_Nm'])} | "
          f"{f(g['inertial_tau_p99_tool_Nm'])} | {f(g['hit_peak_torque_max_tool_Nm'])} | {row} |")
