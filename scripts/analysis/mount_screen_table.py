"""Run 6: the mount screen's table (scripts/analysis/mount_screen.py outputs) as markdown + a ranked JSON.

    python scripts/analysis/mount_screen_table.py out/ping_pong/tilt_1208/screen > docs/research/ping_pong_tilt_1208/screen.md
"""

import glob
import json
import sys
from pathlib import Path


def main():
    d = Path(sys.argv[1])
    rows = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(d / "*.json")))]
    rows.sort(key=lambda r: (r["stance"], r["mount"][2], r["mount"][1], r["mount"][0]))
    print("| stance | tilt | twist | offset (m) | buildable (finger gap mm) | payload g | zones | ready U | ready wrist_dev | ready wrist_bend | "
          "ready upper arm | ready elbow drop (m) | contact reached | contact U | contact wrist_dev | contact wrist_bend | contact elbow drop |")
    print("|" + "---|" * 17)
    for r in rows:
        t, w, o = r["mount"]
        fg = r.get("finger_gap_m")
        fgs = "-" if fg is None else f"{'y' if fg > 0.003 else '**n**'} ({fg * 1e3:.0f})"
        pay = (r.get("payload") or {}).get("mass_kg")
        if not r.get("ok"):
            print(f"| {r['stance']} | {t:g} | {w:g} | {o:g} | {fgs} | {pay * 1e3 if pay else 0:.0f} | {len(r.get('zones', {}))} | "
                  f"{r.get('why', '')} |" + " |" * 10)
            continue
        R, C = r["ready"], r["contact"]
        f = lambda x, k=1: "-" if x is None else f"{x:.{k}f}"  # noqa: E731
        print(f"| {r['stance']} | {t:g} | {w:g} | {o:g} | {fgs} | {pay * 1e3:.0f} | {len(r['zones'])} | {R['U']:.2f} | {R['wrist_dev']:.0f} | "
              f"{R['wrist_bend']:.0f} | {R['upper_arm_elev']:.0f} | {R['elbow_drop']:.2f} | {C['reached']:.2f} | {f(C['U'], 2)} | "
              f"{f(C['wrist_dev'], 0)} | {f(C['wrist_bend'], 0)} | {f(C['elbow_drop'], 2)} |")


if __name__ == "__main__":
    main()
