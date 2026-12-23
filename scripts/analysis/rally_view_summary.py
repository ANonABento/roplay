"""12-13: the head stereo's view and the prediction error at contact per scorecard cell (rally_eval --head runs).

    python scripts/analysis/rally_view_summary.py out/ping_pong/scorecard/s1_B0_fov_fixed out/ping_pong/scorecard/s1_B1_head_lead

Per cell: clean returns, the share of incoming frames in both images (whole flight / last 45 cm), the last plan's
prediction error at contact (median, p90; returned / missed), the head tracker's cost and peak speed.
"""

import json
import sys
from pathlib import Path


def rows(d: Path):
    for f in sorted(d.glob("*.json")):
        s = json.loads(f.read_text()).get("summary", {})
        v, p, h = s.get("view"), s.get("contact_pred_cm"), s.get("head_track")
        if not v:
            continue
        yield (f.stem, s["return_rate"], v["incoming_in_view"], v["near_in_view"], p["median"], p["p90"],
               p["returned_median"], p["missed_median"], None if not h else h["cost_us_median"],
               None if not h else h["peak_head_vel_rad_s"], v.get("sync_err_mm_p90_head_moving"))


def main(dirs):
    print("| run | cell | returns | in view (flight) | in view (last 45 cm) | pred err cm med / p90 | returned / missed med | tracker us | head peak rad/s | sync err mm p90 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d in dirs:
        for r in rows(Path(d)):
            print(f"| {Path(d).name} | {r[0]} | {r[1] * 100:.1f} % | {r[2] * 100:.1f} % | {r[3] * 100:.1f} % | {r[4]} / {r[5]} | "
                  f"{r[6]} / {r[7]} | {r[8]} | {r[9]} | {r[10]} |")


if __name__ == "__main__":
    main(sys.argv[1:])
