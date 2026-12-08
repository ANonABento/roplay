"""Grasp search before / after on recorded robot looks (docs/research/grasp_search_1208.md). TWIN ONLY.

For each look the pick-and-drop is rehearsed as the voice session does it (`RehearsedSkills.rehearse_pick`: the
session's arm, then the other arm on the same look; `rehearse_grips`, 3 tries each, pick and drop separate) with the
grasp search off ($ROPLAY_GRASP_SEARCH=0: the hand-made grip families) and on, and as the golden test does it
(tests/test_rehearsal_speed.py: one arm, the merged lift, no prior). Physics, gates and tries are unchanged.

    .venv/bin/python scripts/analysis/grasp_search_bench.py --out results/grasp_search/looks
    .venv/bin/python scripts/analysis/grasp_search_bench.py --looks can_1208_155643 --sigma 0.008 --out ...

--sigma: override the item's position spread (m) the finger fit uses (a closer look's), else the look's own.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# look -> (scene file under data/robot/a1, item, start joints file (None: the look's own view joints; "snap": the
# 11-30 snapshot pose), session arm, lift probe)
LOOKS = {
    "can_1208_155643": ("can_1208_155643/scene.yaml", "obj_8", None, "right", False),  # the red can at 69 cm (16:00)
    "can_1208_155505": ("can_1208_155505/scene.yaml", "obj_7", None, "right", False),  # the red can at 79 cm (15:55)
    "cube_1205": ("cube_1205/scene.yaml", "obj_4", None, "right", False),
    "cube_right_1641": ("cube_right_1641/scene.yaml", "obj_2", "cube_right_1641/start_joints.json", "right", False),
    "cube_left_1446": ("cube_left_1305/scene_mirror_1446.yaml", "obj_4", "cube_left_1305/start_joints.json", "left",
                       False),
    "cube_1205_snap": ("cube_1205/scene.yaml", "obj_4", "snap", "right", False),
    "cube_1205_snap_probe": ("cube_1205/scene.yaml", "obj_4", "snap", "right", True),
}


def _joints(meas, jf):
    a1 = ROOT / "data" / "robot" / "a1"
    if jf == "snap":
        from tests.test_a1 import _snap_joints

        return _snap_joints()
    return json.loads((a1 / jf).read_text()) if jf else dict(meas.views[0].joints)


def one(args):
    look, search, mode, sigma, torso = args
    if torso:  # the waist turn as a candidate dimension (ROPLAY_GRASP_LEAN) with the torso free in the rehearsal
        os.environ["ROPLAY_GRASP_LEAN"] = "1"
    os.environ["ROPLAY_GRASP_SEARCH"] = "1" if search else "0"
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "0")
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load, pose_stds

    sf, item, jf, arm, probe = LOOKS[look]
    os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
    meas = load(ROOT / "data" / "robot" / "a1" / sf)
    joints = _joints(meas, jf)
    ps = pose_stds(meas)
    if sigma is not None:
        ps = {k: float(sigma) for k in ps}
    other = "left" if arm == "right" else "right"
    runs = [[arm], [other]] if mode == "session" else [[arm]]
    rows = []
    t_all = time.perf_counter()
    for arms in runs:
        t = time.perf_counter()
        kw = dict(record=False, merge_lift=False, pose_std=ps) if mode == "session" else dict(record=True, prior=False,
                                                                                               pose_std=ps)
        out = rehearse_grips(meas, item, joints, arms=arms, torso=torso, **kw)
        rows.append({"arms": arms, "ok": bool(out.get("ok")), "why": str(out.get("why"))[:300],
                     "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"),
                     "drop": ((out.get("drop") or {}).get("data") or {}).get("spot"),
                     "tries": out.get("tries"), "wall_s": round(time.perf_counter() - t, 1),
                     "timing": out.get("timing")})
        if out.get("ok"):
            break
    return {"look": look, "search": search, "mode": mode, "sigma": sigma, "torso": torso, "ok": any(r["ok"] for r in rows),
            "wall_s": round(time.perf_counter() - t_all, 1), "runs": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--looks", nargs="+", default=list(LOOKS))
    ap.add_argument("--modes", nargs="+", default=["session", "golden"], choices=("session", "golden"))
    ap.add_argument("--search", nargs="+", default=["off", "on"], choices=("off", "on"))
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--torso", action="store_true", help="torso free + waist-turn candidates (ROPLAY_GRASP_LEAN=1)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(lk, s == "on", m, a.sigma, a.torso) for lk in a.looks for m in a.modes for s in a.search]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            last = r["runs"][-1]
            print(f"{r['look']:22s} {r['mode']:7s} search={'on ' if r['search'] else 'off'} "
                  f"{'PASS' if r['ok'] else 'FAIL'} {r['wall_s']:6.1f}s arms={[x['arms'][0] for x in r['runs']]} "
                  f"grip={last['grip']} | {last['why'][:140]}", flush=True)
            (out / "summary.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
