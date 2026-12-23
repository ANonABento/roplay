"""The closer look on recorded robot looks (roplay/runtime/g2/closer_look.py). TWIN ONLY.

Per look: the first look is the robot's own (its scene file, the eyes' real spreads); the session's step runs as on
the robot -- `closer_look.take`: is the spread more than the grip takes? then a closer look (TwinEyes: the twin of
that look rendered from the robot's joints at that look, the head aimed at the item, closer_look.FRAMES depth frames,
the eyes' own geometry and fit), merged into the first look -- and the pick + drop are rehearsed on the scene it
returns as the voice session does (`grasp_search_bench.one`'s session mode: the session's arm, then the other arm).
"before" = the same rehearsal on the first look as it was.

    .venv/bin/python scripts/analysis/closer_look_bench.py --out results/closer_look
    .venv/bin/python scripts/analysis/closer_look_bench.py --looks can_1208_155505 --noise 0.008 --out ...

--noise: the twin's depth noise at 1 m (m) for the closer look (default: the look's twin scene's own, 2 mm; the
eyes' own note says ~5 mm on our head camera) -- how much a closer look buys depends on it.
--aim on / off: the head aimed at the item, or the same head pose (the real robot's default until
$ROPLAY_CLOSER_AIM=1). --seeds: the twin's sensor-noise draws (each its own closer look).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOOKS = {  # look -> (scene file under data/robot/a1, item, the phrase said, session arm)
    "can_1208_155643": ("can_1208_155643/scene.yaml", "obj_8", "the red can", "right"),  # 69 cm (16:00)
    "can_1208_155505": ("can_1208_155505/scene.yaml", "obj_7", "the red can", "right"),  # 79 cm (15:55)
}


def rehearse(meas, item, joints, arm, ps):
    """As the voice session rehearses (grasp_search_bench session mode): the session's arm, then the other."""
    from roplay.sim.rehearse import rehearse_grips

    other = "left" if arm == "right" else "right"
    rows = []
    for arms in ([arm], [other]):
        t = time.perf_counter()
        out = rehearse_grips(meas, item, joints, arms=arms, record=False, merge_lift=False, pose_std=ps)
        rows.append({"arms": arms, "ok": bool(out.get("ok")), "why": str(out.get("why"))[:200],
                     "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"), "tries": out.get("tries"),
                     "wall_s": round(time.perf_counter() - t, 1)})
        if out.get("ok"):
            break
    return {"ok": any(r["ok"] for r in rows), "runs": rows}


def one(args):
    look, which, out_dir, noise, aim, seed, no_pad = args
    if no_pad:  # WHAT-IF only (not the eyes as they run): the self-filter without its extra pad on the wrist camera
        import roplay.perception.eyes.self_filter as sfm

        sfm.BODY_PADS = ()
    os.environ["ROPLAY_GRASP_SEARCH"] = "1"
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "0")
    os.environ.setdefault("ROPLAY_LIFT_PROBE", "off")
    from roplay.runtime.g2 import closer_look as cl
    from roplay.runtime.g2.eyes_look import TwinEyes
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, pose_stds, to_scene

    sf, item, phrase, arm = LOOKS[look]
    src = ROOT / "data" / "robot" / "a1" / sf
    meas = load(src)
    joints = dict(meas.views[0].joints)
    row = {"look": look, "which": which, "noise": noise, "aim": aim, "seed": seed, "what_if_no_cam_pad": no_pad}
    if which == "before":
        row.update(spread_mm=round(meas.item(item).pose_std[0] * 1e3, 1), **rehearse(meas, item, joints, arm,
                                                                                    pose_stds(meas)))
        return row
    d = Path(out_dir) / look / ("aim" if aim else "still") / (f"noise{noise}" if noise else "noise_scene") / f"seed{seed}{'_nopad' if no_pad else ''}"
    (d / "first").mkdir(parents=True, exist_ok=True)
    first = d / "first" / "scene.yaml"
    shutil.copy(src, first)  # the first look's folder: the merged scene goes beside it

    def world():  # the twin of the look (its own items where the eyes put them), with the asked depth noise
        return meas

    eyes = TwinEyes(world, out=str(d / "closer"), start=joints, seed=seed)
    if noise:
        import roplay.sim.tabletop as tt

        _to_scene = tt.to_scene

        def noisy(m, seed=0, **k):
            sc = _to_scene(m, seed, **k)
            return sc.model_copy(update={"noise": sc.noise.model_copy(update={"depth_sigma_at_1m": float(noise)})})

        tt.to_scene = noisy
    model = SimRobot(scene=to_scene(meas)).m
    from roplay.embodiment.profile import load_profile

    prof = load_profile("agibot_g2_omnipicker")
    t = time.perf_counter()
    rep = cl.take(eyes, str(first), item, phrase, model, prof, arm=arm, look_s=10.0, aim_ok=aim)
    take_s = time.perf_counter() - t
    if noise:
        tt.to_scene = _to_scene  # the rehearsal's twin as always
    merged = load(rep["scene"])
    m = rep.get("merge") or {}
    row.update(need=rep.get("need"), take_why=rep.get("why"), take_s=round(take_s, 2), aim_q=rep.get("aim"),
               spread_mm=round(merged.item(item).pose_std[0] * 1e3, 1), first_mm=round(meas.item(item).pose_std[0] * 1e3, 1),
               closer_mm=None if m.get("spread_after") is None else round(m["spread_after"] * 1e3, 1),
               closer_shape=None, merged=m.get("why") == "merged", moved_mm=m.get("moved_mm"), scene=rep["scene"])
    if rep.get("closer_scene") and m.get("matched"):
        row["closer_shape"] = load(rep["closer_scene"]).item(m["matched"]).shape
    row.update(rehearse(merged, item, joints, arm, pose_stds(merged)))
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--looks", nargs="+", default=list(LOOKS))
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0], help="twin depth noise at 1 m (0: the scene's)")
    ap.add_argument("--aim", nargs="+", default=["on", "off"], choices=("on", "off"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="the twin's sensor-noise draws")
    ap.add_argument("--no-before", action="store_true")
    ap.add_argument("--what-if-no-cam-pad", action="store_true",
                    help="WHAT-IF: the eyes' self-filter without the wrist camera's extra pad (self_filter.BODY_PADS)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [] if a.no_before else [(lk, "before", str(out), None, False, 0, False) for lk in a.looks]
    jobs += [(lk, "closer", str(out), n or None, am == "on", sd, a.what_if_no_cam_pad) for lk in a.looks
             for n in a.noise for am in a.aim for sd in a.seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            last = r["runs"][-1]
            print(f"{r['look']:18s} {r['which']:6s} noise={r['noise']} aim={r['aim']} seed={r['seed']} "
                  f"spread {r.get('first_mm', r['spread_mm'])} -> closer {r.get('closer_mm')} ({r.get('closer_shape')}, "
                  f"merged {r.get('merged')}) -> planned {r['spread_mm']} mm "
                  f"{'PASS' if r['ok'] else 'FAIL'} take={r.get('take_s')}s grip={last['grip']} | {last['why'][:110]}",
                  flush=True)
            (out / "summary.json").write_text(json.dumps(rows, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
