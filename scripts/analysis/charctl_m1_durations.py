"""Character controller M1: the planned way in / stroke / hold / way out of the session's gestures as they now play
(vendor clips as rehearsed pieces chained at run time, roplay.runtime.g2.real_gestures.RealGestures._chained; a
phase-less factory clip as before), rehearsed in the twin from the M0 start (the demo crouch, standing in for the
console's start pose, which is not saved on this machine) at each speed class, in the open scene and at the demo table.

    python scripts/analysis/charctl_m1_durations.py --out results/charctl/m1_durations.json

Each row: verdict (every piece's check_rehearsal and the chain must find nothing), the pieces' seconds, the stroke's
retime factor over the clip's own timing and which limit set it, and the M0 row of the same gesture (before).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.analysis.charctl_m0_durations import CLASSES, GESTURES, REGISTRY, _start, scene  # noqa: E402

M0_ROWS = REPO / "results/charctl/m0_durations_after.json"


def rg_for(rest):
    """The session's gesture player as M1 builds it, the vendor clips under their session names (character.yaml
    `library`; in the twin, without the robot's clearance)."""
    import types

    import yaml

    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture.clip_phases import load_config
    from roplay.factory.planner.skill import PROFILE
    from roplay.runtime.g2.real_gestures import RealGestures, library_files
    from roplay.skills.manifest import parse_manifest

    char = load_config()
    robot = types.SimpleNamespace(profile=load_profile(PROFILE), now=time.monotonic)
    rg = RealGestures(robot, types.SimpleNamespace(activity=""), REGISTRY, scene=None, char_cfg=char,
                      policy=types.SimpleNamespace(), rest_pose=lambda: dict(rest))
    for n, f in library_files(char)[0].items():
        if f.exists():
            rg._manifests[n], rg._files[n] = parse_manifest(yaml.safe_load(f.read_text()), str(f)), f
    rg._load = lambda: None
    return rg


def one(rg, name: str, klass: str, world: str, rest) -> dict:
    from roplay.runtime.g2 import gesture_player as GP

    meas = scene(world)
    t0 = time.time()
    ph = rg.phased(name)
    row = {"gesture": name, "class": klass, "scene": world, "clip": rg._manifests[name].name}
    if ph is None:
        res, plan = rg._cached(name, meas, rest, klass)
        p = rg._plan_of(name, plan, klass)
        bad = GP.check_rehearsal(res, res["_at"], p, rg.cfg)
        t = res.get("times") or {}
        row.update(verdict="pass" if not bad else res.get("verdict"), why=bad[0] if bad else None, phased=False,
                   way_in_s=t.get("lead_in_s"), stroke_s=t.get("clip_s"), hold_s=0.0, way_out_s=t.get("lead_out_s"),
                   total_s=None if p is None or bad else round(p.duration_s, 2))
    else:
        res, plan, bad = rg._chained(name, ph, meas, rest, klass)
        t = res["times"]
        moving = sum(v for v in t.values() if isinstance(v, float))
        row.update(verdict="pass" if not bad else "refused", why=bad[0] if bad else None, phased=True,
                   cut=res.get("cut"), way_in_s=t.get("way_in"), stroke_s=t.get("stroke"),
                   hold_s=f"0-{ph.hold_s:g}" if ph.hold is not None else 0.0, way_out_s=t.get("way_out"),
                   total_s=None if bad else round(moving, 2), pieces=res.get("pieces"))
    row["rehearse_wall_s"] = round(time.time() - t0, 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/charctl/m1_durations.json"))
    a = ap.parse_args()
    rest = _start()
    rg = rg_for(rest)
    before = {(r["gesture"], r["class"], r["scene"]): r for r in json.loads(M0_ROWS.read_text())["rows"]}
    rows = []
    for world in ("open", "demo"):
        for name in GESTURES:
            for klass in CLASSES:
                r = one(rg, name, klass, world, rest)
                b = before.get((name, klass, world)) or {}
                r["before"] = {k: b.get(k) for k in ("verdict", "lead_in_s", "clip_s", "lead_out_s", "total_s")}
                rows.append(r)
                print(f"{world:5s} {klass:8s} {name:10s} {r['verdict']:8s} in {r['way_in_s']} stroke {r['stroke_s']} "
                      f"hold {r['hold_s']} out {r['way_out_s']} = {r['total_s']}   (M0 {b.get('total_s')})"
                      + (f"  [{r['why'][:110]}]" if r.get("why") else ""), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "rest": "M0 start (demo crouch)",
                                       "rows": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
