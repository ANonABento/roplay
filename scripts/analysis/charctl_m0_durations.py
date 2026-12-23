"""Character controller M0: the planned way in / clip / way out of the talk session's gestures, rehearsed in the twin
exactly as a session's `act` rehearses them (roplay.runtime.g2.real_gestures.RealGestures.rehearse_in_twin ->
roplay.factory.bench.run.run_gesture), at each speed class a session uses (gesture_player.class_for_mode: operator ->
envelope, near -> near), from the demo crouch at the scenario's measured table (session_live.SocialLive's scene).

    python scripts/analysis/charctl_m0_durations.py --out results/charctl/m0_durations_after.json [--workers 6]
    python scripts/analysis/charctl_m0_durations.py --rest   # also: `rest` from a wave stopped half-way

Each row: verdict (the player's own check_rehearsal must find nothing), lead_in_s / clip_s / lead_out_s, total s.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

GESTURES = ("nod", "wave", "thinking", "bow", "shake_head")
CLASSES = ("envelope", "near")
REGISTRY = Path(os.path.expanduser("~/roplay_data/gestures/registry_modular_core_envelope"))  # session.yaml gestures.registry
SCENE = REPO / "data/robot/a4/demo_table.yaml"  # session_live.SocialLive.open scene_path default
STOP_SHARE = 0.5  # `rest` is rehearsed from the wave's plan cut at this share of its ticks (a stop mid-gesture)


def _manifest(name: str):
    import yaml

    from roplay.skills.manifest import parse_manifest

    p = REGISTRY / f"{name}.yaml"
    return parse_manifest(yaml.safe_load(p.read_text()), str(p))


def _start():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import worlds as W
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    return {**W.neutral_pose(), **(W.start_joints(W.REFERENCE, P) or {})}


def scene(world: str):
    """The scene a row is rehearsed in: `demo` (the session's measured table, items on it) or a gesture world
    (roplay.factory.gesture.worlds.WORLDS: `open` = nothing within reach)."""
    from roplay.factory.gesture import worlds as W
    from roplay.sim.tabletop import load

    return load(str(SCENE)) if world == "demo" else W.table_meas(world, 0)


def one(name: str, klass: str, world: str, joints=None) -> dict:
    from roplay.runtime.g2 import gesture_player as GP
    from roplay.runtime.g2.real_gestures import RealGestures

    meas = scene(world)
    joints = joints or _start()
    t0 = time.time()
    res, plan = RealGestures.rehearse_in_twin(_manifest(name), meas, joints, klass)
    res["_at"] = time.time()
    p = GP.Plan.of(plan) if plan else None
    bad = GP.check_rehearsal(res, res["_at"], p, GP.load_config())
    t = res.get("times") or {}
    return {"gesture": name, "class": klass, "scene": world, "verdict": res.get("verdict"), "player_check": bad or "ok",
            "scale": res.get("scale"), "form": res.get("form"), "lead_in_s": t.get("lead_in_s"), "clip_s": t.get("clip_s"),
            "lead_out_s": t.get("lead_out_s"), "total_s": None if p is None else round(p.duration_s, 2),
            "ways": res.get("ways"), "rehearse_wall_s": round(time.time() - t0, 1), "_plan": plan}


def rest_from_stop(klass: str, world: str) -> dict:
    """`rest` rehearsed from the joints a wave held at when stopped half-way (its plan's row at STOP_SHARE)."""
    from roplay.factory.gesture.skill import rest_manifest
    from roplay.runtime.g2.real_gestures import RealGestures

    start = _start()
    wave = one("wave", klass, world)
    plan = wave["_plan"]
    k = int(STOP_SHARE * (len(plan["q"]) - 1))
    stopped = {**start, **dict(zip(plan["names"], plan["q"][k]))}
    from roplay.runtime.g2 import gesture_player as GP

    meas = scene(world)
    res, rp = RealGestures.rehearse_in_twin(rest_manifest(start), meas, stopped, klass)
    res["_at"] = time.time()
    p = GP.Plan.of(rp) if rp else None
    bad = GP.check_rehearsal(res, res["_at"], p, GP.load_config())
    t = res.get("times") or {}
    end = None if p is None else {n: p.q[-1][i] for i, n in enumerate(p.names)}
    off = None if end is None else max(abs(end[n] - start[n]) for n in end)
    return {"gesture": "rest (from a wave stopped at tick %d)" % k, "class": klass, "scene": world,
            "verdict": res.get("verdict"), "player_check": bad or "ok", "lead_in_s": t.get("lead_in_s"), "clip_s": t.get("clip_s"),
            "lead_out_s": t.get("lead_out_s"), "total_s": None if p is None else round(p.duration_s, 2),
            "end_off_start_pose_mrad": None if off is None else round(off * 1e3, 2), "ways": res.get("ways")}


def _run(job):
    try:
        return job[0](*job[1:])
    except Exception as e:  # noqa: BLE001 -- one row's error is reported, the table goes on
        return {"gesture": str(job[1:]), "error": f"{type(e).__name__}: {e}"[:400]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/charctl/m0_durations.json"))
    ap.add_argument("--workers", type=int, default=6)  # the task's CPU budget
    ap.add_argument("--rest", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--scenes", default="open,demo")
    a = ap.parse_args()
    names = [g for g in GESTURES if not a.only or g in a.only.split(",")]
    worlds = a.scenes.split(",")
    jobs = [(one, g, k, w) for w in worlds for g in names for k in CLASSES]
    jobs += [(rest_from_stop, k, w) for w in worlds for k in CLASSES] if a.rest else []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_run, jobs))
    for r in rows:
        r.pop("_plan", None)
        print(json.dumps({k: r.get(k) for k in ("gesture", "class", "scene", "verdict", "player_check", "lead_in_s", "clip_s",
                                                "lead_out_s", "total_s", "error", "end_off_start_pose_mrad")}))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "registry": str(REGISTRY), "scene": str(SCENE),
                               "rows": rows}, indent=1, default=str))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
