"""Correction round (DAgger with the planner as the expert): teacher episodes that start where a student ended up.

    python scripts/factory/recovery_episodes.py --manifest pick_rldx.yaml --dataset <student's training set> \
        --out <dataset> --seed0 100 --seeds 40 --t-min 2 --t-max 12 [--items-per-seed 1] [--tables demo]

Per (seed, item): the student runs in a fresh twin of the table for t seconds (t uniform in [t-min, t-max], through
the registry and its guard, as the gate runs it), and is stopped there. If it moved nothing on the table, the planner
teacher then does the whole pick-and-place in a fresh twin of the same table with the arm starting at the student's
pose, and that run is recorded as a normal teacher episode (same format, sizes, fps and shadows as --dataset, so
the two train together). The student's own frames are not kept: only the expert's way on from its states.

Why: a student trained on the planner's runs alone has never seen a pose off the planner's path, so its small errors
grow (run pick_v1_c, 12-08: right for ~3 s, then away). These episodes are the planner's answer from those poses.

Skipped (counted in the summary): the student touched an item or was stopped by a guard before t (the table is no
longer the seed's); the teacher finds no plan from that pose (kept as a failed episode, as teacher_episodes does).
The student needs its RLDX server (manifest params.server / ROPLAY_RLDX_SERVER).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MOVED_M = 0.005  # the target item further than this from where it started: the student touched it


def main(argv=None) -> int:
    from roplay.factory import gate
    from roplay.factory.episodes.adapter import G2Adapter
    from roplay.factory.episodes.dataset import EpisodeWriter
    from roplay.factory.episodes.teacher import run_teacher_episode, summarise, tables_for
    from roplay.factory.student import obs_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True, help="the student's training dataset (frame settings)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--items-per-seed", type=int, default=1)
    ap.add_argument("--tables", default="demo", choices=("random", "demo"))
    ap.add_argument("--t-min", type=float, default=2.0)
    ap.add_argument("--t-max", type=float, default=12.0)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(argv)

    m = gate.load_manifest(str(a.manifest))
    obs = obs_config(m, [a.dataset])
    size = next(iter(obs.sizes.values()))
    cfg = {"teacher": "roplay.sim.rehearse:rehearse (planner), from a student's pose", "seed0": a.seed0,
           "tables": a.tables, "items_per_seed": a.items_per_seed, "kinds": [], "cameras": True, "depth": False,
           "shadows": obs.shadows, "prior": False, "image_size": list(size), "image_fit": obs.fit,
           "recovery": {"student": m.name, "version": m.version, "t_min": a.t_min, "t_max": a.t_max, "rng": a.rng}}
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    adapter = G2Adapter(SimRobot(scene=to_scene(tables_for(a.seed0, a.tables)[0]), sensor_noise=False).profile)
    w = EpisodeWriter(a.out, obs.fps, cfg, fresh=a.fresh)
    done = w.done()
    skipped = {"touched": 0, "stopped": 0}
    for seed in range(a.seed0, a.seed0 + a.seeds):
        meas, start, arms = tables_for(seed, a.tables)
        for item in [i.name for i in meas.items][: a.items_per_seed or None]:
            if (seed, item) in done:
                continue
            t = random.Random(f"{a.rng}/{seed}/{item}").uniform(a.t_min, a.t_max)
            m_t = m.model_copy(update={"params": {**(m.params or {}), "episode_s": t}})
            impl = gate.load_impl(m_t)
            try:
                res, arrays, _ = gate.run_student_case(m_t, impl, (seed, item), tables=a.tables, obs=obs)
            finally:
                tr = getattr(getattr(impl, "student", None), "transport", None)
                if tr is not None:
                    tr.close()
            pose = np.asarray(arrays["privileged.item_pose"], float)
            moved = float(np.linalg.norm(pose[-1, :3] - pose[0, :3])) if len(pose) else 0.0
            if res["judge"].get("knocked") or moved > MOVED_M:
                skipped["touched"] += 1
                print(f"seed {seed} {item}: student touched the table within {t:.1f} s (item {moved * 1e3:.0f} mm): skipped",
                      flush=True)
                continue
            if res["safety_refusal"]:
                skipped["stopped"] += 1
                print(f"seed {seed} {item}: student stopped before {t:.1f} s ({res['safety_refusal'][:80]}): skipped",
                      flush=True)
                continue
            joints, _ = adapter.from_vector(arrays["observation.state"][-1])
            from_pose = {**(start or {}), **joints}
            arr, meta = run_teacher_episode(meas, item, seed=seed, tables=a.tables, start_joints=from_pose, arms=arms,
                                            fps=obs.fps, cameras=True, depth=False, shadows=obs.shadows,
                                            image_size=size, image_fit=obs.fit)
            off = float(np.abs(np.asarray(arrays["observation.state"][-1]) - np.asarray(arrays["observation.state"][0])).max())
            line = w.add(arr, {**meta, "kinds": [], "recovery": {"student_s": round(t, 2), "max_joint_off_rad": round(off, 3)}})
            print(f"ep {line['episode_index']:3d} seed {seed} {item:14s} after {t:4.1f} s of the student "
                  f"(arm {off:.2f} rad from the start): {'OK  ' if line['ok'] else 'FAIL'} {line['label'][:50]}", flush=True)
    s = summarise(w.episodes)
    print(json.dumps({**s, "skipped": skipped}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
