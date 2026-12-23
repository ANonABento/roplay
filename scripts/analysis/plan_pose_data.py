"""Training data for roplay.rally.plan_pose (12-22, pp-learnplan): the planner's own exact contact poses.

One twin seed (scripts/rally_eval.py lowcap, run here in-process: runpy) with the planner in full; every exact solve
(`LibrarySolver.solve`, as `LowCapStroke._exact` calls it) is logged, every screened option's target and every posture
the planner planned from are kept. Then --extra more solves: a random target from the screened ones x a random
posture seen (plus N(0, --jitter) rad), the same solver, the same table. Writes X (k, 20: plan_pose.features), Y (k, 7:
the IK pose), ok (the IK's own success), recorded (1 = from play, 0 = extra).

    ROPLAY_DATA=... OMP_NUM_THREADS=1 python scripts/analysis/plan_pose_data.py --out d.npz --extra 20000 -- <rally_eval args>
"""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def record(eval_args):
    """Run one rally_eval seed with the hooks: (lc, rows [(x, y, 1)], targets [(p_table, face)], postures)."""
    from roplay.rally import lowcap, swing_lib
    from roplay.rally.plan_pose import features

    rows, targets, postures, held = [], [], [], {}
    solve0, opts0, inst0 = swing_lib.LibrarySolver.solve, lowcap.LowCapStroke._options, lowcap.LowCapStroke.install

    def solve(self, pos_base, normal_base, seed=None, **kw):
        r = solve0(self, pos_base, normal_base, seed=seed, **kw)
        if seed:
            p, n = self.table.to_table(pos_base), self.table.R @ np.asarray(normal_base, float)
            f = int(np.argmax(self.lib.normals @ n))
            q0 = self.lib.lookup(p, self.lib.normals[f], partial=True)
            if q0 is not None and r[0]:
                names = list(q0)
                rows.append((features(pos_base, normal_base, [q0[j] for j in names], [seed[j] for j in names]),
                             [r[1][j] for j in names], 1))
                postures.append([seed[j] for j in names])
        return r

    def options(self, cands, lim):
        out = opts0(self, cands, lim)
        for ch in out[:24]:
            targets.append((ch.p_ball - self.rally.swing_lib.normals[ch.face] * lowcap.BLADE_OFF, ch.face))
        return out

    def install(self):
        held["lc"] = self
        return inst0(self)

    swing_lib.LibrarySolver.solve, lowcap.LowCapStroke._options, lowcap.LowCapStroke.install = solve, options, install
    G = runpy.run_path(str(ROOT / "scripts" / "rally_eval.py"), run_name="rally_eval_pose")
    main_ = G["main"]
    main_.__globals__["main_lowcap"] = lambda x: main_.__globals__["one_seed_lowcap"]((x["seeds"][0], x))
    argv0 = sys.argv
    sys.argv = ["rally_eval.py"] + [x for x in eval_args if x != "--"] + ["--out", "/dev/null"]
    try:
        main_()
    except (TypeError, KeyError, AttributeError) as e:  # (main's summary after our one seed: not needed)
        print(f"(rally_eval main after the seed: {type(e).__name__}: {e})")
    finally:
        sys.argv = argv0
        lowcap.LowCapStroke._options, lowcap.LowCapStroke.install = opts0, inst0
    return held["lc"], rows, targets, postures, solve


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", type=int, default=20000)
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("eval_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    from roplay.rally import swing_lib

    solve0 = swing_lib.LibrarySolver.solve
    try:
        lc, rows, targets, postures, solve = record(a.eval_args)
        n_rec = len(rows)
        print(f"recorded: {n_rec} exact solves, {len(targets)} targets, {len(postures)} postures", flush=True)
        r = lc.rally
        solver = swing_lib.LibrarySolver(r.swing_lib, r.kin, r.table)
        rng = np.random.default_rng(a.seed)
        P = np.array(postures)
        t0 = time.time()
        for k in range(a.extra):  # (the hooked solve: its rows are logged as from play, re-marked below)
            p, f = targets[rng.integers(len(targets))]
            post = P[rng.integers(len(P))] + rng.normal(0, a.jitter, P.shape[1])
            solve(solver, r.table.to_base(p), r.table.dir_to_base(r.swing_lib.normals[f]),
                  seed=dict(zip(r.names, post.tolist())))
            if k % 2000 == 1999:
                print(f"  extra {k + 1} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        swing_lib.LibrarySolver.solve = solve0
    X = np.array([x for x, _, _ in rows])
    Y = np.array([y for _, y, _ in rows])
    rec = np.array([z for _, _, z in rows])
    rec[n_rec:] = 0
    np.savez(a.out, X=X, Y=Y, recorded=rec, names=np.array(r.names))
    print(f"wrote {a.out}: {len(X)} rows ({int(rec.sum())} from play)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
