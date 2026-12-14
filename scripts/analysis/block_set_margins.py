"""The block game's per-zone set poses: the joint-limit margin of each push stroke (set -> hit -> follow-
through), the push available and the prior share -- to check the backhand set is off joint 2's limit.
Twin only.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/block_set_margins.py [--stand rally_stand] [--kit]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, ".")


def margins(profile, q):
    out = {}
    for j, v in q.items():
        lo, hi = profile.safe_range(j)
        out[j] = min(v - lo, hi - v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand", default="twin_stand")
    ap.add_argument("--kit", action="store_true", help="the R1 kit's game (one contact point, 12 expected drives)")
    a = ap.parse_args()
    from roplay.rally import block as B
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, stand_name=a.stand, contact="published")
    r = tw.rally
    r.predictor = "spin"
    kw = dict(point_offsets=((0.0, 0.0),), prior_n=12) if a.kit else {}
    g = B.BlockGame(r, **kw)
    prof = r.kin.profile
    for z in r.zones:
        zs = g.set_for(z)
        if zs is None:
            print(z, "NO SET")
            continue
        worst = (np.inf, None)
        for s in (-B.RUN, 0.0, B.FOLLOW, 1.5 * B.FOLLOW):
            q = {j: zs.q_hit[j] + zs.dq[j] * s for j in zs.q_hit}
            m = margins(prof, q)
            j = min(m, key=m.get)
            if m[j] < worst[0]:
                worst = (m[j], f"{j[-6:]} at s={s:+.3f}")
        print(f"{z}: point {np.round(zs.point, 3).tolist()} face {np.round(zs.face, 2).tolist()} push_max {zs.push_max:.2f} "
              f"prior {zs.prior_share:.2f}; least joint margin over the stroke {worst[0]:.3f} rad ({worst[1]})")


if __name__ == "__main__":
    main()
