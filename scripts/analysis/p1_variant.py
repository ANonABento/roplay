"""P1 (block game) with block.py's set-pose rules varied, for the backhand-set study (12-06). Twin only, the
robot's own 0.3 rad/s profile. Patches roplay.rally.block before rally_eval's worker pool forks.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/p1_variant.py --margin 0.02 --over 1.0 --best-pull -- \
        --mode block --contact published --shots attack --points 30 --out out/ping_pong/p1_1206/v_m02.json
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")


def main():
    argv = sys.argv[1:]
    k = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=None, help="block.SET_JOINT_MARGIN (rad)")
    ap.add_argument("--over", type=float, default=None, help="follow-through overshoot checked (x FOLLOW)")
    ap.add_argument("--no-stroke-check", action="store_true", help="the pre-12-06 rule (q_set only)")
    ap.add_argument("--best-pull", action="store_true", help="try every Y_PULL, keep the best set (the default since 12-06)")
    ap.add_argument("--first-pull", action="store_true", help="keep the first Y_PULL with a set (the first 12-06 rule)")
    a = ap.parse_args(argv[:k])
    from roplay.rally import block as B

    if a.margin is not None:
        B.SET_JOINT_MARGIN = a.margin
    if a.over is not None or a.margin is not None:
        orig = B.stroke_in_limits

        def check(profile, q_hit, dq, margin=None, _o=a.over):
            m = B.SET_JOINT_MARGIN if margin is None else margin
            if _o is None:
                return orig(profile, q_hit, dq, m)
            fol = B.FOLLOW
            B.FOLLOW = fol * _o / 1.5
            try:
                return orig(profile, q_hit, dq, m)
            finally:
                B.FOLLOW = fol

        B.stroke_in_limits = check
    if a.no_stroke_check:
        B.stroke_in_limits = lambda *x, **y: True
        B.Y_PULLS = (0.0,)
    if a.best_pull:
        B._BEST_PULL = True
    if a.first_pull:
        B._BEST_PULL = False
    import rally_eval

    sys.argv = ["rally_eval.py"] + argv[k + 1:]
    rally_eval.main()


if __name__ == "__main__":
    main()
