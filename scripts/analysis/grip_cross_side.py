"""pp6 (12-16): for a crosswise-grip ready pose (rally_pp6_cross_ready.sh), where the blade sits: the handle's direction
from the TCP to the blade in the base frame, and whether that is toward the robot's midline (base +y for the right
arm) -- the user's crosswise grip has the blade toward the midline. Twin only.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/grip_cross_side.py OUT/ready/Xp_c1.5.json [...]
"""

import json
import sys

import numpy as np

sys.path.insert(0, "scripts/analysis")
from natural_ready import natural_twin  # noqa: E402


def main():
    for f in sys.argv[1:]:
        d = json.load(open(f))
        t, w, o = d["mount"]
        mount = {"tilt": t, "twist": w, "offset": o, "model": "body", "grip": d["paddle_grip"],
                 "handle_box": (0.026, 0.0975, 0.025), "paddle_out": d.get("paddle_out") or 0.14}
        tw = natural_twin(5, float(d["cap"]), standoff=d.get("standoff") or 0.764, mount=mount)
        pos, R = tw.kin.fk(d["q"])
        h = R[:, 1]  # blade y: from the TCP along the handle toward the blade
        print(json.dumps({"file": f, "tilt": t, "blade_base_m": np.round(pos, 3).tolist(), "handle_dir_base": np.round(h, 3).tolist(),
                          "face_normal_base": np.round(R[:, 2], 3).tolist(), "toward_midline": bool(h[1] > 0),
                          "pick_U": d.get("pick_U"), "pick_reach_in_time": d.get("pick_reach_in_time")}))


if __name__ == "__main__":
    main()
