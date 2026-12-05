"""Real human shots from Google DeepMind's table-tennis ball-state dataset (CC-BY 4.0, from
"Achieving Human Level Competitive Robot Table Tennis", arXiv 2408.03906):
https://github.com/google-deepmind/competitive_robot_table_tennis -- rallies.json / serves.json, 15,792
ball states (position, velocity, spin) measured just after a hit, in a frame at the table's centre with
y along the table (the robot at -y), z up from the playing surface (taken from the data: hit heights
0.2-0.6 m; not stated in the README -- check before relying on z).

Not vendored: pass the downloaded file. Converted to our table frame (roplay.rally.geometry: +x toward the
person, +y the robot's left): x = y_dm, y = -x_dm, z = z_dm (a rotation about z; spin the same way).

    shots = load_dm_shots("rallies.json")   # human hits toward the robot, as sim_launcher.Shot
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from roplay.rally.sim_launcher import Shot

R_DM = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # ours = R_DM @ dm


def load_dm_shots(path, limit: Optional[int] = None, seed: int = 0, kind: str = "dm_human") -> List[Shot]:
    rows = json.loads(Path(path).read_text())
    out = []
    for r in rows:
        p = R_DM @ np.array([r["pos_x"], r["pos_y"], r["pos_z"]], float)
        v = R_DM @ np.array([r["vel_x"], r["vel_y"], r["vel_z"]], float)
        w = R_DM @ np.array([r["w_vel_x"], r["w_vel_y"], r["w_vel_z"]], float)
        if v[0] >= 0 or p[0] <= 0:  # only hits from the person's end toward the robot
            continue
        out.append(Shot(start=p, vel=v, kind=kind, target=None, spin=w))
    if limit is not None and len(out) > limit:
        idx = np.random.default_rng(seed).choice(len(out), size=limit, replace=False)
        out = [out[i] for i in sorted(idx)]
    return out
