"""Scratch: held_item_spheres covers the held item within the gap (random points + corners, live11's carry)."""
import ast
import json

import numpy as np

from roplay.sim.curobo_export import _quat_mat, _T_of, held_item_spheres

ast.parse(open("scripts/curobo_5090_bench.py").read())
L = json.load(open("out/curobo_live/live11__right/legs.json"))
h = L["legs"][1]["held"]
S = held_item_spheres(h, 0.02)
print(len(S), S[0])
T = _T_of(h["pose_in_link"][:3], _quat_mat(h["pose_in_link"][3:]))
rng = np.random.default_rng(0)
P = rng.uniform(-1, 1, (20000, 3)) * 0.0375
P = np.vstack([P, np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * 0.0375])
Q = P @ T[:3, :3].T + T[:3, 3]
C = np.array([s["center"] for s in S])
R = np.array([s["radius"] for s in S])
d = (np.linalg.norm(Q[:, None] - C[None], axis=2) - R).min(1)
print("max distance of an item point to the shrunk spheres (must be <= 20 mm):", round(d.max() * 1e3, 2), "mm")
