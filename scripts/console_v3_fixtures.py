"""console_app/src/v3/fixtures.json: what the v3 encoders write and the eyes' camera maths give, for the page's tests.

    .venv/bin/python scripts/console_v3_fixtures.py . console_app/src/v3/fixtures.json
"""
import base64, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from roplay.runtime.g2.console import v3enc
y, x = np.mgrid[0:6, 0:8]
d = (1000 + 37 * y + 3 * x).astype('<u2')
d[0, 0] = 0
d[5, 7] = 65534
d[2, 3] = 255
d[3, 3] = 256
lab = np.zeros((5, 7), np.uint8)
lab[1:3, 1:4] = 1
lab[3, 5] = 2
lab[4, 6] = 255
out = {"note": "written by tests/test_console_v3.py's encoders (v3enc.py); decode.test.ts decodes these",
       "depth": {"w": 8, "h": 6, "values": d.ravel().tolist(), "rz16": base64.b64encode(v3enc.rz16(d)).decode()},
       "depth_raw": {"w": 8, "h": 6, "rz16": base64.b64encode(v3enc.rz16(d, planes=False)).decode()},
       "labels": {"w": 7, "h": 5, "values": lab.ravel().tolist(), "rl8": base64.b64encode(v3enc.rl8(lab)).decode()}}
from roplay.perception.camera import DepthReading, quat_xyzw_to_mat
from roplay.perception.eyes.selfcal import correction
K = (305.5, 305.44, 319.6, 200.6)
lens = (-0.030756, 0.035715, -0.000206, -0.000122, -0.012266)
T = np.eye(4)
T[:3, :3] = quat_xyzw_to_mat([0.583296, -0.603225, 0.392020, -0.377103])
T[:3, 3] = [0.1, 0.03, 1.4]
Td = T @ np.linalg.inv(correction((0, 0, 0), (0, 0, 0))) @ correction((1.0, -2.0, 0.5), (-0.263, 0.0, 0.795))
dr = DepthReading(Td, K, lens, 0.001, registered=True)
dep = np.zeros((400, 640), np.uint16)
pix = [(0, 0, 900), (319, 200, 1200), (639, 399, 2500), (100, 300, 777), (500, 50, 1500)]
for u, v, z in pix:
    dep[v, u] = z
pts, uv = dr.points(dep)
order = {(int(a), int(b)): i for i, (a, b) in enumerate(uv)}
out["geom"] = {"K": K, "lens": lens, "T_color": T.tolist(), "color_corr": {"t_mm": [0, 0, 0], "r_deg": [0, 0, 0]},
               "depth_corr": {"t_mm": [1.0, -2.0, 0.5], "r_deg": [-0.263, 0.0, 0.795]}, "T_depth": Td.tolist(),
               "points": [{"u": u, "v": v, "z_mm": z, "xyz": pts[order[(u, v)]].tolist()} for u, v, z in pix],
               "quat": [0.583296, -0.603225, 0.392020, -0.377103], "R": quat_xyzw_to_mat([0.583296, -0.603225, 0.392020, -0.377103]).tolist()}
open(sys.argv[2], 'w').write(json.dumps(out, indent=1) + "\n")
