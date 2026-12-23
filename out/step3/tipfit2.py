"""Fingertip links: how close can covering spheres get (protrusion) as their count grows?"""
import time

from roplay.sim.curobo_export import fit_link_spheres, sphere_coverage
from roplay.sim.curobo_service import service_model

m, P = service_model()
for n in ("gripper_r_outer_link4", "gripper_r_inner_link4"):
    b = m.body(n).id
    for ks, step in (((24,), 0.003), ((64,), 0.003), ((128,), 0.002), ((256,), 0.0015), ((512,), 0.001)):
        t = time.perf_counter()
        S = fit_link_spheres(m, b, protrude=0.0, max_spheres=ks[0], ks=ks, step=step)
        cov = sphere_coverage(m, b, S)
        print(n, ks[0], "spheres", len(S), "protrusion mm", round(cov["protrusion_max_m"] * 1e3, 1),
              "under mm", round(cov["under_max_m"] * 1e3, 2), "r min/max mm",
              round(min(r for _, r in S) * 1e3, 1), round(max(r for _, r in S) * 1e3, 1), round(time.perf_counter() - t, 1), "s",
              flush=True)
