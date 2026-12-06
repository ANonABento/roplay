"""Fingertip refit (bench --tip-fit) on the bin-wall looks: per leg, planned? plan ms p50; and the fit's
protrusion / buffer. Also every look's whole-look leg count with each fit."""
import json
from pathlib import Path

import numpy as np

R = Path("out/curobo_rand")
looks = ["rand_002__right", "rand_010__right", "rand_015__right", "rand_048__right"]
tags = ["r6m", "t64", "t128", "t256", "t512"]
for t in tags:
    print(f"\n## {t}")
    for lk in looks:
        f = R / lk / f"plans_{t}.json"
        if not f.exists():
            continue
        P = json.loads(f.read_text())["plans"]
        cells = []
        for p in P:
            ms = p["plan_ms"][1:] or p["plan_ms"]
            cells.append(f"{p['k']} {p['stage']}: {'ok' if p['ok'] else 'FAIL'} {sum(p['ok_each'])}/{len(p['ok_each'])} "
                         f"p50 {np.median(ms):.0f} p95 {np.percentile(ms, 95):.0f} ms")
        print(f"  {lk}: " + " | ".join(cells))
    spec = R.parent / "curobo_rand" / f"spec_{t}.json"
    if spec.exists():
        z = json.loads(spec.read_text())
        s = z["spec"]
        print("  spec:", {k: s[k] for k in list(s)[:12] if k != "planned_with"})
for lk in looks[:1]:
    for f in sorted((R / lk).glob("spheres_p0_n*_link4_*.json")):
        z = json.loads(f.read_text())
        print(f.name, {k: (len(v), round(z["buffers"][k] * 1e3, 2), round(z["coverage"][k].get("protrusion_max_m", 0) * 1e3, 1))
                       for k, v in z["spheres"].items() if "_r_" in k})
