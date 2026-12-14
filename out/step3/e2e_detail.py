"""Details of the s3 e2e runs: cuRobo's failed legs, latency split, world updates, first-leg (voxel) cost."""
import json

import numpy as np

for s in ("golden", "live", "rand"):
    rows = json.load(open(f"out/curobo_e2e/{s}_s3.json"))["rows"]
    legs = [(r["look"], x) for r in rows if r["mode"] == "curobo" for x in r.get("curobo_legs") or []]
    asked = [(n, x) for n, x in legs if x.get("ms")]
    print(f"\n## {s}: {len(asked)} asked")
    for k in ("prep", "world", "plan", "server"):
        v = [x["ms"].get(k) for _, x in asked if x["ms"].get(k) is not None]
        if v:
            print(f"  {k:7s} p50 {np.median(v):7.1f} p95 {np.percentile(v, 95):7.1f} max {max(v):7.1f} ms")
    v = [x.get("build_ms") for _, x in asked if x.get("build_ms") is not None]
    print(f"  build   p50 {np.median(v):7.1f} p95 {np.percentile(v, 95):7.1f} max {max(v):7.1f} ms")
    hows = {}
    for _, x in asked:
        h = str(x.get("world_how"))
        hows[h] = hows.get(h, 0) + 1
    print("  world updates:", hows)
    print("  attempts:", {a: sum(x.get("attempts") == a for _, x in asked) for a in sorted({str(x.get("attempts")) for _, x in asked}, key=str)})
    for n, x in legs:
        if x.get("curobo") not in ("planned",) and not str(x.get("curobo")).startswith("hold"):
            print(f"  FAIL {n} {x.get('stage')} {x.get('curobo')} attempts {x.get('attempts')} ms {x.get('ms')} used {x.get('used')} gate {x.get('gate_ok')}")
    # per stage
    st = {}
    for n, x in asked:
        st.setdefault(x.get("stage", "?").split(":")[0] + ":" + x.get("stage", "?").split(":")[1] if ":" in x.get("stage", "") else x.get("stage"), []).append(x)
    for k, v in st.items():
        ok = [x for x in v if x.get("curobo") == "planned"]
        print(f"  stage {k}: asked {len(v)} planned {len(ok)} server p50 {np.median([x['ms']['server'] for x in v]):.1f} "
              f"dur {sum(x.get('used_s', 0) for x in ok):.1f} vs {sum(x.get('skills_s', 0) for x in ok):.1f} s")
    # wall time per look: curobo - split, and the sum of the client ms
    by = {}
    for r in rows:
        by.setdefault(r["look"], {})[r["mode"]] = r
    extra = [(v["curobo"]["wall_s"] - v["split"]["wall_s"], sum(x.get("client_ms", 0) for x in v["curobo"].get("curobo_legs") or []) / 1e3)
             for v in by.values() if "curobo" in v and "split" in v]
    print(f"  curobo - split wall: total {sum(e for e, _ in extra):.1f} s; client time total {sum(c for _, c in extra):.1f} s")
    gr = [(n, v["today"].get("grip"), v["split"].get("grip"), v["today"]["wall_s"], v["split"]["wall_s"]) for n, v in by.items()
          if v["today"].get("grip") != v["split"].get("grip")]
    print("  grip diffs:", gr)
    first = [x for r in rows if r["mode"] == "curobo" for x in (r.get("curobo_legs") or [])[:1] if x.get("ms")]
    print("  first asked leg per look client ms p50", np.median([x["client_ms"] for x in first]) if first else None)
