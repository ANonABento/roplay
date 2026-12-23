"""Step-4 asks: count and client time by where and outcome (out/curobo_e2e/{set}_step4.json, mode step4)."""
import json
import sys

mode = sys.argv[1] if len(sys.argv) > 1 else "step4"
agg = {}
for s in ("golden", "live", "rand"):
    for r in json.load(open(f"out/curobo_e2e/{s}_final4.json"))["rows"]:
        if r["mode"] != mode:
            continue
        for a in r.get("asks") or []:
            c = str(a.get("curobo"))
            c = c.split(" (")[0].split(";")[0][:50]
            k = (a["where"], c, str(a.get("ours"))[:30])
            v = agg.setdefault(k, [0, 0.0, 0.0])
            v[0] += 1
            v[1] += a.get("client_ms") or 0.0
            v[2] += (a.get("ms") or {}).get("plan", 0.0) if isinstance(a.get("ms"), dict) else 0.0
for k, (n, ms, pl) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    print(f"{n:4d} {ms / 1e3:7.2f} s  (plan {pl / 1e3:5.2f} s)  {k}")
