"""final4 step4: per set, wall; the service's own time (plans, ik, world updates, ESDF puts); the client's ask time."""
import json

for s in ("golden", "live", "rand"):
    W = srv = cl = put = 0.0
    n = 0
    for r in json.load(open(f"out/curobo_e2e/{s}_final4.json"))["rows"]:
        if r["mode"] != "step4":
            continue
        n += 1
        W += r["wall_s"]
        for a in r.get("asks") or []:
            cl += (a.get("client_ms") or 0.0) / 1e3
            if isinstance(a.get("ms"), dict):
                srv += a["ms"].get("server", 0.0) / 1e3
            for x in a.get("ik_ms") or []:
                srv += x.get("server", 0.0) / 1e3
        for p in r.get("puts") or []:
            put += ((p.get("ms") or 0.0) if not isinstance(p.get("ms"), dict) else 0.0) / 1e3
    print(f"{s}: {n} looks, wall {W:.1f} s; service {srv:.2f} s; ESDF puts {put:.2f} s (overlapped); client asks {cl:.2f} s")
