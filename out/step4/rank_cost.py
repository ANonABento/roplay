"""grip_rank asks: client ms vs service ms (world / ik / server), and the look's voxel-put wait."""
import json

import numpy as np

cl, srv, wld, ik, waits, first = [], [], [], [], [], []
for s in ("golden", "live", "rand"):
    for r in json.load(open(f"out/curobo_e2e/{s}_final4.json"))["rows"]:
        if r["mode"] != "step4":
            continue
        waits += [p.get("wait_ms") or 0.0 for p in r.get("puts") or []]
        seen = False
        for a in r.get("asks") or []:
            if a["where"] != "grip_rank":
                continue
            cl.append(a.get("client_ms") or 0.0)
            m = a.get("ik_ms") or []
            srv.append(sum(x.get("server", 0.0) for x in m))
            wld.append(sum(x.get("world", 0.0) for x in m))
            ik.append(sum(x.get("ik", 0.0) for x in m))
            first.append(not seen)
            seen = True
cl, srv, wld, ik, first = map(np.array, (cl, srv, wld, ik, first))
print(f"rank asks {len(cl)}: client {cl.sum() / 1e3:.2f} s (p50 {np.median(cl):.0f} ms), service {srv.sum() / 1e3:.2f} s "
      f"(world {wld.sum() / 1e3:.2f}, ik {ik.sum() / 1e3:.2f}); first of a look: {first.sum()} asks {cl[first].sum() / 1e3:.2f} s; "
      f"later {cl[~first].sum() / 1e3:.2f} s (p50 {np.median(cl[~first]) if (~first).any() else 0:.0f} ms)")
print(f"voxel put waits: {len(waits)} puts, waited {sum(waits) / 1e3:.2f} s total, max {max(waits) if waits else 0:.0f} ms")
