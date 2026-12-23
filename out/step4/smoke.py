"""One look, split vs split + step-4 cuRobo: verdict, grip, wall, the asks."""
import json
import os
import sys
import time

sys.path.insert(0, "scripts")
from curobo_rehearsal_e2e import _joints, looks_of  # noqa: E402

from roplay.sim.curobo_legs import ServiceLegs  # noqa: E402
from roplay.sim.curobo_service import Client, warm_client  # noqa: E402
from roplay.sim.rehearse import rehearse_grips  # noqa: E402
from roplay.sim.tabletop import load  # noqa: E402

s, n = sys.argv[1], sys.argv[2]
modes = sys.argv[3:] or ["split", "step4"]
sf, item, jf, arm, probe = looks_of(s)[n]
os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
meas = load(sf)
joints = _joints(meas, jf)
client = Client(timeout_s=10)
t = time.time()
while client.send({"op": "ping"}) is None and time.time() - t < 200:
    time.sleep(2)
print(warm_client())
for mode in modes:
    lp = ServiceLegs(client) if mode == "step4" else None
    if lp:
        lp.look = n
    t0 = time.perf_counter()
    out = rehearse_grips(meas, item, joints, arms=[arm], prior=False, split=None if mode == "today" else "on", planner=lp)
    w = time.perf_counter() - t0
    print(f"{mode}: {'PASS' if out.get('ok') else 'FAIL'} {w:.2f} s grip {((out.get('pick') or {}).get('data') or {}).get('grip')}"
          f" tries {[x['grip'] for x in out['tries']]} why {str(out.get('why'))[:150]}", flush=True)
    if lp:
        print(json.dumps(lp.summary()))
        print("puts", lp.puts)
        for r in lp.ranks:
            print("  rank", {k: r.get(k) for k in ("run", "curobo", "before", "after", "word", "client_ms", "ik_ms")})
        for a in lp.asks:
            print("   ", {k: a.get(k) for k in ("run", "where", "curobo", "ours", "used", "gate", "client_ms", "check_ms",
                                               "trial_ms", "waypoints")})
