"""How many grip candidates does grip choice check per look (pick and drop), and why do the failing ones fail?"""
import os
import sys

sys.path.insert(0, "scripts")
from curobo_rehearsal_e2e import _joints, looks_of  # noqa: E402

from roplay.sim.rehearse import rehearse_grips  # noqa: E402
from roplay.sim.tabletop import load  # noqa: E402

for s in sys.argv[1:]:
    L = looks_of(s)
    for n, (sf, item, jf, arm, probe) in list(L.items()):
        os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
        meas = load(sf)
        try:
            out = rehearse_grips(meas, item, _joints(meas, jf), arms=[arm], prior=False, split="on")
        except Exception as e:  # noqa: BLE001
            print(n, "error", e, flush=True)
            continue
        pk = (out.get("pick") or {}).get("data") or {}
        dr = (out.get("drop") or {}).get("data") or {}
        print(f"{n}: {'PASS' if out.get('ok') else 'FAIL'} grip {pk.get('grip')} pick tried {pk.get('plan_tried')} "
              f"drop tried {dr.get('plan_tried')} tries {[t['grip'] for t in out['tries']]}", flush=True)
        for x in (pk.get("plan_notes") or [])[-8:]:
            print("    ", str(x)[:150])
