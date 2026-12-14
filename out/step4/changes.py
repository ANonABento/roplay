"""The looks whose verdict or grip differs between today and step 4: each try's grip and why, the step-4 asks."""
import json
import os
import sys

looks = set(sys.argv[1:])
for s in ("golden", "live", "rand"):
    rows = json.load(open(f"out/curobo_e2e/{s}_{os.environ.get('TAG', 'final4')}.json"))["rows"]
    by = {}
    for r in rows:
        by.setdefault(r["look"], {})[r["mode"]] = r
    for n, v in by.items():
        t, o, sp = v.get("today"), v.get("step4"), v.get("split")
        if not t or not o:
            continue
        if (looks and n not in looks) or (not looks and t["ok"] == o["ok"] and t.get("grip") == o.get("grip")):
            continue
        print(f"\n=== {n}: today {t['ok']} {t.get('grip')} tries {t.get('tries')} | split {sp['ok']} {sp.get('grip')} "
              f"tries {sp.get('tries')} | step4 {o['ok']} {o.get('grip')} tries {o.get('tries')}")
        print("  today why:", str(t.get("why"))[:300])
        print("  step4 why:", str(o.get("why"))[:300])
        for a in o.get("asks") or []:
            keep = {k: a.get(k) for k in ("run", "where", "curobo", "ours", "used", "gate", "before", "after")
                    if a.get(k) is not None}
            if isinstance(keep.get("curobo"), str):
                keep["curobo"] = keep["curobo"][:110]
            print("   ", keep)
