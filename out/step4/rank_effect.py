"""step4 vs step4-norank (final4): any look whose verdict / grip / tries differ; the reorders and what they demoted."""
import json

for s in ("golden", "live", "rand"):
    by = {}
    for r in json.load(open(f"out/curobo_e2e/{s}_final4.json"))["rows"]:
        by.setdefault(r["look"], {})[r["mode"]] = r
    for n, v in by.items():
        a, b = v["step4"], v["step4-norank"]
        if (a["ok"], a.get("grip"), a.get("tries")) != (b["ok"], b.get("grip"), b.get("tries")):
            print("DIFF", s, n, (a["ok"], a.get("grip"), a.get("tries")), (b["ok"], b.get("grip"), b.get("tries")))
        for x in a.get("asks") or []:
            if x["where"] == "grip_rank" and x.get("used"):
                out = [k for k, w in x["word"].items() if w["out"]]
                print(f"{s} {n} run {x['run']}: {'PASS' if a['ok'] else 'FAIL'} {a.get('grip')}; demoted {out}; "
                      f"first was {x['before'][0]}, now {x['after'][0]}")
