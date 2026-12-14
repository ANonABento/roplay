p = "scripts/curobo_rehearsal_e2e.py"
s = open(p).read()
rep = [
    ('''fails or the gate refuses). Same looks, same process, one mode after the other per look.
''', '''fails or the gate refuses) vs split + the service planning *before* the skills (step 4: roplay.sim.curobo_legs.
ServiceLegs -- the reach, the retreat, the RRT's calls, grip ranking). Same looks, same process, one mode after
the other per look.
'''),
('''python scripts/curobo_rehearsal_e2e.py run --set golden live rand [--modes today split curobo]''',
 '''python scripts/curobo_rehearsal_e2e.py run --set golden live rand [--modes today split curobo step4]'''),
('''    from roplay.sim.curobo_service import Client, CuroboLegs, warm_client
''', '''    from roplay.sim.curobo_legs import ServiceLegs
    from roplay.sim.curobo_service import Client, CuroboLegs, warm_client
'''),
('''    if "curobo" in a.modes:
        client''', '''    if {"curobo", "step4"} & set(a.modes):
        client'''),
('''                    planner = CuroboLegs(client)
                    planner.look = n
''', '''                    planner = CuroboLegs(client)
                    planner.look = n
                elif mode == "step4":
                    planner = ServiceLegs(client)
                    planner.look = n
'''),
('''                    row["curobo_summary"] = planner.summary()
''', '''                    row["curobo_summary"] = planner.summary()
                if mode == "step4":
                    row["asks"] = planner.asks
                    row["puts"] = planner.puts
'''),
('''        modes = [m for m in ("today", "split", "curobo") if''', '''        modes = [m for m in ("today", "split", "curobo", "step4") if'''),
('''        legs = [x for v in by.values() if "curobo" in v''', '''        A = [x for v in by.values() if "step4" in v for x in v["step4"].get("asks") or []]
        if A:
            print("\\nstep-4 asks (every try): where | asked | cuRobo planned | passed our checks | used | client ms p50 / p95")
            for w in dict.fromkeys(x["where"] for x in A):
                X = [x for x in A if x["where"] == w]
                cl = [x.get("client_ms", 0.0) for x in X]
                print(f"| {w} | {len(X)} | {sum(x.get('curobo') in ('planned', 'ranked') for x in X)} | "
                      f"{sum(x.get('ours') == 'pass' for x in X)} | {sum(bool(x.get('used')) for x in X)} | "
                      f"{np.median(cl):.1f} / {np.percentile(cl, 95):.1f} |")
            outc = {}
            for x in A:
                k = str(x.get("curobo"))
                k = k.split(" (")[0][:60]
                key = f"{x['where']}: {k} / {str(x.get('ours'))[:60]}"
                outc[key] = outc.get(key, 0) + 1
            for k, v in sorted(outc.items(), key=lambda kv: -kv[1]):
                print(f"  {v:4d} {k}")
        legs = [x for v in by.values() if "curobo" in v'''),
('''ap.add_argument("--modes", nargs="*", default=["today", "split", "curobo"])''',
 '''ap.add_argument("--modes", nargs="*", default=["today", "split", "curobo"],
                    choices=("today", "split", "curobo", "step4"))'''),
]
for a, b in rep:
    assert a in s, a[:60]
    s = s.replace(a, b)
open(p, "w").write(s)
print("ok")
