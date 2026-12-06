"""End-to-end rehearsal wall time, offline: today (split off) vs the split rehearsal vs split + the cuRobo
planner service (roplay.sim.curobo_service; each free-space leg cuRobo -> our gate -> today's leg if cuRobo
fails or the gate refuses) vs split + the service planning *before* the skills (step 4: roplay.sim.curobo_legs.
ServiceLegs -- the reach, the retreat, the RRT's calls, grip ranking). Same looks, same process, one mode after
the other per look.

    python -m roplay.sim.curobo_service serve &                          # the service (GPU), warm first
    python scripts/curobo_rehearsal_e2e.py run --set golden live rand [--modes today split curobo step4]
    python scripts/curobo_rehearsal_e2e.py table [--set golden]

Looks: golden = tests/test_rehearsal_speed.py::LOOKS; live = out/curobo_live/looks.json; rand =
out/curobo_rand/looks.json (scripts/curobo_random_looks.py; scenes regenerated with --n 50 --seed 0).
Per look and mode: verdict, why, grip, tries, wall s, the twin's time, and per free leg (cuRobo mode) what
cuRobo did, its latency, the gate's word, which leg was used and both legs' durations. -> out/curobo_e2e/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out" / "curobo_e2e"


def looks_of(name: str) -> dict:
    """{look: (scene path, item, joints spec, arm, lift probe)}"""
    a1 = ROOT / "data" / "robot" / "a1"
    if name == "golden":
        from tests.test_rehearsal_speed import LOOKS

        return {k: (str(a1 / sf), item, jf, arm, probe) for k, (sf, item, jf, arm, probe) in LOOKS.items()}
    f = ROOT / "out" / ("curobo_live" if name == "live" else "curobo_rand") / "looks.json"
    return {k: (v["scene"], v["item"], v["joints"], v["arm"], False) for k, v in json.loads(f.read_text())["looks"].items()}


def _joints(meas, jf):
    from tests.test_a1 import _snap_joints

    a1 = ROOT / "data" / "robot" / "a1"
    if jf == "snap":
        return _snap_joints()
    if jf:
        return json.loads((a1 / jf).read_text())
    return dict(meas.views[0].joints)


def _summ(out: dict) -> dict:
    sp = out.get("split") or {}
    return {"ok": bool(out.get("ok")), "why": out.get("why"),
            "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"),
            "tries": [t.get("grip") for t in out.get("tries") or []],
            "t_sim_s": out.get("t_sim_s"), "gate_ok": (out.get("clearance") or {}).get("ok"),
            "violations": len((out.get("clearance") or {}).get("violations") or []),
            "split_legs": [{k: x.get(k) for k in ("stage", "source", "ok", "samples", "t0", "t1")} for x in sp.get("legs", [])],
            "kin_steps": sp.get("kin_steps"), "phys_steps": sp.get("phys_steps")}


def cmd_run(a) -> None:
    from roplay.sim.curobo_legs import ServiceLegs
    from roplay.sim.curobo_service import Client, CuroboLegs, warm_client
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    OUT.mkdir(parents=True, exist_ok=True)
    client = None
    if {"curobo", "step4", "step4-norank"} & set(a.modes):
        client = Client(a.sock, timeout_s=a.timeout)
        t_wait = time.time()
        st = client.send({"op": "stats"})
        while st is None and time.time() - t_wait < a.wait:  # (the service may still be warming up)
            time.sleep(2.0)
            st = client.send({"op": "stats"})
        if st is None:
            raise SystemExit(f"no planner service: {client.error}")
        print(f"service: warm {st['warm']}, gpu {st['gpu']}", flush=True)
        print(f"client warm-up: {warm_client()}", flush=True)
    for s in a.set:
        L = looks_of(s)
        names = [n for n in L if not a.looks or n in a.looks]
        f = OUT / f"{s}{'_' + a.tag if a.tag else ''}.json"
        rows = json.loads(f.read_text())["rows"] if f.exists() and a.resume else []
        done = {(r["look"], r["mode"]) for r in rows}
        for n in names:
            sf, item, jf, arm, probe = L[n]
            os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
            try:
                meas = load(sf)
                joints = _joints(meas, jf)
            except Exception as e:  # noqa: BLE001
                print(f"{n}: can't load ({type(e).__name__}: {e})", flush=True)
                continue
            for mode in a.modes:
                if (n, mode) in done:
                    continue
                planner = None
                if mode == "curobo":
                    planner = CuroboLegs(client)
                    planner.look = n
                elif mode.startswith("step4"):  # step4-norank: the same without grip ranking (the ablation)
                    planner = ServiceLegs(client, rank=mode != "step4-norank")
                    planner.look = n
                split = None if mode == "today" else a.split
                t0 = time.perf_counter()
                try:
                    out = rehearse_grips(meas, item, joints, arms=[arm], prior=False, split=split, planner=planner)
                    row = _summ(out)
                except Exception as e:  # noqa: BLE001 -- (a look the rehearsal can't set up: reported)
                    row = {"ok": None, "why": f"error {type(e).__name__}: {e}"}
                row.update(look=n, mode=mode, wall_s=round(time.perf_counter() - t0, 3))
                if planner is not None:
                    row["curobo_legs"] = planner.records
                    row["curobo_summary"] = planner.summary()
                if mode.startswith("step4"):
                    row["asks"] = planner.asks
                    row["puts"] = planner.puts
                rows.append(row)
                print(f"{s} {n} {mode}: {'PASS' if row['ok'] else 'FAIL'} {row['wall_s']:.1f} s grip {row.get('grip')} "
                      f"{('' if row['ok'] else str(row.get('why'))[:80])}"
                      + (f" | cuRobo {row['curobo_summary']}" if planner is not None else ""), flush=True)
                f.write_text(json.dumps({"set": s, "split": a.split, "rows": rows}, default=str))
    if client is not None:
        st = client.send({"op": "stats"})
        if st:
            print(f"service after: gpu {st['gpu']}", flush=True)


def cmd_table(a) -> None:
    import numpy as np

    for s in a.set:
        f = OUT / f"{s}{'_' + a.tag if a.tag else ''}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())["rows"]
        by = {}
        for r in rows:
            by.setdefault(r["look"], {})[r["mode"]] = r
        modes = [m for m in ("today", "split", "curobo", "step4", "step4-norank") if any(m in v for v in by.values())]
        print(f"\n### {s} ({len(by)} looks)\n")
        print("| mode | looks | pass | wall s total | wall s median | same verdict as today | same grip as today |")
        print("|---|---|---|---|---|---|---|")
        for m in modes:
            R = [v[m] for v in by.values() if m in v]
            same = sum(v[m]["ok"] == v["today"]["ok"] for v in by.values() if m in v and "today" in v)
            sg = sum(v[m].get("grip") == v["today"].get("grip") for v in by.values() if m in v and "today" in v)
            W = [r["wall_s"] for r in R]
            print(f"| {m} | {len(R)} | {sum(bool(r['ok']) for r in R)} | {sum(W):.1f} | {np.median(W):.2f} | {same} | {sg} |")
        A = [x for v in by.values() if "step4" in v for x in v["step4"].get("asks") or []]
        if A:
            print("\nstep-4 asks (every try): where | asked | cuRobo planned | passed our checks | used | client ms p50 / p95")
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
        legs = [x for v in by.values() if "curobo" in v for x in v["curobo"].get("curobo_legs") or []]
        if legs:
            asked = [x for x in legs if x.get("ms")]
            outc = {}
            for x in legs:
                k = x.get("curobo", "?")
                k = k if not k.startswith(("cuRobo found", "error", "plan ends", "no service", "servo rule")) else \
                    k.split(" (")[0][:40] + (": " + k.split(": ", 1)[1] if k.startswith("cuRobo found") and ": " in k else "")
                outc[k] = outc.get(k, 0) + 1
            used = [x for x in legs if x.get("used") == "curobo"]
            srv = [x["ms"]["server"] for x in asked]
            cl = [x["client_ms"] for x in asked]
            pl = [x["ms"]["plan"] for x in asked]
            print(f"\nfree legs (every try): {len(legs)}; cuRobo asked {len(asked)}, planned "
                  f"{sum(x.get('curobo') == 'planned' for x in legs)}, used {len(used)}, "
                  f"refused by our gate {sum(x.get('curobo_gate') == 'refused' for x in legs)}")
            print(f"outcomes: {outc}")
            if srv:
                print(f"per-leg latency ms: plan p50 {np.median(pl):.1f} p95 {np.percentile(pl, 95):.1f}; service p50 "
                      f"{np.median(srv):.1f} p95 {np.percentile(srv, 95):.1f}; client (build + round trip) p50 "
                      f"{np.median(cl):.1f} p95 {np.percentile(cl, 95):.1f} max {max(cl):.1f}")
            if used:
                print(f"used legs: cuRobo duration {sum(x['used_s'] for x in used):.1f} s vs today's "
                      f"{sum(x['skills_s'] for x in used):.1f} s; path {sum(x['path_rad'] for x in used):.1f} vs "
                      f"{sum(x['skills_path_rad'] for x in used):.1f} rad")
        diff = [(n, v["today"], v[m]) for n, v in by.items() for m in modes if m != "today" and m in v and "today" in v
                and (v[m]["ok"] != v["today"]["ok"] or v[m].get("grip") != v["today"].get("grip"))]
        for n, t, o in diff:
            print(f"- {n} {o['mode']}: today {'PASS' if t['ok'] else 'FAIL'} {t.get('grip')} ({str(t.get('why'))[:70]}) | "
                  f"{o['mode']} {'PASS' if o['ok'] else 'FAIL'} {o.get('grip')} ({str(o.get('why'))[:70]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("run", "table"))
    ap.add_argument("--set", nargs="*", default=["golden"], choices=("golden", "live", "rand"))
    ap.add_argument("--modes", nargs="*", default=["today", "split", "curobo"],
                    choices=("today", "split", "curobo", "step4", "step4-norank"))
    ap.add_argument("--looks", nargs="*")
    ap.add_argument("--split", default="on", help="the split for the split modes: on (default) or carry")
    ap.add_argument("--sock", default=None)
    ap.add_argument("--timeout", type=float, default=10.0, help="s: the client's socket time-out per call")
    ap.add_argument("--wait", type=float, default=180.0, help="s to wait for the service to come up")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.sock is None:
        from roplay.sim.curobo_service import SOCK

        a.sock = SOCK
    {"run": cmd_run, "table": cmd_table}[a.step](a)


if __name__ == "__main__":
    main()
