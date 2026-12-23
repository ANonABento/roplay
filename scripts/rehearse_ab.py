"""Paired A/B of the scorecard's L2 rehearsals (docs/research/rehearse_speed_1212.md): every case run once with code A
and once with code B, the two runs of a case next to each other in the queue (which goes first alternates), each in a
fresh process and called as stage_sweep.py rehearse calls it (both arms, 3 tries, workers off), --workers at a time.
Writes one jsonl row per run: case, code label, secs, the result's fingerprint (verdict, why, hits, grip, drop, tries,
the gate's clearances, sim time, grips tried, grip geometry, slip risk) and its hash. A and B are checkouts (an export
of each, data/ and third_party/ linked in, as scorecard.py --code takes). Take the Mac sweep lock around it.
usage: python scripts/rehearse_ab.py --looks out/scorecard/sweeps/<state>/eyes --a before=DIR --b after=DIR \
           --out ab.jsonl [--workers 3] [--cases 'L01_00:coke can,...']"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def fp(r):
    c = {k: v for k, v in (r.get("clearance") or {}).items() if k != "cost_s"}  # (cost_s: wall time)
    g = lambda x: ((r.get(x) or {}).get("data") or {})  # noqa: E731
    return dict(ok=r.get("ok"), why=str(r.get("why")), hits=r.get("hits"), grip=g("pick").get("grip"),
                drop=g("drop").get("spot"), tries=r.get("tries"), clearance=c, t_sim_s=r.get("t_sim_s"),
                grips=[[x.get("grip"), x.get("result")] for x in r.get("grips") or []],
                geom=g("pick").get("grip_geom"), slip=r.get("slip_risk"))


def one(job):
    label, code, d, item, oid = job
    sys.path.insert(0, code)
    sys.path.insert(0, code + "/scripts")
    os.environ["PYTHONPATH"] = code
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "off")
    from stage_sweep import _contact
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    import roplay
    assert str(Path(roplay.__file__).resolve()).startswith(str(Path(code).resolve())), roplay.__file__
    st = json.loads((Path(d) / "stages.json").read_text())
    t0 = time.perf_counter()
    try:
        with _contact("built"):
            r = rehearse_grips(load(Path(d) / "scene.yaml"), oid, st["joints"], arms=["left", "right"], torso=None)
        f = json.loads(json.dumps(fp(r), default=str))
        timing = json.loads(json.dumps(r.get("timing"), default=str))
    except Exception as e:  # noqa: BLE001
        f, timing = dict(ok=False, why=f"error: {type(e).__name__}: {e}"), None
    secs = time.perf_counter() - t0
    return dict(case=f"{st['name']}:{item}", code=label, secs=round(secs, 2), fp=f,
                hash=hashlib.sha1(json.dumps(f, sort_keys=True).encode()).hexdigest()[:12], timing=timing)


def main():
    import multiprocessing as mp
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--looks", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    codes = [tuple(x.split("=", 1)) for x in (a.a, a.b)]
    want = set(x for x in a.cases.split(",") if x)
    cases = []
    for sj in sorted(Path(a.looks).glob("*/stages.json")):
        d = sj.parent
        st = json.loads(sj.read_text())
        if not (d / "scene.yaml").exists() or (st["stages"].get("twin") or {}).get("bin") == "absent":
            continue
        scene = yaml.safe_load((d / "scene.yaml").read_text())
        names = {i["name"] for i in scene.get("items", [])}
        todo = st.get("key_items") or {n: n for n in sorted(names)}
        for item, oid in todo.items():
            if oid in names and (not want or f"{st['name']}:{item}" in want):
                cases.append((str(d), item, oid))
    jobs = []
    for k, (d, item, oid) in enumerate(cases):
        pair = [(lab, code, d, item, oid) for lab, code in codes]
        jobs += pair if k % 2 == 0 else pair[::-1]
    print(f"{len(cases)} cases, {len(jobs)} runs, {a.workers} workers", flush=True)
    os.environ.pop("PYTHONPATH", None)
    t0 = time.time()
    with open(a.out, "w") as fo, mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, jobs):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{r['code']:7s} {r['case']:40s} {r['secs']:6.1f} s {'PASS' if r['fp'].get('ok') else 'FAIL'} {r['hash']}",
                  flush=True)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
