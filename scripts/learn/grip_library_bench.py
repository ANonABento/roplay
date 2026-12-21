"""Held-out check of the grip library's ranking (M1, docs/research/conveyor_saved_grips_1221.md): picks rehearsed as a
pick does (rehearse_grips, both arms, 3 tries) on tables the dreams never saw, with the library off / on / on with
the case's own item kind left out of it (a shape class it has never practised: does a like class carry over?).
TWIN ONLY.

    P=.venv/bin/python
    ROPLAY_GRIP_LIBRARY_PATH=<lib.jsonl> $P scripts/learn/grip_library_bench.py run --out results/grip_library_1221/heldout \
        --configs off on hold_kind --seeds 900000 --tables 20 --workers 8
    $P scripts/learn/grip_library_bench.py summarize results/grip_library_1221/heldout

Tables: `stationary` and `demo` at seeds from --seeds up (the dreams use seeds from 0; the scorecard's scenes are never
used). Every item of a table is a case. Per case and config: passed, tries, the first try passed, rehearse wall s.
Paired: the same case under each config (the rehearsal is deterministic for a given ranking).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("GL_BENCH_CODE") or Path(__file__).resolve().parents[2])  # (another code state: its roplay/)
sys.path.insert(0, str(ROOT))


def cases(seed0: int, n_tables: int, kinds_tables=("stationary", "demo")):
    out = []
    for k in range(n_tables):
        tab = kinds_tables[k % len(kinds_tables)]
        out.append((tab, seed0 + k))
    return out


def run_case(job):
    tab, seed, config, lib = job
    os.environ.pop("ROPLAY_GRIP_LIBRARY", None)
    os.environ.pop("ROPLAY_GRIP_LIBRARY_EXCLUDE_KINDS", None)
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "off")
    if lib:
        os.environ["ROPLAY_GRIP_LIBRARY_PATH"] = lib
    import contextlib
    import io

    from roplay.factory.tables import tables_for
    from roplay.sim.rehearse import rehearse_grips

    meas, start, _ = tables_for(seed, tab)
    rows = []
    for it in meas.items:
        if config != "off":
            os.environ["ROPLAY_GRIP_LIBRARY"] = "1"
            if config == "hold_kind":
                os.environ["ROPLAY_GRIP_LIBRARY_EXCLUDE_KINDS"] = it.kind
            else:
                os.environ.pop("ROPLAY_GRIP_LIBRARY_EXCLUDE_KINDS", None)
        t0 = time.time()
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                out = rehearse_grips(meas, it.name, start, arms=["left", "right"])
        except Exception as e:  # noqa: BLE001
            out = {"ok": False, "why": f"error: {type(e).__name__}: {e}", "tries": []}
        tr = out.get("tries") or []
        rows.append({"case": f"{tab}:{seed}:{it.name}", "kind": it.kind, "config": config, "ok": bool(out.get("ok")),
                     "tries": len(tr), "first_ok": bool(tr and tr[0].get("ok")), "grips": [t.get("grip") for t in tr],
                     "why": None if out.get("ok") else str(out.get("why"))[:200],
                     "rehearse_s": (out.get("timing") or {}).get("rehearse_s"),
                     "wall_s": round(time.time() - t0, 2)})
    return rows


def run(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = os.environ.get("ROPLAY_GRIP_LIBRARY_PATH")
    jobs = [(tab, seed, c, lib) for tab, seed in cases(a.seeds, a.tables) for c in a.configs]
    done = set()
    res_path = out / "rows.jsonl"
    if res_path.exists():
        for ln in res_path.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["case"].rsplit(":", 1)[0], r["config"]))
    jobs = [j for j in jobs if (f"{j[0]}:{j[1]}", j[2]) not in done]
    print(f"{len(jobs)} table x config jobs, {a.workers} workers, library {lib}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(run_case, jobs):
            with res_path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(" ".join(f"{r['case']}/{r['config']}:{'ok' if r['ok'] else 'no'}x{r['tries']}" for r in rows), flush=True)
    return 0


def summarize(a) -> int:
    rows = [json.loads(ln) for ln in (Path(a.out) / "rows.jsonl").read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["config"], {})[r["case"]] = r
    configs = [c for c in ("off", "on", "hold_kind") if c in by] + [c for c in by if c not in ("off", "on", "hold_kind")]
    common = set.intersection(*(set(v) for v in by.values()))
    summ = {}
    for c in configs:
        rs = [by[c][k] for k in sorted(common)]
        passed = [r for r in rs if r["ok"]]
        summ[c] = {"cases": len(rs), "passed": len(passed), "first_try_passed": sum(r["first_ok"] for r in rs),
                   "tries_per_case": round(sum(r["tries"] for r in rs) / max(1, len(rs)), 3),
                   "tries_per_passed": round(sum(r["tries"] for r in passed) / max(1, len(passed)), 3),
                   "rehearse_s_median": round(statistics.median([r["rehearse_s"] or 0 for r in rs]), 2) if rs else None,
                   "rehearse_s_mean": round(statistics.mean([r["rehearse_s"] or 0 for r in rs]), 2) if rs else None}
        if c != "off" and "off" in by:
            pairs = [(by["off"][k], by[c][k]) for k in sorted(common)]
            summ[c]["vs_off"] = {
                "won": sorted(k for k in common if by[c][k]["ok"] and not by["off"][k]["ok"]),
                "lost": sorted(k for k in common if by["off"][k]["ok"] and not by[c][k]["ok"]),
                "fewer_tries": sum(b["tries"] < o["tries"] for o, b in pairs),
                "more_tries": sum(b["tries"] > o["tries"] for o, b in pairs),
                "first_grip_changed": sum((b["grips"][:1] != o["grips"][:1]) for o, b in pairs),
                "rehearse_s_delta_mean": round(statistics.mean([(b["rehearse_s"] or 0) - (o["rehearse_s"] or 0)
                                                                for o, b in pairs]), 2)}
            from roplay.vid2sim.regress import mcnemar_p

            v = summ[c]["vs_off"]
            v["mcnemar_p"] = round(mcnemar_p(len(v["won"]), len(v["lost"])), 3)
    by_kind = {}
    for c in configs:
        for k in sorted(common):
            r = by[c][k]
            s = by_kind.setdefault(r["kind"], {}).setdefault(c, [0, 0, 0])
            s[0] += r["ok"]
            s[1] += 1
            s[2] += r["tries"]
    doc = {"summary": summ, "by_kind": {k: {c: f"{v[0]}/{v[1]} pass, {v[2] / max(1, v[1]):.2f} tries" for c, v in d.items()}
                                        for k, d in by_kind.items()}}
    print(json.dumps(doc, indent=1))
    (Path(a.out) / "summary.json").write_text(json.dumps(doc, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--configs", nargs="+", default=["off", "on", "hold_kind"])
    r.add_argument("--seeds", type=int, default=900000)
    r.add_argument("--tables", type=int, default=20)
    r.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("summarize")
    s.add_argument("out")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    raise SystemExit(main())
