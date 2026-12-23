#!/usr/bin/env python3
"""Job sets for the nav sim bench (roplay.runtime.navigation.simbench_jobs): train / dev / the frozen test set / the
real-room twins / the failure bank, written as job files nav_simbench.py runs (`--jobs`).

    python scripts/nav_simsets.py freeze test_v1 --n 300 --workers 3      # once: results/nav_simbench/sets/test_v1.json
    python scripts/nav_simsets.py jobs test_v1 --out /tmp/jobs.json        # a frozen set's jobs (warns if the generator moved)
    python scripts/nav_simsets.py jobs dev --n 60 --out /tmp/dev.json      # dev seeds (or train)
    python scripts/nav_simsets.py jobs real --out /tmp/real.json           # map 4 / room1 twins
    python scripts/nav_simsets.py jobs bank --kinds real_bug --out /tmp/bank.json   # the failure bank, to re-run
    python scripts/nav_simsets.py bank-add out/bench.json                  # every failing row into the bank
    python scripts/nav_simsets.py bank                                     # the bank by kind / cause
    python scripts/nav_simsets.py bank-reclass out/bench.json              # classify() again on the rows that banked
    python scripts/nav_simsets.py check test_v1                            # exit 1 if the generator moved since frozen
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _freeze(J, a) -> int:
    s = J.freeze(a.name, a.n, workers=a.workers, extra=J.real_jobs(a.real) if a.real else ())
    print(f"{a.name}: {s['n']} jobs ({s['dropped']} drawn and dropped: no door / one room / no room), generator "
          f"{s['generator']['hash']} -> {J.SETS_DIR / (a.name + '.json')}")
    print(Counter(f"{x['task']}/{x['source']}" for x in s["jobs"]))
    return 0


def _jobs(J, a) -> int:
    tasks = [t for t in a.tasks.split(",") if t] or None
    if a.set in ("train", "dev"):
        jobs = J.set_jobs(a.set, a.n, tasks=tasks, start=a.start)
    elif a.set == "real":
        jobs = J.real_jobs()
    elif a.set == "bank":
        jobs = J.bank_jobs(kinds=[k for k in a.kinds.split(",") if k] or None)
    else:
        s = J.load_set(a.set)
        moved = J.check_frozen(s)
        if moved:
            print(f"WARNING: {s['name']} was frozen on another generator: {'; '.join(moved)}", file=sys.stderr)
        jobs = [x for x in s["jobs"] if tasks is None or x["task"] in tasks]
    Path(a.out).write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} jobs -> {a.out}")
    return 0


def _bank_add(J, a) -> int:
    n = 0
    for p in a.runs:
        d = json.loads(Path(p).read_text())
        n += J.bank_add(d.get("rows", []), source=Path(p).name)
    print(f"{n} new failures -> {J.BANK}")
    return 0


def _bank_reclass(J, a) -> int:
    rows = [r for p in a.files for r in json.loads(Path(p).read_text()).get("rows", [])]
    print(J.bank_reclassify(rows))
    return 0


def _bank(J, a) -> int:
    es = J.bank_read()
    print(f"{len(es)} failures in {J.BANK}")
    print(Counter(e["kind"] for e in es))
    for e in es[-40:]:
        jb = e["job"]
        print(f"  {e['kind']:20s} {jb.get('task')}/{jb.get('source')}:{jb.get('seed')} {jb.get('station', '')} "
              f"r{jb.get('repeat', 0)}  {e['cause'][:110]}")
    return 0


def _check(J, a) -> int:
    moved = J.check_frozen(J.load_set(a.set))
    print("same generator" if not moved else "; ".join(moved))
    return 1 if moved else 0


def main(argv=None) -> int:
    from roplay.runtime.navigation import simbench_jobs as J

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("name")
    f.add_argument("--n", type=int, default=300)
    f.add_argument("--workers", type=int, default=3)
    f.add_argument("--real", type=int, default=0, help="also put this many room1real seeds (x3 tasks) in")
    j = sub.add_parser("jobs")
    j.add_argument("set", help="a frozen set's name / path, train, dev, real or bank")
    j.add_argument("--n", type=int, default=60)
    j.add_argument("--start", type=int, default=0)
    j.add_argument("--tasks", default="")
    j.add_argument("--kinds", default="", help="bank: only these kinds (real_bug,impossible_scene,...)")
    j.add_argument("--out", required=True)
    b = sub.add_parser("bank-add")
    b.add_argument("runs", nargs="+")
    sub.add_parser("bank")
    rc = sub.add_parser("bank-reclass")
    rc.add_argument("files", nargs="+")
    c = sub.add_parser("check")
    c.add_argument("set")
    a = ap.parse_args(argv)
    return {"freeze": _freeze, "jobs": _jobs, "bank-add": _bank_add, "bank": _bank, "bank-reclass": _bank_reclass,
            "check": _check}[a.cmd](J, a)


if __name__ == "__main__":
    raise SystemExit(main())
