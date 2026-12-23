"""The floor watch's scorecard (roplay.runtime.navigation.floor_card): real recordings + the rendered twin, one JSON.
Run it before (and after) any change to the floor watch or the head camera model; docs/research/floor_scorecard.md.

    ROPLAY_TWIN_STALE_OK=1 python scripts/floor_scorecard.py real --out results/nav_floor/real_after.json [--workers 3]
    ROPLAY_TWIN_STALE_OK=1 python scripts/floor_scorecard.py sim  --out results/nav_floor/sim_after.json [--workers 3]
    python scripts/floor_scorecard.py compare results/nav_floor/real_before.json results/nav_floor/real_after.json

`real` replays every data/robot/**/*_watchrec_* recording (paired with its nav run when there is one); `sim` runs
floor_card.SIM_CASES. `compare` prints the two cards side by side and exits 1 if any row got worse beyond noise
(the merge gate: phantoms may not rise, detections may not fall). Mac CPU is shared: --workers 3 at most.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = os.environ.get("ROPLAY_DATA_ROBOT", str(ROOT / "data" / "robot"))
if not Path(DATA).exists() or not any(Path(DATA).glob("**/*_watchrec_*")):  # (a worktree: the main checkout's data)
    DATA = str(ROOT.parents[2] / "data" / "robot") if (ROOT.parents[2] / "data" / "robot").exists() else DATA
OFFSETS = ROOT / "results" / "nav_floor" / "offsets.json"  # recording clock offsets (align is ~60 s a run)


def _real_one(args):
    rec, nav, off, variant = args
    os.environ.setdefault("ROPLAY_TWIN_STALE_OK", "1")
    from roplay.runtime.navigation import floor_card as C

    t0 = time.time()
    r = C.replay_run(rec, nav, C.lifter_for(variant), offset=off)
    rows = r["rows"]
    return {"rec": r["rec"], "nav": r["nav"], "offset": r["offset"], "secs": round(time.time() - t0, 1),
            "floor_ms_p95": r["floor_ms_p95"], "total": C.summarize(rows), "bins": C.by_bins(rows),
            "examples": C.phantom_examples(rows), "_rows": [C.row_dict(x) for x in rows]}


def real(a) -> dict:
    from roplay.runtime.navigation import floor_card as C

    pairs = C.pair_runs(DATA)
    if a.only:
        pairs = [p for p in pairs if any(s in p[0] for s in a.only)]
    offs = json.loads(OFFSETS.read_text()) if OFFSETS.exists() else {}
    jobs = [(r, n, offs.get(os.path.basename(r)), a.variant) for r, n in pairs]
    out = {"card": "real", "variant": a.variant, "data": DATA, "runs": {}}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_real_one, jobs):
            print(f"{res['rec']}: {json.dumps(res['total'])}  ({res['secs']} s)", flush=True)
            rows = res.pop("_rows")
            out["runs"][res["rec"]] = res
            if a.rows:
                res["rows"] = rows
            if res["nav"]:
                offs[res["rec"]] = res["offset"]
    OFFSETS.parent.mkdir(parents=True, exist_ok=True)
    OFFSETS.write_text(json.dumps(offs, indent=1))
    out["total"] = C.merge_totals([r["total"] for r in out["runs"].values()])
    out["bins"] = C.merge_bins([r["bins"] for r in out["runs"].values()])
    print("TOTAL", json.dumps(out["total"]))
    return out


def sim(a) -> dict:
    from roplay.runtime.navigation import floor_card as C

    out = C.sim_card(workers=a.workers, variant=a.variant, quick=a.quick, log=lambda s: print(s, flush=True))
    print("TOTAL", json.dumps(out["total"]))
    return out


def compare(a) -> int:
    from roplay.runtime.navigation import floor_card as C

    before, after = json.loads(Path(a.before).read_text()), json.loads(Path(a.after).read_text())
    lines, worse = C.compare_cards(before, after)
    print("\n".join(lines))
    print("WORSE:" if worse else "nothing worse", *worse, sep="\n  ")
    if a.markdown:
        print(C.markdown_rows(before, after))
    return 1 if worse else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("real", "sim"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="")
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--variant", default="current", help="current | z0 (heights from z = 0: the floor watch "
                                                            "before 048ae91) | nolag (no joint latency fix)")
        if name == "real":
            p.add_argument("--only", nargs="*", default=None, help="recording name parts")
            p.add_argument("--rows", action="store_true", help="keep every tick's row in the JSON")
        else:
            p.add_argument("--quick", action="store_true", help="a subset of the cases (tests)")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--markdown", action="store_true", help="also the per-run / per-case table (the doc's)")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        return compare(a)
    a.workers = max(1, min(3, a.workers))
    out = real(a) if a.cmd == "real" else sim(a)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
