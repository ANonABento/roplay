"""The navigation scorecard: one command that scores the whole nav stack (roplay.runtime.navigation.nav_card;
docs/research/nav_scorecard.md) -- every recorded robot follow run through today's follow loop (follow_shadow) and the
twins (smooth_twin incl. the doorway scenes under ROPLAY_NAV_TIGHT=1, room1_twin T1-T3, replan_twin) -- against the
pass bars and a baseline card (the gate: no metric worse beyond noise).

    python scripts/nav_scorecard.py --label baseline_1217                       # everything (~25 min, 3 workers)
    python scripts/nav_scorecard.py --label quick --env ROPLAY_GAZE_QUICK_START=1 --base results/nav_scorecard/baseline_1217.json
    python scripts/nav_scorecard.py --label x --only real --merge results/nav_scorecard/baseline_1217.json   # real only
    python scripts/nav_scorecard.py --label robot_1218 --only real --day nav_1218   # a robot morning's new recordings

Writes results/nav_scorecard/<label>.json and prints the table. ROPLAY_NAV_GAZE=1 is set for the real replays (the
robot's follow runs with the gaze head) unless --env says otherwise. Exit 0 / 1: the gate passes / fails (no --base: 0).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SECTIONS = ("real", "smooth", "room1", "replan")


def _real_star(job):
    from roplay.runtime.navigation import nav_card as C

    run, root, env = job
    t = time.perf_counter()
    try:
        r = C.run_real(run, root, env)
    except Exception as e:  # noqa: BLE001 -- one bad recording doesn't take the card down: it shows as an error
        import traceback

        r = {"run": run.name, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    r["wall_s"] = round(time.perf_counter() - t, 1)
    return r


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v[:6]) + (" ..." if len(v) > 6 else "") + "]"
    return str(v)


def table(rows) -> str:
    out = [f"{'metric':34s} {'bar':28s} {'base':>18s} {'new':>18s}  pass  worse"]
    for r in rows:
        p = "-" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
        out.append(f"{r['key']:34s} {r['bar'][:28]:28s} {_fmt(r['base'])[:18]:>18s} {_fmt(r['new'])[:18]:>18s}  "
                   f"{p:4s}  {'WORSE' if r['worse'] else ''}")
    return "\n".join(out)


def main(argv=None) -> int:
    from roplay.runtime.navigation import nav_card as C

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", default=None, help="the baseline card to compare with (the gate)")
    ap.add_argument("--merge", default=None, help="a card whose sections fill the ones not run here (--only)")
    ap.add_argument("--only", default=",".join(SECTIONS))
    ap.add_argument("--env", nargs="*", default=[], help="K=V set for every replay and twin")
    ap.add_argument("--runs", default="", help="real runs by name (default all)")
    ap.add_argument("--scenes", default="", help="smooth_twin scenes (default all)")
    ap.add_argument("--seeds", type=int, default=2, help="smooth_twin seeds")
    ap.add_argument("--room-seeds", type=int, default=4, help="room1 seeds, each default + tight")
    ap.add_argument("--replan-seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--data", default=None)
    ap.add_argument("--day", default="", help="another day's recordings (robot/<day>: follow runs paired with their "
                                             "watch recordings automatically; default the 12-18 set)")
    ap.add_argument("--rows", action="store_true", help="also save the replayed ticks (results/nav_scorecard/<label>_rows/)")
    a = ap.parse_args(argv)
    only = set(s for s in a.only.split(",") if s)
    env = dict(kv.split("=", 1) for kv in a.env)
    env.setdefault("ROPLAY_NAV_GAZE", "1")
    os.environ.update(env)  # (the workers inherit it)
    workers = max(1, min(3, a.workers))  # (the shared Mac: at most 3)
    out_dir = ROOT / "results" / "nav_scorecard"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        git = ""
    card = {"label": a.label, "git": git, "env": env, "when": time.strftime("%Y-%m-%d %H:%M"), "real_runs": [],
            "real": None, "twin": {}}
    merged = json.loads(Path(a.merge).read_text()) if a.merge else None
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        if "real" in only:
            root = C.data_root(a.data, a.day or C.DAY)
            names = set(s for s in a.runs.split(",") if s)
            runs = C.discover(root, a.day) if a.day else C.RUNS
            jobs = [(r, root, env) for r in runs if not names or r.name in names]
            futs["real"] = [ex.submit(_real_star, j) for j in jobs]
        if "smooth" in only:
            futs["smooth"] = [ex.submit(C.run_smooth, j) for j in
                              C.smooth_jobs(a.seeds, [s for s in a.scenes.split(",") if s] or None)]
        if "room1" in only:
            futs["room1"] = [ex.submit(C.run_room1, (s, t)) for t in (False, True) for s in range(a.room_seeds)]
        if "replan" in only:
            from roplay.runtime.navigation.replan_twin import scenes as rscenes

            futs["replan"] = [ex.submit(C.run_replan, (n, c, s)) for n in rscenes() for c in ("base", "planner")
                              for s in range(a.replan_seeds)]
        res = {}
        for k, fs in futs.items():
            res[k] = []
            for f in fs:
                try:
                    res[k].append(f.result())
                except Exception as e:  # noqa: BLE001
                    res[k].append({"error": f"{type(e).__name__}: {e}"})
            print(f"[card] {k}: {len(res[k])} done at {time.time() - t0:.0f} s", flush=True)
    if "real" in res:
        runs = res["real"]
        if a.rows:
            rd = out_dir / f"{a.label}_rows"
            rd.mkdir(exist_ok=True)
            for r in runs:
                if "_rows" in r:
                    (rd / f"{r['run']}.json").write_text(json.dumps(r["_rows"]))
        for r in runs:
            r.pop("_rows", None)
        card["real_runs"] = runs
        card["real"] = C.summarise_real([r for r in runs if "error" not in r])
        card["real"]["errors"] = [r["run"] + ": " + r["error"] for r in runs if "error" in r]
    elif merged:
        card["real_runs"], card["real"] = merged.get("real_runs", []), merged.get("real")
    smooth_rows = [r for r in res.get("smooth", []) if "error" not in r]
    room_rows = [r for r in res.get("room1", []) if "error" not in r]
    replan_rows = [r for r in res.get("replan", []) if "error" not in r]
    card["twin"] = C.summarise_twins(smooth_rows, room_rows, replan_rows)
    card["twin_errors"] = [r["error"] for k in ("smooth", "room1", "replan") for r in res.get(k, []) if "error" in r]
    if merged:
        for k in ("smooth", "smooth_scenes", "room1", "replan", "replan_scenes"):
            if k not in card["twin"] and k in merged.get("twin", {}):
                card["twin"][k] = merged["twin"][k]
    card["twin_room1_runs"] = room_rows or (merged or {}).get("twin_room1_runs", [])
    card["wall_s"] = round(time.time() - t0, 1)
    base = json.loads(Path(a.base).read_text()) if a.base else None
    rows = C.compare(base, card)
    ok, bad = C.gate(rows)
    card["compare"] = {"base": a.base, "rows": rows, "gate_pass": ok if base else None, "worse": bad}
    (out_dir / f"{a.label}.json").write_text(json.dumps(card, indent=1, default=str))
    print(table(rows))
    for r in card["real_runs"]:
        if "shadow" in r:
            s, lg = r["shadow"], r["logged"]
            print(f"  {r['run']:15s} open {s['open_ticks']:4d}  follow {_fmt(s['following_open'])} (as run "
                  f"{_fmt(lg['following_open'])})  cmd/des {_fmt(s['cmd_desire_open'])} (as run "
                  f"{_fmt(lg['cmd_desire_open'])})  srch {_fmt(s['searching'])}  turn {s['turn_holds']}+{s['turn_holds_cable']}c"
                  f"  obst {s['obstacle_holds']}  jumps {s['track_jumps']}  gaze-start max {s['gaze_start_max_s']} s")
        elif "error" in r:
            print(f"  {r['run']:15s} ERROR {r['error']}")
    print(f"[card] {out_dir / (a.label + '.json')}  ({card['wall_s']:.0f} s)"
          + ("" if base is None else f"  gate: {'PASS' if ok else 'FAIL ' + ', '.join(bad)}"))
    return 0 if base is None or ok else 1


if __name__ == "__main__":
    sys.exit(main())
