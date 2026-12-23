"""N9 in the twin (docs/research/navigation_plan_1212.md §9): demo 2's first action by voice, "a ginger ale from the
drink shelf" = go_to(the drink shelf) + the dock + the shelf drink (roplay.sim.shelf_drink), graded by demo 2's own
twin grader (roplay.sim.grader.TwinGrader, as scripts/grade_twin.py --scenario shelf).

What is checkpoint 2's here, on top of the shelf drink session:
- **The place as said.** "the drink shelf" is no station name: the table session's go_to takes only its stations (an
  enum: "No place 'the drink shelf'"). `place_words` resolves the words through the venue's places (`nav_lane.
  venue_places`, session.yaml `nav.place_aliases`: loose, never guessed) before the toolbox's check; an unknown place
  is still refused with the toolbox's own list.
- **The speed setting.** The twin base drives at the navigation setting (`base_limits.Limits.named`: our 0.3 m/s
  ceiling by default, the vendor's 0.7 m/s), so both are graded and timed.
The drive, the arms' carry and the LiDAR dock at the wire shelf are the twin's trip (`trip.go_to_station`, the shelf
drink's `dock_tucked`); the pick, the carry to the counter and the hand-over the shelf drink's own.

    python -m roplay.runtime.navigation.n9_twin --seeds 0-9 --personas rookie --speeds ceiling,vendor [--jobs 10]
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

from roplay.orchestrator.decider import Decision as D
from roplay.orchestrator.decider import ScriptedDecider
from roplay.runtime.navigation.base_limits import SPEEDS, Limits

LINE = "A ginger ale from the drink shelf, please."
PLACE = "the drink shelf"
PLACE_ARGS = {"go_to": "place", "look": "place"}  # the table toolbox's tools that take a station


def place_words(tb, places) -> None:
    """The toolbox's go_to / look take a place as said: resolved through `places` to a station before its own check."""
    inner = tb.call

    def call(name, args=None):
        args = dict(args or {})
        key = PLACE_ARGS.get(name)
        if key and key in args:
            known = tb.choices("place") or []
            if args[key] not in known:
                p = places.resolve(str(args[key]))
                if p is not None and p.name in known:
                    args[key] = p.name
        return inner(name, args)
    tb.call = call


def plan(persona: str) -> List[D]:
    from roplay.sim.shelf_drink import FIRST, GREETING

    return [D(GREETING[persona], "order", {"items": FIRST}), D("", "go_to", {"place": PLACE}),
            D("", "fetch", {"item": FIRST}), D("Here you go!", "hand_over", {}), D("")]


def expect(persona: str):
    from roplay.sim.grader import Expect
    from roplay.sim.shelf_drink import FIRST

    return Expect(served={FIRST}, persona=persona)


def session(seed: int, persona: str, speed: str):
    from roplay.sim import shelf_drink as sd
    from roplay.social import nav_lane
    from roplay.social.speech_sight import load_session_config

    s = sd.shelf_session(seed, persona, [(0.0, LINE)], ScriptedDecider(plan(persona)))
    lim = Limits.named(speed)
    s.robot.base_speed, s.robot.base_turn = lim.vx, lim.wz
    cfg = load_session_config()
    place_words(s.brain.tb, nav_lane.venue_places(s.robot.venue, cfg["nav"]["place_aliases"]))
    return s


def run(seed: int, persona: str, speed: str) -> Dict:
    from roplay.sim.grader import TwinGrader

    s = session(seed, persona, speed)
    g = TwinGrader(s)
    t0 = time.time()
    try:
        s.run()
        err = ""
    except Exception as e:  # a crash is a failed run, not a crashed sweep (grade_twin.run)
        err = f"{type(e).__name__}: {e}"
    res = g.grade(expect(persona))
    log = s.brain.tb.log
    go = next((r for r in log if r.tool == "go_to"), None)
    served = next((r for r in log if r.tool == "hand_over"), None)
    problems = [f"{r.tool} [{r.status}]: {r.say}"[:200] for r in log if r.status in ("failed", "refused")]
    return {"seed": seed, "persona": persona, "speed": speed, "ok": res.ok and not err, "failed": res.failed(),
            "error": err, "problems": problems,
            "go_to": {"args": go.args, "status": go.status, "s": round(go.t_end - go.t_start, 1)} if go else None,
            "at_shelf_s": round(go.t_end, 1) if go else None,
            "served_s": round(served.t_end, 1) if served and served.status == "done" else None,
            "sim_s": round(s.robot.now(), 1), "wall_s": round(time.time() - t0, 1)}


def _run_job(args) -> Dict:
    return run(*args)


def _seeds(text: str) -> List[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--personas", default="rookie")
    ap.add_argument("--speeds", default=",".join(SPEEDS))
    ap.add_argument("--out", default="")
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel (processes; each run is single-threaded)")
    a = ap.parse_args(argv)
    todo = [(s, p, sp) for sp in a.speeds.split(",") for p in a.personas.split(",") for s in _seeds(a.seeds)]
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(_run_job, todo))
    else:
        rows = [run(*t) for t in todo]
    summary = {}
    for sp in a.speeds.split(","):
        rs = [r for r in rows if r["speed"] == sp]
        ok = [r for r in rs if r["ok"]]
        med = lambda k: sorted(r[k] for r in ok)[len(ok) // 2] if ok else None  # noqa: E731
        summary[sp] = {"pass": len(ok), "n": len(rs), "at_shelf_s_median": med("at_shelf_s"),
                       "served_s_median": med("served_s")}
        print(f"{sp}: {len(ok)}/{len(rs)} pass; words -> docked at the shelf {summary[sp]['at_shelf_s_median']} s, "
              f"-> served {summary[sp]['served_s_median']} s (twin, medians of passes)")
        for r in rs:
            print(f"  seed {r['seed']} {r['persona']:8s} {'PASS' if r['ok'] else 'FAIL'} go_to {r['go_to']} "
                  f"shelf {r['at_shelf_s']} s served {r['served_s']} s {r['error'][:80]} {'; '.join(r['problems'])[:160]} "
                  f"{'' if r['ok'] else r['failed']}")
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summary, "runs": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
