"""How far the twin's grip verdict can be trusted, for one GripContact: the twin bench's can
squeeze-out edge vs the robot's, and the logged-try replay's agreement / false-success rate.

    python -m roplay.sim.calib.agreement                       # the twin as it is
    python -m roplay.sim.calib.agreement --base fit --noslip 0 --impratio 1 --mass 0.015
    python -m roplay.sim.calib.agreement --no-bench            # replay only

The robot (bench 2026-12-02) squeezes an empty can out unless its centre sits ~25-33 mm behind
the fingertips; the twin's shallow edge was ~19 mm (docs/research/sim_realism.md, sections 4-5).
A false success (twin held, robot dropped) is the dangerous error: the twin approves a grasp that
fails on the robot. The robot held only 1 of the 6 replayable can tries, so a twin that drops
everything scores 5/6: read the replay with the robot-bench line (the robot held the empty can
against the palm and the cube in the groove; a usable twin must hold those too).
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.sim.calib.bench import BENCH_FIT, EMPTY_CAN, Item, TwinBench, run_cases
from roplay.sim.g2_model import DEFAULT_GRIP, GripContact

ROBOT_EDGE_MM = (25.0, 33.0)  # robot bench: the empty can squeezed out with its centre shallower than this
DEPTHS_MM = (13, 16, 19, 22, 25, 28, 31)  # past ~33 mm the can starts inside the palm
HOLD_S = 1.0  # after the stall: how far the held item creeps along the fingers in this long


@dataclass
class BenchPoint:
    depth_mm: float
    held: bool
    stall_mm: Optional[float]
    out_mm: float  # item moved along the approach axis while closing (+ = out past the tips)
    creep_mm_s: Optional[float]  # while held: speed along the fingers over HOLD_S (+ = outward)


def bench_point(item: Item, depth_mm: float, gc: GripContact, mode: str = "ramp") -> BenchPoint:
    b = TwinBench(item, depth_mm / 1e3, gc, mode=mode)
    r = b.close(mode)
    creep = None
    if r["stall"] is not None:
        R = b.d.body("gripper_r_base_link").xmat.reshape(3, 3)
        p0 = R.T @ b.d.body("item").xpos
        b.run(HOLD_S)
        p1 = R.T @ b.d.body("item").xpos
        creep = float((p1[2] - p0[2]) * 1e3 / HOLD_S)  # the hand's +z points out past the tips
    return BenchPoint(depth_mm, r["stall"] is not None, None if r["stall"] is None else r["stall"] * 1e3,
                      r["out_mm"], creep)


def shallow_edge(points: Sequence[BenchPoint]) -> Optional[float]:
    """The shallowest depth from which every deeper point holds (None: the deepest one drops)."""
    edge = None
    for p in sorted(points, key=lambda p: -p.depth_mm):
        if not p.held:
            break
        edge = p.depth_mm
    return edge


def bench_sweep(gc: GripContact, item: Item = EMPTY_CAN, mode: str = "ramp",
                depths: Sequence[float] = DEPTHS_MM) -> List[BenchPoint]:
    return [bench_point(item, d, gc, mode) for d in depths]


@dataclass
class Score:
    edge_mm: Optional[float] = None
    bench: List[BenchPoint] = field(default_factory=list)
    replay: Dict[str, float] = field(default_factory=dict)
    replays: list = field(default_factory=list)
    cases: list = field(default_factory=list)  # bench.run_cases rows: the robot bench's 8 cases (2 held)

    def line(self) -> str:
        out = []
        if self.bench:
            held = "".join("H" if p.held else "." for p in self.bench)
            creep = [p.creep_mm_s for p in self.bench if p.creep_mm_s is not None]
            fly = max(abs(p.out_mm) for p in self.bench)
            out.append(f"edge {self.edge_mm if self.edge_mm is not None else '-':>4} mm "
                       f"(robot {ROBOT_EDGE_MM[0]:.0f}-{ROBOT_EDGE_MM[1]:.0f}) [{held}] "
                       f"creep max {max(map(abs, creep)) if creep else 0:.2f} mm/s, max move {fly:.0f} mm")
        if self.cases:
            n_held = sum(r["case"].real_stall is not None for r in self.cases)
            ok_held = sum(r["agree"] for r in self.cases if r["case"].real_stall is not None)
            out.append(f"robot bench {sum(r['agree'] for r in self.cases)}/{len(self.cases)} "
                       f"(holds what the robot held {ok_held}/{n_held})")
        if self.replay:
            s = self.replay
            out.append(f"replay agree {round(s['agree'] * s['closed'])}/{s['closed']} "
                       f"false-success {round(s['false_ok'] * s['closed'])}/{s['closed']} "
                       f"false-drop {round(s['false_miss'] * s['closed'])}/{s['closed']}")
        return "; ".join(out)


def replay_with_mass(tries, gc: GripContact, mass: Optional[float], workers: int):
    """replay.replay_all with every try's item at `mass` (None: as logged)."""
    from concurrent.futures import ProcessPoolExecutor

    from roplay.sim.calib.replay import _job, warm_reach_maps

    warm_reach_maps(gc, sorted({a for t in tries for a in t.arms}))
    jobs = [(t, gc, mass) for t in tries]
    if workers <= 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs))


def score_grip(gc: GripContact = DEFAULT_GRIP, mass: Optional[float] = None, bench: bool = True,
               replay: bool = True, kinds: Sequence[str] = ("can",), workers: int = 3,
               item: Item = EMPTY_CAN) -> Score:
    from roplay.sim.calib.replay import score
    from roplay.sim.calib.tries import load_tries

    s = Score()
    if bench:
        it = item if mass is None else dataclasses.replace(item, mass=mass)
        s.bench = bench_sweep(gc, it)
        s.edge_mm = shallow_edge(s.bench)
        s.cases = run_cases(gc)
    if replay:
        tries = [t for t in load_tries() if t.kind in kinds]
        s.replays = replay_with_mass(tries, gc, mass, workers)
        s.replay = score(s.replays)
    return s


def main(argv=None):
    from roplay.sim.calib.replay import table

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", choices=("default", "fit"), default="default",
                    help="start from the built twin's contact or bench.BENCH_FIT; the other flags override it")
    ap.add_argument("--pads", dest="pad_mesh", choices=("hull", "cad"))
    ap.add_argument("--mu", dest="pad_mu", type=float)
    ap.add_argument("--noslip", dest="noslip_iterations", type=int)
    ap.add_argument("--impratio", type=float)
    ap.add_argument("--cone", choices=("elliptic", "pyramidal"))
    ap.add_argument("--damping", dest="grip_damping", type=float)
    ap.add_argument("--mass", type=float, help="item mass (kg) on the bench and in every replay; default: "
                                               "the bench's empty can, the replays as logged")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    kw = {f.name: v for f in dataclasses.fields(GripContact) if (v := getattr(a, f.name, None)) is not None}
    gc = dataclasses.replace(BENCH_FIT if a.base == "fit" else DEFAULT_GRIP, **kw)
    s = score_grip(gc, a.mass, bench=not a.no_bench, replay=not a.no_replay, workers=a.workers)
    for p in s.bench:
        print(f"  {p.depth_mm:4.0f} mm  {'held' if p.held else 'out ':4}  stall {p.stall_mm or 0:5.1f}  "
              f"moved {p.out_mm:+5.0f} mm  creep {p.creep_mm_s if p.creep_mm_s is not None else float('nan'):+.2f} mm/s")
    if s.replays:
        print(table(s.replays))
    print(s.line())


if __name__ == "__main__":
    main()
