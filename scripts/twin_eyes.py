"""The eyes, end to end in the twin: random tables, a phrase per table, find -> rehearse, graded against
the twin's truth (roplay/perception/eyes/twin.py). Every look is saved with its result.

    python scripts/twin_eyes.py --seeds 0-11 --out out/looks_twin
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _seeds(s: str):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--tables", default="demo", choices=("demo", "random", "cover"),
                    help="demo: laid out like the real demo; random: random_tabletop; cover: the demo layout at a "
                         "stance drawn over configs/twin_coverage.yaml (near edge, table turn, head pitch: SIM-26)")
    ap.add_argument("--scenes", nargs="*", default=None, help="scene files instead (e.g. data/robot/a1/live*/scene.yaml)")
    ap.add_argument("--target", type=int, default=None, help="item index per table (default: seed mod n)")
    ap.add_argument("--arms", default="both", help="right, left or both")
    ap.add_argument("--start", default="ready", choices=("ready", "look"),
                    help="ready: pick from pick_place's snapshot arms; look: from the look pose (arms tucked)")
    ap.add_argument("--out", default="out/looks_twin")
    args = ap.parse_args(argv)

    from roplay.perception.eyes.twin import trial

    arms = ["left", "right"] if args.arms == "both" else [args.arms]
    out = Path(args.out)
    rows = []
    if args.scenes:
        from roplay.sim.tabletop import load

        jobs = [(i, dict(meas=load(f), tag=Path(f).parent.name)) for i, f in enumerate(args.scenes)]
    else:
        jobs = [(s, dict(tables=args.tables)) for s in _seeds(args.seeds)]
    for seed, kw in jobs:
        t = trial(seed, seed if args.target is None else args.target, arms=arms, save_root=out, start_from=args.start, **kw)
        rows.append(t)
        tr = lambda r: "-" if r is None else ("PASS" if r.get("ok") else "FAIL")  # noqa: E731
        err = f"{t.pos_err * 1e3:4.1f} mm" if t.pos_err is not None else "   -   "
        size = ",".join(f"{e * 1e3:+.0f}" for e in t.size_err) if t.size_err else "-"
        print(f"{kw.get('tag') or 'seed ' + str(seed):9s} {t.phrase:24s} chose {t.chosen or '-':7s} {'right' if t.chosen_is_target else 'WRONG'}"
              f"{' ASK' if t.ask else ''}{' HIDDEN' if t.occluded else ''}{' home-flake' if t.home_flake else ''}{'' if t.bin_seen else (' BIN-UNSEEN' if t.bin_on_table else ' bin-below-view')}  pos {err}  size {size:12s} truth {tr(t.truth)}  belief {tr(t.belief)}"
              f"  real {tr(t.real)}  eyes {'ok' if t.eyes_ok else 'FAIL'}  ({t.secs:.0f} s)", flush=True)
        if t.physics:
            ph = t.physics
            print(f"      physics {ph['source']}: mass {ph.get('mass')} +- {ph.get('mass_std')} vs {ph.get('mass_truth')} "
                  f"(z {ph.get('mass_z')}), mu {ph.get('friction')} +- {ph.get('friction_std')} vs {ph.get('friction_truth')} "
                  f"(z {ph.get('friction_z')}) -> {'covered' if ph['ok'] else 'NOT covered'}", flush=True)
        for name, r in (("truth", t.truth), ("belief", t.belief), ("real", t.real)):
            if r is not None and not r.get("ok"):
                print(f"      {name}: {r.get('why')}", flush=True)
    n = len(rows)
    ok = sum(t.eyes_ok for t in rows)
    doable = [t for t in rows if t.truth.get("ok")]
    print(f"\neyes ok {ok}/{n}; on tables the arm can do ({len(doable)}): "
          f"{sum(t.eyes_ok for t in doable)}/{len(doable)} end to end; right item {sum(t.chosen_is_target for t in rows)}/{n}")
    ph = [t.physics for t in rows if t.physics]
    if ph:
        print(f"physics prior covers the truth (+-2 std): mass {sum(p.get('mass_ok', False) for p in ph)}/{len(ph)}, "
              f"friction {sum(p.get('friction_ok', False) for p in ph)}/{len(ph)}, both {sum(p['ok'] for p in ph)}/{len(ph)}")
    (out / f"summary_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps([t.__dict__ for t in rows], indent=1, default=str))
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
