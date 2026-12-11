"""Synthetic teleop recordings from the twin: a scripted operator stands in for the human (roplay/factory/teleop/twin.py).

    python scripts/factory/teleop_synth.py --out <folder> [--task close_box] [--seeds 0-7] [--shadows]

One raw recording per seed (one seed = one layout of the scene), in the format a recorder on the robot writes
(roplay_teleop/1), for testing the teleop route without the robot. One process, about a minute per episode on the
shared Mac with the three cameras: keep it to a handful.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.factory.episodes.lerobot21 import parse_seeds  # noqa: E402
from roplay.factory.teleop.twin import record_synthetic  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", default="close_box")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--shadows", action="store_true", help="colour images with shadows (about 2.5x the render time)")
    a = ap.parse_args(argv)
    ok = 0
    for seed in sorted(parse_seeds(a.seeds)):
        t0 = time.perf_counter()
        folder, v = record_synthetic(a.task, seed, a.out, shadows=a.shadows)
        ok += bool(v["ok"])
        print(f"{folder.name}: {'ok' if v['ok'] else 'NOT ok'} ({v['why']}{'; ' + v['note'] if v['note'] else ''}) "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    print(f"{ok} ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
