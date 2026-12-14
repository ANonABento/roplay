"""Teacher episodes (roplay_episodes/1) -> a LeRobot v2.1 dataset for RLDX-1.1 (roplay/factory/episodes/lerobot21.py).

    python scripts/factory/episodes_to_lerobot21.py --src <job>/stages/04_teacher/dataset --out <dir>
        [--success teacher|state|both] [--include-failed]
        [--holdout-seeds 20-29] [--holdout-frac 0.1 --split-seed 0]
        [--image-size 192x320 | source] [--image-fit squash|crop] [--video auto|copy|reencode]
        [--parquet require|stage] [--crf 18] [--gop 2] [--overwrite] [--no-check]

    python scripts/factory/episodes_to_lerobot21.py --finish-parquet <dir> [<dir>_heldout]   (numpy + pyarrow only)

Successful episodes only unless --include-failed (success label: the teacher's own `ok` by default; `state` =
the factory gate's state check; `both`). Held-out seeds go to <out>_heldout. All three cameras at 192x320 by
default (RLDX-1.1 keeps that size as is); `source` keeps the recorded sizes. Videos already at the size are copied.
Depth is dropped. Runs the checker (check_lerobot21.py) on what it wrote.

Parquet needs pyarrow. Where it is missing (this Mac), `--parquet stage` writes everything else plus the tables
as npz, and `--finish-parquet <dir>` turns them into parquet where pyarrow is (the training laptop).
Exit: 0 written and checked, 1 the check found errors, 2 pyarrow missing (with --parquet require).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_lib():
    """roplay/factory/episodes/lerobot21.py by path: it needs only numpy (+ pyarrow, cv2 where used), not the
    roplay package's other dependencies, so --finish-parquet / the checker run in any venv with numpy + pyarrow."""
    sys.path.insert(0, str(REPO))  # (re-encoding to another size imports roplay.factory.episodes.recorder)
    spec = importlib.util.spec_from_file_location("roplay_lerobot21", REPO / "roplay/factory/episodes/lerobot21.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    L = load_lib()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--finish-parquet", type=Path, nargs="+", metavar="DIR")
    ap.add_argument("--success", default="teacher", choices=L.SUCCESS_LABELS)
    ap.add_argument("--include-failed", action="store_true", help="keep failed episodes too (not for training)")
    ap.add_argument("--holdout-seeds", default="", help="table seeds held out, e.g. 20-29,35")
    ap.add_argument("--holdout-frac", type=float, default=0.0, help="hold out this share of the seeds")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--image-size", default="192x320", help="HxW for all cameras, or 'source'")
    ap.add_argument("--image-fit", default="squash", choices=("squash", "crop"))
    ap.add_argument("--video", default="auto", choices=("auto", "copy", "reencode"))
    ap.add_argument("--parquet", default="require", choices=("require", "stage"))
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--gop", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args(argv)

    if a.finish_parquet:
        try:
            for d in a.finish_parquet:
                print(json.dumps({"dir": str(d), **L.finish_parquet(d)}))
        except L.ParquetUnavailable as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        dirs = a.finish_parquet
    else:
        if not a.src or not a.out:
            ap.error("--src and --out are needed (or --finish-parquet DIR)")
        size = None if a.image_size in ("source", "") else tuple(int(x) for x in a.image_size.lower().split("x"))
        try:
            rep = L.convert(a.src, a.out, success=a.success, include_failed=a.include_failed,
                            holdout_seeds=L.parse_seeds(a.holdout_seeds), holdout_frac=a.holdout_frac,
                            split_seed=a.split_seed, image_size=size, image_fit=a.image_fit, video=a.video,
                            parquet=a.parquet, crf=a.crf, gop=a.gop, overwrite=a.overwrite)
        except L.ParquetUnavailable as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        print(json.dumps(rep, indent=1))
        dirs = [Path(rep["train"]["out"])] + ([Path(rep["heldout"]["out"])] if rep["heldout"] else [])
    if a.no_check:
        return 0
    bad = 0
    for d in dirs:
        c = L.check_dataset(d)
        print(json.dumps({"check": str(d), **c}, indent=1))
        bad += not c["ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
