"""Check a LeRobot v2.1 dataset (as episodes_to_lerobot21.py writes it for RLDX-1.1) without lerobot.

    python scripts/factory/check_lerobot21.py <dir> [<dir> ...] [--no-decode] [--json]

Checks: the meta files exist; info.json's counts match episodes.jsonl / tasks.jsonl / the videos; features
(state / action float32[21] with 21 joint names, timestamp, the int64 index columns, video shape and info);
per episode the parquet columns, dtypes and shapes (when pyarrow is importable; staged npz tables otherwise),
frame_index 0..T-1, a running index, timestamps 1/fps apart; every video's decoded frame count == the episode's
length and its size == the feature's; stats.json has mean / std / min / max / q01 / q99 for state and action;
modality.json's state and action groups cover 0..21 with no gap or overlap, its videos are the video features,
and the task annotation points at task_index. Warnings: sizes RLDX-1.1 would resize, dimensions with q01 == q99,
parquet not readable here. Needs numpy + cv2 (+ pyarrow to read parquet). Exit 0 if all pass, 1 otherwise.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_lib():
    spec = importlib.util.spec_from_file_location("roplay_lerobot21", REPO / "roplay/factory/episodes/lerobot21.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--no-decode", action="store_true", help="don't decode the videos to count frames")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    L = load_lib()
    bad = 0
    for d in a.dirs:
        r = L.check_dataset(d, decode_videos=not a.no_decode)
        bad += not r["ok"]
        if a.json:
            print(json.dumps({"dir": str(d), **r}))
            continue
        print(f"{d}: {'OK' if r['ok'] else 'FAIL'}  {json.dumps(r['checked'])}")
        for e in r["errors"]:
            print(f"  ERROR {e}")
        for w in r["warnings"]:
            print(f"  warn  {w}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
