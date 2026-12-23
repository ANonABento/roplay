"""Record planner teacher episodes in the twin (roplay/factory/episodes) and optionally replay them.

    python scripts/factory/teacher_episodes.py --out /tmp/ds --episodes 3 [--seed0 0] [--tables random|demo]
        [--no-cameras] [--no-depth] [--no-shadows] [--fps 10] [--torso] [--image-size 192x320]
        [--image-fit squash|crop] [--replay] [--fresh]

Prints one line per episode (ok / label, frames, wall s, render s, bytes) and a JSON summary; --replay
replays each episode open-loop and prints the gap (roplay/factory/episodes/replay.py). Keep it small on the
shared Mac (a handful of episodes).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.factory.episodes.dataset import EpisodeDataset  # noqa: E402
from roplay.factory.episodes.replay import replay_episode  # noqa: E402
from roplay.factory.episodes.teacher import record_teacher_episodes  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--tables", default="demo", choices=("random", "demo"))
    ap.add_argument("--items-per-seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-shadows", action="store_true", help="colour images without shadows (faster)")
    ap.add_argument("--torso", action="store_true", help="let the torso lean / change its crouch per item")
    ap.add_argument("--image-size", default=None,
                    help="HxW for all three colour cameras (default: head 200x320, wrists 264x320); 192x320 fits RLDX-1.1")
    ap.add_argument("--image-fit", default="squash", choices=("squash", "crop"))
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(argv)

    def show(e):
        j = (e.get("judge") or {}).get("ok")
        print(f"ep {e['episode_index']:3d} seed {e['seed']:3d} {e['item']:14s} {'OK  ' if e['ok'] else 'FAIL'} "
              f"state {'ok ' if j else 'no ' if j is not None else '?  '}"
              f"{e['label'][:40]:40s} frames {e['length']:4d} sim {e['duration_s']:6.1f}s wall {e['wall_s']:6.1f}s "
              f"render {e['render_s']:5.1f}s {e['bytes'] / 1e6:6.2f} MB", flush=True)

    s = record_teacher_episodes(a.out, episodes=a.episodes, seed0=a.seed0, tables=a.tables,
                                items_per_seed=a.items_per_seed, fps=a.fps, cameras=not a.no_cameras,
                                depth=not a.no_depth, shadows=not a.no_shadows, torso=a.torso, fresh=a.fresh,
                                image_size=a.image_size, image_fit=a.image_fit,
                                progress=show)
    print(json.dumps(s, indent=1))
    if a.replay:
        ds = EpisodeDataset(a.out)
        for i in range(len(ds)):
            print(json.dumps(replay_episode(ds, i)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
