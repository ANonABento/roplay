"""Teacher episodes (roplay_episodes/1, roplay/factory/episodes/dataset.py) -> a LeRobot v3 dataset.

    python scripts/factory/episodes_to_lerobot.py --src <job>/stages/04_teacher/dataset --root <out dir> \
        --repo_id roplay/g2_teacher_pick [--include-failed] [--extras]

STUB / UNTESTED: it needs `lerobot` (0.7, as scripts/learn/abw_to_lerobot.py), which the Mac's venv does not
have; run it in the LeRobot venv (the 5090's). It mirrors abw_to_lerobot.py call for call.

By default it writes only the features an AgiBot World shard has (observation.state, action: 21-d G2 vector;
observation.images.head / wrist_left / wrist_right at the same sizes), so the output mixes with
`abw_to_lerobot.py --fps <the same fps>` output (both 10 Hz by default here: run abw_to_lerobot with --fps 10).
--extras adds observation.commanded / head_joints / gripper_effort (not in AgiBot World; drop them to mix).
Failed episodes are skipped unless --include-failed (LeRobot frames carry no outcome label; the
episodes.jsonl here keeps it).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.factory.episodes.dataset import FEATURES, SHARED_WITH_ABW, EpisodeDataset  # noqa: E402

EXTRAS = ("observation.commanded", "observation.head_joints", "observation.gripper_effort")


def lerobot_features(extras: bool) -> dict:
    keys = list(SHARED_WITH_ABW) + (list(EXTRAS) if extras else [])
    out = {}
    for k in keys:
        f = FEATURES[k]
        out[k] = {"dtype": f["dtype"], "shape": tuple(f["shape"]), "names": f["names"]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo_id", default="roplay/g2_teacher_pick")
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--vcodec", default="h264")
    a = ap.parse_args(argv)
    ds = EpisodeDataset(a.src)
    feats = lerobot_features(a.extras)
    try:
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        print("lerobot is not installed in this venv: run this in the LeRobot venv (see the docstring)", file=sys.stderr)
        return 2
    out = LeRobotDataset.create(repo_id=a.repo_id, fps=int(ds.fps), features=feats, root=a.root,
                                robot_type=ds.info["robot_type"], use_videos=True,
                                rgb_encoder=RGBEncoderConfig(vcodec=a.vcodec, g=2, crf=23))
    n = 0
    for i, e in enumerate(ds.episodes):
        if not e.get("ok") and not a.include_failed:
            continue
        ep = ds.load(i, images=True)
        for t in range(e["length"]):
            fr = {k: ep[k][t] for k in feats}
            fr["task"] = ep["task"]
            out.add_frame(fr)
        out.save_episode()
        n += 1
    out.finalize()
    print(json.dumps({"episodes": n, "of": len(ds.episodes)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
