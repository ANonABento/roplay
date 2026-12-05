"""AgiBot World G2 pick-and-place steps -> a LeRobot (v3) dataset for VLA fine-tuning.

    python scripts/learn/abw_to_lerobot.py --meta <shard meta dir> --raw <shard data dir> \
        --episodes 0-59 --root <out dir> --repo_id roplay/g2_pick_bin [--fps 15]

Runs in the LeRobot venv (lerobot 0.7). One output episode per pick-and-place cycle (one or two
items: the operators often pick with both hands, turn the waist to the bin, place both): frames from
the first pick's start to the last place's end, task = "Pick up the <item> [and the <item>] and put
it/them into the trash can." (the place step's destination).

Features (all from the raw shard; nothing is invented):
  observation.images.head / .wrist_left / .wrist_right   top_head 320x200, hand_* 320x264
  observation.state  (21) arm joints 14 (left 7, right 7), grippers 2 (0 open .. 1 closed),
                          waist 5
  action             (21) the same, commanded (action/joint/position, action/*_effector, waist)
The gripper is rescaled from the data's 0 .. -0.91 to 0 .. 1 (closed) so it reads the same as any
other gripper; our robot's command is 0 closed .. -0.785 open, mapped at deploy time.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.learn import abw  # noqa: E402

CAMS = {"head": ("top_head", (200, 320)), "wrist_left": ("hand_left", (264, 320)), "wrist_right": ("hand_right", (264, 320))}
CLOSED = -0.91


def vec(st, f, prefix, f_eff):
    j = st[:, f[f"{prefix}/joint/position"]]
    g = np.stack([st[:, f_eff[0]], st[:, f_eff[1]]], 1) / CLOSED
    w = st[:, f[f"{prefix}/waist/position"]]
    return np.concatenate([j, np.clip(g, 0, 1), w], 1).astype(np.float32)


def decode(path: Path, size_hw, keep):
    import av
    from PIL import Image
    out = {}
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i > keep[-1]:
                break
            if i in keep:
                out[i] = np.asarray(Image.fromarray(fr.to_ndarray(format="rgb24")).resize(size_hw[::-1], Image.BILINEAR))
    return out


def _is_place(t):
    sk = (t.get("skill") or "").lower()
    return sk.startswith("place") or bool(re.search(r"\b(puts?|places?)\b", t.get("instruction", ""), re.I))


def pairs(info):
    """(episode, start, end, task, arms) per pick-and-place cycle: from a pick to the place that
    puts the last picked item down (the G2 operators often pick with both hands, turn, then place
    both), so a cycle holds one or two items."""
    out = []
    for ep, segs in (info.get("instruction_segments") or {}).items():
        segs = sorted(segs or [], key=lambda s: s.get("start_frame_index", 0))
        items, arms, start, dest, placed = [], [], None, None, 0
        for s in segs:
            if abw.is_pick(s):
                if start is None:
                    start = int(s["start_frame_index"])
                items.append(abw.item_phrase(s["instruction"]))
                arms.append(abw.arm_of(s["instruction"]))
            elif start is not None and _is_place(s):
                placed += 1
                m = re.search(r"\b(?:into|in|on|onto)\s+(?:the\s+)?(.+?)\.?$", s.get("instruction", ""))
                dest = m.group(1) if m else dest
                if placed >= len(items):
                    what = " and the ".join(items)
                    task = f"Pick up the {what} and put {'it' if len(items) == 1 else 'them'} {'into the ' + dest if dest else 'away'}."
                    out.append((int(ep), start, int(s["end_frame_index"]), task, "+".join(a or "?" for a in arms)))
                    items, arms, start, dest, placed = [], [], None, None, 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--episodes", default="0-59")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo_id", default="roplay/g2_pick_bin")
    ap.add_argument("--fps", type=int, default=15, help="output rate (the data is 30 Hz; every 2nd frame at 15)")
    ap.add_argument("--max_eps", type=int, default=10**9)
    ap.add_argument("--vcodec", default="h264", help="h264 encodes ~5x faster than LeRobot's default libsvtav1")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info = json.load(open(a.meta / "meta/info.json"))
    f, fa = abw.fields(info), abw.fields(info, "action")
    names = [f"{s}_arm_j{i}" for s in ("left", "right") for i in range(1, 8)] + ["left_gripper", "right_gripper"] + [f"waist_{i}" for i in range(5)]
    feats = {"observation.state": {"dtype": "float32", "shape": (21,), "names": names},
             "action": {"dtype": "float32", "shape": (21,), "names": names}}
    for k, (_, hw) in CAMS.items():
        feats[f"observation.images.{k}"] = {"dtype": "video", "shape": (hw[0], hw[1], 3), "names": ["height", "width", "channels"]}
    from lerobot.configs.video import RGBEncoderConfig
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=a.fps, features=feats, root=a.root, robot_type="agibot_g2", use_videos=True,
                               rgb_encoder=RGBEncoderConfig(vcodec=a.vcodec, g=2, crf=23))
    lo, hi = map(int, a.episodes.split("-"))
    step = max(1, round(30 / a.fps))
    n_out, tasks = 0, {}
    for ep, st0, en, task, arm in pairs(info):
        if not (lo <= ep <= hi) or n_out >= a.max_eps:
            continue
        p = a.raw / f"data/chunk-000/episode_{ep:06d}.parquet"
        if not p.exists():
            continue
        t = pq.read_table(p)
        st = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
        ac = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
        en = min(en, len(st) - 1)
        keep = list(range(st0, en + 1, step))
        if len(keep) < 10:
            continue
        S = vec(st, f, "state", (f["state/left_effector/position"][0], f["state/right_effector/position"][0]))
        A = vec(ac, fa, "action", (fa["action/left_effector/position"][0], fa["action/right_effector/position"][0]))
        imgs = {}
        ok = True
        for k, (cam, hw) in CAMS.items():
            vp = a.raw / f"videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4"
            if not vp.exists():
                ok = False
                break
            imgs[k] = decode(vp, hw, keep)
        if not ok or any(len(v) < len(keep) for v in imgs.values()):
            continue
        for i in keep:
            fr = {"observation.state": S[i], "action": A[i], "task": task}
            for k in CAMS:
                fr[f"observation.images.{k}"] = imgs[k][i]
            ds.add_frame(fr)
        ds.save_episode()
        n_out += 1
        tasks[task] = tasks.get(task, 0) + 1
        print(f"ep {ep} frames {st0}-{en} -> {len(keep)} | {task}", flush=True)
    ds.finalize()
    print(json.dumps({"episodes": n_out, "tasks": tasks}, indent=1))


if __name__ == "__main__":
    main()
