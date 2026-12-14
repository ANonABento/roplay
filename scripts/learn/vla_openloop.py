"""Open-loop check of a fine-tuned LeRobot policy on G2 episodes (Track D smoke test).

    python scripts/learn/vla_openloop.py --ckpt runs/<run>/checkpoints/last/pretrained_model \
        --root lerobot_ds/g2_pick_bin_val --repo_id roplay/g2_pick_bin_val --every 15 --horizon 15

For every `every`-th frame of each episode: predict an action chunk from the recorded observation
and compare its first `horizon` steps with what the operator commanded. Reports joint and gripper
error next to the "hold still" baseline (action = current state), plus inference latency. This
proves the pipeline end to end (data -> policy -> actions in our units); it is not a success rate.
"""
import argparse
import json
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", required=True)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--max_episodes", type=int, default=10)
    ap.add_argument("--rename", default='{"observation.images.head": "observation.images.camera1", '
                    '"observation.images.wrist_left": "observation.images.camera2", '
                    '"observation.images.wrist_right": "observation.images.camera3"}')
    a = ap.parse_args()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(a.ckpt)
    policy = get_policy_class(cfg.type).from_pretrained(a.ckpt).to("cuda").eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.ckpt)
    ds = LeRobotDataset(a.repo_id, root=a.root)
    rename = json.loads(a.rename)
    eps = ds.meta.episodes
    errs_j, errs_g, base_j, base_g, lat = [], [], [], [], []
    for e in range(min(a.max_episodes, ds.meta.total_episodes)):
        lo, hi = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        for i in range(lo, hi - a.horizon, a.every):
            item = ds[i]
            batch = {rename.get(k, k): (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in item.items()
                     if k.startswith("observation") or k == "task"}
            batch = pre(batch)
            t0 = time.time()
            with torch.no_grad():
                chunk = policy.predict_action_chunk(batch)
            torch.cuda.synchronize()
            lat.append(time.time() - t0)
            chunk = post(chunk)[0, :a.horizon].float().cpu().numpy()
            gt = np.stack([ds.hf_dataset[j]["action"].numpy() for j in range(i, i + a.horizon)])
            st = item["observation.state"].numpy()
            jj = list(range(14)) + list(range(16, 21))
            errs_j.append(np.abs(chunk[:, jj] - gt[:, jj]).mean())
            errs_g.append(np.abs(chunk[:, 14:16] - gt[:, 14:16]).mean())
            base_j.append(np.abs(st[None, jj] - gt[:, jj]).mean())
            base_g.append(np.abs(st[None, 14:16] - gt[:, 14:16]).mean())
    out = {"samples": len(errs_j), "joint_mae_rad": float(np.mean(errs_j)), "hold_still_joint_mae_rad": float(np.mean(base_j)),
           "gripper_mae_0to1": float(np.mean(errs_g)), "hold_still_gripper_mae": float(np.mean(base_g)),
           "latency_ms_median": float(np.median(lat) * 1000), "horizon_steps": a.horizon,
           "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
