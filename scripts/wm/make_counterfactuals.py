"""Counterfactual variants of a converted GE-Sim episode: does the world model react to a failed grasp?

    python make_counterfactuals.py <src_root> <out_root> <task>/<episode> --side right --close 30 [--shift 0.06]

Reads a converted episode from <src_root> and writes <out_root>/cf_<task>/<episode>_{real,open,miss}/
plus <out_root>/manifest.json:
- real: the recorded commands (the item is grasped and lifted).
- open: the grasping hand's gripper command stays open (0) from the close frame on: nothing can be
  lifted.
- miss: the grasping hand drifts `--shift` m sideways (robot +y for the left hand, -y for the right,
  i.e. outward) over the approach, reaching the full offset at the close frame and keeping it: the
  fingers close beside the item. Both the commanded (action/end, arm-base frame) and the measured
  (state/end, robot frame) hand move, since GE-Sim places the wrist camera from the measured pose.
A model that only learned success will show the item lifted in all three.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def idx(d, k):
    s = d[k]
    return s.get("indices", list(range(s.get("start", 0), s.get("end", 0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("episode", help="<task>/<episode dir> inside root")
    ap.add_argument("--side", choices=["left", "right"], required=True)
    ap.add_argument("--close", type=int, required=True, help="frame (in the clip) where the fingers start closing")
    ap.add_argument("--shift", type=float, default=0.06)
    a = ap.parse_args()

    from gesim.worldoracle.geometry import _g02_body_frames

    src = a.root / a.episode
    task, ep = a.episode.split("/")
    schema = json.loads((a.root / task / "task.json").read_text())
    da = schema["features"]["action"]["field_descriptions"]
    fs = schema["features"]["observation.state"]["field_descriptions"]
    t = pq.read_table(src / "trajectory.parquet")
    action = np.asarray(t["action"].to_pylist(), np.float64)
    state = np.asarray(t["observation.state"].to_pylist(), np.float64)
    n, arm = len(action), (0 if a.side == "left" else 1)

    out_task = a.out / f"cf_{task}"
    names = json.loads((out_task / "task.json").read_text())["episodes"] if (out_task / "task.json").exists() else []
    variants = {}

    variants["real"] = (action.copy(), state.copy())

    act = action.copy()
    act[a.close:, idx(da, f"action/{a.side}_effector/position")[0]] = 0.0
    variants["open"] = (act, state.copy())

    ramp = np.clip(np.arange(n) / max(a.close, 1), 0, 1)
    d_robot = np.zeros((n, 3))
    d_robot[:, 1] = (a.shift if a.side == "left" else -a.shift) * ramp
    act, st = action.copy(), state.copy()
    arm_base, _ = _g02_body_frames(act, da, "action/")
    d_arm = np.einsum("nji,nj->ni", arm_base[:, :3, :3], d_robot)  # R^T d: robot frame -> arm-base frame
    pa_i = idx(da, "action/end/position")[3 * arm:3 * arm + 3]
    ps_i = idx(fs, "state/end/position")[3 * arm:3 * arm + 3]
    act[:, pa_i] += d_arm
    st[:, ps_i] += d_robot
    variants["miss"] = (act, st)

    for name, (act, st) in variants.items():
        d = out_task / f"{ep}_{name}"
        out_task.mkdir(parents=True, exist_ok=True)
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(src, d)
        pq.write_table(pa.table({"action": act.tolist(), "observation.state": st.tolist()}), d / "trajectory.parquet")
        meta = json.loads((d / "metadata.json").read_text())
        meta.update(counterfactual=name, side=a.side, close=a.close, shift=a.shift)
        (d / "metadata.json").write_text(json.dumps(meta))
        names.append(d.name)
    out_task.mkdir(exist_ok=True)
    (out_task / "task.json").write_text(json.dumps(dict(schema, episodes=sorted(set(names)))))
    mf = a.out / "manifest.json"
    paths = {e["path"] for e in json.loads(mf.read_text())["episodes"]} if mf.exists() else set()
    paths |= {f"cf_{task}/{ep}_{v}" for v in variants}
    mf.write_text(json.dumps({"episodes": [{"path": p} for p in sorted(paths)]}))
    print(f"{out_task}: {ep}_{{{','.join(variants)}}} ({a.side} hand, close at frame {a.close})")


if __name__ == "__main__":
    main()
