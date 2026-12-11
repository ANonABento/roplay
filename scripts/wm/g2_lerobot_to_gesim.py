"""Turn one AgiBot World G2 LeRobot episode into a GE-Sim 2.0 (WorldOracle G02) inference episode.

    python g2_lerobot_to_gesim.py <lerobot_root> <out_root> --episode 0 --frames 150

Writes <out_root>/manifest.json and <out_root>/<task>/ep<NNN>/{metadata.json, trajectory.parquet,
calibration.json, observations/{top_head,hand_left,hand_right}.png} plus <task>/task.json.
The G2 LeRobot release names the robot-base end pose state/end/arm_position|arm_orientation; GE-Sim
reads state/end/position|orientation: aliased (same indices). Intrinsics: our G2's (head at 640x400;
wrists halved from the 1280x1056 sensor), since the sample carries none.
"""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

CAMS = {"top_head": "observation.images.top_head", "hand_left": "observation.images.hand_left",
        "hand_right": "observation.images.hand_right"}
INTRINSICS = {  # fx, fy, cx, cy at the decoded 640-px width (configs/robots/agibot_g2_omnipicker.yaml)
    "top_head": (305.50, 305.44, 319.60, 200.60),
    "hand_left": (485.42 / 2, 485.30 / 2, 646.05 / 2, 534.83 / 2),
    "hand_right": (484.82 / 2, 484.60 / 2, 638.89 / 2, 528.38 / 2),
}


def to_gesim_frames(action, state, da, fs):
    """The public G2 LeRobot export stores the commanded end pose (action/end) in the robot base
    frame and the measured one (state/end/arm_*) relative to the arm base; GE-Sim's G02 loader wants
    the reverse (action/end arm-base-relative, state/end robot-base). Checked on the sample: the raw
    action end of the left hand is (0.63, 0.31, 0.84) m, in front of the robot; arm_base @ state lands
    on it. Converts both, using GE-Sim's own body kinematics; quaternions XYZW."""
    from scipy.spatial.transform import Rotation

    from gesim.worldoracle.geometry import _g02_body_frames, field

    def idx(d, k):
        s = d[k]
        return s.get("indices", list(range(s.get("start", 0), s.get("end", 0))))

    def frames(rows, d, pos_key, quat_key):
        xyz = field(rows, d, pos_key).reshape(-1, 2, 3)
        q = field(rows, d, quat_key).reshape(-1, 2, 4)
        t = np.tile(np.eye(4), (len(rows), 2, 1, 1))
        t[:, :, :3, 3] = xyz
        t[:, :, :3, :3] = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
        return t

    def write(rows, d, pos_key, quat_key, t):
        rows[:, idx(d, pos_key)] = t[:, :, :3, 3].reshape(len(rows), 6)
        rows[:, idx(d, quat_key)] = Rotation.from_matrix(t[:, :, :3, :3].reshape(-1, 3, 3)).as_quat().reshape(len(rows), 8)

    # The raw AgiBotWorld2026 shards (LeRobot v2.1) store action/end already arm-base-relative, like
    # state/end/arm_* (hands agree to ~1 cm); only the v3 sample has it in the robot base frame
    # (~0.6-1.2 m apart). Convert the action only in that case.
    a_xyz = field(action, da, "action/end/position").reshape(-1, 2, 3)
    s_xyz = field(state, fs, "state/end/arm_position").reshape(-1, 2, 3)
    if np.median(np.linalg.norm(a_xyz - s_xyz, axis=-1)) > 0.1:
        arm_base_a, _ = _g02_body_frames(action, da, "action/")
        fa_robot = frames(action, da, "action/end/position", "action/end/orientation")
        write(action, da, "action/end/position", "action/end/orientation", np.linalg.inv(arm_base_a)[:, None] @ fa_robot)
    arm_base_s, _ = _g02_body_frames(state, fs, "state/")
    fs_robot = arm_base_s[:, None] @ frames(state, fs, "state/end/arm_position", "state/end/arm_orientation")
    n = state.shape[1]
    state = np.concatenate([state, np.zeros((len(state), 14))], axis=1)
    fs = dict(fs, **{"state/end/position": {"indices": list(range(n, n + 6))},
                     "state/end/orientation": {"indices": list(range(n + 6, n + 14))}})
    write(state, fs, "state/end/position", "state/end/orientation", fs_robot)
    return action, state, fs


def frame_at(path: Path, t: float) -> np.ndarray:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t - 1.0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            if f.time is not None and f.time >= t - 1e-3:
                return f.to_ndarray(format="rgb24")
    raise ValueError(f"no frame at {t} in {path}")


def load_episode_rows(root: Path, info: dict, episode: int):
    """(action rows, state rows, task text, {camera key: (video path, start s)}) for one episode,
    from a LeRobot v3 (one file per chunk) or v2.1 (one file per episode) dataset."""
    if info.get("codebase_version", "").startswith("v2"):
        eps = [json.loads(x) for x in (root / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
        e = next(x for x in eps if x["episode_index"] == episode)
        chunk = episode // info.get("chunks_size", 1000)
        t = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=episode),
                          columns=["action", "observation.state"])
        vids = {k: (root / info["video_path"].format(episode_chunk=chunk, video_key=k, episode_index=episode), 0.0)
                for k in CAMS.values()}
        return t["action"].to_pylist(), t["observation.state"].to_pylist(), e["tasks"][0], vids
    eps = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
    i = eps["episode_index"].index(episode)
    lo, n = eps["dataset_from_index"][i], eps["length"][i]
    data = pq.read_table(root / "data/chunk-000/file-000.parquet", columns=["index", "action", "observation.state"])
    sel = np.where((np.asarray(data["index"].to_pylist()) >= lo) & (np.asarray(data["index"].to_pylist()) < lo + n))[0]
    vids = {k: (root / info["video_path"].format(video_key=k, chunk_index=eps[f"videos/{k}/chunk_index"][i],
                                                 file_index=eps[f"videos/{k}/file_index"][i]),
                eps[f"videos/{k}/from_timestamp"][i]) for k in CAMS.values()}
    return ([data["action"][int(k)].as_py() for k in sel], [data["observation.state"][int(k)].as_py() for k in sel],
            eps["tasks"][i][0], vids)


def busiest_window(action: np.ndarray, da: dict, frames: int) -> int:
    """Start of the `frames` window where the commanded hands travel furthest (robot frame)."""
    from gesim.worldoracle.geometry import field

    xyz = field(action, da, "action/end/position").reshape(len(action), 2, 3)
    step = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(-1)]
    c = np.cumsum(step)
    travel = c[frames - 1:] - c[:len(c) - frames + 1]
    return int(np.argmax(travel)) if len(travel) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="LeRobot dataset root (holds meta/info.json)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--start", type=int, default=-1, help="first frame; -1 = where the hands move most")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--task", default="", help="task folder name in the output (default: dataset folder)")
    a = ap.parse_args()
    info = json.loads((a.root / "meta/info.json").read_text())
    da = info["features"]["action"]["field_descriptions"]
    action_all, state_all, task_text, vids = load_episode_rows(a.root, info, a.episode)
    action_all = np.asarray(action_all, np.float64)
    start = a.start if a.start >= 0 else busiest_window(action_all, da, a.frames)
    sl = slice(start, start + a.frames)
    fs = dict(info["features"]["observation.state"]["field_descriptions"])
    action, state, fs = to_gesim_frames(action_all[sl].copy(), np.asarray(state_all, np.float64)[sl].copy(), da, fs)
    n = len(action)
    task_name = a.task or a.root.resolve().parent.name
    ep_dir = a.out / task_name / f"ep{a.episode:03d}_{start}"
    (ep_dir / "observations").mkdir(parents=True, exist_ok=True)
    tj = a.out / task_name / "task.json"
    names = json.loads(tj.read_text())["episodes"] if tj.exists() else []
    tj.write_text(json.dumps({"episodes": sorted(set(names) | {ep_dir.name}), "features": {
        "action": {"field_descriptions": da}, "observation.state": {"field_descriptions": fs}}}))
    mf = a.out / "manifest.json"
    paths = [e["path"] for e in json.loads(mf.read_text())["episodes"]] if mf.exists() else []
    paths = sorted(set(paths) | {f"{task_name}/{ep_dir.name}"})
    mf.write_text(json.dumps({"episodes": [{"path": p} for p in paths]}))
    (ep_dir / "metadata.json").write_text(json.dumps({"num_frames": n, "fps": info["fps"], "task": task_text,
                                                       "source": str(a.root), "episode": a.episode, "start": start}))
    pq.write_table(pa.table({"action": action.tolist(), "observation.state": state.tolist()}), ep_dir / "trajectory.parquet")
    (ep_dir / "calibration.json").write_text(json.dumps({"cameras": {
        c: {"intrinsics": dict(zip(("Fx", "Fy", "Cx", "Cy"), INTRINSICS[c], strict=True))} for c in CAMS}}))
    for c, key in CAMS.items():
        vid, t0 = vids[key]
        Image.fromarray(frame_at(vid, t0 + start / info["fps"])).save(ep_dir / "observations" / f"{c}.png")
    print(f"{ep_dir}: {n} frames from {start}, task: {task_text}")


if __name__ == "__main__":
    main()
