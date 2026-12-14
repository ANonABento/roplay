"""The watcher on public mocap clips rendered in the twin: misses on bows and waves, false triggers on everything
else (walking, reaching, bending to pick something up, talking), latency from the motion's start to the event, and
each pose model's time and memory per frame on this Mac.

Clips: CMU Graphics Lab Motion Capture Database ("free for all uses"), labelled by the database's own trial names
(fetched from its index, 2026-12-10), played by the twin person (roplay.social.twin_person) across the table from
the robot and seen by the twin's head camera. Several views per clip (distance, angle) -- the same motion seen again,
not new people: say so when quoting rates. Nothing leaves this Mac.

    python -m roplay.social.event_bench render              # frames + the truth keypoints -> ~/roplay_data/social/event_frames
    python -m roplay.social.event_bench run mediapipe:heavy  # one pose source over the stored frames
    python -m roplay.social.event_bench score                # the table
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.social.pose_source import PersonPose, PoseFrame

OUT = Path(os.environ.get("ROPLAY_DATA", Path.home() / "roplay_data")) / "social" / "event_frames"
CAMERA = "head_color"
HEAD_PITCH = -0.1  # rad (idx13_head_joint3; up is negative): the gaze pose that frames a standing person (twin)
LEAD_S, TAIL_S = 1.5, 2.5  # s of the first / last frame held before / after the clip (a baseline, a return)
MAX_CLIP_S = 20.0  # longer clips are cut (the CMU "story" and "vacation" trials run for minutes)
# views: (distance from the robot in m, the person's yaw offset from facing the robot in deg)
VIEWS = ((1.9, 0.0), (2.4, 0.0), (1.9, 25.0), (2.4, -25.0))
TRAVEL_M = 1.0  # a clip whose hips travel more than this is placed as a walk that ends on the spot
# (trial, label, the database's own name for it). Labels: bow / wave / none
CASES: Tuple[Tuple[str, str, str], ...] = (
    ("111_02", "bow", "Bow"), ("113_02", "bow", "Bow"),
    ("111_37", "wave", "Wave"), ("113_27", "wave", "Wave"), ("141_16", "wave", "Wave Hello"),
    ("143_25", "wave", "Waving"),
    ("2_01", "none", "walk"), ("26_01", "none", "walk"), ("141_27", "none", "Mope"), ("138_11", "none", "Story"),
    ("138_12", "none", "Story"), ("26_09", "none", "bend, pick up"), ("26_10", "none", "bend, lift"),
    ("2_06", "none", "bend over, scoop up, rise, lift arm"), ("143_11", "none", "Walk And Pick up Box"),
    ("15_06", "none", "lean forward, reach for"), ("13_10", "none", "jump up to grab, reach for, tiptoe"),
    ("141_20", "none", "Waiting"), ("77_01", "none", "looking around"), ("79_16", "none", "buying something"),
    ("80_14", "none", "teaching"), ("141_21", "none", "Shrug"), ("13_14", "none", "laugh"),
    ("22_21", "none", "conversation, points"), ("111_04", "none", "Curtsey"),
)
FPS = {"77": 60.0, "79": 60.0, "80": 60.0, "74": 60.0}  # the database's frame rate per subject (else 120)
# a source's keypoint floor where its confidence is on its own scale (rtmlib's default keypoint threshold for the
# SimCC peaks); the others use watcher.yaml's
KP_FLOOR = {"rtmpose-s": 0.3, "rtmpose-m": 0.3, "rtmw-l": 0.3}


def _clip(trial: str):
    from roplay.social.twin_person import ClipRef, load_clip

    sub = trial.split("_")[0]
    return load_clip(ClipRef(sub, trial, fps=FPS.get(sub, 120.0), end_s=None))


def motion_start(frames: np.ndarray, fps: float, label: str) -> Optional[float]:
    """When the labelled motion begins in the clip (s, truth from the mocap): a bow when the torso leans 15 deg past
    its start; a wave when a wrist first rises over its shoulder."""
    from roplay.rally.human import J

    sh = 0.5 * (frames[:, J["l_sho"]] + frames[:, J["r_sho"]])
    hip = 0.5 * (frames[:, J["l_hip"]] + frames[:, J["r_hip"]])
    if label == "bow":
        v = sh - hip
        lean = np.degrees(np.arctan2(np.linalg.norm(v[:, :2], axis=1), v[:, 2]))
        k = np.flatnonzero(lean > lean[0] + 15.0)
    elif label == "wave":
        up = np.maximum(frames[:, J["l_wri"], 2] - frames[:, J["l_sho"], 2], frames[:, J["r_wri"], 2] - frames[:, J["r_sho"], 2])
        k = np.flatnonzero(up > 0.0)
    else:
        return None
    return float(k[0] / fps) if len(k) else None


RATE_HZ = 10.0  # frames per second of the twin's clock the stored views were rendered at


def render(out: Path = OUT, rate_hz: float = RATE_HZ, cases: Sequence = CASES, views=VIEWS) -> None:
    """Every case x view: head-camera frames at `rate_hz` (JPEG) and the truth keypoints (the person's own joints
    projected), one .npz per case-view, plus index.json."""
    import cv2
    import mujoco

    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene
    from roplay.orchestrator.table_bench import SCENE
    from roplay.social.pose_source import TwinTruth, mujoco_camera
    from roplay.social.twin_person import Choreography, TwinPerson, place
    from roplay.rally.human import COCO17, J

    out.mkdir(parents=True, exist_ok=True)
    meas = load(SCENE)
    index = []
    for trial, label, name in cases:
        frames, fps = _clip(trial)
        frames = frames[: int(MAX_CLIP_S * fps)]
        hip = 0.5 * (frames[:, J["l_hip"]] + frames[:, J["r_hip"]])
        walk = float(np.linalg.norm(hip[-1, :2] - hip[0, :2])) > TRAVEL_M
        t_motion = motion_start(frames, fps, label)
        for vi, (dist, yaw_deg) in enumerate(views):
            placed = place(frames, (dist, 0.0), np.pi + np.radians(yaw_deg), walk=walk)
            ch = Choreography(absent_before=False)
            ch.add(trial, LEAD_S, placed, fps)
            person = TwinPerson(ch)
            r = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False, start_joints=_snapshot_joints(SNAPSHOT),
                         scene_extras=[person.add_to])
            a = r._act["idx13_head_joint3"]
            r.d.ctrl[a] = HEAD_PITCH
            r._target["idx13_head_joint3"] = HEAD_PITCH
            r.wait(1.0)
            truth = TwinTruth(ch.at, mujoco_camera(r.m, r.d, CAMERA))
            dur = LEAD_S + (len(placed) - 1) / fps + TAIL_S
            jpgs, kps, ts = [], [], []
            for k in range(int(dur * rate_hz)):
                t = k / rate_hz
                person.pose(r.m, r.d, t)
                mujoco.mj_forward(r.m, r.d)
                r._frames.clear()
                img = r.camera_frame(CAMERA).image
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                jpgs.append(np.frombuffer(buf, np.uint8))
                tp = truth.detect(img, t).main_person()
                kps.append([[*(tp.kp[n] if tp and n in tp.kp else (np.nan, np.nan))] for n in COCO17])
                ts.append(t)
            key = f"{trial}_v{vi}"
            np.savez_compressed(out / f"{key}.npz", t=np.array(ts), truth=np.array(kps, float),
                                jpg=np.array(jpgs, dtype=object), size=np.array(img.shape[1::-1]))
            index.append({"key": key, "trial": trial, "label": label, "name": name, "view": [dist, yaw_deg],
                          "walk": walk, "fps": fps, "lead_s": LEAD_S,
                          "motion_s": None if t_motion is None else LEAD_S + t_motion, "frames": len(ts)})
            print(key, label, len(ts), "frames", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))


def _frames(path: Path):
    import cv2

    z = np.load(path, allow_pickle=True)
    for t, buf in zip(z["t"], z["jpg"]):
        yield float(t), cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def truth_frames(path: Path) -> List[PoseFrame]:
    from roplay.rally.human import COCO17

    z = np.load(path, allow_pickle=True)
    w, h = (int(x) for x in z["size"])
    out = []
    for t, kp in zip(z["t"], z["truth"]):
        pts = {n: kp[i] for i, n in enumerate(COCO17) if np.all(np.isfinite(kp[i]))}
        people = [PersonPose(pts, {n: 1.0 for n in pts}, 1.0)] if pts else []
        out.append(PoseFrame(float(t), (w, h), people))
    return out


def rss_mb(pid: int) -> float:
    """Resident memory of a process (MB), from ps."""
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return float(out) / 1024.0 if out else float("nan")


def make_source(name: str):
    from roplay.social.pose_source import MediaPipeWorker

    if name.startswith("mediapipe:"):
        from roplay.factory.gesture.video import DATA

        variant = name.split(":", 1)[1]
        model = (DATA / "models" / "pose_landmarker_heavy.task") if variant == "heavy" else \
            (OUT.parent / "models" / f"pose_landmarker_{variant}.task")
        return MediaPipeWorker(model=model)
    if name.startswith("rtm"):
        from roplay.social.pose_source import RTMPoseWorker

        return RTMPoseWorker(name)
    raise ValueError(name)


def run_source(name: str, out: Path = OUT, views: Optional[Sequence[int]] = None) -> None:
    """One pose source over the stored case-views (`views`: only these view numbers; None: all): its pose frames
    (keypoints) and its time / memory."""
    index = json.loads((out / "index.json").read_text())
    if views is not None:
        index = [c for c in index if int(c["key"].rsplit("_v", 1)[1]) in set(views)]
    res_dir = out / "poses"
    res_dir.mkdir(exist_ok=True)
    if name == "twin_truth":
        return
    src = make_source(name)
    ms, wall, mem = [], [], []
    try:
        for c in index:
            rows = []
            for t, img in _frames(out / f"{c['key']}.npz"):
                pf = src.detect(img, t)
                ms.append(pf.model_ms)
                wall.append(pf.wall_ms)
                p = pf.main_person()
                rows.append({"t": t, "people": len(pf.people),
                             "kp": {n: [*map(float, v)] for n, v in (p.kp.items() if p else [])},
                             "conf": dict(p.conf) if p else {}, "score": p.score if p else 0.0})
            (res_dir / f"{name.replace(':', '_')}__{c['key']}.json").write_text(json.dumps(rows))
            if hasattr(src, "proc"):
                mem.append(rss_mb(src.proc.pid))
            print(name, c["key"], f"{np.median(ms[-len(rows):]):.1f} ms", flush=True)
    finally:
        src.close()
    stats = {"source": name, "frames": len(ms), "model_ms_median": float(np.median(ms)),
             "model_ms_p90": float(np.percentile(ms, 90)), "wall_ms_median": float(np.median(wall)),
             "wall_ms_p90": float(np.percentile(wall, 90)), "worker_rss_mb_max": float(np.nanmax(mem)) if mem else None,
             "start_s": getattr(src, "start_s", None)}
    (res_dir / f"{name.replace(':', '_')}__stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def pose_frames(name: str, key: str, out: Path = OUT) -> List[PoseFrame]:
    if name == "twin_truth":
        return truth_frames(out / f"{key}.npz")
    z = np.load(out / f"{key}.npz", allow_pickle=True)
    size = tuple(int(x) for x in z["size"])
    rows = json.loads((out / "poses" / f"{name.replace(':', '_')}__{key}.json").read_text())
    return [PoseFrame(r["t"], size, [PersonPose({n: np.array(v) for n, v in r["kp"].items()}, r["conf"], r["score"])]
                      if r["kp"] else []) for r in rows]


def score(names: Sequence[str], out: Path = OUT, rules: Optional[Dict] = None) -> Dict:
    """Per source: bows / waves found (accepted event of that kind), false triggers (an accepted wave or bow where
    there is none, or of the other kind), latency from the motion's start to the event. `rules`: the watcher's
    (default: configs/social/watcher.yaml)."""
    from roplay.social.watcher import BOWED, WAVED, Watcher

    index = json.loads((out / "index.json").read_text())
    table = {}
    for name in names:
        hits = {"bow": [0, 0], "wave": [0, 0]}
        false, lat, rows = [], {"bow": [], "wave": []}, []
        for c in index:
            try:
                frames = pose_frames(name, c["key"], out)
            except FileNotFoundError:
                continue
            w = Watcher(rules, min_kp_conf=KP_FLOOR.get(name.split(":")[0]))
            for pf in frames:
                w.feed(pf)
            acc = [e for e in w.events if e.accepted and e.kind in (BOWED, WAVED)]
            kinds = {BOWED: "bow", WAVED: "wave"}
            found = [e for e in acc if kinds[e.kind] == c["label"]]
            wrong = [e for e in acc if kinds[e.kind] != c["label"]]
            if c["label"] in hits:
                hits[c["label"]][1] += 1
                if found:
                    hits[c["label"]][0] += 1
                    if c["motion_s"] is not None:
                        lat[c["label"]].append(found[0].t - c["motion_s"])
            false += [(c["key"], c["name"], e.kind, round(e.t, 1)) for e in wrong]
            rows.append({"key": c["key"], "label": c["label"], "events": [(e.kind, round(e.t, 2), round(e.confidence, 2),
                                                                             e.accepted, e.why) for e in w.events]})
        none_views = [c for c in index if c["label"] == "none"]
        scored = {r["key"] for r in rows}
        none_scored = [c for c in none_views if c["key"] in scored]
        minutes = sum(c["frames"] for c in none_scored) / RATE_HZ / 60.0
        bad_views = {k for k, _, _, _ in false if any(c["key"] == k and c["label"] == "none" for c in index)}
        table[name] = {"bows_found": f"{hits['bow'][0]}/{hits['bow'][1]}", "waves_found": f"{hits['wave'][0]}/{hits['wave'][1]}",
                       "false_triggers": len(false), "false_on": false,
                       "views_without_with_a_false_trigger": f"{len(bad_views)}/{len(none_scored)}",
                       "false_per_min_without": round(sum(1 for k, _, _, _ in false if k in bad_views) / minutes, 2)
                       if minutes else None,
                       "bow_latency_s": [round(x, 2) for x in lat["bow"]],
                       "wave_latency_s": [round(x, 2) for x in lat["wave"]], "rows": rows}
    return table


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("render", "run", "score"))
    ap.add_argument("source", nargs="*")
    ap.add_argument("--out", type=Path, default=None, help="score: write the table here")
    ap.add_argument("--views", default=None, help="run: only these view numbers, comma separated")
    a = ap.parse_args(argv)
    if a.what == "render":
        render()
    elif a.what == "run":
        for s in a.source:
            run_source(s, views=[int(v) for v in a.views.split(",")] if a.views else None)
    else:
        t = score(a.source or ["twin_truth"])
        for k, v in t.items():
            print(k, {x: y for x, y in v.items() if x != "rows"})
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(t, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
