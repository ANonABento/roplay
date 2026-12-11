"""Both social watchers on the same real clips (people on a real camera, not the twin's capsule figure).

    pose    MediaPipe Pose heavy at 10 Hz -> the Watcher's rules (configs/social/watcher.yaml), as on the twin bench
    glance  every tick_s a strip of K frames -> a local VLM with the open question (configs/social/glance.yaml)

Clips: public, licence-checked footage under ~/roplay_data/social/clips (never in the repo); their labels, sources and
licences in data/social/clip_labels.yaml; the scoring rubric in data/social/glance_rubric.yaml (written before any
run). Nothing leaves this Mac: the models are local (MLX in a worker process, the local ollama server).

    python -m roplay.social.clip_bench pose                       # pose keypoints for every clip (cached)
    python -m roplay.social.clip_bench glance gemma4-26b-a4b-mlx --k 1 3
    python -m roplay.social.clip_bench score --out results/social/glance_bench_1210.json

The glance is called on a fixed grid (every tick_s of clip time, where the gate lets it); the real-time schedule (one
glance in flight, period G, each call taking its measured or estimated time) is replayed afterwards from that grid
(`schedule`), so G = 1 and G = 2 and Mac vs Thor timing come from the same calls.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.social.glance import (GESTURE, NOTE, SAY, Glancer, MotionGate, gesture_menu, load_config, load_policy,
                                  make_model, parse_answer)
from roplay.social.pose_source import PersonPose, PoseFrame

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ROPLAY_DATA", Path.home() / "roplay_data")) / "social"
CLIPS = DATA / "clips"
WORK = DATA / "clip_bench"
LABELS = REPO / "data" / "social" / "clip_labels.yaml"
RUBRIC = REPO / "data" / "social" / "glance_rubric.yaml"
THOR = REPO / "data" / "social" / "thor_published.yaml"
RATE_HZ = 10.0  # pose frames per second of clip time (the watcher's rate_hz)
TICK_S = 1.0  # the glance grid
POSE_SOURCE = "mediapipe:heavy"
PERIODS = (1.0, 2.0)


def load_labels(path: Path = LABELS) -> List[Dict]:
    return yaml.safe_load(path.read_text())["clips"]


def read_frames(path: Path, rate_hz: float = RATE_HZ) -> List[Tuple[float, np.ndarray]]:
    """(t, RGB) at rate_hz of the clip's own clock (the nearest earlier source frame for each sample)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, k, nxt = [], 0, 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = k / fps
        if t + 1e-6 >= nxt:
            out.append((round(nxt, 3), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            nxt += 1.0 / rate_hz
        k += 1
    cap.release()
    return out


def _key(clip: Dict) -> str:
    return Path(clip["file"]).stem


# --- pose -------------------------------------------------------------------------------------------------------------
def run_pose(labels: Sequence[Dict], source: str = POSE_SOURCE, work: Path = WORK) -> Dict:
    from roplay.social.event_bench import make_source, rss_mb

    d = work / "poses"
    d.mkdir(parents=True, exist_ok=True)
    src = make_source(source)
    ms, wall = [], []
    try:
        for c in labels:
            out = d / f"{_key(c)}.json"
            if out.exists():
                continue
            frames = read_frames(CLIPS / c["file"])
            rows = []
            for t, img in frames:
                pf = src.detect(img, t)
                ms.append(pf.model_ms)
                wall.append(pf.wall_ms)
                p = pf.main_person()
                rows.append({"t": t, "people": len(pf.people), "size": [img.shape[1], img.shape[0]],
                             "kp": {n: [*map(float, v)] for n, v in (p.kp.items() if p else [])},
                             "conf": dict(p.conf) if p else {}, "score": p.score if p else 0.0})
            out.write_text(json.dumps(rows))
            print("pose", _key(c), len(rows), f"{np.median(ms[-len(rows):]):.1f} ms", flush=True)
        stats = {"source": source, "frames": len(ms), "rss_mb": rss_mb(src.proc.pid)}
        if ms:
            stats.update(model_ms_median=float(np.median(ms)), model_ms_p90=float(np.percentile(ms, 90)),
                         wall_ms_median=float(np.median(wall)))
            (d / "_stats.json").write_text(json.dumps(stats, indent=1))
        return stats
    finally:
        src.close()


def pose_frames(clip: Dict, work: Path = WORK) -> List[PoseFrame]:
    rows = json.loads((work / "poses" / f"{_key(clip)}.json").read_text())
    return [PoseFrame(r["t"], tuple(r["size"]), [PersonPose({n: np.array(v) for n, v in r["kp"].items()}, r["conf"],
                                                            r["score"])] if r["kp"] else []) for r in rows]


def pose_events(clip: Dict, work: Path = WORK) -> List[Dict]:
    """The watcher's accepted events on one clip (the twin bench's rules, unchanged)."""
    from roplay.social.watcher import Watcher

    w = Watcher()
    for pf in pose_frames(clip, work):
        w.feed(pf)
    return [{"t": round(e.t, 2), "kind": e.kind, "conf": round(e.confidence, 2), "began": round(e.began, 2),
             "accepted": e.accepted, "why": e.why} for e in w.events]


def person_seen_at(clip: Dict, work: Path = WORK) -> Callable[[float], bool]:
    rows = json.loads((work / "poses" / f"{_key(clip)}.json").read_text())
    ts = np.array([r["t"] for r in rows])
    seen = np.array([r["people"] > 0 for r in rows])
    return lambda t: bool(seen[int(np.argmin(np.abs(ts - t)))]) if len(ts) else False


# --- glance -----------------------------------------------------------------------------------------------------------
def _ticks(duration: float, tick_s: float = TICK_S) -> List[float]:
    return [round(tick_s * i, 3) for i in range(1, int(math.floor(duration / tick_s + 1e-9)) + 1)]


def glance_file(model_name: str, variant: Optional[str] = None, work: Path = WORK) -> Path:
    """<work>/glance/<model>.jsonl (the base prompt) or <model>__<variant>.jsonl."""
    return work / "glance" / (f"{model_name}.jsonl" if variant in (None, "", "base") else f"{model_name}__{variant}.jsonl")


def run_glance(labels: Sequence[Dict], model_name: str, ks: Sequence[int], work: Path = WORK,
               tick_s: float = TICK_S, limit: Optional[int] = None, variant: Optional[str] = None) -> Path:
    """Every clip, every tick the gate opens: one call per K. Rows appended to <work>/glance/<model>.jsonl (resumable:
    a (clip, k, t) already there is skipped). `variant`: a prompt variant (configs/social/glance.yaml `variants`)."""
    cfg = load_config()
    cfg["variant"] = variant or "base"
    d = work / "glance"
    d.mkdir(parents=True, exist_ok=True)
    out = glance_file(model_name, variant, work)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["clip"], r["k"], r["t"]))
    model = make_model(model_name, cfg)
    gestures = gesture_menu(cfg=cfg)
    n = 0
    try:
        with out.open("a") as f:
            for c in labels:
                frames = read_frames(CLIPS / c["file"])
                if not frames:
                    continue
                seen = person_seen_at(c, work)
                for k in ks:
                    g = Glancer(model, cfg, load_policy(), gestures, k=k)
                    gate = MotionGate(cfg["gate"])
                    fi = 0
                    for t in _ticks(frames[-1][0], tick_s):
                        while fi < len(frames) and frames[fi][0] <= t + 1e-9:
                            g.see(frames[fi][1], frames[fi][0])
                            fi += 1
                        if (_key(c), k, t) in done:
                            continue
                        newest = g.buf[-1][1]
                        go, why = gate.check(newest, t, seen(t))
                        row = {"clip": _key(c), "k": k, "t": t, "gate": why, "open": go}
                        if go:
                            ftimes, ans, rep = g.ask(t)
                            gate.glanced(newest, t)
                            row.update(frames_t=ftimes, text=rep.text, kind=ans.kind, gesture=ans.gesture, say=ans.say,
                                       note=ans.note, why=ans.why, s=round(rep.s, 3), model_s=round(rep.model_s, 3),
                                       prompt_tokens=rep.prompt_tokens, gen_tokens=rep.gen_tokens, extra=rep.extra)
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        n += 1
                        if limit and n >= limit:
                            return out
                print("glance", model_name, _key(c), flush=True)
    finally:
        model.close()
    return out


def load_glances(model_name: str, work: Path = WORK, variant: Optional[str] = None) -> List[Dict]:
    p = glance_file(model_name, variant, work)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# --- timing -----------------------------------------------------------------------------------------------------------
def thor_latency(row: Dict, path: Path = THOR) -> float:
    """ESTIMATED time of this glance on the Thor (s): the published ViT time per image, prefill of the images and the
    question at the published batch-1 rate (the system text is a fixed prefix: reused), and our measured decode steps."""
    d = yaml.safe_load(path.read_text())
    p, m = d["published"], d["measured"]
    k = len(row.get("frames_t") or [1])
    vit = k * p["vit_ms_per_image"]
    new_tokens = k * p["vit_tokens_per_image"] + 16  # the question and the turn markers
    prefill = new_tokens * p["prefill_ms"] / p["prefill_tokens"]
    steps = math.ceil((int(row.get("gen_tokens") or 1) + 1) / m["tokens_per_step"])
    return (vit + prefill + steps * m["decode_step_ms"] + m["overhead_ms"]) / 1000.0


def schedule(rows: Sequence[Dict], period: float, latency: Callable[[Dict], float], phase: float = 0.0) -> List[Dict]:
    """The glances a real-time glancer would have made on one clip: start at the first open tick >= phase; the answer
    arrives `latency(row)` later; the next start is the first open tick at or after max(start + period, arrival)
    (one in flight). Returns the chosen rows with `done` (arrival time) added."""
    by_t = sorted((r for r in rows if r.get("open")), key=lambda r: r["t"])
    out, ready = [], phase
    for r in by_t:
        if r["t"] + 1e-9 < ready:
            continue
        lat = latency(r)
        out.append({**r, "done": round(r["t"] + lat, 3), "lat": round(lat, 3)})
        ready = max(r["t"] + period, r["t"] + lat)
    return out


# --- scoring ----------------------------------------------------------------------------------------------------------
def _words_hit(line: str, words: Sequence[str]) -> bool:
    s = line.lower()
    return any(re.search(r"\b" + re.escape(w.lower()) + r"\b", s) for w in words)


def _glance_matches(r: Dict, label: str, R: Dict) -> bool:
    m = R["match"][label]
    if r.get("kind") == GESTURE and r.get("gesture") in m["glance_gesture"]:
        return True
    return r.get("kind") == SAY and _words_hit(r.get("say", ""), R["greeting_or_thanks"])


def _acts(r: Dict) -> bool:
    return r.get("kind") in (GESTURE, SAY)


def score_pose(labels: Sequence[Dict], R: Dict, work: Path = WORK) -> Dict:
    return _score(labels, R, {c["file"]: [{"t": e["t"], "kind": "gesture", "gesture": {"waved": "wave", "bowed": "bow"}
                                           [e["kind"]], "event": e["kind"]} if e["kind"] in ("waved", "bowed") else
                                          {"t": e["t"], "kind": NOTE, "note": e["kind"], "event": e["kind"]}
                                          for e in pose_events(c, work) if e["accepted"]] for c in labels},
                  watcher="pose")


def _score(labels: Sequence[Dict], R: Dict, reactions: Dict[str, List[Dict]], watcher: str) -> Dict:
    """`reactions`: clip file -> [{t (decided), kind, gesture, say, note}] already scheduled. Pose reactions use the
    gesture its responses table would ask for (wave / bow)."""
    pre, post = R["window"]["pre_s"], R["window"]["post_s"]
    caught = {"bow": [0, 0], "wave": [0, 0]}
    delays = {"bow": [], "wave": []}
    side = []
    false, notes, neg_s = [], 0, 0.0
    approach, open_ended, per_clip = [], [], {}
    for c in labels:
        rs = reactions.get(c["file"], [])
        cat = c["category"]
        per_clip[_key(c)] = [{k: r.get(k) for k in ("t", "kind", "gesture", "say", "note")} for r in rs if r.get("kind") != "nothing"]
        if cat in ("bow", "wave"):
            lo, hi = c["action_start_s"] - pre, c["action_end_s"] + post
            if watcher == "pose":
                def match(r: Dict) -> bool:
                    return r.get("gesture") == cat
            else:
                def match(r: Dict) -> bool:
                    return _glance_matches(r, cat, R)
            hit = [r for r in rs if lo <= r["t"] <= hi and match(r)]
            false += [(_key(c), r.get("gesture") or r.get("say")) for r in rs if _acts(r) and not match(r)]
            if c.get("directed_at_camera"):
                caught[cat][1] += 1
                if hit:
                    caught[cat][0] += 1
                    delays[cat].append(round(hit[0]["t"] - c["action_start_s"], 2))
            else:
                side.append({"clip": _key(c), "reacted": bool(hit)})
        elif cat in R["negatives"]:
            neg_s += c["duration_s"]
            acted = [r for r in rs if _acts(r)]
            false += [(_key(c), r.get("gesture") or r.get("say")) for r in acted]
            notes += sum(1 for r in rs if r.get("kind") == NOTE)
        elif cat in R["approach"]:
            approach.append({"clip": _key(c), "reactions": per_clip[_key(c)]})
        elif cat in R["open_ended"]:
            lo, hi = c["action_start_s"] - pre, c["action_end_s"] + post
            open_ended.append({"clip": _key(c), "category": cat,
                               "in_window": [{k: r.get(k) for k in ("t", "kind", "gesture", "say", "note")} for r in rs
                                             if r.get("kind") != "nothing" and lo <= r["t"] <= hi]})
    neg_false = [f for f in false if any(_key(c) == f[0] and c["category"] in R["negatives"] for c in labels)]
    return {"bows_caught": f"{caught['bow'][0]}/{caught['bow'][1]}", "waves_caught": f"{caught['wave'][0]}/{caught['wave'][1]}",
            "bow_delay_s": delays["bow"], "wave_delay_s": delays["wave"],
            "delay_median_s": float(np.median(delays["bow"] + delays["wave"])) if delays["bow"] + delays["wave"] else None,
            "side_view_bows_waves": side, "false_alarms": false, "false_on_negatives": len(neg_false),
            "negative_minutes": round(neg_s / 60.0, 2),
            "false_per_min": round(len(neg_false) / (neg_s / 60.0), 2) if neg_s else None,
            "notes_on_negatives": notes, "approach": approach, "open_ended": open_ended, "per_clip": per_clip}


def score_glance(labels: Sequence[Dict], R: Dict, rows: Sequence[Dict], k: int, period: float,
                 latency: Callable[[Dict], float], stale: bool = True) -> Dict:
    """One score per phase of the period on the 1 s grid (G = 2: the first glance at 1 s or at 2 s). The policy's
    answer rules apply as on the robot (configs/social/glance_policy.yaml): a gesture or line within cooldown_s of the
    last one is dropped, and (`stale`) an answer whose newest frame is older than stale_after_s when it arrives."""
    pol = load_policy()
    phases = [(p + 1) * TICK_S for p in range(max(1, int(round(period / TICK_S))))]
    minutes = sum(c["duration_s"] for c in labels) / 60.0
    results = []
    for ph in phases:
        reactions, n_calls, n_stale = {}, 0, 0
        for c in labels:
            rs = [r for r in rows if r["clip"] == _key(c) and r["k"] == k]
            sched = schedule(rs, period, latency, phase=ph)
            n_calls += len(sched)
            kept, last_act = [], None
            for r in sched:
                if _acts(r):
                    if stale and r["done"] - r["frames_t"][-1] > pol.stale_after_s:
                        n_stale += 1
                        continue
                    if last_act is not None and r["done"] - last_act < pol.cooldown_s:
                        continue
                    last_act = r["done"]
                kept.append({**r, "t": r["done"]})
            reactions[c["file"]] = kept
        s = _score(labels, R, reactions, "glance")
        s["calls_per_min"] = round(n_calls / minutes, 1) if minutes else None
        s["stale_dropped"] = n_stale
        results.append(s)
    return results[0] if len(results) == 1 else {"phases": results}


def cost(rows: Sequence[Dict], k: int) -> Dict:
    rs = [r for r in rows if r["k"] == k and r.get("open") and "s" in r]
    if not rs:
        return {}
    s = np.array([r["s"] for r in rs])
    return {"calls": len(rs), "s_median": round(float(np.median(s)), 3), "s_p90": round(float(np.percentile(s, 90)), 3),
            "prompt_tokens_median": int(np.median([r["prompt_tokens"] for r in rs])),
            "gen_tokens_median": int(np.median([r["gen_tokens"] for r in rs])),
            "gen_tokens_max": int(max(r["gen_tokens"] for r in rs)),
            "thor_est_s_median": round(float(np.median([thor_latency(r) for r in rs])), 3),
            "thor_est_s_p90": round(float(np.percentile([thor_latency(r) for r in rs], 90)), 3),
            "answers": {kd: sum(1 for r in rs if r["kind"] == kd) for kd in ("nothing", "gesture", "say", "note", "invalid")},
            "gated_out": sum(1 for r in rows if r["k"] == k and not r.get("open"))}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("pose", "glance", "score"))
    ap.add_argument("model", nargs="*")
    ap.add_argument("--k", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--clips", default=None, help="only these clip names (comma separated)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--variant", default=None, help="a prompt variant (configs/social/glance.yaml variants)")
    a = ap.parse_args(argv)
    labels = load_labels()
    if a.clips:
        want = set(a.clips.split(","))
        labels = [c for c in labels if _key(c) in want]
    if a.what == "pose":
        print(run_pose(labels))
    elif a.what == "glance":
        for m in a.model:
            t0 = time.time()
            run_glance(labels, m, a.k, limit=a.limit, variant=a.variant)
            print(m, f"{time.time() - t0:.0f} s")
    else:
        R = yaml.safe_load(RUBRIC.read_text())
        out = {"labels": str(LABELS.relative_to(REPO)), "rubric": str(RUBRIC.relative_to(REPO)),
               "pose": {POSE_SOURCE: score_pose(labels, R)}, "glance": {}}
        for m in a.model:
            rows = load_glances(m)
            for k in a.k:
                for G in PERIODS:
                    # Mac timing without the stale rule: every Mac K=3 answer is over stale_after_s old, so with it
                    # the Mac rows would only say "too slow to act on" (counted in the thor rows' stale_dropped)
                    timings = [("mac_nostale", lambda r: r["s"], False)]
                    if load_config()["models"][m].get("thor_estimate"):
                        timings.append(("thor_est", thor_latency, True))
                    for timing, lat, stale in timings:
                        out["glance"][f"{m}|k{k}|G{G:g}|{timing}"] = score_glance(labels, R, rows, k, G, lat, stale)
                c = cost(rows, k)
                if not load_config()["models"][m].get("thor_estimate"):
                    c.pop("thor_est_s_median", None), c.pop("thor_est_s_p90", None)
                out["glance"][f"{m}|k{k}|cost"] = c
        text = json.dumps(out, indent=1, default=str)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(text)
        print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
