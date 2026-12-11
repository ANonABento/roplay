"""The near gate on the real-clip bench (2026-12-10, second round): glance when something changed within R of the
robot since the last glance, at most once per gap -- against the pose-gated default it replaces (G = 2 s + the rule
triggers + the whole-frame skip: roplay.social.trigger_bench "G2+rule-trigger+skip"), same 32 clips, same rubric
(data/social/glance_rubric.yaml), same Gemma 4 26B-A4B K = 3 answers, same ESTIMATED Thor timing.

The stock clips have no depth. The bench ESTIMATES it with a public monocular metric depth model run on this Mac
(Depth Anything V2 Metric Small: Indoor = Hypersim, Outdoor = Virtual KITTI 2; per clip from data/social/
clip_scenes.yaml; scripts/social/clip_depth_worker.py in an environment with torch). Every depth on this bench is an
estimate: its noise is measured on the still clips (`noise`) and set as the gate's relative depth threshold here only.

    python -m roplay.social.near_bench depth            # grey + estimated depth on the gate's grid, every clip (cached)
    python -m roplay.social.near_bench noise            # the estimate's frame-to-frame noise on the still clips
    python -m roplay.social.near_bench fill             # Gemma calls at the glance times the cache does not have
    python -m roplay.social.near_bench score --out results/social/glance_near_1210.json

Answers: a glance at time t takes the cached answer for exactly t (the 1 s grid of clip_bench, or the off-grid calls of
trigger_bench and this bench in <work>/glance/<model>.exact.jsonl); `fill` makes the missing ones (repeated: an
answer's length moves what follows). The replay is the live lane's NearScheduler at the clips' 10 Hz.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.social.clip_bench import CLIPS, RUBRIC, WORK, _acts, _key, _score, load_glances, load_labels, pose_frames, \
    read_frames, thor_latency
from roplay.social.glance import (POLICY_POSE, Glancer, gesture_menu, load_config, load_policy, make_model, pick_strip)
from roplay.social.near_gate import NearConfig, NearScheduler, NearView, grid_shape
from roplay.social.trigger_bench import (CONFIGS, K, MODEL, answer_from, exact_file, load_exact, reactions, replay,
                                         trigger_set)

REPO = Path(__file__).resolve().parents[2]
NEAR = WORK / "near"
SCENES = REPO / "data" / "social" / "clip_scenes.yaml"
DEPTH_MODELS = {"indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
                "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"}
DEPTH_LICENCE = ("Depth Anything V2 (Yang et al. 2024, arXiv:2406.09414): the upstream repository puts the Small model "
                 "under Apache-2.0 (Base / Large / Giant: CC-BY-NC-4.0); the Metric Small cards on Hugging Face state no "
                 "licence of their own (fine-tunes of Small on Hypersim / Virtual KITTI 2). Bench use only, not shipped.")
DEPTH_PYTHON = Path(os.environ.get("ROPLAY_DEPTH_PYTHON", Path.home() / ".venvs" / "roplay-sam3" / "bin" / "python"))
WORKER = REPO / "scripts" / "social" / "clip_depth_worker.py"
WORKER_TIMEOUT_S = 1800.0
CLIP_DISTANCE = "z"  # the clips' lenses are not known: R is compared with the estimate's z (<= the distance)
OLD = "G2+rule-trigger+skip"  # the pose-gated default the near gate replaces (trigger_bench.CONFIGS)
BACKGROUND = ("walk_past",)  # categories with only people passing by, further away
NOISE_PCT = 99.0  # the estimate's noise threshold: this percentile of still pixels' relative depth change ...
NOISE_MAX_Z_M = 4.0  # ... over the pixels nearer than this (the farthest R swept + 1 m: only near pixels matter)
RADII = (1.0, 1.5, 2.0, 2.5, 3.0)
# The primary estimate: the Indoor model for every clip. The per-clip choice (clip_scenes.yaml, decided first) put the
# Outdoor model on close-ups it reads as far: the boy holding a turtle "close to the lens" at 6.6 m, the night walker
# "until her face fills most of the frame" at 4.8 m (Indoor: 1.0 m, 1.8 m; clip_labels.yaml descriptions). Indoor
# reads the far scenes too near (the stage at "10-15 m": 4.9 m), which leaves them outside every R swept. All
# three are scored ("depth=scene", "depth=outdoor").
PRIMARY_DEPTH = "indoor"
SHARE_SCALES = (0.5, 1.0, 2.0)  # x the geometric min_share, at the default radius
SIGNALS = ("both", "color", "either")


def scene_of(clip: Dict) -> str:
    d = yaml.safe_load(SCENES.read_text())
    return "outdoor" if _key(clip) in d["outdoor"] else "indoor"


def grey_path(clip: Dict) -> Path:
    return NEAR / "grey" / f"{_key(clip)}.npz"


def depth_path(clip: Dict, model: str) -> Path:
    return NEAR / f"depth_{model}" / f"{_key(clip)}.npz"


# --- depth (estimated) ---------------------------------------------------------------------------------------------------
class DepthWorker:
    """scripts/social/clip_depth_worker.py in the torch environment, offline (HF_HUB_OFFLINE; no token passed)."""

    def __init__(self):
        if not DEPTH_PYTHON.is_file():
            raise RuntimeError(f"no torch environment at {DEPTH_PYTHON} ($ROPLAY_DEPTH_PYTHON)")
        env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        self.proc = subprocess.Popen([str(DEPTH_PYTHON), "-I", str(WORKER)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, env=env)
        self.ready = self._read()

    def _read(self) -> Dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the depth worker ended")
        return json.loads(line)

    def run(self, rgb: np.ndarray, repo: str, grid: Tuple[int, int], out: Path) -> Dict:
        with tempfile.TemporaryDirectory(prefix="near_depth_") as td:
            src = Path(td) / "frames.npz"
            np.savez(src, rgb=rgb)
            self.proc.stdin.write(json.dumps({"frames": str(src), "out": str(out), "repo": repo,
                                              "grid": list(grid)}) + "\n")
            self.proc.stdin.flush()
            return self._read()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.write(json.dumps({"quit": True}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=30)


def make_depth(labels: Sequence[Dict], cfg: NearConfig, models: Sequence[str] = tuple(DEPTH_MODELS)) -> List[Dict]:
    """Grey and estimated depth on the gate's grid for every clip at the bench's 10 Hz (cached)."""
    import cv2

    (NEAR / "grey").mkdir(parents=True, exist_ok=True)
    for m in models:
        (NEAR / f"depth_{m}").mkdir(parents=True, exist_ok=True)
    worker, log = None, []
    try:
        for c in labels:
            todo = [m for m in models if not depth_path(c, m).exists()]
            if grey_path(c).exists() and not todo:
                continue
            fr = read_frames(CLIPS / c["file"])
            h, w = fr[0][1].shape[:2]
            gh, gw = grid_shape(h, w, cfg.grid_px)
            if not grey_path(c).exists():
                g = [cv2.cvtColor(cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                     for _, f in fr]
                np.savez_compressed(grey_path(c), t=np.array([t for t, _ in fr]), g=np.array(g))
            for m in todo:
                worker = worker or DepthWorker()
                r = worker.run(np.array([f for _, f in fr]), DEPTH_MODELS[m], (gh, gw), depth_path(c, m))
                log.append({"clip": _key(c), "model": m, **r})
                print("depth", m, _key(c), r.get("n"), r.get("s"), flush=True)
    finally:
        if worker is not None:
            worker.close()
    return log


def load_views(clip: Dict, model: str) -> List[NearView]:
    g, z = np.load(grey_path(clip)), np.load(depth_path(clip, model))
    return [NearView(round(float(t), 2), gi, zi.astype(np.float32)) for t, gi, zi in zip(g["t"], g["g"], z["z"])]


def depth_model_for(clip: Dict, which: str) -> str:
    """"scene": per clip (data/social/clip_scenes.yaml); else the model's name for every clip."""
    return scene_of(clip) if which == "scene" else which


# --- the estimate's noise ----------------------------------------------------------------------------------------------
def estimate_noise(labels: Sequence[Dict], cfg: NearConfig, which: str = PRIMARY_DEPTH, gap_s: float = 2.0,
                   span_s: float = 1.5) -> Dict:
    """Frame-to-frame relative depth change |dz| / z of the ESTIMATED depth on the still clips (stand_still), at the
    pixels whose grey did not change (pixel_delta) and that read nearer than NOISE_MAX_Z_M: what the estimate's
    flicker looks like where nothing moved, for the comparisons the gate makes (a strip frame against the view gap_s
    earlier)."""
    rel = []
    per = {}
    for c in labels:
        if c["category"] != "stand_still":
            continue
        vs = load_views(c, depth_model_for(c, which))
        ts = np.array([v.t for v in vs])
        mine = []
        for i, v in enumerate(vs):
            for off in (gap_s, gap_s - span_s / 2, gap_s - span_s):
                j = int(np.argmin(np.abs(ts - (v.t - off))))
                if ts[j] > v.t - off + 0.05 or j == i:
                    continue
                a, b = vs[j], v
                zm = np.maximum(a.z, b.z)
                ok = (a.z > 0) & (b.z > 0) & (np.abs(b.grey.astype(int) - a.grey.astype(int)) <= cfg.pixel_delta) \
                    & (zm < NOISE_MAX_Z_M)
                mine.append((np.abs(b.z - a.z)[ok] / zm[ok])[::7])
        x = np.concatenate(mine) if mine else np.zeros(0)
        per[_key(c)] = {"near_pixels": int(len(x))}
        if len(x):
            per[_key(c)].update(p50=round(float(np.percentile(x, 50)), 4), p99=round(float(np.percentile(x, 99)), 4))
            rel.append(x)
    if not rel:
        return {"depth": which, "max_z_m": NOISE_MAX_Z_M, "pixels": 0, f"p{NOISE_PCT:g}": None, "per_clip": per}
    x = np.concatenate(rel)
    return {"depth": which, "max_z_m": NOISE_MAX_Z_M, "pixels": int(len(x)), "p50": round(float(np.percentile(x, 50)), 4),
            "p90": round(float(np.percentile(x, 90)), 4), f"p{NOISE_PCT:g}": round(float(np.percentile(x, NOISE_PCT)), 4),
            "p99.9": round(float(np.percentile(x, 99.9)), 4), "per_clip": per}


# --- the replay ----------------------------------------------------------------------------------------------------------
def replay_near(clip: Dict, policy, cfg: NearConfig, views: Sequence[NearView],
                answer: Callable[[float], Optional[Dict]], block_after_act: bool = True) -> Dict:
    """One clip through the live lane's NearScheduler at 10 Hz. Each glance takes its ESTIMATED Thor time (one in
    flight); a glance that acts starts the cooldown at its start (as the lane: `acted(now)`), unless
    `block_after_act` is off (the pose-era replay did not block glances after a reaction, only the reactions)."""
    sched = NearScheduler(policy, cfg)
    span = float(load_config()["strip"]["span_s"])
    tv = [(v.t, v) for v in views]
    glances, skips, missing, flight = [], {}, [], None
    for i, (t, _) in enumerate(tv):
        if flight is not None and t + 1e-9 >= flight[0]:
            sched.done(flight[1])
            flight = None
        slot = sched.step(t, lambda: [v for _, v in pick_strip(tv[:i + 1], t, K, span)])
        if slot is None:
            continue
        if not slot.go:
            skips[slot.why] = skips.get(slot.why, 0) + 1
            continue
        row = answer(t)
        if row is None:
            missing.append(t)
            row = {"kind": "nothing", "gen_tokens": 2, "frames_t": [t] * K, "missing": True}
        lat = thor_latency(row)
        glances.append({**row, "t": t, "done": round(t + lat, 3), "lat": round(lat, 3), "why": slot.why,
                        "change": round(slot.change or 0.0, 4), "near": round(slot.near or 0.0, 4)})
        if block_after_act and _acts(row):
            sched.acted(t)
        flight = (t + lat, tv[i][1])
    return {"glances": glances, "skips": skips, "missing": missing}


def run_near(labels: Sequence[Dict], configs: Dict[str, Dict], noise_rel: Dict[str, float],
             block_after_act: bool = True) -> Dict:
    """Every configuration scored. A configuration: NearConfig overrides plus `depth` ("scene" / "indoor" / "outdoor");
    `noise_rel`: the estimate's relative depth noise per depth choice (estimate_noise)."""
    R = yaml.safe_load(RUBRIC.read_text())
    pol = load_policy()
    grid, exact = load_glances(MODEL, WORK), load_exact(None)
    minutes = sum(c["duration_s"] for c in labels) / 60.0
    total_s = sum(c["duration_s"] for c in labels)
    out, need = {}, set()
    for name, conf in configs.items():
        over = dict(conf)
        which = over.pop("depth", PRIMARY_DEPTH)
        scale = over.pop("share_scale", 1.0)
        cfg = NearConfig.from_policy(pol.near, rel=noise_rel[which], own_body=False, distance=CLIP_DISTANCE, **over)
        if scale != 1.0:
            cfg = replace(cfg, min_share=cfg.min_share * scale)
        react, calls, gpu_s, skips, per_clip, missing = {}, 0, 0.0, {}, {}, 0
        for c in labels:
            r = replay_near(c, pol, cfg, load_views(c, depth_model_for(c, which)), answer_from(grid, exact, c),
                            block_after_act)
            need |= {(_key(c), t) for t in r["missing"]}
            missing += len(r["missing"])
            kept, _ = reactions(r["glances"], pol)
            react[c["file"]] = kept
            calls += len(r["glances"])
            gpu_s += sum(g["lat"] for g in r["glances"])
            per_clip[_key(c)] = len(r["glances"])
            for k, n in r["skips"].items():
                skips[k] = skips.get(k, 0) + n
        s = _score(labels, R, react, "glance")
        s["caught"] = caught_by_clip(labels, R, react)
        s.update(radius_m=cfg.radius_m, min_share=round(cfg.min_share, 5), signal=cfg.signal, depth=which,
                 calls=calls, calls_per_min=round(calls / minutes, 1), gpu_s=round(gpu_s, 1),
                 gpu_share=round(gpu_s / total_s, 3), skips=skips, glances_per_clip=per_clip,
                 background=_background(labels, per_clip), missing_answers=missing)
        out[name] = s
    return {"results": out, "missing": sorted(need)}


def caught_by_clip(labels: Sequence[Dict], R: Dict, react: Dict[str, List[Dict]]) -> Dict[str, Optional[float]]:
    """Per bow / wave clip aimed at the camera: the delay of its catch (s), or None (missed)."""
    out = {}
    for c in labels:
        if c["category"] in ("bow", "wave") and c.get("directed_at_camera"):
            s = _score([c], R, {c["file"]: react.get(c["file"], [])}, "glance")
            d = s["bow_delay_s"] + s["wave_delay_s"]
            out[_key(c)] = d[0] if d else None
    return out


def within_r(dist: Dict[str, Optional[float]], radius: float, caught: Dict[str, Optional[float]]) -> Tuple[int, int]:
    """(caught, of) over the bow / wave clips whose person is estimated nearer than radius."""
    ks = [k for k in caught if dist.get(k) is not None and dist[k] < radius]
    return sum(1 for k in ks if caught[k] is not None), len(ks)


def _background(labels: Sequence[Dict], per_clip: Dict[str, int]) -> Dict:
    return {_key(c): per_clip.get(_key(c), 0) for c in labels if c["category"] in BACKGROUND}


def run_old(labels: Sequence[Dict]) -> List[Dict]:
    """The pose-gated default (trigger_bench "G2+rule-trigger+skip", its archived policy), both phases of its 2 s
    clock, with the per-clip glance counts and the GPU share over all clip time (as the near gate's)."""
    R = yaml.safe_load(RUBRIC.read_text())
    G, trig, skip = CONFIGS[OLD]
    pol = replace(load_policy(POLICY_POSE), period_s=G)
    grid, exact = load_glances(MODEL, WORK), load_exact(None)
    minutes = sum(c["duration_s"] for c in labels) / 60.0
    total_s = sum(c["duration_s"] for c in labels)
    phases = []
    for ph in (1.0, 2.0):
        react, calls, gpu_s, per_clip, view_s, missing = {}, 0, 0.0, {}, 0.0, 0
        for c in labels:
            r = replay(c, pol, answer_from(grid, exact, c), ph, trig, skip)
            kept, _ = reactions(r["glances"], pol)
            react[c["file"]] = kept
            calls += len(r["glances"])
            gpu_s += sum(g["lat"] for g in r["glances"])
            view_s += r["in_view_s"]
            per_clip[_key(c)] = len(r["glances"])
            missing += len(r["missing"])
        s = _score(labels, R, react, "glance")
        s["caught"] = caught_by_clip(labels, R, react)
        s.update(phase_s=ph, calls=calls, calls_per_min=round(calls / minutes, 1), gpu_s=round(gpu_s, 1),
                 gpu_share=round(gpu_s / total_s, 3), gpu_share_in_view=round(gpu_s / view_s, 3),
                 glances_per_clip=per_clip, background=_background(labels, per_clip), missing_answers=missing,
                 triggers=trigger_set(pol, trig))
        phases.append(s)
    return phases


def bench_configs() -> Dict[str, Dict]:
    """The sweep: R (PRIMARY_DEPTH), the threshold at the default R, the signal, and the other depth estimates."""
    base = float(load_policy().near["radius_m"])
    out: Dict[str, Dict] = {f"R={r:g}": {"radius_m": r} for r in RADII}
    out.update({f"R={base:g} share x{s:g}": {"radius_m": base, "share_scale": s} for s in SHARE_SCALES if s != 1.0})
    out.update({f"R={base:g} signal={g}": {"radius_m": base, "signal": g} for g in SIGNALS if g != "both"})
    out.update({f"R={base:g} depth={m}": {"radius_m": base, "depth": m} for m in ("scene", *DEPTH_MODELS)
                if m != PRIMARY_DEPTH})
    return out


# --- the model calls the replays need -----------------------------------------------------------------------------------
def fill(labels: Sequence[Dict], configs: Dict[str, Dict], noise_rel: Dict[str, float], rounds: int = 4) -> int:
    cfg = load_config()
    model, made = None, 0
    try:
        for _ in range(rounds):
            need = set(run_near(labels, configs, noise_rel)["missing"])
            if not need:
                break
            print("missing", len(need), flush=True)
            model = model or make_model(MODEL, cfg)
            gestures = gesture_menu(cfg=cfg)
            by_clip: Dict[str, List[float]] = {}
            for k, t in need:
                by_clip.setdefault(k, []).append(t)
            with exact_file(None).open("a") as f:
                for c in labels:
                    ts = sorted(by_clip.get(_key(c), []))
                    if not ts:
                        continue
                    frames = read_frames(CLIPS / c["file"])
                    g = Glancer(model, cfg, load_policy(), gestures, k=K)
                    for t in ts:
                        g.buf.clear()
                        for ft, img in frames:
                            if ft <= t + 1e-9:
                                g.see(img, ft)
                        ft_, ans, rep = g.ask(t)
                        f.write(json.dumps({"clip": _key(c), "k": K, "t": round(t, 2), "open": True, "frames_t": ft_,
                                            "text": rep.text, "kind": ans.kind, "gesture": ans.gesture, "say": ans.say,
                                            "note": ans.note, "why": ans.why, "s": round(rep.s, 3),
                                            "prompt_tokens": rep.prompt_tokens, "gen_tokens": rep.gen_tokens,
                                            "by": "near_bench"}) + "\n")
                        f.flush()
                        made += 1
                    print("exact", _key(c), len(ts), flush=True)
    finally:
        if model is not None:
            model.close()
    return made


# --- where the people are (estimated) --------------------------------------------------------------------------------------
TORSO = ("l_sho", "r_sho", "l_hip", "r_hip")


def person_distance(labels: Sequence[Dict], which: str = "scene") -> Dict[str, Optional[float]]:
    """Per clip: the median ESTIMATED depth at the main person's shoulders and hips (the pose cache's MediaPipe
    keypoints), over the frames where they were seen. None: no person found."""
    out = {}
    for c in labels:
        vs = {v.t: v for v in load_views(c, depth_model_for(c, which))}
        zs = []
        for pf in pose_frames(c):
            p = pf.main_person()
            v = vs.get(round(pf.t, 2))
            if p is None or v is None:
                continue
            w, h = pf.size
            gh, gw = v.z.shape
            for n in TORSO:
                if p.seen(n, 0.5):
                    x, y = p.kp[n]
                    i, j = int(np.clip(y * gh / h, 0, gh - 1)), int(np.clip(x * gw / w, 0, gw - 1))
                    if v.z[i, j] > 0:
                        zs.append(float(v.z[i, j]))
        out[_key(c)] = round(float(np.median(zs)), 2) if zs else None
    return out


# --- the table -------------------------------------------------------------------------------------------------------------
def _rate(s: str) -> Tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def table(out: Dict) -> str:
    lines = ["| config | bows | waves | delay s median | false / min | wrong, all clips | aimed elsewhere | glances / min | "
             "glances on walk-past clips | GPU share (all clip time) | missing answers | bows+waves within R: near / pose |",
             "|" + "---|" * 12]

    def row(name: str, ps: Sequence[Dict], wr: str = "") -> str:
        def rng(xs, fmt="{}"):
            xs = [x for x in xs if x is not None]
            if not xs:
                return "-"
            lo, hi = min(xs), max(xs)
            return fmt.format(lo) if lo == hi else f"{fmt.format(lo)}-{fmt.format(hi)}"
        return "| " + " | ".join([
            name, rng([_rate(p["bows_caught"])[0] for p in ps]) + f"/{_rate(ps[0]['bows_caught'])[1]}",
            rng([_rate(p["waves_caught"])[0] for p in ps]) + f"/{_rate(ps[0]['waves_caught'])[1]}",
            rng([p["delay_median_s"] for p in ps], "{:.1f}"), rng([p["false_per_min"] for p in ps], "{:.2f}"),
            rng([len(p["false_alarms"]) for p in ps]), rng([sum(x["reacted"] for x in p["side_view_bows_waves"]) for p in ps]),
            rng([p["calls_per_min"] for p in ps], "{:.1f}"), rng([sum(p["background"].values()) for p in ps]),
            rng([p["gpu_share"] for p in ps], "{:.2f}"), rng([p["missing_answers"] for p in ps]), wr]) + " |"
    lines.append(row(f"pose-gated default ({OLD})", out["old"]))
    for name, s in out["near"]["results"].items():
        w = out.get("within_r", {}).get(name)
        wr = f"{w['near_gate']} / {'-'.join(str(x) for x in sorted(set(w['pose_default'])))} of {w['clips']}" if w else ""
        lines.append(row("near gate " + name, [s], wr))
    for name, s in out.get("near_unblocked", {}).get("results", {}).items():
        lines.append(row("near gate " + name + " (no cooldown block, as the old replay)", [s]))
    return "\n".join(lines)


def within_r_table(out: Dict) -> Dict[str, Dict]:
    """Per near configuration: the bows / waves aimed at the camera whose person is estimated within its R, caught by
    it and by the pose-gated default (each phase) on the same clips."""
    res = {}
    for name, s in out["near"]["results"].items():
        dist = out["person_distance_m"][s["depth"]]
        n_new, n = within_r(dist, s["radius_m"], s["caught"])
        old = [within_r(dist, s["radius_m"], p["caught"])[0] for p in out["old"]]
        res[name] = {"clips": n, "near_gate": n_new, "pose_default": old,
                     "which": sorted(k for k in s["caught"] if dist.get(k) is not None and dist[k] < s["radius_m"])}
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("depth", "noise", "fill", "score"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    labels = load_labels()
    cfg = NearConfig.from_policy(load_policy().near)
    if a.what == "depth":
        print(json.dumps(make_depth(labels, cfg))[:2000])
        return 0
    noise = {w: estimate_noise(labels, cfg, w) for w in ("scene", *DEPTH_MODELS)}
    key = f"p{NOISE_PCT:g}"
    # a depth choice with no still pixel under NOISE_MAX_Z_M (Outdoor reads every still clip far) takes the primary's
    rel = {w: n[key] if n[key] is not None else noise[PRIMARY_DEPTH][key] for w, n in noise.items()}
    if a.what == "noise":
        print(json.dumps(noise, indent=1))
    elif a.what == "fill":
        print("made", fill(labels, bench_configs(), rel))
    else:
        base = f"R={float(load_policy().near['radius_m']):g}"
        out = {"model": MODEL, "k": K, "timing": "Thor estimate (clip_bench.thor_latency)",
               "depth": {"models": DEPTH_MODELS, "licence": DEPTH_LICENCE, "per_clip": str(SCENES.relative_to(REPO)),
                         "kind": "ESTIMATED (monocular), not measured"},
               "estimate_noise": noise, "noise_rel_used": rel, "policy": load_policy().near,
               "old": run_old(labels), "near": run_near(labels, bench_configs(), rel),
               "near_unblocked": run_near(labels, {base: bench_configs()[base]}, rel, block_after_act=False),
               "person_distance_m": {w: person_distance(labels, w) for w in ("scene", *DEPTH_MODELS)}}
        out["within_r"] = within_r_table(out)
        text = json.dumps(out, indent=1, default=str)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(text)
        print(table(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
