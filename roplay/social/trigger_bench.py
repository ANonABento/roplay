"""When to glance, on the real-clip bench (2026-12-10): the period G, a glance at once on a pose-gate event (person
arrives, big motion), skipping a glance when nothing changed, and a prompt variant ("react only if it is meant for
you"), all scored with the clip bench's rubric (roplay.social.clip_bench, data/social/glance_rubric.yaml).

ARCHIVED with the pose-gated lane (the live lane uses the near gate since the second 12-10 decision:
roplay.social.near_gate, its bench roplay.social.near_bench, which runs this module's "G2+rule-trigger+skip" as the
comparison). Its policy: configs/social/archive/glance_policy_pose_1210.yaml.

The same `Scheduler` the then live sight lane used (roplay.social.glance) is replayed on each clip at the pose rate (10 Hz):
the pose gate (roplay.social.pose_gate) on the cached MediaPipe keypoints gives "someone in view" and the triggers;
the cached 96-px thumbnails give the change test; each glance's answer comes from the 1 s grid of model calls
(clip_bench glance) or, at a time off the grid (a triggered glance), from a call made for that exact time (cached in
<work>/glance/<model>[__<variant>].exact.jsonl; `fill` makes the missing ones). Each glance takes its ESTIMATED Thor
time (clip_bench.thor_latency); one in flight; the policy's cooldown and staleness rules as on the robot.

    python -m roplay.social.trigger_bench thumbs                    # 96-px grey thumbnails of every clip (cached)
    python -m roplay.social.trigger_bench fill [--variant meant_for_you]   # model calls at the off-grid times needed
    python -m roplay.social.trigger_bench score --out results/social/glance_trigger_1210.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.social.clip_bench import (CLIPS, RUBRIC, TICK_S, WORK, _acts, _key, _score, glance_file, load_glances,
                                      load_labels, pose_frames, read_frames, thor_latency)
from roplay.social.glance import (POLICY_POSE, Glancer, Scheduler, gesture_menu, load_config, load_policy, make_model,
                                  pick_strip, thumb)
from roplay.social.pose_gate import PoseGate

MODEL = "gemma4-26b-a4b-mlx"
K = 3
POSE_DT = 0.1  # the cached keypoints' and thumbnails' rate (clip_bench.RATE_HZ)
SHARES = (0.0045, 0.01, 0.02, 0.05)  # change thresholds swept (the first is the policy's own); fill makes their calls
SHARES_GRID_ONLY = (0.1, 0.2)  # swept too, G2+skip only (on the 1 s grid: no off-grid calls needed)


def thumbs_path(clip: Dict, work: Path = WORK) -> Path:
    return work / "thumbs" / f"{_key(clip)}.npz"


def make_thumbs(labels: Sequence[Dict], side: int, work: Path = WORK) -> None:
    (work / "thumbs").mkdir(parents=True, exist_ok=True)
    for c in labels:
        p = thumbs_path(c, work)
        if p.exists():
            continue
        fr = read_frames(CLIPS / c["file"])
        np.savez_compressed(p, t=np.array([t for t, _ in fr]), th=np.array([thumb(f, side) for _, f in fr]))


def exact_file(variant: Optional[str], work: Path = WORK) -> Path:
    return glance_file(MODEL, variant, work).with_suffix(".exact.jsonl")


def load_exact(variant: Optional[str], work: Path = WORK) -> Dict[Tuple[str, float], Dict]:
    p = exact_file(variant, work)
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[(r["clip"], round(r["t"], 2))] = r
    return out


# --- the replay ----------------------------------------------------------------------------------------------------
def replay(clip: Dict, policy, answer: Callable[[float], Optional[Dict]], phase: float, triggers: Optional[str],
           skip: bool, work: Path = WORK) -> Dict:
    """One clip under one configuration. `answer(t)` -> the model's row for a glance started at t (None: not made
    yet). Returns the glances (with arrival times), the skips by reason, the missing answers, and the seconds with
    someone in view."""
    pol = replace(policy, skip_no_change=skip)
    sched = Scheduler(pol, phase=phase)
    gate = PoseGate(trigger_set(pol, triggers), "")
    z = np.load(thumbs_path(clip, work))
    tt, th = z["t"], z["th"]
    span = float(load_config()["strip"]["span_s"])

    def strip(t: float) -> List[np.ndarray]:
        frames = [(float(a), b) for a, b in zip(tt, th) if a <= t + 1e-9]
        return [f for _, f in pick_strip(frames, t, K, span)]

    glances, skips, missing = [], {}, []
    in_view_s, flight = 0.0, None  # (arrival, row, t, strip)
    for pf in pose_frames(clip, work):
        t = round(pf.t, 2)
        v = gate.feed(pf)
        in_view_s += POSE_DT if v.person else 0.0
        for kind in v.triggers:
            sched.trigger(kind, t)
        if flight is not None and t + 1e-9 >= flight[0]:
            sched.done(flight[3])
            flight = None
        slot = sched.step(t, v.person, thumbs=(lambda: strip(t)) if skip else None)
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
        glances.append({**row, "t": t, "done": round(t + lat, 3), "lat": round(lat, 3), "why": slot.why})
        flight = (t + lat, row, t, strip(t))
    return {"glances": glances, "skips": skips, "missing": missing, "in_view_s": round(in_view_s, 1)}


def reactions(glances: Sequence[Dict], policy) -> Tuple[List[Dict], int]:
    """What the robot would have done: the cooldown and staleness rules (as score_glance)."""
    kept, last_act, stale = [], None, 0
    for r in glances:
        if _acts(r):
            if r["done"] - max(r.get("frames_t") or [r["t"]]) > policy.stale_after_s:
                stale += 1
                continue
            if last_act is not None and r["done"] - last_act < policy.cooldown_s:
                continue
            last_act = r["done"]
        kept.append({**r, "t": r["done"]})
    return kept, stale


def answer_from(grid: Sequence[Dict], exact: Dict[Tuple[str, float], Dict], clip: Dict) -> Callable[[float], Optional[Dict]]:
    by_t = {round(r["t"], 2): r for r in grid if r["clip"] == _key(clip) and r["k"] == K and r.get("open")}

    def get(t: float) -> Optional[Dict]:
        r = by_t.get(round(t, 2))
        if r is not None:
            return r
        return exact.get((_key(clip), round(t, 2)))
    return get


# which pose-gate triggers: None = none; "all" = the policy's table; "rules" = only the watcher rules' own starts
# (approached, hand_up, head_down: no "appeared", no generic "moved")
RULE_TRIGGERS = ("approached", "hand_up", "head_down")


ALL_TRIGGERS = ("appeared", "approached", "hand_up", "head_down", "moved")


def trigger_set(policy, which: Optional[str]) -> Dict:
    """The pose gate's trigger table for a configuration (the policy's numbers, these kinds on)."""
    if which is None:
        return {}
    on = ALL_TRIGGERS if which == "all" else RULE_TRIGGERS
    return {**policy.triggers, **{k: k in on for k in ALL_TRIGGERS}}


CONFIGS = {  # name -> (period, triggers, skip)
    "G1": (1.0, None, False),
    "G2": (2.0, None, False),
    "G2+skip": (2.0, None, True),
    "G2+trigger": (2.0, "all", False),
    "G2+trigger+skip": (2.0, "all", True),
    "G2+rule-trigger": (2.0, "rules", False),
    "G2+rule-trigger+skip": (2.0, "rules", True),
}


def run_configs(labels: Sequence[Dict], variant: Optional[str], configs: Dict = CONFIGS, share: Optional[float] = None,
                work: Path = WORK) -> Dict:
    """Every configuration, every G phase on the 1 s grid (G = 2: the first slot at 1 s or 2 s), scored."""
    R = yaml.safe_load(RUBRIC.read_text())
    base = load_policy(POLICY_POSE)
    if share is not None:
        base = replace(base, change={**base.change, "min_share": share})
    grid, exact = load_glances(MODEL, work, variant), load_exact(variant, work)
    out, need = {}, set()
    minutes = sum(c["duration_s"] for c in labels) / 60.0
    for name, (G, trig, skip) in configs.items():
        pol = replace(base, period_s=G)
        phases = [(p + 1) * TICK_S for p in range(int(round(G / TICK_S)))]
        per_phase = []
        for ph in phases:
            react, calls, gpu_s, view_s, skips, stale, why = {}, 0, 0.0, 0.0, {}, 0, {}
            for c in labels:
                r = replay(c, pol, answer_from(grid, exact, c), ph, trig, skip, work)
                need |= {(_key(c), t) for t in r["missing"]}
                kept, st = reactions(r["glances"], pol)
                react[c["file"]] = kept
                calls += len(r["glances"])
                gpu_s += sum(g["lat"] for g in r["glances"])
                view_s += r["in_view_s"]
                stale += st
                for k, n in r["skips"].items():
                    skips[k] = skips.get(k, 0) + n
                for g in r["glances"]:
                    why[g["why"]] = why.get(g["why"], 0) + 1
            s = _score(labels, R, react, "glance")
            s.update(calls=calls, calls_per_min=round(calls / minutes, 1), gpu_s=round(gpu_s, 1),
                     gpu_share_in_view=round(gpu_s / view_s, 3) if view_s else None, in_view_s=round(view_s, 1),
                     skips=skips, started_by=why, stale_dropped=stale)
            per_phase.append(s)
        out[name] = per_phase
    return {"results": out, "missing": sorted(need)}


def fill(labels: Sequence[Dict], variant: Optional[str], work: Path = WORK, rounds: int = 4) -> int:
    """Make the model calls the replays need at times off the grid (repeat: an answer's length moves what follows)."""
    cfg = load_config()
    cfg["variant"] = variant or "base"
    model, made = None, 0
    try:
        for _ in range(rounds):
            need = set(run_configs(labels, variant, work=work)["missing"])
            for sh in SHARES[1:]:
                need |= set(run_configs(labels, variant, {"G2+trigger+skip": CONFIGS["G2+trigger+skip"]}, sh,
                                        work)["missing"])
            if not need:
                break
            model = model or make_model(MODEL, cfg)
            gestures = gesture_menu(cfg=cfg)
            by_clip: Dict[str, List[float]] = {}
            for k, t in need:
                by_clip.setdefault(k, []).append(t)
            with exact_file(variant, work).open("a") as f:
                for c in labels:
                    ts = sorted(by_clip.get(_key(c), []))
                    if not ts:
                        continue
                    frames = read_frames(CLIPS / c["file"])
                    g = Glancer(model, cfg, load_policy(POLICY_POSE), gestures, k=K)
                    for t in ts:
                        g.buf.clear()
                        for ft, img in frames:
                            if ft <= t + 1e-9:
                                g.see(img, ft)
                        ft_, ans, rep = g.ask(t)
                        f.write(json.dumps({"clip": _key(c), "k": K, "t": round(t, 2), "open": True, "frames_t": ft_,
                                            "text": rep.text, "kind": ans.kind, "gesture": ans.gesture, "say": ans.say,
                                            "note": ans.note, "why": ans.why, "s": round(rep.s, 3),
                                            "prompt_tokens": rep.prompt_tokens, "gen_tokens": rep.gen_tokens}) + "\n")
                        f.flush()
                        made += 1
                    print("exact", _key(c), len(ts), flush=True)
    finally:
        if model is not None:
            model.close()
    return made


def change_noise(labels: Sequence[Dict], policy, work: Path = WORK) -> Dict:
    """The change test's numbers on the still scenes (what "nothing changed" looks like on these cameras): per clip of
    the stand_still category, the strip-vs-2-s-earlier share and mean grey change."""
    out = {}
    span = float(load_config()["strip"]["span_s"])
    for c in labels:
        if c["category"] != "stand_still":
            continue
        z = np.load(thumbs_path(c, work))
        tt, th = z["t"], z["th"]
        shares, means = [], []
        for t in np.arange(2.0, tt[-1] + 1e-9, 1.0):
            ref = th[int(np.argmin(np.abs(tt - (t - 2.0))))]
            for s in (span, span / 2, 0.0):
                cur = th[int(np.argmin(np.abs(tt - (t - s))))]
                d = np.abs(cur.astype(np.int16) - ref.astype(np.int16))
                shares.append(float(np.mean(d > policy.change["pixel_delta"])))
                means.append(float(d.mean()))
        out[_key(c)] = {"share_median": round(float(np.median(shares)), 4), "share_max": round(float(max(shares)), 4),
                        "mean_grey_median": round(float(np.median(means)), 2)}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("thumbs", "fill", "score"))
    ap.add_argument("--variant", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    labels = load_labels()
    pol = load_policy(POLICY_POSE)
    if a.what == "thumbs":
        make_thumbs(labels, int(pol.change["thumb_px"]))
    elif a.what == "fill":
        print("made", fill(labels, a.variant))
    else:
        out = {"model": MODEL, "k": K, "timing": "Thor estimate (clip_bench.thor_latency)", "policy": {
            "period_s": pol.period_s, "change": pol.change, "triggers": pol.triggers, "trigger_gap_s": pol.trigger_gap_s,
            "trigger_hold_s": pol.trigger_hold_s, "cooldown_s": pol.cooldown_s, "stale_after_s": pol.stale_after_s},
            "change_noise": change_noise(labels, pol), "variants": {}}
        for variant in ("base", "meant_for_you"):
            if not glance_file(MODEL, variant).exists():
                continue
            if variant == "base":
                v = run_configs(labels, variant)
                v["share_sweep"] = {f"{sh:g}": run_configs(labels, variant, {
                    k: CONFIGS[k] for k in (("G2+trigger+skip", "G2+skip") if sh in SHARES else ("G2+skip",))}, sh)
                    for sh in SHARES + SHARES_GRID_ONLY}
            else:  # the prompt comparison: the grid configurations only (no off-grid calls were made for it)
                v = run_configs(labels, variant, {k: CONFIGS[k] for k in ("G1", "G2", "G2+skip")})
            out["variants"][variant] = v
        text = json.dumps(out, indent=1, default=str)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(text)
        print(table(out))
    return 0


def _rate(s: str) -> Tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def table(out: Dict) -> str:
    """The comparison as a markdown table (a G = 2 range is the two phases)."""
    lines = ["| prompt | config | bows | waves | delay s median | false / min | wrong, all clips | aimed elsewhere | "
             "glances / min | skipped: no change | GPU in view |", "|" + "---|" * 11]

    def rng(xs, fmt="{}"):
        xs = [x for x in xs if x is not None]
        if not xs:
            return "-"
        lo, hi = min(xs), max(xs)
        return fmt.format(lo) if lo == hi else f"{fmt.format(lo)}-{fmt.format(hi)}"

    for variant, v in out["variants"].items():
        for name, ph in v["results"].items():
            lines.append("| " + " | ".join([
                variant, name,
                rng([_rate(p["bows_caught"])[0] for p in ph]) + f"/{_rate(ph[0]['bows_caught'])[1]}",
                rng([_rate(p["waves_caught"])[0] for p in ph]) + f"/{_rate(ph[0]['waves_caught'])[1]}",
                rng([p["delay_median_s"] for p in ph], "{:.1f}"), rng([p["false_per_min"] for p in ph], "{:.2f}"),
                rng([len(p["false_alarms"]) for p in ph]), rng([sum(x["reacted"] for x in p["side_view_bows_waves"]) for p in ph]),
                rng([p["calls_per_min"] for p in ph], "{:.1f}"), rng([p["skips"].get("no change", 0) for p in ph]),
                rng([p["gpu_share_in_view"] for p in ph], "{:.2f}")]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
