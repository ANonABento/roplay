"""Run 3 (sim v2): gather the result summaries (no per-row data, nothing derived row-by-row from OpenTTGames) into
docs/research/ping_pong_simv2_1206/summary.json.

    PYTHONPATH=. python scripts/analysis/simv2_summary.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

OUT = Path("docs/research/ping_pong_simv2_1206")
S = Path("out/ping_pong/simv2")


def rally(f):
    d = json.load(open(f))
    s = d["summary"]
    return {k: s.get(k) for k in ("returned", "balls", "return_rate", "per_seed", "faults", "aborts", "longest_rally", "planner_stats",
                                  "swing_read", "shape", "blade_path", "command_cap_rad_s", "plan_vel_rad_s")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, pat in (("stage0_body_check", "s0_*.json"), ("stage4_swing_read_matrix", "read/*.json"), ("stage5_shape_matrix", "shape/*.json")):
        out[name] = {}
        for f in sorted(glob.glob(str(S / pat))):
            try:
                out[name][Path(f).stem] = rally(f)
            except Exception as e:  # not a rally_eval file
                out[name][Path(f).stem] = {"error": str(e)}
    for f in ("models/swing_read/reader_stereo_up_eval.json", "models/swing_read/reader_stereo_eval.json"):
        out.setdefault("stage4_reader_synthetic_heldout", {})[Path(f).stem] = json.load(open(f))
    for f in sorted(glob.glob(str(S / "read_real_*.json"))):
        d = json.load(open(f))
        out.setdefault("stage4_reader_real_openttgames_eval_only", {})[Path(f).stem] = d.get("summary", d)
    for f in ("hitter_eye_flat.json", "hitter_eye_up.json", "hitter_eye_flat_v4.json", "hitter_eye_up_v4.json"):
        if (S / f).exists():
            d = json.load(open(S / f))
            out.setdefault("stage3_ball_eye_with_hitter", {})[Path(f).stem] = {k: d[k] for k in d if k != "rows"}
    if (S / "person_watch.json").exists():
        d = json.load(open(S / "person_watch.json"))
        out["stage3_person_watch"] = {"person_reach_m": d["person_reach_m"], **{k: v["summary"] for k, v in d["scenarios"].items()}}
    for f in ("stroke_shapes.json", "kp_noise.json", "stroke_render/info.json"):
        if (S / f).exists():
            out[f.replace("/", "_").replace(".json", "")] = json.load(open(S / f))
    ttg = Path("out/ping_pong/simv2/ttg/clips/report.json")
    if ttg.exists():
        out["stage2_openttgames_clips"] = json.load(open(ttg))
    for f in sorted(glob.glob("out/ball_eye/eval_d2_v*_simv2.json")):
        out.setdefault("stage3_ball_eye_d2_regression", {})[Path(f).stem] = json.load(open(f))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "summary.json", sum(len(json.dumps(v)) for v in out.values()), "bytes")


if __name__ == "__main__":
    main()
