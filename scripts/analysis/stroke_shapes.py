"""Run 3 stage 5: human stroke shapes -- where the racket hand is before / after contact, in the stroke's own
frame (e1 = the ball's way out, horizontal; e3 = up; e2 = e3 x e1, the hitter's left), per forehand / backhand.

  synthetic -- the procedural hitter (roplay.rally.human.synth_stroke; ours: usable for the robot's seeds)
  real      -- OpenTTGames lifted clips (CC BY-NC-SA: EVAL ONLY -- a check of the procedural shapes, never a
               seed). Their lateral (e2) component is the side camera's depth axis: unreliable; e1 / e3 are
               in its image plane.

Writes out/ping_pong/simv2/stroke_shapes.json (means, spreads; the synthetic means are the robot's seeds:
roplay.rally.stroke_shape.HUMAN_SHAPES).

    PYTHONPATH=. python scripts/analysis/stroke_shapes.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

DTS = (-0.20, -0.12, -0.06, 0.06, 0.12, 0.20)


def frame(out_dir):
    e1 = np.array([out_dir[0], out_dir[1], 0.0])
    e1 /= max(np.linalg.norm(e1), 1e-9)
    e3 = np.array([0.0, 0.0, 1.0])
    return np.stack([e1, np.cross(e3, e1), e3])  # rows: e1, e2, e3


def shape_of(clip, out_dir):
    from roplay.rally.human import J

    E = frame(out_dir)
    h = clip.hand
    w0 = clip.at(0.0)[J[f"{h}_wri"]]
    hip = (clip.at(0.0)[J["l_hip"]] + clip.at(0.0)[J["r_hip"]]) / 2
    side = float(E[1] @ (w0 - hip))  # + : the hand left of the hips (the hitter's left)
    right_handed = h == "r"
    backhand = side > 0 if right_handed else side < 0
    rel = []
    for dt in DTS:
        p = clip.at(dt)[J[f"{h}_wri"]]
        d = E @ (p - w0)
        if not right_handed:
            d[1] = -d[1]  # mirrored to a right-handed stroke
        rel.append(d)
    return ("bh" if backhand else "fh"), np.array(rel)


def main():
    from roplay.rally import ball_physics as bp
    from roplay.rally.human import Style, load_clips, synth_stroke
    from roplay.rally.swing_read import synth_shots

    rng = np.random.default_rng(11)
    prm = bp.BallParams()
    res = {"dts": DTS}
    groups = {"synthetic": {"fh": [], "bh": []}, "real": {"fh": [], "bh": []}}
    for i in range(400):
        st = Style.sample(np.random.default_rng(10_000 + 400 + i % 100))  # held-out players' styles
        s, v, w, kind = synth_shots(1, rng, prm)[0]
        c = synth_stroke(s, v, w, st, rng)
        k, rel = shape_of(c, v)
        groups["synthetic"][k].append(rel)
    for f in sorted(glob.glob("out/ping_pong/simv2/ttg/clips/*.json")):
        if f.endswith(("_rows.json", "_cam.json", "report.json")):
            continue
        for c in load_clips(f[:-5]):
            land = c.outcome.get("land")
            if land is None or c.outcome.get("contact_err_px", 1e9) > 150:
                continue
            racket = c.racket(c.contact)[0]
            k, rel = shape_of(c, np.array([land[0], land[1], 0.0]) - racket)
            groups["real"][k].append(rel)
    for src, g in groups.items():
        res[src] = {}
        for k, rels in g.items():
            if not rels:
                continue
            R = np.array(rels)
            med = np.median(R, 0)
            unit = lambda x: (x / max(np.linalg.norm(x), 1e-9)).round(3).tolist()
            res[src][k] = {"n": len(R), "median_m": med.round(3).tolist(), "iqr_m": (np.percentile(R, 75, 0) - np.percentile(R, 25, 0)).round(3).tolist(),
                           "back_dir (-0.12 s)": unit(med[1]), "follow_dir (+0.12 s)": unit(med[4]),
                           "back_dir_e1e3 (-0.12 s)": unit(med[1][[0, 2]]), "follow_dir_e1e3 (+0.12 s)": unit(med[4][[0, 2]])}
    res["note"] = "rows: e1 (the ball's way out), e2 (hitter's left), e3 (up); real e2 is the side camera's depth axis"
    print(json.dumps({s: {k: {kk: vv for kk, vv in v.items() if "dir" in kk or kk == "n"} for k, v in res[s].items()} for s in ("synthetic", "real")}, indent=1))
    Path("out/ping_pong/simv2/stroke_shapes.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
