"""The eyes' fits from a stage sweep against a mat answer key (scripts/mat_answer_key.py), cut the ways the stage
table needs: by shape, by item, by range, straight-ahead vs side looks; centre error with and without a shared offset;
size and shape against the key's kinds; repeat over unmoved frames; the eyes' own position spread (pose_std) beside it.

    P=.venv/bin/python
    $P scripts/eyes_vs_mat_key.py --run out/stages/capture_1211 --key data/robot/capture_1211/answers.yaml \\
        [--seen out/capture_1211/seen.json] --out out/capture_1211/score.json

--seen: the items' centres measured from colour alone (the item's outline in the head image fitted with its known
size on the mat plane; `--measure-seen` writes it from the sweep's saved masks): the true centre where the item was
set off its cross. Without it the cross is the truth.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

NEAR_FAR_X = 0.76  # m ahead of the robot: the mat's middle (near row of sheets C/D vs far row A/B)


def rows_of(run: Path, key: Dict) -> List[Dict]:
    out = []
    for f in sorted((run / "eyes").glob("*/stages.json")):
        st = json.loads(f.read_text())
        k = key["frames"].get(st["name"])
        if k is None:
            continue
        fit = st["stages"].get("fit") or {}
        seg = st["stages"].get("segment") or {}
        for i in fit.get("items", []):
            item = i["item"]
            ox, oy = k["origin_m"]
            at = np.array([ox + k["at"][item][0] / 100, oy + k["at"][item][1] / 100])
            out.append(dict(frame=st["name"], look=f.parent.name, view=k["view"], layout=k["layout"], item=item,
                            spot=k["at_spot"][item], range_m=k["range_m"][item], x_at=float(at[0]), y_at=float(at[1]),
                            xy=i["xy"], shape=i["shape"], extents_cm=i["extents_cm"], pose_std_mm=i.get("pose_std_mm"),
                            in_scene=i.get("in_scene", True), oid=i["oid"]))
        for n in seg.get("missed") or []:
            out.append(dict(frame=st["name"], look=f.parent.name, view=k["view"], layout=k["layout"], item=n,
                            spot=k["at_spot"][n], range_m=k["range_m"][n], missed=True,
                            why=(seg.get("why_missed") or {}).get(n)))
    return out


def stats(v: List[float]) -> Dict:
    v = sorted(x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not v:
        return {}
    return dict(n=len(v), median=round(statistics.median(v), 1), p90=round(v[int(0.9 * (len(v) - 1))], 1),
                max=round(v[-1], 1), mean=round(statistics.mean(v), 1))


def size_err(r: Dict, kind: Dict) -> Dict:
    """Fitted size against the key's kind: diameter (mean of the footprint), side (mean of all three), height (cm)."""
    e = r["extents_cm"]
    foot = sorted(e[:2])
    out = {}
    if "diameter_cm" in kind:
        d = kind["diameter_cm"]
        d = d if isinstance(d, (int, float)) else sum(d) / 2
        out["diameter_mm"] = round((sum(foot) / 2 - d) * 10, 1)
    if "side_cm" in kind:
        out["side_mm"] = round((sum(e) / 3 - kind["side_cm"]) * 10, 1)
        out["footprint_mm"] = [round((x - kind["side_cm"]) * 10, 1) for x in foot]
    if "height_cm" in kind:
        h = kind["height_cm"]
        h = h if isinstance(h, (int, float)) else sum(h) / 2
        out["height_mm"] = round((e[2] - h) * 10, 1)
    if "size_cm" in kind:
        s = sorted(kind["size_cm"][:2])
        out["footprint_mm"] = [round((a - b) * 10, 1) for a, b in zip(foot, s)]
        out["height_mm"] = round((e[2] - kind["size_cm"][2]) * 10, 1)
    return out


def score(rows: List[Dict], key: Dict, seen: Optional[Dict] = None, exclude: Optional[List[str]] = None) -> Dict:
    """exclude: '<layout>|<item>' set off its cross (all that layout's views): left out of the centre error."""
    kinds = key.get("kinds") or {}
    ex = set(exclude or [])
    for r in rows:
        r["off_cross"] = f"{r['layout'].split('/')[0]}|{r['item']}" in ex
    fits = [r for r in rows if not r.get("missed")]
    pos = [r for r in fits if not r["off_cross"]]
    for r in fits:
        tx, ty = r["x_at"], r["y_at"]
        s = (seen or {}).get(f"{r['layout'].split('/')[0]}|{r['item']}")
        if s is not None:  # the colour-measured centre (ahead view), moved into this view's own origin
            tx, ty = tx + s["dx_m"], ty + s["dy_m"]
            r["placement_mm"] = [round(s["dx_m"] * 1e3, 1), round(s["dy_m"] * 1e3, 1)]
        r["err"] = [(r["xy"][0] - tx) * 1e3, (r["xy"][1] - ty) * 1e3]
        r["abs_mm"] = math.hypot(*r["err"])
        r["far"] = r["x_at"] > NEAR_FAR_X
        r["size"] = size_err(r, kinds.get(r["item"], {}))
        r["shape_wanted"] = kinds.get(r["item"], {}).get("shape")
    ahead = [r for r in pos if r["view"] == "ahead"]
    side = [r for r in pos if r["view"] == "side"]
    # one shared offset over every straight-ahead frame (one camera pose, one mat: the robot didn't move between
    # layouts, mat origin within 0.5 mm), and one per layout (as stage_sweep's centre_error) where >= 3 items
    off = np.median(np.array([r["err"] for r in ahead]), axis=0) if ahead else np.zeros(2)
    for r in ahead:
        r["shared_mm"] = math.hypot(r["err"][0] - off[0], r["err"][1] - off[1])
    lay_off = {}
    for lay in sorted({r["layout"] for r in pos}):
        g = [r for r in pos if r["layout"] == lay]
        if len({r["item"] for r in g}) >= 3:
            o = np.median(np.array([r["err"] for r in g]), axis=0)
            lay_off[lay] = np.round(o, 1).tolist()
            for r in g:
                r["layout_mm"] = math.hypot(r["err"][0] - o[0], r["err"][1] - o[1])
    side_off = {}
    for tag in sorted({r["layout"].split("/")[1] for r in side}):
        g = [r for r in side if r["layout"].endswith(tag)]
        o = np.median(np.array([r["err"] for r in g]), axis=0)
        side_off[tag] = np.round(o, 1).tolist()
        for r in g:
            r["shared_mm"] = math.hypot(r["err"][0] - o[0], r["err"][1] - o[1])

    def cut(sel: List[Dict]) -> Dict:
        return dict(n=len(sel), abs=stats([r["abs_mm"] for r in sel]), shared=stats([r.get("shared_mm") for r in sel]),
                    layout=stats([r.get("layout_mm") for r in sel]),
                    bias_mm=np.round(np.mean([r["err"] for r in sel], axis=0), 1).tolist() if sel else None,
                    pose_std=stats([r["pose_std_mm"] for r in sel]))

    by = lambda f, sel: {k: cut([r for r in sel if f(r) == k]) for k in sorted({f(r) for r in sel})}  # noqa: E731
    # repeat: the same item in the same view across its frames
    rep, flips, groups = [], 0, {}
    for r in fits:
        groups.setdefault((r["layout"], r["item"]), []).append(r)
    rep_by = {}
    for (lay, item), g in groups.items():
        if len(g) < 2:
            continue
        m = np.mean([r["xy"] for r in g], axis=0)
        d = [1e3 * math.hypot(r["xy"][0] - m[0], r["xy"][1] - m[1]) for r in g]
        rep += d
        rep_by.setdefault(g[0]["shape_wanted"] or "?", []).extend(d)
        flips += len({r["shape"] for r in g}) > 1
    # sizes and shapes per item kind
    per_item = {}
    for item in sorted({r["item"] for r in fits}):
        g = [r for r in fits if r["item"] == item]
        sz = {}
        for q in ("diameter_mm", "side_mm", "height_mm"):
            v = [r["size"][q] for r in g if q in r["size"]]
            if v:
                sz[q] = dict(median=round(statistics.median(v), 1), abs_p90=round(sorted(abs(x) for x in v)[int(0.9 * (len(v) - 1))], 1))
        ext = np.array([sorted(r["extents_cm"][:2]) + [r["extents_cm"][2]] for r in g])
        per_item[item] = dict(n=len(g), shapes=dict(sorted({s: sum(r["shape"] == s for r in g) for s in {r["shape"] for r in g}}.items())),
                              shape_wanted=g[0]["shape_wanted"], extents_cm_median=np.round(np.median(ext, 0), 1).tolist(),
                              extents_cm_range=[np.round(ext.min(0), 1).tolist(), np.round(ext.max(0), 1).tolist()],
                              size_err=sz, centre=cut(g),
                              shapes_far=dict(sorted({s: sum(r["shape"] == s for r in g if r["far"]) for s in {r["shape"] for r in g if r["far"]}}.items())),
                              shapes_near=dict(sorted({s: sum(r["shape"] == s for r in g if not r["far"]) for s in {r["shape"] for r in g if not r["far"]}}.items())))
    missed = [r for r in rows if r.get("missed")]
    return dict(
        n_fits=len(fits), n_missed=len(missed), missed=[dict(frame=r["frame"], item=r["item"], why=r["why"]) for r in missed],
        shared_offset_ahead_mm=np.round(off, 1).tolist(), layout_offsets_mm=lay_off, side_offsets_mm=side_off,
        ahead=cut(ahead), side=cut(side),
        ahead_by_shape=by(lambda r: r["shape_wanted"] or "other", ahead), ahead_by_item=by(lambda r: r["item"], ahead),
        ahead_by_range=by(lambda r: "far (x > 0.76)" if r["far"] else "near (x < 0.76)", ahead),
        ahead_by_fitted_shape=by(lambda r: r["shape"], ahead),
        side_by_view=by(lambda r: r["layout"].split("/")[1], side),
        repeat=dict(**stats(rep), shape_flips=flips, groups=sum(len(g) >= 2 for g in groups.values()),
                    by_shape={k: stats(v) for k, v in sorted(rep_by.items())}),
        per_item=per_item,
        rows=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def _circ(r: float, z: float, n: int = 48) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def item_model(item: str, kind: Dict):
    """(points(p) in the mat frame, p0, free params) for an item of known size: p = (x, y[, yaw]). Convex, so its
    outline in the image is the hull of the points' projections."""
    d = lambda k, dflt: (kind.get(k) if isinstance(kind.get(k), (int, float)) else dflt)  # noqa: E731
    if "ball" in item:
        r = d("diameter_cm", 4.0) / 200
        g = np.random.default_rng(0).normal(size=(400, 3))
        base = r * g / np.linalg.norm(g, axis=1, keepdims=True) + [0, 0, r]
        return (lambda p: base + [p[0], p[1], 0]), 2
    if item == "rubiks cube" or item == "black sock" or item.endswith("lying") or item == "long screw":
        if item == "rubiks cube":
            a = b = c = d("side_cm", 5.6) / 100
        elif "size_cm" in kind:
            a, b, c = [x / 100 for x in kind["size_cm"]]
        else:  # a lying cylinder as its box (the outline from above-front is close enough for the centre)
            a, b = d("length_cm", 10) / 100, d("diameter_cm", 3) / 100
            c = b
        corners = np.array([[sa * a / 2, sb * b / 2, z] for sa in (-1, 1) for sb in (-1, 1) for z in (0.0, c)])

        def pts(p):
            cy, sy = math.cos(p[2]), math.sin(p[2])
            return corners @ np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]]) + [p[0], p[1], 0]
        return pts, 3
    # standing round items: circles (radius, height) up the side
    if item == "coke can":
        rings = [(0.0331, 0.0), (0.0331, 0.113), (0.027, 0.122)]
    elif item == "paper cup":
        rings = [(d("bottom_diameter_cm", 6.1) / 200, 0.0), (d("diameter_cm", 9.0) / 200, d("height_cm", 11.0) / 100)]
    elif item == "clear bottle":
        r = d("diameter_cm", 6.1) / 200
        rings = [(r, 0.0), (r, d("shoulder_cm", 11.1) / 100), (0.019, d("height_cm", 15.0) / 100)]
    else:  # flashlight standing, lens up
        rings = [(0.014, 0.0), (0.014, 0.085), (d("diameter_cm", 3.5) / 200, d("height_cm", 12.7) / 100)]
    base = np.concatenate([_circ(r, z) for r, z in rings])
    return (lambda p: base + [p[0], p[1], 0]), 2


def measure_seen(run: Path, key: Dict, matj: Dict) -> Dict:
    """Each keyed item's centre from colour alone, per straight-ahead layout: its mask (the sweep's saved look) fitted
    with its known-size model standing on the mat (mat pose from PnP, the head camera's lens), per frame; the median
    over frames, as an offset from its cross (robot axes, m)."""
    import cv2
    from scipy.optimize import least_squares

    from roplay.perception.camera import project
    from roplay.perception.eyes.scene import _Robot

    cc = _Robot.get().P.cameras["head_color"]
    kinds = key.get("kinds") or {}
    res: Dict[str, Dict] = {}
    per: Dict[str, List] = {}
    for f in sorted((run / "eyes").glob("*/stages.json")):
        st = json.loads(f.read_text())
        k = key["frames"].get(st["name"])
        if k is None or k["view"] != "ahead":
            continue
        v = matj["views"][k["layout"]]
        T_c, T_rm = np.array(v["T_color"]), np.array(v["T_robot_mat"])
        looks = list(f.parent.glob("*_look/masks.npz"))
        if not looks:
            continue
        z = np.load(looks[0])
        shape = tuple(z["_shape"])
        for item, oid in (st.get("key_items") or {}).items():
            if oid not in z.files:
                continue
            m = np.unpackbits(z[oid])[: shape[0] * shape[1]].reshape(shape).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs:
                continue
            cont = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
            pts, nfree = item_model(item, kinds.get(item, {}))
            ox, oy = k["origin_m"]
            cross_r = np.array([ox + k["at"][item][0] / 100, oy + k["at"][item][1] / 100])
            # the cross in the mat frame (mat <- robot)
            Tinv = np.linalg.inv(T_rm)
            # the cross on the mat plane: robot z on the plane through T_rm with normal T_rm[:3, 2]
            n = T_rm[:3, 2]
            zp = T_rm[2, 3] - (n[0] * (cross_r[0] - T_rm[0, 3]) + n[1] * (cross_r[1] - T_rm[1, 3])) / n[2]
            cross_m = (Tinv @ np.array([cross_r[0], cross_r[1], zp, 1.0]))[:3]

            def resid(p):
                P = pts(p) @ T_rm[:3, :3].T + T_rm[:3, 3]
                uv = project(P, T_c, cc.intrinsics, cc.distortion)[0]
                hull = cv2.convexHull(uv.astype(np.float32))
                return np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), True) for a, b in cont[::2]])

            p0 = [cross_m[0], cross_m[1]] + ([0.0] if nfree == 3 else [])
            best = None
            for yaw0 in ([0.0, 0.4, 0.8, 1.2] if nfree == 3 else [None]):
                if yaw0 is not None:
                    p0[2] = yaw0
                sol = least_squares(resid, np.array(p0, float), loss="soft_l1", f_scale=1.0, diff_step=1e-3)
                if best is None or sol.cost < best.cost:
                    best = sol
            c = (T_rm @ np.array([best.x[0], best.x[1], 0.0, 1.0]))[:3]
            per.setdefault(f"{k['layout']}|{item}", []).append(dict(
                dx=float(c[0] - cross_r[0]), dy=float(c[1] - cross_r[1]),
                rms_px=float(np.sqrt(np.mean(best.fun ** 2))), frame=st["name"]))
    for g, rs in per.items():
        dx = statistics.median(r["dx"] for r in rs)
        dy = statistics.median(r["dy"] for r in rs)
        res[g] = dict(dx_m=round(dx, 4), dy_m=round(dy, 4), off_mm=round(1e3 * math.hypot(dx, dy), 1), n=len(rs),
                      rms_px=round(statistics.median(r["rms_px"] for r in rs), 2),
                      spread_mm=round(1e3 * max(math.hypot(r["dx"] - dx, r["dy"] - dy) for r in rs), 1))
    return dict(items=res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--seen", default=None)
    ap.add_argument("--measure-seen", default=None, help="mat.json: measure the colour-only centres, write --seen")
    ap.add_argument("--exclude", default="", help="comma list of '<layout>|<item>' set off their cross")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    key = yaml.safe_load(Path(a.key).read_text())
    if a.measure_seen:
        s = measure_seen(Path(a.run), key, json.loads(Path(a.measure_seen).read_text()))
        Path(a.seen).write_text(json.dumps(s, indent=1))
        for g, v in sorted(s["items"].items()):
            print(f"{g:32s} off {v['off_mm']:5.1f} mm  ({v['dx_m'] * 1e3:+.1f}, {v['dy_m'] * 1e3:+.1f})  n {v['n']}  "
                  f"rms {v['rms_px']} px  spread {v['spread_mm']} mm")
        return 0
    seen = json.loads(Path(a.seen).read_text())["items"] if a.seen else None
    res = score(rows_of(Path(a.run), key), key, seen, [x for x in a.exclude.split(',') if x])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    brief = {k: v for k, v in res.items() if k not in ("rows",)}
    print(json.dumps(brief, indent=1, default=float)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
