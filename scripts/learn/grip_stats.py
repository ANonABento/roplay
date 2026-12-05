"""Grip statistics from AgiBot World G2 pick steps (Track D milestone 1, step 2).

    python scripts/learn/grip_stats.py --meta <shard meta dir> --raw <shard data dir> \
        --episodes 0-59 --out grips.jsonl [--viz viz_dir]

One JSON line per pick step (roplay.learn.grip_stats.grip_of) plus a per-kind summary on stdout.
--viz draws, for the first picks, the head frame at the close with the gripper centre (cyan), the
jaw axis (end x red, end y green, +-4 cm) and the item points' box.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.learn import abw, grip_stats  # noqa: E402


class Frames:
    """Sequential decoder: frames asked for in increasing order are decoded once."""

    def __init__(self, path: Path, rgb=False):
        self.c = av.open(str(path)) if path.exists() else None
        self.it = self.c.decode(video=0) if self.c else None
        self.i, self.cur, self.rgb = -1, None, rgb

    def at(self, k):
        if self.it is None:
            return None
        while self.i < k:
            try:
                fr = next(self.it)
            except StopIteration:
                return None
            self.i += 1
            self.cur = fr
        if self.i != k:
            return None
        return self.cur.to_ndarray(format="rgb24") if self.rgb else self.cur.to_ndarray()


def parse_range(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def summarize(recs):
    by = collections.defaultdict(list)
    for r in recs:
        if r.get("ok"):
            by[r["kind"]].append(r)
    out = {}
    for k, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        def q(key, rr=rs):
            v = np.array([r[key] for r in rr if r.get(key) is not None], float)
            return None if not len(v) else [round(float(x), 1) for x in np.percentile(v, [10, 50, 90])] + [len(v)]
        items = [r for r in rs if r.get("item")]
        tilt = np.array([r["tilt_deg"] for r in rs])
        out[k] = {"n": len(rs), "items_measured": len(items),
                  "top_grasp_share(tilt<30)": round(float((tilt < 30).mean()), 2),
                  "side_grasp_share(tilt>60)": round(float((tilt > 60).mean()), 2),
                  "tilt_deg p10/50/90/n": q("tilt_deg"), "open_mm": q("open_mm"), "stall_mm": q("stall_mm"),
                  "first_try_share": round(float(np.mean([r["regrasps"] == 0 for r in rs])), 2),
                  "jaws_apart_after_share": round(float(np.mean([r["jaws_apart_after"] for r in rs])), 2),
                  "off_xy_mm": q("off_xy_mm", items), "off_long_mm": q("off_long_mm", items),
                  "off_short_mm": q("off_short_mm", items), "grasp_height_frac": q("grasp_height_frac", items),
                  "tcp_above_top_mm": q("tcp_above_top_mm", items), "jaw_vs_long_deg": q("jaw_vs_long_deg", items),
                  "item_height_mm": q("h", [dict(h=r["item"]["height"] * 1000) for r in items]),
                  "item_long_mm": q("l", [dict(l=r["item"]["long"] * 1000) for r in items]),
                  "item_short_mm": q("s", [dict(s=r["item"]["short"] * 1000) for r in items])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True, help="shard dir holding meta/info.json")
    ap.add_argument("--raw", type=Path, required=True, help="shard dir holding data/ and videos/")
    ap.add_argument("--episodes", default="0-9")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--viz", type=Path)
    ap.add_argument("--viz_n", type=int, default=12)
    a = ap.parse_args()
    info = json.load(open(a.meta / "meta/info.json"))
    f, fa = abw.fields(info), abw.fields(info, "action")
    segs = collections.defaultdict(list)
    for s in abw.pick_segments(info, str(a.meta)):
        segs[s.episode].append(s)
    recs, tiles = [], []
    for ep in parse_range(a.episodes):
        pq_path = a.raw / f"data/chunk-000/episode_{ep:06d}.parquet"
        if not pq_path.exists() or not segs.get(ep):
            continue
        t = pq.read_table(pq_path)
        st = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
        ac = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
        cp = info["camera_parameters"][str(ep)]["intrinsic_head_front_rgb"]
        K = np.array([[cp["Fx"], 0, cp["Cx"]], [0, cp["Fy"], cp["Cy"]], [0, 0, 1.0]])
        cd = info["camera_parameters"][str(ep)].get("intrinsic_head_front_depth", cp)
        Kd = np.array([[cd["Fx"], 0, cd["Cx"]], [0, cd["Fy"], cd["Cy"]], [0, 0, 1.0]])
        depth = Frames(a.raw / f"videos/chunk-000/observation.images.head_depth/episode_{ep:06d}.mp4")
        for s in sorted(segs[ep], key=lambda s: s.start):
            try:
                r = grip_stats.grip_of(s, st, ac, f, fa, K, depth_at=depth.at, Kd=Kd)
            except Exception as e:  # noqa: BLE001 - one odd step doesn't stop the run
                r = {"ok": False, "why": repr(e)}
            if r is None:
                continue
            r.update(episode=ep, item_phrase=s.item, kind=s.kind, arm=s.arm, start=s.start, end=s.end,
                     bbox=s.bbox, shard=str(a.meta))
            recs.append(r)
            if a.viz and len(tiles) < a.viz_n and r.get("ok"):
                tiles.append(draw(a.raw, ep, r, st, f, K))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fo:
        for r in recs:
            fo.write(json.dumps(r) + "\n")
    summ = summarize(recs)
    a.out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({"picks": len(recs), "ok": sum(bool(r.get("ok")) for r in recs),
                      "with_item": sum(bool(r.get("item")) for r in recs)}))
    print(json.dumps(summ, indent=1))
    if a.viz and tiles:
        from PIL import Image
        a.viz.mkdir(parents=True, exist_ok=True)
        W = Image.new("RGB", (960, 300 * ((len(tiles) + 1) // 2)))
        for i, im in enumerate(tiles):
            W.paste(im, ((i % 2) * 480, (i // 2) * 300))
        W.save(a.viz / "grips.jpg")


def draw(raw, ep, r, st, f, K):
    from PIL import Image, ImageDraw
    tc = r["close_frame"]
    img = Image.fromarray(Frames(raw / f"videos/chunk-000/observation.images.top_head/episode_{ep:06d}.mp4", rgb=True).at(tc))
    d = ImageDraw.Draw(img)
    cam = abw.head_camera(st[[tc]], f)[0]
    a = 0 if r["arm"] == "left" else 1
    H = abw.hand_poses(st[[tc]], f)[0, a]
    tcp = np.array(r["tcp"])
    for ax, col in ((0, "red"), (1, "lime")):
        p0 = grip_stats.project(tcp - H[:3, ax] * 0.04, K, cam)
        p1 = grip_stats.project(tcp + H[:3, ax] * 0.04, K, cam)
        d.line([tuple(p0), tuple(p1)], fill=col, width=2)
    u, v = grip_stats.project(tcp, K, cam)
    d.ellipse([u - 4, v - 4, u + 4, v + 4], outline="cyan", width=2)
    if r.get("item"):
        c = np.array(r["item"]["centre"])
        u, v = grip_stats.project(c, K, cam)
        d.ellipse([u - 4, v - 4, u + 4, v + 4], outline="yellow", width=2)
    if r.get("bbox"):
        d.rectangle(list(np.array(r["bbox"]) * [640, 400, 640, 400]), outline="white")
    d.text((5, 5), f"ep{ep} {r['item_phrase'][:28]} tilt {r['tilt_deg']:.0f} stall {r['stall_mm']:.0f}mm", fill="white")
    return img.resize((480, 300))


if __name__ == "__main__":
    main()
