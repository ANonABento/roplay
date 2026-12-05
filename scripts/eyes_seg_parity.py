"""SAM 3 engine parity: the same looks through two segmenters, masks compared (IoU per object).

    # 1) each engine dumps its masks (run each in a venv that has it)
    ~/.venvs/roplay-eyes/bin/python scripts/eyes_seg_parity.py dump --seg mlx out/parity/mlx.npz
    ROPLAY_SAM3=<hf dir> <torch venv>/bin/python scripts/eyes_seg_parity.py dump --seg torch out/parity/torch.npz
    # 2) compare (any venv with numpy)
    python scripts/eyes_seg_parity.py compare out/parity/mlx.npz out/parity/torch.npz

Prompts: the geometry prompts look_objects makes for each look (one per raised region / top), and
the words it and find() use (container, bin, person, hand, small object) plus item names. Text masks
are paired across engines greedily by mask IoU; an unpaired one counts as IoU 0.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORDS = ("container", "bin", "person", "hand", "small object", "can", "red can", "cup", "cube", "bottle")
LOOKS = "data/robot/a1/live*"


def _looks(pattern: str):
    out = []
    for d in sorted(glob.glob(pattern), key=lambda p: (len(p), p)):
        n = Path(d).name
        if all((Path(d) / f"{n}_{s}").exists() for s in ("color.jpg", "depth.npy", "alljoints.json")):
            out.append(d)
    return out


def dump(seg_kind: str, out: str, pattern: str, limit: int) -> None:
    import json

    from roplay.perception.eyes.objects import _prompts, look_objects
    from roplay.perception.eyes.scene import build_scene, load_head_frames
    from roplay.perception.eyes.segment import make_segmenter

    t0 = time.perf_counter()
    seg = make_segmenter(seg_kind)
    print(f"{seg_kind}: loaded in {time.perf_counter() - t0:.1f} s")
    res, times, objs = {}, [], {}
    for d in _looks(pattern)[:limit or None]:
        n = Path(d).name
        view = build_scene(load_head_frames(d))
        pr = _prompts(view)
        t0 = time.perf_counter()
        enc = seg.encode(view.frames.color)
        t_enc = time.perf_counter() - t0
        t0 = time.perf_counter()
        ms = seg.boxes(enc, [b for _, b, _ in pr], [p for _, _, p in pr]) if pr else []
        t_box = time.perf_counter() - t0
        for i, m in enumerate(ms):
            res[f"{n}|box{i}|{pr[i][1]}"] = np.packbits(m.mask), m.score
        t0 = time.perf_counter()
        for w in WORDS:
            for j, m in enumerate(seg.text(enc, w)):
                res[f"{n}|{w}|{j}"] = np.packbits(m.mask), m.score
        t_txt = time.perf_counter() - t0
        t0 = time.perf_counter()
        ov = look_objects(view, seg)
        t_look = time.perf_counter() - t0
        objs[n] = [dict(oid=o.oid, label=o.label, shape=o.shape, held=o.held, pose=[float(x) for x in o.pose[:3]],
                        ext=[float(x) for x in o.extents]) for o in ov.objects]
        times.append((t_enc, t_box, len(ms), t_txt, t_look))
        print(f"  {n}: encode {t_enc * 1e3:.0f} ms, {len(ms)} boxes {t_box * 1e3:.0f} ms, "
              f"{len(WORDS)} words {t_txt * 1e3:.0f} ms; look_objects {t_look * 1e3:.0f} ms ({len(ov.objects)} objects)")
    shape = view.frames.color.shape[:2]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, shape=np.array(shape), keys=np.array(list(res)), objects=np.array(json.dumps(objs)),
                        scores=np.array([s for _, s in res.values()]),
                        **{f"m{i}": v[0] for i, v in enumerate(res.values())})
    t = np.array(times[1:] or times)  # the first look warms up
    print(f"{seg_kind}: per look (median, after the first) encode {np.median(t[:, 0]) * 1e3:.0f} ms, boxes "
          f"{np.median(t[:, 1] / np.maximum(1, t[:, 2])) * 1e3:.0f} ms each, text {np.median(t[:, 3]) / len(WORDS) * 1e3:.0f} ms "
          f"a word; look_objects (encode + boxes + its words) {np.median(t[:, 4]) * 1e3:.0f} ms -> {out}")


def _load(path: str):
    z = np.load(path)
    H, W = z["shape"]
    return {k: (np.unpackbits(z[f"m{i}"])[:H * W].reshape(H, W).astype(bool), float(s))
            for i, (k, s) in enumerate(zip(z["keys"], z["scores"]))}


def compare_objects(a_path: str, b_path: str, tol: float = 0.03) -> dict:
    """The objects look_objects builds with each engine: paired by centre (within `tol` m)."""
    import json

    A, B = (json.loads(str(np.load(p)["objects"])) for p in (a_path, b_path))
    n_a = n_b = n_pair = 0
    d_c, d_e, rows = [], [], []
    for look in sorted(set(A) & set(B), key=lambda s: (len(s), s)):
        a, b = A[look], B[look]
        used, pairs = set(), 0
        for oa in a:
            best = min(((j, np.linalg.norm(np.subtract(oa["pose"][:2], ob["pose"][:2]))) for j, ob in enumerate(b)
                        if j not in used), key=lambda x: x[1], default=(None, 1e9))
            if best[1] <= tol:
                used.add(best[0])
                pairs += 1
                d_c.append(best[1])
                d_e.append(float(np.abs(np.subtract(oa["ext"], b[best[0]]["ext"])).max()))
        n_a, n_b, n_pair = n_a + len(a), n_b + len(b), n_pair + pairs
        rows.append(f"{look}: {len(a)} / {len(b)} objects, {pairs} paired")
    print("\n".join(rows))
    s = dict(a=n_a, b=n_b, paired=n_pair, centre_mm=float(np.median(d_c) * 1e3) if d_c else float("nan"),
             size_mm=float(np.median(d_e) * 1e3) if d_e else float("nan"))
    print(f"objects: {n_a} vs {n_b}, {n_pair} paired within {tol * 100:.0f} cm; paired centre diff median "
          f"{s['centre_mm']:.1f} mm, largest-side size diff median {s['size_mm']:.1f} mm")
    return s


def _iou(a, b) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def compare(a_path: str, b_path: str) -> dict:
    A, B = _load(a_path), _load(b_path)
    looks = sorted({k.split("|")[0] for k in list(A) + list(B)}, key=lambda s: (len(s), s))
    box_ious, txt_ious, rows = [], [], []
    for n in looks:
        boxes = sorted({k for k in list(A) + list(B) if k.startswith(f"{n}|box")})
        bi = [_iou(A[k][0], B[k][0]) if k in A and k in B else 0.0 for k in boxes]
        box_ious += bi
        line = [f"{n}: boxes " + " ".join(f"{x:.2f}" for x in bi)]
        for w in WORDS:
            a = [A[k] for k in sorted(A) if k.startswith(f"{n}|{w}|")]
            b = [B[k] for k in sorted(B) if k.startswith(f"{n}|{w}|")]
            pairs, used = [], set()
            for ma, sa in a:
                best = max(((j, _iou(ma, mb)) for j, (mb, _) in enumerate(b) if j not in used), key=lambda x: x[1],
                           default=(None, 0.0))
                if best[0] is not None and best[1] > 0:
                    used.add(best[0])
                pairs.append(best[1])
            pairs += [0.0] * (len(b) - len(used))
            txt_ious += pairs
            if pairs:
                line.append(f"{w!r} " + " ".join(f"{x:.2f}" for x in pairs) + f" ({len(a)}/{len(b)})")
        rows.append("; ".join(line))
    print("\n".join(rows))
    s = dict(box_n=len(box_ious), box_mean=float(np.mean(box_ious)) if box_ious else float("nan"),
             box_min=float(np.min(box_ious)) if box_ious else float("nan"),
             box_ge_09=float(np.mean(np.array(box_ious) >= 0.9)) if box_ious else float("nan"),
             text_n=len(txt_ious), text_mean=float(np.mean(txt_ious)) if txt_ious else float("nan"),
             text_ge_09=float(np.mean(np.array(txt_ious) >= 0.9)) if txt_ious else float("nan"))
    print(f"geometry prompts: {s['box_n']} masks, IoU mean {s['box_mean']:.3f}, min {s['box_min']:.3f}, "
          f">= 0.9: {s['box_ge_09']:.0%}")
    print(f"text prompts: {s['text_n']} masks (unpaired = 0), IoU mean {s['text_mean']:.3f}, >= 0.9: {s['text_ge_09']:.0%}")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("out")
    d.add_argument("--seg", default=None, help="torch | mlx (default: $ROPLAY_EYES_SEG / the platform's)")
    d.add_argument("--looks", default=LOOKS)
    d.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        dump(a.seg or os.environ.get("ROPLAY_EYES_SEG") or ("mlx" if sys.platform == "darwin" else "torch"), a.out,
             a.looks, a.limit)
    else:
        compare(a.a, a.b)
        if "objects" in np.load(a.a) and "objects" in np.load(a.b):
            compare_objects(a.a, a.b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
