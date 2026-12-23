"""The Mac half of the 12-22 person detector eval (docs/research/nav_sim2_sim2-person.md): pack the robot frames,
build the truth from two teachers + the hand review, score detectors (image level), the depth rule vs detector vs
fusion (floor level, on head RGB-D), and re-id separability. The GPU half is scripts/person_det_spark.py.

    PYTHONPATH=. .venv/bin/python scripts/person_det_eval.py pack <evalset>
    (on the Spark: person_det_spark.py teach / reid / trt; copy det_*.json, reid_*.npz back into <work>)
    PYTHONPATH=. .venv/bin/python scripts/person_det_eval.py gt <evalset> <work>
    PYTHONPATH=. .venv/bin/python scripts/person_det_eval.py score <evalset> <work> [--out results/nav_simbench/sim2-person]

Sets: A = robot 1 head RGB-D looks (nav_1221 look-arounds: shelves, conveyor, curtains, bucket, fire-extinguisher box,
seated people; capture_1211: a person seated behind a desk, cut off by the view); B = robot 2's head stereo (left,
1920 x 1536 -> 960) at the ping pong table (pp_1215, one player + passers-by); C = the vendor teleop session's head
colour (session_1214: seated people, the robot's own hands).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

ROBOT = Path(__file__).resolve().parents[1] / "data" / "robot"
TELEOP = Path.home() / "roplay_data" / "teleop_vendor" / "session_1214"
# Hand review 12-22 of the boxes only one teacher gave (index into that list, sorted by key; gt_review sheets):
REVIEW_TRUE = {21, 33, 34, 39, 40, 44, 45, 46, 47, 48, 64, 70, 71, 72, 78, 92, 113}  # a person (crouching, partial)
REVIEW_AMBIG = {0, 7, 16, 17, 20, 29, 35, 36, 37, 38, 41, 42, 43, 49, 50, 51, 52, 53, 59, 67, 68, 69, 73, 74, 75, 81,
                86, 87}  # can't tell at this size: ignored. The rest: false (an orange chair, a black chair, robot hands)
SIZE_BUCKETS = [(0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 9)]  # box height / image height
MATCH_M = 0.6  # floor distance for a floor-level match



def _load(p):
    return json.loads(Path(p).read_text())


def _save(obj, p) -> None:
    Path(p).write_text(json.dumps(obj))

def pack(out: str) -> None:
    from PIL import Image

    os.makedirs(out, exist_ok=True)
    man = []
    for f in sorted(glob.glob(str(ROBOT / "nav_1221/*/looks/look_*_raw.png"))):
        base = f[:-8]
        meta = _load(base + ".json")
        key = "A_" + f.split("/")[-3][:15] + "_" + os.path.basename(base)
        Image.open(f).convert("RGB").save(f"{out}/{key}.jpg", quality=95)
        d = np.load(base + "_depth.npz")["depth_m"]
        np.save(f"{out}/{key}_depth.npy", (np.nan_to_num(d) * 1000).astype(np.uint16))
        man.append(dict(key=key, set="A", src=f, joints=meta["joints"], size=[640, 400]))
    for f in sorted(glob.glob(str(ROBOT / "capture_1211/*_head_color.jpg"))):
        base = f[:-15]
        key = "A_cap1211_" + os.path.basename(base)
        shutil.copy(f, f"{out}/{key}.jpg")
        shutil.copy(base + "_head_depth.npy", f"{out}/{key}_depth.npy")
        man.append(dict(key=key, set="A", src=f, joints=_load(base + ".json").get("joints"), size=[640, 400]))
    for run in sorted(glob.glob(str(ROBOT / "pp_1215/*_sensors/stereo"))):
        for f in sorted(glob.glob(run + "/*_l.jpg"))[::4]:
            key = "B_" + run.split("/")[-2][:15] + "_" + os.path.basename(f)[:-4]
            im = Image.open(f)
            im.thumbnail((960, 960))
            im.save(f"{out}/{key}.jpg", quality=92)
            man.append(dict(key=key, set="B", seq=run.split("/")[-2], src=f, size=list(im.size)))
    for ep in sorted(glob.glob(str(TELEOP / "ep_*")))[::4]:
        for k, f in enumerate(sorted(glob.glob(ep + "/cams/head_color/*.jpg"))[::15]):
            key = "C_" + os.path.basename(ep)[:6] + f"_{k:04d}"
            im = Image.open(f)
            im.thumbnail((960, 960))
            im.convert("RGB").save(f"{out}/{key}.jpg", quality=92)
            man.append(dict(key=key, set="C", seq=os.path.basename(ep), src=f, size=list(im.size)))
    _save(man, f"{out}/manifest.json")


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _inside(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)


def gt(evalset: str, work: str) -> None:
    """Truth = RF-DETR-L >= 0.5 or Faster R-CNN v2 >= 0.7 (merged at IoU 0.5); boxes only one teacher gave are kept
    only if the hand review said person (REVIEW_*); weak boxes and the robot's own hands (set C) are ignore regions."""
    L, F = (_load(f"{work}/det_{n}.json") for n in ("large", "frcnn"))
    man = {m["key"]: m for m in _load(f"{evalset}/manifest.json")}
    auto, ign = {}, {}
    for k in L:
        cand = [b + ["L"] for b in L[k] if b[4] >= 0.5] + [b + ["F"] for b in F[k] if b[4] >= 0.7]
        kept = []
        for b in sorted(cand, key=lambda b: -b[4]):
            if all(iou(b, o) < 0.5 for o in kept):
                kept.append(b)
        other = {"L": F[k], "F": L[k]}
        auto[k] = [b[:4] + [b[5] + ("+" if any(iou(b, o) >= 0.5 for o in other[b[5]] if o[4] >= 0.3) else "")]
                   for b in kept]
        weak = [b for b in L[k] if 0.3 <= b[4] < 0.5] + [b for b in F[k] if 0.4 <= b[4] < 0.7]
        ign[k] = [b[:4] for b in weak if all(iou(b, o) < 0.5 for o in kept)]
    single = [(k, i) for k, v in sorted(auto.items()) for i, b in enumerate(v) if b[4] in ("F", "L")]
    verdict = {ki: ("true" if n in REVIEW_TRUE else "ambig" if n in REVIEW_AMBIG else "false")
               for n, ki in enumerate(single)}
    truth = {}
    for k, v in auto.items():
        H = man[k]["size"][1]
        truth[k] = []
        for i, b in enumerate(v):
            vd = verdict.get((k, i), "true")
            if vd == "ambig" or (k.startswith("C_") and b[3] > 0.85 * H and b[3] - b[1] < 0.6 * H):
                ign[k].append(b[:4])  # (set C: the robot's own hands at the view's bottom)
            elif vd == "true":
                truth[k].append(b[:4])
    _save({"truth": truth, "ignore": ign}, f"{work}/gt.json")
    print("truth boxes", sum(map(len, truth.values())), "ignore", sum(map(len, ign.values())))


def score_images(work: str, man: dict, names, sets="BC") -> dict:
    g = _load(f"{work}/gt.json")
    truth, ign = g["truth"], g["ignore"]
    res = {}
    for name in names:
        d = _load(f"{work}/det_{name}.json")
        for thr in (0.3, 0.4, 0.5, 0.6):
            for S in sets:
                tp, n = np.zeros(len(SIZE_BUCKETS)), np.zeros(len(SIZE_BUCKETS))
                fp = frames = 0
                for k, gk in truth.items():
                    if not k.startswith(S + "_"):
                        continue
                    frames += 1
                    used = set()
                    for b in sorted([b for b in d[k] if b[4] >= thr], key=lambda b: -b[4]):
                        j = max(range(len(gk)), key=lambda j: iou(b, gk[j]) if j not in used else -1, default=None)
                        if j is not None and j not in used and iou(b, gk[j]) >= 0.5:
                            used.add(j)
                        elif not any(_inside(b, z) > 0.5 or iou(b, z) > 0.3 for z in ign.get(k, []) + gk):
                            fp += 1
                    for j, b in enumerate(gk):
                        f = (b[3] - b[1]) / man[k]["size"][1]
                        bi = next(i for i, (lo, hi) in enumerate(SIZE_BUCKETS) if lo <= f < hi)
                        n[bi] += 1
                        tp[bi] += j in used
                res[f"{name}@{thr}/{S}"] = dict(recall=round(tp.sum() / max(1, n.sum()), 3),
                                                recall_by_h=[round(t / x, 3) if x else None for t, x in zip(tp, n)],
                                                n_by_h=n.astype(int).tolist(), fp_per_frame=round(fp / frames, 3))
    return res


def score_floor(evalset: str, work: str, man: dict, names) -> dict:
    """Set A on the floor: the depth rule (people_seen, no LiDAR in these looks) vs the detector lifted by its box's
    depth vs the fusions, each matched to the truth boxes lifted the same way (MATCH_M)."""
    from PIL import Image

    from roplay.perception.eyes.scene import HeadFrames
    from roplay.perception.person_det import PersonBox
    from roplay.runtime.navigation.person_boxes import fuse, lift_boxes
    from roplay.runtime.navigation.table_eyes import camera_floor_xy, head_points, people_seen

    truth = _load(f"{work}/gt.json")["truth"]
    dets = {n: _load(f"{work}/det_{n}.json") for n in names}
    tally: dict = {}

    def add(col, found, gxy):
        t = tally.setdefault(col, [0, 0, 0])
        used = set()
        for p in found:
            j = min((j for j in range(len(gxy)) if j not in used), key=lambda j: math.dist(p, gxy[j]), default=None)
            if j is not None and math.dist(p, gxy[j]) <= MATCH_M:
                used.add(j)
                t[0] += 1
            else:
                t[1] += 1
        t[2] += len(gxy) - len(used)

    frames = [m for m in man.values() if m["set"] == "A"]
    for m in frames:
        k = m["key"]
        f = HeadFrames(np.asarray(Image.open(f"{evalset}/{k}.jpg")), [np.load(f"{evalset}/{k}_depth.npy")], m["joints"])
        pts, uv = head_points(f)
        cam = camera_floor_xy(f)
        gxy = lift_boxes([PersonBox(*b[:4], 1.0) for b in truth.get(k, [])], pts, uv, (0, 0, 0), cam).xy
        kinds: list = []
        dep = people_seen(pts, (), (0, 0, 0), cam, uv=uv, kinds=kinds)
        add("depth_rule", dep, gxy)
        for n, d in dets.items():
            lb = lift_boxes([PersonBox(*b) for b in d[k] if b[4] >= 0.5], pts, uv, (0, 0, 0), cam).xy
            add(f"{n}@0.5", lb, gxy)
            for mode in ("and", "or", "veto"):
                add(f"{n}@0.5+{mode}", fuse(lb, dep, mode, depth_kinds=kinds), gxy)
    return {c: dict(tp=t[0], fp=t[1], fn=t[2], recall=round(t[0] / max(1, t[0] + t[2]), 3),
                    fp_per_frame=round(t[1] / len(frames), 3)) for c, t in tally.items()}


def score_reid(work: str) -> dict:
    """Same person (the ping pong player, set B, two different runs minutes apart) vs different people (set C's
    seated people): cosine sims of the embeddings. Optimistic: the others are on another camera / scene."""
    L = _load(f"{work}/det_large.json")
    res = {}
    for name in ("x0_25", "x1_0"):
        z = np.load(f"{work}/reid_{name}.npz")
        lab, run = [], []
        for s in z["keys"]:
            k, j = s.split("|")
            bx = [b for b in L[k] if b[4] >= 0.5]
            b = bx[int(j)]
            areas = [(q[2] - q[0]) * (q[3] - q[1]) for q in bx]
            if k.startswith("B_"):
                lab.append("player" if int(j) == int(np.argmax(areas)) and b[3] - b[1] > 60 else None)
            elif k.startswith("C_") and b[3] - b[1] > 60 and b[3] < 0.85 * 540:
                lab.append("c")
            else:
                lab.append(None)
            run.append(k[2:17])
        lab = np.array(lab, object)
        P, O = z["feats"][lab == "player"], z["feats"][lab == "c"]
        pr = np.array(run, object)[lab == "player"]
        rng = np.random.default_rng(0)
        i, j = rng.integers(0, len(P), 4000), rng.integers(0, len(P), 4000)
        m = pr[i] != pr[j]
        same = np.sum(P[i[m]] * P[j[m]], 1)
        diff = np.sum(P[rng.integers(0, len(P), 4000)] * O[rng.integers(0, len(O), 4000)], 1)
        res[name] = dict(n_same=int(len(P)), n_other=int(len(O)), same_mean=round(float(same.mean()), 3),
                         same_sd=round(float(same.std()), 3), same_p5=round(float(np.quantile(same, 0.05)), 3),
                         diff_mean=round(float(diff.mean()), 3), diff_sd=round(float(diff.std()), 3),
                         diff_p99=round(float(np.quantile(diff, 0.99)), 3),
                         auc=round(float((same[:, None] > diff[None, :]).mean()), 4))
    return res


def score(evalset: str, work: str, out: str) -> None:
    man = {m["key"]: m for m in _load(f"{evalset}/manifest.json")}
    names = [n for n in ("nano_sq", "small_sq", "medium_sq", "nano_256x384", "small_320x512")
             if os.path.exists(f"{work}/det_{n}.json")]
    res = {"image": score_images(work, man, names), "floor_A": score_floor(evalset, work, man, names),
           "reid": score_reid(work)}
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "person_det_eval.json").write_text(json.dumps(res, indent=1))
    for k, v in res["floor_A"].items():
        print(k, v)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pack":
        pack(sys.argv[2])
    elif cmd == "gt":
        gt(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[5] if len(sys.argv) > 5 else "results/nav_simbench/sim2-person")
