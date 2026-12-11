"""Label generator for the offline grasp proposer (docs/research/grasp_proposer_warp_design.md). TWIN ONLY, offline.

    # stage-1 / stage-2 labels: realistic-bench scenes (both tables x seeds) + the robot days' looks, one shard per look
    PYTHONPATH=. python scripts/analysis/grasp_labels.py labels --seeds 0-99 --looks --workers 12 --out out/glab/run1
    # physics hold labels for a sample: pinned CPU rehearsals record close -> lift -> carry, then one MuJoCo Warp batch per
    # look (nominal + the 4 pessimistic draws), with the CPU replay (grip_draws.run_draw) of every pair as reference
    PYTHONPATH=. python scripts/analysis/grasp_labels.py physics --labels out/glab/run1 --looks-n 40 --per-look 4 \
        --workers 4 --out out/glab/run1/physics
    PYTHONPATH=. python scripts/analysis/grasp_labels.py summary --labels out/glab/run1

Shards: <out>/shards/<look>.npz (per-grip arrays, see roplay.learn.grasp_labels.label_look) + <look>.json (the look's
scalars, times, stage-1 reports, stage-2 reasons). Physics: <out>/<look>.json (per grip: the rehearsal's verdict,
the Warp verdict per draw, the CPU replay per draw, times).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core per worker: the stage-1 / stage-2 times are single-core times

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SKILL_KINDS = ("paper cup",)  # kinds the skill library grips (the search doesn't plan them: not labelled)


def _seeds(s: str):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _scene(spec):
    from roplay.learn import grasp_labels as GL

    if spec[0] == "look":
        meas, joints, asked = GL.recorded_look(spec[1])
        return meas, joints, asked[0]
    meas, joints, asked = GL.gen_scene(spec[0], spec[1])
    kinds = {it.name: it.kind for it in meas.items}
    tg = [a for a in asked if kinds[a] not in SKILL_KINDS]
    rng = np.random.default_rng(4242 + spec[1] + (0 if spec[0] == "cube_right" else 100000))
    return meas, joints, (tg[int(rng.integers(len(tg)))] if tg else None)


def _name(spec):
    return f"look_{spec[1]}" if spec[0] == "look" else f"{spec[0]}_{spec[1]:04d}"


def label_job(args):
    spec, out, max_stage2, n_neg = args
    os.environ["ROPLAY_DATA"] = str(Path(out) / "rdata" / _name(spec))  # (the twin's own logs: away from the repo)
    from roplay.learn import grasp_labels as GL

    t0 = time.perf_counter()
    name = _name(spec)
    try:
        meas, joints, item = _scene(spec)
        if item is None:
            return {"look": name, "status": "no_target"}
        rec = GL.label_look(meas, joints, item, max_stage2=max_stage2, n_neg=n_neg, seed=zlib.crc32(name.encode()))
    except Exception as e:  # noqa: BLE001
        return {"look": name, "status": f"error: {type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}
    rec["look"] = name
    rec["spec"] = list(spec)
    rec["wall_s"] = time.perf_counter() - t0
    arrays = {k: v for k, v in rec.items() if isinstance(v, np.ndarray)}
    meta = {k: _jsonable(v) for k, v in rec.items() if not isinstance(v, np.ndarray)}
    sh = Path(out) / "shards"
    sh.mkdir(parents=True, exist_ok=True)
    if arrays:
        np.savez_compressed(sh / f"{name}.npz", **arrays)
    (sh / f"{name}.json").write_text(json.dumps(meta))
    return {"look": name, "status": rec.get("status"), "n": rec.get("n"), "wall_s": round(rec["wall_s"], 1),
            "s1": round(rec.get("full_stage1_s", 0), 1), "s2": round(rec.get("stage2_s", 0), 1)}


def cmd_labels(a):
    specs = [("look", n) for n in (a.look_names or [])]
    if a.looks:
        from roplay.learn.grasp_labels import LOOKS

        specs += [("look", n) for n in LOOKS]
    specs += [(t, s) for s in _seeds(a.seeds) for t in a.tables] if a.seeds else []
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in (out / "shards").glob("*.json")} if (out / "shards").exists() else set()
    specs = [s for s in specs if _name(s) not in done]
    print(f"{len(specs)} looks to label ({len(done)} done), {a.workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out / "labels.log", "a") as log:
        futs = [ex.submit(label_job, (s, str(out), a.max_stage2, a.n_neg)) for s in specs]
        for k, f in enumerate(as_completed(futs)):
            r = f.result()
            r["t"] = round(time.perf_counter() - t0, 1)
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"[{k + 1}/{len(specs)}] {json.dumps({x: y for x, y in r.items() if x != 'tb'})}", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------------------
# physics
# ------------------------------------------------------------------------------------------------------------
def physics_job(args):
    name, spec, grips, out, det, split = args
    os.environ["ROPLAY_DATA"] = str(Path(out) / "rdata" / name)
    if split:  # the free-space legs kinematic (roplay.sim.split): a cheaper recording of the same contact windows
        os.environ["ROPLAY_REHEARSAL_SPLIT"] = split
    import warp as wp

    wp.config.quiet = True
    from roplay.learn import grasp_labels as GL
    from roplay.sim.grip_draws import run_draw
    from roplay.sim.rehearse import PESSIMISTIC_DRAWS, default_draw
    from roplay.sim.warp_grips import run_batch

    res = {"look": name, "grips": [], "t_cpu_rehearsal_s": 0.0}
    try:
        meas, joints, item = _scene(tuple(spec))
        segs = []
        for g in grips:
            t1 = time.perf_counter()
            seg, v = GL.pinned_rehearsal(meas, joints, item, g)
            res["t_cpu_rehearsal_s"] += time.perf_counter() - t1
            res["grips"].append(v)
            if seg is not None:
                segs.append((len(res["grips"]) - 1, seg))
        draws = [default_draw()] + list(PESSIMISTIC_DRAWS)
        res["draws"] = [d.short() for d in draws]
        if segs:
            pairs = [(s, d) for _, s in segs for d in draws]
            timing = {}
            t1 = time.perf_counter()
            gpu = run_batch(pairs, nconmax=96, njmax=768, timing=timing, deterministic=det)
            res["t_warp_s"] = time.perf_counter() - t1
            res["warp_timing"] = timing
            res["warp_worlds"] = len(pairs)
            res["warp_steps_total"] = int(sum(len(s.ctrl) for s, _ in pairs))
            t1 = time.perf_counter()
            cpu = [run_draw(s, d).to_dict() for s, d in pairs]
            res["t_cpu_replay_s"] = time.perf_counter() - t1
            k = 0
            for gi, _ in segs:
                res["grips"][gi]["warp"] = [_jsonable(x) for x in gpu[k:k + len(draws)]]
                res["grips"][gi]["cpu_replay"] = [_jsonable(x) for x in cpu[k:k + len(draws)]]
                k += len(draws)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["tb"] = traceback.format_exc()[-3000:]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{name}.json").write_text(json.dumps(_jsonable(res)))
    return {"look": name, "n": len(res["grips"]), "segs": sum(1 for g in res["grips"] if g.get("segment")),
            "cpu_s": round(res["t_cpu_rehearsal_s"], 1), "warp_s": round(res.get("t_warp_s", 0), 1),
            "error": res.get("error")}


def cmd_physics(a):
    lab = Path(a.labels) / "shards"
    rng = np.random.default_rng(a.seed)
    metas = sorted(lab.glob("*.json"))
    jobs = []
    for p in metas:
        m = json.loads(p.read_text())
        if m.get("status") != "ok" or not m.get("n"):
            continue
        z = np.load(p.with_suffix(".npz"))
        s2 = z["stage2"]
        order = [i for i in m["hand_order"] if s2[i] == 1]
        if not order:
            continue
        pick = [order[0]] + list(rng.permutation(order[1:])[:a.per_look - 1])
        jobs.append((m["look"], m["spec"], [m["names"][i] for i in pick]))
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    else:
        looks = [j for j in jobs if j[0].startswith("look_")]
        gen = [j for j in jobs if not j[0].startswith("look_")]
        gen = [gen[i] for i in sorted(rng.permutation(len(gen))[:max(0, a.looks_n - len(looks))])]
        jobs = looks + gen
    out = Path(a.out)
    done = {p.stem for p in out.glob("*.json")} if out.exists() else set()
    jobs = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} looks, {sum(len(j[2]) for j in jobs)} grips, {a.workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(physics_job, (n, s, g, str(out), a.det, a.split)) for n, s, g in jobs]
        for k, f in enumerate(as_completed(futs)):
            print(f"[{k + 1}/{len(jobs)}] t={time.perf_counter() - t0:.0f}s {json.dumps(f.result())}", flush=True)


# ------------------------------------------------------------------------------------------------------------
def load_shards(labels: str):
    """(metas, arrays) of every labelled look."""
    sh = Path(labels) / "shards"
    metas, arrs = [], []
    for p in sorted(sh.glob("*.json")):
        m = json.loads(p.read_text())
        if m.get("status") != "ok" or not m.get("n"):
            continue
        metas.append(m)
        arrs.append(dict(np.load(p.with_suffix(".npz"))))
    return metas, arrs


def cmd_summary(a):
    from roplay.learn.grasp_labels import STAGES

    metas, arrs = load_shards(a.labels)
    log = [json.loads(x) for x in open(Path(a.labels) / "labels.log")] if (Path(a.labels) / "labels.log").exists() else []
    bad = [r for r in log if r.get("status") != "ok"]
    n = sum(m["n"] for m in metas)
    st = np.concatenate([z["stage1"] for z in arrs])
    s2 = np.concatenate([z["stage2"] for z in arrs])
    kept = st == 0
    print(f"looks labelled: {len(metas)} (+{len(bad)} not: {sorted({str(r.get('status'))[:60] for r in bad})})")
    print(f"grips: {n} stage-1 labels; stage-1 kept {int(kept.sum())} ({kept.mean():.1%})")
    print("stage-1 drop-outs:", {STAGES[k]: int((st == k).sum()) for k in np.unique(st)})
    lab2 = s2 >= 0
    print(f"stage-2 labels: {int(lab2.sum())}; on stage-1 kept: {int((lab2 & kept).sum())}, pass {int((s2[kept] == 1).sum())} "
          f"({(s2[kept & lab2] == 1).mean():.1%}); on stage-1 refused (negatives): {int((lab2 & ~kept).sum())}, pass "
          f"{int((s2[~kept] == 1).sum())}")
    per = [(m["look"], m["kind"], int((z['stage1'] == 0).sum()), int((z['stage2'] == 1).sum())) for m, z in zip(metas, arrs)]
    print(f"looks with >=1 stage-2 pass: {sum(1 for p in per if p[3] > 0)}/{len(per)}")
    by = {}
    for m, z in zip(metas, arrs):
        by.setdefault(m["kind"], []).append(((z["stage1"] == 0).mean(), (z["stage2"] == 1).sum() / max(1, (z["stage1"] == 0).sum())))
    for k, v in sorted(by.items()):
        v = np.array(v)
        print(f"  {k:10s} looks {len(v):3d}  stage-1 keep {v[:, 0].mean():.1%}  stage-2 pass | kept {v[:, 1].mean():.1%}")
    T = {k: np.array([m.get(k, np.nan) for m in metas], float) for k in ("rt_stage1_s", "full_stage1_s", "stage2_s", "wall_s", "setup_s")}
    s2ms = np.concatenate([z["stage2_ms"][z["stage2"] >= 0] for z in arrs])
    for k, v in T.items():
        print(f"time {k:14s} median {np.nanmedian(v):6.2f} s  p90 {np.nanpercentile(v, 90):6.2f}  sum {np.nansum(v) / 3600:.2f} h")
    print(f"stage-2 per grip: median {np.median(s2ms):.0f} ms, mean {s2ms.mean():.0f} ms, p90 {np.percentile(s2ms, 90):.0f} ms")
    print(f"grips per look: {n / len(metas):.0f}; stage-2 checks per look: {lab2.sum() / len(metas):.0f}")


def cmd_physics_summary(a):
    """Warp vs the CPU: the nominal draw against the full CPU rehearsal's own hold verdict, and every draw against the
    CPU replay of the same segment (grip_draws.run_draw); times per stage."""
    rows = []
    for d in a.physics:
        for p in sorted(Path(d).glob("*.json")):
            rows.append(json.loads(p.read_text()))
    grips = [g for r in rows for g in r["grips"]]
    seg = [g for g in grips if g.get("warp")]
    print(f"looks {len(rows)}, grips pinned {len(grips)}, with a segment {len(seg)}; errors "
          f"{[r['look'] for r in rows if r.get('error')]}")
    reh_held = np.array([not g["lost_text"] for g in seg])
    w_nom = np.array([g["warp"][0]["held"] for g in seg])
    c_nom = np.array([g["cpu_replay"][0]["held"] for g in seg])
    w_all = np.array([all(x["held"] for x in g["warp"]) for g in seg])
    c_all = np.array([all(x["held"] for x in g["cpu_replay"]) for g in seg])
    print(f"CPU rehearsal: held {reh_held.sum()}/{len(seg)} (rehearsal ok {sum(g['ok'] for g in seg)})")

    def tab(x, y, nx, ny):
        print(f"  {nx} vs {ny}: agree {(x == y).sum()}/{len(x)} ({(x == y).mean():.1%}); "
              f"both held {(x & y).sum()}, both lost {(~x & ~y).sum()}, {nx} held/{ny} lost {(x & ~y).sum()}, "
              f"{nx} lost/{ny} held {(~x & y).sum()}")

    tab(w_nom, reh_held, "Warp nominal", "CPU rehearsal")
    tab(c_nom, reh_held, "CPU replay nominal", "CPU rehearsal")
    tab(w_nom, c_nom, "Warp nominal", "CPU replay nominal")
    tab(w_all, c_all, "Warp all-5-draws", "CPU replay all-5-draws")
    W = np.array([[x["held"] for x in g["warp"]] for g in seg])
    Cc = np.array([[x["held"] for x in g["cpu_replay"]] for g in seg])
    print(f"  per (grip, draw) pair: agree {(W == Cc).sum()}/{W.size} ({(W == Cc).mean():.1%}); Warp held "
          f"{W.sum()}, CPU held {Cc.sum()}")
    names = rows[0].get("draws") if rows else []
    for k, nm in enumerate(names or []):
        print(f"    {nm:40s} agree {(W[:, k] == Cc[:, k]).sum()}/{len(W)}  Warp held {W[:, k].sum()} CPU held {Cc[:, k].sum()}")
    t_reh = np.array([g["wall_s"] for g in grips])
    print(f"time: CPU pinned rehearsal per grip median {np.median(t_reh):.1f} s mean {t_reh.mean():.1f} s")
    ws = [(r.get("warp_worlds", 0), r.get("t_warp_s", 0), r.get("warp_timing", {}).get("groups", [])) for r in rows if r.get("warp_worlds")]
    tw = sum(t for _, t, _ in ws)
    nw = sum(n for n, _, _ in ws)
    run = sum(gr["run_s"] for _, _, g in ws for gr in g)
    setup = sum(gr["setup_s"] for _, _, g in ws for gr in g)
    print(f"Warp: {nw} worlds in {len(ws)} batches, {tw:.0f} s wall ({nw / max(tw, 1e-9):.2f} worlds/s; run {run:.0f} s, "
          f"setup+compile {setup:.0f} s); median batch {np.median([n for n, _, _ in ws]):.0f} worlds")
    cr = sum(r.get("t_cpu_replay_s", 0) for r in rows)
    print(f"CPU replay: {nw} pairs in {cr:.0f} s on one core ({nw / max(cr, 1e-9):.2f} pairs/s)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("labels")
    p.add_argument("--tables", nargs="+", default=["demo_table", "cube_right"])
    p.add_argument("--seeds", default="0-99")
    p.add_argument("--looks", action="store_true", help="also the robot days' looks (grasp_labels.LOOKS)")
    p.add_argument("--look-names", nargs="*")
    p.add_argument("--max-stage2", type=int, default=400)
    p.add_argument("--n-neg", type=int, default=8)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", required=True)
    p = sp.add_parser("physics")
    p.add_argument("--labels", required=True)
    p.add_argument("--looks-n", type=int, default=40)
    p.add_argument("--per-look", type=int, default=4)
    p.add_argument("--only", nargs="*")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--det", type=int, default=3)
    p.add_argument("--split", default=None, help="ROPLAY_REHEARSAL_SPLIT for the recording rehearsals (on / carry)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    p = sp.add_parser("summary")
    p.add_argument("--labels", required=True)
    p = sp.add_parser("physics-summary")
    p.add_argument("physics", nargs="+")
    a = ap.parse_args(argv)
    {"labels": cmd_labels, "physics": cmd_physics, "summary": cmd_summary,
     "physics-summary": cmd_physics_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
