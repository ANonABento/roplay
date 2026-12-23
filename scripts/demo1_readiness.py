"""Demo 1 readiness from real looks (12-11 mat capture): which items the eyes -> twin -> rehearsal chain handles.

Offline only: nothing contacts a robot. Reads a stage sweep run (scripts/stage_sweep.py eyes + rehearse) and adds:

    P=.venv/bin/python ; RUN=out/demo1_1211/sweep
    $P scripts/demo1_readiness.py table  --run $RUN --out out/demo1_1211/table.json     # per item kind
    $P scripts/demo1_readiness.py spread --scene S.yaml --item obj_4 --pose-std 0.022 [--joints J.json] [--views]
        --out out/demo1_1211/spread_obj_4.json        # one item rehearsed at a given position spread, every try's fit
    $P scripts/demo1_readiness.py seq    --run $RUN --frame L03_00 --order "coke can,rubiks cube,clear bottle"
        --out out/demo1_1211/seq_L03.json             # picks one after another in the same look

`spread`: the scene's item with its pose_std set (copy; the file is not changed), rehearse_grips from the look's
joints (or --joints: a JSON with "joints"), each try's finger fit recorded (back_m: how far the grasp backed out
toward the fingertips, side_m: the clearance a side). Views (the unseen-space check) are dropped unless --views,
as scratchpad/can_slip/rh.py did.

`seq`: the voice path's rehearsal inputs (roplay.runtime.g2.rehearsed.RehearsedSkills.rehearsal_inputs /
run_rehearsal): merge_lift off (pick and drop separate), rest = the look's start pose, ready = more items to come,
the scene's position spreads. After a pass the picked item leaves the table and stands in the bin where it was let go
(`_with_binned`), as the next fresh look plus the session's bin bookkeeping would give; the next pick starts where
the last rehearsal's hand ended (its ready pose, else the start pose). A failed pick ends the sequence.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

# failure class of a rehearsal refusal, from stage_sweep.bucket's one word
CLASS_OF = {"slip": "physics", "too far": "reach/plan", "bin too far": "reach/plan", "reach": "reach/plan",
            "too close": "reach/plan", "unseen space": "reach/plan", "drop": "reach/plan", "no bin": "eyes",
            "timeout": "tooling", "error": "tooling", "other": "?", "ok": "-"}


def failure_class(bucket: str) -> str:
    """stage_sweep.bucket's word -> eyes | reach/plan | physics | tooling."""
    return CLASS_OF.get(bucket, "?")


def kind_of(name: str) -> str:
    """The item kind of a key name ('coke can 2' -> 'coke can'; the flashlight standing / lying stay apart)."""
    return re.sub(r"\s*\d+$", "", name)


def _load_run(run: Path) -> List[Dict]:
    looks = []
    for f in sorted((run / "eyes").glob("*/stages.json")):
        st = json.loads(f.read_text())
        rj = f.parent / "rehearse.json"
        st["picks"] = json.loads(rj.read_text()).get("picks", []) if rj.exists() else None
        st["dir"] = str(f.parent)
        looks.append(st)
    return looks


def _med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 1) if v else None


def table(a) -> int:
    from stage_sweep import bucket

    looks = _load_run(Path(a.run))
    spots: Dict[str, Dict[str, str]] = {}  # frame -> item -> the mat's spot (the key's at_spot)
    if a.key:
        import yaml

        spots = {f: (k or {}).get("at_spot") or {} for f, k in yaml.safe_load(Path(a.key).read_text())["frames"].items()}
    rows: Dict[str, Dict] = defaultdict(lambda: dict(frames=0, masked=0, offered=0, phrases=0, named=0, shapes=Counter(),
                                                     size_err=[], pose_std=[], centre=[], fit_ok=0, picks=[]))
    for lk in looks:
        s = lk["stages"]
        seg = s.get("segment") or {}
        missed = seg.get("missed") or []
        why_missed = seg.get("why_missed") or {}
        names = list((seg.get("map") or {})) + list(missed)
        for n in names:
            r = rows[kind_of(n)]
            r["frames"] += 1
            r["masked"] += n in (seg.get("map") or {}) or not str(why_missed.get(n, "")).startswith(("no mask", "under"))
            r["offered"] += n in (seg.get("map") or {})
        for p in (s.get("naming") or {}).get("phrases", []):
            if p.get("want") in (None, "none") or isinstance(p.get("want"), list):
                continue
            r = rows[kind_of(p["want"])]
            r["phrases"] += 1
            r["named"] += p.get("grade") == "pass"
        for i in (s.get("fit") or {}).get("items", []):
            r = rows[kind_of(i["item"])]
            r["shapes"][i.get("shape")] += 1
            r["size_err"].append(i.get("size_err_mm"))
            r["pose_std"].append(i.get("pose_std_mm"))
            r["fit_ok"] += bool(i.get("ok"))
            if i.get("at") and i.get("xy"):
                r["centre"].append(1e3 * ((i["xy"][0] - i["at"][0]) ** 2 + (i["xy"][1] - i["at"][1]) ** 2) ** 0.5)
        for p in lk["picks"] or []:
            b = bucket(p.get("why"))
            fit = next((i for i in (s.get("fit") or {}).get("items", []) if i["item"] == p["item"]), {})
            rows[kind_of(p["item"])]["picks"].append(dict(
                frame=lk["name"], item=p["item"], ok=p["ok"], slip_risk=bool(p.get("slip_risk")), grip=p.get("grip"),
                secs=p.get("secs"), bucket=b, cls=failure_class(b) if not p["ok"] else "-", why=(p.get("why") or "")[:240],
                geom=p.get("geom"), tries=[t.get("grip") for t in p.get("tries", [])], shape=fit.get("shape"),
                pose_std_mm=fit.get("pose_std_mm"), size_cm=fit.get("size_cm"), xy=fit.get("xy"), at=fit.get("at"),
                spot=spots.get(lk["name"], {}).get(p["item"])))
        if lk["picks"] is not None:  # a rehearsed look's key item the eyes never offered: an eyes failure, no rehearsal
            for n in missed:
                rows[kind_of(n)]["picks"].append(dict(frame=lk["name"], item=n, ok=False, slip_risk=False, grip=None, secs=None,
                                                      bucket="not offered", cls="eyes", why=f"not offered: {why_missed.get(n)}",
                                                      geom=None, tries=[], spot=spots.get(lk["name"], {}).get(n)))
    out = {}
    for k, r in sorted(rows.items()):
        pk = r["picks"]
        out[k] = dict(frames=r["frames"], masked=r["masked"], offered=r["offered"], named=f"{r['named']}/{r['phrases']}",
                      shapes=dict(r["shapes"]), fit_ok=f"{r['fit_ok']}/{sum(r['shapes'].values())}",
                      size_err_mm=_med(r["size_err"]), pose_std_mm=_med(r["pose_std"]), centre_mm=_med(r["centre"]),
                      rehearsed=len(pk), passed=sum(p["ok"] for p in pk), slip_risk=sum(p["ok"] and p["slip_risk"] for p in pk),
                      secs_median=_med([p["secs"] for p in pk]),
                      classes=dict(Counter(p["cls"] for p in pk if not p["ok"])), picks=pk)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f"{'kind':20s} {'off/fr':>7s} {'named':>7s} {'shapes':34s} {'std':>5s} {'ctr':>5s} {'pass':>6s} {'s med':>6s} fails")
    for k, v in out.items():
        print(f"{k:20s} {v['offered']:>3d}/{v['frames']:<3d} {v['named']:>7s} {json.dumps(v['shapes']):34s} "
              f"{v['pose_std_mm'] or '-':>5} {v['centre_mm'] or '-':>5} {v['passed']:>2d}/{v['rehearsed']:<3d} "
              f"{v['secs_median'] or '-':>6} {v['classes']}")
    if spots:  # by place on the mat: passes / rehearsals per kind and spot
        print("\nby spot (passed/tried):")
        for k, v in out.items():
            by = defaultdict(list)
            for p in v["picks"]:
                by[p.get("spot") or "?"].append(p["ok"])
            print(f"  {k:20s} " + "  ".join(f"{s} {sum(o)}/{len(o)}" for s, o in sorted(by.items())))
    return 0


# --- one item at a given spread -------------------------------------------------------------------------------------
def _capture_tries():
    """Patch roplay.sim.rehearse.rehearse (what rehearse_grips calls per try) to keep each try's result; returns the
    list it fills. Needs the tries run here, not in forked workers (ROPLAY_REHEARSAL_PAR=off)."""
    import roplay.sim.rehearse as R

    got: List[Dict] = []
    real = R.rehearse

    def wrapped(*args, **kw):
        out = real(*args, **kw)
        got.append(out)
        return out

    R.rehearse = wrapped
    return got


def _joints(a, look_dir: Optional[Path] = None) -> Dict[str, float]:
    if a.joints:
        j = json.loads(Path(a.joints).read_text())
        j = j.get("joints", j)
    else:
        j = json.loads((look_dir / "stages.json").read_text())["joints"]
    return {k: float(v) for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def spread(a) -> int:
    os.environ["ROPLAY_REHEARSAL_PAR"] = "off"
    from stage_sweep import bucket, grip_geom_brief

    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    m = load(a.scene)
    if not a.views:
        m.views = []
    it = next(i for i in m.items if i.name == a.item)
    was = list(it.pose_std or [])
    if a.pose_std is not None:
        it.pose_std = [a.pose_std, (it.pose_std or [0.0, 0.0])[1]]
    tries = _capture_tries()
    t0 = time.perf_counter()
    r = rehearse_grips(m, a.item, _joints(a, Path(a.scene).parent), arms=["left", "right"] if a.arms == "both" else [a.arms],
                       log=lambda s: print(s, flush=True))
    secs = time.perf_counter() - t0
    rows = []
    for t in tries:
        pk = ((t.get("pick") or {}).get("data") or {})
        rows.append(dict(grip=pk.get("grip"), ok=bool(t.get("ok")), why=str(t.get("why"))[:240], geom=grip_geom_brief(t),
                         stall_expected_mm=None if pk.get("stall_expected_m") is None else round(pk["stall_expected_m"] * 1e3, 1),
                         plan_notes=list(pk.get("plan_notes") or [])[:40]))  # (why each grip was dropped, when none was)
    out = dict(scene=str(a.scene), item=a.item, shape=it.shape, dims_mm=[round(d * 1e3, 1) for d in it.dims],
               xy=[round(it.x, 4), round(it.y, 4)], pose_std_was=was, pose_std=it.pose_std, views=bool(a.views),
               ok=bool(r.get("ok")), why=None if r.get("ok") else str(r.get("why"))[:300], slip_risk=r.get("slip_risk"),
               bucket=bucket(None if r.get("ok") else r.get("why")), secs=round(secs, 1), tries=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "tries"}, default=str))
    for t in rows:
        print("  ", json.dumps(t, default=str))
    return 0


# --- picks one after another ------------------------------------------------------------------------------------------
def with_binned(meas, binned: List[Dict]):
    """The scene with what was dropped standing in the bin where it was let go (RehearsedSkills._with_binned)."""
    from roplay.sim.tabletop import ItemMeas

    extra = [ItemMeas(name=f"binned_{k}", kind=b["kind"], shape=b["shape"] if b["shape"] in ("cylinder", "box") else "box",
                      dims=b["dims"] if b["shape"] in ("cylinder", "box") else b["dims"][:3], x=b["x"], y=b["y"], mass=b["mass"])
             for k, b in enumerate(binned)]
    return meas.model_copy(update={"items": list(meas.items) + extra})


def picked_off(meas, oid: str, out: Dict) -> Optional[Dict]:
    """After a passing pick of `oid`: the table without it, and where it lies in the bin (None: no drop spot)."""
    spot = (((out.get("drop") or {}).get("data") or {}).get("spot_xyz"))
    it = next(i for i in meas.items if i.name == oid)
    b = None if not spot else dict(kind=it.kind, shape=it.shape, dims=list(it.dims), x=float(spot[0]), y=float(spot[1]),
                                   mass=float(it.mass) if it.mass is not None else 0.1)
    return b


def seq(a) -> int:
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "off")
    from stage_sweep import bucket, grip_geom_brief

    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load, pose_stds

    run = Path(a.run)
    look = next(p.parent for p in (run / "eyes").glob("*/stages.json") if json.loads(p.read_text())["name"] == a.frame)
    st = json.loads((look / "stages.json").read_text())
    meas = load(look / "scene.yaml")
    keyed = st.get("key_items") or {}
    order = [s.strip() for s in a.order.split(",")]
    start = _joints(a, look)
    joints = dict(start)
    binned: List[Dict] = []
    rows = []
    prev_end = "start"
    for k, name in enumerate(order):
        oid = keyed.get(name)
        if oid is None or all(i.name != oid for i in meas.items):
            rows.append(dict(item=name, ok=False, why="not an item in the look (eyes)", cls="eyes"))
            break
        scene = with_binned(meas, binned)
        more = k < len(order) - 1
        t0 = time.perf_counter()
        out = rehearse_grips(scene, oid, joints, arms=["left", "right"], record=False, pose_std=pose_stds(meas),
                             merge_lift=False, rest=start, ready=more and not a.no_ready)
        secs = time.perf_counter() - t0
        b = bucket(None if out.get("ok") else out.get("why"))
        rest = out.get("rest")
        ends = "ready" if rest and any(abs(v - start.get(j, v)) > 0.01 for j, v in rest.items()) else "start"
        rows.append(dict(item=name, oid=oid, ok=bool(out.get("ok")), slip_risk=bool(out.get("slip_risk")),
                         grip=((out.get("pick") or {}).get("data") or {}).get("grip"), geom=grip_geom_brief(out),
                         secs=round(secs, 1), timing=out.get("timing"), bucket=b,
                         cls=failure_class(b) if not out.get("ok") else "-", why=None if out.get("ok") else str(out.get("why"))[:300],
                         tries=[t.get("grip") for t in out.get("tries", [])], started="tucked (look)" if k == 0 else prev_end,
                         ends=ends))
        print(json.dumps(rows[-1], default=str)[:600], flush=True)
        if not out.get("ok"):
            break
        spot = picked_off(meas, oid, out)
        meas = meas.model_copy(update={"items": [i for i in meas.items if i.name != oid]})
        if spot is not None:
            binned.append(spot)
        if rest and ends == "ready":
            joints = {**joints, **{j: float(v) for j, v in rest.items()}}
        else:
            joints = dict(start)
        prev_end = ends
    res = dict(run=str(run), frame=a.frame, look=str(look), order=order, ready=not a.no_ready,
               ok=len(rows) == len(order) and all(r["ok"] for r in rows), total_s=round(sum(r.get("secs") or 0 for r in rows), 1),
               picks=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"{a.frame}: {'PASS' if res['ok'] else 'FAIL'} {sum(r['ok'] for r in rows)}/{len(order)} in {res['total_s']} s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--run", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--key", default=None, help="the answer key (answers.yaml): each item's mat spot (at_spot)")
    s = sub.add_parser("spread")
    s.add_argument("--scene", required=True)
    s.add_argument("--item", required=True)
    s.add_argument("--pose-std", type=float, default=None, help="1 sigma xy, m (default: the scene's own)")
    s.add_argument("--joints", default=None, help="a JSON with the start joints (default: the look's stages.json)")
    s.add_argument("--views", action="store_true", help="keep the unseen-space check (rh.py dropped it)")
    s.add_argument("--arms", default="both")
    s.add_argument("--out", required=True)
    q = sub.add_parser("seq")
    q.add_argument("--run", required=True)
    q.add_argument("--frame", required=True)
    q.add_argument("--order", required=True, help="key item names, comma separated")
    q.add_argument("--joints", default=None)
    q.add_argument("--no-ready", action="store_true", help="every pick back to the start pose (no ready pose)")
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"table": table, "spread": spread, "seq": seq}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
