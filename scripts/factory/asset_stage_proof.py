"""Factory jobs on real clips, through intake -> evidence -> sim_build, to show the item sizes the sim-build stage
stores, the bodies it builds, and the named need when a clip has no good frames.

    python scripts/factory/asset_stage_proof.py CLIPS_DIR --root JOBS_ROOT [--only NAME]

CLIPS_DIR holds clip folders (roplay/factory/assets/provider.py; `asset_bench.py export-clip` writes them from a
benchmark run, `asset_points.py` adds MoGe-2 points on this machine). The jobs below name the clips of the
2026-12-09 proof (docs/research/asset_bench.md, "In the factory"); a job whose clip is not there is skipped.
Prints one markdown table row per item and writes nothing but the job folders.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.factory import Runner, create_job  # noqa: E402
from roplay.factory.spec import TaskSpec  # noqa: E402

# name -> (clip folder, task items, sim_build.assets options)
JOBS = {
    "hot3d_521": ("hot3d_clip-002521", ["parmesan can", "white mug"], {}),
    "hot3d_521_need": ("hot3d_clip-002521", ["white mug", "keyboard"], {}),
    "hot3d_041": ("hot3d_clip-002041", ["soup can", "ranch bottle", "potato masher", "bowl"], {}),
    "hot3d_041_known_can": ("hot3d_clip-002041", ["ranch bottle", "potato masher", "bowl"],
                            {"known_item": {"item": "soup can", "dims_m": [0.0817, 0.0659, 0.0658]}}),
    "dexycb_153103": ("dexycb_153103", ["cracker box", "mustard bottle", "power drill"], {"camera_height_m": 0}),
    "dexycb_153103_height": ("dexycb_153103", ["cracker box", "mustard bottle", "power drill"], {}),  # clip.json has the height
    "dexycb_153103_need": ("dexycb_153103", ["cracker box", "large clamp"], {}),
}
STAGES = ("intake", "evidence", "sim_build")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips")
    ap.add_argument("--root", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--suffix", default="", help="added to the job ids (e.g. _mac for clips whose points were made on the Mac)")
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    fmt = lambda v: " x ".join(f"{x:.0f}" for x in v) if v else ""  # noqa: E731
    print("| job | item | verdict | twin body | measured mm | +- sigma mm | truth mm | body or measured vs truth mm | catalogue mm (delta) | anchor | frames used |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (clip, items, assets) in JOBS.items():
        folder = Path(a.clips).expanduser() / clip
        if (a.only and name != a.only) or not (folder / "clip.json").is_file():
            continue
        spec = TaskSpec(task_id=name, request=f"put the {' and the '.join(items)} into the bin", items=items,
                        success_check="the items are in the bin", route="planner", route_reason="rigid items; proof of the sim-build item sizes",
                        stage_options={"evidence": {"clips": [str(folder)], "min_takes": 0},
                                       "sim_build": {"seeds": a.seeds, **({"assets": assets} if assets else {})}})
        job = create_job(spec, root=a.root, job_id=name + a.suffix)
        runner = Runner(job)
        for st in STAGES:
            runner.run(only=st)
        r = job.result("sim_build")
        out = r.outputs if r else {}
        scene = json.loads((job.stage_dir("sim_build") / "scene.json").read_text()) if r else {}
        for it in items:
            rec = (out.get("item_assets") or {}).get(it)
            if rec is None:
                print(f"| {name}{a.suffix} | {it} | {r.verdict if r else 'not run'} | | (not in the clip) | | | | | | |")
                continue
            est = rec["estimate"]
            body = rec.get("body")
            built = [b for c in scene.get("checked", []) for b in c.get("bodies", {}).values() if b["kind"] == rec.get("twin_kind")]
            kind = rec.get("twin_kind", "")
            what = (f"new {body['shape']} {fmt(body['dims_mm'])}" if body else (f"kind `{kind}`" if kind else "none"))
            if built and body:
                what += f" (built on {len(built)} table(s))"
            err = rec.get("body_error_mm") or rec.get("error_mm")
            cat = f"{fmt(rec['catalogue_dims_mm'])} ({', '.join(f'{d:+.0f}' for d in rec['delta_mm'])})" if "delta_mm" in rec else ""
            used = f"{len(est['frames_used'])} of {rec['frames']}"
            print(f"| {name}{a.suffix} | {it} | {r.verdict} | {what} | {fmt([x * 1000 for x in est['dims_m']]) if est['ok'] else 'NONE: ' + est['reason']} "
                  f"| {fmt(rec['uncertainty']['dims_sigma_mm']) if est['ok'] else ''} | {fmt(rec.get('truth_dims_mm'))} | {fmt(err)} | {cat} "
                  f"| {rec['anchor_note']} | {used} |")
        print(f"|  | *{name}{a.suffix}: {r.verdict if r else ''}* | {(r.reason if r else '')[:400]} | | | | | | | | |")


if __name__ == "__main__":
    main()
