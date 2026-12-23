"""Pick one draft per item from a dexycb_draft.py run, without ground truth: among drafts that meet
the contract and whose shape matches what it will be used on, the highest qa_confidence_score.

    python scripts/vid2sim/pick_draft.py out/v2h rows_mediapipe_sam3_s3.jsonl 005_tomato_soup_can cylinder \
        configs/skill_drafts/dexycb/pick_soup_can_video_perception.json
"""
import json
import shutil
import sys
from pathlib import Path


def main(run_dir, rows_name, item, primitive, out):
    run = Path(run_dir)
    rows = [json.loads(line) for line in open(run / rows_name)]
    cands = [r for r in rows if r["item"] == item and r.get("contract") == [] and r.get("primitive") == primitive]
    for r in cands:
        r["qa"] = json.loads((run / "drafts" / f"{r['draft']}.json").read_text())["source_metadata"]["qa_confidence_score"]
    best = max(cands, key=lambda r: r["qa"])
    d = json.loads((run / "drafts" / f"{best['draft']}.json").read_text())
    d["skill_id"] = Path(out).stem
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(d, indent=1))
    shutil.copy(run / "drafts" / f"{best['draft']}.evidence.json", Path(out).with_suffix(".evidence.json"))
    print(f"{best['draft']}  qa {best['qa']}  of {len(cands)} candidates  (scored after picking: contact err "
          f"{ {k: round(v * 100, 1) for k, v in best.get('err_m', {}).items()} } cm)")


if __name__ == "__main__":
    main(*sys.argv[1:6])
