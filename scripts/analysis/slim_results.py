"""Run 7: keep only {args, summary} of rally_eval JSONs (the per-seed logs stay in ~/roplay_agents/run7_out).
    python scripts/analysis/slim_results.py SRC_DIR DST_DIR"""
import glob
import json
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for p in sorted(glob.glob(str(src / "*.json"))):
    d = json.loads(Path(p).read_text())
    if "summary" in d:
        (dst / Path(p).name).write_text(json.dumps({"args": d.get("args"), "summary": d["summary"]}, indent=0))
