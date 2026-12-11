"""Scratch: attempts per plan over every look of a tag (plan_cspace's _last_planning_attempts)."""
import collections
import json
import sys
from pathlib import Path

tag = sys.argv[2]
c = collections.Counter()
for d in sorted(Path(sys.argv[1]).iterdir()):
    f = d / f"plans_{tag}.json"
    if not f.exists():
        continue
    for p in json.loads(f.read_text())["plans"]:
        for a in p.get("attempts") or []:
            c[a] += 1
        if any((a or 0) > 1 for a in p.get("attempts") or []):
            print(d.name, p["k"], p["stage"], "attempts", p["attempts"])
print("attempts histogram", dict(c))
