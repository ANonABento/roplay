"""Diagnostics: run scripts/rally_eval.py (lowcap mode) one seed in this process, with a traceback dump of all
threads if it runs past --hang-s (for a seed that never finishes in the pool). Same options as rally_eval.

    $PY scripts/warp/seed_hang_check.py --hang-s 1500 <rally_eval options, one --seeds value>
"""
import faulthandler
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
i = sys.argv.index("--hang-s")
hang = float(sys.argv[i + 1])
del sys.argv[i:i + 2]
spec = importlib.util.spec_from_file_location("rally_eval", ROOT / "scripts" / "rally_eval.py")
re_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(re_)


def lowcap_inline(a):
    faulthandler.dump_traceback_later(hang, exit=True)
    for s in a["seeds"]:
        r = re_.one_seed_lowcap((s, a))
        n = len(r["balls"])
        print(json.dumps({"seed": s, "balls": n, "returned": sum(b["returned"] for b in r["balls"])}), flush=True)
    faulthandler.cancel_dump_traceback_later()


re_.main_lowcap = lowcap_inline
re_.main()
