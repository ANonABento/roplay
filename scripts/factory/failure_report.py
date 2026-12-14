"""The repeated failure kinds in the brain's failure log: the candidates for factory jobs.

    python scripts/factory/failure_report.py [log.jsonl ...] [--at-least 3] [--backend twin|real|stub]
        [--status failed|refused] [--json]

Reads the logs given (default: the log this machine's sessions write, roplay.orchestrator.next.failure_log
log_path(): <factory root>/failures/brain.jsonl) and prints the kinds seen --at-least times, most frequent first.
A kind is receipts.failure_key: (skill or tool, stage, item, first reported cause). Each line also says where it
was seen (twin / real runs, which embodiment) and the last sentence the brain was told. Reads only.
Exit code: 0 (also when nothing repeats), 2 no rows at all.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.orchestrator.next import failure_log as F  # noqa: E402
from roplay.orchestrator.next.receipts import failure_key, repeated  # noqa: E402


def kinds(rows, at_least: int):
    """[{skill, stage, item, cause, n, backends, embodiments, statuses, say}] for the repeated kinds."""
    by_key = defaultdict(list)
    for r in rows:
        by_key[failure_key(r)].append(r)
    out = []
    for key, n in repeated(rows, at_least):
        rs = by_key[key]
        out.append({"skill": key[0], "stage": key[1], "item": key[2], "cause": key[3], "n": n,
                    "backends": dict(Counter(r.get("backend") or "?" for r in rs)),
                    "embodiments": sorted({r.get("embodiment") or "?" for r in rs}),
                    "statuses": dict(Counter(r.get("status") for r in rs)),
                    "say": rs[-1].get("say")})
    return out


def line(k) -> str:
    where = ", ".join(f"{b} x{n}" for b, n in sorted(k["backends"].items()))
    what = ", ".join(f"{s} x{n}" for s, n in sorted(k["statuses"].items()))
    return (f"{k['n']:4d}  {k['skill']} | stage {k['stage'] or '-'} | item {k['item'] or '-'} | cause "
            f"{k['cause'] or '-'}\n      {what}; {where}; {', '.join(k['embodiments'])}\n      last: {k['say']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=Path)
    ap.add_argument("--at-least", type=int, default=3, help="how often a kind must be seen to be listed")
    ap.add_argument("--backend", choices=["twin", "real", "stub"], default=None, help="only rows of these runs")
    ap.add_argument("--status", choices=["failed", "refused"], default=None)
    ap.add_argument("--json", action="store_true", help="print the kinds as JSON")
    a = ap.parse_args(argv)
    paths = a.logs or [F.log_path()]
    rows = [r for r in F.read(paths) if (a.backend is None or r.get("backend") == a.backend)
            and (a.status is None or r.get("status") == a.status)]
    if not rows:
        print(f"no failure rows in {', '.join(str(p) for p in paths)}")
        return 2
    found = kinds(rows, a.at_least)
    if a.json:
        print(json.dumps(found, indent=1))
        return 0
    print(f"{len(rows)} failure rows in {', '.join(str(p) for p in paths)}; {len(found)} kind(s) seen "
          f"{a.at_least}+ times:")
    for k in found:
        print(line(k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
