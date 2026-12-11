"""The comparison table of the two watchers on the real clips, from results/social/glance_bench_1210.json (markdown).

    .venv/bin/python scripts/social/glance_table.py [results/social/glance_bench_1210.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULT = Path(__file__).resolve().parents[2] / "results" / "social" / "glance_bench_1210.json"


def _phases(s: dict) -> list:
    return s["phases"] if "phases" in s else [s]


def _frac(xs: list) -> str:
    a = [int(x.split("/")[0]) for x in xs]
    n = xs[0].split("/")[1]
    return f"{a[0]}/{n}" if len(set(a)) == 1 else f"{min(a)}-{max(a)}/{n}"


def row(name: str, s: dict) -> str:
    """One watcher variant; with two phases (G = 2 on the 1 s grid) a range over the phases."""
    ph = _phases(s)
    d = [x for p in ph for x in p["bow_delay_s"] + p["wave_delay_s"]]
    delay = f"{np.median(d):.1f} ({min(d):.1f}-{max(d):.1f})" if d else "-"
    fpm = [p["false_per_min"] for p in ph]
    fpm_s = f"{min(fpm):.2f}-{max(fpm):.2f}" if len(set(fpm)) > 1 else f"{fpm[0]:.2f}"
    wrong = sum(len(p["false_alarms"]) for p in ph) / len(ph)
    notes = sum(p["notes_on_negatives"] for p in ph) / len(ph)
    side = sum(1 for p in ph for x in p["side_view_bows_waves"] if x["reacted"]) / len(ph)
    calls = [p["calls_per_min"] for p in ph if p.get("calls_per_min") is not None]
    calls_s = f"{np.mean(calls):.0f}" if calls else "10 Hz frames"
    cols = [name, _frac([p["bows_caught"] for p in ph]), _frac([p["waves_caught"] for p in ph]), delay, fpm_s,
            f"{wrong:g}", f"{notes:g}", f"{side:g}/2", calls_s]
    return "| " + " | ".join(cols) + " |"


def main() -> None:
    d = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else RESULT).read_text())
    print("| watcher | bows caught (facing) | waves caught (facing) | delay s, median (range) | false alarms / min "
          "(negatives) | wrong reactions, all clips | notes on negatives | reacted to side-view bow/wave | calls / min |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, s in d["pose"].items():
        print(row(f"pose: {name} + rules", s))
    for name, s in d["glance"].items():
        if name.endswith("|cost"):
            continue
        print(row(f"glance: {name}", s))
    print()
    print("| model, K | calls | s median / p90 (Mac) | prompt tokens | answer tokens median / max | Thor est. s median / p90 "
          "| nothing / gesture / say / note / invalid |")
    print("|---|---|---|---|---|---|---|")
    for name, c in d["glance"].items():
        if name.endswith("|cost") and c:
            a = c["answers"]
            print(f"| {name[:-5]} | {c['calls']} | {c['s_median']} / {c['s_p90']} | {c['prompt_tokens_median']} | "
                  f"{c['gen_tokens_median']} / {c['gen_tokens_max']} | {c.get('thor_est_s_median', '-')} / {c.get('thor_est_s_p90', '-')} | "
                  f"{a['nothing']} / {a['gesture']} / {a['say']} / {a['note']} / {a['invalid']} |")


if __name__ == "__main__":
    main()
