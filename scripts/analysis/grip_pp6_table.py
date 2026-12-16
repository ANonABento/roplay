"""pp6 (12-16): the grip matrix's table (scripts/rally_pp6_grip_matrix.sh), markdown + JSON.

Per config x cap: returns (gentle / DeepMind, clean rule), lost paddles (seed-runs whose total turn passed 30 deg),
the face error at hits from the slip (median of the seeds' medians, worst p90), and the pinch-axis turn per seed
(median of the final |turn|, deg).

    python scripts/analysis/grip_pp6_table.py OUT [--json OUT/table.json]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ORDER = ["Bsleeve_weld", "Bsleeve_twin", "Bsleeve_now", "Bsleeve_now_f1", "Bsleeve_crept", "Bbare", "Bbare_f1",
         "Bflatcaps", "Bflatcaps_f1", "Blipcaps", "Blipcaps_f1", "Block", "Xpweld", "Xpbare", "Xmweld", "Xmbare"]


def cell(root: Path, name: str):
    p = root / f"{name}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    s = d["summary"]
    sl = [x for x in s.get("grip_load", {}).get("slip_per_seed", []) if x]
    fe = [x["face_err_at_hit_deg"] for x in sl if x.get("face_err_at_hit_deg", {}).get("med") is not None]
    return {"ret": s["return_rate"], "n": s.get("balls") or s.get("n_balls"), "lost": sum(1 for x in sl if x.get("lost")),
            "seeds": len(sl), "face_med": st.median([f["med"] for f in fe]) if fe else None,
            "face_p90": max(f["p90"] for f in fe) if fe else None,
            "y_turn": st.median([abs(x["axes"]["y"]["final_deg"]) for x in sl]) if sl else None,
            "faults": s.get("faults")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    names = sorted({p.stem.rsplit("_", 2)[0] for p in root.glob("*_c*.json")}, key=lambda n: ORDER.index(n) if n in ORDER else 99)
    out = {}
    print("| config | cap | gentle | DM | mean | lost (seed-runs) | face err at hits med / worst p90 (deg) | pinch-axis turn, median final (deg) |")
    print("|---|---|---|---|---|---|---|---|")
    for n in names:
        for cap in ("1.0", "1.5"):
            g, d = cell(root, f"{n}_gentle_c{cap}"), cell(root, f"{n}_dm_c{cap}")
            if not g and not d:
                continue
            cs = [c for c in (g, d) if c]
            mean = sum(c["ret"] for c in cs) / len(cs)
            lost, seeds = sum(c["lost"] for c in cs), sum(c["seeds"] for c in cs)
            fm = [c["face_med"] for c in cs if c["face_med"] is not None]
            fp = [c["face_p90"] for c in cs if c["face_p90"] is not None]
            yt = [c["y_turn"] for c in cs if c["y_turn"] is not None]
            out[f"{n}_c{cap}"] = {"gentle": g, "dm": d, "mean": mean}
            f = lambda c: f"{c['ret'] * 100:.1f}" if c else "-"  # noqa: E731
            print(f"| {n} | {cap} | {f(g)} | {f(d)} | {mean * 100:.1f} | {lost} / {seeds if seeds else '-'} | "
                  f"{(f'{st.median(fm):.1f} / {max(fp):.1f}') if fm else '- (welded)'} | {(f'{st.median(yt):.1f}') if yt else '-'} |")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
