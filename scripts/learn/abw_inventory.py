"""Inventory of AgiBot World 2026 pick steps by item kind (Track D, milestone 1).

    python scripts/learn/abw_inventory.py --meta ~/roplay_data/meta --tarmeta ~/roplay_data/tarmeta \
        --out ~/roplay_data/inventory

Reads every shard's info.json (unpacked PhysicalReasoning meta from `hf download`, and the
info.json files `abw_tar_meta.py` pulled out of the tar shards), finds the pick steps, names the
item kind (roplay.learn.abw.KINDS) and writes:
  picks.jsonl      one line per pick step (shard, episode, frames, item, kind, arm, bbox)
  summary.json     counts per kind, per kind x task, per category, top item phrases per kind
"""
import argparse
import collections
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.learn.abw import pick_segments  # noqa: E402


def shards(meta: Path, tarmeta: Path):
    for p in sorted(meta.rglob("meta/info.json")):
        if ".cache" in p.parts:
            continue
        shard = str(p.parent.parent.relative_to(meta))
        yield shard, p
    if tarmeta.exists():
        for p in sorted(tarmeta.rglob("*.info.json")):
            yield f"{p.parent.name}/{p.name.replace('.info.json', '')}", p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--tarmeta", type=Path, default=Path("/nonexistent"))
    ap.add_argument("--tree", type=Path, help="agibotworld2026_tree.json: maps tar tasks to their category")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cat_of = {}
    if a.tree and a.tree.exists():
        for p, _ in json.load(open(a.tree)):
            parts = p.split("/")
            for i, x in enumerate(parts):
                if x.startswith("task_"):
                    cat_of.setdefault(x, "/".join(parts[:2]) if parts[0] != "PhysicalReasoning" else "PhysicalReasoning")
                    break
    n_eps, n_frames, task_names = collections.Counter(), collections.Counter(), {}
    by_kind, by_kind_task, by_cat, phrases = collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    with_box, ok = collections.Counter(), collections.Counter()
    with open(a.out / "picks.jsonl", "w") as fo:
        for shard, p in shards(a.meta, a.tarmeta):
            info = json.load(open(p))
            task = next((x for x in shard.replace("/", " ").split() if x.startswith("task_")), shard)
            tj = p.parent / "tasks.jsonl" if p.name == "info.json" else p.with_name(p.name.replace(".info.json", ".tasks.jsonl"))
            if tj.exists():
                try:
                    task_names[task] = json.loads(tj.read_text().splitlines()[0])["task"]
                except Exception:  # noqa: BLE001
                    pass
            n_eps[task] += int(info.get("total_episodes", 0))
            n_frames[task] += int(info.get("total_frames", 0))
            cat = cat_of.get(task, shard.split("/")[0])
            for s in pick_segments(info, shard):
                s.task = task
                d = asdict(s)
                d["category"] = cat
                fo.write(json.dumps(d) + "\n")
                by_kind[s.kind] += 1
                by_kind_task[(s.kind, task)] += 1
                by_cat[(cat, s.kind)] += 1
                phrases[s.kind][s.item.lower()] += 1
                with_box[s.kind] += s.bbox is not None
                ok[s.kind] += s.success_frame is not None
    summary = {
        "episodes_per_task": dict(n_eps), "hours_per_task": {k: round(v / 30 / 3600, 2) for k, v in n_frames.items()},
        "task_names": task_names, "picks_per_kind": dict(by_kind.most_common()),
        "picks_with_bbox_per_kind": dict(with_box), "picks_with_success_frame": dict(ok),
        "picks_per_kind_task": {f"{k}|{t}|{task_names.get(t, '')}": n for (k, t), n in by_kind_task.most_common()},
        "picks_per_category_kind": {f"{c}|{k}": n for (c, k), n in by_cat.most_common()},
        "top_items_per_kind": {k: c.most_common(25) for k, c in phrases.items()},
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("episodes", sum(n_eps.values()), "hours", round(sum(n_frames.values()) / 30 / 3600, 1))
    print("picks per kind", dict(by_kind.most_common()))
    print("with bbox", dict(with_box))


if __name__ == "__main__":
    main()
