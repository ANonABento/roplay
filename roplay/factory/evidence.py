"""The factory's evidence slot, for real: what video of the task shows (the "what"), from Vid2Sim take specs.

Reads take specs that a Vid2Sim pass already wrote (scripts/vid2sim/rayban_pass.py: one JSON per clip, a
`roplay.vid2sim.tasks.Take` under "take" plus per-pick facts under "picks"; a bare Take JSON works too) and
writes `evidence.json`: which items were seen being handled, what was done with them and where they went, the
hands, the phase timings, and `tasks.merge` over the takes. It runs no video model itself: the pass that makes
the specs owns that (its models, privacy rules and scoring), this stage only decides whether what it found is
enough to build from.

    stage_options: {"evidence": {"specs": "docs/research/vid2sim_rayban_1208/specs", "min_takes": 3}}

It can also carry item clips (`"clips": [folder, ...]`, the clip folder format of
roplay/factory/assets/provider.py: frames + item masks + hand masks): the sim-build stage measures the items'
sizes from them. A clip shows an item, not what was done with it, so clips add to `items_seen` (with
`"clips": n`) but are not takes: a job with clips only needs `"min_takes": 0`.

Gate: at least `min_takes` usable takes, and every item of the task spec seen handled in at least one take
(matched on the item's last word: "paper cup" ~ "white cup"), unless `allow_unseen` lists it. The video gives
no grasp and no 3-D here (docs/research/vid2sim_rayban_1208/README.md): timings and hands are priors only.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from roplay.factory.stage import Stage, StageResult

REPO = Path(__file__).resolve().parents[2]


def noun(name: str) -> str:
    """The word an item is matched on across namings: the last one, singular ("white cups" -> "cup")."""
    w = " ".join(str(name).lower().replace("-", " ").replace("_", " ").split()).split()
    if not w:
        return ""
    n = w[-1]
    return n[:-1] if len(n) > 3 and n.endswith("s") and not n.endswith("ss") else n


def spec_files(specs: Any) -> List[Path]:
    """The take-spec files named by the option: a folder (its *.json), a file, or a list of either."""
    out: List[Path] = []
    for s in ([specs] if isinstance(specs, (str, Path)) else list(specs or [])):
        p = Path(s).expanduser()
        p = p if p.is_absolute() else REPO / p
        out += sorted(p.glob("*.json")) if p.is_dir() else ([p] if p.is_file() else [])
    return out


def clip_folders(clips: Any) -> List[Path]:
    """The item-clip folders named by the option: a clip folder (it has clip.json), a folder of them, or a list."""
    out: List[Path] = []
    for s in ([clips] if isinstance(clips, (str, Path)) else list(clips or [])):
        p = Path(s).expanduser()
        p = p if p.is_absolute() else REPO / p
        if (p / "clip.json").is_file():
            out.append(p)
        elif p.is_dir():
            out += sorted(d for d in p.iterdir() if (d / "clip.json").is_file())
    return out


def read_clips(folders: List[Path]) -> List[Dict[str, Any]]:
    out = []
    for d in folders:
        meta = json.loads((d / "clip.json").read_text())
        out.append({"folder": str(d), "source": meta.get("source", ""), "frames": len(meta.get("frames", [])),
                    "items": sorted(meta.get("items", {}))})
    return out


def _median(xs: List[float]) -> Optional[float]:
    xs = [float(x) for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None


def read_evidence(files: List[Path]) -> Dict[str, Any]:
    """What the takes show, merged (module doc). Takes with no steps or marked failed are listed, not used."""
    from roplay.vid2sim.tasks import PUTS, Take, merge

    takes, picks, skipped, overlap = [], [], [], []
    for f in files:
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError) as e:
            skipped.append(f"{f.name}: unreadable ({e})")
            continue
        td = d.get("take") if isinstance(d.get("take"), dict) else d
        if not isinstance(td.get("steps"), list):
            skipped.append(f"{f.name}: no steps")
            continue
        t = Take.from_json({**td, "name": td.get("name") or f.stem})
        if not t.steps or not t.success:
            skipped.append(f"{f.name}: {'no steps' if not t.steps else 'marked failed'}")
            continue
        takes.append(t)
        picks += [p for p in d.get("picks", []) if isinstance(p, dict)]
        if isinstance(d.get("bimanual_overlap_s"), (int, float)):
            overlap.append(float(d["bimanual_overlap_s"]))
    done = Counter()      # (action, item noun, target) -> how many times
    seen = Counter()      # item noun -> takes it was handled in
    names: Dict[str, Counter] = {}
    hands = Counter()
    for t in takes:
        for n in {noun(s.item) for s in t.steps}:
            seen[n] += 1
        for s in t.steps:
            done[("put" if s.action in PUTS else s.action, noun(s.item), s.target.lower().strip())] += 1
            names.setdefault(noun(s.item), Counter())[s.item.lower().strip()] += 1
            if s.action == "pick":
                hands[s.hand] += 1
    targets = Counter()
    for (a, _, tgt), n in done.items():
        if a == "put" and tgt:
            targets[tgt] += n
    model = merge(takes)
    return {
        "takes": [t.name for t in takes], "skipped": skipped,
        "items_seen": {n: {"takes": c, "names": dict(names[n].most_common(4))} for n, c in seen.most_common()},
        "actions": [{"action": a, "item": i, "target": tgt, "count": n} for (a, i, tgt), n in done.most_common()],
        "targets": dict(targets.most_common()),
        "hands": dict(hands), "bimanual_overlap_s_median": _median(overlap),
        "timing_s_median": {"reach": _median([p.get("reach_s") for p in picks]),
                            "grasp": _median([p.get("grasp_s") for p in picks]),
                            "transport": _median([p.get("transport_s") for p in picks])},
        "palm_at_grasp": dict(Counter((p.get("palm_at_grasp") or {}).get("kind", "") for p in picks if p.get("palm_at_grasp")).most_common()),
        "merged": {"items_in_every_take": model.items, "invariants": model.invariants,
                   "variants": [{"takes": v.takes, "way": v.describe()} for v in model.variants[:10]]},
        "limits": "2-D video: no grasp, no metric positions; timings and hands are priors (reach is a lower bound)",
    }


class TakesEvidence(Stage):
    """Evidence from Vid2Sim take specs already on disk (module doc)."""

    name = "evidence"
    needs = ("intake",)
    version = "1"

    def extra_inputs(self, job) -> Dict[str, Any]:
        fs = spec_files(job.options(self.name).get("specs"))
        cs = [d / "clip.json" for d in clip_folders(job.options(self.name).get("clips"))]
        return {"specs": [[f.name, f.stat().st_size, int(f.stat().st_mtime)] for f in fs],
                **({"clips": [[str(f.parent), f.stat().st_size, int(f.stat().st_mtime)] for f in cs]} if cs else {})}

    def run(self, job) -> StageResult:
        o = job.options(self.name)
        files = spec_files(o.get("specs"))
        clips = read_clips(clip_folders(o.get("clips")))
        if not files and not clips:
            return StageResult(verdict="fail", reason=(
                "no video evidence: stage_options.evidence.specs names no take specs "
                f"({o.get('specs')!r}). Run a Vid2Sim pass on clips of the task (scripts/vid2sim/rayban_pass.py) "
                "and point specs at its output folder."))
        ev = read_evidence(files)
        ev["clips"] = clips
        for c in clips:  # an item with masks in a clip was seen (not handled): it counts for the "seen" gate only
            for name in c["items"]:
                e = ev["items_seen"].setdefault(noun(name), {"takes": 0})
                e["clips"] = e.get("clips", 0) + 1
        need = int(o.get("min_takes", 3))
        allow = {noun(x) for x in o.get("allow_unseen", [])}
        want = {noun(i): i for i in job.spec.items}
        unseen = [want[n] for n in want if n not in ev["items_seen"] and n not in allow]
        ev["task_items"] = {want[n]: (ev["items_seen"].get(n) or {"takes": 0}) for n in want}
        (job.stage_dir(self.name) / "evidence.json").write_text(json.dumps(ev, indent=1))
        out = {"evidence": "evidence.json", "takes": len(ev["takes"]),
               "items_seen": sorted(ev["items_seen"]), "task_items_seen": sorted(i for i in job.spec.items if i not in unseen),
               "unseen": unseen, "targets": ev["targets"], "timing_s_median": ev["timing_s_median"],
               **({"clips": [c["folder"] for c in clips]} if clips else {})}
        top = ", ".join(f"{k} ({v['takes']})" for k, v in list(ev["items_seen"].items())[:6])
        tgt = ", ".join(f"{k} x{v}" for k, v in ev["targets"].items()) or "nowhere seen"
        line = f"{len(ev['takes'])} takes from {len(files)} specs; handled: {top}; put into: {tgt}"
        if clips:
            line += f"; {len(clips)} item clip(s) with {sum(c['frames'] for c in clips)} frames"
        if len(ev["takes"]) < need:
            return StageResult(verdict="fail", reason=f"only {len(ev['takes'])} usable takes, {need} needed; " + line,
                               outputs=out, files=["evidence.json"])
        if unseen:
            return StageResult(verdict="fail", outputs=out, files=["evidence.json"], reason=(
                f"the task's {', '.join(unseen)} never seen handled in the video (names seen: "
                f"{', '.join(sorted(ev['items_seen']))}); film it, fix the item's name, or list it in allow_unseen. " + line))
        return StageResult(verdict="pass", reason=line, outputs=out, files=["evidence.json"])
