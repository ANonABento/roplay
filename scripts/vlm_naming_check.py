"""The VLM's part of naming, re-scored on the saved looks of a stage sweep, without SAM 3 (~10-15 min, not ~35).

`stage_sweep.py eyes --vlm ...` saves each look (masks) and each phrase's answer. Only the phrases SAM 3's text head
found nothing for reached the VLM (find's fallback, objects._vlm_named); every other phrase's answer doesn't depend
on the VLM. This replays each saved look, asks the VLM again for those phrases only (the current prompt / rules),
keeps the sweep's answer for the rest, and grades with stage_sweep's rules (grade_eyes.grade):

    E=~/.venvs/roplay-eyes/bin/python
    $E scripts/vlm_naming_check.py --run out/stages/capture_1211_vlm --key data/robot/capture_1211/answers.yaml \
        --vlm mlx --out out/vlm_naming/capture_1211.json            # under the sweep lock: Gemma is big

The looks' masks are those saved after all of the sweep's phrases (an object a later phrase promoted is there for
an earlier one too): close to, not exactly, what the VLM saw in the sweep. Confirm a change with the sweep itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


def went_to_vlm(p: dict) -> bool:
    """Did this phrase's answer in the sweep come from the VLM fallback (or the VLM's empty answer)?"""
    from roplay.perception.eyes.objects import RELATIONS, _noun, _words

    if p.get("kind") == "relation" or RELATIONS.search(p["say"].lower()):
        return True
    whys = [str(w) for w in p.get("why") or []]
    if whys and all(w.startswith(("VLM", "LLM", "out of reach")) for w in whys) and any(w.startswith(("VLM", "LLM")) for w in whys):
        return True
    sup, noun = _noun(_words(p["say"]))
    return not p.get("got") and bool(noun) and not sup


class Logged:
    """The VLM with every prompt / answer kept (the report's evidence)."""

    def __init__(self, vlm):
        self.vlm, self.calls = vlm, []
        self.text_only = getattr(vlm, "text_only", False)

    @property
    def last(self):
        return getattr(self.vlm, "last", {})

    def ask(self, image, prompt, max_tokens=300):
        t0 = time.perf_counter()
        r = self.vlm.ask(image, prompt, max_tokens=max_tokens)
        self.calls.append(dict(prompt=prompt[-400:], raw=r, s=round(time.perf_counter() - t0, 1)))
        return r

    def ask_text(self, prompt, max_tokens=300):
        t0 = time.perf_counter()
        r = self.vlm.ask_text(prompt, max_tokens=max_tokens)
        self.calls.append(dict(prompt=prompt[-400:], raw=r, s=round(time.perf_counter() - t0, 1)))
        return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a stage_sweep.py eyes output (its eyes/<stamp>/ folders)")
    ap.add_argument("--key", required=True)
    ap.add_argument("--vlm", default="mlx", help="'mlx' (Gemma on the Mac) or an OpenAI-style chat URL (Edge-LLM)")
    ap.add_argument("--vlm-model", default="local", help="with a chat URL: the served model name (ollama: gemma4:26b)")
    ap.add_argument("--vlm-extra", default="", help='with a chat URL: more request fields, JSON ({"reasoning_effort": "none"})')
    ap.add_argument("--view", default="", help="'old': the numbers on the objects, no close-ups (as before 12-13)")
    ap.add_argument("--tile", type=int, default=0, help="the close-ups' side in px (vlm.TILE_PX)")
    ap.add_argument("--choose-mode", default="", help="vlm.CHOOSE_MODE: named | one")
    ap.add_argument("--two-images", action="store_true", help="the close-ups as a second image (vlm.ONE_IMAGE off)")
    ap.add_argument("--text-only", action="store_true", help="ask in words (choose_text), as an imageless endpoint")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    from grade_eyes import grade, item_of

    from roplay.perception.eyes.objects import _noun, _vlm_named, _words, find
    from roplay.perception.eyes.record import replay_look

    key = yaml.safe_load(Path(a.key).read_text())["frames"]
    if a.vlm == "mlx":
        from roplay.perception.eyes.vlm import MlxVlm

        vlm = MlxVlm()
    else:
        from roplay.perception.eyes.vlm import ChatVlm

        vlm = ChatVlm(a.vlm, model=a.vlm_model, timeout=120, extra=json.loads(a.vlm_extra or "{}"))
        vlm.check()
    if a.view == "old":
        from roplay.perception.eyes import vlm as vlm_mod

        vlm_mod.TAGS_BESIDE = vlm_mod.CLOSEUPS = False
    from roplay.perception.eyes import vlm as vlm_mod

    if a.tile:
        vlm_mod.TILE_PX = a.tile
    if a.two_images:
        vlm_mod.ONE_IMAGE = False
    if a.choose_mode:
        vlm_mod.CHOOSE_MODE = a.choose_mode
    if a.text_only:
        vlm.text_only = True
    vlm = Logged(vlm)
    want_frames = set(a.frames.split(",")) if a.frames else None
    rows, kinds, phrases = [], defaultdict(Counter), defaultdict(Counter)
    t_all = time.time()
    for sj in sorted(Path(a.run).glob("eyes/*/stages.json")):
        s = json.loads(sj.read_text())
        if want_frames and s["name"] not in want_frames:
            continue
        nm = (s.get("stages") or {}).get("naming") or {}
        todo = [p for p in nm.get("phrases", []) if went_to_vlm(p)]
        res = []
        ov = None
        if todo:
            ov, _ = replay_look(sj.parent / s["look"])
            for o in ov.objects:
                o.about = {}
        items = {k: tuple(v) for k, v in (key[s["name"]].get("items") or {}).items()}
        for p in nm.get("phrases", []):
            if p in todo:
                n0 = len(vlm.calls)
                sup, noun = _noun(_words(p["say"]))
                hits = find(ov, _NoText(), p["say"], vlm=vlm)  # SAM 3 found nothing here in the sweep: the VLM's turn
                far = {h.far: o for h in hits if h.far for o, _ in ov.scenery if o.oid == h.far}
                got = [(item_of(far[h.far].mask, items) if h.far in far else "" if not h.oid else
                        item_of(ov.get(h.oid).mask, items)) for h in hits]
                g = grade(p["want"], None, got)
                res.append(dict(say=p["say"], want=p["want"], kind=p["kind"], got=got, grade=g, vlm=True,
                                before=dict(got=p["got"], grade=p["grade"]), why=[h.why for h in hits],
                                calls=vlm.calls[n0:]))
            else:
                res.append(dict(say=p["say"], want=p["want"], kind=p["kind"], got=p["got"], grade=p["grade"], vlm=False))
        for r in res:
            ok = r["grade"] == "pass"
            kinds[r["kind"]][ok] += 1
            phrases[(r["kind"], r["say"])][ok] += 1
            if r["vlm"]:
                b = r["before"]
                print(f"  {s['name']:16s} {r['kind']:7s} {'ok ' if ok else 'BAD'} '{r['say']}' want {r['want']} got {r['got']}"
                      f"  (sweep: {b['got']})  {'; '.join(str(w)[:80] for w in r['why'])}", flush=True)
        rows.append(dict(frame=s["name"], phrases=res))
    n_ok = sum(c[True] for c in kinds.values())
    n = sum(c[True] + c[False] for c in kinds.values())
    print(f"\nnaming {n_ok}/{n} = {100 * n_ok / max(1, n):.1f} %  ({len(vlm.calls)} VLM calls, {time.time() - t_all:.0f} s)")
    for k, c in sorted(kinds.items()):
        print(f"  {k:8s} {c[True]}/{c[True] + c[False]}")
    for (k, say), c in sorted(phrases.items()):
        if c[False] or k == "absent":
            print(f"  {k:7s} '{say}' {c[True]}/{c[True] + c[False]}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(run=a.run, kinds={k: dict(c) for k, c in kinds.items()}, frames=rows),
                                          indent=1, default=str))
        print(f"details: {a.out}")
    return 0


class _NoText:
    """A segmenter whose text head finds nothing: the sweep's SAM 3 found nothing for these phrases."""

    def text(self, enc, noun):
        return []


if __name__ == "__main__":
    sys.exit(main())
