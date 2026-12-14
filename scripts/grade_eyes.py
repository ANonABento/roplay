"""Grade the eyes against an answer key: every frame, every phrase, find(phrase) vs the wanted answer.
Runs SAM 3 on the Mac (eyes venv: ~/.venvs/roplay-eyes).

    python scripts/grade_eyes.py                                  # data/robot/items_1130/answers.yaml
    python scripts/grade_eyes.py --frames mix_09,mix_26 -v        # some frames, every phrase printed
    python scripts/grade_eyes.py --save out/looks_items           # also save each look (record.py) with its grades

A hit is mapped to a key item when its mask covers the item's pixel (or comes within 4 px of it).
Kinds of answer (see the key's header): an item (that one alone), a list (ask: two or more of them tie),
none (no hits), held (in a hand: not implemented, scored apart), relation (needs the VLM, scored apart).
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KEY = Path(__file__).resolve().parents[1] / "data" / "robot" / "items_1130" / "answers.yaml"


def item_of(mask: np.ndarray, items: dict) -> str:
    from scipy import ndimage

    grown = ndimage.binary_dilation(mask, iterations=4)
    on = [n for n, (u, v) in items.items() if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and grown[v, u]]
    if len(on) == 1:
        return on[0]
    if len(on) > 1:  # several points under one mask: the one nearest the mask's centre
        vv, uu = np.nonzero(mask)
        c = np.array([uu.mean(), vv.mean()])
        return min(on, key=lambda n: np.hypot(*(np.array(items[n]) - c)))
    return "other"


def grade(want, kind, got) -> str:
    """got: item names of the hits, best first ([] = no hits; "" = relation placeholder)."""
    if kind == "relation":
        ok = (not got) if want == "none" else (got == [want])
        return "relation-pass" if ok else "relation-fail"
    if want == "held":
        return "held-pass" if not got else "held-fail"
    if want == "none":
        return "pass" if not got else "fail"
    if isinstance(want, list):
        return "pass" if len(set(got)) >= 2 and set(got) <= set(want) else "fail"
    return "pass" if got == [want] else ("ask" if got and got[0] == want else "fail")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", default=str(KEY))
    ap.add_argument("--frames", default=None, help="comma list (default: all in the key)")
    ap.add_argument("--save", default=None, help="save each look here (record.py), grades in its result.json")
    ap.add_argument("--vlm", default=None, help="set-of-marks VLM: 'mlx' (Gemma 4 26B-A4B on the Mac) or an "
                    "OpenAI-style chat URL (Edge-LLM on the Thor)")
    ap.add_argument("--vlm-mode", default="fallback", choices=("fallback", "always"),
                    help="fallback: SAM 3 text first, the VLM when that finds nothing (and relations); "
                         "always: the VLM picks every name and relation (geometry words stay in code)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    from roplay.perception.eyes.objects import find, look_objects
    from roplay.perception.eyes.record import add_result, save_look
    from roplay.perception.eyes.scene import build_scene, load_head_frames
    from roplay.perception.eyes.segment import MlxSam3

    key = yaml.safe_load(Path(args.key).read_text())["frames"]
    root = Path(args.key).parent
    names = args.frames.split(",") if args.frames else list(key)
    seg = MlxSam3()
    vlm = None
    if args.vlm == "mlx":
        from roplay.perception.eyes.vlm import MlxVlm

        vlm = MlxVlm()
    elif args.vlm:
        from roplay.perception.eyes.vlm import ChatVlm

        vlm = ChatVlm(args.vlm)
    total: Counter = Counter()
    by_kind: dict = defaultdict(Counter)
    rows = []
    for name in names:
        fk = key[name]
        items = {k: tuple(v) for k, v in fk.get("items", {}).items()}
        t0 = time.time()
        view = build_scene(load_head_frames(root / name))
        ov = look_objects(view, seg)
        res = []
        for ph in fk.get("phrases", []):
            geometry = ph["say"].split()[-1] == "one"
            if vlm is not None and args.vlm_mode == "always" and not geometry:
                from roplay.perception.eyes.vlm import choose

                hits = choose(ov, vlm, ph["say"])
            else:
                hits = find(ov, seg, ph["say"], vlm=vlm)
            got = [("" if not h.oid else item_of(ov.get(h.oid).mask, items)) for h in hits]
            if got == [""]:
                got = ["(needs the VLM)"]
            g = grade(ph["want"], ph.get("kind"), [x for x in got if x != "(needs the VLM)"] if ph.get("kind") == "relation" else got)
            want_s = "/".join(ph["want"]) if isinstance(ph["want"], list) else ph["want"]
            res.append(dict(say=ph["say"], want=ph["want"], got=got, grade=g, kind=ph.get("kind", "name"),
                            scores=[round(h.score, 2) for h in hits]))
            total[g] += 1
            word = ph["say"].split()[-1]
            cat = ph.get("kind") or ("geometry" if word == "one" else ("ask" if isinstance(ph["want"], list) else
                                     ("absent" if ph["want"] == "none" else ("held" if ph["want"] == "held" else "name"))))
            by_kind[cat][g] += 1
            if args.verbose or g not in ("pass", "relation-fail", "held-fail"):
                print(f"  {name} {g:13s} '{ph['say']}' want {want_s}  got {got} {[round(h.score, 2) for h in hits]}", flush=True)
        n_ok = sum(r["grade"] == "pass" for r in res)
        n_all = sum(r["kind"] != "relation" and r["want"] != "held" for r in res)
        vlm_s = f", VLM {vlm.last['s']:.1f} s last call" if vlm is not None and vlm.last else ""
        print(f"{name}  {n_ok}/{n_all}  ({len(ov.objects)} objects, {time.time() - t0:.1f} s{vlm_s})"
              f"{'  [hands]' if fk.get('hands') else ''}", flush=True)
        rows.append(dict(frame=name, results=res))
        if args.save:
            d = save_look(ov, Path(args.save), tag=name, meta={"key": str(args.key), "frame": name})
            add_result(d, grades=res)
    scored = sum(v for k, v in total.items() if not k.startswith(("relation", "held")))
    print(f"\nnames, asks, absent, geometry: {total['pass']}/{scored} pass ({total['ask']} asked when one was meant)")
    for cat, c in sorted(by_kind.items()):
        print(f"  {cat:9s} " + "  ".join(f"{k} {v}" for k, v in sorted(c.items())))
    out = Path("out") / f"grade_eyes_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, default=str))
    print(f"details: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
