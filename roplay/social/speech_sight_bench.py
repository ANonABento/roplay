"""Bench: should every speech turn carry the newest head frame? (roplay.social.speech_sight; checkpoint 1.5)

Each still (data/social/speech_sight_stills.yaml: frames of the local clips and Shadow Hand renders; nothing leaves
the Mac) is asked its question twice through the social session's own brain (SocialBrain: its system prompt, its
tools, a greeting in the history), streamed as live: once as plain text, once with the still as the head frame
(SeeingDecider). The model: Gemma 4 26B-A4B on this Mac (mlx-vlm's local OpenAI-style server, offline, 127.0.0.1).
Per request: first spoken words (s), whole decision (s), prompt tokens, the reply and its calls; per kind: accuracy.

    ~/.venvs/roplay-eyes/bin/python -m mlx_vlm.server --host 127.0.0.1 --port 8097 --model <repo>   (offline)
    .venv/bin/python scripts/social/shadow_hand_stills.py ~/roplay_data/social/speech_sight_stills
    .venv/bin/python -m roplay.social.speech_sight_bench --out results/social/speech_sight_1211.json

The Thor time is ESTIMATED from the published Edge-LLM numbers for this model (data/social/thor_published.yaml):
one image = its ViT time + its tokens' prefill at the batch-1 rate; the rest of the turn is the text turn's.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
STILLS = REPO / "data" / "social" / "speech_sight_stills.yaml"
CLIPS = Path.home() / "roplay_data" / "social" / "clips"
STILL_DIR = Path.home() / "roplay_data" / "social" / "speech_sight_stills"
THOR = REPO / "data" / "social" / "thor_published.yaml"
URL = "http://127.0.0.1:8097/v1/chat/completions"
MODEL = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
GREETING = "Hi there! Nice to see you."  # configs/scenarios/social.yaml greeting (said first, as live)
NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
NONE_WORDS = ("no fingers", "not holding up any", "none", "zero", "any fingers", "not holding any")


def first_number(text: str) -> Optional[int]:
    t = (text or "").lower()
    m = re.search(r"\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", t)
    if m:
        w = m.group(1)
        return int(w) if w.isdigit() else NUMBERS[w]
    return 0 if any(w in t for w in NONE_WORDS) else None


def score(item: Dict, said: str) -> Optional[bool]:
    a = item.get("answer")
    if a is None:
        return None
    if isinstance(a, int):
        return first_number(said) == a
    return any(w in said.lower() for w in a)


def frame_at(clip: str, t: float) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(CLIPS / clip))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, bgr = cap.read()
    if not ok:
        raise RuntimeError(f"no frame at {t} s in {clip}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_items(path: Path = STILLS, still_dir: Path = STILL_DIR) -> List[Dict]:
    import cv2

    d = yaml.safe_load(path.read_text())
    out = []
    for it in d["items"]:
        q = it.get("q") or d["fingers_q"]
        if "glob" in it:
            for p in sorted(still_dir.glob(it["glob"])):
                n = int(re.search(r"_n(\d+)", p.stem).group(1))
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                out.append({**{k: v for k, v in it.items() if k != "glob"}, "id": p.stem, "q": q, "answer": n, "rgb": rgb})
            continue
        out.append({**it, "q": q, "rgb": frame_at(it["clip"], float(it["t"]))})
    return out


class StubSkills:
    """The skills the bench brain needs (nothing moves): the clock, say, act (recorded)."""

    def __init__(self):
        from roplay.skills import load_library

        self.lib = load_library()
        self.acts: List[str] = []
        self.activity = ""

    def now(self) -> float:
        return time.time()

    def wait(self, dt: float) -> None:
        pass

    def say(self, text: str):
        from roplay.storage.schemas import Receipt

        return Receipt(tool="say", status="done", say="Said it.")

    def act(self, clip: str):
        from roplay.storage.schemas import Receipt

        self.acts.append(clip)
        return Receipt(tool="act", args={"clip": clip}, status="done", say=f"Played {clip}.")


def bench_brain(decider, gestures: List[str]):
    from roplay.orchestrator.reflex import Ears
    from roplay.social.session_live import offer_gestures, social_brain
    from roplay.social.speech_sight import load_session_config

    cfg = load_session_config()
    b = social_brain("default", StubSkills(), decider, Ears(), cfg)
    offer_gestures(b, gestures, cfg)
    b.msgs += [{"role": "user", "content": "[harness] A person walked up."}, {"role": "assistant", "content": GREETING}]
    return b, cfg


def ask(item: Dict, image: bool, url: str, model: str, gestures: List[str]) -> Dict:
    from roplay.orchestrator.decider import OpenAIDecider
    from roplay.social.speech_sight import SeeingDecider

    dec = OpenAIDecider(url=url, model=model, timeout=900.0,
                        extra={"cache_prompt": None, "chat_template_kwargs": {"enable_thinking": False}})
    b, cfg = bench_brain(dec, gestures)
    if image:
        rgb = item["rgb"]
        b.decider = SeeingDecider(dec, lambda: (0.0, rgb), lambda: 0.0, "Person", cfg)
        b.system += "\n" + cfg["speech_sight"]["system_line"]
    pieces: List[str] = []
    b.speech = pieces.append
    t0 = time.time()
    turn = b.hear(item["q"])
    wall = time.time() - t0
    d0 = turn.steps[0].decision if turn.steps else None
    usage = ((d0.raw or {}).get("usage") or {}) if d0 is not None else {}
    said = " ".join(turn.said)
    return {"id": item["id"], "kind": item["kind"], "q": item["q"], "image": image, "answer": item.get("answer"),
            "said": said, "calls": turn.calls, "ok": score(item, said),
            "first_words_s": round(d0.first_say_s, 3) if d0 is not None and d0.first_say_s else None,
            "decision_s": round(d0.latency_s, 3) if d0 is not None and d0.latency_s else None,
            "turn_s": round(wall, 3), "decisions": len(turn.steps),
            "prompt_tokens": usage.get("prompt_tokens"), "gen_tokens": usage.get("completion_tokens")}


def thor_image_s(path: Path = THOR, k: int = 1) -> float:
    """ESTIMATED Thor time one image adds to a request: its ViT + its tokens' prefill (batch 1), + the overhead."""
    p = yaml.safe_load(path.read_text())
    pub, m = p["published"], p["measured"]
    return (k * pub["vit_ms_per_image"] + k * pub["vit_tokens_per_image"] * pub["prefill_ms"] / pub["prefill_tokens"]
            + m["overhead_ms"]) / 1000.0


def summarize(rows: List[Dict]) -> Dict:
    def med(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.median(xs)), 3) if xs else None

    out: Dict = {}
    for kind in ("fingers", "visual", "chat"):
        for img in (False, True):
            rs = [r for r in rows if r["kind"] == kind and r["image"] == img]
            if not rs:
                continue
            graded = [r for r in rs if r["ok"] is not None]
            key = f"{kind}/{'image' if img else 'text'}"
            out[key] = {"n": len(rs), "correct": sum(1 for r in graded if r["ok"]), "graded": len(graded),
                        "first_words_s_median": med([r["first_words_s"] for r in rs]),
                        "decision_s_median": med([r["decision_s"] for r in rs]),
                        "prompt_tokens_median": med([r["prompt_tokens"] for r in rs])}
    for sub in ("doctor", "two_hands", "point", "shadow"):
        for img in (False, True):
            rs = [r for r in rows if r["kind"] == "fingers" and r["image"] == img and r["id"].startswith(sub)]
            if rs:
                out[f"fingers:{sub}/{'image' if img else 'text'}"] = f"{sum(1 for r in rs if r['ok'])}/{len(rs)}"
    pairs = {}
    for r in rows:
        pairs.setdefault(r["id"], {})[r["image"]] = r
    d_first = [p[True]["first_words_s"] - p[False]["first_words_s"] for p in pairs.values()
               if len(p) == 2 and p[True]["first_words_s"] and p[False]["first_words_s"]]
    d_tok = [p[True]["prompt_tokens"] - p[False]["prompt_tokens"] for p in pairs.values()
             if len(p) == 2 and p[True]["prompt_tokens"] and p[False]["prompt_tokens"]]
    out["mac: image adds to first words, s (median of pairs)"] = med(d_first)
    out["image prompt tokens (median of pairs)"] = med(d_tok)
    out["thor: image adds, s (ESTIMATE, published ViT + prefill)"] = round(thor_image_s(), 3)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "social" / "speech_sight_1211.json"))
    ap.add_argument("--url", default=URL)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", default="", help="comma-separated item ids (prefix match)")
    ap.add_argument("--gestures", default="bow,nod,shake_head,wave")
    a = ap.parse_args(argv)
    items = load_items()
    if a.only:
        items = [x for x in items if any(x["id"].startswith(p) for p in a.only.split(","))]
    gestures = [g for g in a.gestures.split(",") if g]
    rows: List[Dict] = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # warm the server (the first request loads and compiles: not a turn's time)
    ask({"id": "warm", "kind": "chat", "q": "Hi!", "rgb": items[0]["rgb"]}, True, a.url, a.model, gestures)
    for it in items:
        for img in (False, True):
            r = ask(it, img, a.url, a.model, gestures)
            rows.append(r)
            print(json.dumps({k: r[k] for k in ("id", "image", "ok", "first_words_s", "decision_s", "prompt_tokens",
                                                "said", "calls")}), flush=True)
            res = {"model": a.model + " (MLX 4-bit, this Mac, mlx-vlm server)", "url": a.url,
                   "made": time.strftime("%Y-%m-%d %H:%M"), "wall_s": round(time.time() - t0, 1),
                   "stills": str(STILLS.relative_to(REPO)), "gestures_offered": gestures,
                   "summary": summarize(rows), "rows": rows}
            out.write_text(json.dumps(res, indent=1))
    print(json.dumps(summarize(rows), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
