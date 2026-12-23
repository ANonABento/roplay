"""Clean synthetic speech with Qwen3-TTS 1.7B VoiceDesign (Apache-2.0) on the Spark. Resumable.

    python scripts/speech/gen_tts.py --root ~/roplay-cb/speech [--batch 48] [--limit N] [--only train|test|crowd|robot]
        [--shard 0/2]   (two processes share the GPU: one is bound by its own Python thread at ~85 % GPU)

Inputs (made by texts.py / speakers.py, in <root>/meta/): texts.jsonl, speakers.json.
Jobs:
  train / test  every text gets one speaker of its split (round-robin over a shuffled order, so each speaker says a
                spread of categories) and a speaking style (speakers.json style weights; hesitant texts get the
                hesitant style, stop words often raised / impatient)
  crowd         24 extra speakers (own ids cr*) saying chit-chat and open sentences: the babble source, never a target
  robot         the robot's own persona voices (configs/personas/*.yaml designs) saying robot lines: the far-end
                echo for the barge-in scenario
Output: <root>/clean/<split>/<id>.flac (24 kHz mono, as generated) + <root>/meta/clean_<split>.jsonl
(id, text, cat, items, speaker, style, instruct, seconds).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

ROBOT_LINES = [
    "Sure, I'll put the can in the bin.", "Okay, picking up the yellow ball now.", "Hello! What can I do for you today?",
    "I see a cup, a bottle and a cube on the table.", "Got it. One cheeseburger and a large Coke.",
    "Did you mean the red cube or the blue one?", "Done. Anything else?", "Let me take a look at the table first.",
    "I'm sorry, I didn't catch that. Could you say it again?", "Working on it. Please keep your hands clear.",
    "That one is a bit far away. I'll try with my left hand.", "The bin is full. Should I use the box instead?",
    "Oh, you want the sock? Sure, give me a second.", "Welcome in! Can I get you a drink from the shelf?",
    "I put the bottle on the tray. What next?", "Following you now. Walk slowly, please.",
    "Your total is twelve dollars and fifty cents.", "I can see three items. The mug is closest to me.",
    "Hold on, I'm still finishing the last one.", "Great job today. See you next time!",
]
CROWD_N = 24


def persona_designs(repo: Path) -> dict:
    import yaml
    out = {}
    for p in sorted((repo / "configs/personas").glob("*.yaml")):
        d = yaml.safe_load(p.read_text()) or {}
        q = ((d.get("voice") or {}).get("qwen3") or {})
        if q.get("design"):
            out[d.get("persona_id", p.stem)] = q["design"]
    return out


def jobs(root: Path, repo: Path, seed: int) -> dict:
    texts = [json.loads(l) for l in open(root / "meta/texts.jsonl")]
    spk = json.load(open(root / "meta/speakers.json"))
    styles, sw = spk["styles"], spk["style_weights"]
    r = random.Random(seed)
    out = {"train": [], "test": [], "crowd": [], "robot": []}
    for split in ("train", "test"):
        sps = [s for s in spk["speakers"] if s["split"] == split]
        ts = [t for t in texts if t["split"] == split]
        r.shuffle(ts)
        for i, t in enumerate(ts):
            s = sps[i % len(sps)]
            if t["style_text"] == "filler":
                st = "hesitant"
            elif t["cat"] == "stop" and r.random() < 0.5:
                st = r.choice(["raised", "impatient", "fast"])
            else:
                st = r.choices(list(sw), list(sw.values()))[0]
            out[split].append(dict(t, speaker=s["id"], accent=s["accent"], age=s["age"], gender=s["gender"],
                                   style=st, instruct=f"{s['design']} {styles[st]}"))
    # crowd: its own speakers (designs drawn like the training ones, different seed), chit-chat + open
    sys.path.insert(0, str(Path(__file__).parent))
    import speakers as spm
    crowd = spm.make(CROWD_N, 0, seed + 99)
    import texts as tm
    pool = tm.CHITCHAT + tm.OPEN
    for i in range(CROWD_N * 14):
        s = crowd[i % CROWD_N]
        st = r.choice(["calm", "fast", "cheerful", "raised"])
        out["crowd"].append(dict(id=f"cr{i:05d}", text=r.choice(pool), cat="crowd", items=[], speaker=f"cr{i % CROWD_N:03d}",
                                 accent=s["accent"], age=s["age"], gender=s["gender"], style=st,
                                 instruct=f"{s['design']} {styles[st]}", split="crowd"))
    for pid, d in persona_designs(repo).items():
        for j, line in enumerate(ROBOT_LINES):
            out["robot"].append(dict(id=f"rb_{pid}_{j:02d}", text=line, cat="robot", items=[], speaker=f"robot_{pid}",
                                     accent="robot", age="", gender="", style="persona", instruct=d, split="robot"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/roplay-cb/speech"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="test,robot,crowd,train")
    ap.add_argument("--seed", type=int, default=1218)
    ap.add_argument("--shard", default="0/1", help="i/n: this process does ids with crc32(id) %% n == i")
    a = ap.parse_args()
    si, sn = (int(v) for v in a.shard.split("/"))
    root, repo = Path(a.root), Path(__file__).resolve().parents[2]
    J = jobs(root, repo, a.seed)
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    # the Spark is shared: stay inside our ~55 GB of unified memory (batch 64 alone cached 62 GB)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SPEECH_GPU_FRACTION", "0.40")))
    m = Qwen3TTSModel.from_pretrained(snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
                                      device_map="cuda:0", dtype=torch.bfloat16)
    for split in a.only.split(","):
        js = J[split]
        odir = root / "clean" / split
        odir.mkdir(parents=True, exist_ok=True)
        meta = root / "meta" / f"clean_{split}.jsonl"
        done = {json.loads(l)["id"] for l in open(meta)} if meta.exists() else set()
        if sn > 1:  # each shard appends to its own file; merged with `cat` (ids are disjoint)
            meta = root / "meta" / f"clean_{split}.s{si}.jsonl"
            done |= {json.loads(l)["id"] for l in open(meta)} if meta.exists() else set()
        todo = [j for j in js if j["id"] not in done and zlib.crc32(j["id"].encode()) % sn == si]
        if a.limit:
            todo = todo[:a.limit]
        todo.sort(key=lambda j: len(j["text"]))  # similar lengths per batch: less padding
        t0, secs, n = time.time(), 0.0, 0
        print(f"[{split}] {len(todo)} to do ({len(done)} done)", flush=True)
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]
            try:
                # cap the codec tokens (12.5 Hz) at the longest plausible length: the default 2048 (164 s) let
                # one runaway sample hold the whole batch (throughput fell 5x)
                cap = int(12.5 * (2.5 + 0.15 * max(len(j["text"]) for j in b))) + 12
                wavs, sr = m.generate_voice_design(text=[j["text"] for j in b], instruct=[j["instruct"] for j in b],
                                                   language=["English"] * len(b), max_new_tokens=cap)
            except Exception as e:  # noqa: BLE001 -- one bad batch must not end the night
                print(f"[{split}] batch {i} failed: {e!r}", flush=True)
                torch.cuda.empty_cache()
                continue
            with open(meta, "a") as f:
                for j, w in zip(b, wavs):
                    w = np.asarray(w, np.float32).reshape(-1)
                    dur = len(w) / sr
                    # runaway generations (a known failure of AR TTS): far longer than the text can take
                    if dur > 2.5 + 0.15 * len(j["text"]) or dur < 0.25:
                        print(f"[{split}] drop {j['id']} {dur:.1f}s for {len(j['text'])} chars", flush=True)
                        continue
                    sf.write(odir / f"{j['id']}.flac", w, sr)
                    f.write(json.dumps(dict(j, seconds=round(dur, 3), sr=sr)) + "\n")
                    secs += dur
                    n += 1
            el = time.time() - t0
            print(f"[{split}] {i + len(b)}/{len(todo)}  {secs / 3600:.2f} h audio in {el / 60:.1f} min "
                  f"(x{secs / max(el, 1e-6):.1f} real time)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
