"""Evaluate the released model and every fine-tune checkpoint as it appears; write RESULTS.md when training ends.

Per checkpoint (exactly the live streaming path: stt_eval.py -> NemotronStreamingSTT, att_context [70, 6]):
  robot test (beam and raw mic 0): WER + item-name accuracy by scenario (s5_test_v100 = clean, s5_test_noisy_v100 =
  babble), TTS clean test, and the forgetting checks: LibriSpeech test-clean and Common Voice test samples.
Results: <root>/finetune/evals/<name>/<set>.json, the summary <root>/finetune/RESULTS.md (rewritten after each
evaluation, marked final once <exp>/TRAIN_DONE or STOPPED_NAN exists and everything is evaluated).

  venv_asr/bin/python -I eval_watch.py            # (run.sh starts it next to training)
  venv_asr/bin/python -I eval_watch.py --once     # evaluate what is there, write RESULTS.md, exit
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ROPLAY_SPEECH", Path.home() / "roplay-cb/speech"))
F = ROOT / "finetune"
PY = str(ROOT / "venv_asr/bin/python")
EVAL = str(ROOT / "code/scripts/speech/stt_eval.py")
SETS = [("robot", "beam"), ("robot", "raw0"), ("clean", "beam"),
        ("manifest:" + str(F / "data/test_ls.json"), "beam"), ("manifest:" + str(F / "data/test_cv.json"), "beam")]


def set_name(s, audio):
    return (Path(s.split(":", 1)[1]).stem if s.startswith("manifest:") else s) + ("" if audio == "beam" else "_" + audio)


def ckpts(exp: Path):
    out = []
    for p in (exp / "run/checkpoints").glob("ft--*.ckpt"):
        m = re.search(r"step=(\d+)", p.name)
        if m and "-last" not in p.name:
            out.append((int(m.group(1)), p))
    return sorted(out)


def to_nemo(ckpt: Path, dst: Path):
    code = f"""
import numpy as np; np.row_stack = getattr(np, "row_stack", np.vstack)
import torch, nemo.collections.asr as na
m = na.models.ASRModel.from_pretrained("nvidia/nemotron-speech-streaming-en-0.6b", map_location="cpu")
sd = torch.load({str(ckpt)!r}, map_location="cpu", weights_only=False)["state_dict"]
print(m.load_state_dict(sd, strict=False))
m.save_to({str(dst)!r})
"""
    subprocess.run([PY, "-I", "-c", code], check=True, stdout=subprocess.DEVNULL)


def evaluate(name: str, model: str):
    d = F / "evals" / name
    d.mkdir(parents=True, exist_ok=True)
    complete = True
    for s, audio in SETS:
        out = d / f"{set_name(s, audio)}.json"
        if out.exists():
            continue
        if s.startswith("manifest:") and not Path(s.split(":", 1)[1]).exists():
            complete = False  # not prepared yet: evaluated on a later pass
            continue
        cmd = [PY, "-I", EVAL, "--set", s, "--audio", audio, "--out", str(out)] + (["--model", model] if model else [])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, CUDA_MODULE_LOADING="LAZY"))
    if complete:
        (d / "DONE").touch()


def summary(final: bool):
    def get(name, s, tag="ALL"):
        p = F / "evals" / name / f"{s}.json"
        if not p.exists():
            return None
        return json.load(open(p))["by_tag"].get(tag)

    val = {}
    pj = F / "exp/progress.jsonl"
    if pj.exists():
        for l in open(pj):
            r = json.loads(l)
            if "val_wer" in r:
                val[r["step"]] = r["val_wer"]
    names = ["base"] + [f"step{n}" for n, _ in ckpts(F / "exp")] + (["final"] if (F / "evals/final/DONE").exists() else [])
    names = [n for n in dict.fromkeys(names) if (F / "evals" / n / "robot.json").exists()]

    def cell(v, items=True):
        if not v:
            return "-"
        return f"{v['wer']:.1f}" + (f" / {v['item_acc']:.1f}" if items and v.get("item_acc") is not None else "")

    lines = ["# Nemotron streaming 0.6B fine-tune: results" + ("" if final else " (in progress)"), "",
             f"Updated {time.strftime('%Y-%m-%d %H:%M')}. WER % / item-name accuracy %. Streaming as live "
             "(att_context [70, 6], 560 ms lookahead), greedy, no boost. Robot test: held-out speakers played "
             "through the robot (200 clean, 200 babble). Forgetting checks: LibriSpeech test-clean and Common Voice "
             "test samples (500 each). Reference: released model clean 4.9 / 90.5, babble 45.9 / 45.2.", "",
             "| model | val WER | robot clean | robot babble | robot all | robot raw mic0 all | TTS clean | LibriSpeech | Common Voice |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        step = int(n[4:]) if n.startswith("step") else None
        v = val.get(step)
        lines.append(f"| {n} | {100 * v:.2f} |" if v is not None else f"| {n} | - |")
        lines[-1] += " " + " | ".join([cell(get(n, "robot", "s5_test_v100")), cell(get(n, "robot", "s5_test_noisy_v100")),
                                       cell(get(n, "robot")), cell(get(n, "robot_raw0")), cell(get(n, "clean"), False),
                                       cell(get(n, "test_ls"), False), cell(get(n, "test_cv"), False)]) + " |"
    cand = [n for n in names if n != "base" and get(n, "robot")]
    if cand and get("base", "robot"):
        b = {s: (get("base", s) or {}).get("wer") for s in ("robot", "test_ls", "test_cv", "clean")}

        def ok(n):  # forgetting guard: real-speech and TTS-clean WER no worse than base + 10% relative + 0.3 abs
            return all(get(n, s) is None or b[s] is None or get(n, s)["wer"] <= b[s] * 1.1 + 0.3
                       for s in ("test_ls", "test_cv", "clean"))
        good = [n for n in cand if ok(n)]
        best = min(good or cand, key=lambda n: get(n, "robot")["wer"])
        lines += ["", f"**Best checkpoint (lowest robot-all WER{' within the forgetting guard' if good else ', NO checkpoint passes the forgetting guard'}):"
                  f" {best}** -- robot all {get(best, 'robot')['wer']:.1f}% vs base {b['robot']:.1f}%."]
        if best.startswith("step"):
            lines.append(f"Checkpoint: `{next(p for s, p in ckpts(F / 'exp') if s == int(best[4:]))}` "
                         "(convert with eval_watch.to_nemo, or use the final .nemo in exp/run/checkpoints).")
    if (F / "exp/STOPPED_NAN").exists():
        lines += ["", "**Training stopped: 20 non-finite losses in a row** (" + (F / "exp/STOPPED_NAN").read_text().strip() + ")."]
    if (F / "exp/TRAIN_FAILED").exists():
        lines += ["", "**Training crashed 5 times in a row and was given up** (see logs/train.log)."]
    lines += ["", "Per-row results: `finetune/evals/<model>/<set>.json`. Progress log: `finetune/exp/progress.jsonl`."]
    tmp = F / "RESULTS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(F / "RESULTS.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    exp = F / "exp"
    while True:
        if not (F / "evals/base/DONE").exists():
            evaluate("base", "")  # (incomplete until the forgetting-check manifests exist; finished on a later pass)
            summary(False)
        for step, p in ckpts(exp):
            name = f"step{step}"
            if (F / "evals" / name / "DONE").exists():
                continue
            nemo = F / "evals" / f"{name}.nemo"
            if not nemo.exists():
                to_nemo(p, nemo)
            evaluate(name, str(nemo))
            nemo.unlink()  # the .ckpt stays; ~2.4 GB per .nemo is not worth keeping
            summary(False)
        done = any((exp / m).exists() for m in ("TRAIN_DONE", "STOPPED_NAN", "TRAIN_FAILED"))
        if done:
            finals = sorted((exp / "run/checkpoints").glob("*.nemo"))
            if finals and not (F / "evals/final/DONE").exists():
                evaluate("final", str(finals[-1]))
            summary(True)
            return
        if a.once:
            summary(False)
            return
        time.sleep(120)


if __name__ == "__main__":
    sys.exit(main())
