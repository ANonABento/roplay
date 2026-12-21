"""NeMo manifests for the later fine-tune (one JSON object per line: audio_filepath, duration, text, + our tags).

    python scripts/speech/manifest.py --root ~/roplay-cb/speech

Writes <root>/manifests/:
  train.json        clean training speech (24 kHz FLAC; NeMo resamples on load) + its software scenes (aug/train) +
                    the training-split utterances played through the robot (s1-s3 beam and mic-0 copies)
  val.json          5 % of the training *speakers*, held back from train.json (for checkpoint picking)
  test_robot.json   the gate: held-out speakers and texts played through the robot (s5_test, s5_test_noisy), beam
  test_robot_raw0.json  the same, mic 0 of the raw capture
  test_clean.json / test_aug.json   the held-out set as generated / in software scenes (diagnostics, not the gate)
  noise.json        robot fan / room-tone and robot-echo-only stretches, for on-the-fly noise mixing
Never mixes a test speaker or test text into train / val (asserted).
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path


def rows(p: Path):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "roplay-cb/speech"))
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "manifests"
    out.mkdir(exist_ok=True)
    clean = [r for p in sorted(root.glob("meta/clean_train*.jsonl")) for r in rows(p)]
    aug = rows(root / "meta/aug_train.jsonl")
    robot = [r for r in rows(root / "robot/manifest.jsonl") if "text" in r]  # utterances (not noise/echo)
    val_spk = {r["speaker"] for r in clean if zlib.crc32(r["speaker"].encode()) % 20 == 0}
    train, val = [], []

    def add(r, path, dur, kind, **tags):
        e = dict(audio_filepath=path, duration=dur, text=r["text"], kind=kind, speaker=r.get("speaker"),
                 cat=r.get("cat"), **tags)
        (val if r.get("speaker") in val_spk else train).append(e)
    for r in clean:
        add(r, str(root / "clean/train" / f"{r['id']}.flac"), r["seconds"], "clean")
    for r in aug:
        add(r, r["path"], r["seconds"], "aug", scene=r["tags"]["scene"])
    test_robot, test_raw = [], []
    for r in robot:
        if r.get("split") == "test":
            test_robot.append(dict(audio_filepath=r["beam"], duration=r["seconds"], text=r["text"], tag=r["tag"],
                                   items=r.get("items", [])))
            test_raw.append(dict(test_robot[-1], audio_filepath=r["raw"], channel=0))
        else:
            add(r, r["beam"], r["seconds"], "robot_beam", tag=r["tag"])
            add(r, r["raw"], r["seconds"], "robot_raw0", tag=r["tag"], channel=0)
    test_spk = {r["speaker"] for r in rows(root / "meta/clean_test.jsonl")}
    assert not test_spk & {e["speaker"] for e in train + val}, "test speaker in train"
    test_txt = {r["text"] for r in rows(root / "meta/clean_test.jsonl") if r["cat"] not in ("stop", "readback", "greet")}
    assert not test_txt & {e["text"] for e in train + val}, "test text in train"
    tc = [dict(audio_filepath=str(root / "clean/test" / f"{r['id']}.flac"), duration=r["seconds"], text=r["text"])
          for r in rows(root / "meta/clean_test.jsonl")]
    ta = [dict(audio_filepath=r["path"], duration=r["seconds"], text=r["text"], scene=r["tags"]["scene"])
          for r in rows(root / "meta/aug_test.jsonl")]
    noise = [dict(audio_filepath=r["path"], duration=r["seconds"], kind=r["kind"], channels=6)
             for r in rows(root / "robot/manifest.jsonl") if "kind" in r]
    for name, rs in (("train", train), ("val", val), ("test_robot", test_robot), ("test_robot_raw0", test_raw),
                     ("test_clean", tc), ("test_aug", ta), ("noise", noise)):
        with open(out / f"{name}.json", "w") as f:
            for e in rs:
                f.write(json.dumps(e) + "\n")
        h = sum(e.get("duration", 0) for e in rs) / 3600
        print(f"{name:16s} {len(rs):6d} rows {h:6.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
