"""Recorded sessions (roplay.recording): list, inspect the sync, label, export, delete, prune. Local files only.

    python scripts/record/session.py list
    python scripts/record/session.py inspect <id> [--json]          # streams, sync chains, cost
    python scripts/record/session.py label <id> --success yes --quality 4 --mistake 12.5:14.0:"dropped the can" \
                                               --correction 13.0:"operator said stop" --notes "..."
    python scripts/record/session.py export-lerobot <id> <out> [--fps 30] [--task "..."] [--from 10 --to 40]
    python scripts/record/session.py finish-parquet <out>           # where pyarrow is
    python scripts/record/session.py export-dream <out.jsonl> <id> [<id> ...] [--complete-only]
    python scripts/record/session.py compact <id>                   # WAV -> FLAC (ffmpeg, offline: never during a session)
    python scripts/record/session.py delete <id>                    # gone now (voices, faces: on request)
    python scripts/record/session.py prune [--keep-days 14] [--max-gb 50]
    python scripts/record/session.py keep <id> [--off]              # never pruned (a labelled set in use)

Sessions live under $ROPLAY_RECORD_DIR (default ~/roplay_data/sessions). An <id> may also be a path.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay import recording  # noqa: E402
from roplay.recording import retention  # noqa: E402


def _dir(sid: str) -> Path:
    p = Path(sid).expanduser()
    if p.is_dir() and (p / "meta.json").is_file():
        return p
    return retention.session_dir(recording.root(), sid)


def _span(s: str):
    a, b, *rest = s.split(":", 2)
    return float(a), float(b), (rest[0] if rest else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("inspect")
    p.add_argument("id")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("label")
    p.add_argument("id")
    p.add_argument("--success", choices=("yes", "no", "unset"))
    p.add_argument("--quality", type=int, choices=range(1, 6))
    p.add_argument("--mistake", action="append", default=[], help="from:to:what (session seconds)")
    p.add_argument("--correction", action="append", default=[], help="at:what (session seconds)")
    p.add_argument("--notes")
    p.add_argument("--by", default="")
    p = sub.add_parser("export-lerobot")
    p.add_argument("id")
    p.add_argument("out")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--task")
    p.add_argument("--from", dest="t0", type=float)
    p.add_argument("--to", dest="t1", type=float)
    p = sub.add_parser("finish-parquet")
    p.add_argument("out")
    p = sub.add_parser("export-dream")
    p.add_argument("out")
    p.add_argument("ids", nargs="+")
    p.add_argument("--complete-only", action="store_true")
    p = sub.add_parser("compact")
    p.add_argument("id")
    p = sub.add_parser("delete")
    p.add_argument("id")
    p = sub.add_parser("keep")
    p.add_argument("id")
    p.add_argument("--off", action="store_true")
    p = sub.add_parser("prune")
    p.add_argument("--keep-days", type=float)
    p.add_argument("--max-gb", type=float)
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for s in retention.sessions(recording.root()):
            print(f"{s['id']:40s} {s['bytes'] / 1e6:8.1f} MB  {s['duration_s'] or '?':>8} s  "
                  f"{'kept ' if s['kept'] else ''}{'labelled' if s['labelled'] else ''}")
        return 0
    if a.cmd == "inspect":
        from roplay.recording import sync

        rep = sync.report(_dir(a.id))
        print(json.dumps(rep, indent=1, default=str) if a.json else "\n".join(sync.lines(rep)))
        return 0
    if a.cmd == "label":
        d = _dir(a.id)
        lab = json.loads((d / "labels.json").read_text())
        if a.success:
            lab["success"] = None if a.success == "unset" else a.success == "yes"
        if a.quality:
            lab["quality"] = a.quality
        for m in a.mistake:
            t0, t1, what = _span(m)
            lab.setdefault("mistakes", []).append({"from": t0, "to": t1, "what": what})
        for c in a.correction:
            at, _, what = c.partition(":")
            lab.setdefault("corrections", []).append({"at": float(at), "what": what})
        if a.notes is not None:
            lab["notes"] = a.notes
        lab["labelled_by"], lab["labelled_at"] = a.by or lab.get("labelled_by"), time.time()
        (d / "labels.json").write_text(json.dumps(lab, indent=1))
        print(json.dumps(lab, indent=1))
        return 0
    if a.cmd == "export-lerobot":
        from roplay.recording import lerobot3

        rng = None if a.t0 is None and a.t1 is None else (a.t0 or 0.0, a.t1 if a.t1 is not None else 1e12)
        print(json.dumps(lerobot3.export(_dir(a.id), a.out, fps=a.fps, task=a.task, t_range=rng), indent=1, default=str))
        return 0
    if a.cmd == "finish-parquet":
        from roplay.recording import lerobot3

        print(lerobot3.finish_parquet(a.out))
        return 0
    if a.cmd == "export-dream":
        from roplay.recording import dream

        print(dream.export([_dir(i) for i in a.ids], a.out, complete_only=a.complete_only))
        return 0
    if a.cmd == "compact":
        d = _dir(a.id)
        if shutil.which("ffmpeg") is None:
            print("ffmpeg not found")
            return 1
        for w in sorted((d / "audio").glob("*.wav")):
            out = w.with_suffix(".flac")
            r = subprocess.run(["nice", "-n", "19", "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(w),
                                "-c:a", "flac", str(out)])
            if r.returncode == 0 and out.stat().st_size > 0:
                print(f"{w.name}: {w.stat().st_size / 1e6:.1f} -> {out.stat().st_size / 1e6:.1f} MB")
                w.unlink()  # (the reader reads .wav; decode the .flac back with ffmpeg to read it)
        return 0
    if a.cmd == "delete":
        n = retention.delete(recording.root(), a.id)
        print(f"deleted {a.id} ({n / 1e6:.1f} MB)")
        return 0
    if a.cmd == "keep":
        d = _dir(a.id)
        if a.off:
            (d / "keep").unlink(missing_ok=True)
        else:
            (d / "keep").write_text("kept: never pruned\n")
        return 0
    if a.cmd == "prune":
        print("deleted:", retention.prune(recording.root(), a.keep_days, a.max_gb) or "nothing")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
