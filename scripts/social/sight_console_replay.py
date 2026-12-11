"""A twin greeting run (roplay.social.greeting_glance) as a console log, to look at it in the console on this Mac: the
person's lines as heard (`[voice] stt`), the robot's as replies (`[voice] respond`), its tools (`[voice] tool`), and the
sight lane's own lines (`[voice] sight {...}`, as the lane wrote them), each at its twin time from a start wall time.
A replay for the screen, not a live session: the console labels nothing as live from it.

    python scripts/social/sight_console_replay.py ~/roplay_data/social/greeting_glance_1210 --log <dir>/live.log
    python -m roplay.runtime.g2.console.server --port 8812 --fake-feed --log <dir>/live.log \
        --data ~/roplay_data/social/greeting_glance_1210
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def stamp(wall: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall)) + f",{int((wall % 1) * 1000):03d}"


def lines(run: Path, t0: float) -> list:
    tl = json.loads((run / "timeline.json").read_text())
    out = [(0.0, "[voice] brain   tools persona=rookie role=cleanup scenario=cleanup")]
    for r in tl["rows"]:
        t = float(r.get("t") or 0.0)
        if r["who"] == "person" and r["what"] == "says":
            out.append((t + 0.9, f"[voice] stt     200 ms backend='twin' text={r['text']!r}"))
        elif r["who"] == "robot" and r["what"] == "says":
            out.append((t, f"[voice] respond  460 ms reply={r['text']!r}"))
        elif r["who"] == "brain tool" and r["what"] not in ("say", "act"):
            args = ", ".join(f"{k}={v}" for k, v in (r.get("args") or {}).items())
            out.append((t, f"[voice] tool    {r['what']}({args}) started"))
            out.append((float(r.get("end") or t), f"[voice] tool    {r['what']}({args}) {r['status']} in "
                                                   f"{float(r.get('end') or t) - t:.1f} s"))
    ests = [c["thor_est_s"] for c in tl.get("sight_calls", [])]  # runs before est_ms was logged: from the router
    k = 0
    for ln in (run / "voice.log").read_text().splitlines():
        if ln.startswith("[voice] sight   {"):
            rec = json.loads(ln.split("sight   ", 1)[1])
            if rec.get("kind") == "glance":
                if "est_ms" not in rec and k < len(ests):
                    rec["est_ms"] = round(ests[k] * 1000)
                k += 1
            out.append((float(rec.get("t", 0.0)), "[voice] sight   " + json.dumps(rec, separators=(",", ":"))))
    out.sort(key=lambda x: x[0])
    return [f"{stamp(t0 + t)} {msg}" for t, msg in out]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--start", type=float, default=None, help="wall time of twin t = 0 (default: now minus the run)")
    a = ap.parse_args()
    tl = json.loads((a.run / "timeline.json").read_text())
    t0 = a.start if a.start is not None else time.time() - float(tl.get("twin_s", 0.0)) - 5.0
    a.log.parent.mkdir(parents=True, exist_ok=True)
    a.log.write_text("\n".join(lines(a.run, t0)) + "\n")
    print(a.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
