"""Run 4: one contact-sheet JPG from play_rally_clip.py renders -- per clip, the frame at each shown ball's paddle
contact (or 0.6 s after the person's hit when the paddle never touched it), one row per clip.

    PYTHONPATH=. python scripts/analysis/render_contact_sheet.py docs/research/ping_pong_renders_1207/{c0.3_block_topspin,c1.0_gentle,...} \
        --out docs/research/ping_pong_renders_1207/contact_sheet.jpg
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def frame_at(mp4: Path, n: int) -> Image.Image:
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = Path("/tmp") / f"sheet_{mp4.stem}_{n}.png"
    subprocess.run([ff, "-loglevel", "error", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{n})", "-frames:v", "1", str(tmp)], check=True)
    return Image.open(tmp).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", help="clip path stems (<stem>.mp4 + <stem>.json)")
    ap.add_argument("--width", type=int, default=760, help="per tile (both camera panes)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for stem in a.clips:
        stem = Path(stem)
        info = json.loads(Path(f"{stem}.json").read_text())
        args = info["args"]
        hold = int(args["fps"] * 0.4)
        start, tiles = 0, []
        for b in info["shown"]:
            t0 = b["t_launch"] - args["lead"]
            n_ball = int(np.ceil((b["t_end"] - t0) / 0.01 / args["every"]))
            t_show = b["contact_t"] + 0.02 if b["contact_t"] else b["t_launch"] + 0.6
            k = start + min(n_ball - 1, int(round((t_show - t0) / 0.01 / args["every"])))
            im = frame_at(Path(f"{stem}.mp4"), k)
            tiles.append(im.resize((a.width, int(im.height * a.width / im.width))))
            start += n_ball + hold
        rows.append(tiles)
    W = a.width * max(len(r) for r in rows)
    H = sum(r[0].height for r in rows)
    sheet = Image.new("RGB", (W, H), (20, 20, 20))
    y = 0
    for r in rows:
        for i, t in enumerate(r):
            sheet.paste(t, (i * a.width, y))
        y += r[0].height
    sheet.save(a.out, quality=85)
    print(a.out, sheet.size, Path(a.out).stat().st_size)


if __name__ == "__main__":
    main()
