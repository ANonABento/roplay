"""See what the program plans before a real pick: the twin rehearsal pick_place runs, as a video.

    python scripts/render_rehearsal.py <scene.yaml> obj_3                     # -> <scene dir>/rehearsal_obj_3.mp4
    python scripts/render_rehearsal.py <scene.yaml> obj_3 --out /tmp/r.mp4 --joints latest
    # on the Thor (headless):
    MUJOCO_GL=egl /data/roplay/brain-venv/bin/python scripts/render_rehearsal.py /data/roplay/eyes/<stamp>/scene.yaml obj_3

The twin is built exactly as `python -m roplay.runtime.g2.pick_place <scene.yaml> <obj>` builds it
(roplay.sim.tabletop.load -> rehearse(meas, item, joints, arms=..., torso=...)), and the same rehearsal
runs; a front-3/4 camera films the table, the bin, the items (the chosen one orange) and the robot,
with the stage (reach / grasp / lift / carry / release / home) written on it and PASS/FAIL at the end.

Start joints (--joints): a pose json ({"joints": {...}}: pose.json, pose_tf.json, a snapshot), an A1 run
log that recorded them ("start_joints"), or `latest` (the newest such log in $ROPLAY_DATA/a1). Default:
the look's own pose_tf.json beside the scene (eyes_scene output), else pose.json there, else the
snapshot pick_place uses on the Mac. On the robot the real rehearsal starts from the joints *now*:
pass --joints latest after a pick_place run (or the look's pose if nothing moved since).

Video: ffmpeg if on PATH (else imageio-ffmpeg, else OpenCV); with none of them it writes PNG frames to
<out>_frames/. Text: Pillow, else OpenCV, else a built-in pixel font.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

W, H, FPS = 960, 540, 25
STAGE_RGB = {"reach": (120, 200, 255), "pre": (120, 200, 255), "grasp": (255, 200, 80), "close": (255, 200, 80),
             "lift": (140, 230, 140), "carry": (200, 160, 255), "lower": (200, 160, 255),
             "release": (255, 140, 140), "rise": (180, 180, 180), "retreat": (180, 180, 180),
             "home": (220, 220, 220), "look": (220, 220, 220)}


# ----------------------------------------------------------------------------- joints -----

def _pose_joints(j: dict) -> dict:
    return {k: float(v) for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def start_joints(spec: str | None, scene: Path) -> tuple[dict, str]:
    """(joints, where they came from)."""
    from roplay.runtime.g2.pick_place import DATA, SNAPSHOT

    if spec == "latest":
        logs = sorted((DATA / "a1").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in logs:
            try:
                j = json.loads(p.read_text()).get("start_joints")
            except (OSError, ValueError):
                continue
            if j:
                return _pose_joints(j), str(p)
        raise SystemExit(f"no run log with start_joints in {DATA / 'a1'}")
    if spec:
        d = json.loads(Path(spec).read_text())
        j = d.get("start_joints") or d.get("joints")
        if not j:
            raise SystemExit(f"{spec}: no 'joints' / 'start_joints' in it")
        return _pose_joints(j), spec
    here = scene.resolve().parent
    for p in [*sorted(here.glob("*/pose_tf.json")), here / "pose_tf.json", here / "pose.json", SNAPSHOT]:
        if p.exists():
            return _pose_joints(json.loads(p.read_text())["joints"]), str(p)
    raise SystemExit("no start joints found: pass --joints")


# ------------------------------------------------------------------------------- text -----

_FONT5x7 = {  # fallback pixel font, 5 columns x 7 rows, each row a 5-bit mask
    "A": "0E 11 11 1F 11 11 11", "B": "1E 11 11 1E 11 11 1E", "C": "0E 11 10 10 10 11 0E", "D": "1E 11 11 11 11 11 1E",
    "E": "1F 10 10 1E 10 10 1F", "F": "1F 10 10 1E 10 10 10", "G": "0E 11 10 17 11 11 0F", "H": "11 11 11 1F 11 11 11",
    "I": "0E 04 04 04 04 04 0E", "J": "07 02 02 02 02 12 0C", "K": "11 12 14 18 14 12 11", "L": "10 10 10 10 10 10 1F",
    "M": "11 1B 15 15 11 11 11", "N": "11 11 19 15 13 11 11", "O": "0E 11 11 11 11 11 0E", "P": "1E 11 11 1E 10 10 10",
    "Q": "0E 11 11 11 15 12 0D", "R": "1E 11 11 1E 14 12 11", "S": "0F 10 10 0E 01 01 1E", "T": "1F 04 04 04 04 04 04",
    "U": "11 11 11 11 11 11 0E", "V": "11 11 11 11 11 0A 04", "W": "11 11 11 15 15 15 0A", "X": "11 11 0A 04 0A 11 11",
    "Y": "11 11 0A 04 04 04 04", "Z": "1F 01 02 04 08 10 1F", "0": "0E 11 13 15 19 11 0E", "1": "04 0C 04 04 04 04 0E",
    "2": "0E 11 01 02 04 08 1F", "3": "1F 02 04 02 01 11 0E", "4": "02 06 0A 12 1F 02 02", "5": "1F 10 1E 01 01 11 0E",
    "6": "06 08 10 1E 11 11 0E", "7": "1F 01 02 04 08 08 08", "8": "0E 11 11 0E 11 11 0E", "9": "0E 11 11 0F 01 02 0C",
    " ": "00 00 00 00 00 00 00", ".": "00 00 00 00 00 0C 0C", ":": "00 0C 0C 00 0C 0C 00", "-": "00 00 00 1F 00 00 00",
    "/": "01 01 02 04 08 10 10", "|": "04 04 04 04 04 04 04", "_": "00 00 00 00 00 00 1F", "(": "02 04 08 08 08 04 02",
    ")": "08 04 02 02 02 04 08", "+": "00 04 04 1F 04 04 00", ",": "00 00 00 00 0C 04 08", "=": "00 00 1F 00 1F 00 00",
}


class Text:
    """Draw text on an RGB uint8 image with whatever is installed."""

    def __init__(self):
        self.kind = "pixel"
        try:
            from PIL import Image, ImageDraw, ImageFont  # noqa: F401

            self.kind = "pil"
            self._fonts = {}
        except ImportError:
            try:
                import cv2  # noqa: F401

                self.kind = "cv2"
            except ImportError:
                pass

    def _pil_font(self, size):
        from PIL import ImageFont

        if size not in self._fonts:
            f = None
            for p in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"):
                try:
                    f = ImageFont.truetype(p, size)
                    break
                except OSError:
                    pass
            self._fonts[size] = f or ImageFont.load_default()
        return self._fonts[size]

    def box(self, img: np.ndarray, x0, y0, x1, y1, alpha=0.55):
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha)).astype(np.uint8)

    def put(self, img: np.ndarray, x: int, y: int, s: str, size: int = 20, rgb=(255, 255, 255)) -> np.ndarray:
        if self.kind == "pil":
            from PIL import Image, ImageDraw

            im = Image.fromarray(img)
            ImageDraw.Draw(im).text((x, y), s, font=self._pil_font(size), fill=tuple(rgb))
            return np.asarray(im).copy()
        if self.kind == "cv2":
            import cv2

            cv2.putText(img, s, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, tuple(int(c) for c in rgb),
                        max(1, size // 14), cv2.LINE_AA)
            return img
        k = max(1, size // 8)  # pixel font scale
        cx = x
        for ch in s.upper():
            rows = _FONT5x7.get(ch, _FONT5x7[" "]).split()
            for r, hexrow in enumerate(rows):
                bits = int(hexrow, 16)
                for c in range(5):
                    if bits & (1 << (4 - c)):
                        y0, x0 = y + r * k, cx + c * k
                        img[y0:y0 + k, x0:x0 + k] = rgb
            cx += 6 * k
        return img


# ------------------------------------------------------------------------------ video -----

class Sink:
    def __init__(self, out: Path):
        self.out, self.kind, self.n = out, None, 0
        ff = shutil.which("ffmpeg")
        if ff is None:
            try:
                import imageio_ffmpeg

                ff = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                ff = None
        if ff:
            self.kind = "ffmpeg"
            self.p = subprocess.Popen(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                 "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
                 "-preset", "veryfast", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
            return
        try:
            import cv2

            self.kind = "cv2"
            self.vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            self._cv2 = cv2
            return
        except ImportError:
            pass
        self.kind = "png"
        self.dir = out.with_suffix("").with_name(out.stem + "_frames")
        self.dir.mkdir(parents=True, exist_ok=True)

    def write(self, rgb: np.ndarray):
        if self.kind == "ffmpeg":
            self.p.stdin.write(rgb.tobytes())
        elif self.kind == "cv2":
            self.vw.write(self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR))
        else:
            from roplay.sim.view import _save_png

            _save_png(self.dir / f"{self.n:05d}.png", rgb)
        self.n += 1

    def close(self) -> str:
        if self.kind == "ffmpeg":
            self.p.stdin.close()
            self.p.wait()
            return str(self.out)
        if self.kind == "cv2":
            self.vw.release()
            return str(self.out)
        return str(self.dir) + "/ (PNG frames: no ffmpeg / OpenCV here)"


# ----------------------------------------------------------------------------- camera -----

class Film:
    """A rehearse() viewer: renders a frame every `speed`/FPS sim seconds."""

    def __init__(self, sink: Sink, item: str, speed: float, title: str):
        self.sink, self.item, self.speed, self.title = sink, item, speed, title
        self.text = Text()
        self.next_t = 0.0

    def attach(self, robot, skills):
        import mujoco

        self.r, self.sk = robot, skills
        m = robot.m
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
        m.vis.global_.offheight = max(m.vis.global_.offheight, H)
        try:  # the chosen item in orange (picture only: physics doesn't read colours)
            bid = m.body(self.item).id
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == bid:
                    m.geom_rgba[g] = [1.0, 0.55, 0.05, 1.0]
        except KeyError:
            pass
        self.ren = mujoco.Renderer(m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        # front-3/4 from the robot's right front (the bin side), looking at the table edge / arm
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 148.0, -28.0, 2.1
        self.cam.lookat[:] = [0.55, -0.12, 0.85]

    def stage(self) -> tuple[str, str]:
        a = getattr(self.sk, "activity", "") or ""
        parts = a.split(":")
        if not a:
            return "", "home" if self.r.now() > 1.0 else "look"
        return parts[0], parts[1] if len(parts) > 1 else parts[0]

    def frame(self, banner: str | None = None, ok: bool | None = None):
        self.ren.update_scene(self.r.d, self.cam)
        img = self.ren.render().copy()
        T = self.text
        T.box(img, 0, 0, W, 34)
        img = T.put(img, 12, 6, f"{self.title}   twin t {self.r.now():5.1f} s   {self.speed:g}x", 18)
        tool, st = self.stage()
        lab = f"{tool.upper()} : {st.upper()}" if tool else st.upper()
        T.box(img, 0, H - 56, 380, H)
        img = T.put(img, 14, H - 48, lab, 32, STAGE_RGB.get(st, (255, 255, 255)))
        if banner:
            T.box(img, 0, 40, W, 88, 0.65)
            img = T.put(img, 14, 48, banner[:110], 24, (120, 235, 120) if ok else (255, 110, 110))
        self.sink.write(img)

    def sync(self):
        t = self.r.now()
        while t >= self.next_t:
            self.frame()
            self.next_t += self.speed / FPS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("item")
    ap.add_argument("--out", default=None, help="mp4 path (default: <scene dir>/rehearsal_<item>.mp4)")
    ap.add_argument("--joints", default=None, help="pose json, A1 run log with start_joints, or 'latest'")
    ap.add_argument("--arms", default="right", help="right, left or both (as pick_place)")
    ap.add_argument("--torso", action="store_true", help="let the torso lean (as pick_place --torso)")
    ap.add_argument("--speed", type=float, default=2.0, help="video seconds = twin seconds / speed")
    args = ap.parse_args(argv)
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    from roplay.sim.rehearse import rehearse, summary
    from roplay.sim.tabletop import load

    scene = Path(args.scene)
    meas = load(scene)
    if not any(i.name == args.item for i in meas.items):
        raise SystemExit(f"{args.item} not in {scene}: {[i.name for i in meas.items]}")
    joints, src = start_joints(args.joints, scene)
    arms = ["left", "right"] if args.arms == "both" else [args.arms]
    out = Path(args.out) if args.out else scene.resolve().parent / f"rehearsal_{args.item}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[render] {scene} {args.item}, joints from {src}", flush=True)
    sink = Sink(out)
    film = Film(sink, args.item, args.speed, f"rehearsal  {args.item}  ({scene.parent.name})")
    t0 = time.time()
    reh = rehearse(meas, args.item, joints, torso=args.torso, arms=arms, viewer=film)
    line = summary(reh)
    for _ in range(int(2.5 * FPS)):  # hold the end with the verdict
        film.frame(f"{'PASS' if reh.get('ok') else 'FAIL'}: {reh.get('why')}", bool(reh.get("ok")))
    where = sink.close()
    print(f"[rehearse] {line}  ({time.time() - t0:.1f} s, {sink.n} frames)", flush=True)
    print(f"[render] {where}", flush=True)
    return 0 if reh.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
