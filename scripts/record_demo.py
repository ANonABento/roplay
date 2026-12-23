"""Record the demo scene in the twin as an mp4 with captions (one per persona).

    .venv/bin/python scripts/record_demo.py --persona hothead --out out/demo_hothead.mp4
    .venv/bin/python scripts/record_demo.py --all --out out/        # all three

A chase camera follows the robot; captions show the customer's lines, what the robot says, what
it's doing, and the reflex hold. Decisions are the scripted ones (roplay.orchestrator.demo_script)
until the bake-off picks the model. Needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.orchestrator.decider import ScriptedDecider
from roplay.orchestrator.demo_script import CUSTOMER, plan
from roplay.orchestrator.session import twin_session

W, H = 960, 540
FPS = 30
SPEED = 3.0  # video seconds = sim seconds / SPEED
CAPTION_S = 5.0  # sim seconds a line stays up


def _font(size):
    for f in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Recorder:
    """Passed as SimRobot.viewer: sync() is called after every physics chunk; renders a frame
    whenever 1/FPS * SPEED sim seconds have passed and pipes it to ffmpeg."""

    def __init__(self, session, persona: str, out: Path):
        self.s, self.r, self.persona = session, session.robot, persona
        self.m = self.r.m
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, W)
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, H)
        # see-through walls in the picture only (physics doesn't use colours)
        for i in range(self.m.ngeom):
            if self.m.geom(i).name.startswith("wall_"):
                self.m.geom_rgba[i, 3] = 0.12
        self.ren = mujoco.Renderer(self.m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = 2.3, -42.0
        self.opt = mujoco.MjvOption()
        self.dt = SPEED / FPS
        self.next_t = 0.0
        self.look = None
        self.az = None
        self.f_big, self.f_small = _font(26), _font(18)
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27",
             "-preset", "medium", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        self.frames = 0

    def sync(self):
        t = self.r.now()
        while t >= self.next_t:
            self._frame(t)
            self.next_t += self.dt

    def _frame(self, t):
        d = self.r.d
        x, y, yaw = self.r.base_pose()
        target = np.array([x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw), 0.75])
        az = math.degrees(yaw) + 155.0  # behind the robot, a little to its right
        # smooth the chase camera
        self.look = target if self.look is None else 0.9 * self.look + 0.1 * target
        if self.az is None:
            self.az = az
        da = (az - self.az + 180) % 360 - 180
        self.az += 0.08 * da
        self.cam.lookat[:] = self.look
        self.cam.azimuth = self.az
        self.ren.update_scene(d, self.cam, self.opt)
        img = Image.fromarray(self.ren.render())
        self._captions(img, t)
        self.ff.stdin.write(img.tobytes())
        self.frames += 1

    def _captions(self, img, t):
        dr = ImageDraw.Draw(img, "RGBA")
        sk = self.s.skills
        dr.rectangle([0, 0, W, 36], fill=(0, 0, 0, 150))
        dr.text((12, 6), f"{self.persona.capitalize()}   ·   twin, sim time {t:5.1f} s   ·   {SPEED:.0f}x",
                font=self.f_small, fill=(255, 255, 255, 255))
        act = sk.activity or "-"
        dr.text((W - 12, 6), f"doing: {act.split(':')[0]} {':'.join(act.split(':')[1:2])}", font=self.f_small,
                fill=(255, 220, 120, 255), anchor="ra")
        lines = []
        for ln in self.s.customer.ears.lines:
            if ln.onset <= t < ln.onset + CAPTION_S:
                lines.append(("Customer", ln.text, (130, 200, 255, 255)))
        for e in self.r.entries("say"):
            if e.t <= t < e.t + CAPTION_S:
                lines.append(("Robot", e.data.get("text", ""), (255, 255, 255, 255)))
        for e in self.r.entries("hold"):
            if e.t <= t < e.t + 2.5:
                held = [h for h in self.s.reflex.held if abs(h[1] - e.t) < 1e-6]
                lat = f" {held[0][1] - held[0][0].onset:.2f} s after the customer started" if held else ""
                lines.append(("HOLD", f"arm frozen{lat}", (255, 90, 90, 255)))
        for e in self.r.entries("act"):
            if e.t <= t < e.t + 2.5:
                lines.append(("clip", e.data.get("clip", ""), (200, 160, 255, 255)))
        if lines:
            h = 14 + 34 * len(lines)
            dr.rectangle([0, H - h, W, H], fill=(0, 0, 0, 160))
            for i, (who, text, col) in enumerate(lines):
                dr.text((16, H - h + 8 + 34 * i), f"{who}: {text}", font=self.f_big, fill=col)

    def close(self):
        self.ff.stdin.close()
        self.ff.wait()


def record(persona: str, out: Path, seed: int = 0) -> dict:
    s = twin_session(seed, persona, CUSTOMER, ScriptedDecider(plan(persona)))
    rec = Recorder(s, persona, out)
    s.robot.viewer = rec
    s.run()
    for _ in range(int(2.0 * FPS)):  # hold the last frame a moment
        rec._frame(s.robot.now())
    rec.close()
    calls = [(st.decision.tool, st.receipt.status, st.receipt.say) for t in s.turns for st in t.steps if st.receipt]
    return {"persona": persona, "sim_s": round(s.robot.now(), 1), "frames": rec.frames,
            "hold_latency_s": [round(x, 3) for x in s.hold_latencies()], "calls": calls}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default="hothead")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="out/demo.mp4")
    a = ap.parse_args()
    out = Path(a.out)
    for p in (["hothead", "rookie", "burnout"] if a.all else [a.persona]):
        path = out / f"demo_{p}.mp4" if a.all or out.is_dir() else out
        path.parent.mkdir(parents=True, exist_ok=True)
        info = record(p, path)
        print(path, info["sim_s"], "s sim,", info["frames"], "frames, hold", info["hold_latency_s"])
        for c in info["calls"]:
            print("  ", c[0], c[1], "-", c[2][:100])
