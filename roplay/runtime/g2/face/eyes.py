#!/usr/bin/env python3
"""The G2's face: procedural eyes on the head screen, driven live by the voice loop.

Runs ON THE VOICE BOARD (Python 3.10, GTK 3 + cairo, both already installed; no numpy), in
place of the vendor's ``boot_video.service`` (``gst-mpp-player`` looping a 2670x1200 clip, which
kept ~0.9 of a core busy between Xorg and the player all day). Same look as the vendor face --
white pill eyes on black -- but every part is a parameter, so expressions blend into each
other and react to what is happening:

    idle        blinks every 2.5-6 s, small glances around
    listening   eyes open a little wider, cyan "ear" dots pulse with the customer's voice
    thinking    eyes glance up, three dots cycle under them
    speaking    eyes bob with the loudness of the robot's own voice
    emotions    happy (^ ^), smile, sorry/sad (drooping lids), surprised, confused, wink

Only the changed rectangles around each eye are redrawn (``queue_draw_area``), and nothing is
redrawn while the face is still, so a resting face costs ~nothing.

Control: UDP JSON datagrams on port 47800 (``roplay.runtime.g2.face.client.Face`` sends them
from the Thor). Any subset of keys per datagram:

    {"state": "idle" | "listening" | "thinking" | "speaking"}
    {"emotion": "neutral" | "happy" | "smile" | "sorry" | "surprised" | "confused", "hold": 4.0}
    {"rest": <emotion>}         the face between emotions (a persona's resting look; default neutral)
    {"level": 0.0-1.0}          voice loudness (customer while listening, robot while speaking)
    {"gaze": [x, y]}            -1..1, where to look (None = wander)
    {"wink": true}

Preview without a screen: ``python3 eyes.py --snapshot out.png --emotion happy --state listening``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import socket
import time

PORT = 47800
W0, H0 = 2670, 1200  # panel in landscape (DSI-1 is 1200x2670 rotated left)

# expression targets: multipliers / offsets on the neutral eye. tilt > 0 drops the outer lid corner
# (sad), < 0 the inner one (a scowl). bounce: a small hop (excited). Per emotion, also how it blinks
# and looks around (MANNER): tired blinks slowly and barely glances, flat stares.
EMOTIONS = {
    "neutral":   dict(w=1.0, h=1.0, lid=0.0, tilt=0.0, smile=0.0),
    "happy":     dict(w=1.0, h=1.0, lid=0.0, tilt=0.0, smile=1.0),
    "smile":     dict(w=0.8, h=1.0, lid=0.0, tilt=0.0, smile=1.0),
    "sorry":     dict(w=1.0, h=0.92, lid=0.34, tilt=0.38, smile=0.0),
    "surprised": dict(w=1.22, h=1.12, lid=0.0, tilt=0.0, smile=0.0),
    "confused":  dict(w=1.0, h=1.0, lid=0.0, tilt=0.0, smile=0.0, asym=1.0),
    "annoyed":   dict(w=1.06, h=0.9, lid=0.36, tilt=-0.32, smile=0.0),   # scowl: inner corners down
    "tired":     dict(w=1.0, h=0.86, lid=0.52, tilt=0.1, smile=0.0),     # heavy lids
    "excited":   dict(w=1.12, h=1.1, lid=0.0, tilt=0.0, smile=0.0, bounce=1.0),
    "flat":      dict(w=0.96, h=0.94, lid=0.24, tilt=0.0, smile=0.0),    # level half-lids, a cold stare
}
# (blink time x, time between blinks x, glance amount x) per emotion; missing = (1, 1, 1)
MANNER = {"tired": (2.6, 0.7, 0.3), "flat": (1.0, 1.8, 0.1), "excited": (0.8, 0.8, 1.4), "annoyed": (0.8, 1.2, 0.6)}
STATES = {"idle", "listening", "thinking", "speaking"}
IDLE_SEARCH_S = 25.0  # idle longer than this: wider, more frequent glances (looking for a customer)


class Face:
    """All the animation state; ``step(dt)`` advances it, ``draw(ctx)`` paints it."""

    TAU = 0.09  # s, smoothing toward targets

    def __init__(self, width: int = W0, height: int = H0):
        self.W, self.H = width, height
        s = height / H0
        self.base_w, self.base_h = 300 * s, 730 * s
        self.cx = (width / 2 - 530 * s, width / 2 + 530 * s)
        self.cy = height / 2
        self.state, self.emotion, self.emotion_until = "idle", "neutral", 0.0
        self.state_since = time.time()  # idle this long -> the eyes look around for someone
        self.pop, self.prev_level = 0.0, 0.0  # a loud syllable while speaking widens the eyes a touch
        self.rest = "neutral"  # what an emotion relaxes back to
        self.level, self.level_at = 0.0, 0.0
        self.gaze_target = None  # externally set gaze
        p = dict(EMOTIONS["neutral"], asym=0.0, bounce=0.0, gx=0.0, gy=0.0, open=1.0, ears=0.0, dots=0.0, bob=0.0)
        self.p, self.t = dict(p), dict(p)  # current, target
        self.t_blink, self.blink = time.time() + 2.0, None
        self.t_glance, self.glance = time.time() + 1.5, (0.0, 0.0)
        self.wink_t = None
        self.clock = 0.0

    # -- control ---------------------------------------------------------------------------
    def apply(self, msg: dict) -> None:
        now = time.time()
        if msg.get("state") in STATES:
            if msg["state"] != self.state:
                self.state_since = now
            self.state = msg["state"]
        if msg.get("rest") in EMOTIONS:
            if self.emotion == self.rest:
                self.emotion = msg["rest"]
            self.rest = msg["rest"]
        if msg.get("emotion") in EMOTIONS:
            if msg["emotion"] != self.emotion and self.blink is None:
                self.blink = now  # a blink hides the change of expression, as a face does
            self.emotion = msg["emotion"]
            self.emotion_until = now + float(msg.get("hold", 4.0))
        if "level" in msg:
            lv = max(0.0, min(1.0, float(msg["level"])))
            if self.state == "speaking" and lv - self.prev_level > 0.25:  # a syllable's onset
                self.pop = min(1.0, self.pop + (lv - self.prev_level) * 1.5)
            self.prev_level = lv
            self.level, self.level_at = lv, now
        if "gaze" in msg:
            g = msg["gaze"]
            self.gaze_target = None if g is None else (max(-1, min(1, g[0])), max(-1, min(1, g[1])))
        if msg.get("wink"):
            self.wink_t = now

    # -- animation -------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        now = time.time()
        self.clock += dt
        if now - self.level_at > 0.4:  # level stream stopped: decay
            self.level *= math.exp(-dt / 0.15)
        emo = self.emotion
        if emo != self.rest and now > self.emotion_until and self.state != "speaking":
            emo = self.emotion = self.rest
        t = dict(EMOTIONS["neutral"], asym=0.0, bounce=0.0)
        t.update(EMOTIONS[emo])
        slow, gap, look = MANNER.get(emo, (1.0, 1.0, 1.0))
        # state layer
        t["ears"] = 1.0 if self.state == "listening" else 0.0
        t["dots"] = 1.0 if self.state == "thinking" else 0.0
        if self.state == "listening":
            t["w"] *= 1.05
            t["h"] *= 1.05
        # gaze: explicit, else thinking looks up, else idle glances
        bored = self.state == "idle" and now - self.state_since > IDLE_SEARCH_S  # nobody for a while: look around
        if now > self.t_glance:
            far = 1.7 if bored else 1.0
            self.glance = (random.uniform(-1, 1) * 0.35 * look * far, random.uniform(-1, 1) * 0.2 * look * far) \
                if random.random() < (0.85 if bored else 0.7) else (0.0, 0.0)
            self.t_glance = now + random.uniform(1.5, 4.0) * (0.6 if bored else 1.0)
        self.pop *= math.exp(-dt / 0.18)
        t["w"] *= 1 + 0.05 * self.pop
        t["h"] *= 1 + 0.07 * self.pop
        if self.gaze_target is not None:
            gx, gy = self.gaze_target
        elif self.state == "thinking":
            gx, gy = 0.45, -0.55
        elif self.state in ("listening", "speaking"):
            gx, gy = self.glance[0] * 0.3, self.glance[1] * 0.3
        else:
            gx, gy = self.glance
        t["gx"], t["gy"] = gx * 140 * self.H / H0, gy * 120 * self.H / H0
        t["bob"] = self.level if self.state == "speaking" else 0.0
        t["open"] = 1.0
        a = 1 - math.exp(-dt / self.TAU)
        for k, v in t.items():
            tau_fast = k in ("bob",)
            self.p[k] += (v - self.p[k]) * ((1 - math.exp(-dt / 0.05)) if tau_fast else a)
        # blink (not smoothed: a blink is a fast close then open)
        if self.blink is None and now > self.t_blink and self.p["smile"] < 0.5:
            self.blink = now
        if self.blink is not None:
            u = now - self.blink
            c, o = 0.06 * slow, 0.10 * slow  # close, open
            if u < c:
                self.p["open"] = 1 - u / c
            elif u < c + o:
                self.p["open"] = (u - c) / o
            else:
                self.p["open"], self.blink = 1.0, None
                self.t_blink = now + random.uniform(2.5, 6.0) * gap * (0.5 if self.state == "listening" else 1)
                if random.random() < 0.15:  # sometimes a double blink
                    self.t_blink = now + 0.25

    # -- geometry --------------------------------------------------------------------------
    def eye_box(self, i: int, margin: float = 40):
        """Screen rectangle (x, y, w, h) that contains eye ``i`` and its decorations."""
        p = self.p
        w = self.base_w * max(p["w"], 1.0) * 1.9  # the happy arch is ~1.7 eye-widths wide
        h = self.base_h * max(p["h"], 1.0) * 1.15
        cx, cy = self.cx[i] + p["gx"], self.cy + p["gy"]
        x0 = cx - w / 2 - margin - (220 if i == 0 else 0) * self.H / H0  # ears sit outside
        x1 = cx + w / 2 + margin + (220 if i == 1 else 0) * self.H / H0
        y0, y1 = cy - h / 2 - margin, cy + h / 2 + margin + (260 if True else 0) * self.H / H0  # dots below
        return int(x0), int(y0), int(x1 - x0) + 1, int(y1 - y0) + 1

    def draw(self, ctx) -> None:
        ctx.set_source_rgb(0.04, 0.04, 0.04)
        ctx.paint()
        p, s = self.p, self.H / H0
        for i in (0, 1):
            self._eye(ctx, i)
        if p["ears"] > 0.02:  # cyan listening dots beside each eye, pulsing with the voice
            lv = min(1.0, self.level * 1.6)
            ctx.set_source_rgba(0.1, 1.0, 0.85, p["ears"])
            for i, side in ((0, -1), (1, 1)):
                cx = self.cx[i] + p["gx"] + side * (self.base_w / 2 + 120 * s)
                for j, off in enumerate((0, 50)):
                    hh = (80 + 120 * lv * (1.0 if j == 0 else 0.7)) * s
                    _pill(ctx, cx + side * off * s - 14 * s, self.cy + p["gy"] - hh / 2, 28 * s, hh)
            ctx.fill()
        if p["dots"] > 0.02:  # thinking: three dots, the bright one cycling
            for k in range(3):
                phase = (self.clock * 2.2 - k) % 3
                b = 0.25 + 0.75 * max(0.0, 1 - abs(phase - 0.5))
                ctx.set_source_rgba(1, 1, 1, p["dots"] * b)
                ctx.arc(self.W / 2 + (k - 1) * 70 * s, self.cy + self.base_h / 2 + 150 * s, 18 * s, 0, 2 * math.pi)
                ctx.fill()

    def _eye(self, ctx, i: int) -> None:
        p, s = self.p, self.H / H0
        asym = p["asym"] * (1 if i == 1 else -1)  # confused: one eye smaller, lid on the other
        w = self.base_w * p["w"]
        h = self.base_h * p["h"] * (1 + 0.06 * p["bob"]) * (1 - 0.2 * max(0.0, asym) + 0.06 * max(0.0, -asym))
        open_ = p["open"]
        if self.wink_t is not None and i == 1:
            u = time.time() - self.wink_t
            open_ = min(open_, 0.0 if u < 0.35 else min(1.0, (u - 0.35) / 0.12))
            if u > 0.5:
                self.wink_t = None
        cx = self.cx[i] + p["gx"]
        cy = self.cy + p["gy"] - 14 * s * p["bob"] - 22 * s * p["bounce"] * abs(math.sin(self.clock * 6.0))
        hv = max(w * 0.9, h * open_)  # a closed eye is a short pill, not a line
        if open_ < 0.999:
            hv = max(36 * s, h * open_)
        x0, y0 = cx - w / 2, cy - hv / 2
        sm = max(0.0, min(1.0, p["smile"]))
        ctx.save()
        if sm < 0.99:  # the pill, fading out as the happy arch fades in
            ctx.push_group()
            ctx.set_source_rgb(0.98, 0.98, 0.98)
            _pill(ctx, x0, y0, w, hv * (1 - 0.35 * sm))
            ctx.fill()
            # upper lid: a dark band from the top; tilt > 0 drops the OUTER corner (sorry/sad)
            lid = p["lid"] + 0.3 * max(0.0, asym)
            if lid > 0.01:
                outer = -1 if i == 0 else 1
                dy = math.tan(p["tilt"]) * w / 2
                ytop = y0 + hv * lid
                ctx.set_source_rgb(0.04, 0.04, 0.04)
                ctx.move_to(cx + outer * (w / 2 + 60 * s), ytop + dy)
                ctx.line_to(cx - outer * (w / 2 + 60 * s), ytop - dy)
                ctx.line_to(cx - outer * (w / 2 + 60 * s), y0 - 400 * s)
                ctx.line_to(cx + outer * (w / 2 + 60 * s), y0 - 400 * s)
                ctx.close_path()
                ctx.fill()
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(1 - sm)
        if sm > 0.01:  # happy: a thick arch with round ends (^ ^), same family as the vendor face
            r = w * 0.62
            ctx.set_source_rgba(0.98, 0.98, 0.98, sm)
            ctx.set_line_width(w * 0.42)
            ctx.set_line_cap(1)  # cairo.LINE_CAP_ROUND
            ctx.new_path()
            ctx.arc(cx, cy + r * 0.35, r, math.pi * 1.0, math.pi * 2.0)
            ctx.stroke()
        ctx.restore()


def _pill(ctx, x, y, w, h) -> None:
    r = min(w, h) / 2
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def snapshot(path: str, emotion: str, state: str, level: float, scale: float = 0.25) -> None:
    import cairo

    f = Face()
    f.apply({"state": state, "emotion": emotion, "hold": 99, "level": level})
    f.t_blink = f.t_glance = time.time() + 99
    for _ in range(60):
        f.step(1 / 30)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, int(W0 * scale), int(H0 * scale))
    ctx = cairo.Context(surf)
    ctx.scale(scale, scale)
    f.draw(ctx)
    surf.write_to_png(path)


def run(fps: float = 30.0) -> None:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk

    # the voice board runs X with no window manager (xfwm4 is stubbed out), so fullscreen()
    # does nothing: an override-redirect (POPUP) window sized to the screen at 0,0 instead
    scr = Gdk.Screen.get_default()
    win = Gtk.Window(type=Gtk.WindowType.POPUP, title="roplay-face")
    win.set_decorated(False)
    win.set_default_size(scr.get_width(), scr.get_height())
    win.move(0, 0)
    area = Gtk.DrawingArea()
    win.add(area)
    win.connect("destroy", Gtk.main_quit)
    face = Face()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", PORT))
    sock.setblocking(False)
    last = {"t": time.monotonic(), "boxes": None, "size": None}

    def on_draw(widget, ctx):
        a = widget.get_allocation()
        if (a.width, a.height) != last["size"]:  # window got its real size: re-layout
            last["size"] = (a.width, a.height)
            face.W, face.H = a.width, a.height
            nf = Face(a.width, a.height)
            face.base_w, face.base_h, face.cx, face.cy = nf.base_w, nf.base_h, nf.cx, nf.cy
        face.draw(ctx)
        return False

    def on_udp(*_):
        while True:
            try:
                data = sock.recv(4096)
            except BlockingIOError:
                break
            try:
                face.apply(json.loads(data))
            except Exception:  # noqa: BLE001 -- a bad datagram must not kill the face
                pass
        return True

    snap = {"v": None}

    def tick():
        now = time.monotonic()
        dt, last["t"] = min(0.1, now - last["t"]), now
        face.step(dt)
        v = tuple(round(x, 2) for x in face.p.values()) + (face.wink_t is not None, round(face.clock * 2.2, 1) if face.p["dots"] > 0.02 else 0)
        if v == snap["v"]:
            return True  # nothing moved: draw nothing
        snap["v"] = v
        boxes = [face.eye_box(0), face.eye_box(1)]
        for b in boxes + (last["boxes"] or []):
            area.queue_draw_area(*b)
        if face.p["dots"] > 0.02 or snap.get("dots"):
            s = face.H / H0
            area.queue_draw_area(int(face.W / 2 - 120 * s), int(face.cy + face.base_h / 2 + 100 * s), int(240 * s), int(100 * s))
        snap["dots"] = face.p["dots"] > 0.02
        last["boxes"] = boxes
        return True

    area.connect("draw", on_draw)
    GLib.io_add_watch(sock.fileno(), GLib.IO_IN, on_udp)
    GLib.timeout_add(int(1000 / fps), tick)
    win.show_all()
    blank = Gdk.Cursor.new_for_display(Gdk.Display.get_default(), Gdk.CursorType.BLANK_CURSOR)
    win.get_window().set_cursor(blank)
    Gtk.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot")
    ap.add_argument("--emotion", default="neutral")
    ap.add_argument("--state", default="idle")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    if a.snapshot:
        snapshot(a.snapshot, a.emotion, a.state, a.level)
    else:
        run(a.fps)
