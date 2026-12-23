"""The console's side of feed.py: start it while pages are open, tell it what they want, pass its
bytes on. Frames and joint states are forwarded as they arrive (no parsing, no copies beyond the
socket's); only the small status messages are read. A client whose socket already holds more than
MAX_QUEUED bytes skips frames until it drains, so a slow link shows the latest frame, never a backlog.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import struct
import sys
import time
from typing import Any, Callable, Dict, Optional, Set

from roplay.runtime.g2.console.outbox import Outbox
from roplay.runtime.g2.swallowed import swallowed

log = logging.getLogger("roplay.console")
HERE = os.path.dirname(os.path.abspath(__file__))
MSG_HDR = struct.Struct("<IB")
CAMS = ("head", "left", "right", "depth", "stereo_l", "stereo_r", "lidar_f", "lidar_b")  # feed.py's numbers
COLOR = ("head", "left", "right", "stereo_l", "stereo_r")
MAX_QUEUED = 1 << 20
# A page that acks what it received ({"ack": bytes}, lib/feed.ts since r3) gets a camera frame only while fewer than this
# many bytes are unacked: ~0.1 s of a 20 Mbit link. The socket's own buffer (MAX_QUEUED) can't see a slow link through the
# ssh tunnel (sshd takes ~2 MB into its channel window first), and the gate / refusal messages share that tunnel: with
# acks a frame never queues more than this ahead of them. At a 50 ms round trip it still passes ~5 MB/s (Live needs ~1.6).
MAX_INFLIGHT = 256 << 10
LIDAR_F32, LIDAR_MM16 = 2, 4  # a LiDAR frame's enc: xyz float32 (feed.py), or int16 mm (made here for a page that asks)
MM_MAX = 32767  # int16: a point farther than 32.767 m on any axis is sent as 0 0 0 (no point; the obstacles are near)
ZDEPTH_LEVEL = int(os.environ.get("ROPLAY_V3_DEPTH_ZLEVEL", "1"))  # console v3: depth frames as RZ16 (v3enc.py)
FRAME_HDR = struct.Struct("<BQQHHB")
LINGER_S = 15.0  # the feed stays this long after the last page closes (a reload doesn't restart it)
BACKOFF = (2.0, 5.0, 15.0, 30.0)
# feed.py needs the vendor GDK, which the console's venv doesn't load: a shell with env.sh
FEED_CMD = os.environ.get("ROPLAY_FEED_CMD") or \
    f"source ~/app/env.sh ~/app >/dev/null 2>&1; exec python3 -u {os.path.join(HERE, 'feed.py')}"


class Client:
    """One /feed WebSocket and what its page can see right now."""

    def __init__(self, ws):
        self.ws = ws
        self.want: Dict[str, Any] = {}
        self.sent = self.skipped = 0
        self.out = Outbox(ws)  # its sends: never hold the feed's reader (and so every other page) on this link
        self.bytes_out = 0  # camera bytes queued to this page
        self.acked: Optional[int] = None  # camera bytes the page says it received (None: a page that doesn't ack)

    def backlogged(self) -> bool:
        """Skip the next frame: the socket holds too much, or (a page that acks) too much is in flight."""
        return self.queued() > MAX_QUEUED or (self.acked is not None and self.bytes_out - self.acked > MAX_INFLIGHT)

    def ack(self, n: Any) -> None:
        """{"ack": bytes}: the page's running count of camera bytes received on this socket."""
        try:
            self.acked = max(self.acked or 0, int(n))
        except (TypeError, ValueError):
            pass

    def queued(self) -> int:
        try:
            return self.ws._writer.transport.get_write_buffer_size()  # aiohttp keeps the transport here
        except Exception:  # noqa: BLE001
            return 0


class FeedLink:
    def __init__(self, cmd: str = FEED_CMD, cwd: Optional[str] = None):
        self.cmd, self.cwd = cmd, cwd
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.clients: Set[Client] = set()
        self.pages = 0  # /ws pages: the feed runs while any page is open (status needs it)
        self.state = "off"  # off / starting / running / down
        self.why = ""
        self.names: Optional[str] = None  # last names message (text), for new clients
        self.health: Dict[str, Any] = {}
        self.power: Dict[str, Any] = {}
        self.last_msg = 0.0
        self.sent_want: Optional[str] = None
        self.fails = 0
        self.stop_at: Optional[float] = None
        self.task: Optional[asyncio.Task] = None
        self.cpu_prev: Optional[tuple] = None
        self.frames = {k: 0 for k in CAMS}
        self.bytes = 0
        # console v3's compressed depth (made only while a page asks for it): frames, bytes in / out, seconds spent
        self.z = {"frames": 0, "in": 0, "out": 0, "s": 0.0}
        self.pid: Optional[int] = None
        # called with each health message as it arrives (the console's FaultWatch: pushed, never polled)
        self.on_health: Optional[Callable[[Dict[str, Any]], None]] = None

    # ------------------------------------------------ lifecycle
    def wanted(self) -> bool:
        return self.pages > 0 or bool(self.clients)

    async def tick(self) -> None:
        """Once a second (the console's health loop): start / linger / stop / restart."""
        now = time.time()
        if self.wanted():
            self.stop_at = None
            if self.proc is None and (self.task is None or self.task.done()):
                wait = BACKOFF[min(self.fails, len(BACKOFF)) - 1] if self.fails else 0.0
                if now - self.last_msg >= wait or self.state in ("off", "starting"):
                    self.task = asyncio.create_task(self.run())
        elif self.proc is not None:
            if self.stop_at is None:
                self.stop_at = now + LINGER_S
            elif now >= self.stop_at:
                await self.stop("no page open")

    async def run(self) -> None:
        self.state, self.why = "starting", ""
        err = asyncio.subprocess.DEVNULL
        if self.cwd:  # its stderr (and the GDK's chatter) -> feed.err, restarted when it grows past 5 MB
            path = os.path.join(self.cwd, "feed.err")
            try:
                err = open(path, "wb" if os.path.exists(path) and os.path.getsize(path) > 5 << 20 else "ab")
            except OSError as swx:
                swallowed("feed: open feed.err for its stderr", swx, logger="roplay.console")
        try:
            self.proc = await asyncio.create_subprocess_exec(
                "bash", "-c", self.cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=err, cwd=self.cwd, limit=1 << 21)
        except Exception as e:  # noqa: BLE001
            self.state, self.why, self.proc = "down", f"could not start: {e!r}"[:200], None
            self.fails += 1
            self.last_msg = time.time()
            return
        finally:
            if err is not asyncio.subprocess.DEVNULL:
                err.close()  # the child has its own copy
        self.sent_want, self.cpu_prev = None, None
        await self.push_want()
        try:
            await self.read(self.proc.stdout)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("feed read: %r", e)
        proc, self.proc = self.proc, None
        if proc and proc.returncode is None:
            proc.kill()
        if proc:
            await proc.wait()
        if self.state == "restart":  # asked for a fresh process (to shed GDK objects): at once, no failure
            self.state = "starting"
        elif self.state != "off":  # not stopped by us
            self.fails += 1
            self.state = "down"
            self.why = self.why or f"feed exited (rc {proc.returncode if proc else '?'})"
            log.warning("robot feed down: %s", self.why)
        self.last_msg = time.time()

    async def stop(self, why: str = "") -> None:
        self.state, self.why = "off", why
        p = self.proc
        if p and p.returncode is None:
            try:
                p.stdin.close()  # the feed exits on EOF
                await asyncio.wait_for(p.wait(), 2.0)
            except Exception:  # noqa: BLE001
                p.kill()
        if self.task:
            try:
                await asyncio.wait_for(self.task, 3.0)
            except Exception:  # noqa: BLE001
                self.task.cancel()

    # ------------------------------------------------ data
    async def read(self, r: asyncio.StreamReader) -> None:
        while True:
            n, kind = MSG_HDR.unpack(await r.readexactly(MSG_HDR.size))
            if not 1 <= n <= 8 << 20 or kind not in (1, 2, 3):  # stray output in the stream: restart it
                self.why = f"garbled feed stream (len {n}, kind {kind})"
                return
            body = await r.readexactly(n - 1)
            self.last_msg = time.time()
            if kind == 3:
                self.bytes += len(body)
                cam = CAMS[body[0]] if body[0] < len(CAMS) else None
                self.frames[cam] = self.frames.get(cam, 0) + 1
                zbody = None  # the compressed copy: made once per frame, only when a client wants it
                mmbody = None  # the LiDAR as int16 mm: made once per frame, only when a client asks
                for c in list(self.clients):
                    if cam not in c.want.get("cams_on", ()):
                        continue
                    if c.backlogged():
                        c.skipped += 1
                        continue
                    if c.want.get("mm16") and len(body) > FRAME_HDR.size and body[FRAME_HDR.size - 1] == LIDAR_F32:
                        if mmbody is None:
                            mmbody = lidar_mm16(body)
                        await self._send(c, mmbody)
                        continue
                    if cam == "depth" and c.want.get("z") and len(body) > FRAME_HDR.size and body[FRAME_HDR.size - 1] == 1:
                        if zbody is None:
                            zbody = await asyncio.get_running_loop().run_in_executor(None, self.zdepth, body)
                        await self._send(c, zbody)
                        continue
                    await self._send(c, body)
            elif kind == 1:
                text = body.decode()
                for c in list(self.clients):
                    if c.want.get("hz"):
                        await self._send(c, text)
            else:
                try:
                    m = json.loads(body)
                except ValueError:
                    continue
                t = m.get("t")
                if t == "names":
                    self.names = body.decode()
                    for c in list(self.clients):
                        await self._send(c, self.names)
                elif t == "health":
                    self.health = {**m, "at": time.time()}
                    if self.on_health is not None:
                        try:
                            self.on_health(self.health)
                        except Exception as e:  # noqa: BLE001  (the frames must go on)
                            log.warning("feed health handler: %r", e)
                elif t == "power":
                    self.power = {**m, "at": time.time()}
                elif t == "odom":
                    text = body.decode()
                    for c in list(self.clients):
                        if c.want.get("odom"):
                            await self._send(c, text)
                elif t == "status":
                    if m.get("msg") == "ready":
                        self.state, self.why, self.fails = "running", "", 0
                        self.pid = m.get("pid")
                    elif m.get("msg") == "restart":
                        self.state, self.why = "restart", m.get("why", "")
                    elif m.get("msg") == "failed":
                        self.why = m.get("err", "failed")

    def zdepth(self, body: bytes) -> bytes:
        """A Z16 depth frame -> the same frame header with enc 3 and an RZ16 container (v3enc.py). In a worker
        thread (zlib lets go of the GIL): the console's loop and the feed process never wait on it."""
        import numpy as np

        from roplay.runtime.g2.console.v3enc import rz16

        t0 = time.perf_counter()
        cam, ts, rd, w, h, _ = FRAME_HDR.unpack_from(body)
        d = np.frombuffer(body, "<u2", count=w * h, offset=FRAME_HDR.size).reshape(h, w)
        out = FRAME_HDR.pack(cam, ts, rd, w, h, 3) + rz16(d, ZDEPTH_LEVEL)
        z = self.z
        z["frames"] += 1
        z["in"] += len(body)
        z["out"] += len(out)
        z["s"] += time.perf_counter() - t0
        return out

    async def _send(self, c: Client, data) -> None:
        """At most outbox.SEND_WAIT_S here (12-11: one frozen /feed page held the feed's reader, so every page's
        frames, on its socket's drain). Camera frames (bytes) are skipped while the page catches up; text waits
        in order. A page that fails or falls MAX_BACKLOG behind is dropped."""
        if c.out.drop_cb is None:
            c.out.drop_cb = lambda why, c=c: self._drop(c, why)
        if await c.out.send(data, droppable=not isinstance(data, str)):
            c.sent += 1
            if not isinstance(data, str):
                c.bytes_out += len(data)
        elif not c.out.dropped:
            c.skipped += isinstance(data, (bytes, bytearray))

    def _drop(self, c: Client, why: str) -> None:
        self.clients.discard(c)
        log.warning("feed page dropped: %s", why)
        try:
            t = asyncio.ensure_future(asyncio.wait_for(c.ws.close(), 2.0))
            t.add_done_callback(lambda f: f.cancelled() or f.exception())
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------ wants
    def merged(self) -> Dict[str, Any]:
        hz, cams, depth, odom, lidar, stride = 0.0, {}, 0.0, False, 0.0, 16
        for c in self.clients:
            w = c.want
            hz = max(hz, float(w.get("hz") or 0))
            for k, v in (w.get("cams") or {}).items():
                if k in COLOR:
                    cams[k] = max(cams.get(k, 0.0), float(v or 0))
            depth = max(depth, float(w.get("depth") or 0))
            odom = odom or bool(w.get("odom"))
            li = w.get("lidar") or {}
            if float(li.get("hz") or 0) > 0:
                lidar, stride = max(lidar, float(li["hz"])), min(stride, int(li.get("stride") or 2))
        out = {"hz": min(hz, 50.0) or 2.0, "cams": cams, "depth": min(depth, 15.0), "odom": odom}
        if lidar > 0:
            out["lidar"] = {"hz": min(lidar, 10.0), "stride": max(stride, 1)}
        return out

    async def set_want(self, c: Client, w: Dict[str, Any]) -> None:
        cams = {k: float(v or 0) for k, v in (w.get("cams") or {}).items() if k in COLOR}
        li = w.get("lidar") if isinstance(w.get("lidar"), dict) else {}
        mm16 = bool(li.get("mm16"))
        try:
            li = {"hz": float(li.get("hz") or 0), "stride": int(li.get("stride") or 2)}
        except (TypeError, ValueError):
            li = {"hz": 0.0, "stride": 2}
        c.want = {"hz": float(w.get("hz") or 0), "cams": cams, "depth": float(w.get("depth") or 0),
                  "odom": bool(w.get("odom")), "lidar": li, "z": bool(w.get("zdepth")), "mm16": mm16,
                  "cams_on": {k for k, v in cams.items() if v > 0} | ({"depth"} if float(w.get("depth") or 0) > 0 else set())
                  | ({"lidar_f", "lidar_b"} if li["hz"] > 0 else set())}
        await self.push_want()

    async def push_want(self) -> None:
        s = json.dumps(self.merged(), sort_keys=True)
        if self.proc is None or self.proc.stdin is None or s == self.sent_want:
            return
        try:
            self.proc.stdin.write(s.encode() + b"\n")
            await self.proc.stdin.drain()
            self.sent_want = s
        except Exception as swx:  # noqa: BLE001
            swallowed("feed: send the wants to the feed process", swx, logger="roplay.console")

    # ------------------------------------------------ status
    def cpu(self) -> Optional[float]:
        """The feed's CPU, % of one core, since the last call (Linux /proc; None elsewhere)."""
        pid = self.pid
        if not pid or self.state != "running":
            return None
        try:
            f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            ticks = int(f[11]) + int(f[12])
        except (OSError, IndexError, ValueError):
            return None
        now, prev = (time.time(), ticks), self.cpu_prev
        self.cpu_prev = now
        if not prev or now[0] <= prev[0]:
            return None
        return round(100.0 * (ticks - prev[1]) / os.sysconf("SC_CLK_TCK") / (now[0] - prev[0]), 1)

    def summary(self) -> Dict[str, Any]:
        now = time.time()
        return {"feed": self.state, "why": self.why, "cpu": self.cpu(), "want": json.loads(self.sent_want or "{}"),
                "health": self.health if now - self.health.get("at", 0) < 3 else None,
                "power": self.power if now - self.power.get("at", 0) < 10 else None,
                "clients": len(self.clients), "frames": dict(self.frames), "mb": round(self.bytes / 1e6, 1),
                **({"zdepth": {"frames": self.z["frames"], "ratio": round(self.z["in"] / max(1, self.z["out"]), 2),
                               "ms": round(1e3 * self.z["s"] / self.z["frames"], 2)}} if self.z["frames"] else {})}


def lidar_mm16(body: bytes) -> bytes:
    """A LiDAR frame (enc 2: n points' xyz float32 m) -> the same header with enc 4 and xyz as int16 LE mm: half the bytes.
    A point out of int16 range or not finite -> 0 0 0 (no point, as the page reads it). ~10k points: ~0.1 ms here."""
    import numpy as np

    cam, ts, rd, n, stride, _ = FRAME_HDR.unpack_from(body)
    n = min(n, (len(body) - FRAME_HDR.size) // 12)
    xyz = np.frombuffer(body, "<f4", count=n * 3, offset=FRAME_HDR.size).reshape(n, 3)
    mm = np.rint(xyz * np.float32(1000.0))
    with np.errstate(invalid="ignore"):
        mm[~(np.abs(mm) <= MM_MAX).all(axis=1)] = 0  # (NaN compares False: dropped with the far ones)
    return FRAME_HDR.pack(cam, ts, rd, n, stride, LIDAR_MM16) + mm.astype("<i2").tobytes()


def fake_cmd() -> str:
    """The feed in --fake mode with this interpreter (tests, the Mac). $ROPLAY_FAKE_SNAP: the snapshot (or a saved
    eyes look's <stamp>_look folder) its joints, frames and depth come from (fake_live --v3 sets one up)."""
    snap = os.environ.get("ROPLAY_FAKE_SNAP")
    return f"exec {sys.executable} -u {os.path.join(HERE, 'feed.py')} --fake" + (f" --snap {shlex.quote(snap)}" if snap else "")
