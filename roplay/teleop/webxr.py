"""The headset source: a WebXR page in the headset's own browser streams controller poses over a WebSocket.

Works in the Meta Quest Browser and the Pico Browser (both implement WebXR with the `xr-standard` gamepad
layout); nothing is installed on the headset. The server (aiohttp, one port) serves the page
(roplay/teleop/static/) and the socket `/ws`. WebXR only runs in a secure context: serve https with a
certificate (scripts/teleop/make_cert.sh; the browser asks once to accept it), or plain http to `localhost`
reached through `adb reverse` (docs/teleop_headset_run_sheet.md has both).

This is the ONLY module that knows the device: WebXR's frame, its button numbering, which button means what.

    WebXR reference space ("local-floor"): x right, y up, z toward the viewer (right-handed), metres
    operator frame (pose.py):              x forward, y left, z up
    =>  x_op = -z_xr,  y_op = -x_xr,  z_op = y_xr   (a proper rotation: applied to positions and to the
        quaternion's vector part alike)

    xr-standard buttons: 0 trigger, 1 squeeze (grip), 3 thumbstick, 4 A / X, 5 B / Y
    clutch       the driving hand's squeeze, held (hysteresis CLUTCH_ON / CLUTCH_OFF)
    trigger      the trigger's analogue value
    signals      right A: start    right B: stop    left X: ok    left Y: not ok    left thumbstick click: next layout

Messages (JSON text) from the page, one per XR frame:
    {"type": "pose", "seq": n, "head": [x, y, z, qx, qy, qz, qw],
     "controllers": {"right": {"pose": [7 numbers], "buttons": [[pressed 0/1, value], ...]}, "left": {...}},
     "rtt_ms": the page's last measured round trip}
    {"type": "ping", "t": the page's clock}            -> echoed back as {"type": "pong", "t": ...}
To the page: {"type": "status", ...} (the session's state) and binary messages (a JPEG of the scene).

    src = WebXRSource(port=8443, cert="cert.pem", key="key.pem")    # starts serving
    src.read(time.monotonic())
"""

from __future__ import annotations

import asyncio
import json
import math
import ssl
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from roplay.teleop import pose as P

STATIC = Path(__file__).resolve().parent / "static"
BUTTON = {"trigger": 0, "squeeze": 1, "thumbstick": 3, "a": 4, "b": 5}  # the xr-standard gamepad layout
# (hand, button) -> signal
SIGNAL_BUTTONS: Dict[Tuple[str, str], str] = {("right", "a"): P.START, ("right", "b"): P.STOP, ("left", "a"): P.OK,
                                              ("left", "b"): P.NOT_OK, ("left", "thumbstick"): P.NEXT_LAYOUT}
CLUTCH_ON, CLUTCH_OFF = 0.7, 0.3  # squeeze value: held above ON until it falls below OFF (a firm grip, no chatter)
POSE_LEN = 7


class BadMessage(ValueError):
    pass


def xr_pose(v: Sequence[float]) -> P.Pose:
    """[x, y, z, qx, qy, qz, qw] in WebXR's frame -> a Pose in the operator frame (module doc)."""
    if len(v) != POSE_LEN or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
        raise BadMessage(f"a pose is {POSE_LEN} finite numbers")
    x, y, z, qx, qy, qz, qw = (float(a) for a in v)
    return P.Pose.of((-z, -x, y), (qw, -qz, -qx, qy))


class Decoder:
    """Page messages -> PoseSamples. Keeps what must be remembered between messages: each hand's clutch (for the
    hysteresis) and which signal buttons are down (a signal is the press, once)."""

    def __init__(self) -> None:
        self._clutch: Dict[str, bool] = {}
        self._down: Dict[Tuple[str, str], bool] = {}

    @staticmethod
    def _button(buttons: Sequence[Any], name: str) -> Tuple[bool, float]:
        i = BUTTON[name]
        if i >= len(buttons):
            return False, 0.0
        b = buttons[i]
        try:
            return bool(b[0]), float(b[1])
        except (TypeError, IndexError, ValueError) as e:
            raise BadMessage(f"button {i}: expected [pressed, value]") from e

    def decode(self, msg: Mapping[str, Any], t: float) -> P.PoseSample:
        """One "pose" message, stamped `t` (its arrival on the session's clock)."""
        ctrl: Dict[str, P.ControllerState] = {}
        signals: List[str] = []
        hands = msg.get("controllers") or {}
        if not isinstance(hands, Mapping):
            raise BadMessage("controllers: expected an object")
        for hand in P.HANDS:
            c = hands.get(hand)
            if c is None:
                self._clutch[hand] = False  # a hand that is not tracked holds nothing
                continue
            buttons = c.get("buttons") or []
            _, squeeze = self._button(buttons, "squeeze")
            held = squeeze >= CLUTCH_ON or (self._clutch.get(hand, False) and squeeze > CLUTCH_OFF)
            self._clutch[hand] = held
            _, trig = self._button(buttons, "trigger")
            ctrl[hand] = P.ControllerState(xr_pose(c.get("pose") or ()), held, min(max(trig, 0.0), 1.0))
            for (h, name), sig in SIGNAL_BUTTONS.items():
                if h != hand:
                    continue
                down, _ = self._button(buttons, name)
                if down and not self._down.get((h, name), False):
                    signals.append(sig)
                self._down[(h, name)] = down
        head = msg.get("head")
        return P.PoseSample(t, ctrl, None if head is None else xr_pose(head), tuple(signals), int(msg.get("seq", 0)))


class WebXRSource:
    """Serves the page and turns its stream into PoseSamples (module doc). Thread-safe: the server runs on its
    own thread; `read` / `feedback` are called from the session's."""

    wants_view = True

    def __init__(self, host: str = "0.0.0.0", port: int = 8443, cert: Optional[str | Path] = None,
                 key: Optional[str | Path] = None, clock: Callable[[], float] = time.monotonic):
        """cert / key: a TLS certificate and its key (https); both None: plain http (localhost only: WebXR needs a
        secure context). clock: what samples are stamped with on arrival (the session's clock)."""
        if (cert is None) != (key is None):
            raise ValueError("give both cert and key (https), or neither (http for localhost)")
        self.host, self.port, self.clock = host, int(port), clock
        self.secure = cert is not None
        self.device = "WebXR headset controllers (no headset connected yet)"
        self._ssl: Optional[ssl.SSLContext] = None
        if self.secure:
            self._ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self._ssl.load_cert_chain(str(cert), str(key))
        self._lock = threading.Lock()
        self._latest: Optional[P.PoseSample] = None
        self._signals: List[str] = []
        self.received = 0
        self.bad = 0
        self.rtt_ms: List[float] = []
        self._clients: set = set()
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._serve, name="teleop-webxr", daemon=True)
        self._thread.start()
        self._ready.wait(10.0)
        if self._error is not None:
            raise self._error

    def url(self, host: Optional[str] = None) -> str:
        return f"{'https' if self.secure else 'http'}://{host or lan_address()}:{self.port}/"

    # --- the server (its own thread) -----------------------------------------------------------------------------
    def _serve(self) -> None:
        from aiohttp import web

        asyncio.set_event_loop(self._loop)

        async def index(_req):
            return web.FileResponse(STATIC / "teleop.html", headers={"Cache-Control": "no-store"})

        async def ws(req):
            sock = web.WebSocketResponse(heartbeat=5.0)
            await sock.prepare(req)
            dec = Decoder()
            self._clients.add(sock)
            try:
                async for m in sock:
                    if m.type != web.WSMsgType.TEXT:
                        continue
                    t = self.clock()
                    try:
                        msg = json.loads(m.data)
                        kind = msg.get("type")
                        if kind == "ping":
                            await sock.send_str(json.dumps({"type": "pong", "t": msg.get("t")}))
                        elif kind == "hello":
                            with self._lock:
                                self.device = "WebXR controllers: " + str(msg.get("agent", "a browser"))[:160]
                        elif kind == "pose":
                            s = dec.decode(msg, t)
                            with self._lock:
                                self._latest = s
                                self._signals += list(s.signals)
                                self.received += 1
                                if isinstance(msg.get("rtt_ms"), (int, float)):
                                    self.rtt_ms.append(float(msg["rtt_ms"]))
                    except (ValueError, AttributeError, TypeError):  # (BadMessage is a ValueError)
                        with self._lock:
                            self.bad += 1
            finally:
                self._clients.discard(sock)
            return sock

        async def start():
            app = web.Application()
            app.router.add_get("/", index)
            app.router.add_get("/ws", ws)
            app.router.add_static("/static/", STATIC)
            self._runner = web.AppRunner(app, access_log=None)
            await self._runner.setup()
            await web.TCPSite(self._runner, self.host, self.port, ssl_context=self._ssl).start()

        try:
            self._loop.run_until_complete(start())
        except BaseException as e:  # noqa: BLE001 -- a port in use, a bad certificate: the constructor raises it
            self._error = e
            self._ready.set()
            return
        self._ready.set()
        self._loop.run_forever()
        self._loop.run_until_complete(self._loop.shutdown_default_executor())  # (close(): no thread left behind)
        self._loop.close()

    async def _send(self, text: str, view: Optional[bytes]) -> None:
        for sock in list(self._clients):
            try:
                await sock.send_str(text)
                if view is not None:
                    await sock.send_bytes(view)
            except (ConnectionError, RuntimeError):
                self._clients.discard(sock)

    # --- PoseSource ------------------------------------------------------------------------------------------------
    def read(self, now: float) -> Optional[P.PoseSample]:
        with self._lock:
            s, sig, self._signals = self._latest, tuple(self._signals), []
        return None if s is None else s.with_signals(sig)

    def feedback(self, status: Mapping[str, Any], view: Optional[bytes] = None) -> None:
        if self._clients:
            asyncio.run_coroutine_threadsafe(self._send(json.dumps({"type": "status", **status}), view), self._loop)

    def close(self) -> None:
        async def stop():
            for sock in list(self._clients):
                await sock.close()
            await self._runner.cleanup()

        if self._thread.is_alive() and self._error is None:
            asyncio.run_coroutine_threadsafe(stop(), self._loop).result(5.0)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(5.0)


def lan_address() -> str:
    """This machine's address on the local network (what the headset types), without sending anything."""
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # (a UDP socket: connect only picks the route, no packet leaves)
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()
