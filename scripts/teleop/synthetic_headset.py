"""A stand-in for the headset's browser: speaks the teleop page's WebSocket protocol to a running session.

    python scripts/teleop/synthetic_headset.py --url wss://127.0.0.1:8443/ws [--hz 72] [--episodes 1]

For testing the live path (server, decoder, wall-clock session, watchdog) without a headset. It is NOT a headset:
no WebXR, no tracking noise, no Wi-Fi. It sends what roplay/teleop/static/teleop.js sends, in WebXR's frame: it
closes the gripper, starts an episode, holds the grip and moves the right hand along a small box-shaped path
(forward, down, back, up), stops, marks the episode ok or not ok (--verdict), and reports the round-trip times
it measured. --stall-s makes it go silent mid-episode for that long (the session's watchdog must hold the arm).
Certificate checks are off (the session's certificate is self-signed).
"""
import argparse
import asyncio
import json
import ssl
import statistics
import time

BUTTONS = 6  # the xr-standard layout's first six: trigger, squeeze, touchpad, thumbstick, A / X, B / Y
TRIGGER, SQUEEZE, STICK, A, B = 0, 1, 3, 4, 5
START_XR = (0.2, 1.0, -0.35)  # the right hand: 0.2 m right, 1 m up, 0.35 m in front (WebXR: -z is forward)
LEGS = ((0.0, 0.0, -0.10), (0.0, -0.06, 0.0), (0.0, 0.0, 0.10), (0.0, 0.06, 0.0))  # metres, in WebXR's frame
SPEED_M_S = 0.06
PRESS_S = 0.15


def buttons(**down):
    b = [[0, 0.0] for _ in range(BUTTONS)]
    for i, v in down.items():
        b[int(i[1:])] = [1, float(v)]
    return b


async def run(a) -> int:
    import aiohttp

    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    rtts, status, seq = [], {}, 0
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(a.url, ssl=ctx if a.url.startswith("wss") else None) as ws:
            await ws.send_str(json.dumps({"type": "hello", "agent": "synthetic headset client (no headset)"}))

            async def reader():
                async for m in ws:
                    if m.type == aiohttp.WSMsgType.TEXT:
                        d = json.loads(m.data)
                        if d.get("type") == "pong":
                            rtts.append((time.perf_counter() - d["t"]) * 1e3)
                        elif d.get("type") == "status":
                            status.update(d)

            task = asyncio.ensure_future(reader())
            pos = list(START_XR)
            last_ping = 0.0

            async def hold(seconds, right=None, left=None):
                nonlocal seq, last_ping
                end = time.perf_counter() + seconds
                while time.perf_counter() < end:
                    seq += 1
                    await ws.send_str(json.dumps({
                        "type": "pose", "seq": seq, "head": [0, 1.6, 0, 0, 0, 0, 1], "rtt_ms": rtts[-1] if rtts else None,
                        "controllers": {"right": {"pose": [*pos, 0, 0, 0, 1], "buttons": right or buttons()},
                                        "left": {"pose": [-0.2, 1.0, -0.35, 0, 0, 0, 1], "buttons": left or buttons()}}}))
                    if time.perf_counter() - last_ping > 0.5:
                        last_ping = time.perf_counter()
                        await ws.send_str(json.dumps({"type": "ping", "t": last_ping}))
                    await asyncio.sleep(1.0 / a.hz)

            async def press(right=None, left=None):
                await hold(PRESS_S, right, left)
                await hold(PRESS_S)

            await hold(1.0)
            for ep in range(a.episodes):
                # toggle mode: one press of the trigger closes the gripper; then start
                await press(right=buttons(b0=1.0))
                await hold(0.6)
                await press(right=buttons(b4=1.0))
                await hold(0.5)
                for k, leg in enumerate(LEGS):
                    n = max(1, int(max(abs(x) for x in leg) / SPEED_M_S * a.hz))
                    for _ in range(n):
                        for i in range(3):
                            pos[i] += leg[i] / n
                        await hold(1.0 / a.hz, right=buttons(b1=1.0))
                    if a.stall_s and ep == 0 and k == 0:
                        await asyncio.sleep(a.stall_s)  # silence: the watchdog must hold the arm
                        await hold(0.3)  # the grip released (the latch needs it), then on
                await hold(1.5, right=buttons(b1=1.0))  # let the arm catch up
                await hold(0.5)
                await press(right=buttons(b5=1.0))
                await press(left=buttons(b4=1.0) if a.verdict == "ok" else buttons(b5=1.0))
                await press(right=buttons(b0=1.0))  # open the gripper again
                await hold(3.0)  # (the session writes the episode and resets the scene)
            task.cancel()
    if rtts:
        print(json.dumps({"round_trip_ms": {"p50": round(statistics.median(rtts), 2), "max": round(max(rtts), 2),
                                            "n": len(rtts)}, "last_status": status}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="wss://127.0.0.1:8443/ws")
    ap.add_argument("--hz", type=float, default=72.0, help="messages per second (a Quest's display rate)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--verdict", choices=("ok", "not_ok"), default="not_ok",
                    help="what it marks its episodes (its path does not do the task: not_ok is the honest mark)")
    ap.add_argument("--stall-s", type=float, default=0.0, help="go silent this long mid-episode (tests the watchdog)")
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
