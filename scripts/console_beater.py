#!/usr/bin/env python3
"""The console's heartbeat helper, run on the laptop beside the browser (scripts/console.sh starts and stops it).

Browsers throttle a hidden tab's timers (Firefox, Safari, macOS Low Power Mode; 12-15: 3.2 s gaps stopped two
grip-trial runs on the 0.5 s dead-man). This plain process sends the heartbeat every 100 ms on the console's /hb
socket, through the same ssh tunnel as the page. The robot side (console/server.py hb_ws, PAGE_QUIET_S) counts
it only while a console page was heard within 3 s, so:
  - the link (tunnel, network, this process) dropping still stops the robot within 0.5 s;
  - a page that froze, closed or crashed stops it within 3 s (+0.5 s).
It sends nothing but heartbeats: no commands, no control.

    .venv/bin/python scripts/console_beater.py [--url ws://127.0.0.1:8790/hb]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import aiohttp

EVERY_S = 0.1


async def run(url: str) -> None:
    said = None
    while True:
        try:
            async with aiohttp.ClientSession() as s, s.ws_connect(url, heartbeat=None, autoping=True) as ws:
                print(f"[beater] connected {url}", flush=True)

                async def read():
                    nonlocal said
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        counted = json.loads(msg.data).get("counted")
                        if counted != said:
                            said = counted
                            print(f"[beater] {'counted' if counted else 'NOT counted: no console page heard in 3 s'}",
                                  flush=True)

                reader = asyncio.create_task(read())
                try:
                    nxt = time.monotonic()
                    while not ws.closed:
                        await ws.send_str(json.dumps({"cmd": "hb", "ts": int(time.time() * 1e3)}))
                        nxt += EVERY_S
                        await asyncio.sleep(max(0.0, nxt - time.monotonic()))
                        if nxt < time.monotonic() - 1.0:  # (asleep: don't burst to catch up)
                            nxt = time.monotonic()
                finally:
                    reader.cancel()
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as e:
            print(f"[beater] no console at {url} ({type(e).__name__}); retrying", flush=True)
        said = None
        await asyncio.sleep(1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="ws://127.0.0.1:8790/hb")
    a = ap.parse_args()
    try:
        asyncio.run(run(a.url))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
