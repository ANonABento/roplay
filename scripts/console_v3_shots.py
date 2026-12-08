"""Console v3 screenshots (Mac, headless Chrome) of a running console, one per view, and the page's errors.

    bash scripts/console_v3_fake.sh 8873 &                 # v3 on fake live data (a real saved look + run)
    .venv/bin/python scripts/console_v3_shots.py --port 8873 --out docs/research/console_v3_1208

Shots: phase 1 (the live world with its default layers; colour / height / items colouring; LiDAR on; an item picked),
phase 2 (each pipeline stage picked: its card and what the world shows for it), phase 3 (the plan pane). Exit 1 when
the page logged an error (an exception, console.error, a failed request) or the world drew nothing.
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import aiohttp

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CLICK_LAYER = "[...document.querySelectorAll('.wtools .lt')].find(b => b.textContent.trim() === %r)?.click()"
CLICK_STAGE = "document.querySelectorAll('.pipe3 .pst')[%d]?.click()"
CLOSE_STAGE = "document.querySelector('.scard3 .x')?.click()"
CLICK_ITEM = "document.querySelector('.legend3 .lg')?.click()"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_http(url: str, t: float = 15) -> None:
    end = time.time() + t
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.2)
    raise SystemExit(f"no answer from {url}")


async def shoot(port: int, cdp: int, out: str, sizes) -> list:
    problems = []
    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            n, errors = [0], []

            async def call(method, **params):
                n[0] += 1
                i = n[0]
                await ws.send_json({"id": i, "method": method, "params": params})
                while True:
                    r = json.loads((await ws.receive()).data)
                    if r.get("method") == "Runtime.exceptionThrown":
                        errors.append(r["params"]["exceptionDetails"].get("exception", {}).get("description", "?")[:300])
                    elif r.get("method") == "Runtime.consoleAPICalled" and r["params"].get("type") == "error":
                        errors.append("console.error: " + " ".join(str(a.get("value", a.get("description", "")))
                                                                   for a in r["params"].get("args", []))[:300])
                    elif r.get("method") == "Log.entryAdded" and r["params"]["entry"].get("level") == "error":
                        e = r["params"]["entry"]
                        errors.append(f"{e.get('source')}: {e.get('text', '')[:200]} {e.get('url', '')}")
                    if r.get("id") == i:
                        return r

            async def js(expr):
                r = await call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
                return r["result"]["result"].get("value")

            async def snap(name, wait=1.5):
                await asyncio.sleep(wait)
                shot = await call("Page.captureScreenshot", format="png")
                with open(os.path.join(out, name + ".png"), "wb") as f:
                    f.write(base64.b64decode(shot["result"]["data"]))
                st = await js("window.__v3 && window.__v3()") or {}
                bad = [f"page error: {e}" for e in errors]
                bad += [f"not on the page: {k}" for k in ("worldUp", "look", "lookDepth", "lookLabels", "liveDepth", "model", "rig") if not st.get(k)]
                errors.clear()
                print(f"{'FAIL' if bad else 'ok  '} {name}  {json.dumps(st)}" + "".join(f"\n       {b}" for b in bad))
                problems.extend((name, b) for b in bad)

            await call("Runtime.enable")
            await call("Log.enable")
            for w, h in sizes:
                tag = f"{w}x{h}"
                await call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                await call("Page.navigate", url=f"http://127.0.0.1:{port}/v3")
                await asyncio.sleep(6)  # model, rig, look, depth, the first frames
                await js("localStorage.clear()")
                await call("Page.reload")
                await asyncio.sleep(6)
                await snap(f"p1_world_{tag}")
                if (w, h) != sizes[0]:
                    continue
                await js(CLICK_LAYER % "side")
                await snap("p1_world_side")
                await js(CLICK_LAYER % "top")
                await snap("p1_world_top")
                await js(CLICK_LAYER % "table")
                await js(CLICK_LAYER % "colour")
                await snap("p1_world_colour")
                await js(CLICK_LAYER % "height")
                await js(CLICK_LAYER % "LiDAR")
                await js(CLICK_LAYER % "Look points")
                await snap("p1_world_height_lidar_lookpts")
                await js(CLICK_LAYER % "LiDAR")
                await js(CLICK_LAYER % "Look points")
                await js(CLICK_LAYER % "items")
                await js(CLICK_LAYER % "Twin")
                await snap("p1_world_items_twin")
                await js(CLICK_LAYER % "Twin")
                await js(CLICK_ITEM)
                await snap("p1_world_item_focus")
                await js(CLICK_ITEM)
                for k, st in enumerate(["capture", "segment", "3d", "fit", "twin", "rehearse", "replay"]):
                    await js(CLICK_STAGE % k)
                    await snap(f"p2_stage_{k + 1}_{st}", wait=2.0)
                await js(CLOSE_STAGE)
                await js("document.querySelector('.plan3')?.scrollTo(0, 0)")
                await snap("p3_plan")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="a console serving /v3 (scripts/console_v3_fake.sh)")
    ap.add_argument("--out", default="docs/research/console_v3_1208")
    ap.add_argument("--size", action="append", help="WxH (first: every shot; others: the world only), default 1600x900")
    a = ap.parse_args()
    sizes = [tuple(int(x) for x in z.split("x")) for z in (a.size or ["1600x900"])]
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    cdp, tmp = free_port(), tempfile.mkdtemp(prefix="console_v3_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{a.port}/v3")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        problems = asyncio.run(shoot(a.port, cdp, a.out, sizes))
    finally:
        chrome.terminate()
        chrome.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(problems)} problem(s); screenshots in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
