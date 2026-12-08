"""Console "next" screenshots (Mac, headless Chrome) of a running console, one per page, and the page's errors.

    bash scripts/console_v3_fake.sh 8873 &                         # fake live data (a real saved look + run)
    .venv/bin/python -m roplay.runtime.g2.console.server --replay ~/roplay_data/thor_1205/roplay --port 8874 &
    .venv/bin/python scripts/console_next_shots.py --port 8873 --replay-port 8874 --out docs/research/console_next_1208

Live (/next on --port): Operate at 1600x900 and 1280x720 (the world, the conversation, the plan, the strips; the
liveness badges and the live projection), Operate with a stage picked and an item focused, Setup, Navigation, System,
Ramp, the keyboard sheet. Replay (/next on --replay-port): a recorded session at two times on the scrubber, and the
Details tables. Exit 1 when a page logged an error (an exception, console.error, a failed request) or drew nothing.
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from console_v3_shots import CHROME, free_port, wait_http  # noqa: E402

GO = "document.querySelector(%r)?.click()"
TAB = "[...document.querySelectorAll('header.top .nav button')].find(b => b.textContent.trim().startsWith(%r))?.click()"
STAGE = "document.querySelectorAll('.pipe3 .pst')[%d]?.click()"


async def shoot(port, rport, cdp, out, sizes) -> list:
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

            async def snap(name, need=(), wait=1.5):
                await asyncio.sleep(wait)
                shot = await call("Page.captureScreenshot", format="jpeg", quality=82)
                with open(os.path.join(out, name + ".jpg"), "wb") as f:
                    f.write(base64.b64decode(shot["result"]["data"]))
                st = await js("window.__next && window.__next()") or {}
                bad = [f"page error: {e}" for e in errors]
                bad += [f"not on the page: {k}" for k in need if not st.get(k)]
                errors.clear()
                short = {k: st.get(k) for k in ("screen", "look", "liveDepth", "model", "pick", "live", "replayAt")}
                print(f"{'FAIL' if bad else 'ok  '} {name}  {json.dumps(short)}" + "".join(f"\n       {b}" for b in bad))
                problems.extend((name, b) for b in bad)

            await call("Runtime.enable")
            await call("Log.enable")
            live = ("worldUp", "look", "lookLabels", "liveDepth", "model", "rig")
            for w, h in sizes:
                await call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                await call("Page.navigate", url=f"http://127.0.0.1:{port}/next#operate")
                await asyncio.sleep(5)
                await js("localStorage.clear()")
                await call("Page.reload")
                await asyncio.sleep(7)
                await snap(f"operate_{w}x{h}", live)
                if (w, h) != sizes[0]:
                    continue
                await js(STAGE % 1)
                await snap("operate_stage_segment", live, wait=2.0)
                await js(STAGE % 1)
                await js(GO % ".legend3 .lg")
                await snap("operate_item_focus", live)
                await js(GO % ".legend3 .lg")
                await js("[...document.querySelectorAll('.wtools .lt')].find(b => b.textContent.trim() === 'top')?.click()")
                await snap("operate_world_top_outlines", live)
                for name, label in (("setup", "Setup"), ("navigation", "Navigation"), ("runs", "Runs"), ("system", "System"), ("ramp", "Ramp")):
                    await js(TAB % label)
                    await snap(f"page_{name}", ("rig",) if name == "navigation" else (), wait=3.0)
                await js(TAB % "Operate")
                await js("document.dispatchEvent(new KeyboardEvent('keydown', {key: '?'})); window.dispatchEvent(new KeyboardEvent('keydown', {key: '?'}))")
                await snap("keys_sheet", wait=1.0)
                await js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))")
            if rport:
                w, h = sizes[0]
                await call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                await call("Page.navigate", url=f"http://127.0.0.1:{rport}/next#operate")
                await asyncio.sleep(4)
                await js("localStorage.clear()")
                await call("Page.reload")
                await asyncio.sleep(8)
                await snap("replay_session_start", ("look", "model"))
                # to the last event (the scrubber's end): the look of that time, the whole conversation
                await js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', shiftKey: true}))")
                for _ in range(12):
                    await js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight'}))")
                await snap("replay_session_later", ("look", "model"), wait=4.0)
                await js(TAB % "Details")
                await snap("replay_details", wait=4.0)
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="a console serving /next (scripts/console_v3_fake.sh)")
    ap.add_argument("--replay-port", type=int, default=0, help="a replay console (server.py --replay DIR)")
    ap.add_argument("--out", default="docs/research/console_next_1208")
    ap.add_argument("--size", action="append", help="WxH (first: every shot; others: Operate only), default 1600x900 and 1280x720")
    a = ap.parse_args()
    sizes = [tuple(int(x) for x in z.split("x")) for z in (a.size or ["1600x900", "1280x720"])]
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    cdp, tmp = free_port(), tempfile.mkdtemp(prefix="console_next_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{a.port}/next")
        if a.replay_port:
            wait_http(f"http://127.0.0.1:{a.replay_port}/next")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        problems = asyncio.run(shoot(a.port, a.replay_port, cdp, a.out, sizes))
    finally:
        chrome.terminate()
        chrome.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(problems)} problem(s); screenshots in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
