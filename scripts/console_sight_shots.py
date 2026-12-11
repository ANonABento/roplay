"""Screenshots (Mac, headless Chrome) of the console's sight views, from a running console (live or fake): the
conversation with its inline "saw: ... -> ..." markers, and the Sight view (every glance, its frames, its answer, the
skipped ones with why). Exit 1 when the page logged an error.

    .venv/bin/python -m roplay.runtime.g2.console.server --port 8812 --fake-feed --log <run>/live.log --data <run> &
    .venv/bin/python scripts/console_sight_shots.py --port 8812 --out <dir>
"""

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from console_browse_shots import SETTLE_S, Page  # noqa: E402
from console_ui_check import CHROME, free_port, wait_http  # noqa: E402

SIZE = (1600, 1000)
SEG = ".seg button"
PANE = "#p-conv"
SCROLL = "document.querySelector('#p-conv .log').scrollTop = %s"
# a replay on a fake console has no live session: its "No session running" notice would cover the conversation; the
# shots lift it (the notice itself is the console's, unchanged)
NO_NOTICE = "document.querySelectorAll('#p-conv .ov').forEach(e => e.style.display = 'none')"


async def shoot(port, cdp, out) -> list:
    base = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            p = Page(ws, out)
            for domain in ("Runtime", "Log", "Page"):
                await p.call(domain + ".enable")
            await p.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False)
            await p.call("Page.navigate", url=base + "/#operate")
            await asyncio.sleep(4 * SETTLE_S)
            await p.click(SEG, "Chat")
            await p.js(NO_NOTICE)
            await p.snap("operate_chat")
            await p.js(SCROLL % 0)
            await asyncio.sleep(SETTLE_S)
            await p.js(NO_NOTICE)
            await p.snap("operate_chat_top")
            await p.click(SEG, "Full trace")
            await p.js(NO_NOTICE)
            await p.snap("operate_trace")
            await p.click(SEG, "Sight")
            await asyncio.sleep(2 * SETTLE_S)  # the frames load
            await p.snap("operate_sight")
            await p.js(SCROLL % 0)
            await asyncio.sleep(2 * SETTLE_S)
            await p.snap("operate_sight_top")
            await p.click(".filters button", "skipped")
            await asyncio.sleep(SETTLE_S)
            await p.snap("operate_sight_no_skips")
            await p.click(".filters button", "skipped")
            await p.click(SEG, "Chat")  # leave the page as it was
            return p.problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    cdp, tmp = free_port(), tempfile.mkdtemp(prefix="console_sight_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{a.port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        problems = asyncio.run(shoot(a.port, cdp, a.out))
    finally:
        chrome.terminate()
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
