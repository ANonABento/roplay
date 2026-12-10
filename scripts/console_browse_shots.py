"""Screenshots (Mac, headless Chrome) of the console's Factory tab (jobs, work in progress, the library's card pages),
from a running console. The library's Skills page: scripts/console_bench_shots.py.

    ROPLAY_FACTORY_ROOT=<jobs folder> .venv/bin/python -m roplay.runtime.g2.console.server --fake-feed --port 8811 &   (or scripts/console_fake.sh)
    .venv/bin/python scripts/console_browse_shots.py --port 8811 --out /tmp/console_browse_shots

What is shot comes from the server, not from a list here: every job at the stage it opens on, every stage of a job
that has pictures or previews, the work in progress, every library card section, and one card's detail per section. Exit 1 when a page logged
an error (an exception, console.error, a failed request).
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
from console_ui_check import CHROME, free_port, wait_http  # noqa: E402

SIZE = (1600, 1000)
SETTLE_S = 1.2          # after a click, before the shot (a preview is fetched and drawn)
JPEG_QUALITY = 84
CLICK_TEXT = "[...document.querySelectorAll(%r)].find(b => b.textContent.trim().startsWith(%r))?.click()"
JOB, STAGE, SECTION, CARD = ".bz-job b", ".bz-seg .bz-seg-name", ".bz-sections button", ".bz-card .cn"
OBJ = ".bz-obj b"
OBJECTS_PER_CHIP = 2  # stand-in and remembered objects shot (every mesh is)
ERROR_EVENTS = {"Runtime.exceptionThrown": lambda p: p["exceptionDetails"].get("exception", {}).get("description", "?"),
                "Log.entryAdded": lambda p: f"{p['entry'].get('text', '')} {p['entry'].get('url', '')}" if p["entry"].get("level") == "error" else None}


class Page:
    """One Chrome tab over the DevTools protocol: evaluate, screenshot, and the errors it logged since the last shot."""

    def __init__(self, ws, out):
        self.ws, self.out, self.n, self.errors, self.problems = ws, out, 0, [], []

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send_json({"id": self.n, "method": method, "params": params})
        while True:
            r = json.loads((await self.ws.receive()).data)
            why = ERROR_EVENTS.get(r.get("method"), lambda p: None)(r.get("params") or {})
            if why:
                self.errors.append(str(why)[:300])
            if r.get("id") == self.n:
                return r

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r["result"]["result"].get("value")

    async def click(self, selector, text):
        await self.js(CLICK_TEXT % (selector, text))
        await asyncio.sleep(SETTLE_S)

    async def snap(self, name):
        shot = await self.call("Page.captureScreenshot", format="jpeg", quality=JPEG_QUALITY)
        with open(os.path.join(self.out, name + ".jpg"), "wb") as f:
            f.write(base64.b64decode(shot["result"]["data"]))
        print(f"{'FAIL' if self.errors else 'ok  '} {name}" + "".join(f"\n       {e}" for e in self.errors))
        self.problems += [(name, e) for e in self.errors]
        self.errors.clear()


async def shoot(port, cdp, out) -> list:
    base = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as s:
        jobs = (await (await s.get(base + "/factory/jobs")).json())["jobs"]
        details = {j["job_id"]: await (await s.get(f"{base}/factory/job/{j['job_id']}")).json() for j in jobs if not j.get("error")}
        library = await (await s.get(base + "/library")).json()
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            p = Page(ws, out)
            for domain in ("Runtime", "Log", "Page"):
                await p.call(domain + ".enable")
            await p.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False)
            await p.call("Page.navigate", url=base + "/#factory")
            await asyncio.sleep(2 * SETTLE_S)
            for jid, d in details.items():
                await p.click(JOB, jid)
                await p.snap(f"factory_{jid}")
                for st in d["stages"]:
                    if st.get("has_visuals"):
                        await p.click(STAGE, st["stage"].replace("_", " "))
                        await p.snap(f"factory_{jid}_{st['stage']}")
            await p.click(SECTION, "Work in progress")  # drafts, packages, video verbs: not skills yet
            await p.snap("factory_wip")
            await p.click(CARD, "")
            await p.snap("factory_wip_card")
            await p.call("Page.navigate", url="about:blank")  # a hash-only change keeps the page (and its Jobs view)
            await p.call("Page.navigate", url=base + "/#objects")  # the Objects page: one of each way the twin has one
            await asyncio.sleep(3 * SETTLE_S)
            objs = (await (await s.get(base + "/library/objects")).json())["objects"]
            await p.snap("objects")
            for chip in ("mesh", "stand-in", "remembered"):
                for o in [x for x in objs if chip in x["chips"]][:None if chip == "mesh" else OBJECTS_PER_CHIP]:
                    await p.click(OBJ, o["name"])
                    await asyncio.sleep(SETTLE_S)
                    await p.snap(f"objects_{o['id'].replace(':', '_')}")
            nosize = next((x for x in objs if not x["size_m"]), None)
            if nosize:
                await p.click(OBJ, nosize["name"])
                await p.snap(f"objects_{nosize['id']}_no_size")
            await p.call("Page.navigate", url="about:blank")
            await p.call("Page.navigate", url=base + "/#library")
            await asyncio.sleep(2 * SETTLE_S)
            for sec in library["sections"]:
                await p.click(SECTION, sec["title"])
                await p.snap(f"library_{sec['id']}")
                first = next((c["cards"][0] for c in sec["collections"] if c["cards"]), None)
                if first:
                    await p.click(CARD, first["title"])
                    await p.snap(f"library_{sec['id']}_card")
            return p.problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="a running console (live or fake)")
    ap.add_argument("--out", required=True, help="folder for the screenshots (keep it outside the repo: a job's pictures may be private)")
    a = ap.parse_args()
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    cdp, tmp = free_port(), tempfile.mkdtemp(prefix="console_browse_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{a.port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        problems = asyncio.run(shoot(a.port, cdp, a.out))
    finally:
        chrome.terminate()
        chrome.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(problems)} problem(s); screenshots in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
