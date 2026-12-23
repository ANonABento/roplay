"""The console's speed, measured (console r3 12-14 item 3): what a cold page costs the laptop and the link, and what the
console costs the robot.

    .venv/bin/python scripts/console_speed.py                  # every page, cold, over a 20 Mbit / 50 ms link; CPU; ws rates
    .venv/bin/python scripts/console_speed.py --json out.json  # ... and the rows as JSON (before / after a change)
    .venv/bin/python scripts/console_speed.py --runs 3         # the median of 3 cold loads per page

Starts its own fake console (--fake-feed: the joints and cameras the robot's feed would send) and a headless Chrome.
  - Cold load per page (cache off, the link throttled to LINK_MBIT down / up, LINK_RTT_MS round trip): first contentful
    paint, "safety ready" (STOP drawn and the safety link up: the state line no longer says Connecting) and "interactive"
    (that, and the page's own content in: no Loading…, its landmark drawn), the requests and the bytes on the wire.
  - Websocket messages per second, per page, on /ws (the safety link: gate, health, events) and /feed (robot data), over
    WS_WINDOW_S with the page open.
  - The console server's CPU % (of one core, from /proc) with no page, one Session page, and Live (the busiest: joints
    and cameras), over CPU_WINDOW_S each. This desk's cores are faster than the Thor's: see the report for the scale.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.console_ui_check import CHROME, free_port, wait_http  # noqa: E402

LINK_MBIT = 20.0  # the laptop <-> robot link to plan for (Wi-Fi + the ssh tunnel), both ways
LINK_RTT_MS = 50.0
READY_TIMEOUT_S = 40.0
POLL_S = 0.05
WS_WINDOW_S = 10.0
CPU_WINDOW_S = 15.0
SIZE = (1440, 900)
CAMS = ("head", "left", "right", "depth", "stereo_l", "stereo_r", "lidar_f", "lidar_b")  # feedlink.CAMS

# page hash -> its landmark (a selector that is there once the page drew its own content)
PAGES = {
    "setup": "[data-step=robot]",
    "live": ".lv-main canvas",
    "places": ".pl-bar",
    "runs": ".rn-bar",
    "robot": ".hgrid",
    "factory": ".v3main",
    "skills": ".v3main",
}

READY_JS = r"""((sel) => {
  const stop = !!document.querySelector('.cx-stop');
  const st = document.querySelector('.cx-state')?.textContent || '';
  const link = stop && st && !/Connecting|Reconnecting/.test(st) && !document.querySelector('[data-chip=control]')?.textContent.includes('LINK LOST');
  const loading = [...document.querySelectorAll('.wmsg')].some(e => /Loading/.test(e.textContent));
  const own = !!document.querySelector(sel);
  return { t: performance.now(), stop, link, page: own && !loading,
           fcp: performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? null };
})"""


class Cdp:
    def __init__(self, ws):
        self.ws, self.n, self.events = ws, 0, []

    async def call(self, method, **params):
        self.n += 1
        i = self.n
        await self.ws.send_json({"id": i, "method": method, "params": params})
        while True:
            r = json.loads((await self.ws.receive()).data)
            if r.get("id") == i:
                return r
            if "method" in r:
                self.events.append(r)

    async def ev(self, js):
        return (await self.call("Runtime.evaluate", expression=js, returnByValue=True))["result"]["result"].get("value")

    async def drain(self, secs: float):
        """Keep reading events for `secs` (frames, network) without a call in flight."""
        end = time.monotonic() + secs
        while time.monotonic() < end:
            try:
                r = json.loads((await asyncio.wait_for(self.ws.receive(), max(0.01, end - time.monotonic()))).data)
            except asyncio.TimeoutError:
                break
            if "method" in r:
                self.events.append(r)


def cpu_ticks(pid: int) -> int:
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return int(parts[11]) + int(parts[12])  # utime + stime (clock ticks)


async def cpu_pct(pid: int, secs: float) -> float:
    hz = os.sysconf("SC_CLK_TCK")
    t0, c0 = time.monotonic(), cpu_ticks(pid)
    await asyncio.sleep(secs)
    return round(100.0 * (cpu_ticks(pid) - c0) / hz / (time.monotonic() - t0), 1)


async def cold_load(c: Cdp, port: int, page: str, sel: str) -> dict:
    await c.call("Page.navigate", url="about:blank")
    await asyncio.sleep(0.3)
    await c.call("Network.clearBrowserCache")
    c.events.clear()
    await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#{page}")
    t_fcp = t_safe = t_ready = None
    t_end = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < t_end:
        try:
            v = await c.ev(f"{READY_JS}({json.dumps(sel)})")
        except Exception:  # noqa: BLE001 -- the page is mid-navigation
            v = None
        if v:
            t_fcp = v["fcp"] if v["fcp"] is not None else t_fcp
            if t_safe is None and v["stop"] and v["link"]:
                t_safe = v["t"]
            if v["stop"] and v["link"] and v["page"]:
                t_ready = v["t"]
                break
        await asyncio.sleep(POLL_S)
    await c.drain(1.0)  # (the requests the page makes as it settles)
    reqs = [e for e in c.events if e["method"] == "Network.loadingFinished"]
    sent = {e["params"]["requestId"]: e["params"]["request"]["url"] for e in c.events if e["method"] == "Network.requestWillBeSent"}
    by_kind: dict = {}
    for e in reqs:
        url = sent.get(e["params"]["requestId"], "")
        kind = "js" if url.endswith(".js") else "css" if url.endswith(".css") else "html" if url.endswith("/") or "html" in url else "other"
        by_kind[kind] = by_kind.get(kind, 0) + e["params"]["encodedDataLength"]
    return {"page": page, "fcp_ms": None if t_fcp is None else round(t_fcp), "safety_ready_ms": None if t_safe is None else round(t_safe),
            "interactive_ms": None if t_ready is None else round(t_ready), "requests": len(reqs),
            "kb": round(sum(e["params"]["encodedDataLength"] for e in reqs) / 1024), "kb_by_kind": {k: round(v / 1024) for k, v in by_kind.items()}}


async def ws_rates(c: Cdp, port: int, page: str) -> dict:
    await c.call("Network.emulateNetworkConditions", offline=False, latency=0, downloadThroughput=-1, uploadThroughput=-1)
    await c.call("Page.navigate", url="about:blank")  # (a fresh page: its sockets are created where we see them)
    await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#{page}")
    await c.drain(4.0)
    urls = {e["params"]["requestId"]: e["params"]["url"] for e in c.events if e["method"] == "Network.webSocketCreated"}
    c.events.clear()
    await c.drain(WS_WINDOW_S)
    out: dict = {}
    for e in c.events:
        if e["method"] not in ("Network.webSocketFrameReceived", "Network.webSocketFrameSent"):
            continue
        rid = e["params"]["requestId"]
        path = "feed" if urls.get(rid, "").endswith("/feed") else "ws" if urls.get(rid, "").endswith("/ws") else "other"
        d = "in" if e["method"].endswith("Received") else "out"
        k = f"{path}_{d}"
        out.setdefault(k, [0, 0])
        out[k][0] += 1
        r = e["params"]["response"]
        n = len(r.get("payloadData", ""))
        out[k][1] += n * 3 // 4 if r.get("opcode") == 2 else n  # (a binary frame comes base64: 4 chars per 3 bytes)
        if path == "feed" and d == "in":  # per stream: a camera frame's byte 0 is its camera, a text message its "t"
            if r.get("opcode") == 2:
                cam = base64.b64decode(r["payloadData"][:4])[0]
                sk = "feed:" + (CAMS[cam] if cam < len(CAMS) else str(cam))
            else:
                try:
                    sk = "feed:" + json.loads(r["payloadData"]).get("t", "?")
                except ValueError:
                    sk = "feed:?"
            out.setdefault(sk, [0, 0])
            out[sk][0] += 1
            out[sk][1] += n * 3 // 4 if r.get("opcode") == 2 else n
    return {k: {"msg_s": round(n / WS_WINDOW_S, 1), "kb_s": round(b / 1024 / WS_WINDOW_S, 1)} for k, (n, b) in sorted(out.items())}


async def run(port: int, cdp_port: int, con_pid: int, runs: int) -> dict:
    res: dict = {"link": {"mbit": LINK_MBIT, "rtt_ms": LINK_RTT_MS}, "loads": [], "ws": {}, "cpu": {}}
    async with aiohttp.ClientSession() as s:
        res["cpu"]["no_page"] = await cpu_pct(con_pid, CPU_WINDOW_S)
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp_port}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws)
            await c.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False)
            await c.call("Network.enable")
            await c.call("Network.setCacheDisabled", cacheDisabled=True)
            bps = LINK_MBIT * 1e6 / 8
            for page, sel in PAGES.items():
                rows = []
                for _ in range(runs):
                    await c.call("Network.emulateNetworkConditions", offline=False, latency=LINK_RTT_MS, downloadThroughput=bps, uploadThroughput=bps)
                    rows.append(await cold_load(c, port, page, sel))
                med = dict(rows[0])
                for k in ("fcp_ms", "safety_ready_ms", "interactive_ms"):
                    vals = [r[k] for r in rows if r[k] is not None]
                    med[k] = round(statistics.median(vals)) if vals else None
                res["loads"].append(med)
                print(f"cold {page:8s} fcp {med['fcp_ms']} ms  safety-ready {med['safety_ready_ms']} ms  interactive {med['interactive_ms']} ms  "
                      f"{med['requests']} requests {med['kb']} KB {med['kb_by_kind']}", flush=True)
            await c.call("Network.setCacheDisabled", cacheDisabled=False)
            for page in ("setup", "live", "places", "runs", "robot", "factory"):
                res["ws"][page] = await ws_rates(c, port, page)
                print(f"ws   {page:8s} {res['ws'][page]}", flush=True)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
            await asyncio.sleep(3)
            # /ws (the safety link) lives in the page's Worker, which this page session can't see: an observer socket gets
            # the same broadcast (every page gets every gate / health / event / lease message; plus its own 10 Hz pong)
            obs = await s.ws_connect(f"http://127.0.0.1:{port}/ws", headers={"Origin": f"http://127.0.0.1:{port}"}, max_msg_size=0)
            kinds: dict = {}
            t_end = time.monotonic() + WS_WINDOW_S
            while time.monotonic() < t_end:
                try:
                    msg = await asyncio.wait_for(obs.receive(), max(0.01, t_end - time.monotonic()))
                except asyncio.TimeoutError:
                    break
                if msg.type == aiohttp.WSMsgType.TEXT:
                    k = json.loads(msg.data).get("t", "?")
                    kinds.setdefault(k, [0, 0])
                    kinds[k][0] += 1
                    kinds[k][1] += len(msg.data)
            await obs.close()
            n, b = sum(v[0] for v in kinds.values()), sum(v[1] for v in kinds.values())
            res["ws_broadcast"] = {"msg_s": round(n / WS_WINDOW_S, 1), "kb_s": round(b / 1024 / WS_WINDOW_S, 1),
                                   "by_kind": {k: round(v[0] / WS_WINDOW_S, 1) for k, v in sorted(kinds.items(), key=lambda x: -x[1][0])}}
            print(f"ws   broadcast to every page (+ its 10 Hz pong): {res['ws_broadcast']}", flush=True)
            res["cpu"]["session_page"] = await cpu_pct(con_pid, CPU_WINDOW_S)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#live")
            await asyncio.sleep(3)
            res["cpu"]["live_page"] = await cpu_pct(con_pid, CPU_WINDOW_S)
            print(f"cpu  console server: {res['cpu']} (% of one core, this desk)", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--runs", type=int, default=1, help="cold loads per page (the median is kept)")
    a = ap.parse_args()
    port, cdp, tmp = free_port(), free_port(), tempfile.mkdtemp(prefix="console_speed_")
    env = {**os.environ, "ROPLAY_GATE_DIR": tmp, "ROPLAY_ARM_STATUS": os.path.join(tmp, "arm_live.json")}
    con = subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.server", "--port", str(port), "--fake-feed",
                            "--data", tmp, "--log", os.path.join(tmp, "live.log")], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        time.sleep(2.0)  # (the server settles: imports, the fake feed)
        res = asyncio.run(run(port, cdp, con.pid, a.runs))
    finally:
        chrome.terminate()
        con.terminate()
        chrome.wait(5)
        con.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
