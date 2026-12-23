"""The dead-man's heartbeat as the robot's gate sees it, while a headless Chrome does what a laptop's browser does to a
console tab (console r3 12-14 item 1).

    .venv/bin/python scripts/console_hb_probe.py              # every scenario, ~2 min
    .venv/bin/python scripts/console_hb_probe.py --long 330   # ... plus a tab hidden 5.5 min (Chrome's intensive throttling)
    .venv/bin/python scripts/console_hb_probe.py --json out.json

Starts its own fake console (its own gate dir, a free port) and a headless Chrome, opens the console, and polls the gate's
heartbeat file every POLL_S: each new stamp is one heartbeat the gate counted, so the gaps printed are exactly what
motion_gate's 0.5 s dead-man judges (browser + socket + the console's event loop), not what the page thinks it sent.

Scenarios: the tab in front; a 2 s long task on the page's main thread; the main thread 6x slower; another tab in front
(the console tab hidden); the window minimised; the page frozen (what Chrome's Energy Saver / tab freezing does: it also
closes the page's socket, which reconnects as a new page) 1 s and 4 s and a reload, with and without the heartbeat helper
(scripts/console_beater.py); the tab closed with the helper on; the whole browser stopped 1.5 s (a laptop asleep: SIGSTOP). Exits 1 when a scenario that must not stop the robot shows a gap at or over the dead-man.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.console_ui_check import CHROME, free_port, wait_http  # noqa: E402

POLL_S = 0.005  # the probe reads the heartbeat file 200 times a second: a gap is measured to ~5 ms
DEADMAN_S = 0.5  # motion_gate.HB_TIMEOUT_S (read only here; the probe asserts against it)
WARN_S = DEADMAN_S / 2  # HeartbeatStats' warning line: over half the dead-man
SETTLE_S = 3.0  # after the page opens, before measuring


class HbFile:
    """Every heartbeat the gate counted: the monotonic stamps written into the gate dir's heartbeat file."""

    def __init__(self, gate_dir: str):
        self.path = os.path.join(gate_dir, "roplay_motion_heartbeat")
        self.stamps: list = []
        self.task = None

    async def run(self) -> None:
        last = None
        while True:
            try:
                with open(self.path) as f:
                    parts = f.read().split()
                t = float(parts[1]) if len(parts) >= 2 else None
            except (OSError, ValueError, IndexError):
                t = None
            if t is not None and t != last:
                last = t
                self.stamps.append(t)
            await asyncio.sleep(POLL_S)

    def gaps(self, t0: float, t1: float) -> list:
        before = [t for t in self.stamps if t < t0]
        # the last stamp before the window opens it: a scenario that starts by freezing the page starts a gap at once
        s = before[-1:] + [t for t in self.stamps if t0 <= t <= t1]
        g = [b - a for a, b in zip(s, s[1:])]
        if s:  # a gap still open at the end counts too (nothing came since the last stamp)
            g.append(t1 - s[-1])
        return g


def stats(g: list) -> dict:
    if not g:
        return {"beats": 0, "max_ms": None, "p99_ms": None, "over_warn": 0, "over_deadman": 0}
    q = sorted(g)
    return {"beats": len(g), "max_ms": round(q[-1] * 1e3), "p99_ms": round(q[min(len(q) - 1, int(0.99 * len(q)))] * 1e3),
            "over_warn": sum(x > WARN_S for x in g), "over_deadman": sum(x >= DEADMAN_S for x in g)}


class Cdp:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        i = self.n
        await self.ws.send_json({"id": i, "method": method, "params": params})
        while True:
            r = json.loads((await self.ws.receive()).data)
            if r.get("id") == i:
                return r

    async def ev(self, js, timeout_s: float = 30):
        r = await asyncio.wait_for(self.call("Runtime.evaluate", expression=js, returnByValue=True, awaitPromise=True), timeout_s)
        return r.get("result", {}).get("result", {}).get("value")


async def probe(port: int, cdp_port: int, hb: HbFile, chrome: subprocess.Popen, beater_cmd: list, long_s: float) -> list:
    rows = []
    async with aiohttp.ClientSession() as s:
        ver = await (await s.get(f"http://127.0.0.1:{cdp_port}/json/version")).json()
        async with s.ws_connect(ver["webSocketDebuggerUrl"], max_msg_size=0) as bws:
            browser = Cdp(bws)
            tid = (await browser.call("Target.createTarget", url=f"http://127.0.0.1:{port}/"))["result"]["targetId"]
            tabs = await (await s.get(f"http://127.0.0.1:{cdp_port}/json")).json()
            tab = next(t for t in tabs if t["id"] == tid)
            seen: dict = {}
            obs = await s.ws_connect(f"http://127.0.0.1:{port}/ws", headers={"Origin": f"http://127.0.0.1:{port}"}, max_msg_size=0)

            async def observe():  # an observer page (never beats): the console's own heartbeat report (hbwatch, r3)
                async for msg in obs:
                    if msg.type == aiohttp.WSMsgType.TEXT and '"lease"' in msg.data:
                        m = json.loads(msg.data)
                        if m.get("t") == "lease":
                            seen.update(m)
            otask = asyncio.create_task(observe())
            async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as pws:
                page = Cdp(pws)
                await page.call("Page.enable")
                await asyncio.sleep(SETTLE_S)

                async def measure(name: str, secs: float, must_hold: bool, during=None, after=None) -> None:
                    t0 = time.monotonic()
                    vis = None
                    if during:
                        vis = await during()
                    left = secs - (time.monotonic() - t0)
                    if left > 0:
                        await asyncio.sleep(left)
                    if after:
                        await after()
                    await asyncio.sleep(0.3)  # the beat after the scenario ends is part of it
                    g = hb.gaps(t0, time.monotonic())
                    st = stats(g)
                    await asyncio.sleep(1.1)  # the next 1 Hz lease message: what the console itself reports
                    srv = (seen.get("hb") or {})
                    row = {"scenario": name, "must_hold": must_hold, "visibility": vis, **st,
                           "console_gate_worst_ms": (srv.get("gate") or {}).get("worst_ms"),
                           "console_loop_worst_ms": (srv.get("loop") or {}).get("worst_ms"),
                           "console_helper": srv.get("helper"), "gaps_ms": [round(x * 1e3) for x in g]}
                    rows.append(row)
                    flag = "" if not must_hold or not st["over_deadman"] else "   <-- WOULD STOP"
                    print(f"{name:52s} vis={str(vis):8s} beats={st['beats']:4d} max={st['max_ms']} ms p99={st['p99_ms']} ms "
                          f">{WARN_S * 1e3:.0f}ms:{st['over_warn']} >={DEADMAN_S * 1e3:.0f}ms:{st['over_deadman']} "
                          f"| console: worst {row['console_gate_worst_ms']} loop {row['console_loop_worst_ms']}{flag}", flush=True)

                vis_js = "document.visibilityState"
                await measure("tab in front", 10, True, during=lambda: page.ev(vis_js))

                async def long_task():
                    await page.ev("(() => { const e = performance.now() + 2000; while (performance.now() < e) {} ; return document.visibilityState })()")
                    return "visible"
                await measure("2 s long task on the page's main thread", 4, True, during=long_task)

                async def slow():
                    await page.call("Emulation.setCPUThrottlingRate", rate=6)
                    return await page.ev(vis_js)

                async def unslow():
                    await page.call("Emulation.setCPUThrottlingRate", rate=1)
                await measure("main thread 6x slower", 10, True, during=slow, after=unslow)

                other = {}

                async def cover():
                    other["id"] = (await browser.call("Target.createTarget", url="about:blank"))["result"]["targetId"]
                    await browser.call("Target.activateTarget", targetId=other["id"])
                    await asyncio.sleep(0.5)
                    return await page.ev(vis_js)

                async def uncover():
                    await browser.call("Target.closeTarget", targetId=other["id"])
                    await browser.call("Target.activateTarget", targetId=tid)
                await measure("another tab in front (console tab hidden)", 15, True, during=cover, after=uncover)

                win = (await browser.call("Browser.getWindowForTarget", targetId=tid)).get("result", {}).get("windowId")

                async def minimise():
                    r = await browser.call("Browser.setWindowBounds", windowId=win, bounds={"windowState": "minimized"})
                    await asyncio.sleep(0.5)
                    v = await page.ev(vis_js)
                    return v if "error" not in r else f"n/a:{r['error'].get('message', '')[:20]}"

                async def restore():
                    await browser.call("Browser.setWindowBounds", windowId=win, bounds={"windowState": "normal"})
                if win is not None:
                    await measure("window minimised", 15, True, during=minimise, after=restore)

                if long_s > 0:
                    await measure(f"another tab in front {long_s:.0f} s (intensive throttling after 5 min)", long_s, True,
                                  during=cover, after=uncover)

                def freezer(secs):
                    async def run():
                        await page.call("Page.setWebLifecycleState", state="frozen")
                        await asyncio.sleep(secs)
                        await page.call("Page.setWebLifecycleState", state="active")
                        return "frozen"
                    return run
                await measure("page frozen 1 s, no helper", 3, False, during=freezer(1.0))

                async def reload0():
                    await page.call("Page.reload", ignoreCache=False)
                    return "reload"
                await measure("page reloaded, no helper", 6, False, during=reload0)

                helper = subprocess.Popen(beater_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    await asyncio.sleep(2.0)
                    await measure("page frozen 1 s, helper on", 3, True, during=freezer(1.0))
                    await measure("page frozen 4 s, helper on (quiet > 3 s: must stop)", 6, False, during=freezer(4.0))
                    await measure("another tab in front, helper on", 10, True, during=cover, after=uncover)

                    async def reload():
                        await page.call("Page.reload", ignoreCache=False)
                        return "reload"
                    await measure("page reloaded, helper on", 6, True, during=reload)

                    async def leave():
                        await page.call("Page.navigate", url="about:blank")
                        return "closed"

                    async def back():
                        await page.call("Page.navigate", url=f"http://127.0.0.1:{port}/")
                        await asyncio.sleep(SETTLE_S)
                    await measure("console tab closed, helper on (must stop after 3 s)", 5, False, during=leave, after=back)
                finally:
                    helper.terminate()
                    helper.wait(5)

                async def sleep_browser():
                    os.killpg(os.getpgid(chrome.pid), signal.SIGSTOP)
                    await asyncio.sleep(1.5)
                    os.killpg(os.getpgid(chrome.pid), signal.SIGCONT)
                    return "asleep"
                await asyncio.sleep(2.0)
                await measure("browser stopped 1.5 s (laptop asleep: must stop)", 4, False, during=sleep_browser)
    otask.cancel()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--long", type=float, default=0.0, help="also hide the tab this many seconds (330: past Chrome's 5 min)")
    ap.add_argument("--json", help="write the rows here")
    a = ap.parse_args()
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    port, cdp, tmp = free_port(), free_port(), tempfile.mkdtemp(prefix="console_hb_")
    env = {**os.environ, "ROPLAY_GATE_DIR": tmp, "ROPLAY_ARM_STATUS": os.path.join(tmp, "arm_live.json")}
    con = subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.server", "--port", str(port), "--fake-feed",
                            "--data", tmp, "--log", os.path.join(tmp, "live.log")], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    beater = [sys.executable, "scripts/console_beater.py", "--url", f"ws://127.0.0.1:{port}/hb"]
    hb = HbFile(tmp)
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")

        async def go():
            hb.task = asyncio.create_task(hb.run())
            try:
                return await probe(port, cdp, hb, chrome, beater, a.long)
            finally:
                hb.task.cancel()
        rows = asyncio.run(go())
    finally:
        try:
            os.killpg(os.getpgid(chrome.pid), signal.SIGCONT)
        except OSError:
            pass
        chrome.terminate()
        con.terminate()
        chrome.wait(5)
        con.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    bad = [r for r in rows if r["must_hold"] and r["over_deadman"]]
    print(f"\n{len(bad)} scenario(s) that must hold would have stopped the robot")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
