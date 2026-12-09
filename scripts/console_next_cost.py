"""What a console page costs the console process (the Thor side's only per-page work), measured: the console's CPU
while one page is open in headless Chrome, per page -- v2 at /v2, v3 at /v3, the merged "next" at /next (and / since 12-09) -- against no
page at all. The same producers as scripts/console_v3_cost.py (live depth RZ16 while a view shows depth, the world
watcher while subscribed, the joints / frames pass-through) show up here as what they really cost together.

    bash scripts/console_v3_fake.sh 8873 &          # a console on fake live data (Mac)
    .venv/bin/python scripts/console_next_cost.py --port 8873 [--secs 30] [--thor-factor 3]

CPU is the console process's own (ps cputime, user + system), its children apart (the fake feed stands in for the
GDK feed: not representative of the Thor's). The Thor's cores are slower than this Mac's: --thor-factor scales
(default 3x, an estimate as in console_v3_cost.py, not a measurement). Bytes: what /v3/stats counted meanwhile.
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from console_v3_shots import CHROME, free_port, wait_http  # noqa: E402


def cputime(pid: int) -> float:
    """A process's CPU seconds so far (user + system)."""
    out = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    if not out:
        return 0.0
    m = re.match(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$", out)
    d, h, mi, s = m.groups()
    return int(d or 0) * 86400 + int(h or 0) * 3600 + int(mi) * 60 + float(s)


def children(pid: int):
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]


def console_pid(port: int) -> int:
    out = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
    if not out:
        raise SystemExit(f"nothing listens on {port}")
    return int(out[0])


def stats(port: int):
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/stats", timeout=2))
    except Exception:  # noqa: BLE001
        return {}


async def measure(port, cdp, pages, secs, warm):
    pid = console_pid(port)
    rows = []
    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            n = [0]

            async def call(method, **params):
                n[0] += 1
                await ws.send_json({"id": n[0], "method": method, "params": params})
                while True:
                    r = json.loads((await ws.receive()).data)
                    if r.get("id") == n[0]:
                        return r

            await call("Emulation.setDeviceMetricsOverride", width=1600, height=900, deviceScaleFactor=1, mobile=False)
            for name, path in pages:
                await call("Page.navigate", url="about:blank" if path is None else f"http://127.0.0.1:{port}{path}")
                await asyncio.sleep(warm)
                kids = children(pid)
                st0, c0, k0, t0 = stats(port), cputime(pid), sum(cputime(k) for k in kids), time.time()
                await asyncio.sleep(secs)
                st1, c1, k1, t1 = stats(port), cputime(pid), sum(cputime(k) for k in kids), time.time()
                dt = t1 - t0
                b = lambda st: sum(v.get("bytes", 0) for v in (st.get("producers") or {}).values())  # noqa: E731
                z = lambda st: (st.get("zdepth") or {})  # noqa: E731
                rows.append((name, (c1 - c0) / dt * 100, (k1 - k0) / dt * 100, (b(st1) - b(st0)) / dt / 1e3,
                             z(st1).get("frames", 0) - z(st0).get("frames", 0), dt))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--secs", type=float, default=30)
    ap.add_argument("--warm", type=float, default=8)
    ap.add_argument("--thor-factor", type=float, default=3.0)
    a = ap.parse_args()
    pages = [("no page (about:blank)", None), ("v2  /v2  (Operate, default panes)", "/v2#operate"), ("v3  /v3", "/v3"),
             ("next /next  Operate (strip open)", "/next#operate"), ("next /next  Setup", "/next#setup"),
             ("next /next  Navigation", "/next#navigation")]
    cdp, tmp = free_port(), tempfile.mkdtemp(prefix="console_next_cost_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{a.port}/next")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        rows = asyncio.run(measure(a.port, cdp, pages, a.secs, a.warm))
    finally:
        chrome.terminate()
        chrome.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    base = rows[0][1]
    print(f"console process CPU per open page (Mac, {a.secs:g} s each after {a.warm:g} s warm-up); Thor estimate x{a.thor_factor:g}\n")
    print(f"{'page':36s} {'Mac %core':>9s} {'over idle':>9s} {'Thor est.':>9s} {'v3 KB/s':>8s} {'RZ16 fr':>8s} {'fake feed %':>11s}")
    for name, cpu, kid, kbs, zf, dt in rows:
        print(f"{name:36s} {cpu:9.2f} {cpu - base:9.2f} {(cpu - base) * a.thor_factor:9.2f} {kbs:8.1f} {zf:8d} {kid:11.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
