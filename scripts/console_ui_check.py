"""Console layout check (Mac): headless Chrome against a console with the fake feed, at laptop sizes.

    .venv/bin/python scripts/console_ui_check.py            # checks every screen of the console; screenshots to /tmp/console_ui
    .venv/bin/python scripts/console_ui_check.py --out shots/
    .venv/bin/python scripts/console_ui_check.py --size 1024x700 --size 1280x720 --size 1440x900

Fails (exit 1) when, at any size: a top-bar control runs past the screen edge, Go live is off
screen, a pane is collapsed to nothing, or the page logged an error (an exception, console.error, or a
failed request). These are the 2026-12-01 bugs (Go live off the edge at 1280 wide, System tab cut off).
Starts its own console on a free port with --fake-feed and a throwaway data dir, so it never touches the
robot or a running console. Pages: Operate (also with the Layers menu, the read-outs, the map and a stage card open),
Setup (Advanced opened, every tab), System (every ramp step opened). Also: nothing drawn over the 3D world runs
outside it or over another read-out.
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
SIZES = [(1280, 720), (1440, 900)]
SCREENS = ["operate", "setup", "system", "factory"]

# what must be fully on screen, per screen
MEASURE = r"""(() => {
  const W = innerWidth, H = innerHeight, bad = [];
  const top = document.querySelector('header.top');
  for (const el of top.querySelectorAll(':scope > *')) {
    const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || !r.width) continue;
    if (r.right > W + 0.5 || r.left < -0.5) bad.push('top bar: ' + (el.textContent.trim().slice(0, 24) || el.className) + ' ends at ' + Math.round(r.right) + 'px of ' + W);
  }
  const go = document.querySelector('.golive, #golive');
  if (go && go.offsetParent) { const r = go.getBoundingClientRect(); if (r.right > W + 0.5 || r.bottom > H + 0.5) bad.push('Go live off screen at ' + Math.round(r.right) + ',' + Math.round(r.bottom)); }
  for (const p of document.querySelectorAll('.pane')) {
    if (!p.offsetParent) continue;
    const r = p.getBoundingClientRect();
    if (r.width < 120 || r.height < 120) bad.push('pane ' + (p.id || p.querySelector('h2')?.textContent) + ' is ' + Math.round(r.width) + 'x' + Math.round(r.height));
    if (r.right > W + 0.5) bad.push('pane ' + (p.id || '') + ' runs past the edge');
    for (const b of p.querySelectorAll('.ph button')) {  // a header control clipped by its own pane
      const q = b.getBoundingClientRect();
      if (b.offsetParent && q.width && q.right > r.right + 0.5) bad.push('pane ' + (p.id || '') + ': "' + b.textContent.trim() + '" clipped');
    }
  }
  // what is drawn over the 3D world stays inside it and off each other
  const world = document.querySelector('.world3');
  if (world && world.offsetParent) {
    const wr = world.getBoundingClientRect(), over = [...document.querySelectorAll('.wmenu, .hudline > *, .hudmore, .mmap, .mmbig, .wfoot > *')].filter(e => e.offsetParent);
    const box = e => e.getBoundingClientRect(), name = e => (e.className + '').split(' ')[0] + ' "' + e.textContent.trim().slice(0, 16) + '"';
    for (const e of over) { const r = box(e); if (r.left < wr.left - 0.5 || r.right > wr.right + 0.5 || r.top < wr.top - 0.5 || r.bottom > wr.bottom + 0.5) bad.push('in the world: ' + name(e) + ' runs outside it'); }
    const hit = (a, b) => a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1;
    const big = document.querySelector('.mmbig');
    for (let i = 0; i < over.length; i++) for (let j = i + 1; j < over.length; j++) {
      const a = over[i], b = over[j];
      if (a.contains(b) || b.contains(a) || a === big || b === big) continue;  // (the open map is a dialog over the rest)
      if (hit(box(a), box(b))) bad.push('in the world: ' + name(a) + ' overlaps ' + name(b));
    }
  }
  for (const el of document.querySelectorAll('.dpad, .dpad button, .strip3 .tile3')) {
    const r = el.getBoundingClientRect();
    if (el.offsetParent && (r.right > W + 0.5 || r.bottom > H + 0.5)) bad.push((el.className + '').split(' ')[0] + ' off screen');
  }
  return bad;
})()"""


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


async def check(port: int, cdp: int, pages, out: str) -> list:
    problems = []
    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            n = [0]
            errors = []

            async def call(method, **params):
                n[0] += 1
                i = n[0]
                await ws.send_json({"id": i, "method": method, "params": params})
                while True:
                    r = json.loads((await ws.receive()).data)
                    if r.get("method") == "Runtime.exceptionThrown":
                        errors.append(r["params"]["exceptionDetails"].get("exception", {}).get("description", "?")[:200])
                    elif r.get("method") == "Runtime.consoleAPICalled" and r["params"].get("type") == "error":
                        errors.append("console.error: " + " ".join(str(a.get("value", a.get("description", "")))
                                                                   for a in r["params"].get("args", []))[:200])
                    elif r.get("method") == "Log.entryAdded" and r["params"]["entry"].get("level") == "error":
                        e = r["params"]["entry"]
                        errors.append(f"{e.get('source')}: {e.get('text', '')[:160]} {e.get('url', '')}")
                    if r.get("id") == i:
                        return r

            await call("Runtime.enable")
            await call("Log.enable")
            for page in pages:
                for w, h in SIZES:
                    await call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                    tag = page.strip("/") or "console"
                    for scr in SCREENS:
                        errors.clear()
                        await call("Page.navigate", url=f"http://127.0.0.1:{port}{page}#{scr}")
                        await asyncio.sleep(4)
                        r = await call("Runtime.evaluate", expression=MEASURE, returnByValue=True)
                        bad = r["result"]["result"].get("value") or []
                        bad += [f"page error: {e}" for e in errors]
                        name = f"{tag}_{scr}_{w}x{h}"
                        shot = await call("Page.captureScreenshot", format="png")
                        with open(os.path.join(out, name + ".png"), "wb") as f:
                            f.write(base64.b64decode(shot["result"]["data"]))
                        print(f"{'FAIL' if bad else 'ok  '} {name}" + "".join(f"\n       {b}" for b in bad))
                        problems += [(name, b) for b in bad]
                        # every Setup tab
                        extra = []
                        if scr == "setup":  # Advanced opened, then every tab
                            await call("Runtime.evaluate", expression="document.querySelector('.side button.adv[aria-expanded=false]')?.click()")
                            await asyncio.sleep(0.5)
                            ntabs = (await call("Runtime.evaluate", expression="document.querySelectorAll('.side button:not(.adv)').length", returnByValue=True))["result"]["result"]["value"]
                            extra = [(f"setup_tab{i}", f"document.querySelectorAll('.side button:not(.adv)')[{i}].click()") for i in range(ntabs)]
                        key = "dispatchEvent(new KeyboardEvent('keydown',{key:'%s',bubbles:true}))"
                        if scr == "operate":  # the Layers menu, the read-outs open, the map open, a stage card (each closed again)
                            extra = [("operate_layers", "document.querySelector('.wmenu').click()"), ("operate_readouts", key % "Escape" + ";" + key % "i"),
                                     ("operate_map", key % "i" + ";" + key % "m"), ("operate_stage", key % "m" + ";" + key % "4"), ("operate_back", key % "Escape")]
                        if scr == "system":  # every ramp step opened: its tables and the note box
                            extra = [("ramp_open", "document.querySelectorAll('.ramp-row[aria-expanded=false]').forEach(b => b.click())")]
                        for sub, js in extra:
                            errors.clear()
                            await call("Runtime.evaluate", expression=js)
                            await asyncio.sleep(1.5)
                            r = await call("Runtime.evaluate", expression=MEASURE, returnByValue=True)
                            bad = (r["result"]["result"].get("value") or []) + [f"page error: {e}" for e in errors]
                            name = f"{tag}_{sub}_{w}x{h}"
                            shot = await call("Page.captureScreenshot", format="png")
                            with open(os.path.join(out, name + ".png"), "wb") as f:
                                f.write(base64.b64decode(shot["result"]["data"]))
                            print(f"{'FAIL' if bad else 'ok  '} {name}" + "".join(f"\n       {b}" for b in bad))
                            problems += [(name, b) for b in bad]
                        if scr == "system":  # close them again (the open set is kept per browser)
                            await call("Runtime.evaluate", expression="document.querySelectorAll('.ramp-row[aria-expanded=true]').forEach(b => b.click())")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", action="append", help="page path(s), default /")
    ap.add_argument("--out", default="/tmp/console_ui")
    ap.add_argument("--size", action="append", help="WxH, default 1280x720 and 1440x900")
    a = ap.parse_args()
    if a.size:
        SIZES[:] = [tuple(int(x) for x in z.split("x")) for z in a.size]
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    port, cdp, tmp = free_port(), free_port(), tempfile.mkdtemp(prefix="console_ui_")
    env = {**os.environ, "ROPLAY_GATE_DIR": tmp}  # its own motion gate: never the robot's or another console's
    cmd = ["--fake-feed", "--data", tmp, "--log", os.path.join(tmp, "live.log")]
    con = subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.server", "--port", str(port), *cmd], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        problems = asyncio.run(check(port, cdp, a.page or ["/"], a.out))
    finally:
        chrome.terminate()
        con.terminate()
        chrome.wait(5)
        con.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(problems)} problem(s); screenshots in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
