"""Console layout check (Mac): headless Chrome against a console with the fake feed, at laptop sizes.

    .venv/bin/python scripts/console_ui_check.py            # checks every screen of the console; screenshots to /tmp/console_ui
    .venv/bin/python scripts/console_ui_check.py --out shots/
    .venv/bin/python scripts/console_ui_check.py --size 1024x700 --size 1280x720 --size 1440x900
    .venv/bin/python scripts/console_ui_check.py --gates      # the chrome in each gate state (writes its own gate dir)
    .venv/bin/python scripts/console_ui_check.py --settings   # each Running-with chip opens its control (M2)
    .venv/bin/python scripts/console_ui_check.py --faults     # robot faults: chip, toast, ack, shelve, vendor log (M3)
    .venv/bin/python scripts/console_ui_check.py --clear      # ... then the guided Clear fault and contact ON (M4)
    .venv/bin/python scripts/console_ui_check.py --session    # the Session stepper through every flow state (M5)
    .venv/bin/python scripts/console_ui_check.py --skills     # Skills v2: robot defaults, custom, status matrix, hold to play (M6)
    .venv/bin/python scripts/console_ui_check.py --skillsets  # skill sets: Session drawer, add, not watched, refusal toast (M6b)
    .venv/bin/python scripts/console_ui_check.py --palette    # Cmd-K palette and the keymap with real key presses (M7)
    .venv/bin/python scripts/console_ui_check.py --live       # task-driven Live layouts, sticky refusal card, cameras (M8, fake_live)
    .venv/bin/python scripts/console_ui_check.py --heartbeat  # the dead-man's health before START: chip, frozen tab, helper (r3)
    .venv/bin/python scripts/console_ui_check.py --errors     # the console restarting / gone / after a deploy: banner + recovery (r3)

Fails (exit 1) when, at any size: a top-bar control runs past the screen edge, Go live is off
screen, a pane is collapsed to nothing, or the page logged an error (an exception, console.error, or a
failed request). These are the 2026-12-01 bugs (Go live off the edge at 1280 wide, System tab cut off).
--gates (plan console_redesign_1213 M1): the chrome in START / open / PAUSED / STOPPED, set by writing the console's
own gate dir; each must show the safety bar's A / B / C as rules.ts slotMode says (12-15: the old bar is back) and the
STOP button; then a refusal from a second page must show
as a toast on this one, and Activity must list it.
--settings (M2): each chip of the Running-with strip must open Robot -> Settings (or Session) with its control on
screen; then a setting is changed there and the strip must follow.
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
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.parse

import aiohttp

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

CHROMES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium",
           "/usr/bin/chromium-browser")
CHROME = os.environ.get("CONSOLE_CHROME") or next((c for c in CHROMES if os.path.exists(c)), CHROMES[0])
SIZES = [(1280, 720), (1440, 900)]
CHROME_CUTS: list = []  # chip text cut in a journey's screenshot (Cdp.shot): every mode fails on it
SCREENS = ["operate", "setup", "places", "runs", "system", "factory"]

# what must be fully on screen, per screen
CHIP_CUT_JS = r"""var CHIP_CUT = (top, W) => { const bad = [];
  // no chip text is cut (polish 12-14): a chip shows its longest whole-word form that fits (ui/useFit.tsx); an
  // ellipsis, a chip whose words run past it, or a chip past the row's end fails
  for (const el of top.querySelectorAll('.cx-chip, .cx-rc, .cx-arm, .cx-state, .sess, [data-fit], [data-fitbox], .cx-tx b, .cx-tx small')) {
    const cs = getComputedStyle(el);
    if (!el.offsetParent || cs.display === 'none') continue;
    const cut = el.scrollWidth > el.clientWidth + 1 && (cs.overflow !== 'visible' || cs.textOverflow === 'ellipsis' || el.hasAttribute('data-fitbox'));
    if (cut) bad.push('chip text cut: "' + el.textContent.trim().slice(0, 40) + '" (' + el.scrollWidth + ' > ' + el.clientWidth + 'px)');
  }
  for (const row of top.querySelectorAll('.cx-r1, .cx-r2, .cx-r3')) {
    if (row.scrollWidth > row.clientWidth + 1) bad.push('top bar row ' + row.className + ' overflows (' + row.scrollWidth + ' > ' + row.clientWidth + 'px)');
    const rr = row.getBoundingClientRect();
    for (const c of row.querySelectorAll('.cx-chip, .cx-rc, .cx-arm')) {
      const q = c.getBoundingClientRect();
      if (c.offsetParent && q.width && q.right > rr.right + 0.5) bad.push('chip past the row: "' + c.textContent.trim().slice(0, 30) + '"');
    }
  }
  return bad; };
"""

MEASURE = CHIP_CUT_JS + r"""(() => {
  const W = innerWidth, H = innerHeight, bad = [];
  const top = document.querySelector('header.cx');
  for (const el of top.querySelectorAll(':scope > div > *')) {
    const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || !r.width) continue;
    if (r.right > W + 0.5 || r.left < -0.5) bad.push('top bar: ' + (el.textContent.trim().slice(0, 24) || el.className) + ' ends at ' + Math.round(r.right) + 'px of ' + W);
  }
  bad.push(...CHIP_CUT(top, W));
  const go = document.querySelector('.golive, #golive');
  if (go && go.offsetParent) { const r = go.getBoundingClientRect(); if (r.right > W + 0.5 || r.bottom > H + 0.5) bad.push('Go live off screen at ' + Math.round(r.right) + ',' + Math.round(r.bottom)); }
  for (const p of document.querySelectorAll('.pane')) {
    if (!p.offsetParent) continue;
    const r = p.getBoundingClientRect();
    // a pane sized by its content (data-content-height: the fault list, short when the robot reports no fault) may be
    // short; it must still show its header and one line (polish 12-14 #3)
    const minH = p.hasAttribute('data-content-height') ? 64 : 120;
    if (r.width < 120 || r.height < minH) bad.push('pane ' + (p.id || p.querySelector('h2')?.textContent) + ' is ' + Math.round(r.width) + 'x' + Math.round(r.height));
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


# --gates: gate state -> what the chrome must show (rules.ts primaryAction: data-primary, or the PAUSE button live)
# the safety bar per gate state (rules.ts slotMode; the old A / B / C bar is back in the chrome since 12-15, so there is no
# single primary button any more): A (Space) / STOP-or-RESET (Esc / R: one button since 12-15, user "start/pause/resume,
# stop/reset, end") / C (E), "off" = greyed. No session runs here, so C stays off.
GATES = [("start", "start/reset/off"), ("open", "pause/stop/off"), ("pause", "resume/stop/off"), ("stop", "off/reset/off")]
CHROME_STATE = r"""(() => ({
  primary: [document.querySelector('.cx-slot[data-slot=A]')?.dataset.mode || '?',
            document.querySelector('.cx-stop')?.offsetParent ? 'stop' : (document.querySelector('.cx-slot[data-slot=B]')?.dataset.mode || '?'),
            document.querySelector('.cx-slot[data-slot=C]')?.dataset.mode || '?'].join('/'),
  buttons: document.querySelectorAll('.cx-stop, .cx-slot').length,
  state: document.querySelector('.cx-state b')?.textContent || '',
  toasts: [...document.querySelectorAll('.cx-toast b')].map(b => b.textContent),
  activity: [...document.querySelectorAll('.cx-ev')].map(e => e.textContent).slice(0, 5),
}))()"""


def set_gate(kind: str) -> None:
    """Write the console's own gate dir (ROPLAY_GATE_DIR is set before motion_gate is imported)."""
    from roplay.runtime.g2 import motion_gate as g

    if kind == "start":
        g.start("ui check: START")
    elif kind == "open":
        g.rearm()
        g.heartbeat()  # (the page's own heartbeat keeps it open from here)
    elif kind == "pause":
        g.pause("ui check: PAUSE")
    elif kind == "stop":
        g.stop("ui check: STOP")


async def check_gates(port: int, cdp: int, out: str) -> list:
    problems = []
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

            async def look(name):
                r = await call("Runtime.evaluate", expression=CHROME_STATE, returnByValue=True)
                shot = await call("Page.captureScreenshot", format="png")
                with open(os.path.join(out, name + ".png"), "wb") as f:
                    f.write(base64.b64decode(shot["result"]["data"]))
                return r["result"]["result"].get("value") or {}

            w, h = SIZES[0]
            await call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await call("Page.navigate", url=f"http://127.0.0.1:{port}/#operate")
            await asyncio.sleep(4)
            for kind, want in GATES:
                set_gate(kind)
                await asyncio.sleep(1.0)  # the gate loop: 10 Hz with a page open
                v = await look(f"gate_{kind}_{w}x{h}")
                ok = v.get("primary") == want and v.get("buttons") == 3
                print(f"{'ok  ' if ok else 'FAIL'} gate {kind}: safety bar {v.get('primary')} (want {want}), {v.get('buttons')} buttons (want 3), state {v.get('state')!r}")
                if not ok:
                    problems.append((f"gate_{kind}", f"safety bar {v.get('primary')}, want {want}"))
            set_gate("start")
            await asyncio.sleep(1.0)
            other = await s.ws_connect(f"http://127.0.0.1:{port}/ws")  # a second page: its refusal must reach this one
            await other.send_str(json.dumps({"cmd": "pause"}))
            await asyncio.sleep(1.0)
            v = await look(f"refusal_sticky_{w}x{h}")  # Live: the sticky card shows it, so no toast too (polish #4)
            card = (await call("Runtime.evaluate", expression="document.querySelector('.lv-ref b')?.textContent || ''", returnByValue=True))["result"]["result"].get("value")
            ok = "PAUSE refused" in (card or "") and not any("PAUSE refused" in t for t in v.get("toasts") or [])
            print(f"{'ok  ' if ok else 'FAIL'} Live: a second page's refusal is on the sticky card, not also a toast: card {card!r}, toasts {v.get('toasts')}")
            if not ok:
                problems.append(("sticky", "the second page's refusal is not on the sticky card, or toasted twice"))
            for scr in ("robot", "setup"):  # any other page: a toast, bottom-left, over no control (polish #5)
                await call("Page.navigate", url=f"http://127.0.0.1:{port}/#{scr}")
                await asyncio.sleep(3)
                await other.send_str(json.dumps({"cmd": "pause"}))
                await asyncio.sleep(1.0)
                v = await look(f"refusal_toast_{scr}_{w}x{h}")
                tv = (await call("Runtime.evaluate", expression=TOASTS_VS_PAGE, returnByValue=True))["result"]["result"].get("value") or {}
                ok = any("PAUSE refused" in t for t in v.get("toasts") or []) and not tv.get("covers")
                print(f"{'ok  ' if ok else 'FAIL'} {scr}: a second page's refusal shows here as a toast over no control: {v.get('toasts')} covers {tv.get('covers')}")
                if not ok:
                    problems.append(("toast", f"{scr}: no toast for the second page's refusal, or it covers {tv.get('covers')}"))
            await call("Runtime.evaluate", expression="dispatchEvent(new KeyboardEvent('keydown',{key:'`',bubbles:true}))")
            await asyncio.sleep(0.8)
            v = await look(f"activity_{w}x{h}")
            ok = any("PAUSE refused" in t for t in v.get("activity") or [])
            print(f"{'ok  ' if ok else 'FAIL'} Activity lists it: {v.get('activity')}")
            if not ok:
                problems.append(("activity", "the refusal is not in Activity"))
            await other.close()
    return problems


SETTINGS_CHIPS = r"""[...document.querySelectorAll('.cx-rc[data-chip]')].map(b => b.dataset.chip.slice(4))"""
CONTROL_SHOWN = r"""((key) => {
  const el = document.getElementById('set-' + key), r = el && el.getBoundingClientRect();
  return {hash: location.hash, found: !!el, onScreen: !!r && r.height > 0 && r.top < innerHeight && r.bottom > 0};
})"""


async def check_settings(port: int, cdp: int, out: str) -> list:
    problems = []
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

            async def ev(js):
                return (await call("Runtime.evaluate", expression=js, returnByValue=True))["result"]["result"].get("value")

            async def shot(name):
                r = await call("Page.captureScreenshot", format="png")
                with open(os.path.join(out, name + ".png"), "wb") as f:
                    f.write(base64.b64decode(r["result"]["data"]))

            w, h = SIZES[0]
            await call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await call("Page.navigate", url=f"http://127.0.0.1:{port}/#operate")
            await asyncio.sleep(4)
            await shot(f"strip_{w}x{h}")
            keys = await ev(SETTINGS_CHIPS) or []
            if not keys:
                problems.append(("strip", "no Running-with chips"))
            for k in keys:
                await ev(f"document.querySelector('.cx-rc[data-chip=\"run-{k}\"]').click()")
                await asyncio.sleep(0.8)
                if k == "who":  # the session picks: the Session page
                    v = await ev("location.hash")
                    ok = v == "#setup"
                    print(f"{'ok  ' if ok else 'FAIL'} chip {k}: {v}")
                else:
                    v = await ev(CONTROL_SHOWN + f"('{k}')") or {}
                    ok = v.get("hash", "").startswith("#robot/settings") and v.get("found") and v.get("onScreen")
                    print(f"{'ok  ' if ok else 'FAIL'} chip {k}: {v}")
                    await shot(f"chip_{k}_{w}x{h}")
                if not ok:
                    problems.append((f"chip {k}", str(v)))
            # change a setting on its control: the strip must follow (the robot's answer, not the page's guess)
            await ev("document.querySelector('.cx-rc[data-chip=\"run-nav_speed\"]').click()")
            await asyncio.sleep(0.8)
            before = await ev("document.querySelector('.cx-rc[data-chip=\"run-nav_speed\"]').textContent")
            await ev("[...document.querySelectorAll('#set-nav_speed .rs-seg button')].find(b => !b.classList.contains('on'))?.click()")
            await asyncio.sleep(1.5)
            after = await ev("document.querySelector('.cx-rc[data-chip=\"run-nav_speed\"]').textContent")
            ok = before != after
            print(f"{'ok  ' if ok else 'FAIL'} the strip follows a change: {before!r} -> {after!r}")
            await shot(f"settings_changed_{w}x{h}")
            if not ok:
                problems.append(("strip follows", f"{before} -> {after}"))
    return problems


PRI_JS = r"""var PRI = () => {
  // "the primary" as today's chrome shows it (12-15: the old A / B / C safety bar is back, no single primary button):
  // the fault link, the Session page's Start / Retry button, RESET when STOPPED, else slot A's mode (go / start / pause /
  // resume). Same ids as rules.ts primaryAction.
  const A = document.querySelector('.cx-slot[data-slot=A]'), B = document.querySelector('.cx-slot[data-slot=B]');
  const st = document.querySelector('.cx-state b')?.textContent || '';
  const f = document.querySelector('[data-chip=clear-fault]'), r = document.querySelector('[data-act=retry]'), s = document.querySelector('[data-act=start-session]');
  const pick = f ? ['clear_fault', f] : r ? ['retry', r] : s ? ['start_session', s] : /STOPPED/.test(st) && B?.dataset.mode === 'reset' ? ['reset', B]
    : A && A.dataset.mode !== 'off' ? [A.dataset.mode, A] : [null, null];
  return { id: pick[0], label: pick[1]?.textContent || '' };
};
"""

FAULT_STATE = PRI_JS + r"""(() => ({
  level: document.querySelector('.cx-faults')?.dataset.level || null,
  chip: document.querySelector('.cx-faults')?.textContent || '',
  primary: PRI().id,
  rows: [...document.querySelectorAll('.cx-fl-row')].map(r => r.dataset.fault + ' | ' + r.querySelector('.cx-fl-st')?.textContent),
  toasts: [...document.querySelectorAll('.cx-toast b')].map(b => b.textContent),
  drawer: !!document.querySelector('.cx-fdrawer'),
}))()"""
FAULT_JOINT = "joint:idx21_arm_l_joint1"


def vendor_log_fixture(d: str) -> None:
    """A vendor fault_manager log with one fault line from 10 minutes ago (what the page-open read must list)."""
    os.makedirs(d, exist_ok=True)
    t = time.time() - 600
    stamp = time.strftime("%m%d %H:%M:%S", time.localtime(t)) + ".000001"
    with open(os.path.join(d, "fault_manager.log.INFO.uicheck"), "w") as f:
        f.write(f"I{stamp}  4242 fault_manager.cpp:88] idx112_chassis_lwheel_front_joint2 fault code : 15\n")


class Cdp:
    """The one page of a headless Chrome, driven over its debugging socket."""

    def __init__(self, ws, out: str):
        self.ws, self.out, self.n = ws, out, 0

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send_json({"id": self.n, "method": method, "params": params})
        while True:
            r = json.loads((await self.ws.receive()).data)
            if r.get("id") == self.n:
                return r

    async def ev(self, js):
        return (await self.call("Runtime.evaluate", expression=js, returnByValue=True))["result"]["result"].get("value")

    async def shot(self, name):
        # measured after two frames: what is painted (a text change and its re-fit land in the same frame)
        r = await self.call("Runtime.evaluate", expression=CHIP_CUT_JS + "new Promise(ok => requestAnimationFrame(() => requestAnimationFrame("
                            "() => ok(CHIP_CUT(document.querySelector('header.cx'), innerWidth)))))", awaitPromise=True, returnByValue=True)
        cut = r["result"]["result"].get("value")
        if cut is None:  # (the check itself threw: say so, never pass silently)
            cut = ["the chip check did not run"]
        for b in cut or []:  # (polish 12-14: no chip cut in any state a journey passes through)
            print(f"FAIL {name}: {b}")
            CHROME_CUTS.append((name, b))
        r = await self.call("Page.captureScreenshot", format="png")
        with open(os.path.join(self.out, name + ".png"), "wb") as f:
            f.write(base64.b64decode(r["result"]["data"]))

    async def click(self, selector_js: str) -> bool:
        """A real mouse press and release at the middle of the element `selector_js` evaluates to (as a person clicks:
        pointer capture and all). `hold_s` > 0 keeps it pressed that long."""
        return await self.press(selector_js, 0.0)

    async def press(self, selector_js: str, hold_s: float) -> bool:
        r = await self.ev(f"(() => {{ const e = {selector_js}; if (!e) return null; const r = e.getBoundingClientRect(); "
                          f"return [r.left + r.width / 2, r.top + r.height / 2] }})()")
        if not r:
            return False
        x, y = r
        await self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        await self.call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
        if hold_s:
            await asyncio.sleep(hold_s)
        await self.call("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="left", clickCount=1)
        return True

    async def until(self, js, ok, timeout: float, step: float = 0.05):
        """Poll `js` until ok(value): (value, seconds it took) or (last value, None)."""
        t0 = time.monotonic()
        v = None
        while time.monotonic() - t0 < timeout:
            v = await self.ev(js)
            if ok(v):
                return v, time.monotonic() - t0
            await asyncio.sleep(step)
        return v, None


FAULT_CHIP_S = 1.0  # plan M3: a fault the robot reports is a red chip within 1 s (the feed reports health every 0.5 s)


async def check_faults(port: int, cdp: int, out: str, clear: bool = False) -> list:
    """M3: the vendor log read on page open; an injected fault -> red chip within FAULT_CHIP_S, toast, primary = Clear
    fault; acknowledge (steady red), shelve; a fault that comes and goes stays listed as gone-not-seen."""
    from roplay.runtime.g2 import vendor_faults as VF

    problems, vendor = [], VF.FakeVendor()

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            c.port = port
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#operate")
            v, _ = await c.until(FAULT_STATE, lambda v: v and v.get("level") == "gone", 8)
            want(v and v.get("level") == "gone", "the vendor log's fault (no page open then) is listed, gone-not-seen", v)
            await c.shot(f"faults_log_{w}x{h}")
            for _ in range(100):  # the fake feed starts with the page and writes a fresh fake robot: inject after that
                if "spec" in vendor.load():
                    break
                await asyncio.sleep(0.1)
            vendor.add([{"id": FAULT_JOINT, "code": 0xFF57, "at": time.time(), "dur": None}])
            v, dt = await c.until(FAULT_STATE, lambda v: v and v.get("level") == "alarm", 3)
            want(dt is not None and dt <= FAULT_CHIP_S, f"red chip within {FAULT_CHIP_S:.0f} s of the fault",
                 f"{dt if dt is None else round(dt, 2)} s, {v}")
            await asyncio.sleep(0.3)
            v = await c.ev(FAULT_STATE)
            want(any("ROBOT FAULT" in t for t in v.get("toasts") or []), "a fault toast", v.get("toasts"))
            want(v.get("primary") == "clear_fault", "the primary action is Clear fault", v.get("primary"))
            await c.shot(f"faults_alarm_{w}x{h}")
            await c.click("document.querySelector('[data-chip=clear-fault]')")
            await asyncio.sleep(0.5)
            v = await c.ev(FAULT_STATE)
            want(v.get("drawer"), "Clear fault opens the fault list", v.get("rows"))
            await c.shot(f"faults_drawer_{w}x{h}")
            await c.ev(f"document.querySelector('.cx-fl-row[data-fault=\"{FAULT_JOINT}\"] .cx-fix').click()")
            v, _ = await c.until(FAULT_STATE, lambda v: any(r.startswith(FAULT_JOINT) and "ACKED" in r for r in v.get("rows") or []), 2)
            row = next((r for r in v.get("rows") or [] if r.startswith(FAULT_JOINT)), "")
            want("ACKED" in row, "acknowledged: steady, still listed while the robot reports it", f"{v.get('level')} {row}")
            vendor.add([{"id": "gripper:right", "code": 3, "at": time.time(), "dur": 1.0}])  # comes and goes
            await asyncio.sleep(0.2)
            vendor.clear(VF.HAL_KINDS, now=time.time() + 1.2)  # (its clear lands after its cause: it goes by itself)
            v, _ = await c.until(FAULT_STATE, lambda v: any(r.startswith("gripper:right") and "GONE" in r for r in v.get("rows") or []), 4)
            want(any(r.startswith("gripper:right") and "GONE" in r for r in v.get("rows") or []),
                 "a fault that came and went stays listed until seen", v.get("rows"))
            log_row = "[...document.querySelectorAll('.cx-fl-row')].find(r => r.dataset.fault.startsWith('log:'))"
            await c.click(log_row + "?.querySelector('.cx-link')")
            await asyncio.sleep(0.2)
            await c.click(log_row + "?.querySelector('.cx-fix.still')")
            v, _ = await c.until(FAULT_STATE, lambda v: any(r.startswith("log:") and "SHELVED" in r for r in v.get("rows") or []), 2)
            want(any(r.startswith("log:") and "SHELVED" in r for r in v.get("rows") or []), "shelve (15 min)", v.get("rows"))
            await c.shot(f"faults_acked_shelved_{w}x{h}")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#robot/health")
            v, _ = await c.until("document.querySelectorAll('#faults .cx-fl-row').length", lambda n: (n or 0) >= 2, 8)
            want((v or 0) >= 2, "Robot -> Health lists the faults", v)
            await c.shot(f"faults_robot_health_{w}x{h}")
            if clear:
                problems += await check_clear(c, vendor, want, w, h)
    return problems


CLEAR_STATE = PRI_JS + r"""(() => ({
  checks: Object.fromEntries([...document.querySelectorAll('.cx-clr-checks li')].map(l => [l.dataset.check, l.className])),
  go: document.querySelector('[data-clear=go]')?.getAttribute('aria-disabled'),
  run: document.querySelector('.cx-clr-run')?.dataset.clearState || null,
  steps: [...document.querySelectorAll('.cx-clr-step')].map(s => s.dataset.step + ':' + s.className.split(' s-')[1]),
  primary: PRI().id,
  level: document.querySelector('.cx-faults')?.dataset.level || null,
}))()"""


CLEAR_ESTOP_S = 8


async def check_clear(c: "Cdp", vendor, want, w: int, h: int) -> list:
    """M4 on the fake robot: the 12-12 trip (e-stop held 4 s, a latched joint fault and a motion-control error); the
    checklist asks for STOP, then for the e-stop's release; the 1 s hold runs both clears with their read-backs; the
    faults go and the primary becomes RESET. Then contact detection ON from Robot -> Settings, read back."""
    from roplay.runtime.g2 import vendor_faults as VF

    # (the e-stop held CLEAR_ESTOP_S: long enough that it is still pressed when STOP is pressed on a busy desk -- 4 s
    # flaked here 12-14, the page and the fake feed taking ~4 s to show it)
    vendor.add(VF.parse_schedule(f"estop:left_arm@0+{CLEAR_ESTOP_S},{FAULT_JOINT}=0xFF22@0,mc=0x0103040000000002@0", time.time()))
    await c.call("Page.navigate", url=f"http://127.0.0.1:{c.port}/#operate")
    await asyncio.sleep(3)
    if not await c.ev("!!document.querySelector('.cx-fdrawer')"):  # (still open from the M3 part: a hash change keeps it)
        await c.click("document.querySelector('.cx-faults')")
    v, _ = await c.until(CLEAR_STATE, lambda v: v and (v.get("checks") or {}).get("stop") == "no", 3)
    want((v.get("checks") or {}).get("stop") == "no" and v.get("go") == "true", "clear: asks for STOP first (hold disabled)", v)
    await c.shot(f"clear_needs_stop_{w}x{h}")
    await c.click("document.querySelector('.cx-fix-stop')")
    v, _ = await c.until(CLEAR_STATE, lambda v: (v.get("checks") or {}).get("stop") == "ok", 2)
    want((v.get("checks") or {}).get("estop") == "no", "clear: then the e-stop must be released", v.get("checks"))
    await c.shot(f"clear_estop_held_{w}x{h}")
    v, _ = await c.until(CLEAR_STATE, lambda v: v.get("go") == "false", CLEAR_ESTOP_S + 4)
    want(v.get("go") == "false", "clear: ready once the e-stop is released", v)
    await c.press("document.querySelector('[data-clear=go]')", 1.3)
    v, _ = await c.until(CLEAR_STATE, lambda v: v.get("run") in ("done", "failed", "refused"), 10)
    want(v.get("run") == "done" and v.get("steps") == ["check:ok", "hal:ok", "hal_read:ok", "mc:ok", "mc_read:ok"],
         "clear: both clears ran, each read back", v)
    await c.shot(f"clear_done_{w}x{h}")
    v, _ = await c.until(CLEAR_STATE, lambda v: v.get("primary") == "reset", 3)
    want(v.get("primary") == "reset", "after the clear the primary is Reset to start pose (nothing moved)", v.get("primary"))
    await c.call("Page.navigate", url=f"http://127.0.0.1:{c.port}/#robot/settings/contact")
    await asyncio.sleep(1.5)
    await c.press("document.querySelector('[data-contact=on]')", 1.3)
    rd = "document.querySelector('#set-contact .rs-read')?.textContent || ''"
    v, _ = await c.until(rd, lambda t: (t or "").startswith("ON"), 6)
    want((v or "").startswith("ON"), "contact detection ON from the console, read back", v)
    strip, _ = await c.until("document.querySelector('[data-chip=run-contact]')?.textContent", lambda t: "ON" in (t or ""), 2)
    want("ON" in (strip or ""), "the Running-with strip follows", strip)
    await c.shot(f"contact_on_{w}x{h}")
    return []


SESSION_STATE = PRI_JS + r"""(() => ({
  steps: [...document.querySelectorAll('.ss-step')].map(s => s.dataset.step + ':' + ([...s.classList].find(c => c.startsWith('l-')) || '')),
  start: [...document.querySelectorAll('.ss-step[data-step=start] .ss-row')].map(r => r.dataset.row + ':' + ([...r.classList].find(c => c.startsWith('l-')) || '') + ':' + (r.querySelector('.ss-val')?.textContent || '')),
  primary: PRI().id,
  label: PRI().label,
  say: document.querySelector('.ss-step[data-step=start] .ss-say')?.textContent || '',
  sum: document.querySelector('.ss-step[data-step=start] .ss-sum')?.textContent || '',
}))()"""
SESSION_PICKS = {"go": {"scenario": "social"}, "arm": "twin", "persona": "mateo", "setuptab": "pre"}


async def check_session(port: int, cdp: int, out: str) -> list:
    """M5 on the fake console (--fake-voice, its voice failing at `arm` once): the stepper's four steps; Start session ->
    Starting (steps ticking) -> Error at the arm, primary = Retry from it -> the retry keeps RESET (the gate stayed at
    START) -> Ready (primary GO) -> hold GO -> Live."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
            await asyncio.sleep(0.5)
            for k, v in SESSION_PICKS.items():
                await c.ev(f"localStorage.setItem({json.dumps(k)}, {json.dumps(json.dumps(v))})")
            await c.call("Runtime.enable")
            await c.ev("location.reload()")
            await asyncio.sleep(1.0)
            v, _ = await c.until(SESSION_STATE, lambda v: v and len(v.get("steps") or []) == 4 and v.get("primary") == "start_session", 15)
            if not v or len(v.get("steps") or []) != 4:
                print("page says:", (await c.ev("document.body.innerText") or "")[:300])
            want(v and [x.split(":")[0] for x in v["steps"]] == ["robot", "who", "runs", "start"], "the four steps", v and v.get("steps"))
            want(v and v.get("primary") == "start_session", "primary: Start session", v and v.get("primary"))
            await c.shot(f"session_off_{w}x{h}")
            await c.click("document.querySelector('[data-row=scenario] .ss-fix')")
            await asyncio.sleep(0.6)
            sheet = await c.ev("document.querySelector('.ss-sheet')?.getAttribute('aria-label') || null")
            want(sheet == "Scenario", "the scenario opens as a side sheet beside the steps", sheet)
            await c.shot(f"session_sheet_{w}x{h}")
            await c.click("document.querySelector('.ss-sheethead .btn')")
            await c.click("document.querySelector('[data-act=start-session]')")
            v, _ = await c.until(SESSION_STATE, lambda v: "starting" in (v.get("sum") or ""), 4)
            want("starting" in (v.get("sum") or ""), "Starting: the steps tick", v.get("start"))
            await c.shot(f"session_starting_{w}x{h}")
            v, _ = await c.until(SESSION_STATE, lambda v: v.get("primary") == "retry", 10)
            want(v.get("primary") == "retry" and "Retry from" in v.get("label", ""), "Error at the arm: primary = Retry from it", v.get("label"))
            want(any(r.startswith("arm:l-bad") for r in v.get("start") or []), "the failed step is red with its why", v.get("start"))
            await c.shot(f"session_error_{w}x{h}")
            await c.click("document.querySelector('[data-act=retry]')")
            v, _ = await c.until(SESSION_STATE, lambda v: any(r.startswith("reset:") and "kept" in r for r in v.get("start") or []), 4)
            want(any(r.startswith("reset:") and "kept" in r for r in v.get("start") or []), "the retry keeps RESET (gate stayed at START)", v.get("start"))
            await c.shot(f"session_retry_{w}x{h}")
            v, _ = await c.until(SESSION_STATE, lambda v: v.get("primary") == "go", 10)
            want(v.get("primary") == "go", "Ready: primary = GO", v.get("label"))
            want("attempt 2" in (v.get("sum") or "") or "earlier attempt" in await c.ev("document.querySelector('.ss-att')?.textContent || ''"),
                 "the failed attempt is kept beside the retry", v.get("sum"))
            await c.shot(f"session_ready_{w}x{h}")
            await c.press("document.querySelector('.cx-slot[data-slot=A][data-mode=go]')", 1.3)
            v, _ = await c.until(SESSION_STATE, lambda v: "PAUSE" in (v.get("label") or ""), 6)
            want("PAUSE" in (v.get("label") or ""), "hold GO: Live, on Operate (primary = Pause)", v.get("label"))
            on = await c.ev("location.hash")
            want(on.startswith("#live"), "after GO the page goes to Live (#live; #operate still opens it)", on)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
            await asyncio.sleep(0.8)
            await c.shot(f"session_live_{w}x{h}")
            m = await c.ev(MEASURE)
            want(not m, "nothing off screen on the Session page", m)
    return problems


SKILLS_STATE = r"""(() => ({
  status: [...document.querySelectorAll('.bz-bench-panel .bz-bench-box')].find(b => b.querySelector('h4')?.textContent.startsWith('STATUS'))?.innerText || null,
  custom: document.querySelector('[data-custom]')?.dataset.custom || null,
  customText: document.querySelector('[data-custom]')?.textContent || '',
  play: document.querySelector('[data-play=robot]')?.getAttribute('aria-disabled') || null,
  tick: !!document.querySelector('.bz-bench-tools input[type=checkbox]'),
  clear: [...document.querySelectorAll('.bz-bench-panel button')].some(b => /Clear for the robot|Take back/.test(b.textContent)),
  matrix: [...document.querySelectorAll('[data-matrix]')].map(m => m.dataset.matrix + ': ' + m.textContent),
  state: document.querySelector('.bz-bench-state')?.textContent || '',
}))()"""


# a gesture's detail as /bench/skill answers it, for a desk where the twin model can't be built (the detail needs it):
# the page's own logic (what the robot uses now, custom, the hold) is what --skills checks; the server side is pytest's
SKILL_FIXTURE = r"""(() => { const real = window.fetch; window.fetch = async (u, o) => {
  const url = String(u); const m = url.match(/\/bench\/skill\/(.+)$/);
  if (!m) return real(u, o);
  const r = await real(u, o); if (r.ok) return r;
  const id = decodeURIComponent(m[1]);
  const info = { joints: ['idx21_arm_l_joint1'], peaks: { vel: [0.2], acc: 0.4, link: 0.1 }, time_scale: 1, duration_s: 4,
    tape_class: 'near', classes: [], robot_class: 'near', saved_speed_rad_s: 0.3, track_limit_rad_s: {} };
  return new Response(JSON.stringify({ id, name: id.split('/').pop(), source: 'fixture', file: '', kind: 'gesture', group: 'gestures',
    runnable: true, error: null, params: {}, speed_info: info }), { status: 200, headers: { 'Content-Type': 'application/json' } }) } })()"""


def seed_rehearsal(data: str, skill: str, name: str) -> None:
    """A finished, passing twin rehearsal of `skill` as the bench keeps it on disk (bench.py save_run)."""
    import uuid

    d = os.path.join(data, "bench", "runs")
    os.makedirs(d, exist_ok=True)
    rid = uuid.uuid4().hex[:12]
    meta = {"id": rid, "mode": "run", "spec": {"skill": skill, "scene": "open", "start": "robot", "speed_class": "near"},
            "key": "uicheck", "file": None, "digest": None, "state": "done", "progress": {},
            "result": {"verdict": "pass", "ran": True, "name": name, "kind": "gesture", "timing": {}},
            "error": None, "started": time.time() - 30, "ended": time.time() - 20, "plan": None}
    with open(os.path.join(d, rid + ".json"), "w") as f:
        json.dump(meta, f)
    with open(os.path.join(d, rid + ".frames.json"), "w") as f:
        json.dump({"scene": None, "frames": {"time": [], "q": [], "base": [], "b": []}}, f)


async def check_skills(port: int, cdp: int, out: str, restart=None, data: str = "") -> list:
    """M6 on the fake console: the first skill opens at what the robot uses now (no 'custom'), with its status box; Play
    is a 1 s hold (no tick, no clear step); a speed change marks it custom and 'back' undoes it. Then a rehearsal kept on
    disk is seeded, the console RESTARTED, and the list's matrix row must show it (rehearsals persist)."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await c.call("Page.enable")
            r = await c.call("Page.addScriptToEvaluateOnNewDocument", source=SKILL_FIXTURE)
            if "error" in r:
                print("fixture not installed:", r["error"])
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#skills")
            v, _ = await c.until(SKILLS_STATE, lambda v: v and v.get("status") and v.get("custom"), 60, 0.5)
            if not v or not v.get("custom"):
                print("fetch:", (await c.ev("String(window.fetch).slice(0, 60)")), "| what happened:",
                      (await c.ev("document.querySelector('.bz-bench-panel')?.innerText.slice(0, 400)")))
            want(v and v.get("status"), "the status box for the robot now", (v or {}).get("status"))
            want(v and v.get("custom") == "no", "it opens at what the robot uses now", (v or {}).get("customText"))
            want(v and not v.get("tick") and not v.get("clear"), "no 'space is clear' tick, no clear step", v)
            want(v and v.get("play") is not None, "Play on robot is a hold button (blocked until every check passes)", (v or {}).get("play"))
            await c.shot(f"skills_robot_defaults_{w}x{h}")
            await c.ev("document.querySelector('.bz-bench-adv').open = true")
            await c.ev("""(() => { const r = document.querySelector('.bz-bench-speed input[type=range]'); if (!r) return;
              const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set; set.call(r, String(+r.min + 0.1));
              r.dispatchEvent(new Event('input', { bubbles: true })) })()""")
            v, _ = await c.until(SKILLS_STATE, lambda v: v.get("custom") == "yes", 3)
            want(v.get("custom") == "yes" and "speed" in v.get("customText", ""), "a speed change: custom, not what the session uses", v.get("customText"))
            await c.shot(f"skills_custom_{w}x{h}")
            await c.click("document.querySelector('[data-custom] .bz-link')")
            v, _ = await c.until(SKILLS_STATE, lambda v: v.get("custom") == "no", 3)
            want(v.get("custom") == "no", "back to what the robot uses", v.get("customText"))
            if restart is not None:
                cat = await (await s.get(f"http://127.0.0.1:{port}/bench/skills")).json()
                e = next(x for x in cat["entries"] if x.get("twin") and x["kind"] == "gesture")
                seed_rehearsal(data, e["skill"] or e["id"], e["name"])
                restart()
                await c.call("Page.reload")
                v, dt = await c.until(SKILLS_STATE, lambda v: any(m.startswith(e["name"] + ": robot passed") for m in v.get("matrix") or []), 60, 0.5)
                want(dt is not None, "a rehearsal kept on disk shows in the matrix after a console restart",
                     [m for m in v.get("matrix") or [] if m.startswith(e["name"])])
                await c.shot(f"skills_matrix_{w}x{h}")
    return problems


SETS_STATE = r"""(() => ({
  row: document.querySelector('[data-row=skills] .ss-val')?.textContent || null,
  sheet: document.querySelector('.ss-sheet')?.getAttribute('aria-label') || null,
  cards: Object.fromEntries([...document.querySelectorAll('.ss-card')].map(c => [c.dataset.skill, c.className.split(' s-')[1]?.split(' ')[0] + (c.querySelector('.ss-unw') ? ' unwatched' : '')])),
  picked: document.querySelector('.ss-pick')?.dataset.picked || null,
  toasts: [...document.querySelectorAll('.cx-toast')].map(t => t.textContent),
}))()"""


async def check_skillsets(port: int, cdp: int, out: str, log_path: str) -> list:
    """M6b on the fake console: Session -> the Skills row counts the persona x scenario set; its drawer opens beside the
    steps with cards by state; adding a skill the persona removed (before its preview played to the end) makes it in
    and marks it "not watched"; Skills shows the reverse link; a call the voice session refused (its log line) is a
    toast on every page whose fix opens the drawer."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
            await asyncio.sleep(0.5)
            for k, v in SESSION_PICKS.items():
                await c.ev(f"localStorage.setItem({json.dumps(k)}, {json.dumps(json.dumps(v))})")
            await c.ev("location.reload()")
            v, _ = await c.until(SETS_STATE, lambda v: v and v.get("row") and "gestures" in v["row"], 15)
            # (the safe default's 5 gestures: `rest` needs a saved start pose, and the nav tools are off here: both
            # "unavailable now")
            want(v and "4 gestures" in (v.get("row") or "") and "removed by Mateo" in (v.get("row") or ""),
                 "the Skills row: the safe default's gestures, the rest removed by the persona", (v or {}).get("row"))
            await c.click("document.querySelector('[data-row=skills] .ss-fix')")
            v, _ = await c.until(SETS_STATE, lambda v: v.get("sheet") == "Skills" and v.get("cards"), 8)
            want(v.get("sheet") == "Skills", "the drawer opens beside the steps", v.get("sheet"))
            want(v["cards"].get("gesture:gangnam") == "removed_by_persona" and v["cards"].get("gesture:wave") == "in",
                 "cards by state (in / removed by the persona)", {k: v["cards"].get(k) for k in ("gesture:wave", "gesture:gangnam", "tool:act")})
            await c.click("document.querySelector('.ss-card[data-skill=\"gesture:gangnam\"]')")
            await asyncio.sleep(1.0)
            await c.shot(f"skillsets_drawer_{w}x{h}")
            await c.click("document.querySelector('.ss-pick [data-side=persona]')")
            v, _ = await c.until(SETS_STATE, lambda v: (v.get("cards") or {}).get("gesture:gangnam", "").startswith("in"), 5)
            want(v["cards"].get("gesture:gangnam") == "in unwatched", "Add: in the set, marked not watched", v["cards"].get("gesture:gangnam"))
            v, _ = await c.until(SETS_STATE, lambda v: "5 gestures" in (v.get("row") or ""), 3)
            want("5 gestures" in (v.get("row") or ""), "the Skills row follows", v.get("row"))
            await c.shot(f"skillsets_added_{w}x{h}")
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(log_path, "a") as f:  # (a new log's first lines are history to the console, not live: one first)
                f.write(f"{ts},400 [voice] lag     ui check\n")
            await asyncio.sleep(0.5)
            with open(log_path, "a") as f:
                f.write(f'{ts},500 [voice] skillset {{"refused": "gesture:shake_head", "side": "persona", "tool": "act", '
                        f'"why": "shake_head is not in mateo\'s skill set"}}\n')
            v, _ = await c.until(SETS_STATE, lambda v: any("shake_head" in t for t in v.get("toasts") or []), 5)
            want(any("shake_head" in t and "Add shake_head" in t for t in v.get("toasts") or []),
                 "an out-of-set call is a toast with its fix", v.get("toasts"))
            await c.shot(f"skillsets_refusal_{w}x{h}")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#skills")
            await c.call("Page.enable")
            row, _ = await c.until("[...document.querySelectorAll('.bz-bench-row')].find(r => r.textContent.startsWith('in sets'))?.textContent || ''",
                                   lambda t: "persona" in (t or ""), 40, 0.5)
            want("persona" in (row or "") and "social" in (row or ""), "Skills: the reverse link (which sets have it)", row)
            await c.shot(f"skillsets_reverse_{w}x{h}")
    return problems


PALETTE_STATE = r"""(() => {
  const stop = document.querySelector('.cx-stop'), r = stop && stop.getBoundingClientRect();
  const at = r && document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
  return {
    open: !!document.querySelector('.pk'), hash: location.hash,
    sel: document.querySelector('.pk-i[data-selected=true]')?.dataset.action || null,
    selHold: !!document.querySelector('.pk-i[data-selected=true] .pk-hold'),
    items: [...document.querySelectorAll('.pk-i')].map(i => i.dataset.action),
    danger: [...document.querySelectorAll('.pk-danger .pk-i')].map(i => i.dataset.action),
    foot: document.querySelector('.pk-foot')?.textContent || '',
    stopClickable: !!at && (at === stop || stop.contains(at)),
    toasts: [...document.querySelectorAll('.cx-toast')].map(t => t.textContent),
  };
})()"""
KEYS_CDP = {"Enter": ("Enter", "Enter", 13), "Escape": ("Escape", "Escape", 27), " ": (" ", "Space", 32)}


async def key(c: "Cdp", k: str, hold_s: float = 0.0, ctrl: bool = False) -> None:
    """A real key press (CDP Input.dispatchKeyEvent: the page sees trusted keydown / keyup, as from a keyboard)."""
    name, code, vk = KEYS_CDP[k] if k in KEYS_CDP else (k, "Key" + k.upper(), ord(k.upper()))
    mods = 2 if ctrl else 0
    text = {} if ctrl or len(k) > 1 else {"text": k}
    await c.call("Input.dispatchKeyEvent", type="keyDown", key=name, code=code, windowsVirtualKeyCode=vk, modifiers=mods, **text)
    if hold_s:
        await asyncio.sleep(hold_s)
    await c.call("Input.dispatchKeyEvent", type="keyUp", key=name, code=code, windowsVirtualKeyCode=vk, modifiers=mods)


async def check_palette(port: int, cdp: int, out: str) -> list:
    """M7 with real key presses: Ctrl-K opens the palette under the chrome (STOP still clickable); a robot-motion action
    (RESET) sends NOTHING on a tap of Enter and is sent only after a 1 s hold (seen by a second page as the command
    event); a rehearsed skill's Play is a held skill_play that the robot checks (its refusal is a toast); a page and a
    setting open from it; Esc at a still START closes it and sends no STOP; the page keys L / O / K / S / Y."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            set_gate("start")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#operate")
            await asyncio.sleep(4)
            other = await s.ws_connect(f"http://127.0.0.1:{port}/ws")  # a second page: it sees every command event
            seen: list = []

            async def listen():
                async for m in other:
                    try:
                        d = json.loads(m.data)
                    except (TypeError, ValueError):
                        continue
                    for e in (d.get("events") or []) if d.get("t") == "hello" else [d] if d.get("t") == "event" else []:
                        if e.get("kind") in ("command", "refusal"):
                            seen.append((e["kind"], e.get("cmd"), e.get("source"), e.get("why")))
            lt = asyncio.create_task(listen())
            await asyncio.sleep(0.5)
            seen.clear()
            await key(c, "k", ctrl=True)
            v, _ = await c.until(PALETTE_STATE, lambda v: v.get("open"), 2)
            want(v.get("open"), "Ctrl-K opens the palette", v.get("items", [])[:6])
            want(v.get("stopClickable"), "the chrome's STOP stays visible and clickable over the palette", v.get("stopClickable"))
            want(v.get("danger") and all(x.startswith(("slot-", "start_session", "retry", "play:", "nav_go:", "nav_follow")) for x in v.get("danger")),
                 "the danger zone holds only the motion holds", v.get("danger"))
            await c.shot(f"palette_open_{w}x{h}")
            await c.call("Input.insertText", text="reset")
            v, _ = await c.until(PALETTE_STATE, lambda v: v.get("sel") == "slot-B", 2)
            want(v.get("sel") == "slot-B" and v.get("selHold"), "typing 'reset' picks RESET, marked hold", (v.get("sel"), v.get("foot")))
            await c.shot(f"palette_reset_{w}x{h}")
            await key(c, "Enter", 0.15)
            await asyncio.sleep(0.6)
            v = await c.ev(PALETTE_STATE)
            sent = [x for x in seen if x[:2] == ("command", "reset")]
            want(not sent and v.get("open") and "nothing was sent" in v.get("foot", ""), "a tap of Enter on RESET sends nothing", (sent, v.get("foot")))
            await key(c, "Enter", 1.3)
            await asyncio.sleep(0.8)
            v = await c.ev(PALETTE_STATE)
            sent = [x for x in seen if x[:2] == ("command", "reset")]
            want(bool(sent) and not v.get("open"), "holding Enter 1 s sends RESET (the robot's command event) and closes", (sent, v.get("open")))
            await asyncio.sleep(3)  # (the fake RESET: back at START)
            set_gate("start")
            await asyncio.sleep(1.0)
            seen.clear()
            await key(c, "k", ctrl=True)
            await c.until(PALETTE_STATE, lambda v: v.get("open"), 2)
            await c.call("Input.insertText", text="play")
            v, _ = await c.until(PALETTE_STATE, lambda v: (v.get("sel") or "").startswith("play:"), 3)
            want((v.get("sel") or "").startswith("play:") and v.get("selHold"), "a rehearsed skill: Play on the robot, a hold", (v.get("sel"), v.get("foot")))
            await c.shot(f"palette_play_{w}x{h}")
            if not (v.get("sel") or "").startswith("play:"):
                print("  /bench/status:", json.dumps(await (await s.get(f"http://127.0.0.1:{port}/bench/status")).json())[:600])
            if (v.get("sel") or "").startswith("play:"):
                await key(c, "Enter", 1.3)
                await asyncio.sleep(2.0)
                v = await c.ev(PALETTE_STATE)
                played = [x for x in seen if x[1] == "skill_play"]
                want(any(x[0] == "command" for x in played), "the held Play reaches the robot as skill_play", played)
                want(any(x[0] == "refusal" for x in played) or not any(x[0] == "refusal" for x in seen),
                     "the robot checks it (here: its refusal, seen by every page)", played)
                await c.shot(f"palette_play_checked_{w}x{h}")
            await key(c, "Escape")
            seen.clear()
            await key(c, "k", ctrl=True)
            await c.until(PALETTE_STATE, lambda v: v.get("open"), 2)
            await key(c, "Escape")
            await asyncio.sleep(0.5)
            v = await c.ev(PALETTE_STATE)
            want(not v.get("open") and not [x for x in seen if x[1] == "stop"], "Esc at a still START closes it and sends no STOP", seen)
            await key(c, "k", ctrl=True)
            await c.until(PALETTE_STATE, lambda v: v.get("open"), 2)
            await c.call("Input.insertText", text="skill sets")
            await asyncio.sleep(0.3)
            await key(c, "Enter")
            v, _ = await c.until(PALETTE_STATE, lambda v: v.get("hash", "").startswith("#setup"), 3)
            want(v.get("hash", "").startswith("#setup") and not v.get("open"), "a page opens from it (Session → Skill sets)", v.get("hash"))
            await key(c, "k", ctrl=True)
            await c.until(PALETTE_STATE, lambda v: v.get("open"), 2)
            await c.call("Input.insertText", text="setting speed")
            await asyncio.sleep(0.3)
            await key(c, "Enter")
            await asyncio.sleep(1.0)
            ctl = await c.ev(CONTROL_SHOWN + "('speed')")
            want(ctl and ctl.get("onScreen"), "a setting opens its one control (Robot → Settings)", ctl)
            for k, want_hash in (("l", "#live"), ("k", "#skills"), ("s", "#setup"), ("o", "#live"), ("y", "#robot")):
                await c.ev("document.activeElement && document.activeElement.blur()")
                await key(c, k)
                v, _ = await c.until(PALETTE_STATE, lambda v: v.get("hash", "").startswith(want_hash), 3)
                want(v.get("hash", "").startswith(want_hash), f"key {k.upper()} opens {want_hash}", v.get("hash"))
            lt.cancel()
            await other.close()
    return problems


LIVE_STATE = r"""(() => {
  const lv = document.querySelector('.lv');
  return lv ? {
    layout: lv.dataset.layout, auto: lv.dataset.auto, pinned: lv.dataset.pinned,
    task: document.querySelector('.lv-card')?.dataset.task || null,
    why: document.querySelector('.lv-why')?.textContent || '',
    pin: document.querySelector('.lv-pin')?.textContent || '',
    cams: document.querySelector('.strip3')?.dataset.cams || null,
    pipeline: !!document.querySelector('.pipe3'),
    refusal: document.querySelector('.lv-ref')?.textContent || null,
    refusalFix: document.querySelector('.lv-ref .cx-fix')?.textContent || null,
    card: document.querySelector('.lv-card')?.innerText || '',
    toasts: [...document.querySelectorAll('.cx-toast')].map(t => t.textContent),
    world: (() => { const w = document.querySelector('.world3'); return w ? Math.round(w.getBoundingClientRect().width) : 0 })(),
  } : null;
})()"""


def voice_line(log_path: str, msg: str) -> None:
    """One voice-loop log line, as the voice process writes it (voicelog.parse reads it)."""
    t = time.time()
    with open(log_path, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f",{int(t % 1 * 1e3):03d} {msg}\n")


# polish 12-14 #4 / #5: a refusal shown on the sticky card is not toasted too; no toast covers a control
TOASTS_VS_PAGE = r"""(() => {
  const ts = [...document.querySelectorAll('.cx-toast')].filter(t => t.offsetParent);
  const card = document.querySelector('.lv-ref b')?.textContent || null;
  const dup = !!card && ts.some(t => t.querySelector('b')?.textContent === card);
  const hit = (a, b) => a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1;
  const covers = [];
  for (const el of document.querySelectorAll('button, input, select, textarea, a[href], [role=button], .dpad, .mmap')) {
    if (!el.offsetParent || el.closest('.cx-toasts')) continue;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    for (const t of ts) if (hit(r, t.getBoundingClientRect())) covers.push((el.className + '').split(' ')[0] + ' "' + el.textContent.trim().slice(0, 20) + '"');
  }
  const w = document.querySelector('[data-toast-dock]')?.getBoundingClientRect();
  const inWorld = !!w && ts.every(t => { const r = t.getBoundingClientRect(); return r.left >= w.left && r.right <= w.right && r.top >= w.top && r.bottom <= w.bottom; });
  return { toasts: ts.length, card, dup, covers, inWorld };
})()"""


async def check_live(port: int, cdp: int, out: str, log_path: str, start_fake) -> list:
    """M8 with fake_live: no session and nothing running -> the next session's layout (Talk for fast food); fake_live's
    refused and failed voice tools -> a sticky refusal card with its fix (and a toast); its fetch -> the Pick layout
    (pipeline strip, all three cameras asked for); an `act` tool -> Gesture, held a moment after it ends; a pin ->
    pinned, saying what the task would show, kept across a reload; Auto again; the card clears on this page's next
    action. The world pane is never remounted on a layout change (its width changes, the element stays)."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            set_gate("start")
            # (the console reads a log it first opens as history, never as news: open it first, so fake_live's lines are new)
            voice_line(log_path, "[voice] ui check: the log is open")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#live")
            v, _ = await c.until(LIVE_STATE, lambda v: v and v.get("layout"), 10, 0.2)
            want(v and v["task"] == "idle" and v["layout"] == "talk" and v["cams"] == "head",
                 "nothing running: no task, the next session's layout (fast food: Talk), the head camera only", v)
            await c.shot(f"live_idle_{w}x{h}")
            await c.ev("document.querySelector('.world3').dataset.mark = 'same'")
            start_fake()
            v, dt = await c.until(LIVE_STATE, lambda v: v and v.get("refusal"), 10, 0.2)
            want(dt is not None and "fetch(item=cup) refused" in (v.get("refusal") or "") and v.get("refusalFix"),
                 "a refused voice tool: a sticky refusal card with its fix", (v.get("refusal"), v.get("refusalFix")))
            v, dt = await c.until(LIVE_STATE, lambda v: v and v.get("layout") == "pick", 30, 0.2)
            want(dt is not None and v["task"] == "pick" and v["cams"] == "head,left,right" and v["pipeline"],
                 "fake_live's fetch: the Pick layout, the pipeline strip, all three cameras", {k: v.get(k) for k in ("layout", "task", "cams", "pipeline", "why")})
            want(await c.ev("document.querySelector('.world3')?.dataset.mark") == "same", "the world pane was not remounted", "")
            await c.shot(f"live_pick_{w}x{h}")
            tv = await c.ev(TOASTS_VS_PAGE)
            want(not tv["dup"], "the sticky card's refusal is not also a toast (polish #4)", tv)
            want(not tv["covers"], "no toast covers a control (polish #5)", tv["covers"])
            want(tv["toasts"] == 0 or tv["inWorld"], "toasts sit inside the world pane", tv)
            voice_line(log_path, "[voice] tool    act(clip=wave) started")
            v, dt = await c.until(LIVE_STATE, lambda v: v and v.get("layout") == "gesture", 3, 0.1)
            want(dt is not None and v["task"] == "gesture" and v["cams"] == "head", "an act tool: the Gesture layout", {k: v.get(k) for k in ("layout", "task", "cams", "why")})
            await c.shot(f"live_gesture_{w}x{h}")
            voice_line(log_path, "[voice] tool    act(clip=wave) done in 1.2 s")
            await asyncio.sleep(1.5)
            v = await c.ev(LIVE_STATE)
            want(v["layout"] == "gesture" and "holding gesture" in v["why"], "the gesture layout is held a moment after it ends (no flicker)", v["why"])
            await c.click("document.querySelector('[data-layout-btn=talk]')")
            v, _ = await c.until(LIVE_STATE, lambda v: v and v.get("pinned") == "yes", 2)
            want(v["layout"] == "talk" and "the task would show" in v["pin"], "a pin: Talk, and it says what the task would show", v["pin"])
            await c.shot(f"live_pinned_{w}x{h}")
            await c.call("Page.reload")
            v, _ = await c.until(LIVE_STATE, lambda v: v and v.get("layout"), 10, 0.2)
            want(v and v["pinned"] == "yes" and v["layout"] == "talk", "the pin is kept across a reload (per laptop)", v and v.get("pin"))
            await c.click("document.querySelector('[data-layout-btn=auto]')")
            v, _ = await c.until(LIVE_STATE, lambda v: v and v.get("pinned") == "no", 2)
            want(v["pinned"] == "no", "Auto: the task sets it again", (v["layout"], v["auto"]))
            v = await c.ev(LIVE_STATE)
            want(bool(v.get("refusal")), "the refusal card is still there after a reload (no action yet)", v.get("refusal"))
            await key(c, "k", ctrl=True)
            await c.until(PALETTE_STATE, lambda v: v.get("open"), 3)
            await c.call("Input.insertText", text="control")
            pv, _ = await c.until(PALETTE_STATE, lambda v: (v.get("sel") or "").startswith("lease_"), 3)
            await key(c, "Enter")
            v, dt = await c.until(LIVE_STATE, lambda v: v and not v.get("refusal"), 3)
            if dt is None:
                print("  palette before Enter:", pv.get("sel"), pv.get("foot"), "| open now:", (await c.ev(PALETTE_STATE)).get("open"))
            want(dt is not None, "this page's next action (a command) clears the card", v.get("refusal"))
            await c.shot(f"live_after_action_{w}x{h}")
    return problems


PLACES_STATE = PRI_JS + r"""(() => ({
  lane: document.querySelector('.pl-lane')?.dataset.laneWord || null,
  places: [...document.querySelectorAll('.pl-place')].map(e => e.dataset.place + ':' + e.querySelector('.pl-kind').textContent),
  sel: document.querySelector('.pl-place.on')?.dataset.place || null,
  job: document.querySelector('[data-job]')?.dataset.job ?? null,
  last: [...document.querySelectorAll('.pl-row')].map(r => r.textContent).find(t => t.startsWith('last')) || null,
  pose: document.querySelector('[data-pose]')?.textContent ?? null,
  go: document.querySelector('[data-act=nav-go]')?.getAttribute('aria-disabled') || null,
  goWhy: document.querySelector('[data-why=go]')?.textContent || null,
  follow: document.querySelector('[data-act=nav-follow]')?.getAttribute('aria-disabled') || null,
  layout: document.querySelector('.lv')?.dataset.layout || null,
  task: document.querySelector('.lv-task')?.textContent || null,
  card: document.querySelector('.lv-card')?.dataset.task || null,
  over: !!document.querySelector('.lv-over canvas'),
  primary: PRI().id,
  owner: document.querySelector('.cx-owner')?.textContent || null,
  toasts: [...document.querySelectorAll('.cx-toast b')].map(b => b.textContent),
}))()"""


async def check_places(port: int, cdp: int, out: str) -> list:
    """M10 on the fake console (--fake-voice with Navigation on: the real twin nav lane, NavTools on the twin base, its
    console link): Places with no session (the venue's stations, a place taught by a click and a drag on the map, the
    hold greyed with why); a social session started and GO'd -> the lane live; a held go -> the base drives, the job
    shows, the owner chip says nav; Live switches to the Nav layout (the map over the world) with the nav card; Stop
    base stops it; a second go, then PAUSE -> stopped by the gate, said on Places."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            set_gate("start")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#places")
            await asyncio.sleep(0.5)
            for k, v in SESSION_PICKS.items():
                await c.ev(f"localStorage.setItem({json.dumps(k)}, {json.dumps(json.dumps(v))})")
            await c.ev("location.reload()")
            v, _ = await c.until(PLACES_STATE, lambda v: v and len(v.get("places") or []) >= 6, 10, 0.2)
            want(v and v["lane"] == "no session" and {"shelf:station", "trash:station"} <= set(v["places"]),
                 "no session: the venue's stations, the base 'no session' (Navigation is on)", v and (v["lane"], v["places"]))
            want(v and v["go"] == "true" and "pick a place" not in (v["goWhy"] or "") and v["goWhy"], "the hold is greyed with why", v and v["goWhy"])
            # teach by the map: press on the floor, drag to aim, release; name it; save
            box = await c.ev("(() => { const r = document.querySelector('.pl-cv').getBoundingClientRect(); return [r.left, r.top, r.width, r.height] })()")
            x, y = box[0] + box[2] * 0.42, box[1] + box[3] * 0.62
            await c.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
            await c.call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
            for i in range(1, 6):
                await c.call("Input.dispatchMouseEvent", type="mouseMoved", x=x - 8 * i, y=y, button="left")
            await c.call("Input.dispatchMouseEvent", type="mouseReleased", x=x - 40, y=y, button="left", clickCount=1)
            await asyncio.sleep(0.3)
            await c.click("document.querySelector('#pl-name')")
            await c.call("Input.insertText", text="Window")
            await c.shot(f"places_teach_{w}x{h}")
            await c.click("document.querySelector('[data-act=teach-map]')")
            v, dt = await c.until(PLACES_STATE, lambda v: "window:taught" in (v.get("places") or []), 4)
            want(dt is not None, "a place taught by a click and a drag on the map (no session: the console saves it)", v.get("places"))
            await c.click("document.querySelector('#pl-name')")
            await c.call("Input.insertText", text="the Shelf")
            nb = await c.ev("document.querySelector('[data-act=teach-map]').disabled")
            want(nb is True, "a venue station's name can't be taught", nb)
            await c.ev("(() => { const i = document.querySelector('#pl-name'); const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set; set.call(i, ''); i.dispatchEvent(new Event('input', {bubbles: true})) })()")
            await c.shot(f"places_nosession_{w}x{h}")
            # a social session (twin), GO: Start session is on the Session page (12-15: no chrome primary button)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
            await c.until("!!document.querySelector('[data-act=start-session]')", bool, 10, 0.2)
            await c.click("document.querySelector('[data-act=start-session]')")
            v, _ = await c.until(PLACES_STATE, lambda v: v.get("primary") == "go", 20, 0.2)
            want(v.get("primary") == "go", "Start session -> Ready", v.get("primary"))
            await c.press("document.querySelector('.cx-slot[data-slot=A][data-mode=go]')", 1.3)
            await asyncio.sleep(0.5)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#places")
            v, dt = await c.until(PLACES_STATE, lambda v: v and v.get("lane") == "idle", 10, 0.2)
            want(dt is not None and "window:taught" in v["places"], "the session's twin nav lane is live, with the taught place loaded", v and (v["lane"], v["places"]))
            await c.click("document.querySelector('.pl-place[data-place=trash]')")
            v, _ = await c.until(PLACES_STATE, lambda v: v.get("sel") == "trash" and v.get("go") == "false", 3)
            want(v.get("go") == "false", "a place selected, gate open: the hold may go", (v.get("sel"), v.get("goWhy")))
            await c.click("document.querySelector('[data-act=nav-go]')")  # a tap: nothing
            await asyncio.sleep(0.8)
            v = await c.ev(PLACES_STATE)
            want(not v.get("job"), "a tap of the hold sends nothing", v.get("job"))
            await c.press("document.querySelector('[data-act=nav-go]')", 1.3)
            v, dt = await c.until(PLACES_STATE, lambda v: v.get("job") == "go_to:trash", 4, 0.1)
            want(dt is not None, "hold 1 s: the base drives (the job on Places)", v.get("job"))
            v, _ = await c.until(PLACES_STATE, lambda v: "nav" in (v.get("owner") or ""), 3)
            want("nav" in (v.get("owner") or ""), "the owner chip: nav", v.get("owner"))
            v = await c.ev(PLACES_STATE)
            want(bool(re.fullmatch(r"x -?\d+\.\d\d m · y -?\d+\.\d\d m · facing -?\d+°", v.get("pose") or "")),
                 "Now: the base's pose in plain words with units (nav4)", v.get("pose"))
            await asyncio.sleep(1.0)
            await c.shot(f"places_driving_{w}x{h}")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#live")
            v, dt = await c.until(PLACES_STATE, lambda v: v and v.get("layout") == "nav", 6, 0.2)
            want(dt is not None and v["over"] and v["card"] == "nav", "Live: the Nav layout, the map over the world, the nav card", v and {k: v.get(k) for k in ("layout", "task", "card", "over")})
            await c.shot(f"live_nav_{w}x{h}")
            await c.click("document.querySelector('.lv-card [data-act=nav-stop]')")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#places")
            v, dt = await c.until(PLACES_STATE, lambda v: v and not v.get("job") and "stopped" in (v.get("last") or ""), 6, 0.2)
            want(dt is not None, "Stop base: the job ends, 'stopped'", v and v.get("last"))
            await c.click("document.querySelector('.pl-place[data-place=window]')")
            await c.press("document.querySelector('[data-act=nav-go]')", 1.3)
            v, dt = await c.until(PLACES_STATE, lambda v: v.get("job") == "go_to:window", 4, 0.1)
            want(dt is not None, "a go to the taught place", v.get("job"))
            await key(c, " ")  # PAUSE
            v, dt = await c.until(PLACES_STATE, lambda v: not v.get("job") and "PAUSE" in (v.get("last") or ""), 5, 0.1)
            want(dt is not None, "PAUSE stops the base (the gate, below the tools)", v.get("last"))
            v = await c.ev(PLACES_STATE)
            want(v.get("go") == "true" and "PAUSED" in (v.get("goWhy") or ""), "paused: the hold is greyed, 'PAUSED: resume first'", v.get("goWhy"))
            await c.shot(f"places_paused_{w}x{h}")
    return problems


RALLY_STATE = r"""(() => ({
  layout: document.querySelector('.lv')?.dataset.layout || null,
  pinned: document.querySelector('.lv')?.dataset.pinned || null,
  task: document.querySelector('.lv-task')?.textContent || null,
  rally: document.querySelector('.lv-rally')?.dataset.rally || null,
  none: document.querySelector('.lv-rnone')?.textContent || null,
  card: document.querySelector('.lv-card')?.dataset.task || null,
  person: [...document.querySelectorAll('.lv-row')].map(r => r.textContent).find(t => t.startsWith('person')) || null,
  lines: [...document.querySelectorAll('.lv-line[data-line]')].map(e => e.dataset.line + ':' + e.querySelector('b').textContent),
  runs: [...document.querySelectorAll('.lv-line[data-run]')].map(e => e.querySelector('b').textContent + ' ' + e.children[1].textContent),
  owner: document.querySelector('.cx-owner')?.textContent || null,
  cams: [...document.querySelectorAll('.strip3 .tile3')].filter(t => !t.querySelector('.lv-camoff')).length,
  refusal: document.querySelector('.lv-ref b')?.textContent || null,
  refusalFix: document.querySelector('.lv-ref .lv-refa button')?.textContent || null,
  score: Object.fromEntries([...document.querySelectorAll('.lv-score [data-score]')].map(e => [e.dataset.score, e.querySelector('b').textContent])),
  title: document.querySelector('.lv-rhead b')?.textContent || null,
}))()"""


async def check_rally(port: int, cdp: int, out: str, start_rally) -> list:
    """M11 with fake_rally (the zone game's shape, published through rally_status.Publisher, its summary written by the
    stage script's own report): no stage -> the Rally layout pinned says how a stage starts; the stage publishing ->
    the Rally task and layout (from above and the side: the ball's flight, the prediction, the stroke), the owner chip
    names the script, the person watch, the pass lines so far; a person within reach -> holding; the stage ends NOT
    PASSED -> a refusal every page sees with the runbook's rule as its fix, the run listed FAIL."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            set_gate("start")
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#live")
            v, _ = await c.until(RALLY_STATE, lambda v: v and v.get("layout"), 10, 0.2)
            await c.click("document.querySelector('[data-layout-btn=rally]')")
            v, _ = await c.until(RALLY_STATE, lambda v: v.get("rally"), 3)
            want(v["layout"] == "rally" and "starts from its script" in (v["none"] or ""), "pinned Rally, no stage: how a stage starts", v["none"])
            await c.shot(f"rally_none_{w}x{h}")
            await c.click("document.querySelector('[data-layout-btn=auto]')")
            start_rally()
            v, dt = await c.until(RALLY_STATE, lambda v: v and v.get("layout") == "rally" and v.get("task") == "rally", 15, 0.2)
            want(dt is not None and v["pinned"] == "no" and v["card"] == "rally", "a stage publishing: the Rally task sets the layout", v and {k: v.get(k) for k in ("layout", "task", "card")})
            v, _ = await c.until(RALLY_STATE, lambda v: "script" in (v.get("owner") or "") or "play_rally" in (v.get("owner") or ""), 4)
            want("play_rally" in (v.get("owner") or ""), "the owner chip names the stage script", v.get("owner"))
            want("nearest" in (v.get("person") or ""), "the person watch: nearest point, each source's age", v.get("person"))
            await asyncio.sleep(1.2)
            await c.shot(f"rally_flight_{w}x{h}")
            v, dt = await c.until(RALLY_STATE, lambda v: v.get("rally") == "holding", 12, 0.1)
            want(dt is not None and "within" in (v.get("person") or ""), "a person within reach: holding (amber), said in the card", v.get("person"))
            await c.shot(f"rally_holding_{w}x{h}")
            v, dt = await c.until(RALLY_STATE, lambda v: v.get("refusal") and "NOT PASSED" in v["refusal"], 25, 0.2)
            want(dt is not None and "stop: person" in (v.get("refusal") or "") and "runbook" in (v.get("refusalFix") or ""),
                 "the stage ends NOT PASSED: a refusal event with the failed line and the runbook's rule", (v.get("refusal"), v.get("refusalFix")))
            v, dt = await c.until(RALLY_STATE, lambda v: any(r.startswith("FAIL zone") for r in v.get("runs") or []), 8, 0.2)
            want(dt is not None and any(l.startswith("stop: person:FAIL") for l in v.get("lines") or []), "the run listed FAIL, its lines with the failed one", (v.get("runs"), v.get("lines")))
            await c.shot(f"rally_done_{w}x{h}")
            v, dt = await c.until(RALLY_STATE, lambda v: v and (v.get("score") or {}).get("returns", "—") != "—", 8, 0.2)
            sc = (v or {}).get("score") or {}
            want(dt is not None and sc.get("returns") == "1 / 2" and sc.get("best") == "1" and "wide" in (sc.get("miss") or ""),
                 "the counts a player cares about: returns / balls, the best rally, the last miss (polish #8)", sc)
            want((v or {}).get("title") == "zone", "the stage's title is its own id, not a description the console keeps", (v or {}).get("title"))
    return problems


FACTORY_STATE = r"""(() => ({
  pill: document.querySelector('.bz-jobhead .bz-pill')?.textContent || null,
  run: document.querySelector('[data-act=factory-run]')?.textContent || null,
  runOff: document.querySelector('[data-act=factory-run]')?.disabled ?? null,
  rerun: document.querySelector('[data-act=factory-rerun]')?.textContent || null,
  running: document.querySelector('.bz-running')?.textContent || null,
}))()"""


async def check_factory(port: int, cdp: int, out: str) -> list:
    """M11 (Q40): a factory job (the stub stack_cups spec, made with the factory's own CLI) run from the Jobs page: Run ->
    running here -> done (the stages pass), then only Re-run <stage> is offered."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#factory")
            v, _ = await c.until(FACTORY_STATE, lambda v: v and v.get("run"), 10, 0.2)
            want(v and v["run"] == "Run" and v["runOff"] is False, "a new job: the one primary is Run (this machine may run it)", v)
            await c.shot(f"factory_new_{w}x{h}")
            await c.click("document.querySelector('[data-act=factory-run]')")
            v, dt = await c.until(FACTORY_STATE, lambda v: v.get("pill") == "done" or (v.get("pill") or "").startswith("done"), 20, 0.3)
            want(dt is not None and not v.get("run") and (v.get("rerun") or "").startswith("Re-run"), "Run -> done: no primary, a re-run of the stage on screen", v)
            await c.shot(f"factory_done_{w}x{h}")
    return problems


HB_STATE = r"""(() => { const c = document.querySelector('[data-chip=control]'); const r = document.querySelector('[data-row=Heartbeat]');
  return { hb: c?.dataset.hb || null, chip: c?.textContent || '', title: c?.title || '', row: r ? r.className : null, rowText: r?.textContent || '',
    pop: [...document.querySelectorAll('.cx-hbpop .cx-row')].map(e => e.textContent), } })()"""


async def check_heartbeat(port: int, cdp: int, out: str, beater_cmd: list) -> list:
    """r3 item 1: the dead-man's health before START. The control chip shows the worst heartbeat gap of the last minute
    as the robot counted it (hbwatch.py); a frozen tab (Chrome closes its socket: a real gap) turns it red with its
    cause, and the Session page's Robot ready lists it with the fix; the heartbeat helper shows as counted."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            for w, h in SIZES:
                await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
                v, dt = await c.until(HB_STATE, lambda v: v and v["hb"] == "ok" and "worst" in v["chip"], 8, 0.2)
                want(dt is not None and (v["row"] is None or "l-ok" in v["row"]), f"{w}x{h}: the control chip shows the "
                     "heartbeat's worst gap, ok; the Session page's Heartbeat row ok", v and (v["hb"], v["chip"], v["row"]))
                await c.shot(f"heartbeat_ok_{w}x{h}")
            await c.click("document.querySelector('[data-chip=control]')")
            v, _ = await c.until(HB_STATE, lambda v: len(v["pop"]) > 3, 3, 0.1)
            pop = " | ".join(v["pop"])
            want("Counted by the robot" in pop and "not running" in pop and "Console loop lag" in pop,
                 "the popover: the gate's view, the helper (not running), the loop lag", pop[:240])
            await c.shot(f"heartbeat_popover_{w}x{h}")
            await c.click("document.querySelector('[data-chip=control]')")  # (closes it: Esc would be STOP)
            # a frozen tab: Chrome freezes it (Energy Saver) -> its worker stops and its socket closes -> a real gap
            await c.call("Page.setWebLifecycleState", state="frozen")
            await asyncio.sleep(1.0)
            await c.call("Page.setWebLifecycleState", state="active")
            # (headless draws no more frames in a tab once frozen: the rest in a fresh tab; the gap is the robot's, kept a
            # minute, so a page opened after it must show it too)
            ver = await (await s.get(f"http://127.0.0.1:{cdp}/json/version")).json()
            async with s.ws_connect(ver["webSocketDebuggerUrl"], max_msg_size=0) as bws:
                b = Cdp(bws, out)
                tid = (await b.call("Target.createTarget", url="about:blank"))["result"]["targetId"]
            tab2 = next(t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["id"] == tid)
            async with s.ws_connect(tab2["webSocketDebuggerUrl"], max_msg_size=0) as ws2:
                c = Cdp(ws2, out)
                await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#setup")
                v, dt = await c.until(HB_STATE, lambda v: v and v["hb"] == "bad" and v["row"] and "l-bad" in v["row"], 6, 0.2)
                want(dt is not None and "reconnected" in (v or {}).get("rowText", ""), "a 1 s frozen tab: the chip red, the "
                     "Session page's Robot ready lists Heartbeat with its cause", v and (v["hb"], v["chip"], v["rowText"][:160]))
                await c.shot(f"heartbeat_frozen_{w}x{h}")
                helper = subprocess.Popen(beater_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    await c.click("document.querySelector('[data-chip=control]')")
                    v, dt = await c.until(HB_STATE, lambda v: any("Heartbeat helper" in x and "counted" in x and "not counted" not in x
                                                                  for x in v["pop"]), 6, 0.2)
                    want(dt is not None, "the heartbeat helper connected: the popover says its beats count",
                         [x for x in (v or {}).get("pop", []) if "helper" in x])
                    await c.shot(f"heartbeat_helper_{w}x{h}")
                    await c.click("document.querySelector('[data-chip=control]')")
                finally:
                    helper.terminate()
                    helper.wait(5)
    return problems


BANNER_STATE = r"""(() => { const b = document.querySelector('.cx-banner');
  return { kind: b?.dataset.banner || null, restarting: b?.dataset.restarting ?? null, left: b?.dataset.left ?? null, text: b?.textContent || '',
           hash: location.hash, mark: !!window.__uiMark,
           link: !!document.querySelector('[data-chip=control]') && !document.querySelector('[data-chip=control]').textContent.includes('LINK LOST')
                 && !/CONNECTING/i.test(document.querySelector('.cx-state')?.textContent || '') } })()"""


async def check_errors(port: int, cdp: int, out: str, restart) -> list:
    """r3 item 4: the page says plainly when the console is restarting (it said bye), gone (no answer), back after a
    restart, or a different version after a deploy, and recovers by itself: the safety link reconnects, the place (the
    page and its tab, in the address) is kept, and a page from before a deploy reloads itself only when nothing moves."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async def watch(c, secs, ok):
        """Poll the banner for `secs`; every state seen, and the first that satisfied ok."""
        seen, hit, t_end = [], None, time.monotonic() + secs
        while time.monotonic() < t_end:
            try:
                v = await c.ev(BANNER_STATE)
            except Exception:  # noqa: BLE001 -- (mid reload)
                v = None
            if v:
                seen.append((v["kind"], v["restarting"]))
                if hit is None and ok(v):
                    hit = v
                    break
            await asyncio.sleep(0.1)
        return hit, seen

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            place = "#robot/settings"
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/{place}")
            v, _ = await c.until(BANNER_STATE, lambda v: v and v["link"] and v["kind"] is None, 10, 0.2)
            want(v and v["kind"] is None, "all well: no banner", v)
            # 1. a clean restart: the console says bye -> "restarting" -> back -> "restarted", the place kept
            task = asyncio.ensure_future(asyncio.to_thread(restart, "term", None))
            hit, seen = await watch(c, 8, lambda v: v["kind"] == "lost" and v["restarting"] == "1")
            want(hit is not None, "a restart: the banner says the console is restarting (it said so)", hit and hit["text"][:120] or sorted(set(seen), key=str))
            if hit:
                await c.shot(f"errors_restarting_{w}x{h}")
            await task
            hit, _ = await watch(c, 10, lambda v: v["kind"] == "restarted")
            want(hit is not None and hit["hash"].startswith(place), "back by itself: 'the console restarted', still on the same page",
                 hit and (hit["text"][:100], hit["hash"]))
            if hit:
                await c.shot(f"errors_restarted_{w}x{h}")
            # 2. gone without a word (killed; or the tunnel): "no answer for N s", what to check
            restart("kill-only", None)
            hit, seen = await watch(c, 6, lambda v: v["kind"] == "lost" and v["restarting"] == "0" and "for 2 s" in v["text"])
            want(hit is not None and "console.sh status" in hit["text"], "gone: 'No answer from the console for N s' and what to check",
                 hit and hit["text"][:160] or sorted(set(seen), key=str))
            if hit:
                await c.shot(f"errors_gone_{w}x{h}")
            # 3. a deploy: the console comes back serving another bundle while the gate is open -> it waits
            await c.ev("window.__uiMark = 1")
            await asyncio.to_thread(restart, "start", {"ROPLAY_FAKE_BUNDLE": "next-app-DEPLOYED.js"})
            await watch(c, 10, lambda v: v["link"])  # the page is back (its beats keep an open gate open)
            set_gate("open")
            hit, _ = await watch(c, 10, lambda v: v["kind"] == "version" and "gate is open" in v["text"])
            want(hit is not None and hit["mark"], "a page from before a deploy: says so, offers Reload, and waits while the gate is open",
                 hit and hit["text"][:160])
            if hit:
                await c.shot(f"errors_version_waits_{w}x{h}")
            set_gate("start")
            hit, _ = await watch(c, 4, lambda v: v["kind"] == "version" and (v["left"] or "").isdigit())
            want(hit is not None, "at START the countdown runs", hit and hit["text"][:120])
            if hit:
                await c.shot(f"errors_version_countdown_{w}x{h}")
            # it reloads by itself (the mark is gone), on the same page; still old here (a fake deploy), so never again
            hit, _ = await watch(c, 16, lambda v: not v["mark"] and v["kind"] == "version")
            want(hit is not None and hit["hash"].startswith(place) and "by hand" in hit["text"],
                 "it reloaded by itself once, kept its place, and won't loop", hit and (hit["hash"], hit["text"][:140]))
            if hit:
                await c.shot(f"errors_version_reloaded_{w}x{h}")
    return problems


RUNS_STATE = r"""(() => ({
  rows: [...document.querySelectorAll('.rn-row')].map(r => r.dataset.run),
  days: [...document.querySelectorAll('.rn-dayh')].map(h => h.firstChild.textContent.trim()),
  sel: document.querySelector('.rn-row.on')?.dataset.run || null,
  kind: document.querySelector('.rn-run')?.dataset.kind || null,
  ok: document.querySelector('.rn-run')?.dataset.ok ?? null,
  replay: document.querySelector('.rn-3dtag2')?.dataset.replay || null,
  replayText: document.querySelector('.rn-3dtag2')?.textContent || null,
  canvas: !!document.querySelector('.rn-view canvas'),
  path: +(document.querySelector('.rn-view')?.dataset.path || 0),
  rows3: [...document.querySelectorAll('.rn-kv')].map(e => e.textContent),
  now: document.querySelector('.rn-now')?.dataset.t ?? null,
  marks: +(document.querySelector('.rn-track')?.dataset.marks || 0),
  lines: +(document.querySelector('.rn-around')?.dataset.lines || 0),
  evs: [...document.querySelectorAll('.rn-ev')].map(e => e.textContent),
  notes: [...document.querySelectorAll('.rn-noterow')].map(e => e.textContent),
  detail: [...document.querySelectorAll('.rn-kv[data-line]')].map(e => e.dataset.line + ':' + e.querySelector('b').textContent.split(' ')[0]),
  hash: location.hash,
}))()"""


def seed_runs(data: str) -> dict:
    """M9's fake robot day: a live session's pick with its trajectory (fake_live, the real format), today's session log
    with a refusal and a fault in the event day file (the spine itself writes it), a play the player refused, a rally
    stage that did not pass."""
    from pathlib import Path
    from roplay.runtime.g2.console import events as E, fake_live

    out = fake_live.write_session(Path(data))
    t0 = float(int(time.time() - 900))  # (the log is named by the second)
    name = time.strftime("%Y%m%d_%H%M%S", time.localtime(t0)) + "_mateo.log"
    os.makedirs(os.path.join(data, "sessions"), exist_ok=True)
    ts = lambda dt: time.strftime("%H:%M:%S", time.localtime(t0 + dt)) + ".000"  # noqa: E731
    with open(os.path.join(data, "sessions", name), "w") as f:
        f.write(f"{ts(3)} INFO  voice   heard: grab me the red can\n{ts(4)} INFO  voice   tool fetch(red can)\n"
                f"{ts(30)} WARN  console FETCH refused: system PAUSE (console)\n{ts(70)} INFO  voice   said: sorry, my arm stopped\n")
    os.utime(os.path.join(data, "sessions", name), (t0 + 120, t0 + 120))
    clock = [t0 + 30]
    sp = E.Spine(data, clock=lambda: clock[0])
    sp.make("refusal", cmd="fetch", why="system PAUSE (console)", fix={"label": "Resume (hold Space)", "key": "space"}, source="tool", by_page=None)
    clock[0] = t0 + 60
    sp.make("fault", what="raised", id="arm_l_estop", text="left arm e-stop pressed", code=None, state="new", by_page=None)
    clock[0] = t0 + 62
    sp.make("command", cmd="stop", args={}, by_page="p1")
    clock[0] = t0 + 95
    sp.make("fault", what="cleared", id="arm_l_estop", text="left arm e-stop pressed", code=None, state="gone", by_page=None)
    sp.flush(); sp.close()
    os.makedirs(os.path.join(data, "bench"), exist_ok=True)
    with open(os.path.join(data, "bench", "plays.jsonl"), "a") as f:
        f.write(json.dumps({"at": t0 + 300, "skill": "wave", "ok": False, "why": "robot moved: rehearse again", "times": {"played_s": 4.0}}) + "\n")
    rd = os.path.join(data, "ping_pong", time.strftime("%Y%m%d_%H%M%S", time.localtime(t0 + 400)) + "_glide")
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "summary.json"), "w") as f:
        json.dump({"pass": False, "lines": {"stop: person": {"value": 1, "need": 0, "ok": False}, "watch_ready": {"value": 1, "need": 1, "ok": True}}}, f)
    return {"session": "session:" + name, "pick": "pick:" + out["pick"]}


async def check_runs(port: int, cdp: int, out: str, seeded: dict) -> list:
    """M9: every kind listed by day; a pick replayed in 3-D on the time cursor (drag, play, step mark to mark with the
    arrow keys); a session's lines and events around the cursor; a note added at the cursor and kept (the run opened
    again from its link); a rally stage's failed line in its record. Nothing here sends a command."""
    problems = []

    def want(ok, what, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {detail}")
        if not ok:
            problems.append((what, str(detail)))

    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            c = Cdp(ws, out)
            w, h = SIZES[0]
            await c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#live")
            await asyncio.sleep(2)
            await key(c, "u")
            v, dt = await c.until(RUNS_STATE, lambda v: v and len(v.get("rows") or []) >= 5, 10, 0.2)
            kinds = sorted({r.split(":")[0] for r in (v or {}).get("rows") or []})
            want(dt is not None and {"session", "pick", "play", "rally", "fault"} <= set(kinds) and v["hash"] == "#runs", "U opens Runs: every kind listed", (kinds, v and v.get("hash")))
            want(v and "Today" in v["days"] and any(d.endswith("12-08") for d in v["days"]), "grouped by day (today, and the pick's day)", v and v.get("days"))
            await c.shot(f"runs_list_{w}x{h}")
            await c.click(f"document.querySelector('.rn-row[data-run=\"{seeded['pick']}\"]')")
            v, dt = await c.until(RUNS_STATE, lambda v: v.get("replay") == "on", 10, 0.2)
            want(dt is not None and v["canvas"] and v["kind"] == "pick" and v["ok"] == "true", "a pick: the 3-D replay of its trajectory, its verdict", (v.get("replayText"), v.get("ok")))
            want(v["hash"].startswith("#runs/pick"), "the run is in the link", v["hash"])
            v, _ = await c.until(RUNS_STATE, lambda v: v.get("path", 0) > 10, 5, 0.2)
            want(v["path"] > 10 and any("rehearsal why" in r for r in v["rows3"]) and any("real verdict" in r for r in v["rows3"]),
                 "the flange's path drawn; the pick's record (rehearsal, real) beside the replay", (v["path"], v["rows3"]))
            await asyncio.sleep(1.5)
            await c.shot(f"runs_pick_start_{w}x{h}")
            r = await c.ev("(() => { const r = document.querySelector('.rn-track').getBoundingClientRect(); return [r.left, r.top + r.height / 2, r.width] })()")
            x0, y, tw = r
            await c.call("Input.dispatchMouseEvent", type="mousePressed", x=x0 + tw * 0.2, y=y, button="left", clickCount=1)
            await c.call("Input.dispatchMouseEvent", type="mouseMoved", x=x0 + tw * 0.45, y=y, button="left")
            await c.call("Input.dispatchMouseEvent", type="mouseReleased", x=x0 + tw * 0.45, y=y, button="left", clickCount=1)
            v, _ = await c.until(RUNS_STATE, lambda v: float(v.get("now") or 0) > 5, 3, 0.1)
            want(6.0 < float(v["now"]) < 8.5 and ("pick:" in (v["replayText"] or "") or "discard:" in (v["replayText"] or "")), "drag the cursor: the robot posed there, its stage named", (v["now"], v["replayText"]))
            await asyncio.sleep(0.8)
            await c.shot(f"runs_pick_cursor_{w}x{h}")
            before = float(v["now"])
            await c.click("document.querySelector('[data-act=runs-play]')")
            await asyncio.sleep(1.2)
            v = await c.ev(RUNS_STATE)
            want(float(v["now"]) > before + 0.6, "Play moves the cursor (on the laptop)", (before, v["now"]))
            await c.click("document.querySelector('[data-act=runs-play]')")
            # a session: its lines and events around the cursor, the arrow keys step mark to mark
            await c.click(f"document.querySelector('.rn-row[data-run=\"{seeded['session']}\"]')")
            v, dt = await c.until(RUNS_STATE, lambda v: v.get("kind") == "session" and v.get("marks", 0) >= 4, 6, 0.2)
            want(dt is not None and v["replay"] is None and any("FETCH refused" in e for e in v["evs"]) and any("ROBOT FAULT" in e for e in v["evs"]),
                 "a session: no 3-D, its refusal and fault on the timeline and in the list", v and v.get("evs"))
            await c.call("Input.dispatchKeyEvent", type="keyDown", key="ArrowRight", code="ArrowRight", windowsVirtualKeyCode=39)
            await c.call("Input.dispatchKeyEvent", type="keyUp", key="ArrowRight", code="ArrowRight", windowsVirtualKeyCode=39)
            v, _ = await c.until(RUNS_STATE, lambda v: float(v.get("now") or 0) > 1, 2, 0.1)
            want(abs(float(v["now"]) - 30) < 0.6 and v["lines"] >= 2, "→ steps to the first mark (the refusal, 30 s): the lines up to it shown", (v["now"], v["lines"]))
            await c.call("Input.dispatchKeyEvent", type="keyDown", key="ArrowRight", code="ArrowRight", windowsVirtualKeyCode=39)
            await c.call("Input.dispatchKeyEvent", type="keyUp", key="ArrowRight", code="ArrowRight", windowsVirtualKeyCode=39)
            v, _ = await c.until(RUNS_STATE, lambda v: float(v.get("now") or 0) > 40, 2, 0.1)
            want(abs(float(v["now"]) - 60) < 0.6, "→ again: the fault (60 s; the warning line and the STOP command are short ticks)", v["now"])
            await c.shot(f"runs_session_fault_{w}x{h}")
            await c.click("document.getElementById('rn-text')")
            await c.call("Input.insertText", text="e-stop pressed by the visitor: not a robot fault")
            await c.click("document.querySelector('[data-act=runs-note]')")
            v, dt = await c.until(RUNS_STATE, lambda v: v.get("notes"), 4, 0.2)
            want(dt is not None and v["notes"][0].startswith("1:00.0") and "visitor" in v["notes"][0], "a note at the cursor, kept on the robot", v.get("notes"))
            await c.call("Page.navigate", url=f"http://127.0.0.1:{port}/#runs/" + urllib.parse.quote(seeded["session"]))
            v, dt = await c.until(RUNS_STATE, lambda v: v.get("sel") == seeded["session"] and v.get("notes"), 8, 0.2)
            want(dt is not None, "the run's link opens it again, with the note", v and v.get("notes"))
            await c.shot(f"runs_session_note_{w}x{h}")
            rally = next((r for r in v["rows"] if r.startswith("rally:")), None)
            await c.click(f"document.querySelector('.rn-row[data-run=\"{rally}\"]')")
            v, dt = await c.until(RUNS_STATE, lambda v: v.get("kind") == "rally", 5, 0.2)
            want(dt is not None and v["ok"] == "false" and v["detail"][:1] == ["stop: person:FAIL"], "a rally stage: FAIL, the failed line first", v and v.get("detail"))
            await c.shot(f"runs_rally_{w}x{h}")
            await c.click("document.querySelector('.rn-chip[data-kind=fault]')")
            v = await c.ev(RUNS_STATE)
            want(not any(r.startswith("fault:") for r in v["rows"]), "a kind chip off: its runs leave the list", [r for r in v["rows"] if r.startswith("fault")])
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", action="append", help="page path(s), default /")
    ap.add_argument("--out", default="/tmp/console_ui")
    ap.add_argument("--size", action="append", help="WxH, default 1280x720 and 1440x900")
    ap.add_argument("--gates", action="store_true", help="the chrome in each gate state (M1), not every screen")
    ap.add_argument("--settings", action="store_true", help="each Running-with chip opens its control (M2)")
    ap.add_argument("--faults", action="store_true", help="faults: red chip in 1 s, ack, shelve, the vendor log (M3)")
    ap.add_argument("--clear", action="store_true", help="--faults, then the guided Clear fault and contact on (M4)")
    ap.add_argument("--session", action="store_true", help="the Session stepper through every flow state (M5, --fake-voice)")
    ap.add_argument("--skills", action="store_true", help="Skills v2: robot defaults, custom, status matrix, hold to play (M6)")
    ap.add_argument("--skillsets", action="store_true", help="skill sets: Session drawer, add, not watched, refusal toast (M6b)")
    ap.add_argument("--palette", action="store_true", help="the Cmd-K palette and the keymap, with real key presses (M7)")
    ap.add_argument("--live", action="store_true", help="task-driven Live layouts, the sticky refusal card, cameras (M8, fake_live)")
    ap.add_argument("--factory", action="store_true", help="Factory: run a stub job from the Jobs page to done (M11)")
    ap.add_argument("--rally", action="store_true", help="the Rally layout: a fake stage's flight, stroke, person stop, NOT PASSED (M11, fake_rally)")
    ap.add_argument("--runs", action="store_true", help="Runs: every kind by day, the 3-D replay on the time cursor, a note (M9)")
    ap.add_argument("--heartbeat", action="store_true", help="the dead-man's health: chip, a frozen tab's gap, the Session row, the helper (r3)")
    ap.add_argument("--errors", action="store_true", help="the console restarting / gone / a different version: the banner and the recovery (r3)")
    ap.add_argument("--places", action="store_true", help="Places + the Nav layout: teach on the map, hold to go, stop, PAUSE (M10, twin nav lane)")
    a = ap.parse_args()
    if a.size:
        SIZES[:] = [tuple(int(x) for x in z.split("x")) for z in a.size]
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    port, cdp, tmp = free_port(), free_port(), tempfile.mkdtemp(prefix="console_ui_")
    env = {**os.environ, "ROPLAY_GATE_DIR": tmp, "ROPLAY_ARM_STATUS": os.path.join(tmp, "arm_live.json"),  # its own gate:
           "ROPLAY_VENDOR_LOG_DIR": os.path.join(tmp, "vendor_logs")}  # (and its own vendor logs: --faults writes one)
    a.faults = a.faults or a.clear
    if a.faults:
        vendor_log_fixture(env["ROPLAY_VENDOR_LOG_DIR"])
    os.environ["ROPLAY_GATE_DIR"] = tmp  # never the robot's or another console's (--gates writes it from here)
    cmd = ["--fake-feed", "--data", tmp, "--log", os.path.join(tmp, "live.log")]
    if a.palette:  # a rehearsed skill on disk: the palette offers its Play (the robot then checks it)
        seed_rehearsal(tmp, "wave", "wave")
    if a.session:  # a fake voice process walks Start session's steps, failing once at the arm (a retry passes)
        cmd.append("--fake-voice")
        env["ROPLAY_FAKE_VOICE_FAIL"] = "arm:1"
    if a.factory:  # one stub job in the console's own factory root (the factory's CLI makes it)
        env["ROPLAY_FACTORY_ROOT"] = os.path.join(tmp, "factory")
        subprocess.run([sys.executable, "scripts/factory/job.py", "--root", env["ROPLAY_FACTORY_ROOT"], "new",
                        "scripts/factory/example_stack_cups.json", "--id", "ui_check_job"], check=True, capture_output=True)
    seeded = seed_runs(tmp) if a.runs else {}
    if a.places:  # Navigation on: the fake voice runs the real twin nav lane (its clock 2x: a drive takes seconds)
        cmd.append("--fake-voice")
        env["ROPLAY_FAKE_NAV_SPEEDUP"] = "2"
        with open(os.path.join(tmp, "console.json"), "w") as f:
            json.dump({"nav": "on"}, f)
    start = lambda: subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.server", "--port", str(port), *cmd],  # noqa: E731
                                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    con = start()

    def restart(how: str = "term", extra: dict = None) -> None:  # the same console (port, data, gate dir) started again
        """term: stopped as a restart does (it says bye), then started; kill-only: killed (no word), not started; start:
        started (after a kill-only), with `extra` in its environment (--errors: ROPLAY_FAKE_BUNDLE, a deploy)."""
        nonlocal con
        if how in ("term", "kill-only"):
            con.terminate() if how == "term" else con.kill()
            con.wait(5)
        if how == "kill-only":
            return
        con = subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.server", "--port", str(port), *cmd],
                               env={**env, **(extra or {})}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_http(f"http://127.0.0.1:{port}/")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        fakes = []

        def start_fake() -> None:  # fake_live: the arm status, the voice log's tools (a refused and a failed one), a look
            fakes.append(subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.fake_live", "--log", os.path.join(tmp, "live.log"),
                                           "--data", tmp], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        def start_rally() -> None:  # a fake ping-pong stage (fake_rally: the zone game's shape, one line fails)
            fakes.append(subprocess.Popen([sys.executable, "-m", "roplay.runtime.g2.console.fake_rally", "--data", tmp, "--points", "3",
                                           "--secs-per-point", "3", "--fail"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        beater = [sys.executable, "scripts/console_beater.py", "--url", f"ws://127.0.0.1:{port}/hb"]
        problems = asyncio.run(check_errors(port, cdp, a.out, restart) if a.errors else
                               check_heartbeat(port, cdp, a.out, beater) if a.heartbeat else
                               check_runs(port, cdp, a.out, seeded) if a.runs else
                               check_factory(port, cdp, a.out) if a.factory else
                               check_rally(port, cdp, a.out, start_rally) if a.rally else
                               check_places(port, cdp, a.out) if a.places else
                               check_live(port, cdp, a.out, os.path.join(tmp, "live.log"), start_fake) if a.live else
                               check_palette(port, cdp, a.out) if a.palette else check_skillsets(port, cdp, a.out, os.path.join(tmp, "live.log")) if a.skillsets else
                               check_skills(port, cdp, a.out, restart, tmp) if a.skills else check_session(port, cdp, a.out) if a.session else check_gates(port, cdp, a.out) if a.gates else check_settings(port, cdp, a.out) if a.settings
                               else check_faults(port, cdp, a.out, a.clear) if a.faults else check(port, cdp, a.page or ["/"], a.out))
    finally:
        for f in locals().get("fakes") or []:
            f.terminate()
        chrome.terminate()
        con.terminate()
        chrome.wait(5)
        con.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    problems = list(problems) + CHROME_CUTS
    print(f"\n{len(problems)} problem(s); screenshots in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
