"""Screenshots (Mac, headless Chrome) of the Library's Skills page, driven like a person: pick a skill (its saved tape
plays), move the speed (a twin run starts by itself), look around the robot, add and drag a box, change a parameter,
open the Play on robot checks, a skill with no twin run. From a running console.

    ROPLAY_BENCH_REGISTRIES=fixture=<dir> ROPLAY_SKILL_CMD=<a stub player> \
      .venv/bin/python -m roplay.runtime.g2.console.server --fake-feed --port 8812 --data <data with eyes looks> &
    .venv/bin/python scripts/console_bench_shots.py --port 8812 --out <dir> [--action] [--press-stub]

Every run is a twin run on the console's machine (one at a time). Play on robot is not pressed (its checks are shot)
unless --press-stub: for a fake console whose player is a stub, to check the page -> safety socket -> player path.
--action also shows the planner pick (its twin run takes minutes). Exit 1 when a page logged an error or a run failed.
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from console_browse_shots import Page  # noqa: E402
from console_ui_check import CHROME, free_port, wait_http  # noqa: E402

SIZE = (1600, 1000)
SETTLE_S = 1.5
RUN_WAIT_S = 120.0  # a gesture run takes seconds
ACTION_WAIT_S = 900.0  # the planner pick: minutes on this Mac
POLL_S = 0.5
SKILL, CHIP, BUTTON, LINK = ".bz-bench-skill b", ".bz-chip", "button", ".bz-link"
SEG = ".bz-bench-box .seg button"
# set a React-controlled field's value the way typing does
SET_VALUE = """((sel, i, v) => { const el = document.querySelectorAll(sel)[i]; if (!el) return false;
  const proto = el.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, v);
  el.dispatchEvent(new Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true })); return true })(%r, %d, %r)"""
STATE = "document.querySelector('.bz-bench-state')?.textContent || ''"
LINE = "document.querySelector('.bz-bench-line')?.textContent || ''"
SPEED = ".bz-bench-speed input"
PANEL_FITS = """(() => { const p = document.querySelector('.bz-bench-panel'); if (!p) return 'no panel';
  const r = p.getBoundingClientRect(); const out = [...p.querySelectorAll('*')].filter(e => { const b = e.getBoundingClientRect();
  return b.width > 0 && (b.right > r.right + 1 || b.left < r.left - 1) }).map(e => e.className || e.tagName).slice(0, 5);
  return out.length ? 'wider than the panel: ' + out.join(', ') : '' })()"""


async def settle_run(p: Page, what: str, wait_s: float = RUN_WAIT_S) -> str:
    """Wait for the twin run the settings started by themselves (the page's settle time, then the run)."""
    t0 = time.monotonic()
    await asyncio.sleep(SETTLE_S)
    while time.monotonic() - t0 < wait_s:
        if await p.js(STATE) == "twin run" and await p.js(LINE):
            return await p.js(LINE)
        await asyncio.sleep(POLL_S)
    p.problems.append((what, f"the twin run did not end in time (state {await p.js(STATE)!r})"))
    return ""


async def check_panel(p: Page, what: str) -> None:
    why = await p.js(PANEL_FITS)
    if why:
        p.problems.append((what, why))


DRAG_PX = 90  # how far the script drags a box to the right on the page


async def drag_box(p: Page, name: str) -> None:
    """Drag a box with the mouse in the 3-D view (as a person does) and check its fields followed."""
    at = await p.js(f"window.__bench.boxOnPage({name!r})")
    before = await p.js(f"window.__bench.boxAt({name!r})")
    if not at:
        p.problems.append(("drag", f"no box {name} on the page"))
        return
    x, y = at
    await p.call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
    for k in range(1, 6):
        await p.call("Input.dispatchMouseEvent", type="mouseMoved", x=x + DRAG_PX * k / 5, y=y, button="left")
    await p.call("Input.dispatchMouseEvent", type="mouseReleased", x=x + DRAG_PX, y=y, button="left", clickCount=1)
    await asyncio.sleep(SETTLE_S)
    after = await p.js(f"window.__bench.boxAt({name!r})")
    fields = await p.js("[...document.querySelectorAll('.bz-bench-fields .bz-bench-num')].slice(0, 2).map(e => +e.value)")
    print(f"drag {name}: {before} -> {after}; fields {fields}")
    if not after or after == before or not fields or abs(fields[0] - after[0]) > 1e-3 or abs(fields[1] - after[1]) > 1e-3:
        p.problems.append(("drag", f"{name}: {before} -> {after}, fields {fields}"))


def tag(line: str) -> str:
    return (line.split(":")[0].split(" ")[0] or "none").lower()


async def shoot(port: int, cdp: int, out: str, action: bool, stub: bool, gestures: bool = True) -> list:
    base = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            p = Page(ws, out)
            for domain in ("Runtime", "Log", "Page"):
                await p.call(domain + ".enable")
            await p.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False)
            await p.call("Page.navigate", url=base + "/#skills")
            await asyncio.sleep(3 * SETTLE_S)
            await p.snap("skills_list")
            if gestures:
                await gesture_steps(p, stub)
            if action:
                await action_steps(p)
            return p.problems


async def gesture_steps(p: Page, stub: bool) -> None:
    # a gesture: its saved tape plays at once, no twin
    await p.click(CHIP, "Gestures")
    await p.click(SKILL, "wave")
    await asyncio.sleep(2 * SETTLE_S)
    if await p.js(STATE) != "saved tape":
        p.problems.append(("wave", f"the saved tape is not shown ({await p.js(STATE)!r})"))
    await asyncio.sleep(3)
    await p.snap("wave_saved_tape")
    await check_panel(p, "wave saved tape")
    # the robot's speed: a twin run by itself
    await p.js(SET_VALUE % (SPEED, 0, "0.3"))
    await asyncio.sleep(0.3)
    await p.snap("wave_running")
    v = await settle_run(p, "wave 0.3")
    await asyncio.sleep(3)
    await p.snap(f"wave_twin_0.3_{tag(v)}")
    await check_panel(p, "wave 0.3")
    # around the robot (the latest look)
    await p.click(SEG, "Around the robot")
    v = await settle_run(p, "wave around")
    await p.js(SET_VALUE % (".bz-bench-scrub input", 0, "20"))
    await asyncio.sleep(SETTLE_S)
    await p.snap(f"wave_around_{tag(v)}")
    # a box in the empty space, dragged, then put at the right hand
    await p.click(SEG, "Empty")
    await p.click(BUTTON, "+ box")
    await asyncio.sleep(SETTLE_S)
    await drag_box(p, "box_1")
    for i, val in enumerate(("0.35", "-0.42", "1.05")):
        await p.js(SET_VALUE % (".bz-bench-fields .bz-bench-num", i, val))
    v = await settle_run(p, "wave box")
    await p.js(SET_VALUE % (".bz-bench-scrub input", 0, "20"))
    await asyncio.sleep(SETTLE_S)
    await p.snap(f"wave_box_{tag(v)}")
    await check_panel(p, "wave box")
    # over the measured cap: twin only (the box taken away first)
    await p.click(LINK, "×")
    await p.js(SET_VALUE % (SPEED, 0, "2"))
    v = await settle_run(p, "wave 2.0")
    await p.snap(f"wave_twin_2.0_{tag(v)}")
    # a declared parameter
    await p.js(SET_VALUE % (".bz-bench-row input[type=range]", 1, "0.8"))
    v = await settle_run(p, "wave amplitude")
    await p.snap(f"wave_params_{tag(v)}")
    # Play on robot's checks on a fixture cleared for the stub player, after a twin run of its saved settings
    await p.click(CHIP, "All")
    await p.click(SKILL, "fixture_nod_realok")
    await asyncio.sleep(2 * SETTLE_S)
    await p.click(LINK, "run it in the twin")
    v = await settle_run(p, "fixture realok")
    await asyncio.sleep(2 * SETTLE_S)
    await p.js("document.querySelectorAll('.bz-bench-panel details').forEach(d => d.open = true)")
    await p.js("document.querySelector('.bz-bench-panel').scrollTop = 1e6")
    await asyncio.sleep(SETTLE_S)
    await p.snap(f"play_checks_{tag(v)}")
    await check_panel(p, "play checks")
    if stub:  # the console's player is a stub (ROPLAY_SKILL_CMD): press it once, end to end, nothing moves
        await p.js("document.querySelector('.bz-bench-play').closest('section').querySelector('input[type=checkbox]').click()")
        await asyncio.sleep(0.3)
        await p.click(BUTTON, "Play on robot")
        await asyncio.sleep(4 * SETTLE_S)
        await p.snap("play_stub_pressed")
    # a hand-written action: no twin run, said plainly
    await p.click(SKILL, "go_to")
    await asyncio.sleep(SETTLE_S)
    await p.snap("go_to_no_twin")


async def action_steps(p: Page) -> None:
    """The planner pick on the demo table: its twin run starts by itself (minutes: the planner rehearses first)."""
    await p.click(CHIP, "Planned")
    await p.click(SKILL, "planner_pick")
    await asyncio.sleep(4 * SETTLE_S)
    await p.snap("planner_pick_running")
    v = await settle_run(p, "planner_pick", ACTION_WAIT_S)
    await p.snap(f"planner_pick_{tag(v)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="a running console (fake on the Mac)")
    ap.add_argument("--out", required=True, help="folder for the screenshots")
    ap.add_argument("--action", action="store_true", help="also show the planner pick (its twin run takes minutes)")
    ap.add_argument("--only-action", action="store_true", help="the planner pick alone (no gesture steps)")
    ap.add_argument("--press-stub", action="store_true",
                    help="press Play on robot once: ONLY against a fake console whose ROPLAY_SKILL_CMD is a stub player and "
                         "whose gate dir is its own (nothing moves); never on a console that reaches a robot")
    a = ap.parse_args()
    if not os.path.exists(CHROME):
        print("no Chrome at " + CHROME)
        return 2
    os.makedirs(a.out, exist_ok=True)
    cdp, tmp = free_port(), tempfile.mkdtemp(prefix="console_bench_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp}", f"--user-data-dir={tmp}/chrome",
                               "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{a.port}/")
        wait_http(f"http://127.0.0.1:{cdp}/json/version")
        problems = asyncio.run(shoot(a.port, cdp, a.out, a.action or a.only_action, a.press_stub, not a.only_action))
    finally:
        chrome.terminate()
        chrome.wait(5)
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(problems, indent=1) if problems else "", f"\n{len(problems)} problem(s); screenshots in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
