"""Screenshots (Mac, headless Chrome) of the Library's skill bench, driven like a person: pick a skill, rehearse it in
the twin, play it, flip to the detected space, add a box, open the Play on robot checks. From a running console.

    ROPLAY_BENCH_REGISTRIES=fixture=<dir> ROPLAY_SKILL_CMD=<a stub player> \
      .venv/bin/python -m roplay.runtime.g2.console.server --fake-feed --port 8811 --data <data with eyes looks> &
    .venv/bin/python scripts/console_bench_shots.py --port 8811 --out /tmp/console_bench_shots [--action]

Every run is a twin run on the console's machine (one at a time). Play on robot is not pressed (its checks are shot)
unless --press-stub: for a fake console whose player is a stub, to check the page -> safety socket -> player path.
--action also rehearses the planner pick (about two minutes). Exit 1 when a page logged an error or a run failed.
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
ACTION_WAIT_S = 600.0  # the planner pick: two to five minutes on this Mac (its stance search on a refusal)
POLL_S = 0.5
SKILL, SEG, BUTTON = ".bz-bench-skill b", ".bz-bench-ab .seg button, .bz-bench-box .seg button", "button"
# set a React-controlled field's value the way typing does
SET_VALUE = """((sel, i, v) => { const el = document.querySelectorAll(sel)[i]; if (!el) return false;
  const proto = el.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, v);
  el.dispatchEvent(new Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true })); return true })(%r, %d, %r)"""
VERDICT = "document.querySelector('.bz-bench-verdict .bz-pill')?.textContent || ''"
RUNNING = "[...document.querySelectorAll('.bz-bench-box')].some(b => b.classList.contains('run'))"


async def wait_run(p: Page, what: str, wait_s: float = RUN_WAIT_S) -> str:
    t0 = time.monotonic()
    await asyncio.sleep(SETTLE_S)
    while time.monotonic() - t0 < wait_s:
        if not await p.js(RUNNING) and await p.js(VERDICT):
            return await p.js(VERDICT)
        await asyncio.sleep(POLL_S)
    p.problems.append((what, "the run did not end in time"))
    return ""


async def click_text(p: Page, sel: str, text: str) -> None:
    await p.click(sel, text)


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
    fields = await p.js("[...document.querySelectorAll('.bz-bench-obs .bz-bench-num')].slice(0, 2).map(e => +e.value)")
    print(f"drag {name}: {before} -> {after}; fields {fields}")
    if not after or after == before or not fields or abs(fields[0] - after[0]) > 1e-3 or abs(fields[1] - after[1]) > 1e-3:
        p.problems.append(("drag", f"{name}: {before} -> {after}, fields {fields}"))
    await p.snap("bench_box_dragged")


ACTION_SEED = 1000
ACTION_BOX = ("0.6", "-0.35", "0.9", "0.1", "0.1", "0.2")  # x y z, size x y z (m)


async def shoot(port: int, cdp: int, out: str, action: bool, stub: bool, gestures: bool = True) -> list:
    base = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as s:
        tab = [t for t in await (await s.get(f"http://127.0.0.1:{cdp}/json")).json() if t["type"] == "page"][0]
        async with s.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            p = Page(ws, out)
            for domain in ("Runtime", "Log", "Page"):
                await p.call(domain + ".enable")
            await p.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False)
            await p.call("Page.navigate", url=base + "/#bench")
            await asyncio.sleep(3 * SETTLE_S)
            await p.snap("bench_list")
            if gestures:
                await gesture_steps(p, stub)
            if action:
                await action_steps(p)
            return p.problems


async def gesture_steps(p: Page, stub: bool) -> None:
    # a gesture: the empty space, rehearsed and played part way
    await click_text(p, SKILL, "wave")
    await asyncio.sleep(2 * SETTLE_S)
    await p.snap("bench_wave_scene")
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "wave empty")
    await click_text(p, BUTTON, "20×")
    await click_text(p, BUTTON, "Play")
    await asyncio.sleep(3)
    await click_text(p, BUTTON, "Pause")
    await p.snap(f"bench_wave_empty_{v.lower()}")
    # the detected space: the same settings, the adaptive version
    await click_text(p, SEG, "detected")
    await asyncio.sleep(SETTLE_S)
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "wave detected")
    await p.js(SET_VALUE % (".bz-bench-scrub input", 0, "45"))
    await asyncio.sleep(SETTLE_S)
    await p.snap(f"bench_wave_detected_{v.lower()}")
    # a box at the hand in the test scene: smaller, or a refusal that names it
    await click_text(p, SEG, "test scene")
    await asyncio.sleep(SETTLE_S)
    await click_text(p, BUTTON, "+ box")
    await asyncio.sleep(SETTLE_S)
    await drag_box(p, "box_1")
    for i, val in enumerate(("0.35", "-0.42", "1.05")):
        await p.js(SET_VALUE % (".bz-bench-obs .bz-bench-num", i, val))
    await asyncio.sleep(SETTLE_S)
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "wave box")
    await p.js(SET_VALUE % (".bz-bench-scrub input", 0, "40"))
    await asyncio.sleep(SETTLE_S)
    await p.snap(f"bench_wave_box_{v.lower()}")
    # a faster class and a time scale over its caps: what binds, and the refusal (the box taken away first)
    await click_text(p, BUTTON, "×")
    await click_text(p, SEG, "empty")
    await click_text(p, BUTTON, "transit")
    await p.js(SET_VALUE % (".bz-bench-box input[type=number]", 0, "3"))
    await asyncio.sleep(SETTLE_S)
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "wave transit fast")
    await p.snap(f"bench_wave_transit_over_{v.lower()}")
    # the params contract (a fixture skill that declares two) and Play on robot against the stub player
    await click_text(p, SKILL, "fixture_nod_realok")
    await asyncio.sleep(2 * SETTLE_S)
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "fixture realok")
    await asyncio.sleep(2 * SETTLE_S)
    await p.js("document.querySelector('.bz-bench-panel').scrollTop = 1e6")
    await asyncio.sleep(SETTLE_S)
    await p.snap(f"bench_play_checks_{v.lower()}")
    if stub:  # the console's player is a stub (ROPLAY_SKILL_CMD): press it once, end to end, nothing moves
        await p.js("document.querySelector('.bz-bench-play').closest('section').querySelector('input[type=checkbox]').click()")
        await asyncio.sleep(0.3)
        await click_text(p, BUTTON, "Play on robot")
        await asyncio.sleep(4 * SETTLE_S)
        await p.snap("bench_play_stub_pressed")
    await click_text(p, SKILL, "fixture_nod")
    await asyncio.sleep(2 * SETTLE_S)
    await p.js(SET_VALUE % (".bz-bench-box input[type=range]", 1, "0.6"))
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "fixture params")
    await p.snap(f"bench_params_{v.lower()}")


async def action_steps(p: Page) -> None:
    """The planner pick on a demo table with a box beside the bin side of the work area (a refusal that names it and
    a stance that would work, about two minutes; seed 0 with the default box took over ten)."""
    await click_text(p, SKILL, "planner_pick")
    await asyncio.sleep(4 * SETTLE_S)
    await p.js(SET_VALUE % (".bz-bench-box input[type=number]", 0, str(ACTION_SEED)))
    await asyncio.sleep(4 * SETTLE_S)
    await click_text(p, BUTTON, "+ box")
    await asyncio.sleep(SETTLE_S)
    for i, val in enumerate(ACTION_BOX):
        await p.js(SET_VALUE % (".bz-bench-obs .bz-bench-num", i, val))
    await asyncio.sleep(SETTLE_S)
    await click_text(p, BUTTON, "Rehearse in twin")
    v = await wait_run(p, "planner_pick box", ACTION_WAIT_S)
    await p.snap(f"bench_pick_box_{v.lower()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="a running console (fake on the Mac)")
    ap.add_argument("--out", required=True, help="folder for the screenshots")
    ap.add_argument("--action", action="store_true", help="also rehearse the planner pick (about two minutes)")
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
