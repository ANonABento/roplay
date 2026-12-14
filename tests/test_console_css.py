"""The console app loads three stylesheets into one page: ui/base.css (the light bar and panes), world/world.css (the
dark work area) and app.css (the pages' layout over both). A short class defined on its own in one and used by another
has broken two screens (12-08: `.lg` squeezed System's log rows, `.g` collapsed the keyboard sheet). This fails on the
next one:
- base.css and world.css don't style each other's lone classes (shared utility classes are listed);
- a class app.css defines on its own is used by neither of them, and no class is defined on its own in two sheets.
app.css may reach into the other two with scoped rules (`.nconv>.pane`): that is its job."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "console_app" / "src"
SHARED = {"hint", "lbl", "mono", "nav", "num", "pane", "pill", "pop", "sess", "tl", "top"}  # base utilities, meant for both


def _read(name):
    return re.sub(r"/\*.*?\*/", "", (SRC / name).read_text(), flags=re.S)


def _bare(css):
    """Classes a sheet defines on their own: `.x{`, `.x.mod{`, `.x:hover{` (not `.a .x{`)."""
    out = set()
    for sel in re.findall(r"(?:^|\})\s*([^{}@]+)\{", css):
        for part in sel.split(","):
            m = re.match(r"^\.([\w-]+)(?:[.:\[][^\s>+~]*)?$", part.strip())
            if m:
                out.add(m.group(1))
    return out


def _used(css):
    return set(re.findall(r"\.([a-zA-Z][\w-]*)", css))


def test_no_lone_class_of_one_sheet_is_styled_by_another():
    base, world, app = _read("ui/base.css"), _read("world/world.css"), _read("app.css")
    clash = (_bare(world) & _used(base)) | ((_bare(base) & _used(world)) - SHARED)
    assert not clash, f"base.css / world.css: {sorted(clash)}"
    clash = _bare(app) & (_used(base) | _used(world))
    assert not clash, f"app.css defines what another sheet uses: {sorted(clash)}"
    twice = (_bare(base) & _bare(world)) | (_bare(base) & _bare(app)) | (_bare(world) & _bare(app))
    assert not twice, f"defined on its own in two sheets: {sorted(twice)}"


def test_the_check_itself_sees_a_clash():
    assert _bare(".lg{display:flex}.a .b{x:1}\n.c.on,.d:hover{y:2}") == {"lg", "c", "d"}
    assert "lg" in _used(".x .lg div{display:grid}")


def test_the_factory_tabs_own_classes_are_prefixed():
    """pages/factory/factory.css loads with the Factory tab, into the same page: every class it defines on its own is
    bz-* (or the tab's root, .bz), so it can't restyle a class of the three sheets above."""
    bare = _bare(_read("pages/factory/factory.css"))
    assert not {c for c in bare if c != "bz" and not c.startswith("bz-")}
    assert not bare & (_used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css")))



def test_the_chromes_own_classes_are_prefixed():
    """ui/chrome.css (the v2 chrome, plan console_redesign_1213 M1) loads into the same page: every class it defines on
    its own is cx-* (or its root, .cx), and no other sheet styles them."""
    bare = _bare(_read("ui/chrome.css"))
    assert bare and not {c for c in bare if c != "cx" and not c.startswith("cx-")}
    others = _used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css"))
    assert not bare & others


def test_the_session_pages_own_classes_are_prefixed():
    """pages/setup/session.css (the Session stepper, plan console_redesign_1213 M5) loads into the same page: every
    class it defines on its own is ss-*, and no other sheet styles them."""
    bare = _bare(_read("pages/setup/session.css"))
    assert bare and not {c for c in bare if not c.startswith("ss-")}
    others = _used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css"))
    assert not bare & others


def test_the_palettes_own_classes_are_prefixed():
    """ui/palette.css (the command palette, plan console_redesign_1213 M7) loads into the same page: every class it
    defines on its own is pk-* (or its root, .pk), and no other sheet styles them."""
    bare = _bare(_read("ui/palette.css"))
    assert bare and not {c for c in bare if c != "pk" and not c.startswith("pk-")}
    others = _used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css"))
    assert not bare & others


def test_the_live_pages_own_classes_are_prefixed():
    """pages/operate/live.css (Live's layout bar and task card, plan console_redesign_1213 M8) loads into the same page:
    every class it defines on its own is lv-* (or its root, .lv), and no other sheet styles them."""
    bare = _bare(_read("pages/operate/live.css"))
    assert bare and not {c for c in bare if c != "lv" and not c.startswith("lv-")}
    others = _used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css"))
    assert not bare & others


def test_the_places_pages_own_classes_are_prefixed():
    """pages/places/places.css (Places and the nav map, plan console_redesign_1213 M10) loads into the same page: every
    class it defines on its own is pl-* (or the page root, .pl), and no other sheet styles them."""
    bare = _bare(_read("pages/places/places.css"))
    assert bare and not {c for c in bare if c != "pl" and not c.startswith("pl-")}
    others = _used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css"))
    assert not bare & others


def test_the_runs_pages_own_classes_are_prefixed():
    """pages/runs/runs.css (Runs, plan console_redesign_1213 M9) loads into the same page: every class it defines on its
    own is rn-* (or the page root, .rn), and no other sheet styles them."""
    bare = _bare(_read("pages/runs/runs.css"))
    assert bare and not {c for c in bare if c != "rn" and not c.startswith("rn-")}
    others = _used(_read("ui/base.css")) | _used(_read("world/world.css")) | _used(_read("app.css"))
    assert not bare & others
