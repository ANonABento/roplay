"""The console app loads three stylesheets into one page. A short class defined on its own in one and used by another
has broken two screens (12-08: `.lg` squeezed System's log rows, `.g` collapsed the keyboard sheet). This fails on
the next one. Shared utility classes are listed."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "console_app" / "src"
SHARED = {"hint", "mono", "nav", "num", "pane", "pill", "sess", "tl", "top"}  # base utilities, meant for both


def _read(*names):
    return "".join(re.sub(r"/\*.*?\*/", "", (SRC / n).read_text(), flags=re.S) for n in names)


def _bare(css):
    out = set()
    for sel in re.findall(r"(?:^|\})\s*([^{}@]+)\{", css):
        for part in sel.split(","):
            m = re.match(r"^\.([\w-]+)(?:[.:\[][^\s>+~]*)?$", part.strip())
            if m:
                out.add(m.group(1))
    return out


def _used(css):
    return set(re.findall(r"\.([a-zA-Z][\w-]*)", css))


def test_no_lone_class_of_one_sheet_is_styled_by_the_other():
    base, world = _read("styles.css"), _read("v3/v3.css", "next/next.css")
    clash = (_bare(world) & _used(base)) | ((_bare(base) & _used(world)) - SHARED)
    assert not clash, sorted(clash)
