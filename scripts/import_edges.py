"""Package boundaries as a ratchet: which roplay package imports which (top-level and lazy imports alike).

    python scripts/import_edges.py            # exit 1 on a new package-to-package import, or roplay importing scripts/tests
    python scripts/import_edges.py --update   # accept today's edges (say why in the commit message)

tests/import_edges.json lists every allowed edge "a -> b" (a imports b). The graph is tangled today; the rule is
that it gets no worse: a new edge is a design decision, not a side effect. Removed edges drop out with --update.
`roplay.runtime.<x>` counts as its own package (g2, navigation, ...).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import List, Optional, Set

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "tests" / "import_edges.json"


def package(mod: str) -> Optional[str]:
    p = mod.split(".")
    if p[0] in ("scripts", "tests"):
        return p[0]
    if p[0] != "roplay" or len(p) < 2:
        return None
    return "runtime." + p[2] if p[1] == "runtime" and len(p) > 2 else p[1]


def edges() -> Set[str]:
    out: Set[str] = set()
    for f in sorted((REPO / "roplay").rglob("*.py")):
        rel = f.relative_to(REPO).with_suffix("")
        src = package(".".join(rel.parts))
        if src is None or len(rel.parts) < 3:  # roplay/<file>.py: no package of its own
            continue
        try:
            tree = ast.parse(f.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            mods: List[str] = []
            if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods = [f"{n.module}.{a.name}" for a in n.names] if n.module in ("roplay", "roplay.runtime") else [n.module]
            elif isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            for m in mods:
                dst = package(m)
                if dst and dst != src:
                    out.add(f"{src} -> {dst}")
    return out


def main(argv: List[str]) -> int:
    now = edges()
    if "--update" in argv:
        BASELINE.write_text(json.dumps(sorted(now), indent=1) + "\n")
        print(f"import edges: {len(now)} accepted")
        return 0
    base = set(json.loads(BASELINE.read_text())) if BASELINE.exists() else set()
    bad = sorted(e for e in now if e.endswith(("-> scripts", "-> tests")))
    new = sorted(now - base - set(bad))
    for e in bad:
        print(f"import edges: {e}: roplay must not import scripts/ or tests/")
    for e in new:
        print(f"import edges: new package dependency {e} (move the code, or accept with --update and say why)")
    gone = sorted(base - now)
    if gone:
        print(f"import edges: {len(gone)} edge(s) gone, run --update: " + ", ".join(gone[:8]))
    print("import edges: ok" if not (bad or new) else "import edges: FAILED")
    return 1 if (bad or new) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
