"""Run the depth model over a clip folder and store the points, from the depth model's own Python environment.

    HF_HUB_OFFLINE=1 ~/.venvs/roplay-factory-depth/bin/python scripts/factory/asset_points.py CLIP_FOLDER [--device mps] [--force]

MoGe-2 lives in its own venv on the Mac (torch + moge, no pydantic / mujoco); the factory runs in the repo's venv
(no torch). So the depth step is its own command: it writes `<frame>/points.npy` into the clip folder
(roplay/factory/assets/provider.py), and the sim-build stage then reads them (depth "stored"). Nothing leaves the
machine: the weights come from the local Hugging Face cache (HF_HUB_OFFLINE=1 keeps the loader off the network).

The script imports roplay.factory.assets without running roplay/factory/__init__.py (which needs pydantic).
"""

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
for name, path in (("roplay", REPO / "roplay"), ("roplay.factory", REPO / "roplay" / "factory")):
    if name not in sys.modules:  # the packages as bare namespaces: their submodules import, their __init__ does not run
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod

from roplay.factory.assets.provider import main  # noqa: E402

if __name__ == "__main__":
    main()
