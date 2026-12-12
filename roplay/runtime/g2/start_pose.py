"""The console's start pose, read the way the console and RESET read it (nothing here writes or moves anything).

- its name: the console's Setup (`start_pose` in $ROPLAY_DATA/console.json, console/server.py load_settings), else
  $ROPLAY_START_POSE, else "default" (server.py's own default for --start-pose);
- its joints: $ROPLAY_DATA/poses.json, as `home.py go` drives to them (home.load + home.full_pose: the saved arms, and
  the torso and head as saved, else home.REST). Grippers are not part of it here (a gesture never moves them).

`act(rest)` (roplay.runtime.g2.real_gestures) goes there. None when no pose of that name is saved: RESET refuses then
too ("it won't drive to a guessed pose"), and so does rest.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Optional

DEFAULT_NAME = "default"  # console/server.py: --start-pose default and home.py's default pose name
ENV_NAME = "ROPLAY_START_POSE"
SETTINGS_FILE, POSES_FILE = "console.json", "poses.json"  # under $ROPLAY_DATA (console/server.py, home.py)
NAME_OK = re.compile(r"^[a-z0-9_]{1,40}$")  # a pose name the console accepts (= console/server.py ID)


def data_dir() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))  # (home.py POSES, server.py data: the same default)


def start_pose_name(data: Optional[Path] = None) -> str:
    try:
        s = json.loads(((data or data_dir()) / SETTINGS_FILE).read_text())
    except (OSError, ValueError):
        s = {}
    name = s.get("start_pose") if isinstance(s, dict) else None
    if isinstance(name, str) and NAME_OK.match(name):
        return name
    return os.environ.get(ENV_NAME) or DEFAULT_NAME


def start_pose_joints(data: Optional[Path] = None) -> Optional[Dict[str, float]]:
    """{joint: rad} of the start pose (arms, torso, head), or None when it is not saved."""
    from roplay.runtime.g2 import home

    d = data or data_dir()
    pose = home.load(start_pose_name(d), path=str(d / POSES_FILE))
    if pose is None:
        return None
    joints, _grips = home.full_pose(pose)
    return {k: float(v) for k, v in joints.items()}
