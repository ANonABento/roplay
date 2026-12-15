"""Where a relative input path points: the checkout's root, never the process' working directory.

The voice process runs with its cwd at the checkout's root (live.sh: `cd $SRC; python -m roplay.runtime.g2.voice.run`),
so its relative defaults ("configs/voices.yaml", "data/robot/a4/demo_table.yaml") were meant as the checkout's files
(warm.py's FILE_OPTS digests them so too). Read relative to the cwd they named a different file -- or none, and a
silent fallback -- for any other cwd (a Mac run from a scratch folder, a worktree). `repo_path` makes them the
checkout's whatever the cwd: on the Thor the same file as before.

$ROPLAY_DATA paths (the robot's own records: the grip log, poses, ...) are absolute already ($ROPLAY_DATA or
/data/roplay) and don't go through here."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

REPO = Path(__file__).resolve().parents[1]


def repo_path(p: Optional[Union[str, os.PathLike]]) -> Optional[str]:
    """`p` as an absolute path: an absolute one as is ('~' expanded), a relative one under the checkout's root.
    None / "" stay as they are."""
    if p is None or str(p) == "":
        return p  # type: ignore[return-value]
    q = Path(os.path.expanduser(str(p)))
    return str(q if q.is_absolute() else REPO / q)
