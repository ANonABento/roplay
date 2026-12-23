"""Console v2 M7 (plan console_redesign_1213 g4, user Q44): the palette's "Play <skill> on the robot" is a held
skill_play built from the skill's newest rehearsal. The page reads the run's spec from GET /bench/runs/<id>?from=<huge>
(no frames) and sends {run, spec}; the robot checks it exactly as a Play from the Skills page. These pin that the spec
read that way passes the bench's "same spec" check (it would be pointless otherwise), that the read carries no frames,
and that the bench still refuses a stale one (the palette never decides alone)."""

import json
import time

import pytest

pytest.importorskip("aiohttp")
from test_console_server import console  # noqa: E402,F401  (the console fixture)
from test_console_bench import _passed_run  # noqa: E402

from roplay.runtime.g2.console import bench as B  # noqa: E402

HUGE = 2 ** 53 - 1  # the page's Number.MAX_SAFE_INTEGER


def _spec_as_the_palette_reads_it(r):
    return json.loads(json.dumps(r.view(HUGE)))["spec"]  # (through JSON, as over HTTP)


def test_the_spec_the_palette_reads_passes_the_same_spec_check(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    r = _passed_run(b, tmp_path)
    r.frames = {"time": [0.0, 0.1], "q": [[0.0], [0.1]], "base": [], "b": []}
    v = r.view(HUGE)
    assert v["frames"]["time"] == [] and v["scene"] is None  # the read is light: no frames, no scene
    spec = B.normal_spec(b.vendor_spec(_spec_as_the_palette_reads_it(r)))  # what play() compares
    by = {x["name"]: x for x in b.checks(r, spec)}
    assert by["rehearsed"]["ok"], by["rehearsed"]


def test_the_robot_still_refuses_a_stale_rehearsal_from_the_palette(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    r = _passed_run(b, tmp_path)
    r.ended = time.time() - B.REHEARSAL_MAX_AGE_S - 1
    by = {x["name"]: x for x in b.checks(r, B.normal_spec(_spec_as_the_palette_reads_it(r)))}
    assert not by["rehearsed"]["ok"] and "min old" in by["rehearsed"]["why"]
