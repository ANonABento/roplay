"""Where a look's time goes (eyes/timing.py, scripts/eyes_scene.py): every stage timed into result.json
and look.json, one "timing:" line printed, in a one-shot look and in the warm worker -- and the look's
outputs untouched (the same scene.yaml, marked.png, masks and look/result fields whichever path ran).

A real 12-05 look (data/robot/eyes/looks_1205) is replayed with a segmenter that answers from its saved
masks (no model on the Mac)."""

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from roplay.perception.eyes.segment import Mask, _box_iou, _tight_box
from roplay.perception.eyes.timing import Stages, TimedSegmenter, TimedVlm
from roplay.sim.g2_model import G2_SRC

needs_model = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

ROOT = Path(__file__).resolve().parents[1]
LOOK = ROOT / "data" / "robot" / "eyes" / "looks_1205" / "20261205_165715"
TIMING_KEYS = {"timings", "calls", "stages", "stages_total", "warm", "secs", "t"}


class SavedMasks:
    """Answers from a saved look's masks: a box prompt -> the saved mask that box fits best; the asked
    phrase -> the chosen object's mask; "container"/"bin" -> the bin's."""

    def __init__(self, d):
        z = np.load(Path(d) / "masks.npz")
        H, W = z["_shape"]
        self.m = {k: np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in z.files if k != "_shape"}
        lk = json.loads((Path(d) / "look.json").read_text())
        self.chosen, self.bin, self.phrase = lk["chosen"], lk["bin"], lk["phrase"]
        self.device = "nowhere"

    def encode(self, rgb):
        return {"shape": rgb.shape[:2]}

    def boxes(self, enc, boxes, points=None):
        out = []
        for b in boxes:
            k, m = max(self.m.items(), key=lambda kv: _box_iou(_tight_box(kv[1]), b))
            ok = _box_iou(_tight_box(m), b) >= 0.3
            out.append(Mask(m.copy() if ok else np.zeros(enc["shape"], bool), 0.9 if ok else 0.0,
                            _tight_box(m) if ok else (0, 0, 0, 0)))
        return out

    def text(self, enc, phrase, threshold=0.3):
        k = self.bin if phrase in ("container", "bin") else (self.chosen if phrase in self.phrase else None)
        return [Mask(self.m[k].copy(), 0.85, _tight_box(self.m[k]), phrase)] if k else []


def _eyes_scene():
    spec = importlib.util.spec_from_file_location("eyes_scene_t", ROOT / "scripts" / "eyes_scene.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_timed_proxies_answer_as_the_model_does_and_count_each_call():
    st = Stages()
    raw = SavedMasks(LOOK)
    seg = TimedSegmenter(raw, st)
    enc = seg.encode(np.zeros((400, 640, 3), np.uint8))
    box = _tight_box(raw.m[raw.chosen])
    a, b = seg.boxes(enc, [box, box]), raw.boxes(enc, [box, box])
    assert all((x.mask == y.mask).all() and x.score == y.score for x, y in zip(a, b))
    assert seg.text(enc, "white cube")[0].mask.sum() == raw.m[raw.chosen].sum()
    assert seg.device == "nowhere" and hasattr(seg, "device") and not hasattr(seg, "nothing")

    class V:
        text_only = True

        def ask(self, img, prompt, max_tokens=10):
            time.sleep(0.01)
            return "said"

    v = TimedVlm(V(), st)
    assert v.ask(None, "p", max_tokens=3) == "said" and v.text_only is True
    with st("find"):
        time.sleep(0.01)
    c = st.calls()
    assert c["seg_encode"]["n"] == 1 and c["seg_boxes"]["n"] == 2 and c["seg_text:white cube"]["n"] == 1
    assert c["vlm_ask"]["s"] >= 0.01 and st.stages()["find"] >= 0.01
    line = st.summary(min_s=0.0)
    assert line.startswith("timing: ") and "find" in line and "vlm_ask 1x" in line and "total" in line


def _run(es, tmp, warm: bool, monkeypatch):
    ap = es.parser()
    a = ap.parse_args([str(LOOK), "the white cube", "--vlm", "none", "--out", str(tmp)])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if warm:
            rc = es.look(ap, a, seg=SavedMasks(LOOK), warm_load_s=1.25)
        else:
            import roplay.perception.eyes.segment as segment

            monkeypatch.setattr(segment, "make_segmenter", lambda kind=None: SavedMasks(LOOK))
            rc = es.look(ap, a)
    d = next(Path(tmp).iterdir())
    return rc, buf.getvalue(), d


def _outputs(d):
    """Every file of the look, the timing fields and the stamp taken out."""
    out = {}
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        k = re.sub(r"\d{8}_\d{6}(_\d{3})?", "S", str(p.relative_to(d)))
        if p.suffix == ".json":
            j = json.loads(p.read_text())
            for t in TIMING_KEYS:
                j.pop(t, None)
            j.pop("scene", None)  # the path: another folder
            out[k] = json.dumps(j)
        elif p.suffix == ".yaml":
            out[k] = p.read_text().split("\n", 1)[1]  # header line: the stamp
        else:
            out[k] = p.read_bytes()
    return out


@needs_model
@pytest.mark.slow
def test_a_look_times_every_stage_and_the_outputs_are_the_same_either_way(tmp_path, monkeypatch):
    es = _eyes_scene()
    rc1, out1, d1 = _run(es, tmp_path / "warm", True, monkeypatch)
    rc2, out2, d2 = _run(es, tmp_path / "oneshot", False, monkeypatch)
    assert rc1 == rc2 == 0
    assert _outputs(d1) == _outputs(d2)  # timing is observation only

    for out, d, warm in ((out1, d1, True), (out2, d2, False)):
        res = json.loads(next(d.glob("*_look/result.json")).read_text())
        look = json.loads(next(d.glob("*_look/look.json")).read_text())
        st = res["stages"]
        for k in ("seg_load", "frames", "scene_load", "scene_depth", "scene_cloud", "scene_robot_cut", "scene_regions",
                  "objects_encode", "objects_masks", "objects_fuse", "objects_merge", "objects_tidy", "objects_bin",
                  "vlm_check", "find", "vlm_physics", "tabletop_items", "tabletop_obstacles", "tabletop_keepout_views",
                  "write_look", "write_scene", "write_marked", "write_result"):
            assert k in st and st[k] >= 0.0, k
        assert "capture" not in st  # a saved look: nothing captured
        assert res["calls"]["seg_encode"]["n"] == 1 and res["calls"]["seg_boxes"]["n"] >= 1
        assert "seg_text:white cube" in res["calls"] and "seg_text:container" in res["calls"]
        assert sum(st.values()) <= res["stages_total"] + 1e-3
        assert res["warm"] == {"worker": warm, "worker_load_s": 1.25 if warm else None}
        assert {k: look["timings"][k] for k in st} == st and look["calls"] == res["calls"]
        lines = out.splitlines()
        assert lines[-2].startswith("timing: ") and "total" in lines[-2]
        assert re.findall(r"^scene: (\S+)", out, re.M)[-1].endswith("scene.yaml")  # what eyes_look reads


@needs_model
@pytest.mark.slow
def test_the_warm_worker_reports_the_stages_of_each_look(tmp_path):
    from roplay.runtime.g2.eyes_server import ask

    short = tempfile.mkdtemp(prefix="rpt")  # (a unix socket path must be short)
    sock = os.path.join(short, "w.sock")
    flags = ["--seg", "projection", "--vlm", "none", "--out", str(tmp_path / "out"), str(LOOK)]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "ROPLAY_EYES_WARM_S": "20"}
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "eyes_scene.py"), "--serve", sock] + flags,
                         cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(200):
            if os.path.exists(sock):
                break
            time.sleep(0.1)
        r = ask(sock, {"phrase": "the white cube", "flags": flags}, timeout_s=120)
        assert "timing: " in r["out"], r["out"][-800:]
        res = json.loads(next((tmp_path / "out").glob("*/*_look/result.json")).read_text())
        assert res["warm"]["worker"] is True and res["warm"]["worker_load_s"] is not None
        assert res["stages"]["seg_load"] < 0.01 and "scene_depth" in res["stages"]
    finally:
        p.kill()
        p.communicate()
        shutil.rmtree(short, ignore_errors=True)
