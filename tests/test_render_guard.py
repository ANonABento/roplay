"""The render guard (roplay.sim.gl) and the voice flow without rendering.

12-08 on the Thor: a twin pick + discard in a voice session aborted the process. MUJOCO_GL was unset, GLFW had
no display, the drop check's frame before the pick failed to make a GL context (caught), and the frame after the
drop made a second mujoco.Renderer -- which aborts the process (libc++abi recursive static init) after a failed
one. So: no renderer is ever made when the process can't render, a failed one turns rendering off for good, and
the drop says "couldn't check" instead of crashing (or claiming it saw the item land)."""

import threading
from pathlib import Path

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.sim import gl

SCENE = str(Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml")


@pytest.fixture
def made(monkeypatch):
    """Counts mujoco.Renderer constructions (and makes none)."""
    import mujoco

    calls = []

    class Counting:
        def __init__(self, *a, **k):
            calls.append(a)
            raise AssertionError("a renderer was made with rendering off")

    monkeypatch.setattr(mujoco, "Renderer", Counting)
    gl.reset_for_tests()
    yield calls
    gl.reset_for_tests()


@pytest.fixture
def no_render(monkeypatch, made):
    monkeypatch.setenv("ROPLAY_RENDER", "0")
    return made


def test_rendering_off_makes_no_renderer(no_render):
    assert not gl.available()
    with pytest.raises(gl.RenderUnavailable, match="ROPLAY_RENDER"):
        gl.renderer(None, 48, 64)
    assert no_render == []


def test_a_renderer_that_fails_turns_rendering_off_for_good(monkeypatch):
    """The first GL failure is an exception; a second try would abort the process: it never happens."""
    import mujoco

    gl.reset_for_tests()
    calls = []

    class Fails:
        def __init__(self, *a, **k):
            calls.append(a)
            raise mujoco.FatalError("an OpenGL platform library has not been loaded into this process")

    monkeypatch.setattr(mujoco, "Renderer", Fails)
    monkeypatch.setattr(gl, "_decide", lambda: {"ok": True, "why": "", "backend": "test", "env": {}, "tried": []})
    try:
        for _ in range(3):
            with pytest.raises(gl.RenderUnavailable, match="failed to build"):
                gl.renderer(None, 48, 64)
        assert len(calls) == 1 and not gl.available()
    finally:
        gl.reset_for_tests()


def test_glfw_is_never_initialised_off_the_main_thread(monkeypatch, made):
    monkeypatch.setattr(gl, "_decide", lambda: {"ok": True, "why": "", "backend": "glfw", "env": {}, "tried": []})
    monkeypatch.setattr(gl, "_glfw_backend", lambda: True)
    err = []

    def run():
        try:
            gl.renderer(None, 48, 64)
        except gl.RenderUnavailable as e:
            err.append(str(e))

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert err and "main thread" in err[0] and made == []


def test_a_rehearsal_workers_stop_passes_through(monkeypatch, made):
    """rehearse_par's workers send a render's piece back to the parent: that stop comes first, untouched."""
    from roplay.sim import rehearse_par

    rehearse_par._no_rendering()  # (mujoco.Renderer restored by the fixture's monkeypatch)
    with pytest.raises(rehearse_par.WorkerCannotRender):
        gl.renderer(None, 48, 64)
    assert gl.status()["ok"] is None  # no render check run in a worker


def test_on_a_headless_linux_the_software_egl_device_is_chosen(monkeypatch):
    """The Thor: NVIDIA's EGL lists no devices, Mesa's hardware ones hang or crash (never tried), Mesa's
    software device (index 2) renders: MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=2."""
    monkeypatch.setattr(gl.sys, "platform", "linux")
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "ROPLAY_RENDER", "ROPLAY_EGL_DEVICE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(gl, "egl_devices", lambda: ["EGL_EXT_device_drm EGL_EXT_device_drm_render_node"] * 2
                        + ["EGL_MESA_device_software EGL_EXT_device_drm_render_node"])
    probed = []

    def probe(env):
        probed.append(dict(env))
        return env.get("MUJOCO_EGL_DEVICE_ID") == "2", ""

    monkeypatch.setattr(gl, "probe", probe)
    st = gl._decide()
    assert st["ok"] and st["env"] == {"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "2"}, st
    assert probed == [{"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "2"}]  # the hardware devices never tried
    monkeypatch.setattr(gl, "egl_devices", lambda: None)  # no EGL at all, no display: off, and why
    st = gl._decide()
    assert not st["ok"] and "no display" in st["why"]


def test_the_ready_pose_view_check_needs_no_rendering(no_render):
    """The view check casts rays (roplay.motion.ready.ViewCheck): it answers with rendering off, no renderer made."""
    from roplay.motion.ready import hidden_px
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    r = SimRobot(scene=to_scene(load(SCENE), 0), sensor_noise=False)
    assert hidden_px(r, {}) == {"keep": 0, "table": 0}  # (the arms as they are: nothing moved, nothing hidden)
    assert no_render == []


@pytest.mark.parametrize("lands", ["bin", "table"])
def test_twin_pick_and_discard_by_voice_without_rendering_goes_by_twin_truth(monkeypatch, tmp_path, no_render, lands):
    """The crash's flow -- arm in the twin, no eyes, "put the can in the bin" -- with no rendering: the drop is
    "unchecked" with the reason (the vision check never ran), and the receipt goes by where the simulator has the
    can, labelled "twin truth (drop check not exercised)" -- never "I saw it land", never checked."""
    import mujoco

    from roplay.sim.skills import SimSkills
    from roplay.voice import table_live
    from roplay.voice.brain_link import BrainVoice
    from roplay.voice.table_live import TWIN_TRUTH, TableLive

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    moves = []

    def pick(self, obj, _again=True):  # stand-ins for the motion (the drop check's wiring is what's tested)
        moves.append(("pick", obj.object_id))
        self.held = type("H", (), {"item": obj.object_id, "arm": "right", "extents": (0.066, 0.066, 0.12),
                                   "picked_from": None})()
        return self._rc("pick", "done", f"Holding {obj.object_id}.", self.r.now())

    def discard(self, obj):
        moves.append(("discard", obj.object_id))
        self.held = None
        if lands == "bin":  # the twin's can, put in the bin (else it stays on the table)
            m, d, b = self.r.m, self.r.d, self.r.venue.bin
            adr = int(m.jnt_qposadr[m.body(obj.object_id).jntadr[0]])
            d.qpos[adr:adr + 3] = [b.pose.x, b.pose.y, b.z + 0.06]
            mujoco.mj_forward(m, d)
        return self._rc("discard", "done", f"{obj.object_id} in the bin.", self.r.now())

    monkeypatch.setattr(SimSkills, "pick", pick)
    monkeypatch.setattr(SimSkills, "discard", discard)

    def decide(msgs):  # by the tool results so far (the read-back's own line is an assistant message too)
        k = len([m for m in msgs if m["role"] == "tool"])
        return [Decision("Sure.", "order", {"items": "can"}), Decision("", "fetch", {"item": "can"}),
                Decision("Done.")][min(k, 2)]

    # (the order's read-back -- on by default since b812c71, tested in test_readback -- is off here: the script
    # has no "yes" turn and the drop check, not the read-back, is what's under test)
    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="twin", readback=False)
    bv = BrainVoice(t.brain, progress_after_s=1e9)
    list(bv.stream("Put the can in the bin."))
    assert moves == []  # the order is read back first and nothing moves before the yes (b812c718, merged a9bccbfd)
    list(bv.stream("Yes."))
    bv._worker.join(60)
    assert [m[0] for m in moves][:2] == ["pick", "discard"]
    drop = t.drops[0]
    assert drop["where"] == "unchecked" and "no camera render" in drop["why"], t.drops
    assert drop["twin_truth"]["label"] == TWIN_TRUTH and drop["twin_truth"]["in_bin"] == (lands == "bin"), drop
    fetch = [s.receipt for s in t.brain.turns[-1].steps if s.decision.tool == "fetch"][0]
    assert "saw it land" not in fetch.say and (fetch.data or {}).get("checked") is not True, fetch
    if lands == "bin":
        assert fetch.status == "done" and TWIN_TRUTH in fetch.say, fetch
        assert fetch.data["verdict"] == f"in the bin ({TWIN_TRUTH})", fetch.data
    else:
        assert fetch.status != "done", fetch
    assert no_render == []  # never a renderer: nothing that could abort the process
    t.close(bv)
