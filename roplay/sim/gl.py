"""Offscreen rendering, guarded: every twin render in a long-lived process (the voice loop) goes through here.

Why (12-08, the Thor, a voice session with the arm in the twin): MUJOCO_GL was unset, so mujoco picked GLFW,
which has no display there. The first `mujoco.Renderer` (the drop check's frame before the pick) raised
FatalError ("an OpenGL platform library has not been loaded") -- caught, the frame skipped -- but a failed
MjrContext leaves a C++ function-local static half-initialised: the next `mujoco.Renderer` in that process
(the frame after the drop) aborted it (libc++abi "__cxa_guard_acquire detected recursive initialization").
An abort can't be caught, so the guard must stop the second construction, not catch it:

- `configure()` decides once per process whether rendering works, before anything renders: on Linux it picks
  an EGL device in a subprocess (NVIDIA's first, then Mesa's software device -- the Thor's NVIDIA EGL lists
  no devices and Mesa's hardware ones hang or crash; the software device renders) and proves it with a
  two-renderer probe in a child process (a crash or a hang there costs nothing here). With a background
  thread it costs the voice loop's start nothing.
- `renderer(m, h, w)` is mujoco.Renderer when rendering works, else RenderUnavailable (an Exception: the
  callers' honest "couldn't check" path). A renderer that fails to construct anyway turns rendering off for
  the process, so there is never a second try. GLFW is never initialised off the main thread.

ROPLAY_RENDER=0 turns rendering off; ROPLAY_EGL_DEVICE=<index> forces the EGL device.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

log = logging.getLogger(__name__)

OFF_WORDS = ("0", "off", "false", "no", "disable", "disabled")
GLFW_WORDS = ("", "glfw", "enable", "enabled", "on", "true", "1")
DEVICES_TIMEOUT_S = 20.0
PROBE_TIMEOUT_S = 40.0
WAIT_S = 120.0  # a render asked for while the decision runs waits this long for it

_lock = threading.Lock()
_done = threading.Event()
_started = False
_state: Dict[str, object] = {"ok": None, "why": "", "backend": "", "secs": 0.0, "tried": []}


class RenderUnavailable(RuntimeError):
    """No offscreen rendering in this process (the reason is the message): skip the image, say so."""


# -- the probes (child processes: a crash or a hang there is just a "no") ---------------------------------
_DEVICES = r"""
import ctypes, json, os
os.environ["PYOPENGL_PLATFORM"] = "egl"
from mujoco.egl import egl_ext as E
lib = ctypes.CDLL("libEGL.so.1")
gpa = lib.eglGetProcAddress; gpa.restype = ctypes.c_void_p; gpa.argtypes = [ctypes.c_char_p]
q = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(gpa(b"eglQueryDeviceStringEXT"))
out = []
for dev in E.eglQueryDevicesEXT():
    p = dev if isinstance(dev, int) else ctypes.cast(dev, ctypes.c_void_p).value
    out.append((q(p, 0x3055) or b"").decode())  # EGL_EXTENSIONS
print("DEVICES" + json.dumps(out))
"""

_RENDER = r"""
import threading, mujoco
XML = ('<mujoco><visual><global offwidth="64" offheight="48"/></visual><worldbody><light pos="0 0 2"/>'
       '<geom type="box" size=".1 .1 .1"/><camera name="c" pos="0 -1 0.3" xyaxes="1 0 0 0 0 1"/></worldbody></mujoco>')
m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
res = []
def run():  # twice, off the main thread: as the voice loop's brain thread renders (a second try is what aborted)
    for _ in range(2):
        r = mujoco.Renderer(m, 48, 64); r.update_scene(d, camera="c"); img = r.render(); r.close()
        res.append(int(img.sum()))
t = threading.Thread(target=run); t.start(); t.join()
print("RENDER_OK" if len(res) == 2 and res[0] > 0 else "RENDER_BLANK")
"""


def _child(code: str, env: Dict[str, str], timeout: float) -> tuple:
    """(returncode or 'timeout', stdout, stderr tail) of `python -c code` with `env`."""
    try:
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                           timeout=timeout, cwd="/", stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout, (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return "timeout", "", ""
    except OSError as e:
        return "error", "", str(e)


def _child_env(extra: Dict[str, Optional[str]]) -> Dict[str, str]:
    env = dict(os.environ)
    for k, v in extra.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def egl_devices() -> Optional[List[str]]:
    """Each EGL device's extension string (glvnd's order: MUJOCO_EGL_DEVICE_ID indexes this), or None."""
    rc, out, _ = _child(_DEVICES, _child_env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}), DEVICES_TIMEOUT_S)
    for line in out.splitlines():
        if line.startswith("DEVICES"):
            return json.loads(line[len("DEVICES"):])
    return None


def egl_order(devices: List[str]) -> List[int]:
    """The EGL devices worth trying, best first: NVIDIA's (CUDA-capable), then Mesa's software device. Mesa's
    hardware devices are skipped: on the Thor they hang (zink) or crash (dri2)."""
    nv = [i for i, e in enumerate(devices) if "EGL_NV_device_cuda" in e]
    sw = [i for i, e in enumerate(devices) if "EGL_MESA_device_software" in e and i not in nv]
    return nv + sw


def probe(extra: Dict[str, Optional[str]]) -> tuple:
    """(ok, why) of two renders off the main thread in a child process with these env changes."""
    rc, out, err = _child(_RENDER, _child_env(extra), PROBE_TIMEOUT_S)
    if "RENDER_OK" in out:
        return True, ""
    if rc == "timeout":
        return False, f"hung (> {PROBE_TIMEOUT_S:.0f} s)"
    tail = err.strip().splitlines()[-1] if err.strip() else ""
    return False, f"exit {rc}{': ' + tail if tail else ''}{' (blank image)' if 'RENDER_BLANK' in out else ''}"


# -- the decision ------------------------------------------------------------------------------------------
def _decide() -> Dict[str, object]:
    """{"ok", "why", "backend", "env", "tried"}: whether this process may render, and with which env."""
    tried: List[str] = []
    if os.environ.get("ROPLAY_RENDER", "").strip().lower() in OFF_WORDS:
        return {"ok": False, "why": "rendering turned off (ROPLAY_RENDER=0)", "backend": "off", "env": {}, "tried": tried}
    gl = os.environ.get("MUJOCO_GL", "").strip().lower()
    if gl in OFF_WORDS:
        return {"ok": False, "why": f"MUJOCO_GL={gl}", "backend": "off", "env": {}, "tried": tried}
    if sys.platform == "darwin":  # CGL: works headless and off the main thread (a glfw choice: main thread only)
        return {"ok": True, "why": "", "backend": gl or "cgl", "env": {}, "tried": tried}
    if not sys.platform.startswith("linux"):
        return {"ok": True, "why": "", "backend": gl or "default", "env": {}, "tried": tried}
    display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if gl == "egl" and os.environ.get("MUJOCO_EGL_DEVICE_ID"):
        ok, why = probe({})
        tried.append(f"egl device {os.environ['MUJOCO_EGL_DEVICE_ID']}: {'ok' if ok else why}")
        return {"ok": ok, "why": "" if ok else f"MUJOCO_GL=egl failed: {why}", "backend": "egl", "env": {}, "tried": tried}
    if gl in ("egl", "") or gl in GLFW_WORDS and not display:
        forced = os.environ.get("ROPLAY_EGL_DEVICE", "").strip()
        devices = egl_devices()
        order = [int(forced)] if forced.isdigit() else egl_order(devices or [])
        tried.append(f"egl devices: {len(devices) if devices is not None else 'none listed'}")
        for i in order:
            env = {"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": str(i)}
            ok, why = probe(env)
            kind = "software" if devices and i < len(devices) and "MESA_device_software" in devices[i] else "gpu"
            tried.append(f"egl device {i} ({kind}): {'ok' if ok else why}")
            if ok:
                return {"ok": True, "why": "", "backend": f"egl device {i} ({kind})", "env": env, "tried": tried}
    if gl in ("osmesa", "glx") or gl in GLFW_WORDS and display:
        ok, why = probe({})
        tried.append(f"{gl or 'glfw'}: {'ok' if ok else why}")
        if ok:
            return {"ok": True, "why": "", "backend": gl or "glfw", "env": {}, "tried": tried}
    why = "no offscreen OpenGL here" + ("" if display else " (no display for GLFW)")
    return {"ok": False, "why": f"{why}: {'; '.join(tried)}" if tried else why, "backend": "none", "env": {}, "tried": tried}


def _install(env: Dict[str, str]) -> Optional[str]:
    """Put the chosen backend in place in this process. mujoco reads MUJOCO_GL when it is imported: if it already
    was, its GL context class is swapped for the chosen one (the Renderer looks it up per construction). Returns
    why it couldn't, or None."""
    os.environ.update(env)
    gl = env.get("MUJOCO_GL")
    if not gl or "mujoco" not in sys.modules:
        return None
    import mujoco

    mod = sys.modules.get(getattr(mujoco.Renderer, "__module__", ""), None)
    ctx_mod = getattr(mod, "gl_context", None)
    if ctx_mod is None:
        return "mujoco's renderer has no gl_context to set"
    have = getattr(getattr(ctx_mod, "GLContext", None), "__module__", "") or ""
    if have.startswith(f"mujoco.{gl}"):
        return None
    plat = os.environ.get("PYOPENGL_PLATFORM")
    if "OpenGL" in sys.modules and plat and plat.lower() != gl:
        return f"PyOpenGL already loaded for {plat}"
    if gl == "egl":
        from mujoco.egl import GLContext
    elif gl == "osmesa":
        from mujoco.osmesa import GLContext
    else:
        return f"can't switch to {gl} after mujoco was imported"
    ctx_mod.GLContext = GLContext
    return None


def _run() -> None:
    t0 = time.monotonic()
    try:
        st = _decide()
        if st["ok"] and st["env"]:
            bad = _install(st["env"])  # type: ignore[arg-type]
            if bad:
                st.update(ok=False, why=f"{st['backend']} works but couldn't be set here: {bad}")
    except Exception as e:  # noqa: BLE001 -- a decision that fails is a "no", never a crash
        st = {"ok": False, "why": f"the render check failed ({type(e).__name__}: {e})", "backend": "none", "tried": []}
    st["secs"] = round(time.monotonic() - t0, 2)
    with _lock:
        if _state.get("backend") != "disabled":  # disable() wins
            _state.update({k: st[k] for k in ("ok", "why", "backend", "secs", "tried")})
    (log.info if st["ok"] else log.warning)("[render] %s in %.1f s%s", "ok: " + str(st["backend"]) if st["ok"]
                                            else "off", st["secs"], "" if st["ok"] else f": {st['why']}")
    _done.set()


def configure(background: bool = False) -> None:
    """Decide (once per process) whether and how to render. Call it at the start of a long-lived process,
    before the first render; `background`: in a thread (the first render waits for it)."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    if background:
        threading.Thread(target=_run, daemon=True, name="render-check").start()
    else:
        _run()


def available(wait_s: float = WAIT_S) -> bool:
    """Whether a renderer may be made now (decides first if nobody did)."""
    configure()
    if not _done.wait(wait_s):
        return False
    return bool(_state["ok"])


def status() -> Dict[str, object]:
    with _lock:
        return dict(_state, decided=_done.is_set())


def why() -> str:
    if not _done.is_set():
        return "the render check is still running"
    return str(_state["why"] or "")


def disable(reason: str) -> None:
    """No rendering in this process from now on (a failed GL context: the next try aborts it)."""
    global _started
    with _lock:
        _started = True
        _state.update(ok=False, why=reason, backend="disabled")
    _done.set()


def reset_for_tests() -> None:
    global _started
    with _lock:
        _started = False
        _state.update(ok=None, why="", backend="", secs=0.0, tried=[])
    _done.clear()


def _glfw_backend() -> bool:
    gl = os.environ.get("MUJOCO_GL", "").strip().lower()
    if sys.platform == "darwin":
        return gl == "glfw"
    return sys.platform.startswith("linux") and gl in GLFW_WORDS


def renderer(m, height: int, width: int):
    """mujoco.Renderer(m, height, width) when this process may render, else RenderUnavailable. A renderer that
    fails to build turns rendering off for good (module doc: the second try aborts the process)."""
    import mujoco

    if getattr(mujoco.Renderer, "roplay_blocked", False):  # a rehearsal worker (roplay.sim.rehearse_par): its own stop
        mujoco.Renderer(m, height, width)
    if not available():
        raise RenderUnavailable(why() or "no rendering")
    if _glfw_backend() and threading.current_thread() is not threading.main_thread():
        raise RenderUnavailable("GLFW renders only on the main thread (set MUJOCO_GL=egl)")
    try:
        return mujoco.Renderer(m, height, width)
    except ValueError:  # a size the model's offscreen buffer can't hold: checked before any GL, that call's fault only
        raise
    except Exception as e:  # noqa: BLE001 -- (a rehearsal worker's BaseException passes through untouched)
        msg = str(e).splitlines()[0][:160] if str(e) else ""
        reason = f"a renderer failed to build ({type(e).__name__}: {msg})"
        disable(reason)
        log.error("[render] off for this process: %s", reason)
        raise RenderUnavailable(reason) from e
