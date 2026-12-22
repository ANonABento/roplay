"""TableLive's drop check: the frames before and after a drop, the checker and its prebuild, the twin's truth.

Moved here from roplay/voice/table_live.py as it was (a mixin of TableLive: the state is set in TableLive.__init__).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional

from roplay.voice.table_common import FRAME_WAIT_FIRST_S, FRAME_WAIT_MAX_S, TWIN_TRUTH, log


def real_frame(robot) -> Callable[[], Any]:
    """The drop check's frame source on the real arm: RealG2.head_depth_frame (the voice process's own head Camera:
    ~0.05-0.6 s, the arm's settle included) and, when it can't give one, capture_view.py in a subprocess as the looks
    take theirs (eyes_look.capture_frame: 1.6 s on the Thor 12-15, 3.0 s before). The frame after the drop is on every
    item's critical path (12-15 robot: 3.2-3.5 s from the arm's stop to the bin verdict)."""
    from roplay.runtime.g2.eyes_look import capture_frame

    def grab(label: str = "drop"):
        own = getattr(robot, "head_depth_frame", None)
        if callable(own):
            t0 = time.time()
            f = own()
            if f is not None:
                log.info("[voice] check   head frame in-process in %.0f ms", 1000 * (time.time() - t0))
                return f
            log.info("[voice] check   no in-process head frame: capture_view.py")
        return capture_frame(label)

    return grab


class DropCheckMixin:
    """TableLive's drop check. (TableLive's methods, moved as they were.)"""

    # -- the drop check: did it land in the bin? ---------------------------------------------------
    def twin_frame(self):
        """The twin's head depth frame now (drop_check.Frame), or None (no camera on this robot, or no rendering in
        this process: roplay.sim.gl -- checked before any renderer is made, since a second GL try after a failed one
        aborts the process; 12-08 Thor crash). Why it is None goes in `frame_why`, logged once."""
        import numpy as np

        from roplay.perception.drop_check import Frame
        from roplay.sim import gl

        try:
            if not gl.available():
                raise gl.RenderUnavailable(gl.why() or "no rendering")
            img = self.robot.camera_frame("head_depth").image
        except Exception as e:  # noqa: BLE001 -- (RealG2 has no camera: the real capture is capture_view)
            why = ("no camera render on this computer" if isinstance(e, gl.RenderUnavailable)
                   else f"the twin's camera failed ({type(e).__name__})")
            if why != self.frame_why:  # once: the details (the receipt keeps it short, the brain may say it)
                log.warning("[voice] check   no twin frame: %s: %s", why, e)
            self.frame_why = why
            return None
        finally:  # its renderer closed in this thread (one left to the garbage collector deadlocks on macOS)
            cams = getattr(self.robot, "_cameras", None)
            if cams is not None:
                cams.close()
        names = list(self.robot.profile.joints)
        return Frame(np.asarray(img).copy(), dict(zip(names, self.robot.joint_positions(names), strict=True)), time.time())

    def _grab(self):
        t0 = time.time()
        try:
            f = self.capture() if self.capture is not None else None
            if f is not None:
                self.capture_secs = (self.capture_secs + [time.time() - t0])[-40:]
            return f
        except Exception:  # noqa: BLE001 -- a frame that can't be taken leaves the drop unchecked, never a crash
            log.exception("[voice] check   frame capture failed")
            return None

    def _wait_before(self, b, unmeasured: float = FRAME_WAIT_MAX_S) -> None:
        """Wait for the frame before the pick (derived wait); past it, go on without it: the drop is then
        'unchecked', and the reason says why."""
        w = self.frame_wait_s(unmeasured)
        if not b["done"].wait(w):
            self.frame_why = f"the camera took over {w:.0f} s for the frame before the pick"
            log.warning("[voice] check   no frame before the pick after %.0f s: going on, the drop stays unchecked", w)
            self.out.setdefault("slow_frames", []).append({"t": round(time.time() - self.t0, 1), "waited_s": round(w, 1)})

    def grab_before(self, wait: bool = False, fresh: bool = False) -> None:
        """The frame before the pick, unless there is one since the arm last moved (`fresh`: a new one anyway).
        With `capture_async` (the real capture: a subprocess) it is taken in the background -- the arm is
        still: a look was just adopted, the pick is rehearsing -- and `wait` waits for it. The twin's own
        camera renders right here (an OpenGL context left in a finished thread deadlocks its cleanup on
        macOS). Dropped after every drop and every pick that moved the arm without the item."""
        if self.capture is None:
            return
        b = self._before
        if b is None or fresh:
            b = {"frame": None, "done": threading.Event()}
            self._before = b

            def run():
                try:
                    b["frame"] = self._grab()
                finally:
                    b["done"].set()

            if self.capture_async:
                threading.Thread(target=run, daemon=True, name="before-frame").start()
            else:
                run()
        if wait:
            self._wait_before(b, FRAME_WAIT_FIRST_S)

    def wrap_drop_check(self) -> None:
        """skills.pick takes the frame before (if none since the arm last moved); skills.discard checks the drop."""
        sk = self.skills
        if getattr(sk, "_check_wrapped", False):
            return
        pick, discard, place = sk.pick, sk.discard, sk.place

        def pick_(obj, *a, **k):
            # before anything moves: a rehearsed pick waits for it only right before the real arm moves (_before_real)
            self.grab_before(wait=getattr(sk, "before_real", None) is None)
            r = pick(obj, *a, **k)
            if not r.ok and r.stage != "plan":
                self._before = None  # the arm moved (and may have pushed things): the next pick takes its own
            return r

        def place_(obj, *a, **k):
            self._before = None
            return place(obj, *a, **k)

        def discard_(obj, *a, **k):
            h = getattr(sk, "held", None)
            arm = getattr(h, "arm", None)
            ext = getattr(h, "extents", None)
            spot = getattr(h, "picked_from", None)
            spot = (float(spot[0]), float(spot[1])) if spot is not None else (float(obj.pose[0]), float(obj.pose[1]))
            watch = self._early_watch()  # ($ROPLAY_EARLY_LOOK, default off: the next look once the arm is out of view)
            try:
                r = discard(obj, *a, **k)
            finally:
                if watch is not None:
                    self.robot.view_watch = None
                    watch.close()
                    self.out.setdefault("early_look_watch", []).append(watch.summary())
            if r.status == "done" or (r.status == "failed" and r.stage == "release"):  # let go over the bin
                checked = self._checked(obj, r, spot, arm, ext)
                rec = (checked.data or {}).get("check", {})
                observe = getattr(sk, "observe_bin_drop", None)
                if callable(observe) and checked.ok and rec.get("where") == "bin":
                    x_mm, y_mm = rec.get("bin_x_mm"), rec.get("bin_y_mm")
                    if x_mm is not None and y_mm is not None:
                        observe(obj, (x_mm / 1000, y_mm / 1000))
                return checked
            return r

        sk.pick, sk.discard, sk.place = pick_, discard_, place_
        sk._check_wrapped = True
        self._prebuild_drop_check()

    def _prebuild_drop_check(self) -> None:
        """Build the DropCheck now, in the background (the first drop then doesn't wait for it). Best effort: the
        check builds it itself if this didn't (_drop_checker)."""
        if self._dc is not None or self._dc_thread is not None or self.capture is None:
            return

        def run():
            try:
                from roplay.perception.drop_check import DropCheck

                dc = DropCheck(self.robot.profile)
                if self._dc is None:
                    self._dc = dc
            except Exception:  # noqa: BLE001 -- built again at the first drop
                log.debug("drop check not prebuilt", exc_info=True)

        self._dc_thread = threading.Thread(target=run, daemon=True, name="dropcheck-build")
        self._dc_thread.start()

    def _drop_checker(self):
        """The DropCheck: the one built in the background (waited for), else built here."""
        th = self._dc_thread
        if self._dc is None and th is not None:
            th.join(60.0)
        if self._dc is None:
            from roplay.perception.drop_check import DropCheck

            self._dc = DropCheck(self.robot.profile)
        return self._dc

    def _grab_after(self):
        """The frame after the drop, bounded as the frame before the pick is (frame_wait_s; 12-11 profiling #20: up to
        3 x 60 s on a frozen capture, serial before "it's in" and the next item). With `capture_async` (a capture
        subprocess) it runs in a thread and past the wait the drop stays unchecked, said why; the twin's own camera
        renders right here (a GL context must stay in its thread)."""
        if not self.capture_async:
            return self._grab()
        b: Dict[str, Any] = {"frame": None, "done": threading.Event()}

        def run():
            try:
                b["frame"] = self._grab()
            finally:
                b["done"].set()

        threading.Thread(target=run, daemon=True, name="after-frame").start()
        w = self.frame_wait_s()
        if not b["done"].wait(w):
            self.frame_why = f"the camera took over {w:.0f} s for the frame after the drop"
            log.warning("[voice] check   no frame after the drop after %.0f s: the drop stays unchecked", w)
            self.out.setdefault("slow_frames", []).append({"t": round(time.time() - self.t0, 1), "waited_s": round(w, 1),
                                                           "after": True})
            return None
        return b["frame"]

    def _twin_truth(self, item: str) -> Optional[Dict[str, Any]]:
        """The arm in the twin, the drop check without frames (no rendering): where the simulator has `item` and
        whether it is in the bin, labelled TWIN_TRUTH -- the vision check did not run, and nothing says it passed.
        None on the real arm (the mirror's poses are a model, not the truth) or without the skills' bin test."""
        if self.real or not hasattr(self.robot, "d") or not getattr(self.robot, "sees_truth", True):
            return None
        in_bin = getattr(self.skills, "in_bin", None)
        if not callable(in_bin):
            return None
        try:
            pos = [round(float(x), 3) for x in self.robot.d.body(item).xpos]
            return {"label": TWIN_TRUTH, "in_bin": bool(in_bin(item)), "pos": pos}
        except Exception:  # noqa: BLE001 -- no such body: stays plainly unchecked
            log.debug("no twin truth for %s", item, exc_info=True)
            return None
