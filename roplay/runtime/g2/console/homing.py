"""Console's HomingMixin: the console's own moves: home.py (START's check, RESET's way home) and drive.py (DRIVE). Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import events
from roplay.runtime.g2.console.common import HOME_CHECK_TIMEOUT_S, HOME_GO_TIMEOUT_S, HOME_SCENE_MAX_AGE_S, gate_msg


class HomingMixin:
    """The console's own moves: home.py (START's check, RESET's way home) and drive.py (DRIVE). Methods of Console (server.py), moved here unchanged."""

    def home(self, what: str, timeout: Optional[float] = None):
        """home.py check|go <start pose> -> (ok, why). Timeout: HOME_CHECK_TIMEOUT_S for a check (it reads the joints:
        a hung one held `homing` -- START, GO, RESET, LOOK NOW refused -- for 5 min), HOME_GO_TIMEOUT_S for a move (a
        PAUSE mid-way counts against it)."""
        if timeout is None:
            timeout = HOME_CHECK_TIMEOUT_S if what == "check" else HOME_GO_TIMEOUT_S
        return self.run_home(what, self.start_pose, timeout)

    def run_drive(self, args: List[str], timeout: float = 120.0) -> Dict[str, Any]:
        """drive.py <args> -> its RESULT dict (ok, why, moved, blocked, fatal)."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.drive_cmd} "$@"', "drive", *args],
                               capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"drive.py took over {timeout:.0f} s", "fatal": True}
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "why": f"drive.py didn't run: {e!r}", "fatal": True}
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("RESULT "):
                try:
                    return json.loads(ln[7:])
                except ValueError:
                    break
        return {"ok": False, "why": f"drive.py failed (rc {r.returncode}): {(r.stdout + r.stderr).strip()[-200:]}",
                "fatal": True}

    async def drive(self, ws, m: Dict[str, Any]) -> None:
        """drive {dx, dy, dyaw (deg)} | {station}: one base move from START. The gate opens for it
        (PAUSE / STOP / the dead-man act on it like on any task) and closes to START after; a robot
        error or a failure we don't understand leaves it STOPPED."""
        loop = asyncio.get_running_loop()
        s = motion_gate.state()
        if self.homing:
            return await self.refuse(ws, "drive", f"busy: {self.homing}")
        if not s or s[0] != "start":
            return await self.refuse(ws, "drive", "only from START (nothing running): " +
                                     ("a task is running" if not s else "RESET first" if s[0] == "stop" else "PAUSED"))
        if motion_gate.activity():
            return await self.refuse(ws, "drive", f"{motion_gate.activity()} is still running")
        if (who := motion_gate.owner()):  # opening the gate for drive.py would open it for that process
            return await self.refuse(ws, "drive", f"{who} holds the robot (a live session's arm?): END SESSION first")
        if m.get("station") is not None:
            st = self.stations().get(str(m["station"]))
            if not st:
                return await self.refuse(ws, "drive", f"no station {m['station']!r}")
            if st.get("boot") and st["boot"] != self.boot_id():
                return await self.refuse(ws, "drive", "that station was saved before the robot restarted (odometry starts again from zero)")
            args, what = ["to", str(st["x"]), str(st["y"]), str(math.degrees(st["yaw"]))], f"to station '{m['station']}'"
        else:
            try:
                dx, dy, dyaw = float(m.get("dx", 0)), float(m.get("dy", 0)), float(m.get("dyaw", 0))
            except (TypeError, ValueError):
                return await self.refuse(ws, "drive", "numbers please")
            if not all(math.isfinite(v) for v in (dx, dy, dyaw)) or math.hypot(dx, dy) > 0.5 or abs(dyaw) > 90:
                return await self.refuse(ws, "drive", "one step is at most 0.5 m and 90 deg")
            args, what = ["move", f"{dx:.4f}", f"{dy:.4f}", f"{dyaw:.2f}"], \
                f"{dx * 100:+.0f} cm ahead, {dy * 100:+.0f} cm left, {dyaw:+.0f} deg"
        self.homing = "driving the base"
        motion_gate.rearm()
        motion_gate.heartbeat()
        await self.send_all(self.note(f"DRIVE: {what}"))
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())
        try:
            res = await loop.run_in_executor(None, self.run_drive, args)
        except BaseException as e:  # (cancelled at shutdown, a bug): never leave the gate open behind it
            motion_gate.stop(f"DRIVE failed: {e!r}")
            raise
        finally:
            self.homing = None
        g = motion_gate.state()
        if g is None:  # it ended with the gate still open: close it again
            if res.get("fatal"):
                motion_gate.stop("DRIVE: " + str(res.get("why")))
            else:
                motion_gate.start("after a base move" + ("" if res.get("ok") else ": " + str(res.get("why"))))
        self.last_drive = {**res, "what": what, "at": time.time()}
        await self.send_all(self.note(f"DRIVE {what}: {res.get('why')}", "info" if res.get("ok") else "error" if res.get("fatal") else "warn"))
        if not res.get("ok"):  # the base said no (readiness, clearance): a refusal every page sees, with its fix
            await self.emit("refusal", cmd="drive", why=str(res.get("why")), fix=events.fix_for(str(res.get("why")), "base"),
                            source="base", by_page=self.page_of(ws))
        await self.send_all({"t": "drive", **self.last_drive})
        await self.send_all(gate_msg())
        await self.send_all(self.session_msg())

    def run_home(self, what: str, pose: str, timeout: float = 300.0):
        """home.py check|go|save <pose> -> (ok, why). Its last line is RESULT {json}."""
        r = self.run_home_result(what, pose, timeout)
        return bool(r.get("ok")) and r.get("rc") == 0, str(r.get("why", ""))

    def run_home_result(self, what: str, pose: str, timeout: float = 300.0) -> Dict[str, Any]:
        """home.py check|go|save <pose> -> its RESULT dict (+ rc), or {ok: False, why} when it didn't answer."""
        try:
            r = subprocess.run(["bash", "-c", f'{self.home_cmd} "$@"', "home", what, pose],
                               capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"home.py {what} took over {timeout:.0f} s"}
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "why": f"home.py {what} didn't run: {e!r}"}
        for ln in reversed(r.stdout.splitlines()):
            if ln.startswith("RESULT "):
                try:
                    res = json.loads(ln[7:])
                    return {**res, "rc": r.returncode} if isinstance(res, dict) else {"ok": False, "why": "bad RESULT"}
                except ValueError:
                    break
        return {"ok": False, "why": f"home.py {what} failed (rc {r.returncode}): {(r.stdout + r.stderr).strip()[-200:]}"}

    def newest_scene(self, max_age_s: float = HOME_SCENE_MAX_AGE_S) -> Tuple[Optional[Dict[str, Any]], str]:
        """The newest look's scene.yaml (table, items) if younger than `max_age_s`: what RESET's line is checked
        against besides the robot itself. (scene or None, a word on which)."""
        import yaml

        d = self.looks_dir()
        try:
            stamps = sorted((x for x in os.listdir(d) if os.path.isfile(os.path.join(d, x, "scene.yaml"))), reverse=True)
        except OSError:
            return None, "no looks"
        for st_ in stamps[:1]:
            p = os.path.join(d, st_, "scene.yaml")
            age = time.time() - os.path.getmtime(p)
            if age > max_age_s:
                return None, f"newest look {st_} is {age / 60:.0f} min old: the robot itself only"
            try:
                with open(p) as f:
                    return yaml.safe_load(f), f"look {st_}"
            except (OSError, ValueError):
                break
        return None, "no recent look: the robot itself only"

    def home_line_check(self) -> Tuple[bool, str]:
        """RESET's straight way home, checked in the twin first (home_line.py): the arms' joints now (home.py
        check), the start pose, the newest look's table and items. (ok, why). A check that can't run says so and
        lets RESET go on as before (a recovery move must stay possible): logged loudly."""
        r = self.run_home_result("check", self.start_pose, HOME_CHECK_TIMEOUT_S)
        if r.get("ok"):
            return True, "already at the start pose"
        now, pose = r.get("now"), r.get("pose")
        if not isinstance(now, dict) or not isinstance(pose, dict):
            return True, f"way home NOT checked (home.py check gave no joints: {r.get('why', '?')})"
        scene, which = self.newest_scene()
        try:
            from roplay.runtime.g2 import home_line

            res = home_line.check(now, pose, scene)
        except Exception as e:  # noqa: BLE001
            return True, f"way home NOT checked ({type(e).__name__}: {e})"
        return bool(res["ok"]), f"{res['why']} ({which})"
