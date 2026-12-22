"""Console's LooksMixin: the eyes' looks ($ROPLAY_DATA/eyes/<stamp>/): the list, one look, LOOK NOW. Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional

from aiohttp import web

from roplay.runtime.g2.console import run_history
from roplay.runtime.g2.console.common import LOOK_NOW_PHRASE, LOOK_NOW_TIMEOUT_S


class LooksMixin:
    """The eyes' looks ($ROPLAY_DATA/eyes/<stamp>/): the list, one look, LOOK NOW. Methods of Console (server.py), moved here unchanged."""

    # ---- the eyes' looks ($ROPLAY_DATA/eyes/<stamp>/: scene.yaml, marked.png, result.json) -----------
    def local_path(self, p: Optional[str]) -> Optional[str]:
        """A path a log names, where it is here (here: as named)."""
        return p

    def looks_dir(self) -> str:
        return os.path.join(self.data, "eyes")

    def _look_path(self, stamp: str) -> Optional[str]:
        import re

        if not re.match(r"^\d{8}_\d{6}$", stamp or ""):
            return None
        d = os.path.join(self.looks_dir(), stamp)
        return d if os.path.isfile(os.path.join(d, "scene.yaml")) else None

    @staticmethod
    def _look_said(d: str) -> Dict[str, Any]:
        """What the look was asked and chose: scene.yaml's header line, result.json (beside it or in the look folder)."""
        import glob
        import re

        out: Dict[str, Any] = {}
        try:
            with open(os.path.join(d, "scene.yaml")) as f:
                head = f.readline()
            m = re.match(r"^# eyes_scene\.py \S+: (['\"])(.*)\1 -> (\S+?)\.", head)
            if m:
                out.update(phrase=m.group(2), chosen=m.group(3))
        except OSError:
            pass
        for p in [os.path.join(d, "result.json"), *sorted(glob.glob(os.path.join(d, "*", "result.json")))]:
            try:
                r = json.loads(open(p).read())
            except (OSError, ValueError):
                continue
            out.setdefault("chosen", r.get("chosen"))
            out["result"] = r
            break
        return out

    def look_times(self, p: str) -> Optional[Dict[str, Any]]:
        """A look's per-stage times (eyes/timing.read_look_times: capture, scene, segment, find, fit, write,
        other, total in s), cached 15 s per look (the Eyes view polls the list every few seconds)."""
        from roplay.perception.eyes.timing import read_look_times

        cache = self.__dict__.setdefault("_times", {})
        hit = cache.get(p)
        if hit is not None and time.time() - hit[0] < 15.0:
            return hit[1]
        try:
            t = read_look_times(p)
        except Exception:  # noqa: BLE001 -- timing is a nicety: never a failed list
            t = None
        cache[p] = (time.time(), t)
        if len(cache) > 200:
            cache.pop(next(iter(cache)))
        return t

    @staticmethod
    def run_timing(log: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """A pick_place run's rehearsal time split (rehearse_grips' `timing`: plan = the grip planner's calls,
        rehearse = the rest of the twin run, all tries), or None (logs from before it was written)."""
        t = (log.get("rehearsal") or {}).get("timing") if isinstance(log.get("rehearsal"), dict) else None
        if not isinstance(t, dict):
            return None
        return {"plan_s": t.get("plan_s"), "rehearse_s": t.get("rehearse_s"), "total_s": t.get("wall_s", t.get("total_s")),
                "tries": t.get("tries")}

    async def looks(self, request: web.Request) -> web.StreamResponse:
        """The eyes' looks, newest first: stamp, phrase, chosen item, whether marked.png is there, and the
        look's per-stage times when it logged them (`times`). Read off the event loop (50 looks' files: tens of ms
        on the Thor, every few seconds while the Eyes view is open -- beside the dead-man's heartbeats)."""
        rows = await asyncio.get_running_loop().run_in_executor(None, self._looks_rows)
        return web.json_response(rows, headers={"Cache-Control": "no-store"})

    def _looks_rows(self) -> List[Dict[str, Any]]:
        d, rows = self.looks_dir(), []
        try:
            names = sorted(os.listdir(d), reverse=True)
        except FileNotFoundError:
            names = []
        for n in names:
            p = self._look_path(n)
            if p is None:
                continue
            said = self._look_said(p)
            rows.append({"stamp": n, "mtime": os.path.getmtime(os.path.join(p, "scene.yaml")),
                         "phrase": said.get("phrase"), "chosen": said.get("chosen"),
                         "marked": os.path.isfile(os.path.join(p, "marked.png")), "times": self.look_times(p)})
            if len(rows) >= 50:
                break
        return rows

    async def look(self, request: web.Request) -> web.StreamResponse:
        """One look: its scene (scene.yaml as JSON), what it was asked and chose, and the pick_place runs
        ($ROPLAY_DATA/a1) made from its scene.yaml, newest first, each with its trajectory file and its
        gate geometry (the eyes' obstacles, the unseen space kept out of) when it wrote them. Read off the event
        loop: a scene.yaml parse plus every a1 / a4 pick log (grows with each robot day)."""
        stamp = request.match_info["stamp"]
        out = await asyncio.get_running_loop().run_in_executor(None, self._look_detail, stamp)
        if out is None:
            raise web.HTTPNotFound()
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    def _look_detail(self, stamp: str) -> Optional[Dict[str, Any]]:
        import yaml

        p = self._look_path(stamp)
        if p is None:
            return None
        try:
            scene = yaml.safe_load(open(os.path.join(p, "scene.yaml")).read())
        except (OSError, yaml.YAMLError) as e:
            scene = None
            said = {"error": f"scene.yaml: {e}"}
        else:
            said = {}
        said.update(self._look_said(p))
        runs = []
        want = os.path.realpath(os.path.join(p, "scene.yaml"))
        # pick_place's runs (a1) and a live session's real picks (a4/picks, table_live.pick_rehearsed: the same shape)
        files = [("a1", n, rp) for n, rp in run_history.files(self.data, "a1")]
        files += [("a4", n, rp) for n, rp in run_history.files(self.data, "a4") if n.startswith("picks/")]
        for kind, n, rp in files:
            if not n.endswith(".json"):
                continue
            try:
                with open(rp) as f:
                    log = json.load(f)
            except (OSError, ValueError):
                continue
            sf = self.local_path(log.get("scene_file"))
            if not sf or os.path.realpath(sf) != want:
                continue
            reh, real = log.get("rehearsal") or {}, log.get("real") or {}
            here = f"{kind}/{os.path.dirname(n) + '/' if os.path.dirname(n) else ''}"  # (its sidecars sit beside it)
            runs.append({"name": f"{kind}/{n}", "mtime": os.path.getmtime(rp), "item": log.get("item"),
                         "traj": f"{here}{log['traj_file']}" if log.get("traj_file") else None,
                         "gate": f"{here}{log['gate_file']}" if log.get("gate_file") else None,
                         "rehearsal_ok": reh.get("ok"), "why": reh.get("why"),
                         "real": bool(real), "real_ok": real.get("ok") if real else None, "real_why": real.get("why"),
                         "real_verdict": real.get("verdict"),
                         "real_safety_ok": (real.get("safety") or {}).get("ok") if real else None,
                         "timing": self.run_timing(log)})
        runs.sort(key=lambda r: r["mtime"], reverse=True)
        return {"stamp": stamp, "scene": scene, **said, "marked": os.path.isfile(os.path.join(p, "marked.png")),
                "runs": runs, "times": self.look_times(p)}

    # ---- LOOK NOW: a vision check on demand (no session needed; nothing moves) ----------------------------
    def look_in_flight(self, max_age_s: float = 300.0) -> Dict[str, Any]:
        """$ROPLAY_DATA/eyes/looking.json while a look runs, or {}: none, older than `max_age_s`, or its process
        gone (12-10: a console restart killed a LOOK NOW mid-look; its marker showed a look for 5 minutes)."""
        try:
            with open(os.path.join(self.looks_dir(), "looking.json")) as f:
                x = json.load(f)
            if not isinstance(x, dict) or time.time() - float(x.get("since") or 0) > max_age_s:
                return {}
        except (OSError, ValueError, TypeError):
            return {}
        pid = x.get("pid")
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return {}
            except PermissionError:  # alive, someone else's
                pass
        return x

    def look_busy(self) -> Optional[str]:
        """Why a LOOK NOW can't start now (None: it can)."""
        if self.looking_now:
            return f"a look for “{self.looking_now}” is running"
        if self.session is not None or self.health.procs().get("voice"):
            return "a session is live: its own looks show here (one camera user at a time)"
        if self.homing:
            return f"RESET is {self.homing}"
        if (x := self.look_in_flight(LOOK_NOW_TIMEOUT_S)):
            return f"a look for “{x.get('phrase', '?')}” is in flight"
        return None

    def run_look(self, phrase: str) -> Dict[str, Any]:
        """One eyes look as a live session takes it (roplay.runtime.g2.eyes_look.EyesProcess: eyes_scene.py --local
        in the eyes venv, its looking.json, the same result), written where the Eyes view reads looks. No side sweep
        (the head stays: $ROPLAY_EYES_SWEEP is not passed on). The look's stages, picture and checks then show in the
        pipeline strip like any look's."""
        from roplay.runtime.g2.eyes_look import EyesProcess, worker_sock

        env = {k: v for k, v in os.environ.items() if k != "ROPLAY_EYES_SWEEP"}
        env["ROPLAY_EYES_SWEEP"] = "0"
        # the warm worker the sessions use (started here if none runs; it idles out after 600 s): SAM 3 isn't
        # reloaded on every press (12-11: 7.5-10 s of seg_load + 1.6-2.5 s of robot model a LOOK NOW)
        return EyesProcess(timeout_s=LOOK_NOW_TIMEOUT_S, out=self.looks_dir(), env=env,
                           server=worker_sock()).look(phrase, sweep=False).to_dict()

    async def look_now(self, ws, m: Dict[str, Any]) -> None:
        """LOOK NOW (the pipeline strip's button): a fresh look for `phrase` (default: everything on the table), to
        check what the eyes see without starting a session. Refused while a session is live, a look is running or
        RESET runs. The camera only: nothing moves, so the gate isn't asked."""
        phrase = " ".join(str(m.get("phrase") or "").split())[:80] or LOOK_NOW_PHRASE
        if (why := self.look_busy()):
            return await self.refuse(ws, "look now", why)
        self.looking_now = phrase
        await self.send_all(self.note(f"LOOK NOW: looking for “{phrase}”"))
        await self.send_all(self.session_msg())
        loop = asyncio.get_running_loop()
        try:
            r = await loop.run_in_executor(None, self.run_look, phrase)
        except Exception as e:  # noqa: BLE001 -- the look's own failure, said, never the console's
            r = {"kind": "error", "why": f"{type(e).__name__}: {e}", "secs": 0}
        finally:
            self.looking_now = None
        said = {"chosen": f"chose {r.get('chosen')}", "ambiguous": f"{len(r.get('hits') or [])} could be it",
                "none": "nothing matches"}.get(str(r.get("kind")), f"failed: {r.get('why') or '?'}")
        extra = f" · {r['say']}" if r.get("say") else ""
        await self.send_all(self.note(f"LOOK NOW “{phrase}”: {said} in {float(r.get('secs') or 0):.0f} s{extra}",
                                      "info" if r.get("kind") != "error" else "warn"))
        await self.send_all(self.session_msg())

    async def looking(self, request: web.Request) -> web.StreamResponse:
        """A look in flight ($ROPLAY_DATA/eyes/looking.json, written by the live session's eyes): what it is
        looking for and since when, or {} when none (older than 5 min, or its process gone: a killed look's)."""
        return web.json_response(self.look_in_flight(), headers={"Cache-Control": "no-store"})

    async def look_png(self, request: web.Request) -> web.StreamResponse:
        p = self._look_path(request.match_info["stamp"])
        if p is None or not os.path.isfile(os.path.join(p, "marked.png")):
            raise web.HTTPNotFound()
        return web.FileResponse(os.path.join(p, "marked.png"), headers={"Cache-Control": "no-store"})
