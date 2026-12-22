"""Console's ViewsMixin: plain HTTP routes: saved runs, the Ramp screen, reply audio, sight frames. Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import os

from aiohttp import web

from roplay.runtime.g2.console import run_history
from roplay.runtime.g2.console.common import origin_ok


class ViewsMixin:
    """Plain HTTP routes: saved runs, the Ramp screen, reply audio, sight frames. Methods of Console (server.py), moved here unchanged."""

    async def runs(self, request: web.Request) -> web.StreamResponse:
        """The newest saved runs, optionally filtered by job directory."""
        rows = await asyncio.to_thread(run_history.rows, self.data, request.query.get("dir"))
        return web.json_response(rows, headers={"Cache-Control": "no-store"})

    async def run_file(self, request: web.Request) -> web.StreamResponse:
        """/runs/<dir>/<file>, /runs/<dir>/<folder>/<file> (any RUN_DIRS), or /runs/<file> (a4, old links)."""
        kind, name = request.match_info.get("dir"), request.match_info["name"]
        if kind is None:
            kind, name = (name.split("/", 1) if "/" in name else ("a4", name))
        path = await asyncio.to_thread(run_history.file_path, self.data, kind, name)
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def ramp_h(self, request: web.Request) -> web.StreamResponse:
        """The Ramp screen: the runbook's robot-day steps with what the logs say and the operator's notes
        (ramp.py). Read-only."""
        loop = asyncio.get_running_loop()
        out = await loop.run_in_executor(None, self.ramp.status, request.query.get("day"))
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    async def ramp_note(self, request: web.Request) -> web.StreamResponse:
        """POST {day, step, verdict: pass|fail|skip|null, text}: the operator's result for one ramp step,
        into $ROPLAY_DATA/ramp_notes.json. It writes that file and nothing else: no command, no gate."""
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not write")
        try:
            m = await request.json()
            if not isinstance(m, dict):
                raise ValueError("not an object")
            note = self.ramp.add_note(str(m.get("day") or ""), str(m.get("step") or ""), m.get("verdict"),
                                      str(m.get("text") or ""))
        except PermissionError as e:
            return web.Response(status=403, text=str(e))
        except (ValueError, TypeError) as e:
            return web.Response(status=400, text=str(e))
        except OSError as e:
            return web.Response(status=500, text=f"not saved: {e}")
        return web.json_response(note)

    async def reply_wav(self, request: web.Request) -> web.StreamResponse:
        """A reply as the speaker played it ($ROPLAY_DATA/replies: hal_audio's debug copy)."""
        name = request.match_info["name"]
        path = os.path.join(self.data, "replies", name)
        if not __import__("re").match(r"^reply_[\d_]+\.wav$", name) or not os.path.isfile(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def sight_jpg(self, request: web.Request) -> web.StreamResponse:
        """A glance's frame, as the sight lane kept it ($ROPLAY_DATA/sight/<session>/<n>_<i>.jpg,
        roplay.orchestrator.sight): served from this console's own data folder for the Sight view."""
        d, name = request.match_info["dir"], request.match_info["name"]
        path = os.path.join(self.data, "sight", d, name)
        if not (__import__("re").match(r"^\d{8}_\d{6}$", d) and __import__("re").match(r"^\d{5}_\d\.jpg$", name)) \
                or not os.path.isfile(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})
