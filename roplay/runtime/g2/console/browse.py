"""The console's browse routes: the skill factory's jobs and work in progress, and the library. GET only.

    /factory/jobs                               every job under the factory root, newest first
    /factory/job/{job}                          one job: spec, state, per stage its result, files and blocks
    /factory/job/{job}/file/{path}              a file of the job (an image, a video, the JSON itself)
    /factory/job/{job}/preview/{stage}/{name}   a block built on request (cached in <job>/preview/)
    /factory/wip                                the factory's work in progress: drafts, skill packages, video verbs
    /library/objects                            every object once (roplay/library/objects.py)
    /library/mesh/{item}/{path}                 a mesh item's part (configs/items/<item>/parts/*.obj): the 3-D view
    /library/safety                             the guards and the speed limits (roplay/library/safety.py)

(The library's skills: /bench/skills, roplay/runtime/g2/console/bench.py.) Nothing here starts, changes or deletes a
job, and nothing reaches the robot: the handlers only call read models (roplay/factory/view.py,
roplay/library/{view,objects,safety}.py), off the event loop (the safety socket's
heartbeats are read on it: a slow file read must not hold them up). Installed beside the console's own routes;
the page is the console's Factory tab (console_app/src/pages/factory).

The factory root is the factory's own rule (roplay/factory/job.py data_root: $ROPLAY_FACTORY_ROOT, else
$ROPLAY_DATA/factory, else ~/roplay_data/factory). The library's item memory is read from the console's data
folder (the robot's $ROPLAY_DATA).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Dict

from aiohttp import web

FACTORY = "/factory"
LIBRARY = "/library"
NO_STORE = {"Cache-Control": "no-store"}


def job_links(job_id: str) -> Dict[str, str]:
    """Where a block's ref resolves: ref.type -> URL prefix (the page appends ref.path)."""
    return {"file": f"{FACTORY}/job/{job_id}/file/", "preview": f"{FACTORY}/job/{job_id}/preview/"}


class Browse:
    def __init__(self, console: Any):
        self.c = console  # for its data folder only

    async def _read(self, fn: Callable[..., Any], *args: Any) -> Any:
        from roplay.factory.view import NotFound

        try:
            return await asyncio.get_running_loop().run_in_executor(None, fn, *args)
        except NotFound as e:
            raise web.HTTPNotFound(text=str(e)) from None

    @staticmethod
    def _json(data: Any) -> web.Response:
        return web.Response(text=json.dumps(data, separators=(",", ":"), default=str), content_type="application/json",
                            headers=NO_STORE)

    async def jobs_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.factory import view

        return self._json(await self._read(view.jobs))

    async def job_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.factory import view

        job_id = request.match_info["job"]
        out = await self._read(view.detail, job_id)
        out["links"] = job_links(job_id)
        return self._json(out)

    async def file_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.factory import view

        p = await self._read(view.job_file, request.match_info["job"], request.match_info["path"])
        return web.FileResponse(p, headers=NO_STORE)

    async def preview_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.factory import view

        m = request.match_info
        return self._json(await self._read(view.preview, m["job"], m["stage"], m["name"]))

    async def wip_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.library import view

        return self._json(await self._read(view.wip, getattr(self.c, "data", None)))

    async def safety_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.library import safety

        return self._json(await self._read(safety.safety))

    async def objects_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.library import objects

        return self._json(await self._read(objects.objects, getattr(self.c, "data", None)))

    async def mesh_h(self, request: web.Request) -> web.StreamResponse:
        from roplay.library import objects

        try:
            p = await self._read(objects.mesh_file, request.match_info["item"], request.match_info["path"])
        except objects.ObjectNotFound as e:
            raise web.HTTPNotFound(text=str(e)) from None
        return web.FileResponse(p, headers={**NO_STORE, "Content-Type": "text/plain"})

    def install(self, app: web.Application) -> None:
        for path, h in ((f"{FACTORY}/jobs", self.jobs_h), (f"{FACTORY}/wip", self.wip_h),
                        (f"{FACTORY}/job/{{job}}", self.job_h),
                        (f"{FACTORY}/job/{{job}}/file/{{path:.+}}", self.file_h),
                        (f"{FACTORY}/job/{{job}}/preview/{{stage}}/{{name}}", self.preview_h),
                        (f"{LIBRARY}/safety", self.safety_h), (f"{LIBRARY}/objects", self.objects_h),
                        (f"{LIBRARY}/mesh/{{item}}/{{path:.+}}", self.mesh_h)):
            app.router.add_get(path, h)


def install(app: web.Application, console: Any) -> Browse:
    b = Browse(console)
    b.install(app)
    return b
