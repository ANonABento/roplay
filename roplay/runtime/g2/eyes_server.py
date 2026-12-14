"""A warm eyes worker: one process (the eyes venv) with SAM 3 loaded once, answering looks over a local
socket, so a look no longer pays the ~7-8 s model load (robot day 12-05: every look spawned
eyes_scene.py --local and reloaded SAM 3; part of the GPU spikes that made the Thor's fans roar).

    scripts/eyes_scene.py --serve <sock> --local [flags]     the worker (EyesProcess starts it)

One JSON line per connection each way (stdlib only: this module runs in the eyes venv):

    -> {"phrase": "the red can", "flags": [...]}      a look (flags: the worker's own, checked)
    <- {"rc": 0, "out": "<what eyes_scene.py printed>"}  the same output and exit code as a one-shot run
    -> {"ping": true}                                  <- {"pid": ..., "flags": [...], "ready": bool}

Looks run one at a time, in the worker; the camera capture stays a child process (capture_view.py:
the GDK can segfault, rc 139) so a crash there can't take the loaded models with it. The worker
exits after `idle_s` without a look ($ROPLAY_EYES_WARM_S, 600 s). The client (eyes_look.EyesProcess)
kills it on STOP / a timeout, as it kills a one-shot look, and falls back to a one-shot look when
the worker is down or dies mid-look.
"""

from __future__ import annotations

import json
import os
import socket
import time
import traceback
from typing import Callable, Dict, Optional, Sequence, Tuple

WARM_S = float(os.environ.get("ROPLAY_EYES_WARM_S", "600"))


def pid_path(sock: str) -> str:
    return sock + ".pid"


def read_pid(sock: str) -> Optional[int]:
    try:
        return int(open(pid_path(sock)).read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _recv_line(conn: socket.socket, limit: int = 1 << 22) -> bytes:
    buf = b""
    while b"\n" not in buf:
        chunk = conn.recv(65536)
        if not chunk:
            break
        buf += chunk
        if len(buf) > limit:
            break
    return buf.split(b"\n", 1)[0]


def serve(sock: str, handle: Callable[[Dict], Tuple[int, str]], flags: Sequence[str] = (), idle_s: float = WARM_S,
          load: Optional[Callable[[], None]] = None, log=print) -> None:
    """Bind `sock` first (a look sent while the models load waits in the backlog), then `load()`, then
    answer looks with `handle(request) -> (rc, out)` until `idle_s` pass without one."""
    try:
        os.unlink(sock)
    except OSError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock)
    srv.listen(4)
    with open(pid_path(sock), "w") as f:
        f.write(f"{os.getpid()}\n")
    ready = False
    try:
        if load is not None:
            t0 = time.time()
            load()
            log(f"eyes worker: loaded in {time.time() - t0:.1f} s (pid {os.getpid()}), idle-out {idle_s:.0f} s")
        ready = True
        srv.settimeout(1.0)
        last = time.time()
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                if time.time() - last > idle_s:
                    log(f"eyes worker: {idle_s:.0f} s without a look: exiting")
                    return
                continue
            with conn:
                conn.settimeout(10.0)
                try:
                    req = json.loads(_recv_line(conn) or b"{}")
                except (ValueError, OSError):
                    continue
                conn.settimeout(None)
                if req.get("ping"):
                    reply = {"pid": os.getpid(), "flags": list(flags), "ready": ready}
                elif list(req.get("flags") or []) != list(flags):
                    reply = {"rc": 99, "out": f"eyes worker started with {list(flags)}, not {req.get('flags')}"}
                else:
                    t0 = time.time()
                    try:
                        rc, out = handle(req)
                    except BaseException as e:  # noqa: BLE001 -- SystemExit too: a look failing is a result
                        rc, out = (e.code if isinstance(e, SystemExit) and isinstance(e.code, int) else 1), \
                            traceback.format_exc()[-3000:]
                    log(f"eyes worker: {req.get('phrase')!r} -> rc {rc} in {time.time() - t0:.1f} s")
                    reply = {"rc": rc, "out": out}
                    last = time.time()
                try:
                    conn.sendall((json.dumps(reply) + "\n").encode())
                except OSError:
                    pass
    finally:
        srv.close()
        if read_pid(sock) == os.getpid():  # (not a newer worker's)
            for p in (sock, pid_path(sock)):
                try:
                    os.unlink(p)
                except OSError:
                    pass


class NoWorker(ConnectionError):
    """Nothing listens on the socket (no worker, or not bound yet)."""


def ask(sock: str, req: Dict, timeout_s: float, on_conn: Optional[Callable[[socket.socket], None]] = None) -> Dict:
    """One request -> its reply. Raises ConnectionError (no worker / it died mid-look) or TimeoutError."""
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c.settimeout(min(2.0, timeout_s))
        try:
            c.connect(sock)
        except OSError as e:
            raise NoWorker(f"no eyes worker at {sock} ({e})") from None
        if on_conn is not None:
            on_conn(c)
        c.settimeout(timeout_s)
        try:
            c.sendall((json.dumps(req) + "\n").encode())
            line = _recv_line(c)
        except socket.timeout:
            raise TimeoutError(f"no answer from the eyes worker in {timeout_s:.0f} s") from None
        except OSError as e:
            raise ConnectionError(f"the eyes worker went away ({e})") from None
        if not line:
            raise ConnectionError("the eyes worker went away mid-look")
        try:
            return json.loads(line)
        except ValueError:
            raise ConnectionError("the eyes worker sent garbage") from None
    finally:
        c.close()
