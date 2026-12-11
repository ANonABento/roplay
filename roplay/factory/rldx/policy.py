"""The RLDX-1.1 student as a registry Policy: our frame -> RLDX's observation dict -> its server -> our ActionChunk.

    from roplay.factory.rldx.policy import RldxPolicy, InProcessTransport
    pol = RldxPolicy(manifest)                                   # ZeroMQ client to params.server
    pol = RldxPolicy(manifest, transport=InProcessTransport(fn)) # tests: fn(observation) -> (actions, info)

What is sent (one call per chunk; the spec read from RLDX's docs, with the keys we registered in g2_config.py):

    {"video":    {"head" | "wrist_left" | "wrist_right": uint8 (1, 1, H, W, 3)},      g2_config.VIDEO_KEYS
     "state":    {"left_arm": f32 (1, 1, 7), "right_arm": (1, 1, 7), "grippers": (1, 1, 2), "waist": (1, 1, 5)},
     "language": {"annotation.human.task_description": [["Pick up the can and put it into the bin."]]}}

B = 1, T = 1 (g2_config.OBS_INDICES). The state groups are the slices of the 21-d vector that meta/modality.json
gives (lerobot21.GROUPS); the frame's `observation.state` already is that vector (G2Adapter), and the images
already are the dataset's size and fit (the gate's recorder, or StudentPolicy.frame on a robot): nothing here
knows a joint order or resizes. The reply: {group: f32 (1, horizon, dim)} absolute joint targets, un-normalised
by the server (a key may carry an "action." prefix: accepted), plus an info dict. The groups are put back into
the 21-d vector in the same slices -> (horizon, 21) rows, the student's contract (`action[k]` = targets k + 1
steps ahead, grippers 0 open .. 1 closed); `StudentPolicy` turns them into an ActionChunk through G2Adapter.

RLDX has no "done": the student says done once `params.episode_s` of policy time has passed (the gate then
judges the twin's state); without it the run ends at the manifest's timeout (a monitor refusal).

Transport: `Transport.infer(observation) -> (actions, info)`. `InProcessTransport` (tests, or an RLDX policy
loaded in this process) and `ZmqTransport` (RLDX's `run_rldx_server.py`: ZeroMQ REQ/REP + msgpack). The ZeroMQ
message envelope is NOT known from RLDX's docs: it is isolated in `RldxEnvelope` below, written after GR00T
N1.6's PolicyServer / PolicyClient (which RLDX's server follows as far as we know). CONFIRM ON THE GPU MACHINE.
pyzmq and msgpack are imported only when a ZmqTransport is made (this Mac's venv has neither).

Manifest `params` (configs/skill_manifests/pick_rldx.yaml): server ("tcp://host:5555"; env ROPLAY_RLDX_SERVER
overrides), timeout_ms (per call, default 2000), api_token, episode_s, task (overrides the task line).
"""

from __future__ import annotations

import io
import os
import time
import warnings
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple

import numpy as np

from roplay.factory.episodes.dataset import FORMAT
from roplay.factory.episodes.lerobot21 import GROUPS, VIDEO_KEYS
from roplay.factory.student import StudentPolicy, obs_config

with warnings.catch_warnings():  # (g2_config tries to register itself with RLDX, absent here: a warning)
    warnings.simplefilter("ignore")
    from roplay.factory.rldx import g2_config

DIM = 21
STATE_KEYS = list(g2_config.STATE_KEYS)
ACTION_KEYS = list(g2_config.ACTION_KEYS)
CAMS = list(g2_config.VIDEO_KEYS)  # short names, as modality.json
LANGUAGE_KEY = g2_config.LANGUAGE_KEYS[0]  # "annotation.human.task_description" (what we registered)
HORIZON = g2_config.ACTION_HORIZON
if STATE_KEYS != list(GROUPS) or ACTION_KEYS != list(GROUPS) or set(CAMS) != set(VIDEO_KEYS):
    raise ImportError("g2_config.py and lerobot21.py disagree on the G2 groups / cameras")
DEFAULT_SERVER = "tcp://127.0.0.1:5555"


class RldxError(RuntimeError):
    """The server's reply was not what the G2 config says it must be (or the server reported an error)."""


# --- observation / reply (our side; verified against nothing but our own config) ---------------------------------
def rldx_observation(frame: Mapping[str, Any], task: str) -> Dict[str, Any]:
    """An episode-format frame (gate / StudentPolicy) -> RLDX's observation dict (module doc)."""
    state = np.asarray(frame["observation.state"], np.float32).reshape(DIM)
    video = {}
    for cam in CAMS:
        key = VIDEO_KEYS[cam]
        if key not in frame:
            raise ValueError(f"RLDX needs {cam} ({key}) in every frame: put its camera in the manifest's needs.cameras")
        img = np.asarray(frame[key])
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{key}: {img.dtype} {img.shape}, RLDX takes uint8 (H, W, 3)")
        video[cam] = np.ascontiguousarray(img)[None, None]
    return {"video": video,
            "state": {g: state[a:b][None, None].copy() for g, (a, b) in GROUPS.items()},
            "language": {LANGUAGE_KEY: [[str(task)]]}}


def check_observation(obs: Mapping[str, Any], sizes: Optional[Mapping[str, Tuple[int, int]]] = None) -> None:
    """Raise ValueError unless `obs` is what we send (keys, dtypes, B = T = 1, sizes when given)."""
    if set(obs) != {"video", "state", "language"}:
        raise ValueError(f"observation keys {sorted(obs)}")
    if set(obs["video"]) != set(CAMS):
        raise ValueError(f"video keys {sorted(obs['video'])}, want {CAMS}")
    for cam, v in obs["video"].items():
        if v.dtype != np.uint8 or v.ndim != 5 or v.shape[:2] != (1, 1) or v.shape[4] != 3:
            raise ValueError(f"video {cam}: {v.dtype} {v.shape}, want uint8 (1, 1, H, W, 3)")
        if sizes is not None and tuple(v.shape[2:4]) != tuple(sizes[VIDEO_KEYS[cam]]):
            raise ValueError(f"video {cam}: {v.shape[2]}x{v.shape[3]}, the dataset's is {sizes[VIDEO_KEYS[cam]]}")
    if list(obs["state"]) != STATE_KEYS:
        raise ValueError(f"state keys {list(obs['state'])}, want {STATE_KEYS}")
    for g, (a, b) in GROUPS.items():
        s = obs["state"][g]
        if s.dtype != np.float32 or s.shape != (1, 1, b - a):
            raise ValueError(f"state {g}: {s.dtype} {s.shape}, want float32 (1, 1, {b - a})")
    lang = obs["language"]
    if list(lang) != [LANGUAGE_KEY] or not (isinstance(lang[LANGUAGE_KEY], list) and len(lang[LANGUAGE_KEY]) == 1
                                            and isinstance(lang[LANGUAGE_KEY][0], list)
                                            and isinstance(lang[LANGUAGE_KEY][0][0], str)):
        raise ValueError(f"language {lang!r}, want {{{LANGUAGE_KEY!r}: [[task]]}}")


def rows_from_actions(actions: Mapping[str, Any]) -> np.ndarray:
    """RLDX's reply actions {group: (1, H, dim) | (H, dim)} -> (H, 21) rows in our vector order (GROUPS' slices)."""
    if not isinstance(actions, Mapping):
        raise RldxError(f"actions: {type(actions).__name__}, want a dict of groups")
    got = {str(k).removeprefix("action."): v for k, v in actions.items()}
    if miss := [g for g in ACTION_KEYS if g not in got]:
        raise RldxError(f"the reply has no action group(s) {miss} (got {sorted(actions)})")
    H = None
    out = None
    for g, (a, b) in GROUPS.items():
        v = np.asarray(got[g], np.float32)
        if v.ndim == 3:
            if v.shape[0] != 1:
                raise RldxError(f"action {g}: batch {v.shape[0]}, we send 1")
            v = v[0]
        if v.ndim != 2 or v.shape[1] != b - a:
            raise RldxError(f"action {g}: shape {np.shape(got[g])}, want (1, horizon, {b - a})")
        if H is None:
            H = v.shape[0]
            out = np.empty((H, DIM), np.float32)
        elif v.shape[0] != H:
            raise RldxError(f"action {g}: horizon {v.shape[0]}, the other groups have {H}")
        out[:, a:b] = v
    if not np.all(np.isfinite(out)):
        raise RldxError("the reply has non-finite actions")
    return out


# --- transports ---------------------------------------------------------------------------------------------------
class Transport(Protocol):
    def infer(self, observation: Dict[str, Any],
              options: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]: ...

    def close(self) -> None: ...


class InProcessTransport:
    """`fn(observation) -> (actions, info)` in this process (tests: a fake server; or an RLDX policy object loaded
    here). Checks every observation against what RLDX's G2 config takes. `sleep_s`: wall time per call (to test
    the runner's real-latency mode)."""

    def __init__(self, fn: Callable[[Dict[str, Any]], Any], sleep_s: float = 0.0, sizes=None):
        self.fn, self.sleep_s, self.sizes = fn, float(sleep_s), sizes
        self.calls = 0

    def infer(self, observation, options=None):
        check_observation(observation, self.sizes)
        self.calls += 1
        self.last_options = options
        if self.sleep_s:
            time.sleep(self.sleep_s)
        got = self.fn(observation)
        actions, info = got if isinstance(got, tuple) else (got, {})
        return actions, dict(info or {})

    def close(self) -> None:
        pass


# =================================================================================================================
# RLDX ENVELOPE -- UNVERIFIED. Everything RLDX's docs did not tell us about the wire format is in this one class.
# Written after GR00T N1.6's gr00t/policy/server_client.py (PolicyServer / PolicyClient), which RLDX's
# run_rldx_server.py is assumed to follow: a request is a msgpack map {"endpoint": "get_action", "data":
# {"observation": obs, "options": None}} (+ "api_token" when set); numpy arrays travel as {"__ndarray_class__":
# True, "as_npy": <np.save bytes>}; the reply is [actions, info] (or a map with "error"). Endpoints assumed:
# "ping", "get_action", "reset". CONFIRM ON THE GPU MACHINE: read run_rldx_server.py, then fix only this class
# (and the test of it in tests/test_factory_student.py).
# =================================================================================================================
class RldxEnvelope:
    ENDPOINT_ACT = "get_action"

    @staticmethod
    def encode_np(obj):
        if isinstance(obj, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    @staticmethod
    def decode_np(obj):
        if isinstance(obj, dict) and obj.get("__ndarray_class__"):
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    @classmethod
    def request(cls, msgpack, endpoint: str, data: Any = None, api_token: Optional[str] = None) -> bytes:
        msg: Dict[str, Any] = {"endpoint": endpoint}
        if data is not None:
            msg["data"] = data
        if api_token:
            msg["api_token"] = api_token
        return msgpack.packb(msg, default=cls.encode_np, use_bin_type=True)

    @classmethod
    def act_request(cls, msgpack, observation: Dict[str, Any], api_token: Optional[str] = None,
                    options: Optional[Dict[str, Any]] = None) -> bytes:
        return cls.request(msgpack, cls.ENDPOINT_ACT, {"observation": observation, "options": options}, api_token)

    @classmethod
    def reply(cls, msgpack, raw: bytes) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        got = msgpack.unpackb(raw, object_hook=cls.decode_np, raw=False, strict_map_key=False)
        if isinstance(got, dict) and "error" in got:
            raise RldxError(f"the RLDX server says: {got['error']}")
        if isinstance(got, (list, tuple)) and len(got) == 2:
            return got[0], dict(got[1] or {})
        if isinstance(got, dict) and "action" in got:  # (another plausible shape)
            return got["action"], dict(got.get("info") or {})
        if isinstance(got, dict):
            return got, {}
        raise RldxError(f"unexpected reply from the RLDX server: {type(got).__name__}")
# ==================================================================================================================


class ZmqTransport:
    """A ZeroMQ REQ client to RLDX's server (`run_rldx_server.py`). One request at a time. A call that times out
    closes and re-opens the socket (a REQ socket is stuck after an unanswered request) and raises TimeoutError."""

    def __init__(self, address: str = DEFAULT_SERVER, timeout_ms: int = 2000, api_token: Optional[str] = None):
        try:
            import msgpack
            import zmq
        except ImportError as e:
            raise ImportError(f"the RLDX client needs pyzmq and msgpack in this Python ({e}); install them in the env "
                              f"that runs the twin / the robot side (`pip install pyzmq msgpack`), or use "
                              f"InProcessTransport") from None
        self.zmq, self.msgpack = zmq, msgpack
        self.address, self.timeout_ms, self.api_token = address, int(timeout_ms), api_token
        self.ctx = zmq.Context.instance()
        self.sock = None
        self._open()

    def _open(self) -> None:
        if self.sock is not None:
            self.sock.close(linger=0)
        self.sock = self.ctx.socket(self.zmq.REQ)
        self.sock.setsockopt(self.zmq.LINGER, 0)
        self.sock.connect(self.address)

    def _call(self, payload: bytes) -> bytes:
        self.sock.send(payload)
        if not self.sock.poll(self.timeout_ms, self.zmq.POLLIN):
            self._open()
            raise TimeoutError(f"no reply from the RLDX server at {self.address} within {self.timeout_ms} ms")
        return self.sock.recv()

    def ping(self) -> bool:
        try:
            self._call(RldxEnvelope.request(self.msgpack, "ping", api_token=self.api_token))
            return True
        except TimeoutError:
            return False

    def infer(self, observation, options=None):
        raw = self._call(RldxEnvelope.act_request(self.msgpack, observation, self.api_token, options))
        return RldxEnvelope.reply(self.msgpack, raw)

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close(linger=0)
            self.sock = None


# --- the student ------------------------------------------------------------------------------------------------
class RldxStudent:
    """An episode-format student (roplay.factory.gate's contract: reset(info), act(frame) -> rows) served by RLDX."""

    obs_format = FORMAT

    def __init__(self, manifest=None, transport: Optional[Transport] = None):
        self.m = manifest
        p = dict(getattr(manifest, "params", None) or {})
        self.params = p
        self.episode_s = float(p["episode_s"]) if p.get("episode_s") is not None else None
        self.task_override = p.get("task")
        self.fps = float(manifest.policy.rate_hz) if manifest is not None and manifest.policy else 30.0
        if manifest is not None and manifest.policy is not None and manifest.policy.horizon < HORIZON:
            raise ValueError(f"{manifest.name}: policy.horizon {manifest.policy.horizon} < RLDX's {HORIZON}-step chunk")
        self.sizes = obs_config(manifest).sizes if manifest is not None and manifest.policy is not None else None
        if transport is None:
            server = os.environ.get("ROPLAY_RLDX_SERVER") or p.get("server") or DEFAULT_SERVER
            transport = ZmqTransport(server, int(p.get("timeout_ms", 2000)), p.get("api_token"))
        self.transport = transport
        self.task = ""
        self.last_info: Dict[str, Any] = {}
        # RLDX's real-time chunking (server started with `rtc:trained --rtc.delay D --rtc.exec-horizon E`, a
        # checkpoint trained with --rtc-training-max-delay >= D): each request carries the rest of the previous
        # chunk from this frame on, and the server keeps the first `rtc_delay` of those steps (the ones that play
        # while it thinks) as they were, so the new chunk goes on from the old one. 0 / absent: off.
        self.rtc_delay = int(p.get("rtc_delay") or 0)
        self._prev: Optional[Tuple[int, np.ndarray]] = None  # (frame index it was asked at, its rows)

    def reset(self, info: Mapping[str, Any]) -> None:
        self.task = str(self.task_override or info.get("task") or "")
        self._prev = None
        if not self.task:
            raise ValueError("the RLDX student needs a task line")

    def act(self, frame: Mapping[str, Any]) -> Dict[str, Any]:
        obs = rldx_observation(frame, self.task)
        if self.sizes is not None:
            check_observation(obs, self.sizes)  # the frames are the dataset's size, or this says so
        n = int(frame.get("frame_index", 0))
        options = None
        if self.rtc_delay and self._prev is not None:
            n0, old = self._prev
            rest = old[max(0, n - n0):]  # old[j] is the target of frame n0 + 1 + j; the new chunk's step k: n + 1 + k
            if len(rest) >= self.rtc_delay:
                options = {"action_prefix": np.ascontiguousarray(rest[None], np.float32),
                           "rtc_prefix_len": [self.rtc_delay]}
        actions, info = self.transport.infer(obs, options) if options is not None else self.transport.infer(obs)
        self.last_info = dict(info or {})
        rows = rows_from_actions(actions)
        self._prev = (n, rows)
        t = float(frame.get("frame_index", 0)) / self.fps
        done = self.episode_s is not None and t >= self.episode_s
        return {"action": rows, "done": done, "ok": True,
                "say": f"RLDX student ran {t:.1f} s." if done else ""}


class RldxPolicy(StudentPolicy):
    """The registry entry (`roplay.factory.rldx.policy:RldxPolicy`): a StudentPolicy (frames built from the
    registry's Observation: any robot) around an RldxStudent. The factory gate takes `.student` and feeds it the
    twin recorder's frames instead (gate.EpisodeFormatPolicy)."""

    def __init__(self, manifest, transport: Optional[Transport] = None):
        super().__init__(RldxStudent(manifest, transport), obs_config(manifest))
