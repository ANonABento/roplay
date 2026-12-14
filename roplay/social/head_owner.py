"""Who owns the head, and may the glance take a frame now (user decision 2026-12-10).

    Idle, the glance owns the head. During a task, the running task or action owns it for as long as it uses it;
    once the head is free, the glance takes over again, so the robot stays aware while it works.

Two parts, numbers in configs/social/head.yaml (with their sources):

    HeadOwner     the one register of who holds the head: (who, since). Holders claim it explicitly
                  (`with owner.holding("closer look"): ...`) or are read from a source the owner polls (another
                  process's head move: motion_gate.head_busy(); the eyes' look in this process). The glance is never
                  a holder: it uses the head only when nobody else does.
    HeadArbiter   per lane tick: free (nobody holds it, the head is still and has settled) or the skip reason:
                  "head in use: <who>", "head moving", "head moved", "head settling". The sight lane drops its frames
                  and rebases the near gate's reference whenever the head is not free, so a frame from a moving or
                  held head never counts as a change (roplay.orchestrator.sight.SightLane).

Pure logic, no camera and no robot: the twin, the real robot and the tests hand in a joints reader and sources.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "social" / "head.yaml"

# the arbiter's reasons (the console's Sight view shows them as "skipped: <reason>")
IN_USE = "head in use: "
MOVING = "head moving"
MOVED = "head moved"
SETTLING = "head settling"
NO_JOINTS = "head: no joint reading"


def load_head_config(path: Path | str = CONFIG) -> Dict:
    return yaml.safe_load(Path(path).read_text())


# --- who holds the head ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hold:
    who: str
    since: float  # on the owner's clock (the lane's)


class HeadOwner:
    """The head's holders (module doc). `holder()` is the one that has held it longest (None: free). Thread-safe:
    a task claims from its own thread while the lane reads from its."""

    def __init__(self, clock: Callable[[], float], sources: Sequence[Callable[[], Optional[str]]] = ()):
        self.clock = clock
        self._lock = threading.Lock()
        self._claims: Dict[int, Hold] = {}
        self._next = 0
        self._sources: List[Callable[[], Optional[str]]] = list(sources)
        self._seen: Dict[str, float] = {}  # a source's holder -> since (first polled)

    def claim(self, who: str) -> int:
        """`who` uses the head from now until `release(token)`."""
        with self._lock:
            self._next += 1
            self._claims[self._next] = Hold(str(who), self.clock())
            return self._next

    def release(self, token: int) -> None:
        with self._lock:
            self._claims.pop(token, None)

    @contextmanager
    def holding(self, who: str) -> Iterator[Hold]:
        token = self.claim(who)
        try:
            yield self._claims[token]
        finally:
            self.release(token)

    def add_source(self, source: Callable[[], Optional[str]]) -> None:
        """`source()` -> who holds the head now (a holder outside this code's reach), else None."""
        with self._lock:
            self._sources.append(source)

    def holders(self) -> List[Hold]:
        """Everyone holding the head now, longest first."""
        now = self.clock()
        polled = []
        for src in list(self._sources):
            try:
                who = src()
            except Exception:  # noqa: BLE001 -- a source that cannot tell holds nothing (it is logged by its owner)
                who = None
            if who:
                polled.append(str(who))
        with self._lock:
            self._seen = {w: self._seen.get(w, now) for w in polled}
            out = list(self._claims.values()) + [Hold(w, t) for w, t in self._seen.items()]
        return sorted(out, key=lambda h: h.since)

    def holder(self) -> Optional[Hold]:
        hs = self.holders()
        return hs[0] if hs else None


def motion_gate_source(head_busy: Callable[[], Optional[str]], cut: str) -> Callable[[], Optional[str]]:
    """Another process moving the head (motion_gate.head_busy: an eyes look's sweep or aim, its way back), as a holder:
    the part of its line before `cut` (head.yaml still.busy_who_cut)."""
    def who() -> Optional[str]:
        why = head_busy()
        return why.split(cut, 1)[0] if why else None
    return who


def lock_source(lock, who: str) -> Callable[[], Optional[str]]:
    """A lock held while something in this process uses the head (the eyes' look: TableLive._eyes_lock)."""
    return lambda: who if lock.locked() else None


# --- may the glance take a frame now ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class StillConfig:
    joints: Tuple[str, ...]
    max_speed_rad_s: float
    max_drift_rad: float
    settle_s: float

    @classmethod
    def from_config(cls, head: Mapping, joints: Sequence[str], near: Mapping) -> "StillConfig":
        """head.yaml `still` (null limits: derived from the shift allowed on the near gate's grid, module doc of
        head.yaml); `joints`: the names of the profile groups head.yaml `joints` names; `near`: glance_policy.yaml
        near (grid_px, rate_hz)."""
        from roplay.social.near_gate import camera_spec

        st = dict(head["still"])
        (fx, fy, _, _), (w, _) = camera_spec(head.get("camera", "head_color"))
        f_grid = min(fx, fy) * float(near["grid_px"]) / float(w)  # grid pixels per radian of camera turn
        shift = float(st["max_shift_grid_px"])
        speed = st.get("max_speed_rad_s")
        drift = st.get("max_drift_rad")
        return cls(tuple(joints),
                   float(speed) if speed is not None else shift * float(near["rate_hz"]) / f_grid,
                   float(drift) if drift is not None else shift / f_grid,
                   float(st["settle_s"]))


def profile_joints(groups: Mapping[str, Sequence[str]], names: Sequence[str]) -> List[str]:
    """The joints of the named profile groups (head.yaml `joints`), in order."""
    return [j for g in names for j in groups.get(g, [])]


@dataclass
class HeadState:
    free: bool
    why: str = ""
    hold: Optional[Hold] = None
    speed: Optional[float] = None  # rad/s, the fastest camera-carrying joint since the last step


class HeadArbiter:
    """Free, or why not (module doc). `joints()` -> {name: rad} for (at least) the config's joints, or None (cannot
    read them: not free); no reader at all (a source with no joints) -> only the holders are checked. Call `step` at
    the lane's rate with the lane's clock."""

    def __init__(self, owner: HeadOwner, cfg: StillConfig,
                 joints: Optional[Callable[[], Optional[Mapping[str, float]]]] = None):
        self.owner, self.cfg, self.joints = owner, cfg, joints
        self._prev: Optional[Tuple[float, Dict[str, float]]] = None
        self._ref: Optional[Dict[str, float]] = None  # the pose the current view was seen from
        self._still_since: Optional[float] = None

    def _away(self, why: str, hold: Optional[Hold] = None, speed: Optional[float] = None) -> HeadState:
        self._still_since = None
        self._ref = None  # whatever the gate saw before is not this view: a new reference once free
        return HeadState(False, why, hold, speed)

    def step(self, now: float) -> HeadState:
        hold = self.owner.holder()
        if hold is not None:
            self._prev = None
            return self._away(IN_USE + hold.who, hold)
        if self.joints is None:
            return HeadState(True)
        js = self.joints()
        q = {n: float(js[n]) for n in self.cfg.joints if js is not None and js.get(n) is not None}
        if not q:
            self._prev = None
            return self._away(NO_JOINTS)
        prev, self._prev = self._prev, (now, q)
        speed = None
        if prev is not None and now > prev[0]:
            common = [n for n in q if n in prev[1]]
            speed = max((abs(q[n] - prev[1][n]) for n in common), default=0.0) / (now - prev[0])
            if speed > self.cfg.max_speed_rad_s:
                return self._away(MOVING, speed=speed)
        if self._ref is not None:
            drift = max((abs(q[n] - self._ref[n]) for n in q if n in self._ref), default=0.0)
            if drift > self.cfg.max_drift_rad:
                self._ref = dict(q)  # moved slowly: the view since is new; settle from here
                self._still_since = now
                return HeadState(False, MOVED, speed=speed)
        if self._still_since is None:
            self._still_since = now
        if now - self._still_since < self.cfg.settle_s - 1e-9:
            return HeadState(False, SETTLING, speed=speed)
        if self._ref is None:
            self._ref = dict(q)
        return HeadState(True, speed=speed)


def make_arbiter(owner: HeadOwner, groups: Mapping[str, Sequence[str]],
                 joints: Optional[Callable[[], Optional[Mapping[str, float]]]], near: Mapping,
                 cfg: Optional[Dict] = None) -> HeadArbiter:
    """The arbiter for a robot profile's `groups` (head.yaml `joints` names them) and the near gate's policy."""
    cfg = cfg or load_head_config()
    return HeadArbiter(owner, StillConfig.from_config(cfg, profile_joints(groups, cfg["joints"]), near), joints)


def robot_joints(robot, names: Sequence[str]) -> Callable[[], Optional[Dict[str, float]]]:
    """A joints reader on any `Robot` (twin or RealG2: joint_positions); a read that fails gives None (the arbiter:
    "head: no joint reading", not free)."""
    names = list(names)

    def read() -> Optional[Dict[str, float]]:
        try:
            return dict(zip(names, robot.joint_positions(names), strict=True))
        except Exception:  # noqa: BLE001 -- a GDK read can fail; the glance waits, the session goes on
            return None
    return read
