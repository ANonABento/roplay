"""A precomputed swing library: arm poses for the paddle over the contact window, so a swing is planned
in milliseconds instead of seconds (the planner's time was ~96% online IK: ~50 solves a plan).

Grid: blade-centre positions in front of the shoulder (5 cm) x face normals (10 deg), table frame.
Every entry is solved from an already-solved neighbour, outward from the ready pose, and kept only if
it stays close in joint space to that neighbour: the whole library is **one arm shape** (the ready
pose's family), so a swing between any two entries is a short, smooth joint move -- the property the
elbow-low experiment showed matters (docs/research/ping_pong.md section 10). Every entry passes the
safety gate (with the swing margin) and the joint rules.

Online (LibrarySolver, refine on): the library is a pre-screen and a warm start. No entry near the
pose = out of reach, no IK spent (failed online solves were most of the planning time); otherwise a few
IK iterations from the interpolated pose to the exact pose and face, pulled toward the arm's pose now
(the nearest arm shape). ~15-20 ms a plan vs ~2 s online, same or better returns (docs/research/
ping_pong.md section 12). Built once per stand / mount / ready pose, cached under out/ping_pong/swing_lib/.

    lib = SwingLibrary.build_or_load(rally, ready_pose(rally))
    rally.swing_lib = lib            # plan_swing uses it (and its faces) from then on
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "out" / "ping_pong" / "swing_lib"
STEP = 0.05  # m
FWD = (0.10, 0.95)  # m in front of the shoulder (x): backswings reach 25 cm behind a contact
SIDE = 0.60  # m either side of the middle zone (y)
UP = (0.10, 0.65)  # m over the table (z)
PITCHES = (-10, 0, 10, 20, 30, 40)  # deg: face normal tilted up
YAWS = (-30, -20, -10, 0, 10, 20, 30)  # deg: face normal turned toward the robot's left (+y)
FAMILY_RAD = 0.6  # max joint change between grid neighbours: more is another arm shape
FK_TOL = 0.01  # m: an interpolated pose must put the blade this close


# pp9 (12-17): the robot-to-table pose a library is built and cached at, on the robot path (build_or_load bucket=True):
# the setup's table moves a few mm / tenths of a degree between sessions (12-17: 2.9 cm / 0.69 deg after a stance
# re-check), and a build took 211-243 s on the idle Mac, 770 s loaded
TABLE_BUCKET_M = 0.01
TABLE_BUCKET_DEG = 0.5


def bucket_table(table):
    """`table` (TableFrame) snapped: its translation to TABLE_BUCKET_M, its rotation (as a rotation vector, deg) to
    TABLE_BUCKET_DEG. Tables in one bucket give the same TableFrame (and library key)."""
    from scipy.spatial.transform import Rotation

    from roplay.rally.geometry import TableFrame

    t = np.round(np.asarray(table.t, float) / TABLE_BUCKET_M) * TABLE_BUCKET_M
    rv = np.round(np.degrees(Rotation.from_matrix(np.asarray(table.R, float)).as_rotvec()) / TABLE_BUCKET_DEG)
    R = Rotation.from_rotvec(np.radians(rv * TABLE_BUCKET_DEG)).as_matrix()
    return TableFrame(R, t + 0.0)  # (+ 0.0: no -0.0 in the key)


class _AtTable:
    """The rally as SwingLibrary.build reads it, at another table: its own table and gate, everything else the rally's."""

    def __init__(self, rally, table):
        from roplay.rally.safety_gate import SafetyGate

        self._rally, self.table = rally, table
        self.gate = SafetyGate(rally.cfg, rally.kin, table)

    def __getattr__(self, name):
        return getattr(self._rally, name)


def face(pitch: float, yaw: float) -> np.ndarray:
    p, y = math.radians(pitch), math.radians(yaw)
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])


class SwingLibrary:
    def __init__(self, origin: np.ndarray, shape: Tuple[int, int, int], normals: np.ndarray, names, Q: np.ndarray,
                 ok: np.ndarray):
        self.origin, self.shape, self.normals, self.names = np.asarray(origin, float), shape, normals, list(names)
        self.Q, self.ok = Q, ok  # (faces, nx, ny, nz, joints), (faces, nx, ny, nz)
        self.loose = np.zeros_like(ok)  # stroke-only poses (within the planner's backswing tolerance)
        self.rally = None

    # --- build ---------------------------------------------------------------------------------
    @staticmethod
    def _key(rally, ready: Dict[str, float]) -> str:
        cfg = rally.cfg
        blob = json.dumps({"t": np.round(rally.table.t, 3).tolist(), "R": np.round(rally.table.R, 4).tolist(),
                           "mount": list(cfg.paddle_mount_deg), "out": cfg.paddle_out_m,
                           "clear": [cfg.table_clearance_m, cfg.net_clearance_m],
                           "ready": {j: round(v, 4) for j, v in ready.items()},
                           "grid": [STEP, FWD, SIDE, UP, PITCHES, YAWS, FAMILY_RAD], "v": 3,
                           # run 5: a posture prior in the IK / a player's stance (frozen torso, free arm) build a
                           # different library; absent for today's setup, so its cache keys are unchanged
                           **({"natural": [getattr(rally.kin, "posture_tag", None), getattr(rally, "stance_tag", None)]}
                              if getattr(rally.kin, "posture_tag", None) or getattr(rally, "stance_tag", None) else {}),
                           # run 6: a mount's offset / the rigid paddle model (absent for today's: its keys unchanged)
                           **({"mount6": [getattr(cfg, "paddle_mount_offset_m", 0.0), getattr(cfg, "paddle_model", "site")]}
                              if getattr(cfg, "paddle_mount_offset_m", 0.0) or getattr(cfg, "paddle_model", "site") != "site" else {}),
                           # run 7: an in-hand / sleeve grip (absent for today's "handle": its keys unchanged)
                           **({"grip7": cfg.paddle_grip} if (getattr(cfg, "paddle_grip", "handle") or "handle") != "handle" else {}),
                           # run 8: a handle box other than the profile's 30 x 100 x 24 mm (absent otherwise: keys unchanged)
                           **({"handle8": [round(float(v), 4) for v in cfg.paddle_handle_box_m]}
                              if tuple(round(float(v), 4) for v in cfg.paddle_handle_box_m) != (0.03, 0.1, 0.024) else {})},
                          sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    @classmethod
    def build_or_load(cls, rally, ready: Dict[str, float], log=print, bucket: bool = False) -> "SwingLibrary":
        """bucket (pp9, the robot path): build and key the library at the session table snapped to TABLE_BUCKET_M /
        TABLE_BUCKET_DEG (bucket_table), so a session whose table moved a few mm reuses it (a build is 4-13 min); the
        poses are then up to ~1 cm off for the real table: every plan still solves its contact pose exactly (_exact)
        and passes check_plan against the real table."""
        CACHE.mkdir(parents=True, exist_ok=True)
        src = _AtTable(rally, bucket_table(rally.table)) if bucket else rally
        path = CACHE / f"{cls._key(src, ready)}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=False)
            lib = cls(z["origin"], tuple(z["shape"]), z["normals"], list(z["names"]), z["Q"], z["ok"])
            lib.loose = z["loose"]
        else:
            lib = cls.build(src, ready, log)
            if not lib.ok.any():  # the flood fill starts at the ready blade with READY_FACE: a ready pose whose face
                # is far from it (e.g. a backswing pose) solves nothing; never cache that as "no reach"
                raise ValueError("swing library empty from this ready pose (its face is far from READY_FACE): "
                                 "build the library from the usual ready pose and wait elsewhere")
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")  # parallel workers: write, then rename
            np.savez_compressed(tmp, origin=lib.origin, shape=np.array(lib.shape), normals=lib.normals,
                                names=np.array(lib.names), Q=lib.Q, ok=lib.ok, loose=lib.loose)
            os.replace(tmp, path)
        lib.rally = rally
        return lib

    @classmethod
    def build(cls, rally, ready: Dict[str, float], log=print) -> "SwingLibrary":
        from roplay.rally.swing import FAST_MARGIN
        from roplay.robot.safety import position_violations

        t0 = time.time()
        sx = float(rally.gate.shoulder_table[0])
        mid = float(rally.zones["middle"][1])
        origin = np.array([sx + FWD[0], mid - SIDE, UP[0]])
        shape = (int(round((FWD[1] - FWD[0]) / STEP)) + 1, int(round(2 * SIDE / STEP)) + 1,
                 int(round((UP[1] - UP[0]) / STEP)) + 1)
        normals = np.array([face(p, y) for p, y in itertools.product(PITCHES, YAWS)])
        names = list(rally.names)
        nf = len(normals)
        Q = np.zeros((nf, *shape, len(names)))
        ok = np.zeros((nf, *shape), bool)
        tried = np.zeros((nf, *shape), bool)
        kin, table, gate = rally.kin, rally.table, rally.gate

        def pos(i, j, k):
            return origin + STEP * np.array([i, j, k])

        def solve(f, cell, seed, tol=None):
            tol = tol or {}
            p = pos(*cell)
            r = kin.solve(table.to_base(p), table.dir_to_base(normals[f]), seed, iters=120, rounds=1, **tol)
            q = r[1]
            if not r[0] or max(abs(q[n] - seed[n]) for n in names) > FAMILY_RAD:
                return None
            if position_violations(kin.profile, q) or not gate.pose(q, FAST_MARGIN).ok:
                return None
            return q

        # start: the cell nearest the ready blade, the face nearest the ready face, seeded at ready
        p_ready = table.to_table(kin.fk(ready)[0])
        c0 = tuple(int(v) for v in np.clip(np.round((p_ready - origin) / STEP), 0, np.array(shape) - 1))
        from roplay.rally.rally_play import READY_FACE

        f0 = int(np.argmax(normals @ READY_FACE))
        queue = deque([(f0, c0, dict(ready))])
        tried[(f0, *c0)] = True
        while queue:
            f, cell, seed = queue.popleft()
            q = solve(f, cell, seed)
            if q is None:
                continue
            ok[(f, *cell)] = True
            Q[(f, *cell)] = [q[n] for n in names]
            # neighbours: the 6 cells next to it (same face) and the adjacent faces (same cell)
            nbrs = []
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                c = tuple(int(a + b) for a, b in zip(cell, d))
                if all(0 <= c[x] < shape[x] for x in range(3)):
                    nbrs.append((f, c))
            pi, yi = divmod(f, len(YAWS))
            for dp, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= pi + dp < len(PITCHES) and 0 <= yi + dy < len(YAWS):
                    nbrs.append(((pi + dp) * len(YAWS) + yi + dy, cell))
            for nf_, nc in nbrs:
                if not tried[(nf_, *nc)]:
                    tried[(nf_, *nc)] = True
                    queue.append((nf_, nc, q))
        # loose layer: where no exact pose exists next to the exact ones, a pose within the planner's
        # stroke tolerance (backswing / follow-through only need to be about right)
        from roplay.rally.swing import STROKE_IK

        loose = np.zeros_like(ok)
        tried = ok.copy()
        queue = deque((f, tuple(c)) for f, *c in zip(*np.nonzero(ok)))
        while queue:
            f, cell = queue.popleft()
            seed = dict(zip(names, Q[(f, *cell)]))
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                c = tuple(int(a + b) for a, b in zip(cell, d))
                if not all(0 <= c[x] < shape[x] for x in range(3)) or tried[(f, *c)]:
                    continue
                tried[(f, *c)] = True
                q = solve(f, c, seed, STROKE_IK)
                if q is not None:  # one ring out from the exact poses (the queue holds exact ones only)
                    loose[(f, *c)] = True
                    Q[(f, *c)] = [q[n] for n in names]
        log(f"swing library: {int(ok.sum())} exact + {int(loose.sum())} stroke-only poses of {ok.size} "
            f"in {time.time() - t0:.0f} s")
        lib = cls(origin, shape, normals, names, Q, ok)
        lib.loose = loose
        return lib

    # --- lookup --------------------------------------------------------------------------------
    def face_index(self, n: np.ndarray) -> Optional[int]:
        i = int(np.argmax(self.normals @ np.asarray(n, float)))
        return i if float(self.normals[i] @ n) > math.cos(math.radians(3)) else None

    def lookup(self, p_table: np.ndarray, n_table: np.ndarray, partial: bool = False) -> Optional[Dict[str, float]]:
        """Trilinear over the 8 grid poses around p for face n; all 8 must exist -- or, `partial` (a
        backswing / follow-through: only about right), those that do, carrying >= half the weight."""
        f = self.face_index(n_table)
        if f is None:
            return None
        u = (np.asarray(p_table, float) - self.origin) / STEP
        if not np.isfinite(u).all():
            return None
        # 12-14: scalar arithmetic in place of itertools / np.prod per corner (the planner's screen looks up ~500
        # poses a plan; 30 -> ~8 us each); the same products in the same order, so bit-identical
        ux, uy, uz = u.tolist()
        ix, iy, iz = math.floor(ux), math.floor(uy), math.floor(uz)
        sx, sy, sz = self.shape
        if ix < 0 or iy < 0 or iz < 0 or ix + 1 >= sx or iy + 1 >= sy or iz + 1 >= sz:
            return None
        wx, wy, wz = ux - ix, uy - iy, uz - iz
        q, wsum = np.zeros(len(self.names)), 0.0
        ok, loose, Q = self.ok, self.loose, self.Q
        for dx, dy, dz in _CORNERS:
            c = (f, ix + dx, iy + dy, iz + dz)
            wd = (wx if dx else 1 - wx) * (wy if dy else 1 - wy) * (wz if dz else 1 - wz)
            if not ok[c]:
                if not partial or not loose[c]:
                    if not partial:
                        return None
                    continue
            q += wd * Q[c]
            wsum += wd
        if wsum < 0.5:
            return None
        return dict(zip(self.names, (q / wsum).tolist()))


    def lookup_many(self, P: np.ndarray, faces) -> Tuple[np.ndarray, np.ndarray]:
        """pp7: `lookup(P[i], normals[faces[i]])` (not partial) for every row at once: (poses (k, joints), found (k,)).
        The same arithmetic per row in the same order (the corner weights, the corner sum from zero, the division),
        so a found row equals lookup's pose bit for bit (tests/test_rally_plan_fast.py); a row lookup returns None
        for is not found. The planner's screen looks up ~500 poses a plan: one numpy pass in place of a Python loop."""
        P = np.asarray(P, float)
        k, nj = len(P), len(self.names)
        out, found = np.zeros((k, nj)), np.zeros(k, bool)
        if not k:
            return out, found
        fmap = getattr(self, "_face_of", None)
        if fmap is None:  # lookup's face_index(normals[f]) per library face (f itself for distinct normals)
            fmap = self._face_of = np.array([-1 if (g := self.face_index(n)) is None else g for n in self.normals])
        F = fmap[np.asarray(faces, int)]
        U = (P - self.origin) / STEP
        I = np.floor(U)
        sx, sy, sz = self.shape
        ok = (F >= 0) & np.isfinite(U).all(axis=1) & (I[:, 0] >= 0) & (I[:, 1] >= 0) & (I[:, 2] >= 0) \
            & (I[:, 0] + 1 < sx) & (I[:, 1] + 1 < sy) & (I[:, 2] + 1 < sz)
        rows = np.flatnonzero(ok)
        if not rows.size:
            return out, found
        Ii = I[rows].astype(int)
        Wt = U[rows] - I[rows]
        f = F[rows]
        q, wsum = np.zeros((rows.size, nj)), np.zeros(rows.size)
        good = np.ones(rows.size, bool)
        for dx, dy, dz in _CORNERS:
            c = (f, Ii[:, 0] + dx, Ii[:, 1] + dy, Ii[:, 2] + dz)
            wd = (Wt[:, 0] if dx else 1 - Wt[:, 0]) * (Wt[:, 1] if dy else 1 - Wt[:, 1]) * (Wt[:, 2] if dz else 1 - Wt[:, 2])
            good &= self.ok[c]
            q += wd[:, None] * self.Q[c]
            wsum += wd
        good &= wsum >= 0.5
        out[rows] = q / wsum[:, None]
        found[rows] = good
        return out, found


_CORNERS = tuple(itertools.product((0, 1), repeat=3))  # lookup's 8 grid corners, in its summation order
REFINE_ITERS = 8  # IK iterations from the library pose (it starts ~1-3 cm / a few deg off: converges in a few)
SEED_FACE_DEG = 8.0  # a library face this close to the wanted one is a good enough start


class LibrarySolver:
    """PaddleKin's `solve()` / `fk()` for the planner, from the library.

    refine (default): the library is a pre-screen and a warm start -- no entry near the pose means out of
    reach (no IK spent: online, failed solves were ~80% of the planning time); otherwise a few IK
    iterations from the library pose to the exact pose and face, pulled (in the null space) toward the
    caller's seed, i.e. the arm's pose now: the nearest arm shape, which is what made online IK's swings
    short (section 11). refine=False: the library pose as is (faces on the grid only)."""

    def __init__(self, lib: SwingLibrary, kin, table, refine: bool = True):
        self.lib, self.kin, self.table, self.refine = lib, kin, table, refine
        self.profile = kin.profile

    def fk(self, q):
        return self.kin.fk(q)

    def solve(self, pos_base, normal_base, seed=None, pos_tol: float = FK_TOL, rounds: int = 1, iters: int = 0,
              **kw):
        """pos_tol > FK_TOL (the planner's loose stroke poses): partial interpolation is fine."""
        p = self.table.to_table(pos_base)
        n = self.table.R @ np.asarray(normal_base, float)
        if self.refine:
            f = int(np.argmax(self.lib.normals @ n))
            if float(self.lib.normals[f] @ n) < math.cos(math.radians(SEED_FACE_DEG)):
                return False, dict(seed or {}), math.inf, 180.0, ["face not in the swing library"]
            q0 = self.lib.lookup(p, self.lib.normals[f], partial=True)
            if q0 is None:
                return False, dict(seed or {}), math.inf, 180.0, ["not in the swing library"]
            if pos_tol > FK_TOL:
                kw["pos_tol"] = pos_tol
            return self.kin.solve(pos_base, normal_base, q0, iters=REFINE_ITERS, rounds=2,
                                  posture=seed if seed else None, **kw)
        q = self.lib.lookup(p, n, partial=pos_tol > FK_TOL)
        if q is None:
            return False, dict(seed or {}), math.inf, 180.0, ["not in the swing library"]
        pe = float(np.linalg.norm(self.table.to_table(self.kin.fk(q)[0]) - p))
        if pe > max(pos_tol, FK_TOL):
            return False, q, pe, 0.0, [f"library pose {pe * 1e3:.0f} mm off"]
        return True, q, pe, 0.0, []
