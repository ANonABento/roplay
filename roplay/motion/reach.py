"""Reach maps: where each gripper reaches comfortably, and pointing which way.

Built offline from the robot model + embodiment profile alone (no robot-specific numbers in here),
so another robot gets its own map from its own URDF/profile.

How it's built:
- sample many random safe arm poses (inside the profile's safe ranges and |a| + |b| rules),
  run forward kinematics, drop poses where the arm comes within a few cm of the robot's own torso
  / base, and score each pose for comfort (0..1, higher = better):
    * margin  -- how far every joint (and wrist rule) is from its safe limit,
    * manip   -- how freely the hand can still move in every direction (not stretched out / folded
                 into a singularity),
    * elbow   -- the elbow hangs below the shoulder (natural), not up in the air,
    * effort  -- how much the shoulder/elbow motors must hold against gravity;
- then a second pass nudges the best poses a little to fill gaps and find comfier variants;
- every pose lands in a 3-D cell (where the TCP is) x an approach-direction bin (where the
  gripper points); each (cell, direction) keeps its best score and that pose (= a good IK seed).

The map lives in the **torso frame**: origin at the arm mount, axes = base_link's axes when the
torso stands upright (x forward, z up). The arms sit on the torso, so one map works for every
torso lean: put the target into the torso frame of a candidate lean (`torso_frame()`) and look it
up. Two things are only checked at the upright reference torso -- contact with the lower torso
/ base, and gravity direction for the elbow and effort terms -- so the IK (with collisions, at
the real lean) always has the final word.

    rm = ReachMap.load(profile, "right")           # builds + caches on first use (~1-2 min)
    T = torso_frame(model, profile, torso_q)       # torso frame in base_link for a lean
    rm.score_base(T, target_pos, approach)         # 0 = can't, 1 = comfy; approach optional
    rm.seed_base(T, target_pos, approach)          # arm joints to start the IK from
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "reach"
VERSION = 2  # bump when the sampling / scoring changes so old caches rebuild

CELL = 0.05  # m
N_DIRS = 48  # approach-direction bins over the sphere (~30 deg apart)
SAMPLES = 1_500_000  # uniform pass
REFINE = 750_000  # nudge pass
NUDGE = 0.12  # rad, std of the nudge
SELF_GAP = 0.02  # m: closer than this to own torso/base counts as touching

# comfort = margin_soft * (W_MANIP*manip + W_ELBOW*elbow + W_EFFORT*effort)
MARGIN_COMFY = 0.3  # rad from every safe limit = full marks on margin
W_MANIP, W_ELBOW, W_EFFORT = 0.35, 0.40, 0.25


def fib_sphere(n: int) -> np.ndarray:
    """n roughly evenly spread unit vectors."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = math.pi * (1 + 5**0.5) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def reference_torso(profile: EmbodimentProfile) -> Dict[str, float]:
    """Upright torso and head: every body/head joint at 0, clamped into its safe range."""
    out = {}
    for g in ("body", "head"):
        for j in profile.groups.get(g, []):
            lo, hi = profile.safe_range(j)
            out[j] = min(max(0.0, lo), hi)
    return out


def _mount_body(model: mujoco.MjModel, profile: EmbodimentProfile) -> int:
    """The body both arms hang from (parent of each arm's first joint body)."""
    parents = {int(model.body_parentid[model.jnt_bodyid[model.joint(profile.arms[a].joints[0]).id]])
               for a in profile.arms}
    if len(parents) != 1:
        raise ValueError(f"arms hang from different bodies: {parents}")
    return parents.pop()


def _set(model, data, q: Mapping[str, float]):
    for n, v in q.items():
        data.qpos[model.jnt_qposadr[model.joint(n).id]] = v


def _pose(data, body: int) -> Tuple[np.ndarray, np.ndarray]:
    return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()


def torso_frame(model: mujoco.MjModel, profile: EmbodimentProfile,
                torso_q: Optional[Mapping[str, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(t, R) of the torso frame in base_link for a torso pose (default: upright reference).
    R's columns are the torso frame's x/y/z axes in base_link."""
    d = mujoco.MjData(model)
    mount = _mount_body(model, profile)
    base = model.body(profile.base_frame).id
    ref = reference_torso(profile)
    _set(model, d, ref)
    mujoco.mj_kinematics(model, d)
    _, R_ref = _pose(d, mount)
    _, Rb = _pose(d, base)
    offset = R_ref.T @ Rb  # mount -> torso-frame axes (== base axes when upright)
    _set(model, d, {**ref, **(torso_q or {})})
    mujoco.mj_kinematics(model, d)
    tm, Rm = _pose(d, mount)
    tb, Rb = _pose(d, base)
    return Rb.T @ (tm - tb), Rb.T @ Rm @ offset


@dataclass
class ReachMap:
    arm: str
    origin: np.ndarray  # (3,) torso-frame position of cell (0, 0, 0)'s centre
    cell: float
    dirs: np.ndarray  # (D, 3) approach-direction bin centres, torso frame
    score: np.ndarray  # (nx, ny, nz, D) float32, -1 = never reached
    q_index: np.ndarray  # (nx, ny, nz, D) int32 into q, -1 = none
    q: np.ndarray  # (K, n_joints) float32: best pose per filled bin
    joints: Tuple[str, ...]

    # --- lookup ---------------------------------------------------------------
    def _cell(self, p) -> Optional[Tuple[int, int, int]]:
        i = np.round((np.asarray(p, float) - self.origin) / self.cell).astype(int)
        if np.any(i < 0) or np.any(i >= self.score.shape[:3]):
            return None
        return tuple(int(v) for v in i)

    def _bins(self, approach, cone_deg: float) -> np.ndarray:
        if approach is None:
            return np.arange(len(self.dirs))
        a = np.asarray(approach, float)
        a = a / np.linalg.norm(a)
        cos = self.dirs @ a
        near = np.flatnonzero(cos >= math.cos(math.radians(cone_deg)))
        return near if len(near) else np.array([int(np.argmax(cos))])

    def best(self, p, approach=None, cone_deg: float = 25.0) -> Tuple[float, Optional[int]]:
        """(score, bin) at torso-frame point p, best over directions within the cone."""
        c = self._cell(p)
        if c is None:
            return 0.0, None
        bins = self._bins(approach, cone_deg)
        s = self.score[c][bins]
        k = int(np.argmax(s))
        return (max(0.0, float(s[k])), int(bins[k])) if s[k] >= 0 else (0.0, None)

    def score_at(self, p, approach=None, cone_deg: float = 25.0) -> float:
        return self.best(p, approach, cone_deg)[0]

    def seed_at(self, p, approach=None, cone_deg: float = 25.0) -> Optional[Dict[str, float]]:
        """The stored pose for the best bin -- a good place to start the IK."""
        c = self._cell(p)
        s, b = self.best(p, approach, cone_deg)
        if b is None:
            return None
        k = int(self.q_index[c][b])
        return {j: float(v) for j, v in zip(self.joints, self.q[k], strict=True)}

    # base_link versions: T = torso_frame(...) for the torso pose being considered
    @staticmethod
    def _to_torso(T, p, approach):
        t, R = T
        pt = R.T @ (np.asarray(p, float) - t)
        at = None if approach is None else R.T @ np.asarray(approach, float)
        return pt, at

    def score_base(self, T, p, approach=None, cone_deg: float = 25.0) -> float:
        return self.score_at(*self._to_torso(T, p, approach), cone_deg=cone_deg)

    def seed_base(self, T, p, approach=None, cone_deg: float = 25.0) -> Optional[Dict[str, float]]:
        return self.seed_at(*self._to_torso(T, p, approach), cone_deg=cone_deg)

    def best_approach_base(self, T, p, cone_deg: float = 25.0) -> Tuple[float, Optional[np.ndarray]]:
        """Comfiest approach direction at p (base_link), with its score."""
        pt, _ = self._to_torso(T, p, None)
        s, b = self.best(pt, None, cone_deg)
        return (s, None) if b is None else (s, T[1] @ self.dirs[b])

    # --- save / load -----------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, arm=self.arm, origin=self.origin, cell=self.cell, dirs=self.dirs,
                            score=self.score.astype(np.float16), q_index=self.q_index, q=self.q,
                            joints=np.array(self.joints))

    @classmethod
    def read(cls, path: Path) -> "ReachMap":
        z = np.load(path)
        return cls(arm=str(z["arm"]), origin=z["origin"], cell=float(z["cell"]), dirs=z["dirs"],
                   score=z["score"].astype(np.float32), q_index=z["q_index"], q=z["q"],
                   joints=tuple(str(j) for j in z["joints"]))

    @classmethod
    def load(cls, profile: EmbodimentProfile, arm: str, model: Optional[mujoco.MjModel] = None,
             cache_dir: Path = CACHE_DIR, **build_kw) -> "ReachMap":
        """Cached map for this robot model + profile + arm; builds it if missing or stale."""
        if model is None:
            from roplay.sim.g2_model import load_model

            model = load_model().compile()
        path = cache_dir / f"{profile.embodiment_id}_{arm}_{_fingerprint(model, profile, build_kw)}.npz"
        if path.exists():
            return cls.read(path)
        # one builder at a time (parallel bench workers): the others wait and read its file; written
        # to a temporary name and moved into place, so nobody reads half a map
        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                return cls.read(path)
            rm = build(profile, model, arm, **build_kw)
            tmp = path.with_name(path.stem + ".tmp.npz")
            rm.save(tmp)
            tmp.replace(path)
        return rm


def _fingerprint(model, profile, build_kw) -> str:
    """Cache key: the map is rebuilt whenever anything it was built from changes -- this file's code
    (not just VERSION: a forgotten bump left two machines on different maps, same commit), the twin
    model's own source hash (g2_model.source_hash: its code, the profile, the robot yaml, the MuJoCo
    version), the profile, the model's geometry rounded to 0.1 um (the same model compiled on two
    machines differs in the last float bits; that mustn't make two caches) and the build arguments."""
    import json

    h = hashlib.sha1()
    h.update(f"v{VERSION}".encode())
    h.update(Path(__file__).read_bytes())
    h.update(mujoco.__version__.encode())
    # (12-11) only the profile fields a map is built from, not the whole profile / robot yaml: before, any edit
    # (a head speed, a comment) made every machine rebuild both maps on its next rehearsal -- ~4 min on the Thor,
    # 30 stale versions there; the 12-11 274 s "slow rehearsal" was this, not the solver
    h.update(json.dumps(_profile_part(profile), sort_keys=True, default=str).encode())
    for a in (model.body_pos, model.body_quat, model.jnt_range, model.jnt_axis, model.jnt_pos, model.geom_size,
              model.geom_pos, model.geom_quat, model.geom_type, model.geom_contype, model.geom_conaffinity,
              model.geom_bodyid, model.body_parentid, model.mesh_vert, model.site_pos, model.site_quat):
        h.update(np.ascontiguousarray(np.round(np.asarray(a, float), 7) + 0.0).tobytes())
    h.update(repr(sorted(build_kw.items())).encode())
    return h.hexdigest()[:12]


def _profile_part(profile: EmbodimentProfile) -> Dict:
    """What a reach map reads from the profile (reference_torso, _Sampler, _collision_copy, torso_frame): the id,
    the arms, the body / head groups, the base frame, every joint's safe range those use, the sum-abs rules."""
    joints = sorted({j for a in profile.arms.values() for j in a.joints}
                    | {j for g in ("body", "head") for j in profile.groups.get(g, [])})
    return {"id": profile.embodiment_id, "base": profile.base_frame,
            "arms": {k: v.model_dump() for k, v in sorted(profile.arms.items())},
            "groups": {g: list(profile.groups.get(g, [])) for g in ("body", "head")},
            "ranges": {j: list(profile.safe_range(j)) for j in joints},
            "sum_abs_max": [r.model_dump() for r in profile.safety_rules.sum_abs_max]}


# --- building --------------------------------------------------------------------
class _Sampler:
    """FK + self-contact + comfort terms for one arm, torso held at the upright reference."""

    def __init__(self, profile: EmbodimentProfile, model: mujoco.MjModel, arm: str):
        self.profile, self.arm = profile, arm
        spec = profile.arms[arm]
        self.joints = tuple(spec.joints)
        m = _collision_copy(model, profile, arm)
        self.m, self.d = m, mujoco.MjData(m)
        _set(m, self.d, reference_torso(profile))
        for other in profile.arms:  # other arm out of the way: the IK checks it at run time
            if other != arm:
                _set(m, self.d, {j: 0.0 for j in profile.arms[other].joints})
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
        self.dof = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.joints])
        self.site = m.site(f"{spec.end_effector}_tcp").id
        mid = self.joints[len(self.joints) // 2]
        self.elbow = int(m.jnt_bodyid[m.joint(mid).id])
        self.shoulder = int(m.jnt_bodyid[m.joint(self.joints[0]).id])
        self.mount = _mount_body(m, profile)
        mujoco.mj_kinematics(m, self.d)
        tm, Rm = _pose(self.d, self.mount)
        Rb = self.d.xmat[m.body(profile.base_frame).id].reshape(3, 3)
        self.R, self.t = Rb.copy(), tm  # torso frame at the reference = base axes at the mount
        self.lo = np.array([profile.safe_range(j)[0] for j in self.joints]) + 1e-3
        self.hi = np.array([profile.safe_range(j)[1] for j in self.joints]) - 1e-3
        self.rules = [([self.joints.index(j) for j in r.joints], r.max - 1e-3)
                      for r in profile.safety_rules.sum_abs_max if all(j in self.joints for j in r.joints)]
        self.J = np.zeros((3, m.nv))
        self.bias = np.zeros(m.nv)
        self.d.qvel[:] = 0

    def legal(self, Q: np.ndarray) -> np.ndarray:
        ok = np.all((Q >= self.lo) & (Q <= self.hi), axis=1)
        for idx, mx in self.rules:
            ok &= np.abs(Q[:, idx]).sum(axis=1) <= mx
        return ok

    def margin(self, Q: np.ndarray) -> np.ndarray:
        m = np.minimum(Q - self.lo, self.hi - Q).min(axis=1)
        for idx, mx in self.rules:
            m = np.minimum(m, mx - np.abs(Q[:, idx]).sum(axis=1))
        return m

    def run(self, Q: np.ndarray):
        """For each row: TCP pos (torso frame), approach dir, manip, elbow-low, effort, touching."""
        m, d = self.m, self.d
        n = len(Q)
        pos, app = np.zeros((n, 3)), np.zeros((n, 3))
        manip, elbow, effort = np.zeros(n), np.zeros(n), np.zeros(n)
        touch = np.zeros(n, bool)
        RT, t = self.R.T, self.t
        for i in range(n):
            d.qpos[self.qadr] = Q[i]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_collision(m, d)
            touch[i] = d.ncon > 0
            pos[i] = RT @ (d.site_xpos[self.site] - t)
            app[i] = RT @ d.site_xmat[self.site].reshape(3, 3)[:, 2]
            mujoco.mj_jacSite(m, d, self.J, None, self.site)
            Ja = self.J[:, self.dof]
            manip[i] = math.sqrt(max(0.0, np.linalg.det(Ja @ Ja.T)))
            sh, el = RT @ (d.xpos[self.shoulder] - t), RT @ (d.xpos[self.elbow] - t)
            L = np.linalg.norm(el - sh) + 1e-9
            elbow[i] = (sh[2] - el[2]) / L  # +1 straight down .. -1 straight up
            mujoco.mj_rne(m, d, 0, self.bias)  # qvel = 0, no acc: gravity torques
            effort[i] = np.abs(self.bias[self.dof]).sum()
        return pos, app, manip, elbow, effort, touch


def _collision_copy(model, profile, arm) -> mujoco.MjModel:
    """Own arm (past the shoulder) + gripper vs torso / base / wheels; nothing else collides."""
    import copy

    m = copy.deepcopy(model)
    s = "r" if arm == "right" else "l"
    name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    first = m.body(m.jnt_bodyid[m.joint(profile.arms[arm].joints[0]).id]).name
    second = m.body(m.jnt_bodyid[m.joint(profile.arms[arm].joints[1]).id]).name
    coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    m.geom_contype[:], m.geom_conaffinity[:] = 0, 0
    other_arms = tuple(f"arm_{o}_" for o in ("l", "r") if o != s) + tuple(f"gripper_{o}_" for o in ("l", "r") if o != s)
    for g in np.flatnonzero(coll):
        n = name(g)
        if n.startswith((f"arm_{s}_", f"gripper_{s}_")):
            if n not in (first, second):
                m.geom_contype[g], m.geom_conaffinity[g] = 1, 0
                m.geom_margin[g] = SELF_GAP
        elif not n.startswith(other_arms + ("head_",)):
            m.geom_contype[g], m.geom_conaffinity[g] = 0, 1
    # the broadphase also reads per-body copies of these flags (set at compile time): refresh them
    m.body_contype[:], m.body_conaffinity[:] = 0, 0
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        m.body_contype[b] |= m.geom_contype[g]
        m.body_conaffinity[b] |= m.geom_conaffinity[g]
    return m


def build(profile: EmbodimentProfile, model: mujoco.MjModel, arm: str, samples: int = SAMPLES,
          refine: int = REFINE, cell: float = CELL, n_dirs: int = N_DIRS, seed: int = 0,
          chunk: int = 50_000, log=print) -> ReachMap:
    rng = np.random.default_rng(seed)
    S = _Sampler(profile, model, arm)
    dirs = fib_sphere(n_dirs)
    # collected rows
    P, A, Qs, F = [], [], [], []  # pos, approach, q, raw features (margin, manip, elbow, effort)

    def take(Q):
        Q = Q[S.legal(Q)]
        if not len(Q):
            return
        pos, app, manip, elbow, effort, touch = S.run(Q)
        keep = ~touch
        P.append(pos[keep])
        A.append(app[keep])
        Qs.append(Q[keep].astype(np.float32))
        F.append(np.stack([S.margin(Q[keep]), manip[keep], elbow[keep], effort[keep]], axis=1))

    done = 0
    while done < samples:
        k = min(chunk, samples - done)
        take(rng.uniform(S.lo, S.hi, size=(k, len(S.joints))))
        done += k
        if log:
            log(f"  {arm}: uniform {done}/{samples}")

    def score_and_bin():
        pos, app, Q, f = (np.concatenate(x) for x in (P, A, Qs, F))
        manip_ref = np.percentile(f[:, 1], 95)
        effort_ref = np.percentile(f[:, 3], 99)
        margin_s = np.sqrt(np.clip(f[:, 0] / MARGIN_COMFY, 0, 1))
        manip_s = np.clip(f[:, 1] / manip_ref, 0, 1)
        elbow_s = np.clip(0.5 + 0.5 * f[:, 2], 0, 1)
        effort_s = 1 - np.clip(f[:, 3] / effort_ref, 0, 1)
        sc = margin_s * (W_MANIP * manip_s + W_ELBOW * elbow_s + W_EFFORT * effort_s)
        origin = np.floor(pos.min(axis=0) / cell) * cell
        idx = np.round((pos - origin) / cell).astype(int)
        shape = tuple(idx.max(axis=0) + 1)
        b = np.argmax(app @ dirs.T, axis=1)
        flat = np.ravel_multi_index((idx[:, 0], idx[:, 1], idx[:, 2], b), shape + (n_dirs,))
        order = np.lexsort((-sc, flat))  # per bin, best score first
        first = order[np.r_[True, flat[order][1:] != flat[order][:-1]]]
        return pos, Q, sc, origin, shape, flat, first

    if refine:
        pos, Q, sc, origin, shape, flat, first = score_and_bin()
        # nudge from the bin winners, favouring comfy ones
        w = np.maximum(sc[first], 1e-3) ** 2
        w /= w.sum()
        done = 0
        while done < refine:
            k = min(chunk, refine - done)
            src = Q[rng.choice(first, size=k, p=w)].astype(float)
            take(src + rng.normal(0, NUDGE, size=src.shape))
            done += k
            if log:
                log(f"  {arm}: nudge {done}/{refine}")

    pos, Q, sc, origin, shape, flat, first = score_and_bin()
    score = np.full(shape + (n_dirs,), -1.0, np.float32)
    q_index = np.full(shape + (n_dirs,), -1, np.int32)
    score.reshape(-1)[flat[first]] = sc[first]
    q_index.reshape(-1)[flat[first]] = np.arange(len(first))
    if log:
        log(f"  {arm}: {sum(len(x) for x in P)} poses kept, {len(first)} (cell, direction) bins filled")
    return ReachMap(arm=arm, origin=origin, cell=cell, dirs=dirs, score=score, q_index=q_index,
                    q=Q[first], joints=S.joints)


# --- CLI -----------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    from roplay.embodiment import load_profile

    ap = argparse.ArgumentParser(description="Build / inspect the reach maps")
    ap.add_argument("--profile", default="agibot_g2_omnipicker")
    ap.add_argument("--png", type=Path, help="write top-down slices to this folder")
    ap.add_argument("--heights", default="0.76,0.90", help="table heights (m above floor) for --png")
    args = ap.parse_args(argv)
    profile = load_profile(args.profile)
    from roplay.sim.g2_model import load_model

    model = load_model().compile()
    maps = {a: ReachMap.load(profile, a, model) for a in profile.arms}
    if args.png:
        _plots(profile, model, maps, [float(h) for h in args.heights.split(",")], args.png)


def _plots(profile, model, maps, heights, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    floor_z = -d.xpos[model.body(profile.base_frame).id][2]  # base_link height above floor
    leans = [0.0, 0.25, 0.5]
    lean_joint = profile.groups["body"][2]  # waist pitch on the G2; just a plotting choice
    xs, ys = np.arange(0.2, 1.21, 0.025), np.arange(-0.8, 0.81, 0.025)
    views = {"any angle": None, "tilted 38 deg": (math.cos(0.663), 0.0, -math.sin(0.663)),
             "top-down": (0.0, 0.0, -1.0), "level": (1.0, 0.0, 0.0)}
    for h in heights:
        fig, axes = plt.subplots(len(leans), len(views), figsize=(4 * len(views), 3.6 * len(leans)),
                                 squeeze=False)
        z = h + 0.03 + floor_z  # grab point 3 cm above the table, base_link frame
        for r, lean in enumerate(leans):
            T = torso_frame(model, profile, {lean_joint: lean})
            for c, (vname, a) in enumerate(views.items()):
                img = np.zeros((len(ys), len(xs)))
                for i, y in enumerate(ys):
                    for j, x in enumerate(xs):
                        img[i, j] = max(rm.score_base(T, (x, y, z), a) for rm in maps.values())
                ax = axes[r, c]
                ax.imshow(img, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), vmin=0, vmax=1.0,
                          cmap="viridis", aspect="equal")
                ax.set_title(f"lean {lean:.2f}, {vname}", fontsize=9)
                ax.set_xlabel("forward from base (m)", fontsize=8)
                ax.plot(0, 0, "r+")
        fig.suptitle(f"Reach comfort at table height {h:.2f} m (both arms, best of the two)")
        fig.tight_layout()
        path = out / f"reach_table_{int(h * 100)}cm.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
