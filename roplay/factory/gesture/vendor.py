"""The robot maker's own gestures: AgiBot's G2 factory joint trajectories, read onto our joints, and the motion envelope
they show. Format, layouts, method and licence: configs/gestures/vendor_gestures.yaml (each with its source).

A vendor file is already in the robot's joints: nothing is retargeted. `read` maps its columns to our joint names (the
row token names the column blocks; a block is a profile group or arm, or the vendor's dexterous-hand slots, dropped),
`range_problems` checks every row against what the guard refuses (roplay.robot.safety.position_violations), and the
gesture route takes it in as a source kind (`SOURCE_KIND`, roplay.factory.gesture.stages): played at its own recorded
timing, re-timed down only where our caps are lower, and the manifest says by how much.

`envelope` measures what the vendor's gestures ask of the robot, per joint and per part (arm, torso, head): the robust
peak speed and acceleration of each file (config `envelope`), the largest over files. The profile's
`gesture_envelope` is its result (configs/robots/agibot_g2_omnipicker.yaml), and `hand_speeds` the link-point and
hand speeds the same files reach on the twin (what the operator-mode link limit has to allow for them).

    python -m roplay.factory.gesture.vendor envelope [--json out.json]   # the envelope of every local file
    python -m roplay.factory.gesture.vendor hands                        # their link-point / hand speeds (twin FK)
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.embodiment.profile import ENVELOPE_ARM as ARM, ENVELOPE_PARTS  # (arm, torso, head)

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "gestures" / "vendor_gestures.yaml"
SOURCE_KIND = "vendor_joints"  # the gesture route's evidence source kind of a vendor file
NON_TRAJECTORY = (".json", ".pbtxt", ".xml")  # the guangtie folder's other files (configs, not trajectories)


def load_config(path: Path | str = CONFIG) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def local_dir(cfg: Optional[Mapping[str, Any]] = None) -> Path:
    return Path((cfg or load_config())["local_dir"]).expanduser()


@dataclass
class VendorTrajectory:
    """One vendor file on our joints: Q (rows, joints) rad at `dt`, the columns `names`."""
    name: str
    file: str
    robot_type: str
    dt: float
    token: int
    names: List[str]
    Q: np.ndarray
    dropped: List[str] = field(default_factory=list)  # the blocks read and left out
    sha256: str = ""

    @property
    def fps(self) -> float:
        return 1.0 / self.dt

    @property
    def duration_s(self) -> float:
        return (len(self.Q) - 1) * self.dt

    def moving(self, tol: float) -> List[str]:
        """The joints whose range over the file is more than `tol` rad."""
        return [n for k, n in enumerate(self.names) if float(np.ptp(self.Q[:, k])) > tol]

    def provenance(self, cfg: Mapping[str, Any]) -> Dict[str, Any]:
        return {"file": self.file, "thor": f"{cfg['thor_dir']}/{self.name}", "sha256": self.sha256,
                "robot_type": self.robot_type, "dt_s": self.dt, "rows": int(len(self.Q)), "token": self.token,
                "dropped_blocks": list(self.dropped), "licence": cfg["licence"],
                "speed_scale": float(cfg["vendor_speed_scale"])}


def _block_joints(spec: Mapping[str, Any], profile) -> Optional[List[str]]:
    """A block's joints on our robot (None: a dropped block)."""
    if "group" in spec:
        return list(profile.groups[spec["group"]])
    if "arm" in spec:
        return list(profile.arms[spec["arm"]].joints)
    return None


def _block_width(spec: Mapping[str, Any], profile) -> int:
    js = _block_joints(spec, profile)
    return len(js) if js is not None else int(spec["drop"])


def read(path: Path | str, profile, cfg: Optional[Mapping[str, Any]] = None) -> VendorTrajectory:
    """A vendor file on our joints (module doc). ValueError for anything the config does not describe: another robot
    type, a dt that is not the robot's servo period, an unknown token, a row of another width or token."""
    cfg = cfg or load_config()
    p = Path(path).expanduser()
    raw = p.read_bytes()
    lines = [ln.split() for ln in raw.decode("ascii").splitlines() if ln.strip()]
    if len(lines) < 3 or len(lines[0]) != 2:
        raise ValueError(f"{p.name}: no '<robot type> <dt>' header and rows")
    robot_type, dt = lines[0][0], float(lines[0][1])
    if robot_type not in cfg["robot_types"]:
        raise ValueError(f"{p.name}: robot type {robot_type!r} is not ours ({', '.join(cfg['robot_types'])})")
    servo_dt = 1.0 / float(profile.control.joint_servo_rate_hz)
    if abs(dt - servo_dt) > float(cfg["dt_tol_s"]):
        raise ValueError(f"{p.name}: dt {dt!r} is not the robot's servo period {servo_dt:g} s")
    tokens = {int(t) for t, *_ in lines[1:]}
    if len(tokens) != 1:
        raise ValueError(f"{p.name}: rows carry different tokens {sorted(tokens)}")
    token = tokens.pop()
    layout = cfg["tokens"].get(token)
    if layout is None:
        raise ValueError(f"{p.name}: unknown row token {token} (known: {', '.join(map(str, cfg['tokens']))})")
    width = sum(_block_width(cfg["blocks"][b], profile) for b in layout)
    if bad := sorted({len(r) - 1 for r in lines[1:]} - {width}):
        raise ValueError(f"{p.name}: token {token} rows carry {width} columns, some carry {bad}")
    A = np.array([[float(x) for x in r[1:]] for r in lines[1:]], float)
    names: List[str] = []
    cols: List[int] = []
    dropped: List[str] = []
    c = 0
    for b in layout:
        spec = cfg["blocks"][b]
        js = _block_joints(spec, profile)
        w = _block_width(spec, profile)
        if js is None:
            dropped.append(b)
        else:
            names += js
            cols += list(range(c, c + w))
        c += w
    return VendorTrajectory(p.name, str(p), robot_type, dt, token, names, A[:, cols], dropped,
                            hashlib.sha256(raw).hexdigest())


def resolve(path: str, cfg: Optional[Mapping[str, Any]] = None) -> Path:
    """A source's file: a path, or a bare name in the local copy (config local_dir)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() or p.parent != Path(".") else local_dir(cfg) / p


def describe(spec: Mapping[str, Any], cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """What identifies a vendor source for the factory's re-run check: its file's path, size and time."""
    from roplay.factory.gesture.track import file_stamp

    return {"kind": SOURCE_KIND, "file": file_stamp(resolve(str(spec["path"]), cfg))}


def skill_name(file_name: str) -> str:
    """The library name of a vendor file: "vendor_" + its name in snake case (waveOneHand -> vendor_wave_one_hand)."""
    import re

    snake = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", file_name).lower()
    return "vendor_" + re.sub(r"[^a-z0-9_]", "_", snake)


def files(cfg: Optional[Mapping[str, Any]] = None) -> List[Path]:
    """Every trajectory file in the local copy (the folder's configs left out)."""
    d = local_dir(cfg)
    return sorted(f for f in d.iterdir() if f.is_file() and f.suffix not in NON_TRAJECTORY) if d.is_dir() else []


def range_problems(traj: VendorTrajectory, profile, joints: Optional[Sequence[str]] = None) -> List[str]:
    """What the guard would refuse in the file (roplay.robot.safety.position_violations) on its `joints` (default all
    of its columns), first row per problem kind, with the row."""
    from roplay.robot.safety import position_violations

    keep = [k for k, n in enumerate(traj.names) if joints is None or n in joints]
    seen: Dict[str, str] = {}
    for i, row in enumerate(traj.Q):
        for v in position_violations(profile, {traj.names[k]: float(row[k]) for k in keep}):
            seen.setdefault(v.split("=")[0].split(" ")[0], f"row {i} ({i * traj.dt:.2f} s): {v}")
    return list(seen.values())


def part_of(joint: str, profile) -> Optional[str]:
    """The envelope part (roplay.embodiment.profile.ENVELOPE_PARTS: arm, torso, head) of a joint (None: none)."""
    return profile.envelope_part(joint)


def gesture_parts(names: Iterable[str], profile) -> List[str]:
    """The gesture route's parts (roplay.factory.gesture.stages.PARTS: torso, head, l_arm, r_arm) these joints
    belong to, in the order first met."""
    side = {j: f"{k[0]}_arm" for k, a in profile.arms.items() for j in a.joints}  # (arms "left" / "right")
    out = []
    for j in names:
        p = side.get(j) or (part_of(j, profile) if part_of(j, profile) != ARM else None)
        if p and p not in out:
            out.append(p)
    return out


# --- the envelope ---------------------------------------------------------------------------------------------------
def kinematics(q: np.ndarray, dt: float, smooth: int) -> Tuple[np.ndarray, np.ndarray]:
    """(speed, acceleration) of positions q (rows, ...) at dt, by the config's method: a centred moving average over
    `smooth` rows, central differences, the first and last `smooth` rows left out."""
    from scipy.ndimage import uniform_filter1d

    q = np.asarray(q, float)
    qs = uniform_filter1d(q, size=max(1, int(smooth)), axis=0, mode="nearest") if smooth > 1 else q
    v = np.gradient(qs, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    k = int(smooth)
    if len(q) > 2 * k + 2:
        v, a = v[k:-k], a[k:-k]
    return v, a


def robust_peaks(traj: VendorTrajectory, cfg: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    """Per moving joint: the robust peak (config percentile) and the plain maximum of |v| and |a|."""
    e = cfg["envelope"]
    v, a = kinematics(traj.Q, traj.dt, int(e["smooth_ticks"]))
    pct = float(e["percentile"])
    out = {}
    for k, n in enumerate(traj.names):
        if n in traj.moving(float(cfg["moving_rad"])):
            out[n] = {"vel": float(np.percentile(np.abs(v[:, k]), pct)), "acc": float(np.percentile(np.abs(a[:, k]), pct)),
                      "vel_max": float(np.abs(v[:, k]).max()), "acc_max": float(np.abs(a[:, k]).max())}
    return out


def envelope(trajs: Sequence[VendorTrajectory], profile, cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The envelope over these files (module doc): per joint and per part the largest robust peak of speed and of
    acceleration, the file and joint it came from, and the spread over files (the 95th percentile of the per-file
    robust peaks: how far the typical gesture is from the top one)."""
    cfg = cfg or load_config()
    rows: List[Tuple[str, str, Dict[str, float]]] = []
    for t in trajs:
        for j, pk in robust_peaks(t, cfg).items():
            rows.append((t.name, j, pk))

    def summary(sel: List[Tuple[str, str, Dict[str, float]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n": len(sel)}
        for key, unit in (("vel", "rad_s"), ("acc", "rad_s2")):
            top = max(sel, key=lambda r: r[2][key])
            vals = np.array([r[2][key] for r in sel])
            out.update({f"{key}_{unit}": round(float(top[2][key]), 3), f"{key}_from": f"{top[0]} {top[1]}",
                        f"{key}_p95_files_{unit}": round(float(np.percentile(vals, 95)), 3),
                        f"{key}_max_{unit}": round(float(max(r[2][f'{key}_max'] for r in sel)), 3)})
        return out

    joints = {j: summary([r for r in rows if r[1] == j]) for j in dict.fromkeys(r[1] for r in rows)}
    parts = {p: summary(sel) for p in ENVELOPE_PARTS if (sel := [r for r in rows if part_of(r[1], profile) == p])}
    return {"files": [t.name for t in trajs], "method": dict(cfg["envelope"]), "parts": parts, "joints": joints}


def hand_speeds(trajs: Sequence[VendorTrajectory], cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Per file, on the twin's kinematics at the file's own timing: the top link-point speed (m/s, the quantity the
    link limit checks: roplay.robot.speed_cap.LinkSpeed over the file's moving joints) and each hand's speed (the
    tool's tcp site), robust peak (config percentile, after the envelope's smoothing) and plain maximum."""
    import mujoco

    from roplay.factory.gesture import worlds as W
    from roplay.robot.speed_cap import LinkSpeed

    cfg = cfg or load_config()
    e = cfg["envelope"]
    twin = W.build(W.RETARGET_WORLD, W.REFERENCE)
    m = twin.m
    d = mujoco.MjData(m)
    ls = LinkSpeed(m)
    tcps = {s: m.site(f"{s}_tool_tcp").id for s in ("left", "right")}
    out: Dict[str, Dict[str, Any]] = {}
    for t in trajs:
        moving = t.moving(float(cfg["moving_rad"]))
        if not moving:
            continue
        cols = [t.names.index(j) for j in moving]
        Q = t.Q[:, cols]
        d.qpos[:] = twin.d.qpos
        for k, j in enumerate(t.names):  # (the file's still joints where the file holds them)
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = t.Q[0, k]
        base = np.array(d.qpos)
        adr = np.array([m.jnt_qposadr[m.joint(j).id] for j in moving])
        P = {s: [] for s in tcps}
        for row in Q:
            d.qpos[adr] = row
            mujoco.mj_kinematics(m, d)
            for s, i in tcps.items():
                P[s].append(d.site_xpos[i].copy())
        link = np.asarray(ls.path_steps(moving, Q, base), float) / t.dt
        pct = float(e["percentile"])
        row: Dict[str, Any] = {"link_m_s": round(float(np.percentile(link, pct)), 3), "link_max_m_s": round(float(link.max()), 3)}
        for s, pts in P.items():
            v, _ = kinematics(np.array(pts), t.dt, int(e["smooth_ticks"]))
            sp = np.linalg.norm(v, axis=1)
            row[f"{s}_hand_m_s"] = round(float(np.percentile(sp, pct)), 3)
            row[f"{s}_hand_max_m_s"] = round(float(sp.max()), 3)
        out[t.name] = row
    return out


def model_limits(cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """{joint: {part, file, position [lo, hi], vel_rad_s, accel_rad_s2, control_delay_s}} from the local copy of the
    maker's motion-control model files (config `model`). {} when the copy is not there."""
    cfg = cfg or load_config()
    mc = cfg["model"]
    d = Path(mc["local_dir"]).expanduser()
    out: Dict[str, Dict[str, Any]] = {}
    for part, names in mc["files"].items():
        for f in names:
            p = d / f
            if not p.is_file():
                continue
            for chain in yaml.safe_load(p.read_text()).get("joints") or []:
                for j in chain:
                    out[str(j["name"])] = {"part": part, "file": f"{mc['thor_dir']}/{f}",
                                           "position": [float(x) for x in j["position"]],
                                           "vel_rad_s": float(j["velocity"]), "accel_rad_s2": float(j["acceleration"]),
                                           "control_delay_s": float(j.get("control_delay", 0.0))}
    return out


def read_all(profile, cfg: Optional[Mapping[str, Any]] = None) -> Tuple[List[VendorTrajectory], Dict[str, str]]:
    """(every local file that reads, {file: why} for those that do not)."""
    cfg = cfg or load_config()
    got, bad = [], {}
    for f in files(cfg):
        try:
            got.append(read(f, profile, cfg))
        except ValueError as e:
            bad[f.name] = str(e)
    return got, bad


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("envelope", "hands", "ranges"))
    ap.add_argument("--json", default=None, help="write the result here too")
    a = ap.parse_args(argv)
    P = load_profile(PROFILE)
    cfg = load_config()
    trajs, bad = read_all(P, cfg)
    if a.what == "envelope":
        res: Any = {**envelope(trajs, P, cfg), "unread": bad}
    elif a.what == "hands":
        res = hand_speeds(trajs, cfg)
    else:
        res = {t.name: range_problems(t, P) for t in trajs}
    text = json.dumps(res, indent=1)
    print(text)
    if a.json:
        Path(a.json).expanduser().write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
