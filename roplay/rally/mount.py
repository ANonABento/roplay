"""The paddle mount (run 6): a rigid printed adapter between the OmniPicker's fingers and the paddle, so the
blade can sit at an angle to the gripper's approach axis -- and the honest model of what that adds (twin only).

Frames. Tool (the gripper's `right_tool_tcp`): z = approach (out of the fingers), y = the axis the fingers close
along (the pads' normal), x = the third. Today the handle lies along z through the TCP and the face normal is x
(geometry.py). The mount is three numbers (`RallyConfig.paddle_mount_deg = (tilt, twist)`, `paddle_mount_offset_m`):

    tilt    deg  about the tool's y (the pads' normal): the face is no longer perpendicular to the approach axis.
                 Negative: the face normal leans out along the approach axis and the handle leans away from the
                 face (the blade "laid back" over the hand, as a person's extended wrist); -90 = the face looks
                 straight along the approach axis. Positive: the normal leans back toward the wrist.
    twist   deg  about the (tilted) handle: the face turns about the handle
    offset  m    the bend sits this far beyond the TCP along the approach axis (past the fingertips)

Blade centre = TCP + offset * z_tool + paddle_out_m * handle_dir (offset 0, tilt 0 = today's geometry exactly).

The part (`parts`): today the fingers close on the paddle's own handle. A tilted mount is a printed adapter:
a **grip block** with the handle's cross-section (`paddle_handle_box_m`; run 8: the real handle, 26 x 25 mm), through the fingers along z
from 57.5 mm behind the TCP to 10 mm past the bend; a **neck / socket** along the tilted handle from the bend to
the blade's edge (the paddle's handle cut to that length and bonded / bolted in a 3 mm-walled socket). Untilted
with no offset the part list is today's blade + handle boxes, unchanged.

The honest model (`paddle_model="body"`, an option: the default "site" is today's massless site, not in the
self-body check):
* every part's box is in `geometry.paddle_corners` -> the rally gate (table / net), the twin's logged
  clearances, the arm-dynamics reach (person-rule margin);
* the parts are collision geoms on the gripper in the paddle IK's model -> the IK's collision limits and
  `min_gap` (the robot's torso / head / other arm: the self-body check every IK solution, glide leg and
  `swing.check_plan` sample already passes), plus the paddle against the playing arm's own upper links
  (`PaddleKin.paddle_arm_gap`, which the IK's own-arm-excluded pairs never see);
* the paddle + adapter mass / inertia on the twin robot's gripper body (gravity, the controller's load,
  the motor torque the arm log reports).

Masses (assumed, stated in the report): blade head with two rubbers 150 g (a racket is ~170-190 g with its
handle); the handle wood 0.45 g/cm^3; the printed adapter PETG 1.27 g/cm^3 at 60% effective fill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

BLADE_HEAD_KG = 0.150
HANDLE_DENSITY = 450.0  # kg/m^3 (wood)
ADAPTER_DENSITY = 1270.0 * 0.6  # PETG, 60% effective fill (walls + infill)
WALL_M = 0.003  # socket wall
GRIP_BACK_M = 0.0575  # grip block behind the TCP (today's handle reaches this far back)
BEND_PAST_M = 0.010  # grip block past the bend (the elbow's material)


@dataclass
class Part:
    name: str
    centre: np.ndarray  # in the blade frame (x across, y toward the tip, z = face normal), m
    R: np.ndarray  # part axes in the blade frame (columns)
    size: Tuple[float, float, float]  # full box sizes along the part's axes, m
    mass: float  # kg


SLEEVE_WALL_M = 0.002  # run 7 sleeve: PETG shell round the handle (the untilted sleeve)
SLEEVE_PAD_M = 0.0015  # TPU 95A face on each pad side
SLEEVE_Z_M = (-GRIP_BACK_M, 0.020)  # along the approach axis: from the handle's back end to 20 mm past the TCP
TPU_DENSITY = 1210.0
INHAND_SLEEVE_M = 0.060  # run 7: the clamp-on sleeve's length along the handle (in-hand geometry)
# run 8 (12-08, the user): the real paddle's straight handle, 26 mm wide (in the blade's plane) x 97.5 mm (95-100) x
# 25 mm thick. The robot profile's rally block still says 30 x 100 x 24 (a config file, not changed here): the twin takes
# the measured one with RallyTwin(mount={"handle_box": MEASURED_HANDLE_M}) (rally_eval / natural_ready --handle measured)
MEASURED_HANDLE_M = (0.026, 0.0975, 0.025)
TUBE_WALL_M, TUBE_M = 0.002, 0.050  # run 8: the plain TPU tube as printed 12-08 (2 mm wall, 50 mm long, round the handle)


def grip_of(cfg) -> str:
    """Run 7: how the fingers hold the paddle ("handle" today, "in_hand", "sleeve"; run 8: "tube")."""
    return getattr(cfg, "paddle_grip", "handle") or "handle"


def mount_of(cfg) -> Tuple[float, float, float]:
    tilt, twist = (float(a) for a in cfg.paddle_mount_deg)
    return tilt, twist, float(getattr(cfg, "paddle_mount_offset_m", 0.0) or 0.0)


def is_default(cfg) -> bool:
    """Today's mount and model (no adapter, massless site): every code path must stay as it was."""
    tilt, twist, off = mount_of(cfg)
    return tilt == 0.0 and twist == 0.0 and off == 0.0 and getattr(cfg, "paddle_model", "site") == "site" \
        and grip_of(cfg) == "handle"


def in_hand_geometry(cfg) -> bool:
    """Run 7: the paddle's own handle at the mount's angle between the fingers (no bend): the "in_hand" grip, or a
    "sleeve" with a tilt / twist and no offset (a clamp-on sleeve round the handle at that angle, flat pad faces)."""
    tilt, twist, off = mount_of(cfg)
    g = grip_of(cfg)
    return g in ("in_hand", "tube") or (g == "sleeve" and off == 0.0 and (tilt != 0.0 or twist != 0.0))


def adapter_needed(cfg) -> bool:
    """A printed adapter between the fingers and the paddle (run 6's grip block + neck). Run 7's in-hand geometry
    holds the paddle's own handle at the angle instead (no adapter; the offset must be 0)."""
    tilt, _, off = mount_of(cfg)
    return (tilt != 0.0 or off != 0.0) and not in_hand_geometry(cfg)


def reposed(cfg) -> bool:
    """The paddle sits at an angle to the gripper (an adapter, or run 7's in-hand tilt / twist): the zone poses come
    from the ready pose's arm family (rally_eval, natural_render)."""
    tilt, twist, off = mount_of(cfg)
    return adapter_needed(cfg) or (in_hand_geometry(cfg) and (tilt != 0.0 or twist != 0.0))


def mount_rotation(tilt_deg: float, twist_deg: float) -> np.ndarray:
    """The paddle's tool axes in the gripper's tool frame (paddle.PaddleKin's `mount`)."""
    tilt, twist = math.radians(tilt_deg), math.radians(twist_deg)
    ct, st, cw, sw = math.cos(tilt), math.sin(tilt), math.cos(twist), math.sin(twist)
    return np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]) @ np.array([[cw, -sw, 0], [sw, cw, 0], [0, 0, 1]])


def tool_in_blade(cfg) -> Tuple[np.ndarray, np.ndarray]:
    """(R, tcp): the gripper's tool axes (columns) and the TCP, in the blade frame (blade centre = origin)."""
    tilt, twist, off = mount_of(cfg)
    M = mount_rotation(tilt, twist)  # mounted tool axes in gripper-tool coordinates
    P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)  # mounted-tool coords -> blade coords (x<-y, y<-z, z<-x)
    R = P @ M.T  # gripper-tool axes in blade coords
    bend = np.array([0.0, -cfg.paddle_out_m, 0.0])
    tcp = bend - off * R[:, 2]
    return R, tcp


def parts(cfg) -> List[Part]:
    """The rigid paddle (+ adapter) as boxes in the blade frame. Untilted, no offset: today's blade + handle."""
    bx, by, bz = cfg.paddle_blade_box_m
    hx, hy, hz = cfg.paddle_handle_box_m
    I3 = np.eye(3)
    out = [Part("blade", np.zeros(3), I3, (bx, by, bz), BLADE_HEAD_KG)]
    grip = grip_of(cfg)
    if grip in ("in_hand", "tube") and mount_of(cfg)[2] != 0.0:  # (a sleeve with an offset is run 6's adapter with TPU faces)
        raise ValueError(f"paddle_grip {grip} holds the paddle's own handle: the bend offset must be 0")
    if not adapter_needed(cfg):
        out.append(Part("handle", np.array([0.0, -(by + hy) / 2, 0.0]), I3, (hx, hy, hz), HANDLE_DENSITY * hx * hy * hz))
        if grip == "tube":  # run 8: the plain TPU tube round the handle where the fingers hold it (as printed 12-08)
            _, tcp = tool_in_blade(cfg)
            w = TUBE_WALL_M
            sx, sz = hx + 2 * w, hz + 2 * w
            out.append(Part("tube", np.array([0.0, tcp[1], 0.0]), I3, (sx, TUBE_M, sz), TPU_DENSITY * (sx * sz - hx * hz) * TUBE_M))
        elif grip == "sleeve" and in_hand_geometry(cfg):  # run 7: a clamp-on sleeve round the handle where the fingers
            # hold it at the angle: outer pad faces normal to the gripper's y (flat to the pads whatever the twist),
            # 60 mm along the handle centred on the TCP's crossing; the bore takes the handle as it sits
            R_tool, tcp = tool_in_blade(cfg)
            ty = R_tool[:, 1]  # the pads' normal in blade coords
            h = np.array([0.0, 1.0, 0.0])
            ty = ty - (ty @ h) * h
            ty /= np.linalg.norm(ty)
            third = np.cross(h, ty)
            ext = lambda d: abs(d @ np.array([1.0, 0, 0])) * hx + abs(d @ np.array([0, 0, 1.0])) * hz  # noqa: E731
            sy = ext(ty) + 2 * (SLEEVE_WALL_M + SLEEVE_PAD_M)
            st = ext(third) + 2 * SLEEVE_WALL_M
            ls = INHAND_SLEEVE_M
            c = np.array([0.0, tcp[1], 0.0])  # on the handle's axis where it passes the TCP
            vol = (sy - 2 * SLEEVE_PAD_M) * st * ls - hx * hz * ls
            m_s = ADAPTER_DENSITY * vol + TPU_DENSITY * 2 * SLEEVE_PAD_M * st * ls
            out.append(Part("sleeve", c, np.column_stack([ty, h, third]), (sy, ls, st), m_s))
        elif grip == "sleeve":  # run 7: a printed sleeve on the handle's grip section (PETG shell + TPU pad faces)
            R_tool, tcp = tool_in_blade(cfg)
            z0, z1 = SLEEVE_Z_M
            ls = z1 - z0
            sx, sz = hx + 2 * (SLEEVE_WALL_M + SLEEVE_PAD_M), hz + 2 * SLEEVE_WALL_M
            shell = ((hx + 2 * SLEEVE_WALL_M) * sz - hx * hz) * ls
            c = tcp + R_tool[:, 2] * (z0 + z1) / 2
            Rg = np.column_stack([R_tool[:, 1], R_tool[:, 2], R_tool[:, 0]])
            out.append(Part("sleeve", c, Rg, (sx, ls, sz), ADAPTER_DENSITY * shell + TPU_DENSITY * 2 * SLEEVE_PAD_M * hz * ls))
        return out
    R_tool, tcp = tool_in_blade(cfg)
    _, _, off = mount_of(cfg)
    # neck / socket: the cut handle in its socket, from the blade's edge to the bend (+ the elbow's material)
    y0, y1 = -by / 2, -cfg.paddle_out_m - BEND_PAST_M
    ln = y0 - y1
    sx, sz = hx + 2 * WALL_M, hz + 2 * WALL_M
    m_neck = HANDLE_DENSITY * hx * hz * (ln - BEND_PAST_M) + ADAPTER_DENSITY * (sx * sz - hx * hz) * ln
    out.append(Part("neck", np.array([0.0, (y0 + y1) / 2, 0.0]), I3, (sx, ln, sz), m_neck))
    # grip block: through the fingers along the approach axis, today's handle cross-section (the grip closes the same)
    z0, z1 = -GRIP_BACK_M, off + BEND_PAST_M
    lg = z1 - z0
    c = tcp + R_tool[:, 2] * (z0 + z1) / 2
    Rg = np.column_stack([R_tool[:, 1], R_tool[:, 2], R_tool[:, 0]])  # (across = tool y, along = tool z, thick = tool x)
    m_grip = ADAPTER_DENSITY * hx * hz * lg
    if grip == "sleeve":  # run 7: the grip block's two pad faces are TPU (same 30 mm outside: the fingers close the same)
        m_grip += (TPU_DENSITY - ADAPTER_DENSITY) * 2 * SLEEVE_PAD_M * hz * (SLEEVE_Z_M[1] - SLEEVE_Z_M[0])
    out.append(Part("grip", c, Rg, (hx, lg, hz), m_grip))
    return out


_CORNER_CACHE: dict = {}


def _mount_key(cfg) -> tuple:
    """Every config field `parts` reads (the corner table is a function of these alone)."""
    return (tuple(cfg.paddle_blade_box_m), tuple(cfg.paddle_handle_box_m), tuple(cfg.paddle_mount_deg),
            float(getattr(cfg, "paddle_mount_offset_m", 0.0) or 0.0), grip_of(cfg), float(cfg.paddle_out_m))


def local_corners(cfg) -> np.ndarray:
    """(8 x parts, 3): every part's box corners in the blade frame, in `corners`' order; cached per mount (12-14:
    `parts` rebuilt per call was ~60 % of the gate's time -- the planner checks ~4,000 poses a plan)."""
    import itertools

    key = _mount_key(cfg)
    L = _CORNER_CACHE.get(key)
    if L is None:
        rows = [p.centre + p.R @ (np.array([a, b, c]) * np.array(p.size))
                for p in parts(cfg) for a, b, c in itertools.product((-0.5, 0.5), repeat=3)]
        L = _CORNER_CACHE[key] = np.array(rows)
        L.setflags(write=False)
    return L


def corners(pos: np.ndarray, R_blade: np.ndarray, cfg) -> np.ndarray:
    """Every part's 8 box corners, same frame as pos / R_blade (pos + R_blade (centre + R_part (corner * size)))."""
    return np.asarray(pos, float) + local_corners(cfg) @ np.asarray(R_blade, float).T


def inertia_about(cfg, origin_blade: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """(mass, centre of mass, 3x3 inertia about `origin_blade`) of all parts, blade frame."""
    M = 0.0
    S = np.zeros(3)
    I = np.zeros((3, 3))
    for p in parts(cfg):
        a, b, c = p.size
        Ic = p.mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
        Ic = p.R @ Ic @ p.R.T
        r = p.centre - origin_blade
        I += Ic + p.mass * (r @ r * np.eye(3) - np.outer(r, r))
        M += p.mass
        S += p.mass * p.centre
    return M, S / M, I


def summary(cfg) -> dict:
    """Mass, centre of mass and inertia about the TCP in the gripper's tool frame, and the lever to the blade."""
    R_tool, tcp = tool_in_blade(cfg)
    M, com, I = inertia_about(cfg, tcp)
    T = R_tool.T  # blade -> tool coords
    adapter = sum(p.mass for p in parts(cfg) if p.name in ("neck", "grip", "sleeve", "tube"))
    tilt, twist, off = mount_of(cfg)
    return {"tilt_deg": tilt, "twist_deg": twist, "offset_m": off, "grip": grip_of(cfg), "mass_kg": round(M, 4),
            "adapter_kg": round(adapter, 4), "com_tool_m": np.round(T @ (com - tcp), 4).tolist(),
            "inertia_tcp_tool_kgm2": np.round(T @ I @ T.T, 6).tolist(),
            "blade_centre_tool_m": np.round(T @ (-tcp), 4).tolist(),
            "face_normal_tool": np.round(T @ np.array([0.0, 0.0, 1.0]), 4).tolist(),
            "face_vs_approach_deg": round(math.degrees(math.acos(float(np.clip(T[2] @ np.array([0, 0, 1.0]), -1, 1)))), 1)}


# --- the twin --------------------------------------------------------------------------------------
def add_geoms(spec, body: str, site_pos: np.ndarray, site_R: np.ndarray, cfg, prefix: str = "paddle_") -> List[str]:
    """The parts as collision boxes on `body` of a MjSpec (the paddle IK's model), given the paddle site's pose in
    that body (site_R columns: face normal, across, toward the tip -- PaddleKin's site)."""
    import mujoco

    B = np.column_stack([site_R[:, 1], site_R[:, 2], site_R[:, 0]])  # blade axes in the body
    names = []
    for p in parts(cfg):
        A = B @ p.R
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, A.flatten())
        g = spec.body(body).add_geom(name=prefix + p.name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                     size=np.array(p.size) / 2, pos=site_pos + B @ p.centre, quat=q)
        g.contype, g.conaffinity, g.mass = 1, 1, 0.0
        g.rgba = np.array([0.7, 0.1, 0.1, 0.4])
        names.append(prefix + p.name)
    return names


def add_payload(m, body: str, tcp_pos_body: np.ndarray, tcp_R_body: np.ndarray, cfg) -> dict:
    """Put the paddle + adapter's mass and inertia on `body` of a compiled model (the twin robot's gripper), at the
    rigid pose the mount gives; recompute the model's constants. Returns what was added."""
    import mujoco

    R_tool, tcp = tool_in_blade(cfg)
    M, com_b, I_b = inertia_about(cfg, np.zeros(3))
    # blade frame -> body frame: x_body = tcp_pos + tcp_R @ (R_tool^T (x_blade - tcp))
    A = tcp_R_body @ R_tool.T
    com = tcp_pos_body + A @ (com_b - tcp)
    I_com = I_b - M * (com_b @ com_b * np.eye(3) - np.outer(com_b, com_b))  # about the payload's com, blade axes
    I_com = A @ I_com @ A.T
    bid = m.body(body).id
    m0, c0 = float(m.body_mass[bid]), m.body_ipos[bid].copy()
    Rq = np.zeros(9)
    mujoco.mju_quat2Mat(Rq, m.body_iquat[bid])
    Rq = Rq.reshape(3, 3)
    I0 = Rq @ np.diag(m.body_inertia[bid]) @ Rq.T
    Mt = m0 + M
    ct = (m0 * c0 + M * com) / Mt

    def shift(I, mass, c):
        r = c - ct
        return I + mass * (r @ r * np.eye(3) - np.outer(r, r))

    It = shift(I0, m0, c0) + shift(I_com, M, com)
    w, V = np.linalg.eigh(It)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.flatten())
    m.body_mass[bid], m.body_ipos[bid], m.body_iquat[bid], m.body_inertia[bid] = Mt, ct, q, w
    mujoco.mj_setConst(m, mujoco.MjData(m))  # scratch data: the robot's own state is left alone
    return {"body": body, "added_kg": round(M, 4), "com_body_m": np.round(com, 4).tolist()}


def pose_reach(rally, q) -> float:
    """The farthest paddle corner (blade + adapter) from the gate's shoulder point at joints q (m)."""
    from roplay.rally.geometry import paddle_corners

    pos, R = rally.kin.fk(q)
    cs = paddle_corners(rally.table.to_table(pos), rally.table.rot_to_table(R), rally.cfg)
    return float(np.linalg.norm(cs - np.asarray(rally.gate.shoulder_table, float), axis=1).max())


def zones_from_ready(rally, q_r, reach_limit=None) -> dict:
    """Run 6 (twin): a tilted mount's zone poses re-solved in the ready pose's arm family (the tuck's family can't
    hold the face there, and a route between the two families passes the table). Same zone points, the same IK and
    gate checks; a zone whose re-solve fails keeps its old pose.

    `reach_limit` (m, opt-in with rally_eval --reach-margin): a zone pose whose paddle reaches past it has its zone
    point pulled toward the shoulder's side in 2 cm steps (up to 20 cm) until the pose is inside -- the longer mount
    otherwise holds the paddle past the person rule's radius at the widest zone between points. Returns the shifts
    (m) per zone."""
    from roplay.rally.routine import FACE

    shifts = {}
    sy = float(rally.gate.shoulder_table[1])
    for z, pz in list(rally.zones.items()):
        pz = np.asarray(pz, float)
        step = 0.02 * np.sign(sy - pz[1]) if abs(sy - pz[1]) > 1e-9 else 0.0
        for k in range(11 if reach_limit is not None else 1):
            p = pz + np.array([0.0, k * step, 0.0])
            ok, qz, *_ = rally.kin.solve(rally.table.to_base(p), rally.table.dir_to_base(FACE), q_r, rounds=3)
            if not (ok and rally.gate.pose(qz).ok):
                q_old = rally._q_zone.get(z)
                if k == 0 and (reach_limit is None or (q_old is not None and pose_reach(rally, q_old) <= reach_limit)):
                    break  # the re-solve failed: the zone keeps its old pose (inside the limit)
                continue
            if reach_limit is not None and pose_reach(rally, qz) > reach_limit:
                continue
            rally._q_zone[z] = qz
            if k:
                rally.zones[z] = p
                shifts[z] = round(k * abs(step), 3)
            break
    return shifts


def install_route_fallback(rally) -> None:
    """Run 6 (twin, rigid paddle models only): a glide route refused toward a zone retries (1) toward the target
    pose's own blade point, then (2) via the rally's ready pose or another zone's pose (two routes). Without it a
    longer / tilted paddle that stopped where no leg toward the zone clears the table refused every later point
    (abort loops of 100+ in the sweep). Every leg is still `Rally.leg` (the gate, ROUTE_CLEAR_M from the table's
    body, the self-body gap); counts go to `rally.route_stats`."""
    r = rally
    route0 = r.route

    def note(k):
        st = r.__dict__.setdefault("route_stats", {})
        st[k] = st.get(k, 0) + 1

    def route(q_t, zone):
        legs, bad = route0(q_t, zone)
        if legs is not None or zone not in getattr(r, "zones", (zone,)):  # pp-robotpath3: no such zone: a refusal, no detour
            return legs, bad
        pos, _ = r.kin.fk(q_t)
        legs2, _ = r._route(r._q_cmd(), q_t, r.table.to_table(pos), f"the {zone} zone (ready blade point)")
        note("retried at the ready blade point: " + ("ok" if legs2 is not None else "refused"))
        if legs2 is not None:
            return legs2, None
        q0 = r._q_cmd()
        vias = [getattr(r, "_q_rally_ready", None)] + list(getattr(r, "_q_zone", {}).values())
        for qv in vias:
            if qv is None or max(abs(qv[j] - q_t[j]) for j in q_t) < 1e-6:
                continue
            pv, _ = r.kin.fk(qv)
            la, _ = r._route(q0, qv, r.table.to_table(pv), "a via pose")
            if la is None:
                continue
            lb, _ = r._route(qv, q_t, r.table.to_table(pos), f"the {zone} zone (from a via pose)")
            if lb is None:
                continue
            note("via a ready / zone pose: ok")
            return la + lb, None
        note("via a ready / zone pose: refused")
        return legs, bad

    r.route = route


# --- the ready pose follows the mount (12-13) ----------------------------------------------------------------------
# A ready pose is a joint vector picked for one paddle mount. Under another (grip B's quarter turn about the handle)
# the same joints hold the face 90 deg away, and the swing library's flood fill -- which starts at the face nearest
# READY_FACE -- solves nothing (swing_lib "library empty"). The pose must follow the mount: the same blade point and
# face, re-solved for today's paddle.
READY_FACE_TOL_DEG = 30.0  # = scripts/analysis/natural_ready.py LIB_FACE_DEG: the faces a library can start from


def face_table(rally, q) -> Tuple[np.ndarray, np.ndarray]:
    """(blade centre, face normal) in the table frame at joints q, for the rally's current paddle."""
    pos, R = rally.kin.fk(q)
    return rally.table.to_table(pos), rally.table.rot_to_table(R)[:, 2]


def face_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def ready_follows_mount(rally, q, blade=None, face=None, tol_deg: float = READY_FACE_TOL_DEG):
    """The ready pose `q` for the rally's current paddle mount. `blade` / `face` (table frame): what the pose was
    picked to hold (a ready file's blade_table / face_table); default: q's own blade point and READY_FACE.

    Returns (q', note). q' = q when its face under today's mount is within tol_deg of `face`; else q re-solved to
    the same blade point and face (seeded at q, then at the middle zone pose: the default ready pose's seed),
    cleared by the position rules and the rally gate; None when no seed solves (the caller falls back to the
    default ready pose, `rally_play.ready_pose`)."""
    from roplay.rally.rally_play import READY_FACE
    from roplay.rally.swing import FAST_MARGIN
    from roplay.robot.safety import position_violations

    p_now, n_now = face_table(rally, q)
    want_p = p_now if blade is None else np.asarray(blade, float)
    want_n = READY_FACE if face is None else np.asarray(face, float) / np.linalg.norm(face)
    off = face_angle_deg(n_now, want_n)
    if off <= tol_deg:
        return q, None
    for name, seed in (("its own joints", q), ("the middle zone pose", rally.zone_q("middle"))):
        if seed is None:  # pp-robotpath3: no middle zone here
            continue
        ok, qs, pe, ae, *_ = rally.kin.solve(rally.table.to_base(want_p), rally.table.dir_to_base(want_n), seed, rounds=3)
        if ok and not position_violations(rally.kin.profile, qs) and rally.gate.pose(qs, FAST_MARGIN).ok:
            return qs, (f"ready pose re-solved for this mount: its face was {off:.0f} deg off (> {tol_deg:.0f}); "
                        f"same blade point and face, seeded at {name} (pos err {pe * 1000:.1f} mm, face err {ae:.1f} deg)")
    return None, f"ready pose face {off:.0f} deg off for this mount and no re-solve cleared the gate"
