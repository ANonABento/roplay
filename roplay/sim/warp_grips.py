"""Grip segments (roplay.sim.grip_draws) as one batch on the GPU (MuJoCo Warp).

`run_draw` plays one recorded close -> lift -> carry segment again under one contact draw, on the CPU.
`run_batch` plays many (segment, draw) pairs at once: one Warp world each, per-world contact physics
(pad friction / torsion, squeeze limit, item mass via batched model fields), the same verdict as
run_draw (held, lost_at, why, stall, shift, turn) checked on the host at the same step indices.

All segments of a batch must come from twins of the same scene (same model structure): the grip
candidates of one look, both arms, or one segment under a grid of draws. A draw's multiccd flag is a
whole-model option in MuJoCo Warp, so the pairs are split into a multiccd-on and a multiccd-off batch.

    res = run_batch([(seg, draw), ...])      # [dict like DrawResult.to_dict(), ...] in input order

Offline only. MuJoCo Warp runs float32; the CPU twin (run_draw) stays the reference.
"""
from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import warp as wp

from roplay.sim.grip_draws import (HOLD_TOL_M, LOST_SHIFT_M, LOST_UNPINCHED_S, ContactDraw, Segment, _finger_bodies,
                                   apply_draw)

# model fields set per world (each pair's draw applied to its own segment's model)
BATCHED = ("geom_friction", "pair_friction", "actuator_forcerange", "body_mass", "body_inertia", "actuator_gainprm",
           "actuator_biasprm", "dof_damping", "geom_solref", "pair_solref")


@wp.kernel
def _set_ctrl(counter: wp.array[int], stream: wp.array3d[float], segidx: wp.array[int], last: wp.array[int],
              ctrl: wp.array2d[float]):
    w, i = wp.tid()
    t = wp.min(counter[0], last[w])
    ctrl[w, i] = stream[t, segidx[w], i]


@wp.kernel
def _inc(counter: wp.array[int]):
    counter[0] = counter[0] + 1


def _mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


class _World:
    """One pair's verdict state (the locals of grip_draws.run_draw)."""

    def __init__(self, seg: Segment, draw: ContactDraw, m: mujoco.MjModel):
        self.seg, self.draw = seg, draw
        self.item = m.body(seg.item).id
        self.fingers = _finger_bodies(m, seg.side)
        self.hand = m.body(f"gripper_{seg.side}_base_link").id
        self.qa = int(m.jnt_qposadr[m.joint(seg.driver).id])
        self.lift = int(seg.marks["lift"])
        self.carry = int(seg.marks.get("carry", len(seg.ctrl)))
        self.end = len(seg.ctrl)
        self.ref_p = self.ref_R = None
        self.stall = self.squeeze = None
        self.lost_at: Optional[str] = None
        self.why = ""
        self.shift = self.turn = 0.0
        self.unpinched = 0
        self.done = False
        self.end_width: Optional[float] = None

    def width(self, qpos) -> float:
        return self.seg.width_of_cmd.width_for_command(float(qpos[self.qa]))

    def holding(self, qpos, pinched: bool, pinch: bool = True) -> bool:
        s = self.seg
        target = s.width_of_cmd.width_for_command(s.grasp_cmd) if s.grasp_cmd is not None else 0.0
        return self.width(qpos) > target + HOLD_TOL_M and (not pinch or pinched)

    def in_hand(self, xpos, xquat):
        p, R = xpos[self.hand], _mat(xquat[self.hand])
        return R.T @ (xpos[self.item] - p), R.T @ _mat(xquat[self.item])

    def _shift_turn(self, xpos, xquat):
        p, R = self.in_hand(xpos, xquat)
        self.shift = float(np.linalg.norm(p - self.ref_p))
        self.turn = float(np.degrees(np.arccos(np.clip((np.trace(self.ref_R.T @ R) - 1) / 2, -1, 1))))


def run_batch(pairs: Sequence[Tuple[Segment, ContactDraw]], nconmax: int = 32, njmax: int = 160,
              noslip_iterations: Optional[int] = None, graph: bool = True, timing: Optional[Dict] = None,
              deterministic: int = 3) -> List[Dict]:
    """Every (segment, draw) at once; results in input order (dicts like DrawResult.to_dict(), plus wall_s
    = the batch's wall time). timing: filled with {"setup_s", "run_s", "checks", "steps"} per sub-batch.
    nconmax / njmax: per world (a grasp needs ~15 contacts / ~90 rows). deterministic: MuJoCo Warp's
    DeterminismType bits; default CONTACTS | CONSTRAINT (stable contact and constraint order): without it
    identical worlds in one batch can end differently on a marginal grip (contact order comes from atomics
    and the noslip pass is order-dependent). Not ATOMICS: it costs ~330 MB of GPU memory per world."""
    out: List[Optional[Dict]] = [None] * len(pairs)
    for mc in (True, False):
        idx = [i for i, (_, d) in enumerate(pairs) if bool(d.multiccd) == mc]
        if not idx:
            continue
        res = _run_group([pairs[i] for i in idx], nconmax, njmax, noslip_iterations, graph, timing, deterministic)
        for i, r in zip(idx, res):
            out[i] = r
    return out  # type: ignore[return-value]


def _run_group(pairs, nconmax, njmax, noslip_iterations, graph, timing, deterministic=True) -> List[Dict]:
    import mujoco_warp as mjw

    t_setup = time.perf_counter()
    n = len(pairs)
    # one scratch model per segment: each pair's draw applied to it, its batched fields copied out
    scratch: Dict[int, mujoco.MjModel] = {}
    segs: List[Segment] = []
    fields = {f: np.empty((n,) + getattr(pairs[0][0].model, f).shape, np.float32) for f in BATCHED}
    prio = None
    for i, (seg, dr) in enumerate(pairs):
        m = scratch.get(id(seg))
        if m is None:
            m = scratch[id(seg)] = copy.deepcopy(seg.model)
            segs.append(seg)
        for f in BATCHED:
            getattr(m, f)[:] = getattr(seg.model, f)
        m.geom_priority[:] = seg.model.geom_priority
        apply_draw(m, seg, dr)
        for f in BATCHED:
            fields[f][i] = getattr(m, f)
        prio = m.geom_priority.copy() if prio is None else np.maximum(prio, m.geom_priority)
    base = scratch[id(pairs[0][0])]
    for f in ("nq", "nv", "nu", "nbody", "ngeom", "npair", "neq"):
        assert len({getattr(sc, f) for sc in scratch.values()}) == 1, f"segments from different scenes ({f})"
    for f in BATCHED:
        getattr(base, f)[:] = fields[f][0]
    base.geom_priority[:] = prio
    if noslip_iterations is not None:
        base.opt.noslip_iterations = noslip_iterations
    mw = mjw.put_model(base, batch_sizes={f: n for f in BATCHED})
    if deterministic:
        mw.opt.deterministic = int(deterministic)
    for f in BATCHED:
        getattr(mw, f).assign(np.ascontiguousarray(fields[f]))
    del fields
    worlds = [_World(seg, dr, seg.model) for seg, dr in pairs]
    for i, w in enumerate(worlds):
        w.wid = i
    d0 = mujoco.MjData(base)
    mujoco.mj_copyData(d0, base, pairs[0][0].start)
    dw = mjw.put_data(base, d0, nworld=n, nconmax=nconmax, njmax=njmax)
    starts = [s.start for s, _ in pairs]
    for name in ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied"):
        a = np.stack([getattr(s, name) for s in starts]).astype(np.float32)
        if a.size:
            getattr(dw, name).assign(a)
    dw.mocap_pos.assign(np.stack([s.mocap_pos for s in starts]).astype(np.float32))
    dw.mocap_quat.assign(np.stack([s.mocap_quat for s in starts]).astype(np.float32))
    dw.time.assign(np.array([s.time for s in starts], np.float32))
    # the controls: one stream per segment (T, nseg, nu), each world reads its segment's
    T = max(len(s.ctrl) for s in segs)
    stream = np.zeros((T, len(segs), base.nu), np.float32)
    for j, sg in enumerate(segs):
        stream[:len(sg.ctrl), j] = sg.ctrl
        stream[len(sg.ctrl):, j] = sg.ctrl[-1]
    stream_d = wp.array(stream, dtype=float)
    del stream
    col = {id(sg): j for j, sg in enumerate(segs)}
    segidx = wp.array(np.array([col[id(s)] for s, _ in pairs], np.int32), dtype=int)
    last = wp.array(np.array([len(s.ctrl) - 1 for s, _ in pairs], np.int32), dtype=int)
    counter = wp.zeros(1, dtype=int)

    def chunk(k):
        for _ in range(k):
            wp.launch(_set_ctrl, (n, base.nu), inputs=[counter, stream_d, segidx, last, dw.ctrl])
            mjw.step(mw, dw)
            wp.launch(_inc, 1, inputs=[counter])

    # compile everything once on a throwaway copy of the data (graph capture can't load modules)
    dtmp = mjw.put_data(base, d0, nworld=n, nconmax=nconmax, njmax=njmax)
    mjw.step(mw, dtmp)
    wp.launch(_set_ctrl, (n, base.nu), inputs=[counter, stream_d, segidx, last, dtmp.ctrl])
    wp.launch(_inc, 1, inputs=[counter])
    ids = wp.array(np.arange(dw.naconmax, dtype=np.int32), dtype=int)
    force = wp.zeros(dw.naconmax, dtype=wp.spatial_vector)
    mjw.contact_force(mw, dtmp, ids, False, force)
    wp.synchronize()
    del dtmp
    counter.zero_()
    graphs: Dict[int, object] = {}
    checks = sorted({w.lift for w in worlds} | set(range(50, T + 1, 50)) | {w.end for w in worlds})
    t_run = time.perf_counter()
    s = 0
    nacon_max = nefc_max = ncon_world_max = 0
    t_checks = 0.0
    for c in checks:
        k = c - s
        if k > 0:
            if graph:
                g = graphs.get(k)
                if g is None:
                    with wp.ScopedCapture() as cap:
                        chunk(k)
                    g = graphs[k] = cap.graph
                wp.capture_launch(g)
            else:
                chunk(k)
            s = c
        wp.synchronize()
        tc = time.perf_counter()
        _check(s, worlds, mw, dw, ids, force)
        t_checks += time.perf_counter() - tc
        nacon_max = max(nacon_max, int(dw.nacon.numpy()[0]))
        nefc_max = max(nefc_max, int(dw.nefc.numpy().max()))
        cw = dw.contact.worldid.numpy()[:int(dw.nacon.numpy()[0])]
        ncon_world_max = max(ncon_world_max, int(np.bincount(cw).max()) if len(cw) else 0)
        if all(w.done for w in worlds):
            break
    wp.synchronize()
    t_end = time.perf_counter()
    if timing is not None:
        timing.setdefault("groups", []).append({"n": n, "setup_s": t_run - t_setup, "run_s": t_end - t_run, "checks_s": t_checks, "steps": s,
                                                "ms_per_step": (t_end - t_run - t_checks) / max(1, s) * 1e3,
                                                "checks": len(checks), "graphs": len(graphs), "nacon_max": nacon_max,
                                                "naconmax": dw.naconmax, "nefc_world_max": nefc_max, "njmax": njmax,
                                                "ncon_world_max": ncon_world_max, "nconmax": nconmax})
    res = []
    for w in worlds:
        res.append({"draw": w.draw.short(), "held": w.lost_at is None, "lost_at": w.lost_at, "why": w.why,
                    "stall_m": w.stall, "end_width_m": w.end_width, "shift_mm": round(w.shift * 1e3, 1),
                    "turn_deg": round(w.turn, 1), "squeeze_n": None if w.squeeze is None else round(w.squeeze, 1),
                    "wall_s": round(t_end - t_setup, 2)})
    return res


def _check(s: int, worlds: List[_World], mw, dw, ids, force) -> None:
    """The checks run_draw makes after `s` steps, for every world that has one at s."""
    import mujoco_warp as mjw

    need = [w for w in worlds if not w.done and (s == w.lift or s == w.end or (s % 50 == 0 and s > w.lift and s <= w.end))]
    if not need:
        return
    qpos, xpos, xquat = dw.qpos.numpy(), dw.xpos.numpy(), dw.xquat.numpy()
    nacon = int(dw.nacon.numpy()[0])
    cg = dw.contact.geom.numpy()[:nacon]
    cw = dw.contact.worldid.numpy()[:nacon]
    m_geom_body = None
    f6 = None
    for w in need:
        wid = w.wid
        if m_geom_body is None:
            m_geom_body = w.seg.model.geom_bodyid
        mine = cw == wid
        b = m_geom_body[cg[mine]]  # (k, 2) bodies
        sides = set()
        for b1, b2 in b:
            other = b2 if b1 == w.item else b1 if b2 == w.item else None
            if other is not None and other in w.fingers:
                sides.add(w.fingers[other])
        pinched = sides == {"inner", "outer"}
        q = qpos[wid]
        # periodic check (after step k = s - 1, k < end)
        if s % 50 == 0 and s > w.lift and s <= w.end and w.ref_p is not None:
            w._shift_turn(xpos[wid], xquat[wid])
            w.unpinched = 0 if pinched else w.unpinched + 1
            w.why = ("moved" if w.shift > LOST_SHIFT_M else "reading" if not w.holding(q, pinched, pinch=False) else
                     "unpinched" if w.unpinched * 0.1 >= LOST_UNPINCHED_S - 1e-9 else "")
            if w.why:
                w.lost_at = "lift" if s - 1 < w.carry else "carry"
                w.done, w.end_width = True, w.width(q)
                continue
        if s == w.lift:
            w.stall = w.width(q)
            if f6 is None:
                mjw.contact_force(mw, dw, ids, False, force)
                f6 = force.numpy()
            per = {"inner": 0.0, "outer": 0.0}
            for j in np.nonzero(mine)[0]:
                b1, b2 = m_geom_body[cg[j]]
                other = b2 if b1 == w.item else b1 if b2 == w.item else None
                if other is not None and other in w.fingers:
                    per[w.fingers[other]] += abs(float(f6[j][0]))
            w.squeeze = 0.5 * (per["inner"] + per["outer"]) if per["inner"] and per["outer"] else None
            w.ref_p, w.ref_R = w.in_hand(xpos[wid], xquat[wid])
            if not w.holding(q, pinched):
                w.lost_at = "close"
                w.why = "reading" if not w.holding(q, pinched, pinch=False) else "unpinched"
                w.done, w.end_width = True, w.width(q)
                continue
        if s == w.end:
            if w.ref_p is not None and not w.holding(q, pinched):
                w.lost_at = "carry" if w.end > w.carry else "lift"
                w.why = "reading" if not w.holding(q, pinched, pinch=False) else "unpinched"
            if w.ref_p is not None and w.lost_at is None:
                w._shift_turn(xpos[wid], xquat[wid])
            w.done, w.end_width = True, w.width(q)
