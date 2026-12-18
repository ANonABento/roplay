"""The person watch's per-frame work on the GPU (torch): the same answers as PersonWatch's numpy path, in fewer CPU ms.

    eng = engine()                      # None: the numpy path (no torch / no CUDA / ROPLAY_WATCH_GPU=0)
    pts = eng.find_source(watch, source, data, joints, blade_table, blade_R, stamp, joints_window)

ROPLAY_WATCH_GPU: auto (CUDA when torch sees one, else numpy) | 0 (numpy; the default, DEFAULT_MODE) | 1 (CUDA; numpy with a note if
there is none) | torch-cpu (this path on the CPU: tests and equivalence checks on a machine without CUDA).

What runs where, per frame (pp7, 12-16: the Thor's watch was ~1 core across three processes, the target <= 0.1 core
a source process and <= 5 ms an update). The GPU work is three stages on static buffers (`_Work`): A the frame -> points
and every drop but the robot, B the self filter per chunk of posed bodies, C the 5 cm cells; on CUDA each is one
captured CUDA graph (one launch instead of ~60 kernel launches; ROPLAY_WATCH_GPU_GRAPHS=0: eager), on a high-priority
stream, and the CPU waits on a blocking event (no spinning). 5090 desktop, the 12-15 replays: CPU per update 5.2 ->
0.9 ms (head depth), 3.3-3.9 -> 0.9 ms (LiDAR).
- CPU: FK (MuJoCo) for the head camera and each self-filter joint setting (tens of us each), the uploads of the frame
  (head depth: the strided image, ~29 k uint16; a LiDAR scan as it is) and of the posed bodies (one small table), and
  at the end the clump labelling over the occupied 5 cm cells only (a few hundred rows come back, not points: each
  cell with its 13 raster-later neighbours, found on the GPU; scipy's connected_components on those edges).
- GPU, float64 (the numpy path's precision, so a point on a voxel boundary falls the same side): pixels -> points ->
  base_link, the table / net / floor / paddle / radius drops, the empty-scene cells (sorted keys, searchsorted), the
  self filter, the 5 cm cell statistics (count, min / max corner, each cell's nearest point to the shoulder).

The self filter is the numpy one's own test, not an approximation: per posed body, the bounding-sphere test
(|p - c|^2 < r^2) then the body's padded 1 cm voxel set, here as a dense bool grid over the set's bounding box (51
bodies, 0.76 M cells: ~0.8 MB) instead of sorted keys (a lookup in the box is the same membership test). The sphere
pairs are found with a float32 pre-pass widened by COARSE_MARGIN_M and then re-tested exactly in float64, so no pair the
numpy path tests is missed. Joint settings: the same `configs` / `thin` / moved-bodies rules as SelfFilter.mask and
PersonWatch.residual (the union over settings is order-free).

Clumps: 26-connected 5 cm cells (the same labels as head_depth.cell_components), each kept if it has min_points and
its extent (max - min corner) reaches min_extent; its point nearest the shoulder (ties: the first point in frame
order, as numpy's argmin). Same labels, same order, same nearest point as PersonWatch.clumps.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np

from roplay.rally import head_depth as hd
from roplay.rally.ballistics import NET_H, TABLE_X, TABLE_Y
from roplay.rally.schemas import PersonPoint

ENV = "ROPLAY_WATCH_GPU"
# the float32 sphere pre-pass's widening: |p - c|^2 in float32 (points and centres rounded to float32 at |p| <= ~5 m:
# the 3 m watch radius from a shoulder ~1 m from the base) is off by <= ~1e-6 m in distance; 1 cm is 10^4 x that, so
# every pair the exact float64 test (|p - c|^2 < r^2) would pass is among the candidates
COARSE_MARGIN_M = 0.01
_BIAS = 1 << 20  # self_filter._key / scene_mask._keys field bias (21-bit fields)

_ENGINE: Dict[str, object] = {}


def _mm(a, b):
    """a (N, 3) @ b (3, M) as a broadcast multiply-sum: no cuBLAS in the process (its handle and workspace were
    ~230 MB of GPU memory per process on the 5090 desktop, three watch processes on the Thor), same sums."""
    return (a[:, :, None] * b[None]).sum(1)


def _say(msg: str) -> None:
    print(f"[watch_gpu] {msg}", file=sys.stderr, flush=True)


DEFAULT_MODE = "0"  # 12-16 robot: the GPU path read a false person in 54 % of the empty-scene frames (numpy: 0.2 %,
#                    same spot, minutes apart); off until that is found -- "auto" turns it back on


def mode() -> str:
    return os.environ.get(ENV, DEFAULT_MODE).strip().lower() or DEFAULT_MODE


def engine() -> Optional["TorchWatch"]:
    """The process's GPU watch engine, or None for the numpy path (decided once per process and mode)."""
    m = mode()
    if m in _ENGINE:
        return _ENGINE[m]  # type: ignore[return-value]
    eng = None
    if m not in ("0", "cpu", "off", "numpy"):
        try:
            import torch

            if m == "torch-cpu":
                eng = TorchWatch("cpu")
            elif torch.cuda.is_available():
                eng = TorchWatch("cuda")
            elif m in ("1", "cuda"):
                _say(f"{ENV}={m} but torch sees no CUDA: the numpy path")
        except ImportError:
            if m in ("1", "cuda", "torch-cpu"):
                _say(f"{ENV}={m} but torch is not installed: the numpy path")
    _ENGINE[m] = eng
    return eng


def disable(why: str) -> None:
    """After a GPU error: the numpy path for the rest of this process (a CUDA error poisons its context)."""
    _say(f"GPU path off for this process: {why}")
    _ENGINE[mode()] = None


class _Body:
    """The self filter's bodies as one flat dense grid on the device."""

    def __init__(self, sf, torch, dev):
        from roplay.perception.eyes.self_filter import _unkey

        lo, dims, off, cen, rad, flat = [], [], [], [], [], []
        n = 0
        for b in sf.bodies:
            ijk = _unkey(b.keys)
            l, h = ijk.min(0), ijk.max(0)
            d = h - l + 1
            g = np.zeros(d, bool)
            g[tuple((ijk - l).T)] = True
            lo.append(l)
            dims.append(d)
            off.append(n)
            n += int(g.size)
            flat.append(g.ravel())
            cen.append(b.centre)
            rad.append(b.radius)
        self.bids = np.array([b.bid for b in sf.bodies])
        self.grid = torch.from_numpy(np.concatenate(flat)).to(dev)
        self.lo = torch.from_numpy(np.array(lo, np.int64)).to(dev)
        self.dims = torch.from_numpy(np.array(dims, np.int64)).to(dev)
        self.off = torch.from_numpy(np.array(off, np.int64)).to(dev)
        self.centre = np.array(cen, float)
        self.radius = torch.from_numpy(np.array(rad, float)).to(dev)
        self.cells = n


class _Work:
    """Static device buffers for one frame shape (head depth: the strided image; a LiDAR scan: its point count rounded
    up to LIDAR_BUCKET): the frame stages read and write only these, so each stage can be one captured CUDA graph."""

    def __init__(self, torch, dev, kind: str, n: int):
        f64, b = dict(dtype=torch.float64, device=dev), dict(dtype=torch.bool, device=dev)
        self.key, self.kind, self.n = (kind, n), kind, n
        self.data = (torch.zeros(n, dtype=torch.int32, device=dev) if kind == "head_depth" else
                     torch.zeros((n, 3), **f64))
        self.fv = torch.zeros(FV_LEN, **f64)  # the frame's small numbers (FV_* slots)
        self.pb = torch.zeros((n, 3), **f64)  # base_link
        self.p = torch.zeros((n, 3), **f64)  # table frame
        self.keep = torch.zeros(n, **b)
        self.over = torch.zeros(1, **b)  # a self-filter chunk had more sphere pairs than its bound
        self.rows = torch.zeros((n, ROW_LEN), **f64)
        self.meta = torch.zeros(3, dtype=torch.int64, device=dev)  # kept points, occupied cells, pair bound hit
        self.P: Dict[int, object] = {}  # pose-table buffers by bucket


# frame vector slots: camera R (9) and t (3), depth scale, valid count, paddle mode (0 none, 1 sphere, 2 boxes),
# paddle centre (3) and R (9)
FV_R, FV_T, FV_SCALE, FV_N, FV_PMODE, FV_PPOS, FV_PR = 0, 9, 12, 13, 14, 15, 18
FV_LEN = 27
POSE_LEN = 17  # body index, R (9), xpos (3), sphere centre (3), valid
ROW_LEN = 28  # cell ijk (3), count, min (3), max (3), nearest (3), its distance, its index, 13 neighbour rows
LIDAR_BUCKET = 2048  # LiDAR point counts round up to this (a scan is ~15.5 k: few shapes, few graphs)
POSE_CHUNK = 128  # posed bodies per self-filter pass (a still arm: 51 + the fingers' settings, under it)
POSE_BUCKET = 32
# sphere pairs per point a pass may hold (the static bound of the pair list); more = that frame again without the bound
# (exact, slower; counted in `overflows`). The 12-15 recordings (all three, every frame): at most 0.72 per point (head
# depth; LiDAR 0.22), so 8 is 11x that -- room for an arm reaching into the head camera's view
PAIRS_PER_POINT = 8
_SENT = (1 << 63) - 1


class TorchWatch:
    def __init__(self, device: str):
        import torch

        self.torch, self.dev = torch, torch.device(device)
        cuda = self.dev.type == "cuda"
        # a high-priority stream: the voice model and Edge-LLM share the Thor's GPU (pp7 common rules)
        self.stream = torch.cuda.Stream(device=self.dev, priority=-1) if cuda else None
        self.graphs = cuda and os.environ.get("ROPLAY_WATCH_GPU_GRAPHS", "1") != "0"
        self._pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self._g: Dict[tuple, tuple] = {}
        self._work: Dict[tuple, _Work] = {}
        self._body: Optional[_Body] = None
        self._rays: Dict[tuple, object] = {}
        self._scene: Dict[tuple, object] = {}
        half = np.array(hd._HALF26, np.int64)
        self._nb_off = torch.from_numpy(half[:, 0] * (1 << 42) + half[:, 1] * (1 << 21) + half[:, 2]).to(self.dev)
        self._shift = torch.tensor([42, 21, 0], device=self.dev)
        self.overflows = 0

    # --- cached device tables ----------------------------------------------------------------------------------
    def body(self) -> _Body:
        if self._body is None:
            self._body = _Body(hd._robot().self_filter, self.torch, self.dev)
        return self._body

    def _rays_t(self, rd, shape, stride: int):
        from roplay.perception.camera import _ray_grid

        key = (tuple(float(x) for x in rd.intrinsics),
               tuple(float(x) for x in rd.distortion) if rd.distortion else None, tuple(shape), stride)
        if key not in self._rays:
            g = _ray_grid(key[0], key[1], *shape)[::stride, ::stride]
            self._rays[key] = self.torch.from_numpy(np.array(g, np.float64).reshape(-1, 2)).to(self.dev)
        return self._rays[key]

    def _scene_t(self, mask, source: Optional[str]):
        """This source's masked cells as a sorted device tensor, or None (no mask / no cells)."""
        if mask is None or source is None:
            return None
        k = mask.keys.get(source)
        if k is None or not len(k):
            return None
        key = (id(mask), source, id(k))
        if key not in self._scene:
            self._scene[key] = (k, self.torch.from_numpy(np.asarray(k, np.int64)).to(self.dev))  # k: keeps id alive
        return self._scene[key][1]

    def _consts(self, w):
        """(table R, table t, shoulder, [0, 0, base_z], paddle box halves (2, 3), box centres (2, 3)) on the device,
        once per watch and table."""
        key = (w.table.R.tobytes(), w.table.t.tobytes(), w.shoulder.tobytes(), w.blade_box, w.handle_box)
        c = getattr(w, "_gpu_consts", None)
        if c is None or c[0] != key or c[1] is not self:
            (bx, by, bz), (hx, hy, hz) = w.blade_box, w.handle_box
            half = np.array([[bx, by, bz], [hx, hy, hz]]) / 2 + hd.PADDLE_PAD
            cen = np.array([[0.0, 0.0, 0.0], [0.0, -(by + hy) / 2, 0.0]])
            c = (key, self, tuple(self._t(a, np.float64) for a in (
                w.table.R, w.table.t, w.shoulder, [0.0, 0.0, hd._robot().base_z], half, cen)))
            w._gpu_consts = c
        return c[2]

    def _t(self, a, dtype=None):
        return self.torch.from_numpy(np.ascontiguousarray(a, dtype=dtype)).to(self.dev, non_blocking=True)

    def _ws(self, kind: str, n: int) -> _Work:
        if kind != "head_depth":
            n = max(LIDAR_BUCKET, -(-n // LIDAR_BUCKET) * LIDAR_BUCKET)
        key = (kind, n)
        if key not in self._work:
            self._work[key] = _Work(self.torch, self.dev, kind, n)
        return self._work[key]

    def _wait(self) -> None:
        """Wait for the stream's work without spinning a core (a blocking event): the copy back that follows then
        finds it done. CUDA's default sync spins the CPU thread while the GPU works -- CPU the watch doesn't have on
        the Thor (pp7 rule: <= 0.1 core per source process)."""
        if self.stream is not None:
            ev = self.torch.cuda.Event(blocking=True)
            ev.record(self.stream)
            ev.synchronize()

    def _run(self, key: tuple, fn, keep_alive=(), graphs: bool = True) -> None:
        """fn() once: as a captured CUDA graph (captured at the first call per key: two eager warm-up runs, then the
        capture; the stages are idempotent on their buffers), or eagerly (no CUDA, graphs off, or a re-run)."""
        if not (self.graphs and graphs):
            fn()
            return
        g = self._g.get(key)
        if g is None:
            torch = self.torch
            fn()
            fn()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=self._pool, stream=self.stream):
                fn()
            g = self._g[key] = (gr, keep_alive)
        g[0].replay()

    def _ctx(self):
        import contextlib

        return self.torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()

    # --- stage A: the frame -> base_link and table-frame points, every drop but the robot -------------------------
    def _stage_a(self, ws: _Work, consts, scene, scene_voxel: float, rays=None):
        torch = self.torch
        Rt, tt, sh, bz, half, cen = consts
        fv = ws.fv
        if ws.kind == "head_depth":  # head_depth_points at WATCH_STRIDE, same row-major order
            z = ws.data.to(torch.float64) * fv[FV_SCALE]
            ok = (z > 0) & (z < hd.MAX_RANGE)
            pc = torch.cat([rays * z[:, None], z[:, None]], 1)
            ws.pb.copy_(_mm(pc, fv[FV_R:FV_R + 9].reshape(3, 3).T) + fv[FV_T:FV_T + 3])
        else:
            ws.pb.copy_(ws.data)
            ok = torch.arange(ws.n, device=self.dev) < fv[FV_N]
        pb = ws.pb
        p = _mm(pb, Rt.T) + tt
        ws.p.copy_(p)
        dv = p - sh
        keep = ok & (torch.sqrt((dv * dv).sum(1)) < hd.WATCH_RADIUS)
        ax, ay, az = p[:, 0].abs(), p[:, 1].abs(), p[:, 2]
        over = (ax < TABLE_X + hd.TABLE_MARGIN) & (ay < TABLE_Y + hd.TABLE_MARGIN)
        drop = over & (az < 0.03)
        drop |= (ax < 0.04 + hd.TABLE_MARGIN) & (ay < TABLE_Y + hd.NET_POST_M + hd.TABLE_MARGIN) & (az < NET_H + 0.03)
        drop |= az < -hd.TABLE_TOP + 0.08
        # the paddle (PersonWatch._in_paddle): no paddle / the sphere (no orientation) / the blade and handle boxes
        pv = p - fv[FV_PPOS:FV_PPOS + 3]
        mode = fv[FV_PMODE]
        sphere = torch.sqrt((pv * pv).sum(1)) < 0.26 + hd.PADDLE_PAD
        loc = _mm(pv, fv[FV_PR:FV_PR + 9].reshape(3, 3))
        boxes = ((loc[:, None, :] - cen[None]).abs() <= half[None]).all(2).any(1)
        drop |= ((mode == 1) & sphere) | ((mode == 2) & boxes)
        if scene is not None:  # SceneMask.drop
            ijk = torch.floor(pb / scene_voxel).long() + _BIAS
            q = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
            i = torch.searchsorted(scene, q)
            i = torch.where(i >= len(scene), torch.zeros_like(i), i)
            drop |= scene[i] == q
        ws.keep.copy_(keep & ~drop)
        ws.over.zero_()

    # --- stage B: the self filter over one chunk of posed bodies ----------------------------------------------------
    def _stage_b(self, ws: _Work, P, bound: Optional[int], bz, res: float):
        """keep &= not robot for these posed bodies (SelfFilter.mask's test). bound: the static size of the sphere-pair
        list (graphs), None = exactly as many as there are (eager)."""
        torch = self.torch
        B = self.body()
        fl = ws.pb + bz
        bi = P[:, 0].long()
        Rm, xp, c = P[:, 1:10].reshape(-1, 3, 3), P[:, 10:13], P[:, 13:16]
        r = B.radius[bi]
        f32, c32 = fl.float(), c.float()
        d2 = ((f32[:, None, :] - c32[None]) ** 2).sum(2)
        coarse = (d2 < ((r + COARSE_MARGIN_M) ** 2).float()[None]) & ws.keep[:, None] & (P[:, 16] > 0)[None]
        if bound is None:
            pi, qi = coarse.nonzero(as_tuple=True)
        else:
            ws.over |= coarse.sum() > bound
            nz = torch.nonzero_static(coarse, size=bound, fill_value=-1)
            pi, qi = nz[:, 0], nz[:, 1]
        real = pi >= 0
        pi, qi = pi.clamp(min=0), qi.clamp(min=0)
        dv = fl[pi] - c[qi]
        ok = real & ((dv * dv).sum(1) < r[qi] ** 2)  # SelfFilter.mask's exact sphere test
        loc = ((fl[pi] - xp[qi]).unsqueeze(2) * Rm[qi]).sum(1)  # (p - xpos) @ R per pair: the body frame
        ijk = torch.floor(loc / res).long()
        b = bi[qi]
        rel = ijk - B.lo[b]
        dm = B.dims[b]
        inb = ((rel >= 0) & (rel < dm)).all(1)
        flat = B.off[b] + (rel[:, 0] * dm[:, 1] + rel[:, 1]) * dm[:, 2] + rel[:, 2]
        flat = torch.where(inb, flat, torch.zeros_like(flat))
        on = ok & inb & B.grid[flat]
        hit = torch.zeros(ws.n + 1, dtype=torch.bool, device=self.dev)
        # misses go to the spare slot; index_fill_ takes the value as a scalar argument (an index_put_ of `True` makes a
        # CPU tensor and copies it: refused during graph capture on torch 2.14, the Thor's)
        hit.index_fill_(0, torch.where(on, pi, torch.full_like(pi, ws.n)), True)
        ws.keep &= ~hit[:ws.n]

    # --- stage C: the kept points' 5 cm cells ------------------------------------------------------------------------
    def _stage_c(self, ws: _Work, consts):
        """Per occupied cell, raster order (sorted keys): ijk, count, min / max corner, the point nearest the shoulder
        (its distance, its index in frame order: ties -> the first, as numpy's argmin), the rows of its 13 raster-later
        26-neighbours (-1: none). ws.meta = (kept points, cells)."""
        torch = self.torch
        sh = consts[2]
        n = ws.n
        p, keep = ws.p, ws.keep
        b = torch.floor(p / hd.VOXEL).long() + _BIAS
        key = torch.where(keep, (b[:, 0] << 42) | (b[:, 1] << 21) | b[:, 2], torch.full_like(b[:, 0], _SENT))
        sk, perm = torch.sort(key)
        valid = sk != _SENT
        new = torch.cat([valid[:1], (sk[1:] != sk[:-1]) & valid[1:]])
        cid = torch.where(valid, torch.cumsum(new.long(), 0) - 1, torch.full_like(sk, n))  # n: the spare row
        uk = torch.full((n + 1,), _SENT, dtype=torch.int64, device=self.dev).scatter_(0, cid, sk)[:n]  # cells, then SENT
        f64 = dict(dtype=torch.float64, device=self.dev)
        ps = p[perm]
        c3 = cid[:, None].expand(-1, 3)
        cnt = torch.zeros(n + 1, **f64).index_add_(0, cid, torch.ones(n, **f64))
        inf = float("inf")
        mn = torch.full((n + 1, 3), inf, **f64).scatter_reduce_(0, c3, ps, "amin")
        mx = torch.full((n + 1, 3), -inf, **f64).scatter_reduce_(0, c3, ps, "amax")
        dv = ps - sh
        d = torch.sqrt((dv * dv).sum(1))
        dmin = torch.full((n + 1,), inf, **f64).scatter_reduce_(0, cid, d, "amin")
        first = torch.full((n + 1,), n, dtype=torch.int64, device=self.dev).scatter_reduce_(
            0, cid, torch.where(d == dmin[cid], perm, torch.full_like(perm, n)), "amin")
        okc = uk != _SENT
        q = torch.where(okc, uk, torch.zeros_like(uk))[:, None] + self._nb_off[None]  # additive in biased fields
        pos = torch.searchsorted(uk, q).clamp(max=n - 1)
        nb = torch.where((uk[pos] == q) & okc[:, None], pos, torch.full_like(pos, -1))
        cell = ((torch.where(okc, uk, torch.zeros_like(uk))[:, None] >> self._shift) & ((1 << 21) - 1)) - _BIAS
        ws.rows.copy_(torch.cat([cell.to(torch.float64), cnt[:n, None], mn[:n], mx[:n],
                                 p[first[:n].clamp(max=n - 1)], dmin[:n, None], first[:n, None].to(torch.float64),
                                 nb.to(torch.float64)], 1))
        ws.meta.copy_(torch.stack([keep.sum(), new.sum(), ws.over[0].long()]))

    # --- per frame ---------------------------------------------------------------------------------------------------
    def _fill(self, ws: _Work, data, joints, blade_table, blade_R):
        fv = np.zeros(FV_LEN)
        if ws.kind == "head_depth":
            from roplay.perception.camera import depth_reading

            R = hd._robot()
            with hd.GEO_LOCK:
                rd = depth_reading(R.P, R.geo, "head_depth", joints)
            s = hd.WATCH_STRIDE
            ws.data.copy_(self.torch.from_numpy(np.ascontiguousarray(data[::s, ::s], np.int32).reshape(-1)),
                          non_blocking=True)
            fv[FV_R:FV_R + 9], fv[FV_T:FV_T + 3], fv[FV_SCALE] = rd.T[:3, :3].ravel(), rd.T[:3, 3], rd.scale
            rays = self._rays_t(rd, data.shape, s)
        else:
            m = len(data)
            ws.data[:m].copy_(self.torch.from_numpy(np.ascontiguousarray(data, np.float64).reshape(-1, 3)),
                              non_blocking=True)
            fv[FV_N] = m
            rays = None
        if blade_table is not None:
            fv[FV_PMODE] = 1 if blade_R is None else 2
            fv[FV_PPOS:FV_PPOS + 3] = blade_table
            if blade_R is not None:
                fv[FV_PR:FV_PR + 9] = np.asarray(blade_R, float).ravel()
        ws.fv.copy_(self.torch.from_numpy(fv), non_blocking=True)
        return rays

    def _frame(self, w, source, data, joints, blade_table, blade_R, use_scene, joints_window, graphs=True,
               points=False):
        """Stages A, B (per pose chunk), C on the frame (points: `data` is base_link points whatever the source);
        returns the work buffers (meta, rows still on the device)."""
        torch = self.torch
        s = hd.WATCH_STRIDE
        if source == "head_depth" and not points:
            kind, n = "head_depth", (-(-data.shape[0] // s)) * (-(-data.shape[1] // s))
        else:
            kind, n = "lidar", len(data)
        ws = self._ws(kind, n)
        consts = self._consts(w)
        bz, res = consts[3], hd._robot().self_filter.res
        rays = self._fill(ws, data, joints, blade_table, blade_R)
        scene = self._scene_t(w.scene_mask, source) if use_scene else None
        sv = float(w.scene_mask.voxel) if scene is not None else 0.0
        self._run(("A", ws.key, id(consts), id(scene), id(rays)), lambda: self._stage_a(ws, consts, scene, sv, rays),
                  (consts, scene, rays), graphs)
        if w.use_mask:
            P = self._poses(joints, joints_window, hd.finger_play())
            for i in range(0, len(P), POSE_CHUNK):
                ch = P[i:i + POSE_CHUNK]
                pb = -(-len(ch) // POSE_BUCKET) * POSE_BUCKET
                if pb not in ws.P:
                    ws.P[pb] = torch.zeros((pb, POSE_LEN), dtype=torch.float64, device=self.dev)
                buf = np.zeros((pb, POSE_LEN))
                buf[:len(ch), :16], buf[:len(ch), 16] = ch, 1.0
                ws.P[pb].copy_(torch.from_numpy(buf), non_blocking=True)
                bound = ws.n * PAIRS_PER_POINT if graphs and self.graphs else None
                self._run(("B", ws.key, pb, id(bz)), lambda: self._stage_b(ws, ws.P[pb], bound, bz, res), (bz,),
                          graphs)
        self._run(("C", ws.key, id(consts)), lambda: self._stage_c(ws, consts), (consts,), graphs)
        return ws

    def _poses(self, joints, joints_window, play) -> np.ndarray:
        """(P, 16) float64 rows [body index, R (9, row-major), xpos (3), sphere centre (3)]: every posed body the
        numpy SelfFilter.mask tests for `joints` and each thinned window reading (repeats dropped: same test)."""
        import mujoco

        sf = hd._robot().self_filter
        B = self.body()
        m, d = sf.m, sf.d
        rows = []
        for q in [joints] + list(sf.thin(joints_window or (), joints)):
            cfgs = sf.configs(q, play)
            sel = np.arange(len(B.bids))
            for i, c in enumerate(cfgs):
                d.qpos[:] = m.qpos0
                sf._set(c)
                mujoco.mj_kinematics(m, d)
                if i == 1:  # SelfFilter.mask: after the first setting only bodies the swept joints move
                    mv = sf._moved_bodies(cfgs[0], cfgs[1])
                    sel = np.array([j for j, b in enumerate(B.bids) if b in mv], int)
                if not len(sel):
                    continue
                bid = B.bids[sel]
                Rm = d.xmat[bid].reshape(-1, 3, 3)
                xp = d.xpos[bid]
                c = xp + np.einsum("nij,nj->ni", Rm, B.centre[sel])
                rows.append(np.c_[sel, Rm.reshape(-1, 9), xp, c])
        if not rows:
            return np.zeros((0, 16))
        P = np.concatenate(rows)
        return np.unique(P, axis=0) if len(P) > POSE_CHUNK else P

    def _sync_meta(self, ws: _Work):
        self._wait()
        meta = ws.meta.cpu().numpy()
        return int(meta[0]), int(meta[1]), bool(meta[2])

    # --- PersonWatch's entry points ------------------------------------------------------------------------------
    def find_source(self, w, source, data, joints, blade_table=None, blade_R=None, stamp=0.0,
                    joints_window=None) -> List[PersonPoint]:
        lidar = source != "head_depth"
        min_points = 8 if lidar else hd.CLUMP_MIN
        min_extent = hd.LIDAR_CLUMP_MIN_M if lidar else hd.CLUMP_MIN_M
        with self._ctx():
            ws = self._frame(w, source, data, joints, blade_table, blade_R, True, joints_window)
            kept, V, over = self._sync_meta(ws)
            if over:  # a pass had more sphere pairs than its bound: this frame again, exactly (no bound)
                self.overflows += 1
                ws = self._frame(w, source, data, joints, blade_table, blade_R, True, joints_window, graphs=False)
                kept, V, _ = self._sync_meta(ws)
            if kept < min_points or V == 0:
                return []
            rows = ws.rows[:V].cpu().numpy()
        return clumps_from_rows(rows, stamp, min_points, min_extent)

    def residual(self, w, source, pb, joints, blade_table=None, blade_R=None, use_scene=True, joints_window=None):
        """PersonWatch.residual: (table-frame, base_link) kept points as numpy (the empty-scene capture)."""
        with self._ctx():
            ws = self._frame(w, source, np.asarray(pb, float).reshape(-1, 3), joints, blade_table, blade_R,
                             use_scene and source is not None, joints_window, graphs=False, points=True)
            self._wait()
            keep = ws.keep.cpu().numpy()
            return ws.p.cpu().numpy()[keep], ws.pb.cpu().numpy()[keep]


def clumps_from_rows(rows: np.ndarray, stamp: float, min_points: int, min_extent: float) -> List[PersonPoint]:
    """PersonWatch.clumps from stage C's cell rows: the 26-connected components of the cells (labels numbered by
    each component's first cell in raster order, as head_depth.cell_components), then per component its count,
    extent and nearest point."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V = len(rows)
    nb = rows[:, 15:28].astype(np.int64)
    r, c = np.nonzero(nb >= 0)
    k, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, nb[r, c])), shape=(V, V)), directed=False)
    return clumps_from_cells(rows[:, :15], stamp, min_points, min_extent, lab + 1, k)


def clumps_from_cells(rec: np.ndarray, stamp: float, min_points: int, min_extent: float,
                      lab: Optional[np.ndarray] = None, k: Optional[int] = None) -> List[PersonPoint]:
    """PersonWatch.clumps from per-cell records (ijk, count, min, max, nearest, its distance, its index), labelled
    here (head_depth.cell_components) unless `lab` / `k` are given."""
    if not len(rec):
        return []
    if lab is None:
        lab, k = hd.cell_components(rec[:, 0:3].astype(np.int64))
    out = []
    cnt = np.bincount(lab, weights=rec[:, 3], minlength=k + 1)
    mn = np.full((k + 1, 3), np.inf)
    mx = np.full((k + 1, 3), -np.inf)
    np.minimum.at(mn, lab, rec[:, 4:7])
    np.maximum.at(mx, lab, rec[:, 7:10])
    order = np.lexsort((rec[:, 14], rec[:, 13], lab))  # per component: nearest first, then the first in frame order
    best = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
    best_of = dict(zip(lab[best].tolist(), best.tolist()))
    for c in range(1, k + 1):
        if cnt[c] < min_points:
            continue
        if float(np.linalg.norm(mx[c] - mn[c])) < min_extent:
            continue
        out.append(PersonPoint(stamp, rec[best_of[c], 10:13].copy(), "body", (mn[c] + mx[c]) / 2,
                               0.5 * float(np.linalg.norm(mx[c] - mn[c]))))
    return out
