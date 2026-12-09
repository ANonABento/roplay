/* Plan view: replaying a run's trajectory (pick_place writes <run>.traj.json beside the run log, from
   roplay.sim.trajrec): the rehearsal's twin joints (25 Hz) and, after a real run, the measured joints
   (~20 Hz). Pure functions here; the 3D drawing is robot3d.ts, the controls components/PlanView.tsx. */

import type { Rehearse, Times } from './timing'

export interface Traj {
  hz: number; names: string[]; t: number[]; q: (number | null)[][]; const?: Record<string, number>
  stages?: [number, string][]; item?: { name: string; pose: number[][] }; measured?: boolean
}
export interface TrajFile { item?: string; rehearsal?: Traj; real?: Traj }
export interface LookRun { name: string; mtime: number; item?: string; traj?: string | null; gate?: string | null; rehearsal_ok?: boolean; why?: string; real: boolean; real_ok?: boolean | null; real_why?: string; real_verdict?: string | null; real_safety_ok?: boolean | null; timing?: Rehearse | null }
export interface Look { stamp: string; scene: any; phrase?: string; chosen?: string; marked: boolean; runs: LookRun[]; error?: string; times?: Times | null }

/* ---- what the rehearsal's gate checked against (pick_place's <run>.gate.json), the scene's floor frame --- */
/** A seen obstacle (sim/tabletop.BoxMeas): centre and full size, m. */
export interface GateBox { name: string; x: number; y: number; z: number; size: number[] }
/** The unseen space (sim/keepout.KeepOut.to_view): boxes of grid cells [i0, j0, k0, i1, j1, k1), ends exclusive. */
export interface KeepoutView { frame?: string; lo: number[]; res: number; shape: number[]; boxes: number[][]; note?: Record<string, unknown> }
export interface GateFile { item?: string; frame?: string; obstacles?: GateBox[]; keepout?: KeepoutView | null }

/** The unseen space's outer surface as quads: every face between an unseen cell and a seen one (or the grid's
 *  edge), merged into rectangles per layer (greedy meshing). pos: xyz per vertex (m, the grid's frame), uv:
 *  per vertex in units of `period` m (for hatching), idx: two triangles per quad. */
export function shellFaces(k: KeepoutView, period = 0.05): { pos: number[]; uv: number[]; idx: number[] } {
  const [nx, ny, nz] = k.shape, n = [nx, ny, nz], st = [ny * nz, nz, 1], grid = new Uint8Array(nx * ny * nz)
  for (const [i0, j0, k0, i1, j1, k1] of k.boxes)
    for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) grid.fill(1, i * st[0] + j * st[1] + k0, i * st[0] + j * st[1] + k1)
  const pos: number[] = [], uv: number[] = [], idx: number[] = [], r = k.res, lo = k.lo
  for (let a = 0; a < 3; a++) {
    const b = (a + 1) % 3, c = (a + 2) % 3, nb = n[b], nc = n[c], mask = new Uint8Array(nb * nc)
    for (let s = 0; s < n[a]; s++) for (const dir of [-1, 1]) {
      const edge = dir < 0 ? s === 0 : s === n[a] - 1
      let any = false
      for (let u = 0; u < nb; u++) for (let v = 0; v < nc; v++) {
        const at = s * st[a] + u * st[b] + v * st[c]
        const f = grid[at] === 1 && (edge || grid[at + dir * st[a]] !== 1)
        mask[u * nc + v] = f ? 1 : 0; if (f) any = true
      }
      if (!any) continue
      const plane = lo[a] + (s + (dir > 0 ? 1 : 0)) * r
      for (let u = 0; u < nb; u++) for (let v = 0; v < nc; v++) {
        if (!mask[u * nc + v]) continue
        let w = 1; while (v + w < nc && mask[u * nc + v + w]) w++
        let h = 1
        grow: while (u + h < nb) { for (let q = 0; q < w; q++) if (!mask[(u + h) * nc + v + q]) break grow; h++ }
        for (let p = 0; p < h; p++) mask.fill(0, (u + p) * nc + v, (u + p) * nc + v + w)
        const base = pos.length / 3
        for (const [du, dv] of [[0, 0], [h, 0], [h, w], [0, w]]) {
          const P = [0, 0, 0]; P[a] = plane; P[b] = lo[b] + (u + du) * r; P[c] = lo[c] + (v + dv) * r
          pos.push(P[0], P[1], P[2])
          uv.push((P[b] + P[c]) / period, (P[c] - P[b] + P[a]) / period)
        }
        idx.push(base, base + 1, base + 2, base, base + 2, base + 3)
      }
    }
  }
  return { pos, uv, idx }
}

/** Start and end time of a trajectory (s, its own clock). */
export function span(tr: Traj): [number, number] {
  return tr.t.length ? [tr.t[0], tr.t[tr.t.length - 1]] : [0, 0]
}

/** Index of the last sample at or before t (0 before the start). */
export function at(ts: number[], t: number): number {
  let lo = 0, hi = ts.length - 1
  if (hi < 0 || t <= ts[0]) return 0
  if (t >= ts[hi]) return hi
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m; else hi = m }
  return lo
}

/** Every joint at time t: the moving ones interpolated between samples, the still ones from `const`. */
export function jointsAt(tr: Traj, t: number): Record<string, number> {
  const out: Record<string, number> = { ...(tr.const || {}) }
  if (!tr.t.length) return out
  const i = at(tr.t, t), j = Math.min(i + 1, tr.t.length - 1)
  const dt = tr.t[j] - tr.t[i], a = dt > 0 ? Math.min(1, Math.max(0, (t - tr.t[i]) / dt)) : 0
  tr.names.forEach((n, k) => {
    const x = tr.q[i][k], y = tr.q[j][k]
    if (x == null) { if (y != null) out[n] = y; return }
    out[n] = y == null ? x : x + a * (y - x)
  })
  return out
}

/** /runs/<dir>/<file>: each path part encoded, the slashes kept. */
export const runUrl = (n: string) => '/runs/' + n.split('/').map(encodeURIComponent).join('/')

/* ---- a run log, as the Plan pane shows it -------------------------------------------------------- */
/** The real arm's safety receipt (RealG2.receipt). */
export interface Safety {
  ok?: boolean; commands_checked?: number; violations?: unknown[]; stops?: unknown[]
  requested_top_speed_rad_s?: number; top_speed_rad_s?: number; speed_cap_rad_s?: number; clipped_ticks?: number
  plan_gap_max_mrad?: number; tube_rad?: number | null; tube_max_mrad?: number; health_after?: string[]
  ticks?: number; ticks_near_watchdog?: number; rejoins?: unknown[]
}
/** What the real arm did: pick_place's `real`, a live session's `out` (table_live). */
export interface RealOut {
  ok?: boolean; why?: string; verdict?: string; home_ok?: boolean; home_skipped?: string; held_for_operator?: boolean
  no_recover?: string; recover?: { home_ok?: boolean; error?: string }; safety?: Safety
  safety_live?: boolean  // a live session's receipt so far (safety_now, after each tool): no verdict until it ends
  [k: string]: unknown
}
