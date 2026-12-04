/* Plan view: replaying a run's trajectory (pick_place writes <run>.traj.json beside the run log, from
   roplay.sim.trajrec): the rehearsal's twin joints (25 Hz) and, after a real run, the measured joints
   (~20 Hz). Pure functions here; the 3D drawing is robot3d.ts, the controls components/PlanView.tsx. */

export interface Traj {
  hz: number; names: string[]; t: number[]; q: (number | null)[][]; const?: Record<string, number>
  stages?: [number, string][]; item?: { name: string; pose: number[][] }; measured?: boolean
}
export interface TrajFile { item?: string; rehearsal?: Traj; real?: Traj }
export interface LookEntry { stamp: string; mtime: number; phrase?: string | null; chosen?: string | null; marked: boolean }
export interface LookRun { name: string; mtime: number; item?: string; traj?: string | null; rehearsal_ok?: boolean; why?: string; real: boolean; real_ok?: boolean | null; real_why?: string }
export interface Look { stamp: string; scene: any; phrase?: string; chosen?: string; marked: boolean; runs: LookRun[]; error?: string }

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

/** The item's pose at t ([x, y, z, qw, qx, qy, qz]), or null if the run didn't record one. */
export function itemAt(tr: Traj, t: number): number[] | null {
  const p = tr.item?.pose
  if (!p || !p.length) return null
  return p[Math.min(at(tr.t, t), p.length - 1)]
}

/** The stage at t, as [tool, stage]: "pick:lift:obj_3" -> ['pick', 'lift']; nothing going on -> ['', 'home'] (or 'start' before the first). */
export function stageAt(tr: Traj, t: number): [string, string] {
  const st = tr.stages || []
  let s: string | null = null, seenAny = false
  for (const [ts, what] of st) { if (ts > t) break; s = what; if (what) seenAny = true }
  if (!s) return ['', seenAny ? 'home' : 'start']
  const p = s.split(':')
  return [p[0], p[1] || p[0]]
}

export const fmtStamp = (s: string) => { const m = s.match(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)$/); return m ? `${m[2]}-${m[3]} ${m[4]}:${m[5]}:${m[6]}` : s }

/** /runs/<dir>/<file>: each path part encoded, the slashes kept. */
export const runUrl = (n: string) => '/runs/' + n.split('/').map(encodeURIComponent).join('/')
