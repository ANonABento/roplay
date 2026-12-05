/* Replay (no robot): what the server's /replay/index lists, and the pure helpers the Replay screen reads
   a saved run with -- grips tried, clearance per stage, the real run against its rehearsal, the safety
   receipt. The drawing is components/Replay*.tsx; the 3-D is robot3d.ts. Frames: see replay.py. */
import { at, type Traj } from './planview'

export interface Entry {
  kind: 'pick' | 'voice' | 'look' | 'log'; name: string; stamp: string | null; title: string
  item?: string; look?: string | null; looks?: string[]; logs?: string[]; grips?: Grip[]; heard?: string[]
  rehearsal_ok?: boolean | null; why?: string; real?: boolean; real_ok?: boolean | null; verdict?: string | null
  traj?: string | null; gate?: string | null; phrase?: string | null; chosen?: string | null; ok?: boolean
  persona?: string; turns?: number; rehearsals?: [string, boolean][]; end?: string; lines?: number; arms?: string[]
}
export interface Snap { name: string; t?: number; when?: string | null; joints?: Record<string, number> | null }
export interface Grip { t: string; source: string; item: string; grip: string; arm?: string; result: string; gap_m?: number; item_width_m?: number; grasp_err_m?: number; key?: string; [k: string]: unknown }
export interface Index { root: string; entries: Entry[]; snaps: Snap[]; grips: Grip[] }

/** 20261205_124507 -> 12-05 12:45:07 */
export const stampText = (s?: string | null) => { const m = (s || '').match(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)$/); return m ? `${m[2]}-${m[3]} ${m[4]}:${m[5]}:${m[6]}` : (s || '') }
/** The entries by day (newest first, as given): [[YYYY-MM-DD, entries], ...]. */
export function byDay(es: Entry[]): [string, Entry[]][] {
  const out: [string, Entry[]][] = []
  for (const e of es) {
    const d = e.stamp ? `${e.stamp.slice(0, 4)}-${e.stamp.slice(4, 6)}-${e.stamp.slice(6, 8)}` : 'undated'
    if (!out.length || out[out.length - 1][0] !== d) out.push([d, []])
    out[out.length - 1][1].push(e)
  }
  return out
}

/** pick_place's plan notes: "r:side0@f3^7: no opening up to 120 mm clears it ..." -> grip + why it was dropped. */
export function planNotes(notes: unknown): { grip: string; why: string }[] {
  return (Array.isArray(notes) ? notes : []).map(n => { const s = String(n), i = s.indexOf(': '); return i < 0 ? { grip: '', why: s } : { grip: s.slice(0, i), why: s.slice(i + 2) } })
}

export interface Near { m: number; pair: string }
export interface ClearRow { stage: string; world?: Near; self?: Near; unseen?: Near }
/** The rehearsal gate's report (rehearsal.clearance): the nearest approach per stage to the world, between the
 *  robot's own parts, and to the unseen space, in the order the stages came. */
export function clearanceRows(c: any): ClearRow[] {
  if (!c) return []
  const rows = new Map<string, ClearRow>()
  for (const [k, key] of [['min_world_m', 'world'], ['min_self_m', 'self'], ['min_unseen_m', 'unseen']] as const)
    for (const [st, v] of Object.entries((c[k] || {}) as Record<string, Near>)) {
      if (!rows.has(st)) rows.set(st, { stage: st })
      rows.get(st)![key] = v
    }
  const order = ['start', 'pick:reach', 'pick:pre', 'pick:grasp', 'pick:close', 'pick:lift', 'discard:carry', 'discard:lower', 'discard:release', 'discard:rise', 'discard:retreat', 'home']
  const rank = (s: string) => { const i = order.indexOf(s); return i < 0 ? order.length : i }
  return [...rows.values()].sort((a, b) => rank(a.stage) - rank(b.stage))
}
/** A voice session's rehearsal summary: "... | min clearance mm (gap 20): start 70, pick:reach 28, ... | ..." -> [[stage, mm]]. */
export function summaryClearance(s?: string): { gap: number | null; stages: [string, number][] } {
  const m = (s || '').match(/min clearance mm \(gap (\d+)\): ([^|]*)/)
  if (!m) return { gap: null, stages: [] }
  return { gap: +m[1], stages: m[2].split(',').map(x => x.trim().match(/^(\S+) (-?\d+(?:\.\d+)?)$/)).filter(Boolean).map(x => [x![1], +x![2]] as [string, number]) }
}

export interface Span { name: string; t0: number; t1: number }
/** A trajectory's stages as spans: "pick:lift:obj_3" -> "pick:lift"; the empty label (before / after) is "idle". */
export function stageSpans(tr: Traj): Span[] {
  const st = tr.stages || [], end = tr.t.length ? tr.t[tr.t.length - 1] : 0, out: Span[] = []
  st.forEach(([t, what], i) => {
    const t1 = i + 1 < st.length ? st[i + 1][0] : end
    const name = what ? what.split(':').slice(0, 2).join(':') : 'idle'
    if (t1 > t || (i + 1 === st.length && t1 >= t)) out.push({ name, t0: t, t1 })
  })
  return out
}

/** The real run's stages matched to the rehearsal's (same name, in order; a stage only one has stays
 *  unmatched): [real span, rehearsal span | null]. */
export function matchStages(reh: Traj, real: Traj): [Span, Span | null][] {
  const R = stageSpans(reh).filter(s => s.name !== 'idle'), used = new Set<number>()
  return stageSpans(real).filter(s => s.name !== 'idle').map(s => {
    const i = R.findIndex((r, k) => !used.has(k) && r.name === s.name)
    if (i < 0) return [s, null]
    used.add(i); return [s, R[i]]
  })
}

const ARM = (n: string) => /arm_[lr]_joint/.test(n)

/** Where on the rehearsed path each matched real stage may be compared: from its rehearsal stage's start
 *  to the next matched stage's (so a real stage that runs on into the way home -- the real retreat does,
 *  the rehearsal labels its home leg apart -- still finds the rehearsed home leg). [real span, [t0, t1] | null, rehearsal span | null]. */
export function windows(reh: Traj, real: Traj): [Span, [number, number] | null, Span | null][] {
  const m = matchStages(reh, real), end = reh.t.length ? reh.t[reh.t.length - 1] : 0
  return m.map(([s, r], i) => {
    if (!r) return [s, null, null]
    const next = m.slice(i + 1).find(x => x[1])?.[1]
    return [s, [r.t0, next ? next.t0 : end], r]
  })
}

/** The arm joints (rehearsal and real column of each) both trajectories have. */
function armCols(reh: Traj, real: Traj): [number, number, string][] {
  return real.names.filter(n => ARM(n) && reh.names.includes(n)).map(n => [reh.names.indexOf(n), real.names.indexOf(n), n])
}

/** The nearest point on the rehearsed path (joint space, piecewise linear between samples i0..i1) to a
 *  real sample: [rehearsal time there, distance (rad), the joint off the most, segment index]. */
function nearest(reh: Traj, cols: [number, number, string][], q: (number | null)[], i0: number, i1: number): [number, number, string | null, number] {
  let best = Infinity, bt = reh.t[i0], bj: string | null = null, bi = i0
  for (let i = i0; i <= i1; i++) {
    const j = Math.min(i + 1, i1), a = reh.q[i], b = reh.q[j]
    let ab2 = 0, apab = 0
    for (const [kr, kq] of cols) { const x = (b[kr] ?? 0) - (a[kr] ?? 0); ab2 += x * x; apab += ((q[kq] ?? 0) - (a[kr] ?? 0)) * x }
    const s = ab2 > 0 ? Math.min(1, Math.max(0, apab / ab2)) : 0
    let d2 = 0, wj: string | null = null, wv = -1
    for (const [kr, kq, n] of cols) { const r = (q[kq] ?? 0) - ((a[kr] ?? 0) + s * ((b[kr] ?? 0) - (a[kr] ?? 0))); d2 += r * r; if (Math.abs(r) > wv) { wv = Math.abs(r); wj = n } }
    if (d2 < best) { best = d2; bt = reh.t[i] + s * (reh.t[j] - reh.t[i]); bj = wj; bi = i }
  }
  return [bt, Math.sqrt(best), bj, bi]
}

export interface StageGap { stage: string; reh_s: number | null; real_s: number; max_mrad: number | null; joint: string | null }
/** How far the real arm's measured joints were from the rehearsed path, per stage: each real sample's
 *  distance (arm joints, joint space; the gripper's units differ) to the nearest point of the rehearsed path
 *  in that stage's window, the worst one. Time-free on purpose: the real run may be slower or wait (the
 *  live moves near the item), what matters is whether it went where the rehearsal went. */
export function stageGaps(reh: Traj, real: Traj): StageGap[] {
  const cols = armCols(reh, real)
  return windows(reh, real).map(([s, w, r]) => {
    let worst: number | null = w ? 0 : null, joint: string | null = null
    if (w) {
      const i0 = at(reh.t, w[0]), i1 = Math.max(i0, at(reh.t, w[1]))
      for (let i = at(real.t, s.t0); i < real.t.length && (real.t[i] < s.t1 || i === real.t.length - 1); i++) {
        if (real.t[i] < s.t0) continue
        const [, d, n] = nearest(reh, cols, real.q[i], i0, i1)
        if (d * 1000 > worst!) { worst = d * 1000; joint = n }
      }
    }
    return { stage: s.name, reh_s: r ? r.t1 - r.t0 : null, real_s: s.t1 - s.t0, max_mrad: worst == null ? null : Math.round(worst * 10) / 10, joint }
  })
}

/** The real run on the rehearsal's clock, for drawing the two together: each real sample at the time of
 *  its nearest rehearsed point (searched forward only, within its stage's window); samples of stages the
 *  rehearsal hasn't are left out. -> [[rehearsal t, real sample index]]. */
export function onRehClock(reh: Traj, real: Traj): [number, number][] {
  const cols = armCols(reh, real), out: [number, number][] = []
  for (const [s, w] of windows(reh, real)) {
    if (!w) continue
    let i0 = at(reh.t, w[0])
    const i1 = Math.max(i0, at(reh.t, w[1]))
    for (let i = at(real.t, s.t0); i < real.t.length && (real.t[i] < s.t1 || i === real.t.length - 1); i++) {
      if (real.t[i] < s.t0) continue
      const [t, , , seg] = nearest(reh, cols, real.q[i], i0, i1)
      i0 = seg; out.push([t, i])
    }
  }
  return out
}

/** One joint over time, as [t, q] pairs (null where not recorded). */
export function series(tr: Traj, joint: string): [number, number][] {
  const k = tr.names.indexOf(joint)
  if (k < 0) return tr.const && joint in tr.const ? [[tr.t[0] ?? 0, tr.const[joint]], [tr.t[tr.t.length - 1] ?? 0, tr.const[joint]]] : []
  const out: [number, number][] = []
  tr.t.forEach((t, i) => { const v = tr.q[i][k]; if (v != null) out.push([t, v]) })
  return out
}

/** The real arm's safety receipt as rows: [label, value, bad]. Works on pick_place's real.safety and a
 *  voice session's out.safety / safety_now. */
export function safetyRows(s: any): [string, string, boolean][] {
  if (!s) return []
  const f = (v: unknown, d = 3) => typeof v === 'number' ? v.toFixed(d) : v == null ? '—' : String(v)
  const viol = (s.violations || []).length, stops = s.stops || [], rejoins = s.rejoins || [], entries = s.entries || []
  const rows: [string, string, boolean][] = [
    ['Verdict', s.ok === false ? 'NOT OK' : s.ok ? 'OK' : '—', s.ok === false],
    ['Commands checked', `${s.commands_checked ?? '—'} · ${viol} refused`, viol > 0],
    ['Top speed', `${f(s.top_speed_rad_s)} rad/s sent, ${f(s.requested_top_speed_rad_s)} asked, cap ${f(s.speed_cap_rad_s)}`, (s.top_speed_rad_s ?? 0) > (s.speed_cap_rad_s ?? Infinity)],
    ['Ticks shortened', f(s.clipped_ticks, 0), (s.clipped_ticks ?? 0) > 0],
    ['Off the planned path', s.plan_gap_max_mrad != null ? `${s.plan_gap_max_mrad} mrad at most` : '—', (s.plan_gap_max_mrad ?? 0) > 30],
    ['Tube', s.tube_rad != null ? `${(s.tube_rad * 1000).toFixed(0)} mrad, nearest ${s.tube_max_mrad} mrad` : s.tube_max_mrad != null ? `nearest ${s.tube_max_mrad} mrad` : '—', false],
    ['Late ticks', `${s.ticks ?? '—'} ticks · p99 ${f(s.tick_late_p99_ms, 1)} ms · max ${f(s.tick_late_max_ms, 1)} ms · near watchdog ${s.ticks_near_watchdog ?? '—'}`, (s.ticks_near_watchdog ?? 0) > 0],
    ['Joins (rejoins)', rejoins.length ? rejoins.map((r: any) => typeof r === 'object' ? JSON.stringify(r) : String(r)).join(' · ') : 'none', false],
    ['Replays', entries.length ? entries.map((e: any) => `${e.kind}${e.how ? ' ' + e.how : ''}${e.start_off_mrad != null ? ` (${e.start_off_mrad} mrad off)` : ''} @${e.t}s`).join(' · ') : 'none', false],
    ['Stops', stops.length ? stops.map((x: any) => `${x.kind} seen ${f(x.seen_ms, 0)} ms, ${f(x.travel_mrad, 1)} mrad travel, settled ${f(x.settle_ms, 0)} ms`).join(' · ') : 'none', false],
  ]
  if ((s.health_after || []).length) rows.push(['Health after', s.health_after.join('; '), true])
  return rows
}

/** Grips the robot logged (a3/grips.jsonl) for an item around a time ("YYYY-MM-DD HH:MM:SS" strings). */
export function gripsFor(gs: Grip[], item: string | undefined, from: string, to: string): Grip[] {
  return gs.filter(g => (!item || g.item === item) && g.t >= from && g.t <= to)
}
/** "2026-12-05 12:45:59" + seconds -> the same format. */
export function addSecs(t: string, s: number): string {
  const d = new Date(t.replace(' ', 'T') + 'Z'); d.setUTCSeconds(d.getUTCSeconds() + Math.round(s))
  return d.toISOString().slice(0, 19).replace('T', ' ')
}
