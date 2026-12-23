/* Runs (plan console_redesign_1213 f5, M9; user Q30-33): the list grouped by day and one run on one time cursor. Pure:
   the time maths, the marks drawn on the timeline (events, a session's warnings, the operator's notes), stepping mark to
   mark, the trajectory that poses the robot. The server (console/runsdesk.py) hands every time as the robot's clock;
   the cursor is seconds into the run (0 = its window's start, t0). */
import { describe, type Ev } from './events'
import { span, type Traj, type TrajFile } from './planview'

export type RunKind = 'session' | 'pick' | 'play' | 'rally' | 'fault' | 'run'
export const RUN_KINDS: [RunKind, string][] = [['session', 'Sessions'], ['pick', 'Picks'], ['play', 'Plays'], ['rally', 'Rallies'], ['fault', 'Faults'], ['run', 'Other']]
export interface RunRow { id: string; kind: RunKind; at: number; day: string; label: string; end?: number; ok?: boolean; why?: string; has3d?: boolean; notes?: number }
export interface RunList { runs: RunRow[]; cut: boolean; days: number; now: number }
export interface LogLine { at: number; lvl: string; src: string; msg: string }
export interface Note { run: string; t: number; text: string; at: number; by_page?: string | null }
export interface RunView {
  id: string; kind: RunKind; label: string; t0: number; t1: number; ok: boolean | null; why: string
  detail: Record<string, any>; events: Ev[]; events_cut?: boolean; lines: LogLine[]; lines_cut?: boolean
  traj: string | null; scene?: Record<string, any>; notes: Note[]
}

export const MIN_SPAN_S = 1  // a run with no length (a play with no time) still gets a timeline
export const TICK_MIN_PX = 70  // the least room between two time labels
export const STEP_EPS_S = 0.05  // a mark this close to the cursor is "here", not the next one
const NICE = [1, 2, 5]

/* ---- the list ----------------------------------------------------------------------------------------------------- */
/** The runs by the console's day (its event day files' days), newest day first, each day's runs as listed (newest
 *  first); only the kinds that are on. */
export function groupByDay(runs: RunRow[], on?: Set<RunKind>): [string, RunRow[]][] {
  const out = new Map<string, RunRow[]>()
  for (const r of runs) if (!on || on.has(r.kind)) out.set(r.day, [...(out.get(r.day) || []), r])
  return [...out.entries()].sort((a, b) => (a[0] < b[0] ? 1 : a[0] > b[0] ? -1 : 0))
}
/** 20261208 -> "Tue 12-08" (today / yesterday by name). `today` is the console's day of now. */
export function dayLabel(day: string, today: string): string {
  if (day === today) return 'Today'
  const d = new Date(+day.slice(0, 4), +day.slice(4, 6) - 1, +day.slice(6, 8))
  const t = new Date(+today.slice(0, 4), +today.slice(4, 6) - 1, +today.slice(6, 8))
  if ((t.getTime() - d.getTime()) / 864e5 === 1) return 'Yesterday'
  return d.toLocaleDateString('en-GB', { weekday: 'short' }) + ' ' + day.slice(4, 6) + '-' + day.slice(6, 8)
}
export const dayOf = (at: number) => { const d = new Date(at * 1000); return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}` }
export const clockOf = (at: number) => new Date(at * 1000).toTimeString().slice(0, 8)

/* ---- the time axis ------------------------------------------------------------------------------------------------ */
/** The run's length on the cursor: its window, or its trajectory if that is longer (the arm's own clock). */
export function spanOf(v: Pick<RunView, 't0' | 't1'>, tr?: Traj | null): number {
  const traj = tr ? span(tr)[1] - span(tr)[0] : 0
  return Math.max(MIN_SPAN_S, v.t1 - v.t0, traj)
}
export const clamp = (t: number, d: number) => Math.min(d, Math.max(0, t))
/** Pixels from the left of a timeline `w` px wide for time t of a run `d` s long, and back. */
export const xOf = (t: number, d: number, w: number) => (clamp(t, d) / d) * w
export const tOf = (x: number, d: number, w: number) => (w > 0 ? clamp((x / w) * d, d) : 0)
/** Time labels: a 1 / 2 / 5 x 10^k step that leaves at least `minPx` between two labels. */
export function ticks(d: number, w: number, minPx = TICK_MIN_PX): number[] {
  if (!(d > 0) || !(w > 0)) return [0]
  const raw = (d * minPx) / w, p = Math.pow(10, Math.floor(Math.log10(raw)))
  const step = (NICE.find(n => n * p >= raw) || 10) * p
  const out: number[] = []
  for (let t = 0; t <= d + 1e-9; t += step) out.push(Math.round(t * 1000) / 1000)
  return out
}
/** Seconds into a run as m:ss.s (h:mm:ss past an hour). */
export function fmtT(t: number): string {
  const s = Math.max(0, t), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(Math.floor(r)).padStart(2, '0')}` : `${m}:${r.toFixed(1).padStart(4, '0')}`
}

/* ---- marks -------------------------------------------------------------------------------------------------------- */
/** Colour only for abnormal (ISA-101): a fault raised is bad, a refusal or a warning line warn, a note is the operator's
 *  own (ink, not a state colour); the rest info. `major`: drawn full height (commands and log lines are short ticks). */
export type MarkLevel = 'bad' | 'warn' | 'info' | 'note'
export interface Mark { t: number; level: MarkLevel; label: string; src: 'event' | 'line' | 'note'; major: boolean; key: string }

export function evLevel(e: Ev): MarkLevel {
  if (e.kind === 'fault') return e.what === 'raised' ? 'bad' : 'info'
  if (e.kind === 'refusal') return 'warn'
  return 'info'
}
const lineLevel = (l: LogLine): MarkLevel | null => /^(ERROR|CRIT)/i.test(l.lvl) ? 'bad' : /^WARN/i.test(l.lvl) ? 'warn' : null

/** Everything on the timeline, in time order: the events (all kinds), a session's warning / error lines (the info lines
 *  are only listed), the notes. */
export function marksOf(v: RunView): Mark[] {
  const out: Mark[] = []
  for (const e of v.events) out.push({ t: e.at - v.t0, level: evLevel(e), label: describe(e), src: 'event', major: e.kind !== 'command', key: `e${e.boot}:${e.seq}` })
  v.lines.forEach((l, i) => { const lv = lineLevel(l); if (lv) out.push({ t: l.at - v.t0, level: lv, label: `${l.src}: ${l.msg.split('\n')[0]}`, src: 'line', major: false, key: 'l' + i }) })
  v.notes.forEach((n, i) => out.push({ t: n.t, level: 'note', label: n.text, src: 'note', major: true, key: 'n' + i }))
  return out.sort((a, b) => a.t - b.t)
}
/** The next major mark after t (dir 1) or the one before it (dir -1), or null at the end. */
export function stepMark(marks: Mark[], t: number, dir: 1 | -1): number | null {
  const ms = marks.filter(m => m.major)
  if (dir > 0) { const m = ms.find(x => x.t > t + STEP_EPS_S); return m ? m.t : null }
  for (let i = ms.length - 1; i >= 0; i--) if (ms[i].t < t - STEP_EPS_S) return ms[i].t
  return null
}
/** The index of the last item at or before t (seconds into the run; `at` on the robot's clock), -1 before the first. */
export function lastAt<T extends { at: number }>(xs: T[], t0: number, t: number): number {
  let lo = 0, hi = xs.length - 1, out = -1
  while (lo <= hi) { const m = (lo + hi) >> 1; if (xs[m].at - t0 <= t) { out = m; lo = m + 1 } else hi = m - 1 }
  return out
}

/* ---- the replay --------------------------------------------------------------------------------------------------- */
/** What poses the robot: the measured run when there is one (the real arm), else the rehearsal; and the other one's path
 *  beside it (the plan, drawn as a line). `offset`: the trajectory's own start, so the cursor's 0 is its first sample. */
export function replayOf(f: TrajFile | null | undefined): { pose: Traj | null; plan: Traj | null; offset: number; what: string } {
  const real = f?.real && f.real.t.length ? f.real : null, reh = f?.rehearsal && f.rehearsal.t.length ? f.rehearsal : null
  const pose = real || reh
  return { pose, plan: real && reh ? reh : null, offset: pose ? span(pose)[0] : 0, what: real ? 'the real arm (measured)' : reh ? 'the rehearsal (twin plan)' : '' }
}
/** The trajectory's stage at time t (pick:reach:can_0 ...), '' outside every stage. */
export function stageAt(tr: Traj | null, t: number): string {
  let s = ''
  for (const [at, name] of tr?.stages || []) { if (at <= t) s = name; else break }
  return s
}
