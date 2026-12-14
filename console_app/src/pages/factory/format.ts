/* The Factory tab's pure helpers: a state's tone, what a card says, and the geometry the drawings need (words and
   numbers: lib/format.ts). Tested in factory.test.ts. */
import type { Card, Collection, Footprint, JobSummary, Phase, Plan, StageRow } from './api'
import { words } from '../../lib/format'

/** How a state reads at a glance. A state the page has not met reads as `quiet`, never as good. */
export type Tone = 'ok' | 'bad' | 'warn' | 'run' | 'quiet'
const TONES: Record<string, Tone> = {
  pass: 'ok', done: 'ok',
  fail: 'bad', failed: 'bad',
  needs_human: 'warn', needs_human_demos: 'warn', stale: 'warn', unchecked: 'warn',
  in_progress: 'run', running: 'run',
  pending: 'quiet', new: 'quiet',
}
export const tone = (state: string | null | undefined): Tone => TONES[state || ''] || 'quiet'
/** A job's stage worth opening first: where it stopped, else the last one that has a result. */
export function firstStage(job: Pick<JobSummary, 'stopped_at' | 'stages'>): string | null {
  if (job.stopped_at) return job.stopped_at
  const done = job.stages.filter(s => s.state !== 'pending')
  return (done[done.length - 1] || job.stages[0])?.stage ?? null
}

/** Each stage's share of the job's whole time (0..1), for the timing bar; all 0 when nothing has run. */
export function timeShares(stages: Pick<StageRow, 'duration_s'>[]): number[] {
  const total = stages.reduce((a, s) => a + (s.duration_s || 0), 0)
  return stages.map(s => total > 0 ? (s.duration_s || 0) / total : 0)
}

/** The corners of a footprint turned by its yaw (x forward, y left, metres). */
export function corners(f: Footprint): [number, number][] {
  const [w, l] = f.size, c = Math.cos(f.yaw || 0), s = Math.sin(f.yaw || 0)
  return ([[-1, -1], [1, -1], [1, 1], [-1, 1]] as const).map(([a, b]) => {
    const dx = a * w / 2, dy = b * l / 2
    return [f.x + dx * c - dy * s, f.y + dx * s + dy * c]
  })
}
export interface Bounds { x0: number; x1: number; y0: number; y1: number }
/** The box that holds a plan's table, bin, items and obstacles, grown by `margin` (metres). */
export function planBounds(p: Plan, margin: number): Bounds {
  const pts: [number, number][] = [...corners(p.table), ...corners(p.bin), ...p.obstacles.flatMap(o => corners(o)),
    ...p.items.map(i => [i.x, i.y] as [number, number])]
  const xs = pts.map(q => q[0]), ys = pts.map(q => q[1])
  return { x0: Math.min(...xs) - margin, x1: Math.max(...xs) + margin, y0: Math.min(...ys) - margin, y1: Math.max(...ys) + margin }
}
/** One box for several plans, so tables drawn side by side share a scale. */
export const unionBounds = (bs: Bounds[]): Bounds | null => bs.length ? {
  x0: Math.min(...bs.map(b => b.x0)), x1: Math.max(...bs.map(b => b.x1)), y0: Math.min(...bs.map(b => b.y0)), y1: Math.max(...bs.map(b => b.y1)) } : null

/** A shape's width and height as seen from the side (metres): cylinder [r, h], box [x, y, z], sphere [r]. */
export function sideView(primitive: string | undefined, dims: number[] | undefined): { w: number; h: number; round: boolean } | null {
  if (!dims?.length) return null
  if (primitive === 'cylinder' && dims.length >= 2) return { w: 2 * dims[0], h: dims[1], round: true }
  if (primitive === 'sphere') return { w: 2 * dims[0], h: 2 * dims[0], round: true }
  if (dims.length >= 3) return { w: Math.max(dims[0], dims[1]), h: dims[2], round: false }
  return null
}
/** The largest side-view extent among a collection's cards: its shapes are drawn to this one scale. */
export function collectionScale(c: Pick<Collection, 'cards'>): number {
  return Math.max(0, ...c.cards.map(x => { const v = sideView(x.shape?.primitive, x.shape?.dims); return v ? Math.max(v.w, v.h) : 0 }))
}

/** The phase keys of a set of episodes, in the order first met (a legend; one colour each). */
export function phaseKeys(eps: { phases: Phase[] }[]): string[] {
  const out: string[] = []
  for (const e of eps) for (const p of e.phases) if (p.key && !out.includes(p.key)) out.push(p.key)
  return out
}

/** Does a card match what was typed (every word, anywhere in its id, title, subtitle or tags)? */
export function matches(card: Pick<Card, 'id' | 'title' | 'subtitle' | 'tags'>, query: string): boolean {
  const hay = [card.id, card.title, card.subtitle, ...card.tags].join(' ').toLowerCase()
  return query.toLowerCase().split(/\s+/).filter(Boolean).every(w => hay.includes(w))
}

/** Where a card reference lands among `colls`: its collection and the card (null: not there). */
export function findIn(colls: Collection[], collection: string, id: string): { collection: Collection; card: Card } | null {
  const c = colls.find(x => x.id === collection), card = c?.cards.find(x => x.id === id)
  return c && card ? { collection: c, card } : null
}

const PATH = /^[\w.-]+(\/[\w.*-]+)+$/
/** The line under a card's name: what it is in words. A subtitle that is only a file path (or none) gives way to the
 *  card's tags; the path is still in the detail. */
export function cardLine(card: Pick<Card, 'subtitle' | 'tags'>): string {
  return card.subtitle && !PATH.test(card.subtitle) ? card.subtitle : card.tags.join(' · ')
}

/* ---- start / retry / cancel (M11; user Q40: twin and GPU jobs, never on the Thor). The server decides
   (console/factorydesk.py); this is the page's one primary per job and why it is greyed. */
export interface FactoryRuns { allowed: boolean; why: string | null; max: number; runs: { job: string; stage: string | null; since: number; pid: number; cancelling: boolean }[] }
export interface JobAct { label: string; stage?: string; blocked: string | null }
/** The job's primary (Run / Retry from <stage> / none when done), a re-run of the stage on screen, and Cancel. */
export function jobActions(job: Pick<JobSummary, 'job_id' | 'state' | 'stopped_at' | 'running' | 'stages'>, runs: FactoryRuns | null, picked: string | null):
  { primary: JobAct | null; rerun: JobAct | null; cancel: boolean } {
  const mine = runs?.runs.find(r => r.job === job.job_id)
  if (mine) return { primary: null, rerun: null, cancel: !mine.cancelling }
  const other = runs?.runs.find(r => r.job !== job.job_id)
  const block = !runs ? 'not heard from the console yet' : !runs.allowed ? runs.why || 'runs are off here'
    : job.running ? 'another process is running this job' : other && runs.runs.length >= runs.max ? `${other.job} is running (one at a time): wait or cancel it` : null
  const allPending = job.stages.every(s => s.state === 'pending')
  const primary: JobAct | null = job.state === 'done' ? null
    : job.state === 'needs_human_demos' ? { label: 'Retry', blocked: 'it needs human demos first (teleop recording): a retry stops at the same place' }
      : { label: allPending ? 'Run' : job.stopped_at ? `Retry from ${words(job.stopped_at)}` : 'Run the rest', blocked: block }
  const rerun = picked ? { label: `Re-run ${words(picked)} only`, stage: picked, blocked: block } : null
  return { primary, rerun, cancel: false }
}
