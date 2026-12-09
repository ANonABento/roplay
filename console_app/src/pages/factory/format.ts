/* The browse pages' pure helpers: words and numbers as people read them, a state's tone, and the geometry the
   drawings need. Tested in browse.test.ts. */
import type { Card, Collection, Footprint, JobSummary, Library, Phase, Plan, StageRow } from './api'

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
/** "needs_human_demos" -> "needs human demos". */
export const words = (s: string | null | undefined) => (s || '').replace(/_/g, ' ')

const S_PER_MIN = 60, S_PER_H = 3600, MS_PER_S = 1000
/** A duration in the largest unit that keeps two figures: 0.002 -> "2 ms", 2.649 -> "2.6 s", 133.11 -> "2 min 13 s". */
export function duration(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return '—'
  if (s < 1) return `${Math.round(s * MS_PER_S)} ms`
  if (s < S_PER_MIN) return `${s.toFixed(1)} s`
  if (s < S_PER_H) return `${Math.floor(s / S_PER_MIN)} min ${Math.round(s % S_PER_MIN)} s`
  return `${Math.floor(s / S_PER_H)} h ${Math.round((s % S_PER_H) / S_PER_MIN)} min`
}

const BYTE_UNITS = ['B', 'kB', 'MB', 'GB'], BYTE_STEP = 1024
export function bytes(n: number): string {
  let u = 0, v = n
  while (v >= BYTE_STEP && u < BYTE_UNITS.length - 1) { v /= BYTE_STEP; u++ }
  return `${u && v < 10 ? v.toFixed(1) : Math.round(v)} ${BYTE_UNITS[u]}`
}

/** An ISO time as the local clock, with the date when it is not today's. */
export function clock(iso: string | null | undefined, today = new Date()): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (isNaN(d.getTime())) return iso
  const time = d.toLocaleTimeString([], { hour12: false })
  return d.toDateString() === today.toDateString() ? time : `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${time}`
}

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

/** Where a card reference lands: the section and the collection that hold it (null: no such card). */
export function findCard(lib: Library, collection: string, id: string): { section: string; collection: Collection; card: Card } | null {
  for (const s of lib.sections) for (const c of s.collections) if (c.id === collection) {
    const card = c.cards.find(x => x.id === id)
    if (card) return { section: s.id, collection: c, card }
  }
  return null
}
