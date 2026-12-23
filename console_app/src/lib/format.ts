/* Words and numbers as people read them (pure; tested in pages/factory/factory.test.ts). */
import { fmtS } from './timing'

/** "needs_human_demos" -> "needs human demos". */
export const words = (s: string | null | undefined) => (s || '').replace(/_/g, ' ')

const S_PER_MIN = 60, S_PER_H = 3600, MS_PER_S = 1000
/** A duration in the largest unit that keeps two figures: 0.002 -> "2 ms", 2.649 -> "2.6 s", 133.11 -> "2 min 13 s". */
export function duration(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return '—'
  if (s < 1) return `${Math.round(s * MS_PER_S)} ms`
  if (s < S_PER_MIN) return fmtS(s)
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
