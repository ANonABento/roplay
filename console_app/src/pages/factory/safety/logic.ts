/* The Safety page's data and arithmetic, no DOM: the guards and limits (roplay/library/safety.py), which skills each
   applies to (the one skill list), and the speed rule's chart geometry. Tested in safety.test.ts. */
import type { Entry, SpeedScale } from '../bench/api'
import { chipOf, limitsAt } from '../bench/logic'

export const SAFETY = '/library/safety'
export interface Guard { id: string; summary: string; code: string[]; modes: string[]; source: string | null }
export interface Limit { id: string; title: string; value: number | null; unit: string; source: string; when: string; note: string; applies: string[] }
export interface Safety { guards: Guard[]; limits: Limit[]; profile: string }

/** The skills a guard applies to: those whose safety names it. */
export const guardSkills = (g: Pick<Guard, 'id'>, es: Entry[]) => es.filter(e => e.guards.includes(g.id))
/** The skills a limit applies to: those of the kinds it names (the list's chips: gesture, planned, learned). */
export const limitSkills = (l: Pick<Limit, 'applies'>, es: Entry[]) => es.filter(e => l.applies.includes(chipOf(e)))

/* ---- the speed rule as two small charts (one quantity each, one axis each), the same x ----------------------- */
export interface Plot { w: number; h: number; pad: { l: number; r: number; t: number; b: number } }
export const PLOT: Plot = { w: 360, h: 150, pad: { l: 38, r: 10, t: 10, b: 24 } }
export const RULE_SAMPLES = 60  // points along the joint speed axis

/** The rule's curve for one quantity: [v, value] from the slider's min to the hard ceiling (null values left out). */
export function ruleCurve(scale: SpeedScale, which: 'acc' | 'link'): [number, number][] {
  const out: [number, number][] = []
  for (let i = 0; i <= RULE_SAMPLES; i++) {
    const v = scale.min + (scale.max - scale.min) * i / RULE_SAMPLES, y = limitsAt(scale, v)[which]
    if (y != null) out.push([v, y])
  }
  return out
}
/** Page x of a joint speed, page y of a value (0 at the bottom, top at `yMax`). */
export function scaler(scale: SpeedScale, yMax: number, p: Plot = PLOT) {
  const x = (v: number) => p.pad.l + (v - 0) / scale.max * (p.w - p.pad.l - p.pad.r)
  const y = (u: number) => p.h - p.pad.b - u / (yMax || 1) * (p.h - p.pad.t - p.pad.b)
  const v = (px: number) => (px - p.pad.l) / (p.w - p.pad.l - p.pad.r) * scale.max
  return { x, y, v }
}
/** Round ticks for an axis from 0 to `max`: about `n` of them, at 1, 2 or 5 x a power of ten. */
export function ticks(max: number, n = 4): number[] {
  if (!(max > 0)) return [0]
  const raw = max / n, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * p).find(s => s >= raw)!
  const out: number[] = []
  for (let t = 0; t <= max + 1e-9; t += step) out.push(+t.toFixed(10))
  return out
}
