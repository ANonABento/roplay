/* A look's per-stage times, as the eyes and the rehearsal log them (pure functions, tested in timing.test.ts).
   Look stages come from the eyes (result.json `stages`, grouped on the robot by eyes/timing.look_times:
   capture, scene, segment, find, fit, write, other); plan and rehearse from the twin rehearsal that followed
   (rehearse_grips' timing: plan = the grip planner's calls, rehearse = the rest of the twin run). */

export const STAGES = ['capture', 'scene', 'segment', 'find', 'fit', 'plan', 'rehearse'] as const
export type Stage = typeof STAGES[number]
/** What the console gets: any of the stages (s), plus write / other / total; null = not logged. */
export type Times = Partial<Record<Stage | 'write' | 'other' | 'total', number | null>>
export interface Rehearse { plan_s?: number | null; rehearse_s?: number | null; total_s?: number | null; tries?: number | null; ok?: boolean | null; item?: string | null }

export interface Seg { k: string; s: number | null; frac: number }

/** The look's times and its rehearsal's as one row of segments in STAGES order, then write and other (only
 * when logged). frac: share of the whole (look total + rehearsal), for a stacked bar; s null = not logged. */
export function stageSegs(look: Times | null | undefined, reh?: Rehearse | null): Seg[] {
  const val = (k: string): number | null => {
    if (k === 'plan') return reh?.plan_s ?? null
    if (k === 'rehearse') return reh?.rehearse_s ?? null
    const v = look ? (look as any)[k] : null
    return typeof v === 'number' && isFinite(v) ? v : null
  }
  const extra = ['write', 'other'].filter(k => (val(k) ?? 0) > 0)  // the look's own, before the rehearsal
  const keys: string[] = [...STAGES.slice(0, 5), ...extra, ...STAGES.slice(5)]
  const segs = keys.map(k => ({ k, s: val(k), frac: 0 }))
  const sum = total(look, reh) || segs.reduce((a, x) => a + (x.s || 0), 0)
  for (const x of segs) x.frac = sum > 0 && x.s != null ? Math.max(0, x.s) / sum : 0
  return segs
}

/** Look (its own total, else its stages added up) + the rehearsal's total; null when nothing is known. */
export function total(look: Times | null | undefined, reh?: Rehearse | null): number | null {
  let t: number | null = null
  if (look) {
    if (typeof look.total === 'number') t = look.total
    else { const s = Object.entries(look).filter(([k, v]) => k !== 'total' && typeof v === 'number').reduce((a, [, v]) => a + (v as number), 0); t = s || null }
  }
  const r = reh ? (reh.total_s ?? ((reh.plan_s ?? 0) + (reh.rehearse_s ?? 0) || null)) : null
  return t == null && r == null ? null : (t || 0) + (r || 0)
}

/** 3.14 -> "3.1 s", 0.04 -> "0.04 s", null -> "—". */
export function fmtS(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return '—'
  return s < 0.1 ? `${s.toFixed(2)} s` : s < 100 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`
}

/** The slowest logged stage, for the one-line summary ("segment 12.3 s of 46.5 s"). */
export function slowest(segs: Seg[]): Seg | null {
  return segs.filter(x => x.s != null && x.k !== 'other').reduce<Seg | null>((a, x) => (a == null || (x.s as number) > (a.s as number) ? x : a), null)
}
