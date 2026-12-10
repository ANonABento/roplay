/* The bench's arithmetic, no DOM: speed at a time scale (what binds), the skill list's groups and lines, frame lookup
   for playback, and "is this the run that was rehearsed". Tested in bench.test.ts. */
import type { ClassCaps, Frames, Limit, Obstacle, Rate, RunSpec, SkillRow, SpeedInfo } from './api'

export type LimitName = 'speed' | 'acc' | 'link'
export const LIMITS: [LimitName, string, string][] = [['speed', 'joint speed', 'rad/s'], ['acc', 'acceleration', 'rad/s²'], ['link', 'link speed', 'm/s']]

/** The tape replayed at `timeScale` (x slower than the person's clip) under class `cls`: per limit the planned cap,
 *  what it reaches and the ratio (> 1: over), the one that binds, the duration. As the server re-times it: every
 *  speed / f, every acceleration / f², f = timeScale / the tape's own time scale (roplay/factory/bench/run.py). */
export function speedAt(info: SpeedInfo, cls: ClassCaps, timeScale: number) {
  const f = timeScale / info.time_scale, p = info.peaks
  const vRatio = Math.max(...p.vel.map((v, i) => v / cls.vel[i])) / f
  const lim: Record<LimitName, Limit> = {
    speed: { cap: Math.min(...cls.vel), reached: Math.max(...p.vel) / f, ratio: vRatio },
    acc: { cap: cls.acc, reached: p.acc / f / f, ratio: cls.acc ? p.acc / f / f / cls.acc : null },
    link: { cap: cls.link, reached: p.link == null ? null : p.link / f, ratio: cls.link && p.link != null ? p.link / f / cls.link : null },
  }
  return { limits: lim, binds: binding(lim), over: LIMITS.map(l => l[0]).filter(k => (lim[k].ratio ?? 0) > 1 + 1e-9), duration_s: info.duration_s * f }
}

export function binding(lim: Record<LimitName, Limit>): LimitName | 'none' {
  let best: LimitName | 'none' = 'none', r = 0
  for (const [k] of LIMITS) { const x = lim[k].ratio; if (x != null && x > r) { r = x; best = k } }
  return best
}

/** The list's groups, in this order; a group the registries do not have is left out. */
export const GROUPS = ['gestures', 'planned actions', 'learned actions', 'other skills']
export function groupSkills(rows: SkillRow[], query: string): [string, SkillRow[]][] {
  const q = query.trim().toLowerCase()
  const hit = (r: SkillRow) => !q || [r.id, r.summary, r.speed?.class, r.task].some(s => (s || '').toLowerCase().includes(q))
  const out: [string, SkillRow[]][] = []
  for (const g of [...GROUPS, ...new Set(rows.map(r => r.group).filter(g => !GROUPS.includes(g)))]) {
    const rs = rows.filter(r => (r.group || 'other skills') === g && hit(r))
    if (rs.length) out.push([g, rs])
  }
  return out
}

/** "6/6 · 4/6": the gate's rates in the twin as the register stage wrote them; '' when none. */
export const rateText = (rates: Rate[] | undefined) => (rates || []).filter(r => r.n != null).map(r => `${r.successes}/${r.n}`).join(' · ')
export const shortVersion = (v: string | undefined) => (v || '').split('+')[0].slice(0, 10)

/** The frame at or before time t (binary search), and how far to the next one (0..1). */
export function frameAt(f: Frames, t: number): [number, number] {
  const T = f.time, n = T.length
  if (!n || t <= T[0]) return [0, 0]
  if (t >= T[n - 1]) return [n - 1, 0]
  let lo = 0, hi = n - 1
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid }
  return [lo, (t - T[lo]) / Math.max(1e-9, T[hi] - T[lo])]
}
export function lerpRow(a: number[], b: number[], u: number): number[] { return a.map((x, i) => x + (b[i] - x) * u) }

/** The same run: every setting equal (keys in any order). */
export function sameSpec(a: RunSpec | null | undefined, b: RunSpec | null | undefined): boolean {
  return !!a && !!b && canon(a) === canon(b)
}
function canon(x: unknown): string {
  if (Array.isArray(x)) return '[' + x.map(canon).join(',') + ']'
  if (x && typeof x === 'object') return '{' + Object.keys(x).sort().filter(k => (x as Record<string, unknown>)[k] !== undefined)
    .map(k => JSON.stringify(k) + ':' + canon((x as Record<string, unknown>)[k])).join(',') + '}'
  return JSON.stringify(x ?? null)
}

/** The spec as the server keeps it (its defaults filled in), so "same as rehearsed" compares like with like. */
export function normSpec(s: RunSpec): RunSpec {
  return { skill: s.skill, scene: s.scene, look: s.look ?? null, start: s.start ?? null, seed: s.seed ?? 0, item: s.item ?? null,
    speed_class: s.speed_class || 'near', time_scale: s.time_scale ?? null, params: { ...s.params },
    obstacles: s.obstacles.map(o => ({ name: o.name, x: o.x, y: o.y, z: o.z, size: [...o.size] as [number, number, number] })) }
}

/** A new box's name: the first free "box_<n>" / "pillar_<n>". */
export function freeName(obs: Obstacle[], stem: string): string {
  for (let k = 1; ; k++) if (!obs.some(o => o.name === `${stem}_${k}`)) return `${stem}_${k}`
}

/** The body names in a "a|b" pair (a clearance, a contact, what a refusal was about). */
export function pairNames(pair: string | undefined | null): string[] { return (pair || '').split('|').map(s => s.trim()).filter(Boolean) }
/** The person's boxes among body names: the twin calls an added box obstacle_bench_<name> (spec.py OBSTACLE_PREFIX). */
export const BOX_BODY = /^(?:obstacle_)?bench_(.+)$/
export function boxNames(bodies: string[]): string[] { return bodies.map(b => BOX_BODY.exec(b)?.[1]).filter((x): x is string => !!x) }

export const fmt = (x: number | null | undefined, d = 2) => x == null || !isFinite(x) ? '—' : x.toFixed(d)
export const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))
