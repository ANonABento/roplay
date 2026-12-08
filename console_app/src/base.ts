/* The base's readiness to drive, from the robot's power report (feed.py power.base = g2base.readiness: the same
   read-only check every base move runs first; docs/research/base_motion_debug_1208.md). Pure: base.test.ts.
   bad: a dead chassis (chassis_error, a power rail off) or a nav task stuck cancelling (6: refuses every move);
   ok when only the charger keeps it parked (demo 1 doesn't drive). The pedal fault is shown as info only. */
import type { Level } from './store'

export interface BaseReady { ready?: boolean; why?: string[]; task?: { id: number; state: number; type: number; name: string } | null;
  chassis_error?: number | null; rails?: Record<string, number | null>; plug?: number | null; pedal_fault?: number | null }

export function baseItem(b: BaseReady | null | undefined): [string, Level, string] | null {
  if (!b || b.ready == null) return null
  const t = b.task, r = Object.values(b.rails || {}), on = r.filter(v => v === 1).length
  const facts = [t ? `task ${t.state} ${t.name}` : 'task ?', `chassis_error ${b.chassis_error ?? '?'}`,
    `rails ${on}/${r.length || 4} on`, b.plug === 0 ? 'charger out' : b.plug === 1 ? 'charger in' : 'charger ?']
  if (b.pedal_fault) facts.push(`pedal fault ${b.pedal_fault} (info)`)
  if (b.ready) return ['Base', 'ok', 'ready to drive · ' + facts.join(' · ')]
  const why = b.why || [], dead = !!b.chassis_error || r.some(v => v === 0) || t?.state === 6
  const level: Level = dead ? 'bad' : why.length === 1 && b.plug === 1 ? 'ok' : 'warn'
  return ['Base', level, `won't drive: ${why[0] || '?'}${why.length > 1 ? ` (+${why.length - 1})` : ''} · ` + facts.join(' · ')]
}
