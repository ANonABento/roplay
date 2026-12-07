/* The speed pill: the active joint-speed cap and the person watch, from the health message's `speed`
   (server: ramp.Speed.status). Pure functions, tested in speed.test.ts. Read-only: nothing here changes a cap. */
import type { Level } from './store'

export interface SpeedRun { file?: string; t?: string | null; speed_cap_rad_s?: number | null; top_speed_rad_s?: number | null; tube_max_mrad?: number | null; clipped_ticks?: number; stops?: number; violations?: string[] }
export interface Speed {
  cap_rad_s?: number | null; source?: 'profile' | 'speed status' | string; profile_cap_rad_s?: number | null
  speed_scale?: number | null; plan_vel_rad_s?: number | null; accel_rad_s2?: number | null
  mode?: 'near' | 'clear' | string | null; mode_cap_rad_s?: number | null
  person?: 'near' | 'clear' | 'unknown' | string | null; person_detail?: Record<string, unknown> | null
  updated_age_s?: number | null; stale?: boolean | null; last_run?: SpeedRun | null; error?: string
}

const r2 = (x: number | null | undefined) => x == null ? '—' : x.toFixed(2)

/** {text, sub, level, title} for the pill. warn: the mode / person status is stale, or the person is near
 * while the cap says clear; bad: no cap known. */
export function speedView(s: Speed | null | undefined, ageNow?: number | null): { text: string; sub: string; level: Level; title: string } {
  if (!s || s.error || s.cap_rad_s == null) return { text: 'cap ?', sub: s?.error ? 'error' : 'no data', level: 'bad', title: s?.error ? `Speed status: ${s.error}` : 'No speed status from the console yet' }
  const age = ageNow ?? s.updated_age_s ?? null
  const stale = age != null ? age > 2 : !!s.stale
  const mode = s.mode ? s.mode : null
  const person = s.person || null
  const parts: string[] = []
  if (mode) parts.push(mode)
  if (person) parts.push('person ' + person)
  if (age != null) parts.push(age < 10 ? `${age.toFixed(1)} s ago` : `${Math.round(age)} s ago`)
  const sub = parts.length ? parts.join(' · ') : (s.speed_scale != null && s.speed_scale !== 1 ? `profile · scale ${s.speed_scale}` : 'profile')
  const mismatch = person === 'near' && mode === 'clear'
  const level: Level = stale || mismatch ? 'warn' : 'ok'
  const L = s.last_run
  const title = [
    `Joint-speed cap now: ${r2(s.cap_rad_s)} rad/s (${s.source === 'speed status' ? 'the two-cap mode\'s status file' : 'the robot profile: control.max_joint_vel_rad_s'})`,
    `Profile cap ${r2(s.profile_cap_rad_s)} rad/s; plans run at most ${r2(s.plan_vel_rad_s)} rad/s (vel_margin x speed_scale ${s.speed_scale ?? '—'}), accel ${s.accel_rad_s2 ?? '—'} rad/s²`,
    mode ? `Mode: ${mode}${s.mode_cap_rad_s != null ? ` (${r2(s.mode_cap_rad_s)} rad/s)` : ''}` : 'Mode: none (one cap; the near / clear mode isn\'t running)',
    `Person watch: ${person || 'not reported'}${age != null ? `, updated ${age.toFixed(1)} s ago${stale ? ' (STALE)' : ''}` : ''}`,
    mismatch ? 'WARNING: the person watch says near but the mode is clear' : '',
    L ? `Last real run (${L.file || '?'}${L.t ? ', ' + L.t : ''}): top ${r2(L.top_speed_rad_s)} of ${r2(L.speed_cap_rad_s)} rad/s, tube max ${L.tube_max_mrad ?? '—'} mrad, ${L.clipped_ticks ?? 0} clipped, ${L.stops ?? 0} stops` : 'No real run logged yet',
  ].filter(Boolean).join('\n')
  return { text: `cap ${r2(s.cap_rad_s)}`, sub, level, title }
}
