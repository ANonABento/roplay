/* The speed pill: the joint-speed cap the arm runs under now, from the health message's `speed` (server:
   ramp.Speed.status, which reads the arm process's own live status: roplay/runtime/g2/arm_status.py). Pure
   functions, tested in speed.test.ts. Read-only: nothing here changes a cap. */
import type { Level } from './store'

export interface SpeedRun { file?: string; t?: string | null; speed_cap_rad_s?: number | null; top_speed_rad_s?: number | null; tube_max_mrad?: number | null; clipped_ticks?: number; stops?: number; violations?: string[] }
export interface SpeedClassNow { vel_rad_s?: number | null; accel_rad_s2?: number | null }
export interface Speed {
  cap_rad_s?: number | null; source?: 'arm' | 'profile' | string; profile_cap_rad_s?: number | null
  speed_scale?: number | null; plan_vel_rad_s?: number | null; accel_rad_s2?: number | null
  mode?: 'near' | 'operator' | 'clear' | 'between' | string | null
  classes_now?: Record<string, SpeedClassNow> | null; link_limit_m_s?: number | null
  person?: 'near' | 'clear' | string | null; person_watch?: boolean | null; person_why?: string | null
  operator_only?: boolean | null; lookahead?: { on?: boolean; mode?: string | null; lead_ms?: Record<string, number> } | null
  servo_ceiling_rad_s?: number | null; who?: string | null; pid?: number | null
  speed_classes?: Record<string, SpeedClassNow>; operator_link_speed_m_s?: number | null
  updated_age_s?: number | null; stale?: boolean | null; arm_note?: string | null; last_run?: SpeedRun | null; error?: string
}

const r2 = (x: number | null | undefined) => x == null ? '—' : x.toFixed(2)
export const CLASSES = ['transit', 'approach', 'contact'] as const
export const MODE_TEXT: Record<string, string> = { near: 'NEAR', operator: 'OPERATOR', clear: 'CLEAR', between: 'SLOWING' }

/** "transit 1.00 · approach 0.40 · contact 0.20" (rad/s each class may run now). */
export function classLine(c: Record<string, SpeedClassNow> | null | undefined, short = false): string {
  if (!c) return ''
  return CLASSES.filter(n => c[n]?.vel_rad_s != null).map(n => `${short ? n[0] : n} ${r2(c[n]!.vel_rad_s)}`).join(short ? ' / ' : ' · ')
}

/** {text, sub, level, title} for the pill. From the arm: its mode and the cap it may use now (never lower), the class
 *  speeds, the person watch or that none runs. Without an arm process: the profile's NEAR cap, saying so. warn: the
 *  operator-only flag (fast, only the operator near), the envelope on its way, a moving arm's status stale, or the
 *  watch seeing someone near while the mode says clear; bad: no cap known. */
export function speedView(s: Speed | null | undefined, ageNow?: number | null): { text: string; sub: string; level: Level; title: string } {
  if (!s || s.error || s.cap_rad_s == null) return { text: 'cap ?', sub: s?.error ? 'error' : 'no data', level: 'bad', title: s?.error ? `Speed status: ${s.error}` : 'No speed status from the console yet' }
  const L = s.last_run
  const last = L ? `Last real run (${L.file || '?'}${L.t ? ', ' + L.t : ''}): top ${r2(L.top_speed_rad_s)} of ${r2(L.speed_cap_rad_s)} rad/s, tube max ${L.tube_max_mrad ?? '—'} mrad, ${L.clipped_ticks ?? 0} clipped, ${L.stops ?? 0} stops` : 'No real run logged yet'
  const plans = `Plans run at most ${r2(s.plan_vel_rad_s)} rad/s of the NEAR cap (vel_margin x speed_scale ${s.speed_scale ?? '—'})`
  if (s.source !== 'arm') {
    return {
      text: `cap ${r2(s.cap_rad_s)}`, sub: 'no arm running' + (s.speed_scale != null && s.speed_scale !== 1 ? ` · scale ${s.speed_scale}` : ''), level: 'ok',
      title: [`No arm process is publishing its speed: ${s.arm_note || 'no real-arm session'}.`,
        `A new one starts at the profile's NEAR cap, ${r2(s.profile_cap_rad_s)} rad/s (control.max_joint_vel_rad_s), every class under it`,
        `unless it is started with ROPLAY_OPERATOR_ONLY=1 (then the class speeds: ${classLine(s.speed_classes) || '—'} rad/s).`,
        plans, last].join('\n'),
    }
  }
  const age = ageNow ?? s.updated_age_s ?? null
  const mode = s.mode || 'near', M = MODE_TEXT[mode] || mode.toUpperCase()
  const mismatch = s.person_watch && s.person === 'near' && mode === 'clear'
  const fast = mode === 'operator' || mode === 'between'
  const level: Level = s.stale || mismatch || fast ? 'warn' : 'ok'
  const watch = s.person_watch ? `person ${s.person || '?'}` : 'no person watch'
  const cls = classLine(s.classes_now, true)
  const allAtCap = CLASSES.every(n => s.classes_now?.[n]?.vel_rad_s == null || s.classes_now[n]!.vel_rad_s! >= (s.cap_rad_s ?? 0) - 1e-9 || n === 'contact')
  const sub = mode === 'near' && !s.person_watch ? 'no person watch: always people-near'
    : [allAtCap ? '' : cls, watch].filter(Boolean).join(' · ')
  const title = [
    `${M}: the arm may run up to ${r2(s.cap_rad_s)} rad/s now (${s.who || 'the arm process'}${s.pid ? ', pid ' + s.pid : ''}, its own live status)`,
    `Each class now: ${classLine(s.classes_now) || '—'} rad/s; link points <= ${s.link_limit_m_s ?? '—'} m/s`,
    mode === 'operator' ? 'OPERATOR-ONLY session flag (ROPLAY_OPERATOR_ONLY=1): only the operator at the e-stop may be near the robot' : '',
    `Person watch: ${s.person_watch ? (s.person || '?') + (s.person_why ? ' (' + s.person_why + ')' : '') : (s.person_why || 'none: always people-near')}`,
    `Lookahead: ${s.lookahead?.on ? `on (${s.lookahead.mode || '?'})` : 'off'}`,
    s.servo_ceiling_rad_s != null ? `The Servo's ceiling on this stream: ${r2(s.servo_ceiling_rad_s)} rad/s` : '',
    age != null ? `Status ${age < 10 ? age.toFixed(1) : Math.round(age)} s old${s.stale ? ' (STALE: it said moving and stopped writing)' : ' (written at 4 Hz while moving, else on each change)'}` : '',
    mismatch ? 'WARNING: the person watch says near but the mode is clear' : '',
    plans, last,
  ].filter(Boolean).join('\n')
  return { text: `${M} ${r2(s.cap_rad_s)}`, sub, level, title }
}
