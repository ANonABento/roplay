/* The read-outs' one line about the arm (pure, tested in logic.test.ts). */
import type { ArmLive } from '../lib/arm'

export interface ArmLine { speed: string; cap: string; speedLevel: '' | 'warn' | 'bad'; tube: string; tubeR: string; tubeLevel: '' | 'warn' | 'bad'; refused: number; title: string }
/** The fastest joint against the cap in force, the tube against its radius (half warns, 80 % is bad, as the arm's own
 *  strip), and commands refused this session (the arm's checks + the session's violations). */
export function armLine(arm: ArmLive | null | undefined, sess: { violations?: number } | null | undefined): ArmLine {
  const T = arm && arm.alive !== false ? arm.tracking : undefined, cap = arm?.speed?.cap_rad_s ?? null
  const v = T?.moving ? T.speed_now_rad_s ?? 0 : 0, tube = T?.tube_now_mrad ?? null, R = T?.tube_rad != null ? T.tube_rad * 1000 : null
  const refused = (T?.refused ?? 0) + (sess?.violations ?? 0)
  const fs = cap ? v / cap : 0, ft = tube != null && R ? tube / R : 0
  const n = (x: number | null, d: number) => x == null ? '—' : x.toFixed(d)
  return {
    speed: T ? v.toFixed(2) : '—', cap: n(cap, 2), speedLevel: fs > 1.01 ? 'bad' : fs > 0.9 ? 'warn' : '',
    tube: n(tube, 0), tubeR: n(R, 0), tubeLevel: ft > 0.8 ? 'bad' : ft > 0.5 ? 'warn' : '',
    refused,
    title: `Fastest joint now ${T ? v.toFixed(2) : '—'} of the ${n(cap, 2)} rad/s cap (${arm?.speed?.mode || '—'}) · ${n(tube, 1)} of ${n(R, 0)} mrad from the rehearsed path (at the radius the arm stops) · ${refused} commands refused`,
  }
}
