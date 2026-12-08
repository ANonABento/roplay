/* The real arm, live: what its process publishes (roplay/runtime/g2/arm_status.py, sent on /ws as {"t": "arm"} at up
   to 4 Hz while it moves): the tracking strip (tube, gap to plan, speed against the cap, clipped ticks, the speed class
   the plan runs now, lookahead lead) and the hand (held / empty, the last grip, the in-hand check, the contact watch).
   Pure functions, tested in arm.test.ts. Read-only. */
import type { Level } from './store'

export interface ArmTracking {
  moving?: boolean; streaming?: boolean; held?: boolean; class?: string | null
  tube_rad?: number | null; tube_now_mrad?: number | null; tube_max_mrad?: number | null
  plan_gap_now_mrad?: number | null; plan_gap_max_mrad?: number | null
  speed_now_rad_s?: number | null; top_speed_rad_s?: number | null; req_top_speed_rad_s?: number | null; cap_top_rad_s?: number | null
  clipped_ticks?: number; checked?: number; refused?: number; last_refused?: string | null; stops?: number; rejoins?: number
}
export interface ArmGrip { item?: string; grip?: string; result?: string; gap_m?: number | null; item_width_m?: number | null; in_hand_seen?: boolean | null; stall_warning?: string | null; t?: number }
export interface ArmHand {
  holding?: string | null; holding_arm?: string | null; activity?: string; last_grip?: ArmGrip | null
  in_hand_check?: { on?: boolean; last?: { t?: number; held?: boolean; error?: string; [k: string]: unknown } | null }
  contact?: { on?: boolean; now_would_stop_ticks?: number; now_track_max_mrad?: number | null; now_first?: { why?: string } | null
    moves?: number; moves_would_stop?: number; last_alarm?: { what?: string; ticks?: number; first?: { why?: string; t?: number } | null; move?: number } | null }
}
export interface ArmLive {
  t?: number; pid?: number; who?: string; age_s?: number | null; alive?: boolean | null; moving_stale?: boolean; error?: string
  speed?: { mode?: string; cap_rad_s?: number | null; classes?: Record<string, { vel_rad_s?: number | null }> }
  lookahead?: { on?: boolean; mode?: string | null; lead_now_mrad?: number | null; lead_max_mrad?: number | null; lead_ms?: Record<string, number>; frozen?: boolean; source?: string }
  tracking?: ArmTracking; hand?: ArmHand
}

export type Row = { k: string; label: string; value: string; level: Level; frac?: number | null; title?: string }

const f1 = (x: number | null | undefined) => x == null ? '—' : x.toFixed(1)
const f2 = (x: number | null | undefined) => x == null ? '—' : x.toFixed(2)
const clamp01 = (x: number) => Math.max(0, Math.min(1, x))

/** The arm's state in a word: moving / held (gate PAUSE) / between moves / idle / ended / none. */
export function armState(a: ArmLive | null | undefined): { word: string; level: Level; title: string } {
  if (!a) return { word: 'no arm', level: 'ok', title: 'No arm process publishing (no real-arm session; the twin publishes nothing)' }
  if (a.error) return { word: 'status error', level: 'warn', title: a.error }
  if (a.alive === false) return { word: 'ended', level: 'ok', title: `The arm process (pid ${a.pid}) has ended` }
  const T = a.tracking || {}
  if (T.moving && a.moving_stale) return { word: 'between moves', level: 'ok', title: `Last tick ${f1(a.age_s)} s ago: a gripper, a look, or the next plan` }
  if (T.moving && T.held) return { word: 'held (PAUSE)', level: 'warn', title: 'The gate holds the arm where it is; RESUME carries the move on' }
  if (T.moving) return { word: 'moving', level: 'ok', title: 'Streaming at 100 Hz; this status at 4 Hz' }
  return { word: 'idle', level: 'ok', title: 'Not streaming' }
}

/** The tracking strip, one row each. Levels: the tube past half its radius warns, past 80 % is bad (the arm stops at
 *  100 %); a speed over the cap is bad (it can't happen: the check refuses); clipped ticks and a refusal warn / bad. */
export function trackRows(a: ArmLive): Row[] {
  const T = a.tracking || {}, cap = a.speed?.cap_rad_s ?? null, L = a.lookahead || {}
  const rows: Row[] = []
  const tubeR = T.tube_rad != null ? T.tube_rad * 1e3 : null
  if (tubeR != null) {
    const fr = (T.tube_now_mrad ?? 0) / tubeR, frMax = (T.tube_max_mrad ?? 0) / tubeR
    rows.push({ k: 'tube', label: 'Tube', value: `${f1(T.tube_now_mrad)} of ${tubeR.toFixed(0)} mrad · worst ${f1(T.tube_max_mrad)}`, frac: clamp01(fr),
      level: Math.max(fr, frMax) >= 0.8 ? 'bad' : Math.max(fr, frMax) >= 0.5 ? 'warn' : 'ok',
      title: 'How far the command is from the nearest rehearsed pose (worst joint). At the tube radius the arm is refused and stops.' })
  } else rows.push({ k: 'tube', label: 'Tube', value: 'none (not on a rehearsed path)', level: 'ok', frac: null })
  rows.push({ k: 'gap', label: 'Gap to plan', value: `${f1(T.plan_gap_now_mrad)} mrad · worst ${f1(T.plan_gap_max_mrad)}`, level: (T.plan_gap_max_mrad ?? 0) > 20 ? 'warn' : 'ok',
    frac: null, title: 'How far the command is from the planned samples (after a RESUME, the ease-in); 0 on the plan' })
  const sp = T.speed_now_rad_s ?? 0, top = T.top_speed_rad_s ?? 0
  rows.push({ k: 'speed', label: 'Speed', value: `${f2(T.moving ? sp : 0)} of ${f2(cap)} rad/s · top ${f2(top)}`, frac: cap ? clamp01(sp / cap) : null,
    level: cap != null && top > cap * 1.01 + 1e-6 ? 'bad' : 'ok', title: 'Fastest joint this tick, against the cap in force; top: the run\'s fastest commanded' })
  rows.push({ k: 'class', label: 'Speed class', value: T.class ? `${T.class}${a.speed?.classes?.[T.class]?.vel_rad_s != null ? ` (≤ ${f2(a.speed.classes[T.class].vel_rad_s)} rad/s)` : ''}` : T.moving ? '— (a rehearsed replay or a line: not class-timed)' : '—',
    level: 'ok', title: 'The class the plan times the samples going out now with (transit / approach / contact)' })
  rows.push({ k: 'clipped', label: 'Clipped ticks', value: String(T.clipped_ticks ?? 0), level: (T.clipped_ticks ?? 0) > 0 ? 'warn' : 'ok',
    title: 'Ticks the Servo had to shorten (after a RESUME: the ease-in; otherwise worth a look)' })
  rows.push({ k: 'lead', label: 'Lookahead', value: L.on ? `lead ${f1(L.lead_now_mrad)} mrad · worst ${f1(L.lead_max_mrad)}${leadMs(L.lead_ms)}` : 'off', level: 'ok',
    title: L.on ? `Commands sent ahead of the plan by the arm's lag (${L.mode}; ${L.source || ''}${L.frozen ? ', frozen' : ''})` : 'Commands go out on the plan' })
  rows.push({ k: 'refused', label: 'Refused', value: T.refused ? `${T.refused} · ${T.last_refused || ''}` : `0 of ${T.checked ?? 0} checked`, level: T.refused ? 'bad' : 'ok' })
  return rows
}

function leadMs(m?: Record<string, number>): string {
  if (!m) return ''
  const v = Object.values(m)
  if (!v.length) return ''
  const lo = Math.min(...v), hi = Math.max(...v)
  return lo === hi ? ` · ${lo.toFixed(0)} ms` : ` · ${lo.toFixed(0)}–${hi.toFixed(0)} ms per joint`
}

/** The hand: what the skills believe it holds, the last grip, the in-hand check, the contact watch's alarm. */
export function handRows(a: ArmLive): Row[] {
  const H = a.hand || {}, rows: Row[] = []
  rows.push({ k: 'holding', label: 'Hand', value: H.holding ? `holding ${H.holding}${H.holding_arm ? ` (${H.holding_arm})` : ''}` : H.holding === null ? 'empty' : '—',
    level: 'ok', title: 'What the skills believe: the fingers stalled on the item at the close (end_effector.is_holding), or the in-hand check saw it' })
  const g = H.last_grip
  if (g) rows.push({ k: 'grip', label: 'Last grip', value: `${g.item} · ${g.grip || '?'} · ${g.result}${g.gap_m != null ? ` · gap ${(g.gap_m * 1e3).toFixed(0)} mm` : ''}${g.item_width_m != null ? ` (item ${(g.item_width_m * 1e3).toFixed(0)})` : ''}`,
    level: g.result === 'held' ? (g.stall_warning ? 'warn' : 'ok') : 'bad', title: g.stall_warning || undefined })
  const ih = H.in_hand_check
  if (ih) rows.push({ k: 'inhand', label: 'In-hand check', value: !ih.on ? 'off (ROPLAY_IN_HAND)' : ih.last ? (ih.last.error ? `failed: ${ih.last.error}` : ih.last.held ? 'saw it in the hand' : 'hand empty') : 'not run yet',
    level: ih.last?.error ? 'warn' : 'ok' })
  const c = H.contact
  if (c) {
    if (!c.on) rows.push({ k: 'contact', label: 'Contact watch', value: 'off', level: 'ok' })
    else if ((c.now_would_stop_ticks ?? 0) > 0) rows.push({ k: 'contact', label: 'Contact watch', value: `WOULD HAVE STOPPED: ${c.now_would_stop_ticks} ticks this move${c.now_first?.why ? ' · ' + c.now_first.why : ''}`, level: 'warn',
      title: 'Logging only: the arm was not stopped. Measured joints or effort left the lag model of the commands' })
    else rows.push({ k: 'contact', label: 'Contact watch', value: c.last_alarm ? `quiet now · ${c.moves_would_stop} of ${c.moves} moves would have stopped (last: move ${c.last_alarm.move}, ${c.last_alarm.what}${c.last_alarm.first?.why ? ', ' + c.last_alarm.first.why : ''})` : `quiet · ${c.moves ?? 0} moves`,
      level: c.moves_would_stop ? 'warn' : 'ok', title: 'Logging only (contact_watch): whether a contact check would have stopped the arm' })
  }
  return rows
}
