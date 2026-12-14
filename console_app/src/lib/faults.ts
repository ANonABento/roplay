/* The robot's own faults as alarms on the page (plan console_redesign_1213 M3; server: console/faults.py FaultWatch).
   Pure functions of the server's `faults` message: the chip, what counts as "a fault is active" for the primary action,
   and when the chime sounds. The server keeps the states (ISA-18.2); the page only draws them and sends ack / shelve.

     unack      raised, nobody has seen it        red, flashing, chimes
     acked      seen, still there                 red, steady
     rtn_unack  gone before anyone saw it         amber, listed until acknowledged
   shelved: no flash, no chime until it runs out (the state underneath goes on; a shelved fault still needs clearing). */

export type FaultState = 'unack' | 'acked' | 'rtn_unack' | 'normal'
export interface FaultRec {
  id: string; kind: string; code: number; text: string; prio: 'high' | 'medium' | string; state: FaultState; present: boolean
  source: 'robot' | 'vendor log' | string; first_at: number; raised_at: number; last_at: number; cleared_at: number | null
  count: number; acked_at: number | null; acked_by: string | null; shelved_until: number | null; shelved_by: string | null
  file?: string; level?: string
}
export interface LogScan { at: number; since: number; read: string[]; partial: boolean; err: string | null; dir: string; found: number }
export interface FaultsMsg { t: 'faults'; list: FaultRec[]; history: FaultRec[]; nodata: boolean; data_at: number | null; shelve_min: number[]; log_scan: LogScan | null }

export const CHIME_EVERY_S = 30  // an unacknowledged fault chimes again this often
export const ESCALATE_S = 120  // unacknowledged this long: louder (Q19): the chip pulses, the chime comes every CHIME_LOUD_S
export const CHIME_LOUD_S = 10
export const STATE_WORD: Record<FaultState, string> = { unack: 'NEW', acked: 'ACKED', rtn_unack: 'GONE · not seen', normal: 'normal' }

export const shelved = (r: FaultRec, now: number) => r.shelved_until != null && r.shelved_until > now
/** Unacknowledged and not shelved: what flashes and chimes. */
export const alarming = (r: FaultRec, now: number) => (r.state === 'unack' || r.state === 'rtn_unack') && !shelved(r, now)

/** Is a fault there now (the robot still reports it, shelved or not)? Clear fault is the primary action then. */
export function faultActive(m: FaultsMsg | null | undefined): boolean {
  return !!m && m.list.some(r => r.present)
}

/** A robot fault a person can clear in software (not an e-stop: a person releases that; not a vendor-log line). */
export const clearable = (r: FaultRec) => r.present && r.kind !== 'estop' && r.source === 'robot'

export type ChipLevel = 'none' | 'nodata' | 'gone' | 'acked' | 'alarm' | 'loud'
export interface Chip { level: ChipLevel; text: string; title: string; count: number }
/** The faults chip: the count of what is there or unseen, coloured by the worst state. NoData is never "none". */
export function faultChip(m: FaultsMsg | null | undefined, now: number): Chip {
  if (!m) return { level: 'nodata', text: 'Faults …', title: 'not heard from the robot yet', count: 0 }
  const rows = m.list, alarm = rows.filter(r => alarming(r, now)), present = rows.filter(r => r.present)
  const live = alarm.filter(r => r.present), oldest = live.length ? Math.min(...live.map(r => r.raised_at)) : now  // (a gone one never escalates)
  const level: ChipLevel = alarm.some(r => r.present) ? (now - oldest > ESCALATE_S ? 'loud' : 'alarm')
    : present.length ? 'acked' : alarm.length ? 'gone' : m.nodata ? 'nodata' : 'none'
  const n = rows.length
  const text = level === 'none' ? 'No faults' : level === 'nodata' ? 'Faults: no data'
    : `${n} fault${n > 1 ? 's' : ''}${alarm.length ? ` · ${alarm.length} new` : ''}`
  const title = level === 'nodata' ? 'No report from the robot (robot data off or stale): no data is not "no faults"'
    : level === 'none' ? 'The robot reports no fault' : rows.map(r => `${STATE_WORD[r.state]}: ${r.text}`).join('\n')
  return { level, text, title, count: n }
}

/** Should the chime sound now? On a new alarm at once, then every CHIME_EVERY_S (CHIME_LOUD_S once escalated). */
export function chimeDue(m: FaultsMsg | null | undefined, now: number, lastChime: number | null, lastIds: Set<string>): boolean {
  if (!m) return false
  const alarm = m.list.filter(r => alarming(r, now) && r.present)
  if (!alarm.length) return false
  if (alarm.some(r => !lastIds.has(r.id + ':' + r.count))) return true
  const every = faultChip(m, now).level === 'loud' ? CHIME_LOUD_S : CHIME_EVERY_S
  return lastChime == null || now - lastChime >= every
}
/** The alarm ids a chime has covered (a fault back again has a new count: it chimes again). */
export const alarmIds = (m: FaultsMsg | null | undefined, now: number) =>
  new Set((m?.list || []).filter(r => alarming(r, now) && r.present).map(r => r.id + ':' + r.count))

/** Plain words for a row's age and state. */
export function rowWhen(r: FaultRec, now: number): string {
  const ago = (t: number) => { const s = Math.max(0, now - t); return s < 90 ? `${s.toFixed(0)} s ago` : s < 5400 ? `${(s / 60).toFixed(0)} min ago` : `${(s / 3600).toFixed(1)} h ago` }
  const parts = [r.present ? `since ${ago(r.raised_at)}` : `seen ${ago(r.raised_at)}, gone ${r.cleared_at ? ago(r.cleared_at) : ''}`]
  if (r.count > 1) parts.push(`${r.count}×`)
  if (r.acked_by) parts.push(`acked by ${r.acked_by}`)
  if (shelved(r, now)) parts.push(`shelved ${((r.shelved_until! - now) / 60).toFixed(0)} min more by ${r.shelved_by}`)
  return parts.join(' · ')
}

export const codeText = (c: number) => c > 9 ? '0x' + c.toString(16).toUpperCase() : String(c)
