/* The robot's own faults as alarms on the page (plan console_redesign_1213 M3; server: console/faults.py FaultWatch).
   Pure functions of the server's `faults` message: the chip, what counts as "a fault is active" for the primary action,
   and when the chime sounds. The server keeps the states (ISA-18.2); the page only draws them and sends ack / shelve.

     unack      raised, nobody has seen it        red, flashing, chimes
     acked      seen, still there                 red, steady
     rtn_unack  gone before anyone saw it         amber, listed until acknowledged
   shelved: no flash, no chime until it runs out (the state underneath goes on; a shelved fault still needs clearing). */

export type FaultState = 'unack' | 'acked' | 'rtn_unack' | 'normal'
export interface FaultRec {
  // hex: the code exactly (a 64-bit vendor code is past what a JS number holds)
  id: string; kind: string; code: number; hex?: string; text: string; prio: 'high' | 'medium' | string; state: FaultState; present: boolean
  source: 'robot' | 'vendor log' | string; first_at: number; raised_at: number; last_at: number; cleared_at: number | null
  count: number; acked_at: number | null; acked_by: string | null; shelved_until: number | null; shelved_by: string | null
  file?: string; level?: string
}
export interface LogScan { at: number; since: number; read: string[]; partial: boolean; err: string | null; dir: string; found: number }
/** One step of the guided clear (fault_clear.py STEP lines), as it ran. */
export interface ClearStep { id: string; label: string; state: 'running' | 'ok' | 'fail' | 'skip' | string; detail: string; at: number; read?: { id: string; text: string; kind: string }[] }
export interface ClearRun { state: 'running' | 'done' | 'failed' | 'refused'; by: string; at: number; ended?: number; steps: ClearStep[]; result: { ok: boolean; why: string; left?: { text: string }[] } | null }
export interface FaultsMsg { t: 'faults'; list: FaultRec[]; history: FaultRec[]; nodata: boolean; data_at: number | null; nodata_s?: number; shelve_min: number[]; log_scan: LogScan | null; clear?: ClearRun | null }

export const NODATA_S = 3  // s: the server's faults.NODATA_S (its message carries its own, nodata_s)
/** The fault list as fresh as the page can tell (polish 12-14 #3). The server pushes the list only on a change; its last
 *  robot report also rides the 1 Hz health message (`faults_at`). A report older than NoData's threshold is NO DATA --
 *  never "no fault", never "live". */
export function freshFaults(m: FaultsMsg | null | undefined, healthAt: number | null | undefined, now: number): FaultsMsg | null {
  if (!m) return null
  const at = Math.max(m.data_at ?? -Infinity, healthAt ?? -Infinity), known = Number.isFinite(at)
  const stale = !known || now - at > (m.nodata_s ?? NODATA_S)
  return { ...m, data_at: known ? at : null, nodata: m.nodata || stale }
}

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

export const codeText = (r: Pick<FaultRec, 'code' | 'hex'>) => r.hex ? '0x' + r.hex.slice(2).toUpperCase() : r.code > 9 ? '0x' + r.code.toString(16).toUpperCase() : String(r.code)

/* ---- the guided Clear fault (M4; server: faultdesk.clear_block + fault_clear.py). The page shows the interlocks as a
   checklist and offers the hold only when they read true; the robot checks every one again, twice. */
export const CLEAR_HOLD_MS = 1000  // the hold that runs it (as every robot-changing button: the 1 s hold is the confirmation)
export interface ClearCheck { id: 'control' | 'stop' | 'idle' | 'data' | 'estop' | 'fault'; ok: boolean; text: string }
export interface ClearInput { gate: [string, string] | null | undefined; lost: boolean; mine: boolean; owner?: { kind: string; label: string } | null; homing?: string | null; faults: FaultsMsg | null }
export function clearChecks(s: ClearInput): ClearCheck[] {
  const m = s.faults, held = (m?.list || []).filter(r => r.present && r.kind === 'estop'), todo = (m?.list || []).filter(clearable)
  const stop = !!s.gate && s.gate[0] === 'stop', busy = s.homing || (s.owner && s.owner.kind !== 'none' ? s.owner.label : null)
  return [
    { id: 'control', ok: s.mine && !s.lost, text: s.lost ? 'no link to the robot' : s.mine ? 'this page has control' : 'another page has control: take it (control chip)' },
    { id: 'stop', ok: stop, text: stop ? 'the gate is at STOP' : 'press STOP first: a clear must not let a waiting task move on' },
    { id: 'idle', ok: !busy, text: busy ? `wait: ${busy}` : 'nothing holds the arm' },
    { id: 'data', ok: !!m && !m.nodata, text: m && !m.nodata ? 'the robot is reporting (fresh)' : 'no fresh robot report: open Live (robot data)' },
    { id: 'estop', ok: !held.length, text: held.length ? held.map(r => r.text).join(', ') + ' pressed: release it (a person)' : 'no e-stop pressed' },
    { id: 'fault', ok: todo.length > 0, text: todo.length ? `${todo.length} fault(s) to clear` : 'the robot reports nothing to clear' },
  ]
}
export const clearReady = (c: ClearCheck[]) => c.every(x => x.ok)
