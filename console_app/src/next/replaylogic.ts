/* Replay's time: a recorded session's voice-log lines, looks and picks on one clock (epoch s, the robot's wall clock as
   the console reads its logs), what has happened by a scrubber time, and the marks on the scrubber. Pure, tested in
   next.test.ts. */
import type { LogLine } from '../conv'
import { toolName, toolTone } from '../tools'

/** The lines logged up to time t (a line without a time -- a traceback's body -- goes with the line before it). */
export function linesUpTo<T extends { at?: number | null }>(lines: T[], t: number): T[] {
  const out: T[] = []
  for (const l of lines) {
    if (l.at != null && l.at > t) break
    out.push(l)
  }
  return out
}

export type EventKind = 'heard' | 'reply' | 'tool' | 'look' | 'pick' | 'barge' | 'error'
export interface TimeEvent { at: number; kind: EventKind; text: string; ok?: boolean | null; ref?: string }

/** The scrubber's marks: what the customer said, the robot's replies, tool ends, looks, picks, barge-ins, errors. */
export function eventsOf(lines: LogLine[], looks: { stamp: string; at: number | null }[], picks: { name: string; at: number | null; ok?: boolean | null; item?: string | null }[]): TimeEvent[] {
  const ev: TimeEvent[] = []
  for (const l of lines) {
    const e = l.ev, at = l.at
    if (at == null) continue
    if (l.lvl === 'error') { ev.push({ at, kind: 'error', text: l.msg }); continue }
    if (!e) continue
    if (e.k === 'heard' && e.text) ev.push({ at, kind: 'heard', text: e.text })
    else if ((e.k === 'reply' || e.k === 'greet') && e.text) ev.push({ at, kind: 'reply', text: e.text })
    else if (e.k === 'tool' && e.state !== 'start' && e.state !== 'progress') ev.push({ at, kind: 'tool', text: `${toolName(e.what || 'tool')} ${e.state === 'refused' ? 'refused' : e.status || ''}`.trim(), ok: e.state === 'end' && toolTone(e.status) === 'ok' })
    else if (e.k === 'cut' || e.k === 'barge') ev.push({ at, kind: 'barge', text: e.msg || 'barge-in' })
  }
  for (const k of looks) if (k.at != null) ev.push({ at: k.at, kind: 'look', text: `look ${k.stamp}`, ref: k.stamp })
  for (const p of picks) if (p.at != null) ev.push({ at: p.at, kind: 'pick', text: `${p.item || 'pick'} ${p.ok ? 'PASS' : p.ok === false ? 'FAIL' : ''}`.trim(), ok: p.ok ?? null, ref: p.name })
  return ev.sort((a, b) => a.at - b.at)
}

/** The event nearest to t within `within` seconds (for snapping the scrubber), or null. */
export function nearestEvent(ev: TimeEvent[], t: number, within: number): TimeEvent | null {
  let best: TimeEvent | null = null
  for (const e of ev) if (Math.abs(e.at - t) <= within && (!best || Math.abs(e.at - t) < Math.abs(best.at - t))) best = e
  return best
}
