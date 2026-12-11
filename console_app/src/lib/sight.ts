/* Sight: what the robot's glances saw and did (the voice log's "[voice] sight {...}" lines, roplay.orchestrator.sight).
   A glance is a brain turn triggered by sight: its answer is a line and/or a gesture (act), or nothing. Skipped glances
   carry the reason (busy, no person, no change, ...). Pure helpers: the conversation's marker and the panel's rows. */

export interface SightRec {
  sight: 'glance' | 'skip' | 'note' | string
  t?: number; wall?: number; ts?: string
  why?: string                 // glance: "period" / "trigger: hand_up"; skip: the reason
  answer?: 'acted' | 'nothing' | string
  said?: string; calls?: string[]; seen?: string; raw?: string; dropped?: string[]
  frames?: string[]            // the strip's small copies, relative to the console's data/sight folder
  frames_t?: number[]
  latency_ms?: number          // the decision's own time, measured where it ran
  est_ms?: number              // a twin run's stand-in: the estimated time on the robot (the twin's clock used it)
  person?: boolean; people?: number; change?: number
  n?: number; since?: number   // skip: how many slots in this run
  note?: string
}

/** "act(clip=wave)" -> "wave"; any other call as written. */
export function gestureOf(call: string): string {
  const m = /^act\(clip=([\w-]+)\)$/.exec(call.trim())
  return m ? m[1] : call
}

/** What the robot did, in a few words: "Hello there!" + wave / wave / nothing. */
export function didText(r: SightRec): string {
  const parts: string[] = []
  if (r.said) parts.push(`"${r.said}"`)
  for (const c of r.calls || []) parts.push(gestureOf(c))
  return parts.length ? parts.join(' + ') : 'nothing'
}

/** The conversation's inline marker for a glance that led to something: "saw: two people waving → "Hi!" + wave". */
export function sightMarker(r: SightRec): string | null {
  if (r.sight !== 'glance' || r.answer !== 'acted') return null
  return `${r.seen || 'something'} → ${didText(r)}`
}

/** A skipped glance's reason as the panel says it. */
export function skipText(r: SightRec): string {
  const why = r.why || '?'
  return `skipped: ${why}` + (r.n && r.n > 1 ? ` ×${r.n}` : '')
}

/** "period" / "trigger: hand_up" -> a short chip label. */
export function startedBy(why?: string): string {
  if (!why) return ''
  return why.startsWith('trigger: ') ? why.slice(9).replace(/_/g, ' ') : why
}

const sec = (ms: number) => ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`
/** The glance's time: measured, or (a twin run) the estimate the twin used and what it took here. */
export function timeText(r: SightRec): string {
  if (r.est_ms != null) return `${sec(r.est_ms)} est.` + (r.latency_ms != null ? ` (${sec(r.latency_ms)} here)` : '')
  return r.latency_ms != null ? sec(r.latency_ms) : ''
}

export const frameUrl = (f: string) => '/sight/' + f.split('/').map(encodeURIComponent).join('/')
