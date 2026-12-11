/* Sight: what the robot's glances saw and did (the voice log's "[voice] sight {...}" lines, roplay.orchestrator.sight).
   A glance is a brain turn triggered by sight: its answer is a line and/or a gesture (act), or nothing. It happens
   when something changed within R of the robot since the last glance (the near gate), at most once per gap; skipped
   ones carry the reason ("nothing changed nearby", "busy: speaking", "cooldown", ...). The glance uses the head only
   when nobody else does and it is still (roplay.social.head_owner): "head in use: <who>" (with the holder and how long
   it has held the head), "head moving", "head moved", "head settling". Pure helpers: the conversation's marker and
   the panel's rows. */

export interface SightRec {
  sight: 'glance' | 'skip' | 'note' | string
  t?: number; wall?: number; ts?: string
  why?: string                 // glance: "near change"; skip: the reason ("nothing changed nearby", "busy: ...", "cooldown")
  answer?: 'acted' | 'nothing' | string
  said?: string; calls?: string[]; seen?: string; raw?: string; dropped?: string[]
  frames?: string[]            // the strip's small copies, relative to the console's data/sight folder
  frames_t?: number[]
  latency_ms?: number          // the decision's own time, measured where it ran
  est_ms?: number              // a twin run's stand-in: the estimated time on the robot (the twin's clock used it)
  near?: number                // the share of the view within R (the near gate)
  change?: number              // the share of the view that changed nearby since the last glance
  person?: boolean; people?: number  // pose-era lines (before the near gate): who was in view
  n?: number; since?: number   // skip: how many slots in this run
  holder?: string; held_s?: number  // skip "head in use: <who>": who holds the head, for how long (s) at this line
  speed?: number               // skip "head moving": the head's speed (rad/s)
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

/** A skip because the head was not the glance's (held by a task or action, moving, settling). */
export const headSkip = (r: SightRec) => r.sight === 'skip' && (r.why || '').startsWith('head')

/** A skipped glance's reason as the panel says it ("skipped: head in use: the eyes' look, 4.0 s ×12"). */
export function skipText(r: SightRec): string {
  const why = r.why || '?'
  const held = r.held_s != null && r.holder ? `, ${r.held_s.toFixed(1)} s` : ''
  return `skipped: ${why}${held}` + (r.n && r.n > 1 ? ` ×${r.n}` : '')
}

/** "near change" (or a pose-era "period" / "trigger: hand_up") -> a short chip label. */
export function startedBy(why?: string): string {
  if (!why) return ''
  return why.startsWith('trigger: ') ? why.slice(9).replace(/_/g, ' ') : why
}

const pct = (x: number) => `${(x * 100).toFixed(1)}%`
/** What the gate saw: "near 23.4% · changed 0.8%" (pose-era lines: "2 in view" / "nobody in view"). */
export function gateText(r: SightRec): string {
  const parts: string[] = []
  if (r.near != null) parts.push(`near ${pct(r.near)}`)
  else if (r.person != null) parts.push(r.person ? `${r.people ?? 1} in view` : 'nobody in view')
  if (r.change != null) parts.push(`changed ${pct(r.change)}`)
  return parts.join(' · ')
}

const sec = (ms: number) => ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`
/** The glance's time: measured, or (a twin run) the estimate the twin used and what it took here. */
export function timeText(r: SightRec): string {
  if (r.est_ms != null) return `${sec(r.est_ms)} est.` + (r.latency_ms != null ? ` (${sec(r.latency_ms)} here)` : '')
  return r.latency_ms != null ? sec(r.latency_ms) : ''
}

export const frameUrl = (f: string) => '/sight/' + f.split('/').map(encodeURIComponent).join('/')
