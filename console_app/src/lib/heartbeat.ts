/* The dead-man's health (console r3 12-14 item 1), as the robot measured it (roplay/runtime/g2/console/hbwatch.py, on
   the 1 Hz lease message): the last and the worst heartbeat gap of the last minute as the gate counted them, each
   source's own (this page, the other pages, the laptop's helper) and the console's event-loop lag. Shown on the control
   chip and in the Session page's Robot ready, so a gap is seen before START, not after a run stopped. Display only:
   the rule itself is the gate's (motion_gate.py) and the beats are link.ts's; nothing here sends or decides. Pure. */
import type { Level } from './store'

export interface HbGaps {
  last_ms: number | null; worst_ms: number | null; age_ms: number | null
  worst_ago_ms?: number | null  // how long ago the worst gap ended (0: still open)
}
export interface HbRule { every_ms: number; deadman_ms: number; warn_ms: number; window_s: number; page_quiet_ms?: number }
export interface HbHealth {
  gate: HbGaps
  sources: Record<string, HbGaps>
  helper: { counted: boolean } | null  // null: no heartbeat helper connected (scripts/console_beater.py)
  loop: HbGaps
  rule: HbRule
  closes_ago_ms?: number[]  // when a page's socket closed, in the last minute (a reload, a link drop, a tab Chrome froze)
}
export const CLOSE_NEAR_MS = 2000  // a page's socket closed this near the worst gap: that reconnect is its cause
export const HELPER = 'helper'  // hbwatch.HELPER

export const secs = (ms: number | null | undefined) => ms == null ? '—' : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`

/** ok: the worst gap of the last minute was under half the dead-man; warn: over half (the next one may stop a run);
 *  bad: at or over the dead-man (it stopped, or would have stopped, a run). No report yet: warn (never shown as OK). */
export function hbLevel(h: HbHealth | null | undefined): Level {
  if (!h || h.gate.worst_ms == null) return 'warn'
  const w = h.gate.worst_ms
  return w >= h.rule.deadman_ms ? 'bad' : w > h.rule.warn_ms ? 'warn' : 'ok'
}

/** Why the worst gap was what it was, in plain words, from which stream had it. `me`: this page's id. */
export function hbCause(h: HbHealth, me: string | null): string {
  const r = h.rule, w = h.gate.worst_ms ?? 0
  const lag = h.loop.worst_ms ?? 0
  if (lag > r.warn_ms) return `the console server was busy: its loop woke ${secs(lag)} late (a beat waits unread that long; the Thor's CPU)`
  // a page's socket closed during or just around the worst gap (it ended worst_ago ms ago and began w before that)
  const end = h.gate.worst_ago_ms ?? 0
  if (w > r.warn_ms && (h.closes_ago_ms || []).some(c => c >= end - CLOSE_NEAR_MS && c <= end + w + CLOSE_NEAR_MS))
    return 'a page lost its socket and reconnected: a tab Chrome froze (freezing closes it), a reload or a link drop'
  const mine = me ? h.sources[me] : undefined
  const helper = h.sources[HELPER]
  if (helper && h.helper && mine && (mine.worst_ms ?? 0) > r.warn_ms && w <= r.warn_ms)
    return `this page went quiet for ${secs(mine.worst_ms)}; the heartbeat helper covered it`
  if (helper && (helper.worst_ms ?? 0) > r.warn_ms && mine && (mine.worst_ms ?? 0) > r.warn_ms)
    return 'both this page and the helper went quiet: the link (Wi-Fi, the ssh tunnel) or the laptop slept'
  if (mine && (mine.worst_ms ?? 0) >= w - r.every_ms)
    return `this page's own beats: the browser (a frozen tab, the laptop asleep) or the link (Wi-Fi, the ssh tunnel)`
  return 'the link (Wi-Fi, the ssh tunnel)'
}

/** What to do about it (the fix), for a warn or bad level. */
export function hbFix(h: HbHealth, level: Level): string {
  if (level === 'ok') return ''
  if (!h.helper) return 'Use Chrome with this tab open; on the Mac start the heartbeat helper (scripts/console.sh beater); check the Wi-Fi. A gap at the dead-man stops a run.'
  if (!h.helper.counted) return `The helper's beats don't count: no console page beat in the last ${secs(h.rule.page_quiet_ms ?? 3000)} (a frozen or closed tab). Bring this tab back.`
  return 'Check the Wi-Fi and the ssh tunnel (scripts/console.sh status); keep the laptop awake (lid open, on power).'
}

/** The short read-out: "worst 140 ms" (the gate's worst gap of the last minute), or "—" before the first report. */
export function hbShort(h: HbHealth | null | undefined): string {
  return !h || h.gate.worst_ms == null ? 'beat —' : `worst ${secs(h.gate.worst_ms)}`
}

/** One line for a status row: "last 100 ms · worst 1 min 140 ms · helper on". */
export function hbText(h: HbHealth | null | undefined): string {
  if (!h) return 'no report yet'
  const helper = !h.helper ? 'no helper' : h.helper.counted ? 'helper on' : "helper on, not counted"
  return `last ${secs(h.gate.last_ms)} · worst ${h.rule.window_s} s ${secs(h.gate.worst_ms)} · ${helper}`
}

/** The rule in words, shared by the chip's tooltip and its popover (the gate's numbers, from the server). */
export function hbRule(h: HbHealth | null | undefined): string {
  const r = h?.rule
  if (!r) return 'Dead-man: this page beats every 100 ms; 0.5 s of silence stops the robot.'
  return `Dead-man: a beat every ${r.every_ms} ms (this page${h?.helper ? ' and the helper' : ''}); ${secs(r.deadman_ms)} with no counted beat stops the robot` +
    (h?.helper ? `; the helper counts only while a page beat in the last ${secs(r.page_quiet_ms ?? 3000)}.` : '.')
}
