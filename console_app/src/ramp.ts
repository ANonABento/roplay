/* The Ramp screen's data (server: ramp.Ramp.status) and the only thing it ever sends: an operator's note
   (POST /ramp/note -> $ROPLAY_DATA/ramp_notes.json). No socket, no command, no motion: tests check this file
   and Ramp.tsx import nothing that can reach the motion gate. */

export type Verdict = 'pass' | 'fail' | 'warn' | 'partial' | 'none' | 'skip'
export interface Note { verdict: 'pass' | 'fail' | 'skip' | null; text: string; t: number; history?: { verdict: string | null; text: string; t: number }[] }
export interface Step {
  id: string; title: string; auto: Verdict; verdict: Verdict; why?: string | null; note?: Note | null
  rows?: Record<string, any>[]; stops?: Record<string, any>[]; runs?: Record<string, any>[]; frames?: string[]
  cap_rad_s?: number; braking?: Verdict; lag?: Verdict
}
export interface RampStatus { day: string; days: string[]; writable: boolean; steps: Step[]; lag_warn_mrad: number }

/** "20261205" -> "2026-12-05". */
export const dayText = (d: string) => /^\d{8}$/.test(d) ? `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}` : d

/** How many steps pass / fail / are open, counting the operator's verdict over the logs'. */
export function counts(steps: Step[]): { pass: number; fail: number; open: number } {
  let pass = 0, fail = 0, open = 0
  for (const s of steps) {
    if (s.verdict === 'pass' || s.verdict === 'skip') pass++
    else if (s.verdict === 'fail') fail++
    else open++
  }
  return { pass, fail, open }
}

export const VERDICT_TEXT: Record<Verdict, string> = { pass: 'pass', fail: 'fail', warn: 'check', partial: 'partial', none: 'no log', skip: 'skipped' }

export async function fetchRamp(day?: string | null): Promise<RampStatus> {
  const r = await fetch('/ramp' + (day ? '?day=' + encodeURIComponent(day) : ''))
  if (!r.ok) throw new Error(`/ramp: ${r.status}`)
  return r.json()
}

export async function saveNote(day: string, step: string, verdict: Note['verdict'], text: string): Promise<Note> {
  const r = await fetch('/ramp/note', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ day, step, verdict, text }) })
  if (!r.ok) throw new Error((await r.text()) || `${r.status}`)
  return r.json()
}
