/* The Session page's stepper (plan console_redesign_1213 f2, M5; user 12-13 Q13: Robot ready -> What & who -> Runs with ->
   Start, a fix per missing item; Q15: "Fix all safe items"). Pure: the live rows (status.ts preflight), the picks and the
   session's one state (the server's flow.py) in; the four steps, each row with its fix, out. Tested in session.test.ts.

   A fix is one of: a command that moves nothing (`cmd`: start the brain's LLM server), a hold of a safety key (`hold`:
   RESET drives the arms, so it is never part of "Fix all"), a place to open (`page`), or the fault list (`faults`).
   `safe` = it may run as part of "Fix all safe items": a `cmd` fix that moves nothing and needs no person. The robot
   still decides each one. */
import type { Level } from './store'

export type FixKind = 'cmd' | 'hold' | 'page' | 'faults' | 'sheet'
export interface Fix { label: string; kind: FixKind; safe: boolean; cmd?: Record<string, unknown>; slot?: 'B'; to?: string; sheet?: string; off?: boolean }
export interface Row { id: string; label: string; level: Level; text: string; help?: string; fix?: Fix | null }
export type StepId = 'robot' | 'who' | 'runs' | 'start'
export type StepLevel = Level | 'todo'
export interface Step { id: StepId; n: number; title: string; level: StepLevel; summary: string; rows: Row[] }

/** A preflight row as status.ts makes it: [name, level, text]. */
export type Item = [name: string, level: Level, text: string]

export interface RobotCtx {
  gate: [string, string] | null | undefined
  startPoseSaved: boolean  // the picked start pose is saved (a RESET has somewhere to go)
  brain: string | null     // the brain the picked scenario runs ('edge', 'local', 'echo', a remote id)
  llmJob: { action: string } | null  // a start / stop of an LLM server under way
  fix: Record<string, string>  // the advice per row name (status.ts FIX)
}

const RESET: Fix = { label: 'Hold R: reset to the start pose', kind: 'hold', slot: 'B', safe: false }
const LLM_NAME: Record<string, string> = { local: 'llama.cpp', edge: 'Edge-LLM' }

/** The fix for one robot row (null: nothing the console can do; its advice text says what a person does). */
export function robotFix(it: Item, c: RobotCtx): Fix | null {
  const [n, l] = it
  if (l === 'ok') return null
  if ((n === 'Motion gate' && c.gate && c.gate[0] === 'stop') || (n === 'Arms at start pose' && c.startPoseSaved)) return RESET
  if (n === 'Start pose') return { label: 'Robot → Settings: start pose', kind: 'page', to: 'robot/settings/start_pose', safe: false }
  if (n === 'Robot') return { label: 'Open the fault list', kind: 'faults', safe: false }
  if (n === 'Brain' && c.brain && LLM_NAME[c.brain])
    return c.llmJob ? { label: `${c.llmJob.action}ing…`, kind: 'cmd', safe: true, off: true, cmd: { cmd: 'llm', action: 'start', brain: c.brain } }
      : { label: `Start ${LLM_NAME[c.brain]}`, kind: 'cmd', safe: true, cmd: { cmd: 'llm', action: 'start', brain: c.brain } }
  return null
}

/** The gate row's advice depends on why it is not ready. */
function robotHelp(it: Item, c: RobotCtx): string | undefined {
  const [n, l, v] = it
  if (l === 'ok') return undefined
  if (n === 'Motion gate' && !/^stop/.test(v))
    return /^open/.test(v) ? 'A task has the arms: wait for it to finish, or PAUSE (Space) and RESET.' : 'PAUSED: hold Space to resume, or hold R to RESET.'
  return c.fix[n]
}

export const worstLevel = (ls: Level[]): Level => ls.includes('bad') ? 'bad' : ls.includes('warn') ? 'warn' : 'ok'
const count = (rows: Row[], l: Level) => rows.filter(r => r.level === l).length

export function robotStep(items: Item[], c: RobotCtx): Step {
  const rows: Row[] = items.map(it => ({ id: it[0], label: it[0], level: it[1], text: it[2], help: robotHelp(it, c), fix: robotFix(it, c) }))
  rows.sort((a, b) => RANK[b.level] - RANK[a.level])
  const nb = count(rows, 'bad'), nw = count(rows, 'warn')
  return { id: 'robot', n: 1, title: 'Robot ready', level: worstLevel(rows.map(r => r.level)), rows,
    summary: nb || nw ? [nb && `${nb} to fix`, nw && `${nw} to check`].filter(Boolean).join(' · ') : 'all clear' }
}
const RANK: Record<Level, number> = { ok: 0, warn: 1, bad: 2 }

export interface WhoCtx {
  scenario: { id: string; name: string } | null
  persona: { id: string; name: string } | null
  arm: 'twin' | 'real' | null  // null: the scenario moves no arm
  skills?: Row | null  // M6b: the effective skill set's row
}
export function whoStep(c: WhoCtx): Step {
  const rows: Row[] = [
    { id: 'scenario', label: 'Scenario', level: c.scenario ? 'ok' : 'bad', text: c.scenario ? c.scenario.name : 'pick one',
      fix: { label: c.scenario ? 'Change' : 'Pick a scenario', kind: 'sheet', sheet: 'sc', safe: false } },
    { id: 'persona', label: 'Persona', level: c.persona ? 'ok' : 'bad', text: c.persona ? c.persona.name : 'pick one',
      fix: { label: c.persona ? 'Change' : 'Pick a persona', kind: 'sheet', sheet: 'per', safe: false } },
  ]
  if (c.arm) rows.push({ id: 'arm', label: 'Arm', level: 'ok', text: c.arm === 'real' ? 'REAL robot' : 'Twin (nothing moves)' })
  if (c.skills) rows.push(c.skills)
  const lv = worstLevel(rows.map(r => r.level))
  return { id: 'who', n: 2, title: 'What & who', level: lv, rows,
    summary: c.scenario && c.persona ? `${c.scenario.name} · ${c.persona.name}${c.arm === 'real' ? ' · REAL' : ''}` : 'pick a scenario and a persona' }
}

/** Runs with: every setting the session will run with (settings.ts runningWith's chips), each linking to its control. */
export function runsStep(chips: { key: string; label: string; value: string; level: Level; title: string; to: string; unknown?: boolean }[]): Step {
  const rows: Row[] = chips.filter(c => c.key !== 'who').map(c => ({ id: c.key, label: c.label, level: c.level, text: c.value, help: c.title.replace(/\.? ?Click: .*$/, '.'),
    fix: { label: 'Change', kind: 'page', to: c.to, safe: false } }))
  const off = rows.filter(r => r.level !== 'ok')
  return { id: 'runs', n: 3, title: 'Runs with', level: worstLevel(rows.map(r => r.level)), rows,
    summary: off.length ? off.map(r => `${r.label}: ${r.text}`).join(' · ') : rows.map(r => `${r.label}: ${r.text}`).slice(0, 3).join(' · ') }
}

export interface FlowStep { id: string; label: string; state: string; detail: string; kept?: boolean }
export interface FlowMsg { state?: string; steps?: FlowStep[]; error?: { step: string; label: string; why: string } | null; attempt?: number; live?: boolean; busy?: string | null }
/** Start: the session's one state as a step. Its rows are Starting's steps (each ticked, a kept one marked). */
export function startStep(f: FlowMsg): Step {
  const st = f.state || (f.live ? 'live' : 'off')
  const rows: Row[] = (f.steps || []).map(x => ({ id: x.id, label: x.label, level: x.state === 'fail' ? 'bad' : x.state === 'ok' ? 'ok' : 'warn',
    text: x.state === 'ok' ? (x.kept ? 'kept · ' : 'ok · ') + (x.detail || '') : x.state === 'fail' ? x.detail : x.state === 'running' ? 'running… ' + (x.detail || '') : 'waiting' }))
  const att = f.attempt && f.attempt > 1 ? ` (attempt ${f.attempt})` : ''
  const summary = st === 'starting' ? `starting${att}: ${rows.filter(r => r.level === 'ok').length}/${rows.length} steps`
    : st === 'error' ? `failed at ${f.error?.label || '?'}${att}: ${f.error?.why || ''}`
    : st === 'ready' ? 'Ready: hold GO (Space) to open the gate; the voice greets'
    : st === 'live' ? 'Live: END SESSION (hold E) to change it'
    : st === 'ended' ? 'Ended: Start session again when ready'
    : 'Start session (G) when the steps above are clear'
  return { id: 'start', n: 4, title: 'Start', level: st === 'error' ? 'bad' : st === 'live' || st === 'ready' ? 'ok' : st === 'starting' ? 'warn' : 'todo', rows, summary }
}

/** The fixes "Fix all safe items" runs: every enabled `cmd` fix marked safe, once each (never a hold, a page or a person's job). */
export function safeFixes(steps: Step[]): Fix[] {
  const seen = new Set<string>(), out: Fix[] = []
  for (const s of steps) for (const r of s.rows) {
    const f = r.fix
    if (!f || !f.safe || f.kind !== 'cmd' || f.off || !f.cmd) continue
    const k = JSON.stringify(f.cmd)
    if (!seen.has(k)) { seen.add(k); out.push(f) }
  }
  return out
}

/** What still stands between the operator and Start (rows that are bad), as one line; '' when nothing. The server's
 *  own checks still decide at Start (this only says what to look at first). */
export function blockers(steps: Step[]): string {
  const bad = steps.filter(s => s.id !== 'start').flatMap(s => s.rows.filter(r => r.level === 'bad').map(r => r.label))
  return bad.length ? `${bad.length} to fix first: ${bad.join(', ')}` : ''
}

/** Is this session being recorded (roplay.recording, $ROPLAY_RECORD=1)? The voice process reports a `recording` step
 *  when it starts recording people's voices and faces: shown as ● REC beside REAL / TWIN while the session runs. */
export function recordingOn(s: { live?: boolean; state?: string; steps?: { id: string; state: string; detail?: string }[] } | null | undefined): string | null {
  if (!s || !(s.live || s.state === 'starting' || s.state === 'ready')) return null
  const st = (s.steps || []).find(x => x.id === 'recording' && x.state === 'ok')
  return st ? (st.detail || 'recording') : null
}
