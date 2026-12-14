/* The command palette's actions (plan console_redesign_1213 g4, M7; user Q44: robot actions too, each a
   server-checked hold). Pure: built from a plain snapshot of the state, so the rules below are unit tested
   (actions.test.ts); ui/Palette.tsx draws them and runs them.

   How an action runs (`run`), and the rules every action keeps:
   - `slot`: the safety key's own slot (safety.ts makeHolds), so the palette does exactly what Space / R / E do: a tap
     where the key taps, a 1 s hold where the key holds, dropped if the slot's meaning changes under it.
   - `hold`: a 1 s hold, then one command to the robot (Start session, Play a skill). The robot checks it like the same
     command from any button; the page only offers.
   - `send`: one command that moves nothing (STOP, take control, LOOK NOW). STOP is never blocked.
   - `goto` / `ui`: a page, a setting's one control (Robot → Settings, no mirrored controls: Q21) or a page-side view.
   Every action that can move the robot is in the `motion` group (the palette's danger zone, drawn apart), is a hold,
   and goes to the robot as a command. `blocked` is the page's mirror of why not (shown with the action); the robot
   decides again either way. */
import { HOLD, slotMode, pauseOn, type SafetyState, type Slot, type Mode } from './rules'

export type ActionGroup = 'motion' | 'robot' | 'navigate' | 'view' | 'settings'
/** The groups in palette order; motion (the danger zone) sits apart at the end, after a divider. */
export const GROUPS: [ActionGroup, string][] = [
  ['robot', 'Robot: safe (moves nothing)'], ['navigate', 'Go to'], ['view', 'View'], ['settings', 'Settings (opens the one control)'],
  ['motion', 'Robot: hold 1 s · moves the robot, releases motion, or ends the session'],
]

/** Commands that move the robot or let it move (open the gate, drive the arms, start a session whose first step is
 *  RESET, play a skill). Only `motion` actions may send them, and only as a hold. */
export const MOTION_CMDS = ['start', 'go', 'resume', 'reset', 'golive', 'skill_play', 'drive', 'station_go', 'nav_go', 'nav_follow'] as const
/** Commands a palette action may send at once: they only make things safer, or move nothing. */
export const SAFE_CMDS = ['stop', 'lease_take', 'lease_release', 'look_now', 'nav_stop'] as const
export type MotionCmd = typeof MOTION_CMDS[number]
export type SafeCmd = typeof SAFE_CMDS[number]
/** Slot modes that move the robot or release motion (the rest of a slot's holds only end things). */
export const MOTION_MODES: Mode[] = ['start', 'go', 'resume', 'reset']

export type UiId = 'activity' | 'faults' | 'keys' | 'cameras' | 'readouts' | 'trace' | `layout:${string}`
export type Run =
  | { kind: 'slot'; slot: Slot; mode: Mode }
  | { kind: 'hold'; cmd: MotionCmd; args: Record<string, unknown>; needs?: 'spec' }
  | { kind: 'send'; cmd: SafeCmd; args?: Record<string, unknown> }
  | { kind: 'goto'; to: string }
  | { kind: 'ui'; id: UiId }

export interface Action {
  id: string; label: string; group: ActionGroup; hint: string
  run: Run
  key?: string  // its key outside the palette, shown beside it
  hold?: boolean  // a 1 s hold (in the palette: hold Enter, or hold the row)
  blocked?: string | null  // why not now (the page's mirror; the robot checks again)
  keywords?: string[]
}

/** A skill the robot could play now: its newest twin rehearsal (GET /bench/status), and why not (null: it may). */
export interface Playable { skill: string; name: string; run: string; why: string | null }
export interface BenchStatus {
  skills?: Record<string, { rehearsal?: { id: string; verdict?: string | null; ran?: boolean; ended?: number | null; name?: string | null; from_here?: boolean; manifest_same?: boolean } }>
  now?: number; max_age_s?: number
}
/** Each rehearsed skill with the reason Play would be refused (the bench's own checks, mirrored; it checks again). */
export function playables(st: BenchStatus | null | undefined): Playable[] {
  if (!st?.skills) return []
  const out: Playable[] = []
  for (const [skill, row] of Object.entries(st.skills)) {
    const r = row.rehearsal
    if (!r) continue
    const age = st.now != null && r.ended ? st.now - r.ended : Infinity, max = st.max_age_s ?? 900
    const why = r.verdict !== 'pass' || !r.ran ? `the rehearsal did not pass (${r.verdict || 'none'}): open Skills`
      : !r.manifest_same ? 'the skill changed since its rehearsal: rehearse again (Skills)'
        : !r.from_here ? 'rehearsed from a made-up start: rehearse from where the robot is (Skills)'
          : age > max ? `rehearsed ${Math.round(age / 60)} min ago (at most ${Math.round(max / 60)}): rehearse again (Skills)` : null
    out.push({ skill, name: r.name || skill.split('/').pop() || skill, run: r.id, why })
  }
  return out.sort((a, b) => a.name.localeCompare(b.name))
}

export interface ActionCtx {
  safety: SafetyState
  fault: boolean
  /** Start session's command, or why not (chrome.ts startCmd). */
  start: { cmd: Record<string, unknown> } | { why: string }
  retry: boolean  // the primary is "Retry from <step>" (the last start failed)
  lease: { me: string | null; holder: string | null }
  looking: string | null  // a LOOK NOW running
  skills: Playable[]
  settings: { key: string; label: string }[]
  layouts?: { id: string; label: string; on: boolean }[]  // the Live layouts (M8): auto or a pinned one
  /** The session's base (M10): each place with why a go would be refused (navmap.ts goBlock), follow's why, and
   *  whether a base job runs (Stop base). Absent: no nav state heard. */
  nav?: { places: { name: string; blocked: string | null }[]; follow: string | null; moving: boolean }
  mac?: boolean
}

const SLOT_KEY: Record<Slot, string> = { A: 'Space', B: 'R', C: 'E' }
const MODE_WORD: Partial<Record<Mode, [string, string]>> = {
  start: ['START', 'open the gate: the task carries on (the arms must be at the start pose)'],
  go: ['GO', 'open the gate and unmute the voice: it greets and listens'],
  resume: ['RESUME', 'the paused task carries on'],
  reset: ['RESET to the start pose', 'drive the arms to the start pose, then wait in START'],
  end: ['END SESSION', 'stop all motion (latched), stop the voice, save the session'],
}

/** Why the page would not send a motion command now ('' never: null = may). The robot checks it again. */
function motionBlock(c: ActionCtx): string | null {
  if (c.safety.lost || c.safety.gate === undefined) return 'no link to the robot'
  if (c.lease.holder && c.lease.me && c.lease.holder !== c.lease.me) return `${c.lease.holder} has control: take control first (logged)`
  return null
}

export function buildActions(c: ActionCtx): Action[] {
  const out: Action[] = []
  const s = c.safety, lost = s.lost || s.gate === undefined
  // ---- robot, safe: PAUSE where Space pauses; STOP (never blocked) last in the group, so an Enter straight after Cmd-K
  // never latches a still robot (Esc is STOP whenever something moves)
  out.push({ id: 'pause', label: 'PAUSE', group: 'robot', key: 'Space', run: { kind: 'slot', slot: 'A', mode: 'pause' },
    blocked: pauseOn(s) ? null : 'nothing is moving: nothing to pause', hint: 'the arms hold their pose' })
  out.push({ id: 'look_now', label: 'LOOK NOW', group: 'robot', run: { kind: 'send', cmd: 'look_now', args: { phrase: '' } }, keywords: ['eyes', 'look', 'see', 'camera'],
    blocked: lost ? 'no link to the robot' : s.session.live ? 'a session is live: its own looks show' : c.looking ? `already looking for “${c.looking}”` : s.session.homing ? `busy: ${s.session.homing}` : null,
    hint: 'a fresh eyes look (capture, segment, 3D, fit; ~20-30 s); the head stays still, nothing moves' })
  out.push({ id: 'clear_fault', label: 'Clear fault…', group: 'robot', run: { kind: 'ui', id: 'faults' }, keywords: ['fault', 'error', 'alarm', 'clear', 'ack'],
    blocked: null, hint: c.fault ? 'the robot reports a fault: the fault list with the guided clear (nothing moves)' : 'the fault list (no fault now)' })
  const mine = !!c.lease.me && c.lease.holder === c.lease.me
  out.push(mine ? { id: 'lease_release', label: 'Let go of control', group: 'robot', run: { kind: 'send', cmd: 'lease_release' }, blocked: null, keywords: ['lease'], hint: 'another page may then take it' }
    : { id: 'lease_take', label: c.lease.holder ? `Take control from ${c.lease.holder} (logged)` : 'Take control', group: 'robot', run: { kind: 'send', cmd: 'lease_take' }, blocked: lost ? 'no link to the robot' : null,
      keywords: ['lease', 'control'], hint: 'this page may then start and move the robot; STOP and PAUSE work from every page anyway' })
  if (c.nav) out.push({ id: 'nav_stop', label: 'Stop the base', group: 'robot', run: { kind: 'send', cmd: 'nav_stop' }, keywords: ['nav', 'base', 'drive', 'halt'],
    blocked: c.nav.moving ? null : 'the base has no job: nothing to stop', hint: 'stop the base job now (go to, follow); the arms are untouched' })
  out.push({ id: 'stop', label: 'STOP', group: 'robot', key: 'Esc', run: { kind: 'send', cmd: 'stop' }, blocked: null, keywords: ['halt', 'estop', 'emergency'],
    hint: 'halt all motion, latched; RESET (hold R) to go on (Esc does it whenever something moves)' })

  // ---- motion: holds only. The safety slots exactly as their keys; Start session; a rehearsed skill on the robot.
  for (const slot of ['A', 'B', 'C'] as Slot[]) {
    const m = slotMode(s, slot)
    if (m === 'pause' || m === 'stop' || m === 'off' && slot === 'A') continue  // (PAUSE / STOP START are above; off-A: the row would say nothing)
    const w = MODE_WORD[m === 'off' ? (slot === 'B' ? 'reset' : 'end') : m]
    if (!w) continue
    const mode: Mode = m === 'off' ? (slot === 'B' ? 'reset' : 'end') : m
    out.push({ id: 'slot-' + slot, label: w[0], group: 'motion', key: SLOT_KEY[slot], hold: true, run: { kind: 'slot', slot, mode },
      blocked: m === 'off' ? (lost ? 'no link to the robot' : slot === 'B' ? 'not now: PAUSE first, or wait for the job to end' : 'no session to end')
        : mode === 'end' ? null : motionBlock(c),  // (END SESSION works from every page: it stops motion first)
      hint: w[1], keywords: slot === 'B' ? ['home', 'start pose'] : slot === 'C' ? ['end', 'finish', 'quit'] : ['go', 'start', 'resume', 'release'] })
  }
  const st = 'cmd' in c.start ? null : c.start.why
  if (c.retry) out.push({ id: 'retry', label: 'Retry the failed start', group: 'motion', key: 'G', hold: true, run: { kind: 'hold', cmd: 'golive', args: { retry: true } },
    blocked: motionBlock(c), hint: 'start the failed attempt again from its failed step (its first step may RESET the arms)', keywords: ['session', 'again'] })
  else out.push({ id: 'start_session', label: 'Start session', group: 'motion', key: 'G', hold: true,
    run: { kind: 'hold', cmd: 'golive', args: 'cmd' in c.start ? c.start.cmd : {} }, keywords: ['session', 'go live', 'begin'],
    blocked: lost ? 'no link to the robot' : st || motionBlock(c), hint: 'start the session picked on the Session page; its first step drives the arms to the start pose' })
  for (const p of c.skills) out.push({ id: 'play:' + p.skill, label: `Play ${p.name} on the robot`, group: 'motion', hold: true,
    run: { kind: 'hold', cmd: 'skill_play', args: { run: p.run }, needs: 'spec' }, keywords: ['skill', 'gesture', p.skill],
    blocked: motionBlock(c) || p.why || (s.session.homing ? `busy: ${s.session.homing}` : null),
    hint: 'its newest twin rehearsal, as rehearsed; the robot checks it again (same spec, same manifest, at most 15 min old, its caps)' })

  for (const p of c.nav?.places || []) out.push({ id: 'nav_go:' + p.name, label: `Go to ${p.name}`, group: 'motion', hold: true,
    run: { kind: 'hold', cmd: 'nav_go', args: { place: p.name } }, keywords: ['nav', 'drive', 'base', 'place', p.name],
    blocked: motionBlock(c) || p.blocked, hint: 'the session\'s base drives there (a 1 s hold; the robot checks it: gate open, the place known)' })
  if (c.nav) out.push({ id: 'nav_follow', label: 'Follow me', group: 'motion', hold: true, run: { kind: 'hold', cmd: 'nav_follow', args: {} },
    keywords: ['nav', 'base', 'person'], blocked: motionBlock(c) || c.nav.follow, hint: 'the base follows the person who asked, at a polite distance' })

  // ---- go to
  const nav: [string, string, string, string?, string[]?][] = [
    ['go:live', 'Live', 'live', 'L', ['operate', 'world', 'conversation']], ['go:session', 'Session', 'setup', 'S', ['setup', 'persona', 'scenario', 'preflight']],
    ['go:skillsets', 'Session → Skill sets', 'setup/skills', undefined, ['persona', 'scenario', 'allow']], ['go:skills', 'Skills (gestures and actions)', 'skills', 'K', ['library', 'bench', 'gesture', 'rehearse']],
    ['go:robot-settings', 'Robot → Settings', 'robot/settings', 'Y'], ['go:robot-health', 'Robot → Health, logs, ramp', 'robot/health', undefined, ['logs', 'ramp', 'faults']],
    ['go:factory', 'Factory', 'factory', 'J', ['jobs']], ['go:places', 'Places', 'places', 'P', ['map', 'nav', 'navigation', 'teach', 'step pad']],
    ['go:runs', 'Runs', 'runs', 'U', ['review', 'replay', 'history', 'debug', 'notes', 'timeline']],
  ]
  for (const [id, label, to, key, kw] of nav) out.push({ id, label, group: 'navigate', key, run: { kind: 'goto', to }, blocked: null, hint: 'open ' + label, keywords: kw })
  // ---- view
  out.push({ id: 'ui:activity', label: 'Activity', group: 'view', key: '`', run: { kind: 'ui', id: 'activity' }, blocked: null, hint: 'refusals, state, owner and control changes', keywords: ['log', 'events', 'refusals'] })
  out.push({ id: 'ui:keys', label: 'Keyboard shortcuts', group: 'view', key: '?', run: { kind: 'ui', id: 'keys' }, blocked: null, hint: 'every key, where it works' })
  out.push({ id: 'ui:cameras', label: 'Live: show / hide the cameras', group: 'view', key: 'C', run: { kind: 'ui', id: 'cameras' }, blocked: null, hint: 'hidden cameras stop sending' })
  out.push({ id: 'ui:readouts', label: 'Live: read-outs (gauges, hand, safety)', group: 'view', key: 'I', run: { kind: 'ui', id: 'readouts' }, blocked: null, hint: 'the arm gauges in the world' })
  out.push({ id: 'ui:trace', label: 'Live: conversation chat / full trace', group: 'view', key: 'T', run: { kind: 'ui', id: 'trace' }, blocked: null, hint: 'every tool row and timing' })
  for (const l of c.layouts || []) out.push({ id: 'layout:' + l.id, label: `Live layout: ${l.label}${l.on ? ' (now)' : ''}`, group: 'view', run: { kind: 'ui', id: `layout:${l.id}` },
    blocked: null, hint: l.id === 'auto' ? 'the task sets the layout (talk, pick, gesture)' : `keep the ${l.label} layout whatever the task (shown as pinned)`, keywords: ['layout', 'panel'] })
  // ---- settings: each opens its one control
  for (const x of c.settings) out.push({ id: 'set:' + x.key, label: `Setting: ${x.label}`, group: 'settings', run: { kind: 'goto', to: 'robot/settings/' + x.key },
    blocked: null, hint: 'Robot → Settings, at this setting (every setting lives there)', keywords: ['setting', x.key] })
  return out
}

/** Does this action send a command to the robot that may move it? (slot modes that move; any motion command) */
export function movesRobot(a: Action): boolean {
  if (a.run.kind === 'slot') return MOTION_MODES.includes(a.run.mode)
  if (a.run.kind === 'hold') return (MOTION_CMDS as readonly string[]).includes(a.run.cmd)
  return false
}
/** Does the action hold before it sends (the palette's 1 s), as its key does? */
export const isHold = (a: Action) => a.run.kind === 'hold' || (a.run.kind === 'slot' && !!HOLD[a.run.mode])

/** The default ranking when nothing is typed: what the state asks for first. */
export function ordered(list: Action[]): Action[] {
  const rank = (g: ActionGroup) => GROUPS.findIndex(x => x[0] === g)
  return list.slice().sort((a, b) => rank(a.group) - rank(b.group))
}

/** The palette's match score for what was typed (0: hidden). Plain words, no fuzzy guessing: every typed word must
 *  start a word of the label or a keyword, or sit inside the label; a label that starts with the text ranks first. */
export function matchScore(search: string, label: string, keywords: string[] = []): number {
  const q = search.trim().toLowerCase()
  if (!q) return 1
  const L = label.toLowerCase(), words = (L + ' ' + keywords.join(' ').toLowerCase()).split(/[^a-z0-9]+/).filter(Boolean)
  const parts = q.split(/\s+/)
  if (!parts.every(p => words.some(w => w.startsWith(p)) || L.includes(p))) return 0
  if (L.startsWith(q)) return 1
  if (L.split(/[^a-z0-9]+/).some(w => w.startsWith(parts[0]))) return 0.8
  return L.includes(q) ? 0.6 : 0.4
}
