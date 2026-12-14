import { describe, expect, it } from 'vitest'
import { buildActions, isHold, matchScore, movesRobot, MOTION_CMDS, ordered, playables, SAFE_CMDS, GROUPS, type ActionCtx, type Action } from './actions'
import { slotMode, type Gate, type SafetyState } from './rules'

const S = (gate: Gate, extra: Partial<SafetyState['session']> = {}, lost = false): SafetyState =>
  ({ gate, lost, session: { live: false, busy: null, homing: null, ...extra } })
const ctx = (safety: SafetyState, extra: Partial<ActionCtx> = {}): ActionCtx => ({
  safety, fault: false, start: { cmd: { cmd: 'golive', persona: 'mateo', scenario: 'social' } }, retry: false,
  lease: { me: 'p1', holder: 'p1' }, looking: null,
  skills: [{ skill: 'gesture/wave', name: 'wave', run: 'r1', why: null }, { skill: 'gesture/bow', name: 'bow', run: 'r2', why: 'rehearsed 20 min ago (at most 15): rehearse again (Skills)' }],
  settings: [{ key: 'speed', label: 'Speed mode' }], layouts: [{ id: 'auto', label: 'Auto', on: true }, { id: 'pick', label: 'Pick', on: false }],
  nav: { places: [{ name: 'shelf', blocked: null }, { name: 'trash', blocked: 'PAUSED: resume first (hold Space)' }], follow: 'no person tracker', moving: false }, ...extra,
})
// every state the robot can be in, as the safety tests list them
const STATES: SafetyState[] = [
  S(['start', 'console up']), S(['start', 'x'], { live: true }), S(null, { live: true }), S(['pause', 'p'], { live: true }),
  S(['stop', 'heartbeat lost'], { live: true }), S(['stop', 'x']), S(null, { live: true, homing: 'driving the arms to' }),
  S(['start', 'x'], { live: true, busy: 'starting', state: 'starting' }), S(['start', 'at start pose'], { live: true, state: 'ready' }),
  S(['start', 'x'], { state: 'error' }), S(null, { live: true }, true), S(undefined),
]
const all = (f: (a: Action, s: SafetyState) => void) => { for (const s of STATES) for (const a of buildActions(ctx(s))) f(a, s) }
const byId = (s: SafetyState, id: string, extra: Partial<ActionCtx> = {}) => buildActions(ctx(s, extra)).find(a => a.id === id)

describe('the palette action registry: no motion without a hold and the robot', () => {
  it('every action that can move the robot is in the motion group (the danger zone) and is a hold', () => {
    all(a => { if (movesRobot(a)) { expect(a.group, a.id).toBe('motion'); expect(isHold(a), a.id).toBe(true); expect(a.hold, a.id).toBe(true) } })
  })
  it('a motion action always goes to the robot as a command (a slot of the safety keys or a held command), never page-side', () => {
    all(a => { if (a.group === 'motion') expect(['slot', 'hold'], a.id).toContain(a.run.kind) })
  })
  it('a held command is a motion command; a command sent at once is only ever a safe one', () => {
    all(a => {
      if (a.run.kind === 'hold') expect(MOTION_CMDS as readonly string[], a.id).toContain(a.run.cmd)
      if (a.run.kind === 'send') expect(SAFE_CMDS as readonly string[], a.id).toContain(a.run.cmd)
    })
  })
  it('a slot action does exactly what its key does: the same slot and the mode the key has now', () => {
    all((a, s) => { if (a.run.kind === 'slot' && a.id.startsWith('slot-') && !a.blocked) expect(a.run.mode).toBe(slotMode(s, a.run.slot)) })
  })
  it('STOP is there and never blocked, in every state (even with the link lost)', () => {
    for (const s of STATES) { const a = byId(s, 'stop')!; expect(a.blocked).toBeNull(); expect(a.run).toEqual({ kind: 'send', cmd: 'stop' }) }
  })
  it('PAUSE only where Space pauses', () => {
    expect(byId(S(null, { live: true }), 'pause')!.blocked).toBeNull()
    expect(byId(S(['start', 'x']), 'pause')!.blocked).toMatch(/nothing is moving/)
  })
  it('the motion holds follow the state: START at START, RESUME while paused, GO when ready, RESET when stopped', () => {
    expect(byId(S(['start', 'x'], { live: true }), 'slot-A')!.label).toBe('START')
    expect(byId(S(['pause', 'p'], { live: true }), 'slot-A')!.label).toBe('RESUME')
    expect(byId(S(['start', 'at start pose'], { live: true, state: 'ready' }), 'slot-A')!.label).toBe('GO')
    const r = byId(S(['stop', 'x']), 'slot-B')!
    expect(r.label).toMatch(/RESET/); expect(r.blocked).toBeNull(); expect(r.run).toEqual({ kind: 'slot', slot: 'B', mode: 'reset' })
    expect(byId(S(null, { live: true }), 'slot-B')!.blocked).toMatch(/PAUSE first/)  // the key is greyed there too
  })
  it('motion is blocked (with why) when another page has control; END SESSION and STOP still work', () => {
    const other = { lease: { me: 'p1', holder: 'p2' } }
    expect(byId(S(['start', 'x'], { live: true }), 'slot-A', other)!.blocked).toMatch(/p2 has control/)
    expect(byId(S(['start', 'x'], { live: true }), 'play:gesture/wave', other)!.blocked).toMatch(/take control/)
    expect(byId(S(['start', 'x'], { live: true }), 'slot-C', other)!.blocked).toBeNull()
    expect(byId(S(['start', 'x'], { live: true }), 'stop', other)!.blocked).toBeNull()
    expect(byId(S(['start', 'x']), 'lease_take', other)!.label).toMatch(/Take control from p2/)
  })
  it('Start session is a hold whose why comes from the picks; a failed start offers Retry instead', () => {
    const a = byId(S(['start', 'x']), 'start_session', { start: { why: 'pick a persona and a scenario on the Session page' } })!
    expect(a.hold).toBe(true); expect(a.blocked).toMatch(/pick a persona/)
    const ok = byId(S(['start', 'x']), 'start_session')!
    expect(ok.run).toEqual({ kind: 'hold', cmd: 'golive', args: { cmd: 'golive', persona: 'mateo', scenario: 'social' } })
    const r = buildActions(ctx(S(['start', 'x'], { state: 'error' }), { retry: true }))
    expect(r.find(x => x.id === 'start_session')).toBeUndefined()
    expect(r.find(x => x.id === 'retry')!.run).toEqual({ kind: 'hold', cmd: 'golive', args: { retry: true } })
  })
  it('a skill plays only from its newest rehearsal, as a held skill_play; a stale one says why', () => {
    const w = byId(S(['start', 'x']), 'play:gesture/wave')!
    expect(w.run).toEqual({ kind: 'hold', cmd: 'skill_play', args: { run: 'r1' }, needs: 'spec' }); expect(w.blocked).toBeNull()
    expect(byId(S(['start', 'x']), 'play:gesture/bow')!.blocked).toMatch(/rehearse again/)
  })
  it('no link: every motion action is blocked, and says so', () => {
    for (const a of buildActions(ctx(S(null, { live: true }, true)))) if (a.group === 'motion') expect(a.blocked, a.id).toMatch(/no link|no session/)
  })
  it('settings open their one control on Robot → Settings (no mirrored control in the palette)', () => {
    expect(byId(S(['start', 'x']), 'set:speed')!.run).toEqual({ kind: 'goto', to: 'robot/settings/speed' })
  })
  it('the danger zone is drawn last, apart', () => {
    expect(GROUPS[GROUPS.length - 1][0]).toBe('motion')
    const o = ordered(buildActions(ctx(S(['start', 'x'], { live: true }))))
    const firstMotion = o.findIndex(a => a.group === 'motion')
    expect(o.slice(firstMotion).every(a => a.group === 'motion')).toBe(true)
  })
})

describe('playables (the bench status mirrored)', () => {
  const now = 10_000
  const st = (r: Record<string, unknown>) => ({ now, max_age_s: 900, skills: { 'gesture/wave': { rehearsal: { id: 'r1', verdict: 'pass', ran: true, ended: now - 60, name: 'wave', from_here: true, manifest_same: true, ...r } } } })
  it('a fresh passed rehearsal from here may play', () => { expect(playables(st({}))).toEqual([{ skill: 'gesture/wave', name: 'wave', run: 'r1', why: null }]) })
  it('each failed check says why', () => {
    expect(playables(st({ verdict: 'fail' }))[0].why).toMatch(/did not pass/)
    expect(playables(st({ manifest_same: false }))[0].why).toMatch(/changed/)
    expect(playables(st({ from_here: false }))[0].why).toMatch(/made-up start/)
    expect(playables(st({ ended: now - 1000 }))[0].why).toMatch(/17 min ago/)
  })
  it('nothing rehearsed: nothing to play', () => { expect(playables(null)).toEqual([]); expect(playables({ skills: { x: {} } })).toEqual([]) })
})

describe('the palette filter (plain words)', () => {
  it('a typed word must start a word of the label or a keyword', () => {
    expect(matchScore('reset', 'RESET to the start pose')).toBe(1)
    expect(matchScore('reset', 'Let go of control', ['lease'])).toBe(0)
    expect(matchScore('play wave', 'Play wave on the robot')).toBe(1)
    expect(matchScore('home', 'RESET to the start pose', ['home'])).toBeGreaterThan(0)
    expect(matchScore('speed', 'Setting: Arm speed mode', ['speed'])).toBe(0.8)
    expect(matchScore('', 'anything')).toBe(1)
  })
})

describe('the palette opens on something harmless', () => {
  it('the first row is not STOP (an Enter straight after Cmd-K must not latch a still robot)', () => {
    const o = ordered(buildActions(ctx(S(['start', 'x']))))
    expect(o[0].id).not.toBe('stop')
    expect(o.findIndex(a => a.id === 'stop')).toBeGreaterThan(0)
  })
})

describe('the base in the palette (M10): go to a place is a held, server-checked command', () => {
  const s = S(null, { live: true })
  it('Go to <place> and Follow me sit in the danger zone as holds; Stop the base is a safe send', () => {
    const go = byId(s, 'nav_go:shelf')!
    expect(go).toMatchObject({ group: 'motion', hold: true, run: { kind: 'hold', cmd: 'nav_go', args: { place: 'shelf' } }, blocked: null })
    expect(movesRobot(go)).toBe(true)
    expect(byId(s, 'nav_go:trash')!.blocked).toMatch(/PAUSED/)
    expect(byId(s, 'nav_follow')!.blocked).toMatch(/tracker/)
    const stop = byId(s, 'nav_stop')!
    expect(stop).toMatchObject({ group: 'robot', run: { kind: 'send', cmd: 'nav_stop' } })
    expect(stop.blocked).toMatch(/nothing to stop/)
    expect(byId(s, 'nav_stop', { nav: { places: [], follow: null, moving: true } })!.blocked).toBeNull()
  })
  it('another page\'s control blocks the go, never the stop', () => {
    const other = { lease: { me: 'p2', holder: 'p1' } }
    expect(byId(s, 'nav_go:shelf', other)!.blocked).toMatch(/has control/)
    expect(byId(s, 'nav_stop', { ...other, nav: { places: [], follow: null, moving: true } })!.blocked).toBeNull()
  })
  it('no nav state heard: no base actions', () => {
    expect(byId(s, 'nav_stop', { nav: undefined })).toBeUndefined()
    expect(byId(s, 'nav_go:shelf', { nav: undefined })).toBeUndefined()
  })
})

describe('Runs (M9) in the palette', () => {
  it('is a page to go to (U), safe in every state: it reads saved runs and never moves the robot', () => {
    for (const s of STATES) {
      const a = byId(s, 'go:runs')!
      expect(a).toMatchObject({ group: 'navigate', key: 'U', run: { kind: 'goto', to: 'runs' }, blocked: null })
      expect(movesRobot(a)).toBe(false)
    }
  })
})
