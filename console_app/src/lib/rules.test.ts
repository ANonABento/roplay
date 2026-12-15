import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { driveBlock, makeHolds, slotMode, stationBlock, stepBlock, type Gate, type Mode, type SafetyState, type Slot } from './rules'

const S = (gate: Gate, extra: Partial<SafetyState['session']> = {}, lost = false): SafetyState =>
  ({ gate, lost, session: { live: false, busy: null, homing: null, ...extra } })
const row = (s: SafetyState) => (['A', 'B', 'C'] as Slot[]).map(x => slotMode(s, x))

describe('the three safety buttons', () => {
  it('START: hold START, hold RESET, END only with a session', () => {
    expect(row(S(['start', 'console up']))).toEqual(['start', 'reset', 'off'])
    expect(row(S(['start', 'x'], { live: true }))).toEqual(['start', 'reset', 'end'])
  })
  it('moving / idle (gate open): PAUSE is a tap, RESET is greyed until paused', () => {
    expect(row(S(null, { live: true }))).toEqual(['pause', 'off', 'end'])
  })
  it('PAUSED: RESUME, RESET and END are holds', () => {
    expect(row(S(['pause', 'console PAUSE'], { live: true }))).toEqual(['resume', 'reset', 'end'])
  })
  it('STOPPED: RESET, or END the session (motion stays latched off)', () => {
    expect(row(S(['stop', 'heartbeat lost'], { live: true }))).toEqual(['off', 'reset', 'end'])
    expect(row(S(['stop', 'heartbeat lost']))).toEqual(['off', 'reset', 'off'])
  })
  it('RESETTING (arms driving home, gate open): PAUSE still works, RESET greyed', () => {
    expect(row(S(null, { live: true, homing: 'driving the arms to' }))).toEqual(['pause', 'off', 'end'])
    expect(row(S(['start', 'x'], { homing: 'driving the arms to' }))).toEqual(['off', 'off', 'off'])
  })
  it('link lost or gate unknown: every button off', () => {
    expect(row(S(null, { live: true }, true))).toEqual(['off', 'off', 'off'])
    expect(row(S(undefined, { live: true }))).toEqual(['off', 'off', 'off'])
  })
  it('Start session: while STARTING only STOP (a tap); READY turns START into GO (a hold)', () => {
    expect(row(S(['start', 'x'], { live: true, busy: 'starting', state: 'starting' }))).toEqual(['off', 'off', 'off'])
    expect(row(S(['start', 'x'], { live: true, busy: 'starting', state: 'starting', homing: 'driving' }))).toEqual(['off', 'off', 'off'])
    expect(row(S(['start', 'at start pose'], { live: true, state: 'ready' }))).toEqual(['go', 'reset', 'end'])
    expect(row(S(null, { live: true, state: 'live' }))).toEqual(['pause', 'off', 'end'])
    expect(row(S(['start', 'x'], { live: true, state: 'live' }))).toEqual(['start', 'reset', 'end'])  // after a RESET in Live
    expect(row(S(['start', 'x'], { state: 'error' }))).toEqual(['start', 'reset', 'off'])
  })
  it('a session starting or ending can not be ended twice', () => {
    expect(slotMode(S(null, { live: true, busy: 'ending' }), 'C')).toBe('off')
  })
})

describe('press and hold', () => {
  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })
  const setup = (modes: Partial<Record<Slot, Mode>>) => {
    const sent: Mode[] = [], m = { A: 'off', B: 'off', C: 'off', ...modes } as Record<Slot, Mode>
    const h = makeHolds({ mode: s => m[s], send: x => sent.push(x) })
    return { sent, m, h }
  }
  it('PAUSE goes at once', () => {
    const { sent, h } = setup({ A: 'pause' }); h.press('A'); expect(sent).toEqual(['pause'])
  })
  it('a hold mode sends only after 1 s held', () => {
    const { sent, h } = setup({ A: 'start' })
    h.press('A'); vi.advanceTimersByTime(999); expect(sent).toEqual([])
    vi.advanceTimersByTime(1); expect(sent).toEqual(['start'])
  })
  it('releasing early sends nothing', () => {
    const { sent, h } = setup({ B: 'reset' })
    h.press('B'); vi.advanceTimersByTime(600); h.cancel('B'); vi.advanceTimersByTime(2000); expect(sent).toEqual([])
  })
  it('the press that paused never resumes: pausing changes the meaning, which drops the hold', () => {
    const { sent, m, h } = setup({ A: 'pause' })
    h.press('A'); expect(sent).toEqual(['pause'])
    m.A = 'resume'; h.press('A')  // key repeat is filtered by the page; a fresh press starts a hold
    vi.advanceTimersByTime(300); m.A = 'off'; h.recheck()  // e.g. the gate went to STOP meanwhile
    vi.advanceTimersByTime(2000); expect(sent).toEqual(['pause'])
  })
  it('a hold is never sent as a different command', () => {
    const { sent, m, h } = setup({ B: 'reset' })
    h.press('B'); vi.advanceTimersByTime(500); m.B = 'off'; h.recheck(); vi.advanceTimersByTime(1000)
    expect(sent).toEqual([])
  })
  it('one hold per slot: pressing again while held does not double-send', () => {
    const { sent, h } = setup({ C: 'end' })
    h.press('C'); vi.advanceTimersByTime(500); h.press('C'); vi.advanceTimersByTime(1500); expect(sent).toEqual(['end'])
  })
  it('an off button does nothing', () => {
    const { sent, h } = setup({}); h.press('A'); h.press('B'); h.press('C'); vi.advanceTimersByTime(2000); expect(sent).toEqual([])
  })
  it('blur cancels every hold', () => {
    const { sent, h } = setup({ A: 'start', B: 'reset' })
    h.press('A'); h.press('B'); vi.advanceTimersByTime(500); h.cancel(); vi.advanceTimersByTime(2000); expect(sent).toEqual([])
  })
})

describe('driving the base', () => {
  const ready = { gate: ['start', 'x'] as Gate, lost: false, session: { live: false, busy: null, homing: null }, robot: { feed: 'running', power: { plug: 0 } }, lidarFresh: true }
  it('only from READY, with robot data and a fresh LiDAR view', () => {
    expect(driveBlock(ready)).toBeNull()
    expect(driveBlock({ ...ready, lost: true })).toBe('no link')
    expect(driveBlock({ ...ready, gate: null })).toMatch(/task is running/)
    expect(driveBlock({ ...ready, gate: ['pause', 'x'] })).toBe('PAUSED')
    expect(driveBlock({ ...ready, gate: ['stop', 'x'] })).toMatch(/STOPPED/)
    expect(driveBlock({ ...ready, robot: { feed: 'running', power: { plug: 1 } } })).toMatch(/charger/)
    expect(driveBlock({ ...ready, robot: { feed: 'down' } })).toBe('no robot data')
    expect(driveBlock({ ...ready, lidarFresh: false })).toMatch(/blind/)
    expect(driveBlock({ ...ready, session: { ...ready.session, homing: 'saving a pose' } })).toMatch(/busy/)
  })
  const c = { front: 0.3, back: 2, left: 0.21, right: 1 }
  it('a step must fit with 15 cm to spare', () => {
    expect(stepBlock(c, 'f', 0.1)).toBeNull()          // 0.30 >= 0.25
    expect(stepBlock(c, 'f', 0.25)).toMatch(/front/)    // 0.30 < 0.40
    expect(stepBlock(c, 'l', 0.05)).toBeNull()          // 0.21 >= 0.20
    expect(stepBlock(c, 'l', 0.1)).toMatch(/left/)
    expect(stepBlock(null, 'f', 0.05)).toBe('no clearance yet')
  })
  it('a turn needs 20 cm all round', () => {
    expect(stepBlock(c, 'cw', 0.1)).toBeNull()
    expect(stepBlock({ ...c, left: 0.19 }, 'ccw', 0.1)).toMatch(/too close to turn/)
  })
  it('a station: at most 2 m, on this boot, and it must fit', () => {
    const here = { x: 0, y: 0, yaw: 0 }, wide = { front: 5, back: 5, left: 5, right: 5 }
    expect(stationBlock({ x: 1, y: 0, yaw: 0 }, here, 'b1', wide)).toBeNull()
    expect(stationBlock({ x: 2.5, y: 0, yaw: 0 }, here, 'b1', wide)).toMatch(/at most 2 m/)
    expect(stationBlock({ x: 1, y: 0, yaw: 0, boot: 'b0' }, here, 'b1', wide)).toMatch(/restarted/)
    expect(stationBlock({ x: 1, y: 0, yaw: 0 }, null, 'b1', wide)).toMatch(/Odometry/)
    expect(stationBlock({ x: 1, y: 0, yaw: 0 }, here, 'b1', { ...wide, front: 1 })).toMatch(/front/)
    expect(stationBlock({ x: 0, y: 0, yaw: 1 }, here, 'b1', { ...wide, back: 0.1 })).toMatch(/too close to turn/)
    expect(stationBlock(undefined, here, 'b1', wide)).toBe('no such station')
  })
})

import { escStops, HOLD, KEY, LABEL, OFF_LABEL, pauseOn, primaryAction, slotButton, stopLabel } from './rules'

describe('the primary action per state (what Start session / Retry / G read; plan e3)', () => {
  const P = (gate: Gate, extra: Partial<SafetyState['session']> = {}, lost = false, fault = false) => primaryAction({ ...S(gate, extra, lost), fault })
  it('the table', () => {
    expect(P(undefined).label).toBe('Connecting…')
    expect(P(null, {}, true).id).toBe('none')
    expect(P(['start', 'x'], { live: true, busy: 'starting', state: 'starting' }).id).toBe('none')
    expect(P(null, { live: true, state: 'live' }).id).toBe('pause')
    expect(P(['stop', 'x']).id).toBe('reset')
    expect(P(['stop', 'x'], {}, false, true).id).toBe('clear_fault')
    expect(P(null, {}, false, true).id).toBe('pause')  // a fault while moving: pause first
    expect(P(['pause', 'x'], { live: true }).id).toBe('resume')
    expect(P(['start', 'x'], { live: true, state: 'ready' }).id).toBe('go')
    expect(P(['start', 'x'], { live: true, state: 'live' }).id).toBe('start')
    expect(P(['start', 'x']).id).toBe('start_session')
    expect(P(['start', 'x'], { state: 'error' }).id).toBe('retry')
    expect(P(['start', 'x'], { state: 'error', error: { step: 'arm', label: 'Robot connection (GDK)' } }).label).toBe('Retry from robot connection')
    expect(P(['start', 'x'], { state: 'error', error: null }).label).toBe('Retry the start')
    expect(P(['stop', 'x'], { state: 'error', error: { step: 'reset', label: 'Arms at the start pose (RESET)' } }).id).toBe('reset')  // STOPPED: RESET first, then retry
    expect(P(['start', 'x'], { state: 'ended' }).id).toBe('start_session')
    expect(P(['start', 'x'], { homing: 'driving to the start pose' }).id).toBe('none')
    expect(P(['start', 'x'], { live: true, busy: 'ending' }).id).toBe('none')
  })
  it('a primary on a key does exactly what that key does (same slot, same mode, same hold)', () => {
    const states: SafetyState[] = [S(null, { live: true }), S(['stop', 'x']), S(['pause', 'x'], { live: true }), S(['start', 'x'], { live: true, state: 'ready' }),
      S(['start', 'x'], { live: true, state: 'live' }), S(['stop', 'x'], { live: true })]
    const MODE: Record<string, Mode> = { pause: 'pause', reset: 'reset', resume: 'resume', go: 'go', start: 'start' }
    for (const s of states) {
      const p = primaryAction(s)
      expect(p.slot, p.id).toBeTruthy()
      expect(slotMode(s, p.slot!)).toBe(MODE[p.id])
      expect(!!p.hold).toBe(!!HOLD[MODE[p.id]])
    }
  })
  it('never two primaries:no state offers PAUSE as primary while the gate is closed', () => {
    for (const k of ['start', 'pause', 'stop']) expect(primaryAction(S([k, 'x'], { live: true })).id).not.toBe('pause')
  })
})

describe('the chrome safety bar: the old three buttons (user 12-15) plus STOP', () => {
  const bar = (s: SafetyState) => (['A', 'B', 'C'] as Slot[]).map(x => slotButton(s, x))
  const labels = (s: SafetyState) => bar(s).map(b => (b.off ? '(' + b.label + ')' : b.label) + (b.hold ? ' hold' : ''))
  it('keys: Space, R, E', () => {
    expect(bar(S(['start', 'x'])).map(b => b.key)).toEqual(['Space', 'R', 'E'])
    expect(KEY).toEqual({ A: 'Space', B: 'R', C: 'E' })
  })
  it('START (no session): START hold, RESET hold, END SESSION greyed', () => {
    expect(labels(S(['start', 'x']))).toEqual(['START hold', 'RESET hold', '(END SESSION)'])
    expect(labels(S(['start', 'x'], { live: true, state: 'live' }))).toEqual(['START hold', 'RESET hold', 'END SESSION hold'])
  })
  it('READY (session loaded, gate at START): START turns GO (hold)', () => {
    expect(labels(S(['start', 'x'], { live: true, state: 'ready' }))).toEqual(['GO hold', 'RESET hold', 'END SESSION hold'])
  })
  it('MOVING / IDLE: PAUSE tap, RESET greyed (PAUSE first), END SESSION hold', () => {
    expect(labels(S(null, { live: true, state: 'live' }))).toEqual(['PAUSE', '(RESET)', 'END SESSION hold'])
    expect(labels(S(null))).toEqual(['PAUSE', '(RESET)', '(END SESSION)'])  // a script run: no session to end
  })
  it('PAUSED: RESUME hold, RESET hold, END SESSION hold', () => {
    expect(labels(S(['pause', 'x'], { live: true }))).toEqual(['RESUME hold', 'RESET hold', 'END SESSION hold'])
  })
  it('STOPPED: the first button greyed, RESET hold, END SESSION hold', () => {
    expect(labels(S(['stop', 'x'], { live: true }))).toEqual(['(PAUSE)', 'RESET hold', 'END SESSION hold'])
  })
  it('RESETTING: PAUSE tap, RESET greyed', () => {
    expect(labels(S(null, { live: true, homing: 'driving the arms to' }))).toEqual(['PAUSE', '(RESET)', 'END SESSION hold'])
  })
  it('STARTING: only STOP (a tap, on the third button)', () => {
    expect(labels(S(['start', 'x'], { live: true, busy: 'starting', state: 'starting' }))).toEqual(['(PAUSE)', '(RESET)', '(END SESSION)'])
  })
  it('link lost / not heard yet: all three greyed (the red STOP is never disabled)', () => {
    expect(bar(S(null, { live: true }, true)).every(b => b.off)).toBe(true)
    expect(bar(S(undefined)).every(b => b.off)).toBe(true)
    expect(stopLabel(S(null, {}, true))).toBe('LINK LOST')
  })
  it('a button is exactly its key: the same slotMode, a hold iff HOLD, its label from LABEL', () => {
    const states: SafetyState[] = [S(['start', 'x']), S(['start', 'x'], { live: true, state: 'ready' }), S(null, { live: true }), S(['pause', 'x'], { live: true }),
      S(['stop', 'x']), S(['start', 'x'], { state: 'starting' }), S(null, {}, true)]
    for (const s of states) for (const x of ['A', 'B', 'C'] as Slot[]) {
      const b = slotButton(s, x), m = slotMode(s, x)
      expect(b.mode).toBe(m)
      expect(b.hold).toBe(!!HOLD[m])
      expect(b.label).toBe(m === 'off' ? OFF_LABEL[x] : LABEL[m])
    }
  })
})

describe('STOP and Esc', () => {
  it('PAUSE only when something can move; STOP always, its words follow the state', () => {
    expect(pauseOn(S(null))).toBe(true)
    expect(pauseOn(S(['start', 'x']))).toBe(false)
    expect(pauseOn(S(null, {}, true))).toBe(false)
    expect(stopLabel(S(['stop', 'x']))).toBe('STOPPED')
    expect(stopLabel(S(['start', 'x'], { state: 'starting' }))).toBe('STOP START')
    expect(stopLabel(S(null, {}, true))).toBe('LINK LOST')
    expect(stopLabel(S(null))).toBe('STOP')
  })
  it('Esc stops whenever something moves or may move, not a still robot at START', () => {
    expect(escStops(S(null))).toBe(true)
    expect(escStops(S(['pause', 'x']))).toBe(true)
    expect(escStops(S(['start', 'x'], { state: 'starting' }))).toBe(true)
    expect(escStops(S(['start', 'x'], { homing: 'checking the pose' }))).toBe(true)
    expect(escStops(S(['start', 'x']))).toBe(false)
    expect(escStops(S(['stop', 'x']))).toBe(false)
  })
})

import { stopShowsReset } from './rules'
describe('STOP and RESET share one button (user 12-15: start/pause/resume, stop/reset, end)', () => {
  it('is RESET only where STOP has nothing to halt: latched STOPPED or waiting at START', () => {
    expect(stopShowsReset(S(['stop', 'x']))).toBe(true)
    expect(stopShowsReset(S(['start', 'x']))).toBe(true)
  })
  it('is STOP whenever something moves or may move', () => {
    expect(stopShowsReset(S(null, { live: true }))).toBe(false)  // gate open
    expect(stopShowsReset(S(['pause', 'x'], { live: true }))).toBe(false)  // paused task
    expect(stopShowsReset(S(['start', 'x'], { live: true, busy: null, homing: 'reset' }))).toBe(false)  // resetting
    expect(stopShowsReset(S(['start', 'x'], { live: true, state: 'starting' }))).toBe(false)  // a session starting
  })
  it('is STOP when the link is lost or the gate unheard', () => {
    expect(stopShowsReset({ ...S(['stop', 'x']), lost: true })).toBe(false)
    expect(stopShowsReset(S(undefined))).toBe(false)
  })
})
