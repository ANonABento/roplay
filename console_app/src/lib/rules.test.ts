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
    expect(row(S(['start', 'x'], { live: true, busy: 'starting', state: 'starting' }))).toEqual(['off', 'off', 'stop'])
    expect(row(S(['start', 'x'], { live: true, busy: 'starting', state: 'starting', homing: 'driving' }))).toEqual(['off', 'off', 'stop'])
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
