import { describe, expect, it } from 'vitest'
import { clamp, dayLabel, evLevel, fmtT, groupByDay, lastAt, marksOf, replayOf, spanOf, stageAt, stepMark, tOf, ticks, xOf, MIN_SPAN_S, type RunRow, type RunView } from './timeline'
import type { Ev } from './events'
import type { Traj } from './planview'

const row = (id: string, day: string, kind: RunRow['kind'] = 'session', at = 0): RunRow => ({ id, kind, day, at, label: id })
const ev = (seq: number, at: number, kind: Ev['kind'], extra: Partial<Ev> = {}): Ev => ({ t: 'event', kind, seq, boot: 1, at, ...extra })
const traj = (t: number[], stages?: [number, string][]): Traj => ({ hz: 25, names: ['j'], t, q: t.map(x => [x]), stages })
const view = (v: Partial<RunView>): RunView => ({ id: 'session:x', kind: 'session', label: 'x', t0: 100, t1: 160, ok: null, why: '', detail: {}, events: [], lines: [], traj: null, notes: [], ...v })

describe('the list', () => {
  it('groups by day, newest day first, keeping each day\'s order, only the kinds on', () => {
    const rs = [row('a', '20261214'), row('b', '20261208', 'pick'), row('c', '20261214', 'fault'), row('d', '20261213')]
    expect(groupByDay(rs).map(([d, xs]) => [d, xs.map(x => x.id)])).toEqual([['20261214', ['a', 'c']], ['20261213', ['d']], ['20261208', ['b']]])
    expect(groupByDay(rs, new Set(['pick'])).map(([d]) => d)).toEqual(['20261208'])
  })
  it('names today and yesterday, else the weekday and the date', () => {
    expect(dayLabel('20261214', '20261214')).toBe('Today')
    expect(dayLabel('20261213', '20261214')).toBe('Yesterday')
    expect(dayLabel('20261208', '20261214')).toBe('Tue 12-08')
    expect(dayLabel('20261231', '20270101')).toBe('Yesterday')  // (across a year)
  })
})

describe('the time axis', () => {
  it('is the run\'s window, or its trajectory if longer, never zero', () => {
    expect(spanOf({ t0: 10, t1: 70 })).toBe(60)
    expect(spanOf({ t0: 10, t1: 12 }, traj([0.5, 16.5]))).toBe(16)
    expect(spanOf({ t0: 10, t1: 10 })).toBe(MIN_SPAN_S)
  })
  it('maps time to pixels and back, clamped to the run', () => {
    expect(xOf(30, 60, 600)).toBe(300)
    expect(xOf(-5, 60, 600)).toBe(0); expect(xOf(99, 60, 600)).toBe(600)
    expect(tOf(150, 60, 600)).toBe(15)
    expect(tOf(-3, 60, 600)).toBe(0); expect(tOf(900, 60, 600)).toBe(60)
    expect(tOf(10, 60, 0)).toBe(0)  // (not laid out yet)
    expect(clamp(5, 3)).toBe(3)
  })
  it('labels at a 1 / 2 / 5 step that leaves room between them', () => {
    expect(ticks(60, 600, 70)).toEqual([0, 10, 20, 30, 40, 50, 60])  // 7 s wanted -> 10
    expect(ticks(16, 800, 70)).toEqual([0, 2, 4, 6, 8, 10, 12, 14, 16])  // 1.4 -> 2
    const long = ticks(3600, 700, 70)
    expect(long[1]).toBe(500)  // 360 -> 500
    expect(ticks(0, 600)).toEqual([0]); expect(ticks(10, 0)).toEqual([0])
    for (const [d, w] of [[0.7, 300], [123, 1100], [86400, 1200]]) {
      const ts = ticks(d, w, 70)
      expect((ts[1] - ts[0]) / d * w).toBeGreaterThanOrEqual(70 - 1e-6)
    }
  })
  it('writes m:ss.s, and h:mm:ss past an hour', () => {
    expect(fmtT(0)).toBe('0:00.0'); expect(fmtT(65.27)).toBe('1:05.3'); expect(fmtT(3725)).toBe('1:02:05'); expect(fmtT(-1)).toBe('0:00.0')
  })
})

describe('marks', () => {
  const v = view({
    events: [ev(2, 130, 'fault', { what: 'raised', text: 'left arm e-stop' }), ev(1, 102, 'refusal', { cmd: 'fetch', why: 'PAUSE' }), ev(3, 131, 'command', { cmd: 'stop' }), ev(4, 140, 'fault', { what: 'ack', text: 'x' })],
    lines: [{ at: 101, lvl: 'INFO', src: 'voice', msg: 'heard' }, { at: 110, lvl: 'WARN', src: 'console', msg: 'slow\ntrace' }, { at: 150, lvl: 'ERROR', src: 'voice', msg: 'crash' }],
    notes: [{ run: 'session:x', t: 45, text: 'look here', at: 0 }],
  })
  it('are the events, the warning lines and the notes, in time order, colour only for abnormal', () => {
    const ms = marksOf(v)
    expect(ms.map(m => [m.t, m.level, m.src])).toEqual([[2, 'warn', 'event'], [10, 'warn', 'line'], [30, 'bad', 'event'], [31, 'info', 'event'], [40, 'info', 'event'], [45, 'note', 'note'], [50, 'bad', 'line']])
    expect(ms[1].label).toBe('console: slow')  // (a line's first row)
    expect(ms[0].label).toBe('FETCH refused: PAUSE')  // (events.ts describe, as Activity says it)
    expect(ms.find(m => m.t === 31)!.major).toBe(false)  // a command is a short tick
    expect(evLevel(ev(1, 0, 'fault', { what: 'cleared' }))).toBe('info')
  })
  it('steps mark to mark over the major ones only', () => {
    const ms = marksOf(v)
    expect(stepMark(ms, 0, 1)).toBe(2)
    expect(stepMark(ms, 2, 1)).toBe(30)  // (the line at 10 is a short tick)
    expect(stepMark(ms, 30.02, 1)).toBe(40)  // (30 is "here")
    expect(stepMark(ms, 45, 1)).toBeNull()
    expect(stepMark(ms, 45, -1)).toBe(40)
    expect(stepMark(ms, 1, -1)).toBeNull()
  })
  it('finds the last line at or before the cursor', () => {
    expect(lastAt(v.lines, v.t0, 0)).toBe(-1)
    expect(lastAt(v.lines, v.t0, 1)).toBe(0)
    expect(lastAt(v.lines, v.t0, 30)).toBe(1)
    expect(lastAt(v.lines, v.t0, 999)).toBe(2)
    expect(lastAt([], 0, 5)).toBe(-1)
  })
})

describe('the replay', () => {
  it('poses the measured run when there is one, the plan beside it; else the rehearsal', () => {
    const reh = traj([0.5, 1, 16.5]), real = traj([2, 3, 20])
    expect(replayOf({ rehearsal: reh, real })).toMatchObject({ pose: real, plan: reh, offset: 2, what: 'the real arm (measured)' })
    expect(replayOf({ rehearsal: reh })).toMatchObject({ pose: reh, plan: null, offset: 0.5 })
    expect(replayOf({ rehearsal: reh, real: traj([]) })).toMatchObject({ pose: reh, plan: null })
    expect(replayOf(null)).toMatchObject({ pose: null, plan: null, offset: 0, what: '' })
  })
  it('names the stage under the cursor', () => {
    const tr = traj([0, 10], [[0.5, 'pick:reach:can_0'], [4.5, 'pick:grasp:can_0'], [15.5, '']])
    expect(stageAt(tr, 0.2)).toBe(''); expect(stageAt(tr, 3)).toBe('pick:reach:can_0'); expect(stageAt(tr, 5)).toBe('pick:grasp:can_0'); expect(stageAt(tr, 16)).toBe('')
    expect(stageAt(null, 3)).toBe('')
  })
})
