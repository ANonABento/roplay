import { describe, expect, it } from 'vitest'
import { alarmIds, chimeDue, clearChecks, clearReady, codeText, CHIME_EVERY_S, CHIME_LOUD_S, clearable, ESCALATE_S, faultActive, faultChip, freshFaults, NODATA_S, type FaultRec, type FaultsMsg } from './faults'

const T = 1000
const rec = (o: Partial<FaultRec> = {}): FaultRec => ({
  id: 'joint:j1', kind: 'joint', code: 0xFF57, text: 'j1 error 65367', prio: 'high', state: 'unack', present: true, source: 'robot',
  first_at: T, raised_at: T, last_at: T, cleared_at: null, count: 1, acked_at: null, acked_by: null, shelved_until: null, shelved_by: null, ...o,
})
const msg = (list: FaultRec[], nodata = false): FaultsMsg => ({ t: 'faults', list, history: [], nodata, data_at: T, shelve_min: [15, 60, 240], log_scan: null })

describe('faults chip (ISA-18.2 on the page)', () => {
  it('no data is never "no faults"', () => {
    expect(faultChip(null, T).level).toBe('nodata')
    expect(faultChip(msg([], true), T).level).toBe('nodata')
    expect(faultChip(msg([]), T).level).toBe('none')
  })
  it('new = alarm, seen = acked (steady), gone-unseen = amber, unacknowledged too long = loud', () => {
    expect(faultChip(msg([rec()]), T + 1).level).toBe('alarm')
    expect(faultChip(msg([rec({ state: 'acked' })]), T + 1).level).toBe('acked')
    expect(faultChip(msg([rec({ state: 'rtn_unack', present: false })]), T + 1).level).toBe('gone')
    expect(faultChip(msg([rec()]), T + ESCALATE_S + 1).level).toBe('loud')
    expect(faultChip(msg([rec(), rec({ id: 'mc', state: 'acked' })]), T).text).toBe('2 faults · 1 new')
    // an old gone-unseen one (the vendor log's) does not make a fresh one loud
    expect(faultChip(msg([rec({ raised_at: T + 500 }), rec({ id: 'log:x', state: 'rtn_unack', present: false })]), T + 501).level).toBe('alarm')
  })
  it('a shelved fault neither flashes nor chimes but still counts as there', () => {
    const m = msg([rec({ shelved_until: T + 900 })])
    expect(faultChip(m, T + 1).level).toBe('acked')
    expect(chimeDue(m, T + 1, null, new Set())).toBe(false)
    expect(faultActive(m)).toBe(true)
  })
})

describe('the chime (Q6: faults only, unacknowledged)', () => {
  it('sounds for a new alarm at once, then every CHIME_EVERY_S, faster once escalated, never after ack', () => {
    const m = msg([rec()])
    expect(chimeDue(m, T, null, new Set())).toBe(true)
    const seen = alarmIds(m, T)
    expect(chimeDue(m, T + 1, T, seen)).toBe(false)
    expect(chimeDue(m, T + CHIME_EVERY_S, T, seen)).toBe(true)
    expect(chimeDue(m, T + ESCALATE_S + CHIME_LOUD_S + 1, T + ESCALATE_S + 1, seen)).toBe(true)
    expect(chimeDue(msg([rec({ state: 'acked' })]), T + 999, T, seen)).toBe(false)
  })
  it('a fault that is back (count + 1) chimes again at once; one gone-unseen does not', () => {
    const seen = alarmIds(msg([rec()]), T)
    expect(chimeDue(msg([rec({ count: 2 })]), T + 2, T, seen)).toBe(true)
    expect(chimeDue(msg([rec({ state: 'rtn_unack', present: false })]), T + 99, null, new Set())).toBe(false)
  })
})

describe('what the primary action and the clear look at', () => {
  it('Clear fault only while the robot still reports one; e-stops and log lines are not cleared in software', () => {
    expect(faultActive(msg([rec({ state: 'rtn_unack', present: false })]))).toBe(false)
    expect(faultActive(msg([rec({ state: 'acked' })]))).toBe(true)
    expect(clearable(rec())).toBe(true)
    expect(clearable(rec({ kind: 'estop' }))).toBe(false)
    expect(clearable(rec({ source: 'vendor log', present: false }))).toBe(false)
  })
})

describe('the guided clear\'s checklist mirrors the robot\'s interlocks', () => {
  const base = { gate: ['stop', 'x'] as [string, string], lost: false, mine: true, owner: { kind: 'none', label: 'none' }, homing: null, faults: msg([rec()]) }
  const bad = (o: object) => clearChecks({ ...base, ...o }).filter(c => !c.ok).map(c => c.id)
  it('ready only at STOP, with control, nothing holding the arm, fresh data, no e-stop and something to clear', () => {
    expect(clearReady(clearChecks(base))).toBe(true)
    expect(bad({ gate: ['start', 'x'] })).toEqual(['stop'])
    expect(bad({ gate: null })).toEqual(['stop'])
    expect(bad({ mine: false })).toEqual(['control'])
    expect(bad({ owner: { kind: 'script', label: 'script: rally_play' } })).toEqual(['idle'])
    expect(bad({ homing: 'clearing a fault' })).toEqual(['idle'])
    expect(bad({ faults: msg([rec()], true) })).toEqual(['data'])
    expect(bad({ faults: msg([rec(), rec({ id: 'estop:left_arm', kind: 'estop', text: 'left arm e-stop' })]) })).toEqual(['estop'])
    expect(bad({ faults: msg([rec({ state: 'rtn_unack', present: false })]) })).toEqual(['fault'])
  })
})

describe('codes', () => {
  it('a 64-bit vendor code is shown exactly from its hex string (a JS number would round it)', () => {
    expect(codeText({ code: 72906417014571010, hex: '0x103040000000002' })).toBe('0x103040000000002')
    expect(codeText({ code: 0xFF57 })).toBe('0xFF57')
    expect(codeText({ code: 3 })).toBe('3')
  })
})

describe('a stale report is NO DATA, never "no fault" (polish 12-14 #3)', () => {
  const m = (data_at: number | null, nodata = false) => ({ t: 'faults' as const, list: [], history: [], nodata, data_at, shelve_min: [15], log_scan: null })
  it('the list pushed 38.8 s ago with no fresher stamp: NO DATA, and the chip says so', () => {
    const f = freshFaults(m(1000), null, 1038.8)!
    expect(f.nodata).toBe(true)
    expect(faultChip(f, 1038.8).level).toBe('nodata')
    expect(clearChecks({ gate: ['stop', ''], lost: false, mine: true, faults: f }).find(c => c.id === 'data')!.ok).toBe(false)
  })
  it('the health message\'s 1 Hz stamp keeps a list pushed long ago fresh', () => {
    const f = freshFaults(m(1000), 1038.5, 1038.8)!
    expect([f.nodata, f.data_at]).toEqual([false, 1038.5])
    expect(faultChip(f, 1038.8).level).toBe('none')
  })
  it('the threshold is the server\'s own when it sends one; never reported is NO DATA; the server\'s NO DATA wins', () => {
    expect(freshFaults({ ...m(1000), nodata_s: 10 }, null, 1008)!.nodata).toBe(false)
    expect(freshFaults(m(1000), null, 1000 + NODATA_S + 0.1)!.nodata).toBe(true)
    expect(freshFaults(m(null), null, 5)!.nodata).toBe(true)
    expect(freshFaults(m(1000, true), 1001, 1001)!.nodata).toBe(true)
    expect(freshFaults(null, 1, 1)).toBeNull()
  })
})
