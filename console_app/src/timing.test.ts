import { describe, expect, it } from 'vitest'
import { fmtS, slowest, stageSegs, STAGES, total } from './timing'

describe('look timing', () => {
  const look = { capture: 3, scene: 2, segment: 10, find: 5, fit: 4, write: 0.5, other: 0.5, total: 25 }
  it('orders the stages capture -> rehearse, with write / other after fit', () => {
    const k = stageSegs(look, { plan_s: 2, rehearse_s: 3, total_s: 5 }).map(s => s.k)
    expect(k).toEqual(['capture', 'scene', 'segment', 'find', 'fit', 'write', 'other', 'plan', 'rehearse'])
  })
  it('shares add up to 1 over the look and its rehearsal', () => {
    const segs = stageSegs(look, { plan_s: 2, rehearse_s: 3, total_s: 5 })
    expect(segs.reduce((a, s) => a + s.frac, 0)).toBeCloseTo(1, 6)
    expect(segs.find(s => s.k === 'segment')!.frac).toBeCloseTo(10 / 30, 6)
  })
  it('keeps every stage in the row, not logged as null (12-05 looks: no capture / find)', () => {
    const segs = stageSegs({ scene: 26.96, segment: 1.36, fit: 2.32, other: 15.87, total: 46.5 }, null)
    expect(segs.map(s => s.k)).toEqual(['capture', 'scene', 'segment', 'find', 'fit', 'other', 'plan', 'rehearse'])
    expect(segs.find(s => s.k === 'capture')!.s).toBeNull()
    expect(segs.find(s => s.k === 'plan')!.s).toBeNull()
    expect(total({ scene: 26.96, total: 46.5 }, null)).toBe(46.5)
  })
  it('a rehearsal alone still has a total', () => {
    expect(total(null, { plan_s: 1, rehearse_s: 2 })).toBe(3)
    expect(total(null, null)).toBeNull()
    expect(total({ capture: 1, scene: 2 }, null)).toBe(3)
  })
  it('names the slowest stage and formats seconds', () => {
    expect(slowest(stageSegs(look, null))!.k).toBe('segment')
    expect(fmtS(3.14159)).toBe('3.1 s')
    expect(fmtS(0.042)).toBe('0.04 s')
    expect(fmtS(null)).toBe('—')
    expect(fmtS(123.4)).toBe('123 s')
  })
  it('has the seven stages the operator reads', () => {
    expect([...STAGES]).toEqual(['capture', 'scene', 'segment', 'find', 'fit', 'plan', 'rehearse'])
  })
})
