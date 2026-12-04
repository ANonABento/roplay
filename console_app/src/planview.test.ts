import { describe, expect, it } from 'vitest'
import { at, homeAfter, itemAt, jointsAt, normRun, realVerdict, runUrl, span, stageAt, type Traj } from './planview'

const tr: Traj = {
  hz: 25, names: ['a', 'g'], t: [0.5, 0.54, 0.58, 0.62], q: [[0, 0], [0.4, null], [0.8, -0.2], [0.8, -0.4]],
  const: { left: 1.25 }, stages: [[0.5, ''], [0.54, 'pick:reach:obj_3'], [0.58, 'discard:carry:obj_3'], [0.62, '']],
  item: { name: 'obj_3', pose: [[0.7, 0, 0.8, 1, 0, 0, 0], [0.7, 0, 0.8, 1, 0, 0, 0], [0.7, 0, 0.9, 1, 0, 0, 0], [0.9, -0.3, 0.8, 1, 0, 0, 0]] },
}

describe('plan view replay', () => {
  it('finds the sample at or before t', () => {
    expect(at(tr.t, 0)).toBe(0); expect(at(tr.t, 0.55)).toBe(1); expect(at(tr.t, 0.58)).toBe(2); expect(at(tr.t, 9)).toBe(3)
    expect(span(tr)).toEqual([0.5, 0.62])
  })
  it('interpolates the moving joints, keeps the still ones, bridges a missing reading', () => {
    const q = jointsAt(tr, 0.52)
    expect(q.a).toBeCloseTo(0.2); expect(q.left).toBe(1.25); expect(q.g).toBe(0)
    expect(jointsAt(tr, 0.56).g).toBe(-0.2)  // the reading at 0.54 is missing: the next one
    expect(jointsAt(tr, 5).a).toBe(0.8)
  })
  it('says the stage, and home after the drop', () => {
    expect(stageAt(tr, 0.5)).toEqual(['', 'start'])
    expect(stageAt(tr, 0.55)).toEqual(['pick', 'reach'])
    expect(stageAt(tr, 0.6)).toEqual(['discard', 'carry'])
    expect(stageAt(tr, 0.7)).toEqual(['', 'home'])
  })
  it('moves the item with the run', () => {
    expect(itemAt(tr, 0.59)![2]).toBe(0.9)
    expect(itemAt({ ...tr, item: undefined }, 0.59)).toBeNull()
  })
  it('keeps the slashes in run urls', () => {
    expect(runUrl('a1/2026 x.traj.json')).toBe('/runs/a1/2026%20x.traj.json')
  })
})

describe('a run log in one shape', () => {
  it('maps a real live session\'s out to the real run, drops a scene logged as a path', () => {
    const x = normRun({ live: true, real: true, scene: 'data/robot/a4/demo_table.yaml', out: { why: 'MotionStopped: STOP', held_for_operator: true } }, 'a4/20261204_101010_live_real.json')
    expect(x.real_out.ok).toBe(false); expect(x.scene).toBeUndefined()
    expect(homeAfter(x.real_out)).toMatch(/^not tried: held for the operator/)
    expect(normRun({ live: true, real: false, out: { home_ok: true } }, 'a4/x.json').real_out).toBeUndefined()
  })
  it('shows a pick_place real run\'s verdict and the way home after an error', () => {
    const x = normRun({ item: 'obj_2', scene: { items: [] }, rehearsal: { ok: true, why: 'done' }, real: { ok: false, why: 'ValueError: x', recover: { home_ok: true }, wall_s: 12 } }, 'a1/20261204_101010_obj_2.json')
    expect(x.real).toBe(true); expect(x.wall_s).toBe(12); expect(x.scene).toEqual({ items: [] })
    expect(homeAfter(x.real_out)).toBe('yes'); expect(realVerdict(x.real_out)).toBe('failed')
    expect(realVerdict({ ok: true })).toBe('done (unchecked)')
    expect(homeAfter({ home_skipped: 'the hand holds can_0' })).toBe('not tried: the hand holds can_0')
  })
})
