import { describe, expect, it } from 'vitest'
import { at, gateFlags, homeAfter, itemAt, jointsAt, keepoutVolume, shellFaces, normRun, realVerdict, runUrl, span, stageAt, type Traj } from './planview'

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
  it('a live real session shows its safety so far (safety_now, after each tool) until close() writes the receipt', () => {
    const now = { commands_checked: 900, violations: [], tube_max_mrad: 12.5, ticks: 900 }
    const x = normRun({ live: true, real: true, out: {}, safety_now: now }, 'a4/20261208_101010_live_real.json')
    expect(x.real_out.safety).toEqual(now); expect(x.real_out.safety_live).toBe(true)
    const done = normRun({ live: true, real: true, out: { safety: { ok: true } }, safety_now: now }, 'a4/x_live_real.json')
    expect(done.real_out.safety).toEqual({ ok: true }); expect(done.real_out.safety_live).toBeUndefined()
    expect(normRun({ live: true, real: true, out: {}, safety_now: { error: 'x' } }, 'a4/y.json').real_out.safety).toBeUndefined()
  })
  it('a live session\'s per-pick log (a4/picks) reads like a pick_place run', () => {
    const x = normRun({ item: 'can_0', scene: { items: [] }, rehearsal: { ok: true, why: 'done' }, real: { ok: false, why: 'slipped' } }, 'a4/picks/20261208_101010_can_0.json')
    expect(x.rehearsals).toEqual([{ item: 'can_0', ok: true, why: 'done', hits: undefined, summary: undefined }]); expect(x.real).toBe(true)
  })
  it('shows a pick_place real run\'s verdict and the way home after an error', () => {
    const x = normRun({ item: 'obj_2', scene: { items: [] }, rehearsal: { ok: true, why: 'done' }, real: { ok: false, why: 'ValueError: x', recover: { home_ok: true }, wall_s: 12 } }, 'a1/20261204_101010_obj_2.json')
    expect(x.real).toBe(true); expect(x.wall_s).toBe(12); expect(x.scene).toEqual({ items: [] })
    expect(homeAfter(x.real_out)).toBe('yes'); expect(realVerdict(x.real_out)).toBe('failed')
    expect(realVerdict({ ok: true })).toBe('done (unchecked)')
    expect(homeAfter({ home_skipped: 'the hand holds can_0' })).toBe('not tried: the hand holds can_0')
  })
})

describe('what the rehearsal gate checked against', () => {
  it('names the obstacles a refused rehearsal came too close to, and an entry into unseen space', () => {
    const log = { rehearsal: { ok: false, hits: ['gripper_r_link1|obstacle_seen_4'], clearance: { violations: [
      { pair: 'arm_r_link5|obstacle_seen_2', kind: 'world' }, { pair: 'arm_r_link4|unseen space', kind: 'unseen' },
      { pair: 'arm_r_link5|table_demo', kind: 'world' }] } } }
    expect(gateFlags(log)).toEqual({ obstacles: ['seen_2', 'seen_4'], unseen: true })
    expect(gateFlags({ rehearsal: { ok: true, clearance: { violations: [] } } })).toEqual({ obstacles: [], unseen: false })
    expect(gateFlags(null)).toEqual({ obstacles: [], unseen: false })
  })
  it('draws the unseen space as its outer surface only, merged into rectangles', () => {
    const area = (f: { pos: number[]; idx: number[] }) => {
      let A = 0
      for (let t = 0; t < f.idx.length; t += 3) {
        const [a, b, c] = [0, 1, 2].map(i => f.pos.slice(f.idx[t + i] * 3, f.idx[t + i] * 3 + 3))
        const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]]
        A += Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2
      }
      return A
    }
    // two boxes side by side make one 2 x 1 x 1 block: 6 rectangles, the face between them not drawn
    const two = shellFaces({ lo: [1, 0, 0], res: 0.5, shape: [3, 2, 2], boxes: [[0, 0, 0, 1, 1, 1], [1, 0, 0, 2, 1, 1]] })
    expect(two.idx.length / 6).toBe(6)
    expect(area(two)).toBeCloseTo(2 * (1 * 0.5 + 1 * 0.5 + 0.5 * 0.5))
    expect(Math.min(...two.pos.filter((_, i) => i % 3 === 0))).toBe(1)  // in the grid's frame: lo + cells x res
    expect(Math.max(...two.pos.filter((_, i) => i % 3 === 0))).toBe(2)
    // a block filling the grid: its faces on the grid's edge are drawn
    expect(shellFaces({ lo: [0, 0, 0], res: 1, shape: [2, 2, 2], boxes: [[0, 0, 0, 2, 2, 2]] }).idx.length / 6).toBe(6)
    expect(shellFaces({ lo: [0, 0, 0], res: 1, shape: [2, 2, 2], boxes: [] }).pos).toEqual([])
  })
  it('sums the unseen volume', () => {
    expect(keepoutVolume({ lo: [0, 0, 0], res: 0.1, shape: [4, 4, 4], boxes: [[0, 0, 0, 2, 1, 1], [0, 1, 0, 1, 2, 3]] })).toBeCloseTo(0.005)
  })
})
