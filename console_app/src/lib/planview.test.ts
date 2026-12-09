import { describe, expect, it } from 'vitest'
import { at, jointsAt, shellFaces, runUrl, span, type Traj } from './planview'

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
  it('keeps the slashes in run urls', () => {
    expect(runUrl('a1/2026 x.traj.json')).toBe('/runs/a1/2026%20x.traj.json')
  })
})

describe('what the rehearsal gate checked against', () => {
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
})
