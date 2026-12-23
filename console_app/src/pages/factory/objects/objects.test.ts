import { describe, expect, it } from 'vitest'
import type { Obj } from './api'
import { DEFAULT_SIZE_M, GRID_COARSE_M, GRID_FINE_M, VIEW_DISTANCE_PER_RADIUS, filterObjects, gridCell, objChipCount, sizeWords, viewDistance } from './logic'

const o = (id: string, chips: Obj['chips'], extra: Partial<Obj> = {}): Obj => ({ id, name: id.replace(/_/g, ' '), names: [], sources: [], mesh: null,
  built: null, shape: null, size_m: null, mass: '', friction: '', material: null, facts: [], grip: [], memory: null, chips, ...extra })

describe('the objects list', () => {
  const os = [o('can', ['mesh'], { names: ['soda can'] }), o('cube', ['stand-in']), o('memory:red_can', ['stand-in', 'remembered'], { names: ['red can'] })]
  it('filters by how the twin has it and by any name', () => {
    expect(filterObjects(os, 'mesh', '').map(x => x.id)).toEqual(['can'])
    expect(filterObjects(os, 'remembered', '').map(x => x.id)).toEqual(['memory:red_can'])
    expect(filterObjects(os, 'all', 'can').map(x => x.id)).toEqual(['can', 'memory:red_can'])
    expect(objChipCount(os, 'stand-in')).toBe(2); expect(objChipCount(os, 'all')).toBe(3)
  })
  it('says sizes in mm and frames the camera on the item', () => {
    expect(sizeWords([0.066, 0.066, 0.122])).toBe('66 × 66 × 122 mm'); expect(sizeWords(null)).toBe('')
    expect(viewDistance([0.3, 0.4, 0])).toBeCloseTo(VIEW_DISTANCE_PER_RADIUS * 0.25)
    expect(viewDistance(null)).toBeCloseTo(VIEW_DISTANCE_PER_RADIUS * Math.hypot(DEFAULT_SIZE_M, DEFAULT_SIZE_M, DEFAULT_SIZE_M) / 2)
    expect(gridCell([0.066, 0.066, 0.122])).toBe(GRID_FINE_M); expect(gridCell([0.22, 0.22, 0.4])).toBe(GRID_COARSE_M)
  })
})
