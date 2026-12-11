import { describe, expect, it } from 'vitest'
import type { Entry, SpeedScale } from '../bench/api'
import { guardSkills, limitSkills, ruleCurve, scaler, ticks } from './logic'

const scale: SpeedScale = { min: 0.2, max: 2.0, robot: 0.3, margin: 0.95, link_share: 0.98, measured_stops: [],
  points: [{ v: 0.3, from: 'near', acc: 0.5, link: 0.25 }, { v: 1.5, from: 'transit', acc: 2.0, link: 1.0 }] }
const e = (name: string, kind: Entry['kind'], how: Entry['how'], guards: string[]): Entry => ({ id: name, name, kind, how, summary: '', brain: false,
  tool: null, handwritten: false, skill: null, versions: [], twin: null, why_no_twin: null, guards, safety_mode: null, implements: null,
  implemented_by: [], real_ok: false, error: null })

describe('what a limit or a guard applies to', () => {
  const es = [e('wave', 'gesture', null, ['speed_cap']), e('pick', 'action', 'planned', ['speed_cap', 'motion_gate']), e('say', 'other', null, [])]
  it('finds the skills by the guards they name and by the kinds a limit holds for', () => {
    expect(guardSkills({ id: 'motion_gate' }, es).map(x => x.name)).toEqual(['pick'])
    expect(limitSkills({ applies: ['gesture', 'planned', 'learned'] }, es).map(x => x.name)).toEqual(['wave', 'pick'])
    expect(limitSkills({ applies: ['planned'] }, es).map(x => x.name)).toEqual(['pick'])
  })
})

describe('the speed rule chart', () => {
  it('draws the rule from the slider\'s low end to the ceiling, flat past the transit point', () => {
    const acc = ruleCurve(scale, 'acc')
    expect(acc[0]).toEqual([0.2, 0.5]); expect(acc[acc.length - 1]).toEqual([2.0, 2.0])
    const s = scaler(scale, 2)
    expect(s.v(s.x(1.5))).toBeCloseTo(1.5); expect(s.y(0)).toBeGreaterThan(s.y(2))
  })
  it('makes round ticks', () => {
    expect(ticks(2)).toEqual([0, 0.5, 1, 1.5, 2]); expect(ticks(0.3)).toEqual([0, 0.1, 0.2, 0.3]); expect(ticks(0)).toEqual([0])
  })
})
