import { describe, expect, it } from 'vitest'
import type { ClassCaps, Frames, RunSpec, SkillRow, SpeedInfo } from './api'
import { boxNames, frameAt, freeName, groupSkills, lerpRow, normSpec, rateText, sameSpec, speedAt } from './logic'

const info: SpeedInfo = { joints: ['a', 'b'], peaks: { vel: [0.2, 0.1], acc: 0.4, link: 0.1 }, time_scale: 10, duration_s: 50,
  tape_class: 'near', classes: [], robot_class: 'near' }
const near: ClassCaps = { name: 'near', vel: [0.285, 0.285], acc: 0.5, link: 0.245, refused_above: 0.3, robot: true, where: {},
  fastest_time_scale: 0, binds: '', asks: {} }

describe('speed at a time scale', () => {
  it('scales speed by 1/f and acceleration by 1/f², and names what binds', () => {
    const same = speedAt(info, near, 10)
    expect(same.limits.speed.reached).toBeCloseTo(0.2); expect(same.limits.acc.reached).toBeCloseTo(0.4)
    expect(same.binds).toBe('acc'); expect(same.over).toEqual([]); expect(same.duration_s).toBeCloseTo(50)
    const twice = speedAt(info, near, 5)  // twice as fast: speeds x2, acceleration x4
    expect(twice.limits.speed.reached).toBeCloseTo(0.4); expect(twice.limits.acc.reached).toBeCloseTo(1.6)
    expect(twice.over).toEqual(['speed', 'acc']); expect(twice.duration_s).toBeCloseTo(25)
  })
  it('leaves a limit the class does not set out of the binding', () => {
    const vendor = { ...near, acc: null, link: null }
    const sp = speedAt(info, vendor, 10)
    expect(sp.limits.acc.ratio).toBeNull(); expect(sp.binds).toBe('speed')
  })
})

describe('the list and the runs', () => {
  const row = (id: string, group: string, extra: Partial<SkillRow> = {}): SkillRow =>
    ({ id, name: id.split('/')[1], source: id.split('/')[0], file: '', kind: 'gesture', group, runnable: true, error: null, ...extra })
  it('groups skills in a fixed order and filters by name or class', () => {
    const rows = [row('r/pick', 'planned actions'), row('g/wave', 'gestures', { speed: { class: 'transit' } }), row('r/rldx', 'learned actions')]
    expect(groupSkills(rows, '').map(g => g[0])).toEqual(['gestures', 'planned actions', 'learned actions'])
    expect(groupSkills(rows, 'transit').map(g => g[1].map(r => r.id))).toEqual([['g/wave']])
  })
  it('reads gate rates, finds frames and blends between them', () => {
    expect(rateText([{ successes: 6, n: 6, scope: '', by_category: {} }, { successes: 4, n: 6, scope: '', by_category: {} }])).toBe('6/6 · 4/6')
    const f: Frames = { from: 0, n: 3, time: [0, 0.05, 0.1], q: [[0], [1], [2]], base: [], b: [] }
    expect(frameAt(f, -1)).toEqual([0, 0]); expect(frameAt(f, 1)).toEqual([2, 0])
    const [k, u] = frameAt(f, 0.075)
    expect(k).toBe(1); expect(u).toBeCloseTo(0.5); expect(lerpRow(f.q[1], f.q[2], u)[0]).toBeCloseTo(1.5)
  })
  it('knows the rehearsed run by its settings, whatever their order or spelling', () => {
    const a: RunSpec = { skill: 'g/wave', scene: 'open', seed: 0, speed_class: 'near', params: { amp: 0.5 }, obstacles: [] }
    const server = { obstacles: [], params: { amp: 0.5 }, speed_class: 'near', item: null, time_scale: null, start: null, look: null, seed: 0, scene: 'open', skill: 'g/wave' }
    expect(sameSpec(normSpec(a), server as RunSpec)).toBe(true)
    expect(sameSpec(normSpec({ ...a, params: { amp: 0.6 } }), server as RunSpec)).toBe(false)
  })
  it('names new boxes and finds the person\'s boxes among body names', () => {
    expect(freeName([{ name: 'box_1', x: 0, y: 0, z: 0, size: [1, 1, 1] }], 'box')).toBe('box_2')
    expect(boxNames(['arm_r_link5', 'obstacle_bench_box_1', 'bench_pillar_2', 'obstacle_pillar_0'])).toEqual(['box_1', 'pillar_2'])
  })
})
