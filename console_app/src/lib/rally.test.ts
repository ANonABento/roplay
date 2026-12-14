import { describe, expect, it } from 'vitest'
import { fitSide, fitTop, lastFlight, lineRows, personView, rallyState, sidePx, topPx, TABLE_HALF_X, type RallyMsg } from './rally'

const msg = (x: Partial<RallyMsg> = {}): RallyMsg => ({ live: true, age_s: 0.1, runs: [], stages: {}, stage: 'zone', state: 'running', at: 100, ...x })

describe('the rally state never shows silence as OK', () => {
  it('live, holding, aborted, stale, none', () => {
    expect(rallyState(msg()).level).toBe('ok')
    expect(rallyState(msg({ state: 'holding' })).level).toBe('warn')
    expect(rallyState(msg({ person: { stop: true } })).word).toBe('holding')
    expect(rallyState(msg({ state: 'aborted' })).level).toBe('bad')
    expect(rallyState(msg({ live: false, age_s: 5 })).word).toBe('no data')
    expect(rallyState(msg({ live: false, age_s: 5, state: 'done' })).word).toBe('no stage')
    expect(rallyState(msg({ live: false, age_s: null, at: undefined, runs: [{ name: 'a', stage: 'glide', at: 1, pass: false, n: 2, failed: ['x'] }] })).why).toBe('last: glide NOT PASSED')
    expect(rallyState(null).level).toBe('off')
  })
})

describe('the person watch', () => {
  it('a stop, a silent source, clear', () => {
    expect(personView({ near_m: 0.9, stop: true, sources: { head: 0.03 } }).level).toBe('bad')
    const s = personView({ near_m: 2.4, sources: { head: 0.03, lidar_f: 0.9, lidar_b: null }, silent_s: 0.5 })
    expect(s.level).toBe('bad'); expect(s.silent).toEqual(['lidar_f', 'lidar_b'])
    expect(personView({ near_m: 2.4, sources: { head: 0.03 }, silent_s: 0.5 })).toEqual({ text: 'nearest 2.40 m', level: 'ok', silent: [] })
    expect(personView(undefined).level).toBe('warn')
  })
})

describe('the lines and the views', () => {
  it('pass lines keep their need and order', () => {
    const r = lineRows({ a: { value: 0.2133, need: '>= 0.1', ok: true }, b: { value: '3/4', need: '>= 90%', ok: false }, _x: { value: 1, need: '', ok: true } })
    expect(r).toEqual([{ k: 'a', v: '0.213', need: '>= 0.1', ok: true }, { k: 'b', v: '3/4', need: '>= 90%', ok: false }])
  })
  it('from above the robot\'s end is at the bottom; from the side the person is to the right', () => {
    const f = fitTop(300, 500, 10)
    expect(topPx(f, -TABLE_HALF_X, 0)[1]).toBeGreaterThan(topPx(f, TABLE_HALF_X, 0)[1])
    expect(topPx(f, 0, 0.5)[0]).toBeLessThan(150)  // +y (the robot's left) is left
    const g = fitSide(500, 200, 10)
    expect(sidePx(g, 1, 0)[0]).toBeGreaterThan(sidePx(g, -1, 0)[0])
    expect(sidePx(g, 0, 0.3)[1]).toBeLessThan(sidePx(g, 0, 0)[1])
  })
  it('the newest flight only', () => {
    expect(lastFlight([[0, 0, 0, 0], [0.03, 0, 0, 0], [2, 0, 0, 0], [2.03, 0, 0, 0], [2.06, 0, 0, 0]]).length).toBe(3)
    expect(lastFlight(undefined)).toEqual([])
  })
})
