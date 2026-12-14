import { describe, expect, it } from 'vitest'
import { fitSide, fitTop, lastFlight, lineRows, personView, rallyScore, rallyState, SCORE_SOURCE_WHY, sidePx, stageTitle, topPx, TABLE_HALF_X, type RallyMsg } from './rally'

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

describe('the counts a player cares about (polish 12-14 #8)', () => {
  const NOW = new Date(2026, 11, 14, 12).getTime() / 1000
  const run = (name: string, at: number, t: Partial<import('./rally').Tally> | null) => ({ name, stage: 'zone', at, pass: true, n: 1, failed: [],
    tally: t && { balls: 0, returns: 0, best: 0, streak: 0, last_miss: null, ...t } })
  const base = { live: false, age_s: null, stages: {} } as const
  it('from today\'s finished runs: returns / balls summed, the best, the last run\'s last rally and miss', () => {
    const r = { ...base, runs: [run('b', NOW - 60, { balls: 3, returns: 2, best: 2, streak: 0, last_miss: 'the ball passed wide' }),
      run('a', NOW - 600, { balls: 5, returns: 4, best: 3, streak: 1 }), run('old', NOW - 3 * 86400, { balls: 50, returns: 50, best: 50 })] }
    expect(rallyScore(r as any, NOW)).toMatchObject({ rally: 0, best: 3, returns: 6, balls: 8, lastMiss: 'the ball passed wide', runs: 2 })
  })
  it('nothing reported is null (the page shows a dash), never 0', () => {
    const s = rallyScore({ ...base, runs: [run('x', NOW, null)] } as any, NOW)
    expect([s.rally, s.best, s.returns, s.balls, s.lastMiss]).toEqual([null, null, null, null, null])
    expect(s.rallyWhy).toBe('no run with balls today')
  })
  it('a live stage without a score: this rally is unknown, and says why', () => {
    const s = rallyScore({ ...base, live: true, runs: [] } as any, NOW)
    expect([s.rally, s.rallyWhy]).toEqual([null, SCORE_SOURCE_WHY])
  })
  it('a live score is added to today\'s runs once (not again when its run is listed)', () => {
    const live = { ...base, live: true, run: 'c', score: { rally_hits: 4, best_rally: 5, returns: 6, balls: 7, last_miss: 'late' },
      runs: [run('a', NOW - 600, { balls: 5, returns: 4, best: 3 })] }
    expect(rallyScore(live as any, NOW)).toMatchObject({ rally: 4, best: 5, returns: 10, balls: 12, lastMiss: 'late' })
    const done = { ...live, runs: [run('c', NOW, { balls: 7, returns: 6, best: 5 }), ...live.runs] }
    expect(rallyScore(done as any, NOW)).toMatchObject({ returns: 10, balls: 12 })
  })
  it('the stage title is its own or its id: nothing knows the zone game by name', () => {
    expect(stageTitle({ stage: 'zone', stages: { zone: '2 the zone game (rung 0)' } })).toEqual({ title: 'zone', hint: '2 the zone game (rung 0)' })
    expect(stageTitle({ stage: 'rally', title: 'Rally with Mateo', stages: {} }).title).toBe('Rally with Mateo')
    expect(stageTitle(null).title).toBe('no stage')
  })
})
