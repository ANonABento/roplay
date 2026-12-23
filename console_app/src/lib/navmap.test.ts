import { describe, expect, it } from 'vitest'
import { ageWord, aimYaw, asPose, placeSpots, poseWords, fit, goBlock, itemAlpha, ITEM_MIN_ALPHA, suggested, inBounds, jobLabel, laneState, nameBlock, normalise, progress, pushTrail, rectCorners, toMap, toPx, TRAIL_MAX, yawPx, type NavMsg } from './navmap'

const B: [number, number, number, number] = [-1.5, -1.5, 1.5, 1.5]
const live = (x: Partial<NavMsg> = {}): NavMsg => ({ live: true, age_s: 0.1, places: [{ name: 'shelf', pose: [-0.5, 0.9, 1.57], kind: 'station' }], can_follow: false, ...x })

describe('the map maths', () => {
  it('fits the venue and round-trips a point; +x is up, +y is left', () => {
    const v = fit(B, 400, 300)
    const [px, py] = toPx(v, 1, 0.5)
    expect(px).toBeLessThan(200)  // +y left
    expect(py).toBeLessThan(150)  // +x up
    const [x, y] = toMap(v, px, py)
    expect(x).toBeCloseTo(1); expect(y).toBeCloseTo(0.5)
    expect(toPx(v, 0, 0)).toEqual([200, 150])  // the venue's centre in the canvas' centre
  })
  it('yaw 0 points up the screen, +90 deg to the left', () => {
    const up = yawPx(0), left = yawPx(Math.PI / 2)
    expect(up[0]).toBeCloseTo(0); expect(up[1]).toBeCloseTo(-1)
    expect(left[0]).toBeCloseTo(-1); expect(left[1]).toBeCloseTo(0)
  })
  it('a click sets no heading, a drag does', () => {
    expect(aimYaw([0, 0], [0.01, 0.01])).toBeNull()
    expect(aimYaw([0, 0], [0, 1])).toBeCloseTo(Math.PI / 2)
  })
  it('table corners and bounds', () => {
    const c = rectCorners([0, 0, 0], 0.6, 1.0)
    expect(c.map(p => p.map(v => +v.toFixed(2)))).toEqual([[0.3, 0.5], [0.3, -0.5], [-0.3, -0.5], [-0.3, 0.5]])
    expect(inBounds(B, 1.4, -1.4)).toBe(true); expect(inBounds(B, 1.6, 0)).toBe(false)
  })
})

describe('the job', () => {
  it('labels and progress', () => {
    expect(jobLabel('go_to:drink shelf')).toBe('go to drink shelf'); expect(jobLabel(null)).toBe('none')
    const n = live({ job: 'go_to:shelf', since: 100, pose: [0, 0, 0], target: { name: 'shelf', pose: [0, 2, 0] }, start_dist: 4, speed: 0.3 })
    const p = progress(n, 103)!
    expect(p.dist).toBeCloseTo(2); expect(p.frac).toBeCloseTo(0.5); expect(p.secs).toBe(3)
    expect(progress({ ...n, live: false }, 103)).toBeNull()
    expect(progress({ ...n, job: 'follow', target: null }, 103)!.dist).toBeNull()
  })
  it('the lane state never shows a silent lane as OK', () => {
    expect(laneState(live()).level).toBe('ok')
    expect(laneState({ ...live(), live: false, age_s: 5 }).word).toBe('no data')
    expect(laneState({ live: false, age_s: null, places: [], setting: 'off' }).word).toBe('off')
    expect(laneState({ live: false, age_s: null, places: [], setting: 'on' }).word).toBe('no session')
    expect(laneState(null).level).toBe('off')
  })
})

describe('why a hold-to-go is greyed (mirrors navdesk.go_block)', () => {
  const ok = { nav: live(), gate: null, homing: null, linkLost: false, place: 'shelf' } as const
  it('goes only with a live lane, an open gate and a known place', () => {
    expect(goBlock(ok)).toBeNull()
    expect(goBlock({ ...ok, linkLost: true })).toMatch(/link/)
    expect(goBlock({ ...ok, nav: { ...live(), session_arm: 'real' } })).toMatch(/step pad/)
    expect(goBlock({ ...ok, nav: { ...live(), live: false, age_s: null, setting: 'off' } })).toMatch(/Navigation is off/)
    expect(goBlock({ ...ok, gate: ['pause', 'x'] })).toMatch(/^PAUSED/)
    expect(goBlock({ ...ok, gate: ['start', 'x'] })).toMatch(/GO first/)
    expect(goBlock({ ...ok, gate: undefined })).toMatch(/not known/)
    expect(goBlock({ ...ok, homing: 'driving the base' })).toMatch(/busy/)
    expect(goBlock({ ...ok, place: 'moon' })).toMatch(/no place called/)
    expect(goBlock({ ...ok, place: null })).toMatch(/pick a place/)
    expect(goBlock({ ...ok, place: null, follow: true })).toMatch(/person tracker/)
    expect(goBlock({ ...ok, place: null, follow: true, nav: live({ can_follow: true }) })).toBeNull()
  })
})

describe('place names', () => {
  it('matches the server: articles and plurals out, stations are the venue\'s', () => {
    expect(normalise('The Drink-Shelves!')).toBe('drink shelve')
    const places = live().places
    expect(nameBlock('  ', places)).toMatch(/type a name/)
    expect(nameBlock('the Shelf', places)).toMatch(/venue station/)
    expect(nameBlock('window', places)).toBeNull()
    expect(nameBlock('x'.repeat(41), places)).toMatch(/at most/)
  })
  it('the trail keeps a step and a cap', () => {
    const tr: [number, number][] = []
    pushTrail(tr, [0, 0, 0]); pushTrail(tr, [0.001, 0, 0]); pushTrail(tr, [0.1, 0, 0])
    expect(tr.length).toBe(2)
    for (let i = 0; i < TRAIL_MAX + 10; i++) pushTrail(tr, [i, 0, 0])
    expect(tr.length).toBe(TRAIL_MAX)
  })
})


describe('navigation 3: suggestions and items', () => {
  const lm = (id: string, status: string, hits: number, name = id) => ({ id, label: 'table', name, status, x: 0, y: 0, yaw: 0, depth: 1, length: 1, stand: [0, 0, 0] as [number, number, number], hits, misses: 0 })
  it('lists only the suggestions waiting, best supported first', () => {
    const nav = { live: true, age_s: 0, places: [], landmarks: [lm('a', 'suggested', 2), lm('b', 'accepted', 9), lm('c', 'suggested', 7), lm('d', 'rejected', 5)] }
    expect(suggested(nav).map(l => l.id)).toEqual(['c', 'a'])
    expect(suggested(null)).toEqual([])
  })
  it('fades items by confidence, never to nothing', () => {
    expect(itemAlpha(0.9)).toBe(0.9)
    expect(itemAlpha(0.01)).toBe(ITEM_MIN_ALPHA)
    expect(itemAlpha(3)).toBe(1)
  })
  it('says ages in seconds, minutes, hours', () => {
    expect(ageWord(12)).toBe('12 s')
    expect(ageWord(600)).toBe('10 min')
    expect(ageWord(7200)).toBe('2 h')
    expect(ageWord(-1)).toBe('?')
  })
})

describe('nav4: stand-off and final spots, read tolerantly', () => {
  it('reads [x, y, yaw] and {x, y, yaw} under any of the names, else none', () => {
    expect(asPose([1, 2, 0.5])).toEqual([1, 2, 0.5])
    expect(asPose({ x: 1, y: 2 })).toEqual([1, 2, 0])
    expect(asPose({ pose: [1, 2, 3] })).toEqual([1, 2, 3])
    expect(asPose('near the table')).toBeNull(); expect(asPose([1, 'a'])).toBeNull(); expect(asPose(null)).toBeNull()
    const p = { name: 'table', pose: [1, 0, 0] as [number, number, number], kind: 'table' }
    expect(placeSpots(p)).toEqual({ final: [1, 0, 0], standoff: null, gap_m: null })  // today's places: no stand-off
    const a = placeSpots({ ...p, standoff: [0.4, 0, 0], final: { x: 1, y: 0, yaw: 0 } })
    expect(a.standoff).toEqual([0.4, 0, 0]); expect(a.final).toEqual([1, 0, 0]); expect(a.gap_m).toBeCloseTo(0.6)
    expect(placeSpots({ ...p, approach: [0.5, 0, 0] }).gap_m).toBeCloseTo(0.5)  // another name, the pose as final
    expect(placeSpots({ ...p, stand_off: [1.01, 0, 0] }).standoff).toBeNull()  // the same spot: not drawn twice
  })
  it('says a pose with units', () => {
    expect(poseWords([1.234, -0.4, Math.PI / 2])).toBe('x 1.23 m · y -0.40 m · facing 90°')
  })
})
