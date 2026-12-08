import { describe, expect, it } from 'vitest'
import { agoText, freshness, headMoved, lookLabel, rehearsalLabel, stampClock, stampEpoch, LAYER_SOURCE } from './live'
import { convexHull, depthCheck, floorToBase, inPoly, itemPoints, liveItems, projectPoints, FLOOR_TO_BASE } from './project'
import { eventsOf, linesUpTo, nearestEvent } from './replaylogic'
import { poseFrom, stationsInBase } from './placesmath'
import type { M4 } from '../v3/geom'
import type { Scene } from '../v3/types'

describe('places layer (stations in base_link from odometry)', () => {
  it('the base 1 m ahead in odom, not turned: a station at the odom origin is 1 m behind', () => {
    // odom's pose in base_link: odom is 1 m behind the base
    const o = poseFrom([-1, 0, 0], [0, 0, 0, 1])
    expect(o.x).toBeCloseTo(1); expect(o.y).toBeCloseTo(0)
    const [p] = stationsInBase({ home: { x: 0, y: 0, yaw: 0 } }, o)
    expect(p.x).toBeCloseTo(-1); expect(p.y).toBeCloseTo(0)
  })
  it('the base turned 90° left: a station ahead in odom is on the base\'s right', () => {
    const s = Math.SQRT1_2, q = [0, 0, -s, s]  // odom in base_link: turned -90°
    const o = poseFrom([0, 0, 0], q)
    expect(o.yaw).toBeCloseTo(Math.PI / 2)
    const [p] = stationsInBase({ a: { x: 1, y: 0, yaw: 0, boot: 'b1' } }, o, 'b2')
    expect(p.x).toBeCloseTo(0); expect(p.y).toBeCloseTo(-1); expect(p.yaw).toBeCloseTo(-Math.PI / 2)
    expect(p.stale).toBe(true)
  })
})

describe('liveness labels', () => {
  it('reads a look stamp as a clock and an epoch', () => {
    expect(stampClock('20261208_140211')).toBe('14:02:11')
    expect(stampClock(null)).toBe('')
    const t = stampEpoch('20261208_140211')!
    const d = new Date(t * 1000)
    expect([d.getFullYear(), d.getMonth() + 1, d.getDate(), d.getHours(), d.getMinutes(), d.getSeconds()]).toEqual([2026, 12, 8, 14, 2, 11])
    expect(stampEpoch('nope')).toBeNull()
  })
  it('says how old in words', () => {
    expect(agoText(0.5)).toBe('just now')
    expect(agoText(35)).toBe('35 s ago')
    expect(agoText(300)).toBe('5 min ago')
    expect(agoText(7300)).toBe('2 h ago')
    expect(agoText(null)).toBe('age unknown')
  })
  it('grades freshness: fresh, aging, stale', () => {
    expect(freshness(3)).toBe('fresh')
    expect(freshness(20)).toBe('aging')
    expect(freshness(61)).toBe('stale')
    expect(freshness(null)).toBe('stale')
  })
  it('labels a look with its source and age', () => {
    const L = lookLabel({ stamp: '20261208_140211' }, 1000, 1035)!
    expect(L.text).toBe('look 14:02:11 · 35 s ago')
    expect(L.kind).toBe('look')
    expect(L.level).toBe('aging')
    expect(L.title).toMatch(/not live/)
    expect(lookLabel(null, 1, 2)).toBeNull()
    // a clock a little ahead of ours never reads as the future
    expect(lookLabel({ stamp: '20261208_140211' }, 1040, 1035)!.text).toBe('look 14:02:11 · just now')
  })
  it('labels a rehearsal record', () => {
    const L = rehearsalLabel({ name: 'a4/picks/20261208_140240_can_0.json', mtime: 100 }, 105)!
    expect(L.text).toBe('rehearsal 14:02:40 · 5 s ago')
  })
  it('every layer has a source; look layers are the remembered ones', () => {
    expect(LAYER_SOURCE.depth).toBe('live')
    expect(['lookpts', 'fitted', 'std'].map(l => LAYER_SOURCE[l])).toEqual(['look', 'look', 'look'])
    expect(LAYER_SOURCE.ghost).toBe('rehearsal')
  })
  it('notices the head moved since the look', () => {
    expect(headMoved({ idx11_head_joint1: 0.1, arm_l_joint1: 0 }, { idx11_head_joint1: 0.3, arm_l_joint1: 1 })).toBeCloseTo(0.2)
    expect(headMoved({ arm_l_joint1: 0 }, { arm_l_joint1: 1 })).toBeNull()
    expect(headMoved(null, {})).toBeNull()
  })
})

/* A camera at base (0, 0, 0.6) looking along +x: optical z = base +x, optical x (right) = base -y, optical y (down) = base -z */
const cam = (x = 0, y = 0, z = 0.6): M4 => [[0, 0, 1, x], [-1, 0, 0, y], [0, -1, 0, z], [0, 0, 0, 1]]
const K = [500, 500, 320, 200], SIZE: [number, number] = [640, 400]
const sc: Scene = { table: { near_x: 0.6, height: 0.5, depth: 0.8, length: 1.2, y: 0 },
  items: [{ name: 'box', shape: 'box', dims: [0.1, 0.1, 0.1], x: 1.0, y: 0, yaw: 0 }, { name: 'can', shape: 'cylinder', dims: [0.03, 0.12], x: 1.0, y: 0.3 }] }

describe('live projection maths', () => {
  it('puts an item where the camera sees it', () => {
    const pts = itemPoints(sc.items![0], sc).map(floorToBase)
    expect(pts).toHaveLength(8)
    // the box's centre: floor (1, 0, 0.55) -> base z 0.55 - F
    const cz = pts.reduce((a, p) => a + p[2], 0) / 8
    expect(cz).toBeCloseTo(0.55 - FLOOR_TO_BASE, 6)
    const P = projectPoints(pts, cam(), K, null, SIZE)
    expect(P.inView).toBe(1)
    expect(P.zmin).toBeCloseTo(0.95, 6)
    expect(P.zmax).toBeCloseTo(1.05, 6)
    // centred left-right (y = 0), below the image centre (the box is lower than the camera)
    const cx = (P.box![0] + P.box![2]) / 2, cy = (P.box![1] + P.box![3]) / 2
    expect(cx).toBeCloseTo(320, 6)
    expect(cy).toBeGreaterThan(200)
    // pinhole: v = cy + f * (z_cam_down / depth); the top edge row
    const top = 200 + 500 * FLOOR_TO_BASE / 1.05  // the far top edge: F below the camera, 1.05 m ahead
    expect(P.box![1]).toBeCloseTo(top, 4)
  })
  it('an item to the robot\'s left lands left in the image; one behind the camera is out of view', () => {
    const P = projectPoints(itemPoints(sc.items![1], sc).map(floorToBase), cam(), K, null, SIZE)
    expect(P.box![2]).toBeLessThan(320)
    expect(itemPoints(sc.items![1], sc)).toHaveLength(32)
    const behind = projectPoints(itemPoints(sc.items![0], sc).map(floorToBase), cam(2, 0, 0.6), K, null, SIZE)
    expect(behind.inView).toBe(0)
    expect(behind.hull).toEqual([])
  })
  it('hull and point-in-polygon', () => {
    const h = convexHull([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5], [3, 7]])
    expect(h).toHaveLength(4)
    expect(inPoly(5, 5, h)).toBe(true)
    expect(inPoly(11, 5, h)).toBe(false)
  })
  it('the live depth says here, moved? or blocked', () => {
    const pts = itemPoints(sc.items![0], sc).map(floorToBase)
    const P = projectPoints(pts, cam(), K, null, SIZE)
    const img = (mm: number) => ({ w: 640, h: 400, data: new Uint16Array(640 * 400).fill(mm) })
    expect(depthCheck(P, img(1000), 0.001).status).toBe('here')
    expect(depthCheck(P, img(1400), 0.001).status).toBe('moved?')   // the camera sees past where it was
    expect(depthCheck(P, img(500), 0.001).status).toBe('blocked')    // something nearer covers it
    expect(depthCheck(P, img(0), 0.001).status).toBe('no depth')
    const off = projectPoints(pts, cam(0, 5, 0.6), K, null, SIZE)
    expect(depthCheck(off, img(1000), 0.001).status).toBe('out of view')
  })
  it('liveItems: colour outline at full size, the check on the half-size depth grid', () => {
    const half = { w: 320, h: 200, data: new Uint16Array(320 * 200).fill(1000) }
    const L = liveItems(sc, cam(), cam(), K, null, SIZE, half, 0.001)
    expect(L.map(x => x.name)).toEqual(['box', 'can'])
    expect(L[0].check.status).toBe('here')
    expect(L[0].colour.box![2]).toBeGreaterThan(320)  // in the 640-wide image
    const gone = liveItems(sc, cam(), cam(), K, null, SIZE, { ...half, data: new Uint16Array(320 * 200).fill(2000) }, 0.001)
    expect(gone[0].check.status).toBe('moved?')
    expect(liveItems(sc, cam(), null, K, null, SIZE, null, 0.001)[0].check.status).toBe('no depth')
  })
})

describe('replay timeline', () => {
  const lines = [{ at: 10, ts: '', lvl: 'info', src: 'voice', msg: 'a', ev: { k: 'heard', text: 'the can please' } },
    { at: 12, ts: '', lvl: 'info', src: 'voice', msg: 'b', ev: { k: 'tool', state: 'end', what: 'pick', status: 'done' } },
    { at: 20, ts: '', lvl: 'info', src: 'voice', msg: 'c', ev: { k: 'reply', text: 'done' } },
    { ts: '', lvl: 'error', src: 'other', msg: 'Traceback' }]
  it('lines up to a time (undated lines follow the one before)', () => {
    expect(linesUpTo(lines, 11).map(l => l.msg)).toEqual(['a'])
    expect(linesUpTo(lines, 20).map(l => l.msg)).toEqual(['a', 'b', 'c', 'Traceback'])
  })
  it('events for the scrubber, nearest event', () => {
    const ev = eventsOf(lines, [{ stamp: 'x', at: 11 }], [{ name: 'p', at: 15, ok: true }])
    expect(ev.map(e => e.kind)).toEqual(['heard', 'look', 'tool', 'pick', 'reply'])
    expect(nearestEvent(ev, 14.6, 1)!.kind).toBe('pick')
    expect(nearestEvent(ev, 30, 1)).toBeNull()
  })
})
