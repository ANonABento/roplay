import { describe, expect, it } from 'vitest'
import { current, pipeline } from './pipeline'
import { itemCards, memLine, sceneDiff } from './items'
import { gripMarks, parseGrip } from './grips'
import type { LookMeta, Pick, World } from './types'
import type { ArmLive } from '../lib/arm'

const scene = { table: { near_x: 0.4, height: 0.77, depth: 0.7, length: 1.6, y: 0 },
  items: [{ name: 'obj_3', shape: 'box', dims: [0.07, 0.07, 0.07], x: 0.65, y: -0.1, yaw: 0, pose_std: [0.0145, 0.08] },
    { name: 'obj_4', shape: 'cylinder', dims: [0.03, 0.12], x: 0.6, y: 0.2 }] }
const look: LookMeta = { stamp: '20261208_101600', phrase: 'the white cube', chosen: 'obj_3', files: {}, scene, view: null, legend: [], mtime: 100,
  objects: [{ oid: 'obj_3', box2d: [10, 20, 30, 40], colour: [200, 200, 200] }] }
const pick = (o: Partial<Pick> = {}): Pick => ({ name: 'a4/picks/x.json', mtime: 120, item: 'obj_3', look: look.stamp, scene,
  rehearsal: { ok: true, grip: 'r:topa', notes: ['r:side0@f3^7: no opening clears it', 'r:side0@f3^7: again', 'junk'], tries: [{ grip: 'r:topa~', ok: false, why: 'too close' }],
    held: { grip: 'r:topa', grasp_tcp_base: [0.65, -0.1, 0.79], approach_base: [0, 0, -2] }, timing: { plan_s: 2.4, rehearse_s: 6.1 } }, real: null, ...o })
const world = (o: Partial<World> = {}): World => ({ at: 0, look: { stamp: look.stamp, mtime: 100, chosen: 'obj_3', times: { capture: 0.5, segment: 2, find: 1, scene: 1.2, fit: 0.4 } }, looking: null, pick: null, session: null, ...o })

describe('pipeline', () => {
  it('nothing yet: all pending', () => {
    expect(pipeline(null, null).map(r => r.state)).toEqual(Array(7).fill('pending'))
  })
  it('a look in flight: capture runs, the rest wait', () => {
    const r = pipeline(world({ looking: { phrase: 'the cup', since: 150 } }), null)
    expect(r.map(x => x.state)).toEqual(['running', 'pending', 'pending', 'pending', 'pending', 'pending', 'pending'])
    expect(r[0].detail).toContain('the cup')
    // an old looking.json (before the newest look) is not a look in flight
    expect(pipeline(world({ looking: { phrase: 'x', since: 50 } }), null)[0].state).toBe('ok')
  })
  it('a look, then its rehearsal, then the real run', () => {
    let r = pipeline(world(), null)
    expect(r.map(x => x.state)).toEqual(['ok', 'ok', 'ok', 'ok', 'pending', 'pending', 'pending'])
    expect(r[1].secs).toBe(3)  // segment + find
    r = pipeline(world({ pick: pick() }), null)
    expect(r.slice(4).map(x => x.state)).toEqual(['ok', 'ok', 'pending'])
    expect(r[5].secs).toBe(6.1)
    const arm: ArmLive = { alive: true, tracking: { moving: true, class: 'transit' }, hand: { activity: 'pick:reach:obj_3' } }
    r = pipeline(world({ pick: pick() }), arm)
    expect(r[6].state).toBe('running')
    expect(current(r)).toBe('replay')
    r = pipeline(world({ pick: pick({ real: { ok: true, verdict: 'done', drop: { ok: true } } }) }), null)
    expect(r[6].state).toBe('ok')
    r = pipeline(world({ pick: pick({ real: { ok: false, why: 'slipped' } }) }), null)
    expect(r[6].state).toBe('failed')
    expect(current(r)).toBe('replay')
  })
  it('a failed rehearsal stops there; a pick from an older look is not this look\'s', () => {
    const r = pipeline(world({ pick: pick({ rehearsal: { ok: false, why: 'too close', notes: [], tries: [] } }) }), null)
    expect(r.slice(4).map(x => x.state)).toEqual(['ok', 'failed', 'pending'])
    expect(current(r)).toBe('rehearse')
    expect(pipeline(world({ pick: pick({ look: '20261201_000000' }) }), null)[4].state).toBe('pending')
  })
})

describe('items', () => {
  it('cards follow the pick and the hand', () => {
    let c = itemCards(look, null, null)
    expect(c.map(x => [x.name, x.state])).toEqual([['obj_3', 'chosen'], ['obj_4', 'seen']])
    expect(c[0].box).toEqual([10, 20, 30, 40])
    expect(c[0].std).toEqual([0.0145, 0.08])
    c = itemCards(look, pick(), null)
    expect(c[0].state).toBe('rehearsed')
    c = itemCards(look, pick(), { alive: true, tracking: { moving: true }, hand: { activity: 'pick:reach:obj_3' } })
    expect(c[0].state).toBe('picking')
    c = itemCards(look, pick(), { alive: true, tracking: { moving: true }, hand: { holding: 'obj_3', holding_arm: 'right' } })
    expect(c[0].state).toBe('held')
    c = itemCards(look, pick({ real: { ok: true, drop: { ok: true, why: 'In the bin.' } } }), null)
    expect(c[0].state).toBe('binned')
    c = itemCards(look, pick({ rehearsal: { ok: false, why: 'x', notes: [], tries: [] } }), null)
    expect(c[0].state).toBe('failed')
  })
  it('cards show the item memory: mass +- std, grasps, source', () => {
    expect(itemCards(look, null, null)[0].mem).toBeNull()  // no mass in the scene, no memory: nothing shown
    const items = [{ ...scene.items[0], mass: 0.3712, mass_std: 0.0124, physics_source: 'measured', memory_id: 'red_can_1', physics_note: 'weighed 3x' },
      { ...scene.items[1], mass: 0.2, mass_std: 0.09, physics_source: 'catalogue' }]
    const mem = { red_can_1: { id: 'red_can_1', name: 'red can', mass_kg: 0.371, mass_std_kg: 0.012, weighed_n: 3, consistent: true,
      grasps: 4, held: 3, slipped: 1, missed: 0, success_rate: 0.75, width_m: 0.066 } }
    const c = itemCards({ ...look, scene: { ...scene, items }, memory: mem }, null, null)
    expect(c[0].mem).toMatchObject({ mass_g: 371, std_g: 12, source: 'measured', weighed: 3, grasps: 4, held: 3, rate: 0.75 })
    expect(memLine(c[0].mem)).toBe('371±12 g · 3/4 held · measured')
    expect(memLine(c[1].mem)).toBe('200±90 g · catalogue')
    expect(memLine(null)).toBe('')
  })
  it('scene diff: moved, resized, added, removed', () => {
    const twin = { items: [{ ...scene.items[0], x: 0.66, dims: [0.08, 0.07, 0.07] }, { name: 'obj_9', dims: [0.1], x: 0, y: 0 }] }
    const d = Object.fromEntries(sceneDiff(scene, twin).map(x => [x.name, x]))
    expect(d.obj_3.change).toBe('moved')
    expect(d.obj_3.moved_m).toBeCloseTo(0.01, 6)
    expect(d.obj_9.change).toBe('added')
    expect(d.obj_4.change).toBe('removed')
    const d2 = sceneDiff(scene, { items: [{ ...scene.items[0], dims: [0.08, 0.07, 0.07] }] })
    expect(d2[0].change).toBe('resized')
    expect(d2[0].size_pct).toBeCloseTo(14.29, 1)
    expect(sceneDiff(scene, scene).every(x => x.change === 'same')).toBe(true)
  })
})

describe('grips', () => {
  it('reads the planner\'s names', () => {
    expect(parseGrip('r:side0@f3^7~')).toEqual({ arm: 'r', kind: 'side', tilt: 0, az: null, face: 3, lift_mm: 7, top: null, rolled: true })
    expect(parseGrip('l:side25@-35')).toMatchObject({ arm: 'l', tilt: 25, az: -35, face: null })
    expect(parseGrip('r:topb')).toMatchObject({ kind: 'top', top: 1, rolled: false })
    expect(parseGrip('side50')).toMatchObject({ arm: null, tilt: 50 })
    expect(parseGrip('junk')).toBeNull()
  })
  it('marks: the held grip from its logged pose, failed tries, dropped options once each', () => {
    const m = gripMarks(pick(), scene)
    expect(m.map(x => [x.name, x.status])).toEqual([['r:topa', 'chosen'], ['r:topa~', 'tried'], ['r:side0@f3^7', 'dropped']])
    expect(m[0].a).toEqual([0, 0, -1])
    expect(m[0].at[2]).toBeCloseTo(0.79 + 0.040822, 6)  // base_link -> floor
    const top = m[1]
    expect(top.a).toEqual([0, 0, -1])
    expect(top.at[2]).toBeCloseTo(0.77 + 0.035 + 0.005, 6)  // the top less 3 cm
    const side = m[2]  // face 3 of a box at yaw 0: approach along -y... rotated 270 deg
    expect(side.a[0]).toBeCloseTo(0, 6)
    expect(side.a[1]).toBeCloseTo(-1, 6)
    expect(side.at[2]).toBeCloseTo(0.77 + 0.035 + 0.007, 6)
  })
})
