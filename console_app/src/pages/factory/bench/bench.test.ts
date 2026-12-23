import { describe, expect, it } from 'vitest'
import type { Entry, Frames, Result, RunSpec, Scenes, SkillDetail, SpeedInfo, SpeedScale } from './api'
import { boxNames, chipOf, defaults, filterEntries, frameAt, freeName, isSavedTape, lerpRow, limitedBy, limitsAt, liveJoints, normSpec, onRobot,
  outcomeLine, pairWords, rateText, retimeFrames, sameButSpeed, sameSpec, specKey, specOf, robotDefaults, customOf, robotCell, playCell } from './logic'

// the G2 profile's numbers (catalog.speed_scale): near 0.3 rad/s, 0.5 rad/s², 0.25 m/s; transit 1.5, 2.0, 1.0
const scale: SpeedScale = { min: 0.2, max: 2.0, robot: 0.3, margin: 0.95, link_share: 0.98, measured_stops: [],
  points: [{ v: 0.3, from: 'near', acc: 0.5, link: 0.25 }, { v: 1.5, from: 'transit', acc: 2.0, link: 1.0 }] }
const info: SpeedInfo = { joints: ['a', 'b'], peaks: { vel: [0.2, 0.1], acc: 0.4, link: 0.1 }, time_scale: 10, duration_s: 50,
  tape_class: 'near', classes: [], robot_class: 'near', saved_speed_rad_s: 0.3, track_limit_rad_s: {} }
const skill = (extra: Partial<SkillDetail> = {}): SkillDetail => ({ id: 'g/wave', name: 'wave', source: 'g', file: '', kind: 'gesture', group: 'gestures',
  runnable: true, error: null, params: { amplitude: { min: 0.35, max: 1, default: 0.5, step: 0.05, unit: '', doc: '' } }, speed_info: info, ...extra })
const scenes: Scenes = { empty: 'open', looks: [{ stamp: '20261208_101600', items: ['cup'] }], default_start: 'reference', gesture: [],
  action: [{ id: 'demo', summary: '', required: true }], starts: [] }

describe('speed at one joint speed', () => {
  it('follows the profile\'s points between near and transit and holds flat beyond them', () => {
    expect(limitsAt(scale, 0.3)).toEqual({ acc: 0.5, link: 0.25 })
    expect(limitsAt(scale, 0.9).acc).toBeCloseTo(1.25); expect(limitsAt(scale, 0.9).link).toBeCloseTo(0.625)
    expect(limitsAt(scale, 0.2)).toEqual({ acc: 0.5, link: 0.25 })
    expect(limitsAt(scale, 2.0)).toEqual({ acc: 2.0, link: 1.0 })
    const noLink = { ...scale, points: [scale.points[0], { ...scale.points[1], link: null }] }
    expect(limitsAt(noLink, 0.9).link).toBeCloseTo(0.25); expect(limitsAt(noLink, 1.6).link).toBeNull()
  })
  it('names what limits the tape and how long it plays', () => {
    // at 0.3: speed asks 0.2 / 0.285 = 0.70, acceleration sqrt(0.4 / 0.5) = 0.89, hand speed 0.1 / 0.245 = 0.41
    const slow = limitedBy(info, scale, 0.3)
    expect(slow.binds).toBe('acc'); expect(slow.duration_s).toBeCloseTo(50 * Math.sqrt(0.8))
    const fast = limitedBy(info, scale, 1.5)
    expect(fast.duration_s).toBeLessThan(slow.duration_s)
    const ceiling = limitedBy({ ...info, track_limit_rad_s: { a: 0.05 } }, scale, 1.5)  // a twin joint that cannot follow
    expect(ceiling.binds).toBe('speed'); expect(ceiling.duration_s).toBeCloseTo(50 * 0.2 / 0.05)
    expect(onRobot(scale, 0.3)).toBe(true); expect(onRobot(scale, 0.35)).toBe(false)
    expect(slow.factor).toBeCloseTo(Math.sqrt(0.8)); expect(fast.duration_s).toBeCloseTo(50 * fast.factor)
  })
})

describe('the preview at a speed not rehearsed yet', () => {
  const f = { time: [0, 1, 2], q: [[0], [1], [2]], b: [[], [], []] }
  it('stretches the clock evenly and keeps the path', () => {
    const at = (v: number) => limitedBy(info, scale, v).factor
    const p = retimeFrames(f, at(0.3), at(1.5))  // the saved tape's frames (timed at 0.3) previewed at 1.5 rad/s
    expect(p.q).toBe(f.q); expect(p.time[2]).toBeCloseTo(2 * at(1.5) / at(0.3)); expect(p.time[2]).toBeLessThan(2)
    expect(retimeFrames(f, 1, 1)).toBe(f)  // the same clock: the frames themselves
    expect(retimeFrames(f, 0, 2)).toBe(f)  // no clock to stretch from: as they are
    expect(retimeFrames(f, 2, 1).time).toEqual([0, 0.5, 1])
  })
  it('takes a rehearsal of the same settings at another speed as its base', () => {
    const s = defaults(skill(), scale)
    const a = specOf(skill(), scenes, s), b = specOf(skill(), scenes, { ...s, speed: 1.2 })
    expect(sameButSpeed(a, b)).toBe(true); expect(sameSpec(a, b)).toBe(false)
    expect(sameButSpeed(a, specOf(skill(), scenes, { ...s, speed: 1.2, params: { amplitude: 0.7 } }))).toBe(false)
    expect(sameButSpeed(a, null)).toBe(false)
  })
})

describe('settings, the saved tape and the run spec', () => {
  it('starts at the saved tape and leaves it on any change', () => {
    const s = defaults(skill(), scale)
    expect(s).toEqual({ space: 'empty', speed: 0.3, params: { amplitude: 0.5 }, obstacles: [], start: 'made', joints: null })
    expect(isSavedTape(skill(), { ...s, start: 'robot', joints: { a: 0 } })).toBe(false)
    expect(isSavedTape(skill(), s)).toBe(true)
    expect(isSavedTape(skill(), { ...s, speed: 0.35 })).toBe(false)
    expect(isSavedTape(skill(), { ...s, space: 'around' })).toBe(false)
    expect(isSavedTape(skill(), { ...s, params: { amplitude: 0.7 } })).toBe(false)
    expect(isSavedTape(skill(), { ...s, obstacles: [{ name: 'box_1', x: 0.5, y: 0, z: 1, size: [0.1, 0.1, 0.1] }] })).toBe(false)
    expect(isSavedTape(skill({ kind: 'action' }), s)).toBe(false)
  })
  it('makes the spec the server keeps: the empty world or the latest look, the speed in rad/s', () => {
    const s = defaults(skill(), scale)
    expect(specOf(skill(), scenes, s)).toMatchObject({ scene: 'open', look: null, speed_rad_s: 0.3, speed_class: 'near' })
    expect(specOf(skill(), scenes, { ...s, space: 'around' })).toMatchObject({ scene: 'detected', look: '20261208_101600' })
    expect(specOf(skill(), { ...scenes, looks: [] }, { ...s, space: 'around' })).toBeNull()
    const act = specOf(skill({ kind: 'action', params: {} }), scenes, { ...s, speed: null })
    expect(act).toMatchObject({ scene: 'demo', speed_rad_s: null })
    const server = { obstacles: [], params: { amplitude: 0.5 }, speed_class: 'near', speed_rad_s: 0.3, item: null, time_scale: null, start: null,
      look: null, seed: 0, scene: 'open', skill: 'g/wave', joints: null }
    expect(sameSpec(specOf(skill(), scenes, s), server as RunSpec)).toBe(true)
    // from where the robot is: the live joints (arm, torso, head; rounded) as the spec's start
    const j = liveJoints(['idx61_arm_r_joint1', 'idx11_head_joint1', 'idx31_gripper_l_inner_joint1'], [0.123456, -0.2, 0.5])
    expect(j).toEqual({ idx61_arm_r_joint1: 0.1235, idx11_head_joint1: -0.2 })
    expect(specOf(skill(), scenes, { ...s, start: 'robot', joints: j })).toMatchObject({ start: 'robot', joints: j })
    expect(specOf(skill(), scenes, { ...s, start: 'robot', joints: null })).toMatchObject({ start: null, joints: null })
    expect(liveJoints(null, null)).toBeNull()
    expect(specKey(specOf(skill(), scenes, { ...s, speed: 0.4 }))).not.toBe(specKey(server as RunSpec))
    expect(normSpec({ skill: 'x', scene: 'open', seed: 0, speed_class: 'near', params: {}, obstacles: [] }).speed_rad_s).toBeNull()
  })
})

describe('the list', () => {
  const e = (name: string, kind: Entry['kind'], how: Entry['how'] = null, extra: Partial<Entry> = {}): Entry => ({ id: name, name, kind, how, summary: '',
    brain: false, tool: null, handwritten: false, skill: null, versions: [], twin: null, why_no_twin: null, guards: [], safety_mode: null,
    implements: null, implemented_by: [], real_ok: false, error: null, ...extra })
  it('filters by chip and by words', () => {
    const es = [e('wave', 'gesture'), e('planner_pick', 'action', 'planned', { implements: 'pick' }), e('pick_rldx', 'action', 'learned'), e('say', 'other')]
    expect(es.map(chipOf)).toEqual(['gesture', 'planned', 'learned', 'other'])
    expect(filterEntries(es, 'planned', '').map(x => x.name)).toEqual(['planner_pick'])
    expect(filterEntries(es, 'all', 'pick').map(x => x.name)).toEqual(['planner_pick', 'pick_rldx'])
  })
})

describe('the outcome in one line', () => {
  const r = (extra: Partial<Result>): Result => ({ mode: 'run', kind: 'gesture', verdict: 'pass', ran: true, status: 'done', stage: null, say: '', skill: 'g/wave',
    name: 'wave', version: '', params: {}, args: {}, real_ok: false, timing: { class: null, robot_caps: true }, sim_s: 1, wall_s: 1, frames: 1, ...extra })
  it('says fine, a size, or what refused it in words', () => {
    expect(outcomeLine(r({ scale: 1 }))).toEqual(['ok', 'fine'])
    expect(outcomeLine(r({ scale: 0.79 }))).toEqual(['warn', 'plays at 79 % size'])
    expect(outcomeLine(r({ verdict: 'refused', cause: { pair: 'arm_r_link5|obstacle_bench_box_1' } }))).toEqual(['warn', 'refused: box_1 at the right arm'])
    expect(outcomeLine(r({ verdict: 'refused', cause: { pair: 'table_work|gripper_l_link1' } }))[1]).toBe('refused: table work at the left hand')
    expect(outcomeLine(r({ verdict: 'fail', unsafe: ['clearance: x'] }))).toEqual(['bad', 'failed: clearance: x'])
    expect(pairWords('head_link2')).toBe('the head')
  })
})

describe('frames and boxes', () => {
  it('reads gate rates, finds frames and blends between them', () => {
    expect(rateText([{ successes: 6, n: 6, scope: '', by_category: {} }, { successes: 4, n: 6, scope: '', by_category: {} }])).toBe('6/6 · 4/6')
    const f: Frames = { from: 0, n: 3, time: [0, 0.05, 0.1], q: [[0], [1], [2]], base: [], b: [] }
    expect(frameAt(f, -1)).toEqual([0, 0]); expect(frameAt(f, 1)).toEqual([2, 0])
    const [k, u] = frameAt(f, 0.075)
    expect(k).toBe(1); expect(u).toBeCloseTo(0.5); expect(lerpRow(f.q[1], f.q[2], u)[0]).toBeCloseTo(1.5)
  })
  it('names new boxes and finds the person\'s boxes among body names', () => {
    expect(freeName([{ name: 'box_1', x: 0, y: 0, z: 0, size: [1, 1, 1] }], 'box')).toBe('box_2')
    expect(boxNames(['arm_r_link5', 'obstacle_bench_box_1', 'bench_pillar_2', 'obstacle_pillar_0'])).toEqual(['box_1', 'pillar_2'])
  })
})

describe('Skills v2 (M6): what the robot uses now, custom, the status matrix', () => {
  const live = { idx21_arm_l_joint1: 0.1 }
  it('the defaults are what the robot uses: its speed now, from where it stands, the latest look', () => {
    const d = robotDefaults(skill(), scale, scenes, live)
    expect(d).toMatchObject({ space: 'around', speed: 0.3, start: 'robot', joints: live, obstacles: [], params: { amplitude: 0.5 } })
    expect(robotDefaults(skill(), scale, { ...scenes, looks: [] }, null)).toMatchObject({ space: 'empty', start: 'robot', joints: null })
    expect(robotDefaults(skill({ kind: 'action' }), scale, scenes, live)).toMatchObject({ speed: null, start: 'made', joints: null })
    expect(specOf(skill(), scenes, d)?.start).toBe('robot')  // the rehearsal Play on robot needs
  })
  it('custom: what differs from what the robot uses, in words (a new joint reading is the same choice)', () => {
    const d = robotDefaults(skill(), scale, scenes, live)
    expect(customOf({ ...d, joints: { idx21_arm_l_joint1: 0.2 } }, d)).toEqual([])
    expect(customOf({ ...d, speed: 0.6, start: 'made', space: 'empty' }, d)).toEqual(['space: empty', 'speed 0.60 (robot 0.30)', 'start: as made'])
    expect(customOf({ ...d, params: { amplitude: 0.9 }, obstacles: [{ name: 'box_1', x: 0, y: 0, z: 0, size: [0.1, 0.1, 0.1] }] }, d)).toEqual(['parameters', '1 box'])
  })
  it('the robot column: pass / fail apart from freshness', () => {
    const r = { id: 'a', verdict: 'pass', ran: true, ended: 1000, speed_rad_s: 0.3, from_here: true, manifest_same: true }
    expect(robotCell(r, 1060, 900)).toMatchObject({ level: 'ok', text: 'passed · 60 s ago' })
    expect(robotCell(r, 1000 + 1200, 900)).toMatchObject({ level: 'warn', text: 'passed · 20 min ago' })
    expect(robotCell({ ...r, from_here: false }, 1060, 900).level).toBe('warn')
    expect(robotCell({ ...r, manifest_same: false }, 1060, 900).title).toContain('manifest changed')
    expect(robotCell({ ...r, verdict: 'refused', ran: false }, 1060, 900)).toMatchObject({ level: 'bad', text: 'refused · 60 s ago' })
    expect(robotCell(undefined, 0, 900).level).toBe('none')
    expect(playCell({ ok: false, why: 'the robot moved', at: 0 }, 7200)).toMatchObject({ level: 'warn', text: 'not played · 2 h ago' })
  })
})
