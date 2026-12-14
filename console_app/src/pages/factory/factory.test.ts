import { describe, expect, it } from 'vitest'
import { refUrl, type Card, type Collection, type Plan } from './api'
import { bytes, clock, duration, words } from '../../lib/format'
import { cardLine, collectionScale, corners, findIn, firstStage, jobActions, matches, phaseKeys, planBounds, sideView, timeShares, tone, unionBounds, type FactoryRuns } from './format'
import { RENDERERS } from './Blocks'

const card = (id: string, over: Partial<Card> = {}): Card => ({ id, title: id, subtitle: '', tags: [], shape: null, mem: null, blocks: [], refs: [], ...over })

describe('states and words', () => {
  it('gives every state the runner and the view use a tone, and an unknown one the quiet tone', () => {
    expect(['pass', 'fail', 'needs_human', 'stale', 'pending'].map(tone)).toEqual(['ok', 'bad', 'warn', 'warn', 'quiet'])
    expect(['done', 'failed', 'needs_human_demos', 'in_progress', 'new', 'unchecked'].map(tone)).toEqual(['ok', 'bad', 'warn', 'run', 'quiet', 'warn'])
    expect(tone('something new')).toBe('quiet'); expect(tone(null)).toBe('quiet')
    expect(words('needs_human_demos')).toBe('needs human demos')
  })
  it('reads durations and sizes in the unit that fits', () => {
    expect([0.002, 2.649, 133.11, 7260, null].map(duration)).toEqual(['2 ms', '2.6 s', '2 min 13 s', '2 h 1 min', '—'])
    expect([512, 2048, 41178, 5 * 1024 * 1024].map(bytes)).toEqual(['512 B', '2.0 kB', '40 kB', '5.0 MB'])
  })
  it('shows a time of today as a clock and another day with its date', () => {
    const now = new Date(2026, 11, 9, 12, 0, 0)
    expect(clock(new Date(2026, 11, 9, 1, 41, 11).toISOString(), now)).toMatch(/^0?1:41:11$/)
    expect(clock(new Date(2026, 11, 8, 1, 41, 11).toISOString(), now)).toMatch(/8/)
    expect(clock('')).toBe('—'); expect(clock('not a time')).toBe('not a time')
  })
})

describe('a job', () => {
  const stages = [{ stage: 'intake', state: 'pass', duration_s: 1 }, { stage: 'evidence', state: 'fail', duration_s: 3 }, { stage: 'sim_build', state: 'pending', duration_s: null }] as never[]
  it('opens on the stage it stopped at, else the last one with a result', () => {
    expect(firstStage({ stopped_at: 'evidence', stages })).toBe('evidence')
    expect(firstStage({ stopped_at: null, stages })).toBe('evidence')
    expect(firstStage({ stopped_at: null, stages: [{ stage: 'intake', state: 'pending' }] as never[] })).toBe('intake')
    expect(firstStage({ stopped_at: null, stages: [] })).toBeNull()
  })
  it('shares the time between its stages', () => {
    expect(timeShares(stages)).toEqual([0.25, 0.75, 0])
    expect(timeShares([{ duration_s: null }, { duration_s: 0 }])).toEqual([0, 0])
  })
  it('builds a file URL from the links the server sent, and none without them', () => {
    const links = { file: '/factory/job/t1/file/' }
    expect(refUrl(links, { type: 'file', path: 'stages/02_evidence/a b.png' })).toBe('/factory/job/t1/file/stages/02_evidence/a%20b.png')
    expect(refUrl(links, { type: 'preview', path: 'x' })).toBeNull(); expect(refUrl(undefined, { type: 'file', path: 'x' })).toBeNull()
  })
})

describe('drawings', () => {
  const plan: Plan = { title: 'seed 0', ok: true, problems: [], table: { x: 0.9, y: 0, size: [0.8, 1.6], yaw: 0, height: 0.78 },
    bin: { x: 1.0, y: -0.3, size: [0.26, 0.34], yaw: 0, on_table: true }, obstacles: [],
    items: [{ name: 'can_0', kind: 'can', shape: 'cylinder', dims: [0.03, 0.12], x: 0.6, y: 1.0, yaw: 0, rgb: [1, 0, 0], task: true }] }
  it('turns a footprint by its yaw', () => {
    const c = corners({ x: 1, y: 0, size: [0.2, 0.4], yaw: Math.PI / 2 })
    expect(c[0][0]).toBeCloseTo(1.2); expect(c[0][1]).toBeCloseTo(-0.1)
  })
  it('bounds a plan around everything in it, and several plans together', () => {
    const b = planBounds(plan, 0.1)
    expect(b.x0).toBeCloseTo(0.4); expect(b.x1).toBeCloseTo(1.4); expect(b.y0).toBeCloseTo(-0.9); expect(b.y1).toBeCloseTo(1.1)  // the item beyond the table's edge
    const u = unionBounds([b, { x0: 0, x1: 1, y0: -2, y1: 0 }])!
    expect([u.x0, u.y0]).toEqual([0, -2]); expect(u.x1).toBeCloseTo(1.4); expect(unionBounds([])).toBeNull()
  })
  it('reads a shape from the side and scales a collection to its largest', () => {
    expect(sideView('cylinder', [0.033, 0.122])).toEqual({ w: 0.066, h: 0.122, round: true })
    expect(sideView('box', [0.05, 0.1, 0.02])).toEqual({ w: 0.1, h: 0.02, round: false })
    expect(sideView('sphere', [0.02])).toEqual({ w: 0.04, h: 0.04, round: true })
    expect(sideView('cylinder', undefined)).toBeNull(); expect(sideView('blob', [1])).toBeNull()
    const shape = (primitive: string, dims: number[]) => ({ kind: 'shape', primitive, dims })
    expect(collectionScale({ cards: [card('a', { shape: shape('cylinder', [0.03, 0.2]) }), card('b', { shape: shape('box', [0.3, 0.1, 0.1]) }), card('c')] })).toBeCloseTo(0.3)
    expect(collectionScale({ cards: [card('c')] })).toBe(0)
  })
  it('names each phase once for the legend, in the order met', () => {
    const p = (key: string) => ({ name: key + ':x', key, t0: 0, t1: 1 })
    expect(phaseKeys([{ phases: [p('pick:reach'), p('pick:grasp')] }, { phases: [p(''), p('pick:reach'), p('discard:carry')] }])).toEqual(['pick:reach', 'pick:grasp', 'discard:carry'])
  })
})

describe('cards', () => {
  const colls: Collection[] = [
    { id: 'skill_drafts', title: 'Skill drafts', source: 's', note: 'n', error: null, cards: [card('can', { subtitle: 'soda can, tin', tags: ['rigid'] })] },
    { id: 'video_verbs', title: 'Video verbs', source: 's', note: 'n', error: null, cards: [card('pick')] }]
  it('filters cards by every word typed, anywhere on the card', () => {
    const c = colls[0].cards[0]
    expect(matches(c, '')).toBe(true); expect(matches(c, 'SODA rigid')).toBe(true); expect(matches(c, 'soda mug')).toBe(false)
  })
  it('follows a card reference to its collection, and says when there is no such card', () => {
    expect(findIn(colls, 'video_verbs', 'pick')?.collection.title).toBe('Video verbs')
    expect(findIn(colls, 'video_verbs', 'fly')).toBeNull(); expect(findIn(colls, 'nowhere', 'pick')).toBeNull()
  })
})

describe('blocks', () => {
  it('has a renderer for every kind the read models send', () => {
    // roplay/viz/blocks.py's kinds, and the factory previews' (roplay/factory/previews.py)
    for (const k of ['kv', 'bars', 'table', 'text', 'json', 'image', 'video', 'lazy', 'shape', 'plans', 'episodes']) expect(RENDERERS[k], k).toBeTypeOf('function')
  })
})

describe('cardLine', () => {
  it('says what a card is: its subtitle, or its tags when the subtitle is only a path', () => {
    expect(cardLine({ subtitle: 'Drop the held item in the bin.', tags: ['rehearse'] })).toBe('Drop the held item in the bin.')
    expect(cardLine({ subtitle: 'configs/skill_drafts/coarse/pick_mug_video_what.json', tags: ['manipulation', 'coarse'] })).toBe('manipulation · coarse')
    expect(cardLine({ subtitle: '', tags: [] })).toBe('')
    expect(cardLine({ subtitle: 'cylinder, 200 g', tags: ['cylinder'] })).toBe('cylinder, 200 g')
  })
})

describe('run / retry / cancel (M11, Q40): one primary per job, greyed with why', () => {
  const st = (state: string) => ({ stage: 'gate', state, reason: '', stub: true, impl: '', finished_at: '', duration_s: null })
  const job = (state: string, stopped: string | null = null, running = false) => ({ job_id: 'j1', state, stopped_at: stopped, running, stages: [st(state === 'new' ? 'pending' : 'pass')] })
  const runs = (x: Partial<FactoryRuns> = {}): FactoryRuns => ({ allowed: true, why: null, max: 1, runs: [], ...x })
  it('run, retry from the failed stage, nothing when done, re-run the picked stage', () => {
    expect(jobActions(job('new'), runs(), null).primary).toEqual({ label: 'Run', blocked: null })
    expect(jobActions(job('failed', 'gate'), runs(), null).primary!.label).toBe('Retry from gate')
    expect(jobActions(job('done'), runs(), 'gate')).toMatchObject({ primary: null, rerun: { label: 'Re-run gate only', stage: 'gate', blocked: null } })
    expect(jobActions(job('needs_human_demos', 'teacher'), runs(), null).primary!.blocked).toMatch(/human demos/)
  })
  it('the Thor, another run, a foreign lock: greyed with why; this console\'s own run: Cancel', () => {
    expect(jobActions(job('failed', 'gate'), runs({ allowed: false, why: 'the Thor never runs factory jobs' }), null).primary!.blocked).toMatch(/Thor/)
    expect(jobActions(job('failed', 'gate'), runs({ runs: [{ job: 'j2', stage: null, since: 1, pid: 9, cancelling: false }] }), 'gate').rerun!.blocked).toMatch(/j2 is running/)
    expect(jobActions(job('failed', 'gate', true), runs(), null).primary!.blocked).toMatch(/another process/)
    expect(jobActions(job('failed', 'gate', true), runs({ runs: [{ job: 'j1', stage: null, since: 1, pid: 9, cancelling: false }] }), null)).toEqual({ primary: null, rerun: null, cancel: true })
    expect(jobActions(job('new'), null, null).primary!.blocked).toMatch(/not heard/)
  })
})
