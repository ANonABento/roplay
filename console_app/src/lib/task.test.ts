import { describe, expect, it } from 'vitest'
import { HOLD_MS, layoutOfTask, nextLayout, actedSince, shownAsSticky, stickyRefusal, taskOf, turnTimes, type TaskInput } from './task'
import { validPin, LAYOUTS, LAYOUT_IDS } from './layouts'
import type { Ev } from './events'

const I = (x: Partial<TaskInput> = {}): TaskInput => ({ sessionLive: false, scenarioUsesArm: false, homing: null, tool: null, skill: null, ...x })

describe('the task (what the robot is doing now)', () => {
  it('a skill playing on the robot is a gesture (its progress, or the console job)', () => {
    expect(taskOf(I({ skill: 'wave' }))).toMatchObject({ kind: 'gesture', pushed: true, detail: 'wave' })
    expect(taskOf(I({ homing: 'playing bow on the robot' }))).toMatchObject({ kind: 'gesture', detail: 'bow' })
  })
  it('a voice tool says its kind: fetch / pick are a pick, act a gesture; an unknown tool leaves the session kind', () => {
    expect(taskOf(I({ sessionLive: true, tool: 'fetch red can' }))).toMatchObject({ kind: 'pick', pushed: true, detail: 'red can' })
    expect(taskOf(I({ sessionLive: true, tool: 'act wave' }))).toMatchObject({ kind: 'gesture', pushed: true })
    expect(taskOf(I({ sessionLive: true, tool: 'say hello' }))).toMatchObject({ kind: 'talk', pushed: false })
    expect(taskOf(I({ sessionLive: true, tool: 'go_to shelf' }))).toMatchObject({ kind: 'nav', pushed: true })
  })
  it('the base\'s job (the nav lane, M10) is a nav task with its own layout, held after it ends', () => {
    const t = taskOf(I({ sessionLive: true, nav: 'go_to:drink shelf' }))
    expect(t).toMatchObject({ kind: 'nav', pushed: true, label: 'driving to drink shelf' })
    expect(layoutOfTask(t, false)).toBe('nav')
    const a = nextLayout(null, t, false, null, 1000)
    expect(nextLayout(a, taskOf(I({ sessionLive: true })), false, null, 3000).id).toBe('nav')  // held
    expect(nextLayout(a, taskOf(I({ sessionLive: true })), false, null, 1000 + HOLD_MS + 1).id).toBe('talk')
    expect(taskOf(I({ skill: 'wave', nav: 'follow' })).kind).toBe('gesture')  // the console's own play first
  })
  it('a live session talks, or picks when its scenario uses the arm; nothing running is idle', () => {
    expect(taskOf(I({ sessionLive: true })).kind).toBe('talk')
    expect(taskOf(I({ sessionLive: true, scenarioUsesArm: true })).kind).toBe('pick')
    expect(taskOf(I()).kind).toBe('idle')
    expect(taskOf(I({ homing: 'driving the arms to' })).kind).toBe('idle')  // a RESET is not a task layout
  })
  it('idle shows the layout of the session picked next', () => {
    expect(layoutOfTask(taskOf(I()), true)).toBe('pick')
    expect(layoutOfTask(taskOf(I()), false)).toBe('talk')
  })
})

describe('the layout shown (task-driven, held, pinnable)', () => {
  const talk = taskOf(I({ sessionLive: true })), gesture = taskOf(I({ sessionLive: true, tool: 'act wave' }))
  it('the task pushes its layout, and it is held HOLD_MS after the task ends (no flicker between turns)', () => {
    const a = nextLayout(null, gesture, false, null, 1000)
    expect(a).toMatchObject({ id: 'gesture', pinned: false, until: 1000 + HOLD_MS })
    const b = nextLayout(a, talk, false, null, 1000 + HOLD_MS - 1)
    expect(b.id).toBe('gesture'); expect(b.why).toMatch(/holding gesture/)
    expect(nextLayout(b, talk, false, null, 1000 + HOLD_MS + 1).id).toBe('talk')
  })
  it('a pin wins, and still says what the task would show (no hidden state)', () => {
    const p = nextLayout(null, gesture, false, 'talk', 0)
    expect(p).toMatchObject({ id: 'talk', auto: 'gesture', pinned: true })
  })
  it('a stored pin that names no layout falls back to Auto', () => {
    expect(validPin('pick')).toBe('pick'); expect(validPin('rally')).toBe('rally'); expect(validPin('docking')).toBeNull(); expect(validPin({ x: 1 })).toBeNull(); expect(validPin(null)).toBeNull()
  })
  it('every layout keeps the camera strip and leaves room for the side column', () => {
    for (const id of LAYOUT_IDS) {
      const L = LAYOUTS[id]
      expect(L.cams.length, id).toBeGreaterThan(0)
      expect(L.worldPct + L.minSidePct, id).toBeLessThanOrEqual(100)
      expect(L.worldPct, id).toBeGreaterThanOrEqual(L.minWorldPct)
    }
    expect(LAYOUTS.pick.cams).toEqual(['head', 'left', 'right'])  // the wrists see the grasp
  })
})

const ev = (seq: number, kind: Ev['kind'], x: Partial<Ev> = {}): Ev => ({ t: 'event', kind, seq, boot: 1, at: seq, ...x })
describe('the sticky refusal card (Q9: until the next action)', () => {
  const r = ev(5, 'refusal', { cmd: 'fetch', why: 'system PAUSE', source: 'tool' })
  it('the newest refusal stays while this page does nothing', () => {
    expect(stickyRefusal([ev(1, 'state'), r, ev(6, 'state')], 'p1', new Set())).toBe(r)
  })
  it('a command from this page after it clears it; another page\'s command does not', () => {
    expect(stickyRefusal([r, ev(7, 'command', { by_page: 'p1', cmd: 'reset' })], 'p1', new Set())).toBeNull()
    expect(stickyRefusal([r, ev(7, 'command', { by_page: 'p2', cmd: 'reset' })], 'p1', new Set())).toBe(r)
  })
  it('the refused command\'s own event (made before it was handled) does not clear it', () => {
    const own = ev(4, 'command', { by_page: 'p1', cmd: 'pause' }), refused = ev(5, 'refusal', { cmd: 'pause', why: 'nothing running', by_page: 'p1' })
    expect(stickyRefusal([own, refused], 'p1', new Set())).toBe(refused)
  })
  it('dismissed: gone (and an older refusal does not come back in its place)', () => {
    const older = ev(2, 'refusal', { why: 'older' })
    expect(stickyRefusal([older, r], 'p1', new Set(['1:5']))).toBeNull()
  })
  it('a new boot of the console: its events come after the old boot\'s', () => {
    const newBoot = { ...r, boot: 2, seq: 1 }
    expect(stickyRefusal([ev(9, 'command', { by_page: 'p1' }), newBoot], 'p1', new Set())).toBe(newBoot)
  })
})

describe('the talk card\'s turn times', () => {
  it('reads the bubbles\' chips', () => {
    expect(turnTimes(['stt 220ms', 'lag 40ms'], ['first audio 0.82s', 'llm 410ms', 'llm 1st 180ms', 'tts 1st 95ms']))
      .toEqual({ stt: 220, llm: 410, llm1st: 180, tts1st: 95, firstAudio: 820 })
    expect(turnTimes([], [])).toEqual({ stt: null, llm: null, llm1st: null, tts1st: null, firstAudio: null })
  })
})

describe('the rally task (M11)', () => {
  it('a stage publishing is the rally task with its own layout, before a base job', () => {
    const t = taskOf(I({ rally: 'glide', nav: 'go_to:shelf' }))
    expect(t).toMatchObject({ kind: 'rally', pushed: true, label: 'ping pong: glide' })
    expect(layoutOfTask(t, false)).toBe('rally')
    expect(LAYOUTS.rally.main).toBe('rally')
    expect(taskOf(I({ skill: 'wave', rally: 'glide' })).kind).toBe('gesture')  // the console's own play first
  })
})

describe('one refusal, one place (polish 12-14 #4, #5)', () => {
  const r = ev(5, 'refusal', { cmd: 'fetch', why: 'system PAUSE' })
  it('a refusal the sticky card shows is not toasted too; without the card (another page) it is', () => {
    expect(shownAsSticky(r, [r], 'p1', true)).toBe(true)
    expect(shownAsSticky(r, [r], 'p1', false)).toBe(false)
    const newer = ev(6, 'refusal', { cmd: 'go', why: 'x' })
    expect(shownAsSticky(r, [r, newer], 'p1', true)).toBe(false)  // (the card shows the newer one)
    expect(shownAsSticky(ev(5, 'state'), [ev(5, 'state')], 'p1', true)).toBe(false)
  })
  it('a refusal toast closes on this page\'s next action, not another page\'s', () => {
    expect(actedSince([r, ev(7, 'command', { by_page: 'p1' })], 'p1', r)).toBe(true)
    expect(actedSince([r, ev(7, 'command', { by_page: 'p2' })], 'p1', r)).toBe(false)
    expect(actedSince([ev(4, 'command', { by_page: 'p1' }), r], 'p1', r)).toBe(false)  // (the refused command's own event)
    expect(actedSince([r], null, r)).toBe(false)
  })
})
