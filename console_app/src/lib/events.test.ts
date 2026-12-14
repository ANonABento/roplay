import { describe as suite, expect, it } from 'vitest'
import { addEvents, breadcrumbs, describe, filterEvents, toasts, type Ev } from './events'

const ev = (seq: number, kind: Ev['kind'] = 'refusal', x: Partial<Ev> = {}): Ev =>
  ({ t: 'event', kind, seq, boot: 1, at: 100 + seq, cmd: 'start', why: 'RESET first', ...x })

suite('the event list (reducer)', () => {
  it('appends in server order, drops repeats (a reconnect hello), keeps at most max', () => {
    let l = addEvents([], [ev(1), ev(2)])
    l = addEvents(l, [ev(2), ev(3)])
    expect(l.map(e => e.seq)).toEqual([1, 2, 3])
    l = addEvents(l, [ev(5), ev(4)])  // a command event sent beside its command can land after its refusal
    expect(l.map(e => e.seq)).toEqual([1, 2, 3, 4, 5])
    expect(addEvents(l, [ev(6)], 3).map(e => e.seq)).toEqual([4, 5, 6])
  })
  it('a restarted console (new boot) starts its seq again, after the old ones', () => {
    const l = addEvents([ev(7)], [{ ...ev(1), boot: 2 }])
    expect(l.map(e => [e.boot, e.seq])).toEqual([[1, 7], [2, 1]])
  })
  it('returns the same list when nothing is new (no re-render)', () => {
    const l = addEvents([], [ev(1)])
    expect(addEvents(l, [ev(1)])).toBe(l)
    expect(addEvents(l, [])).toBe(l)
  })
  it('ignores what is not an event', () => {
    expect(addEvents([], [{ t: 'gate' } as any])).toEqual([])
  })
})

suite('breadcrumbs, toasts, words', () => {
  it('breadcrumbs are the events before, oldest first', () => {
    const l = [1, 2, 3, 4, 5].map(i => ev(i, 'state'))
    expect(breadcrumbs(l, l[4], 2).map(e => e.seq)).toEqual([3, 4])
    expect(breadcrumbs(l, ev(99))).toEqual([])
  })
  it('refusals toast; a forced take toasts on the two pages it concerns; routine events never', () => {
    expect(toasts(ev(1), 'p1')).toBe(true)
    expect(toasts(ev(2, 'command'), 'p1')).toBe(false)
    expect(toasts(ev(3, 'lease', { holder: 'p2', was: 'p1', forced: true }), 'p1')).toBe(true)
    expect(toasts(ev(3, 'lease', { holder: 'p2', was: 'p1', forced: true }), 'p3')).toBe(false)
    expect(toasts(ev(4, 'lease', { holder: 'p1', was: null, forced: false }), 'p1')).toBe(false)
  })
  it('says each kind in plain words', () => {
    expect(describe(ev(1))).toBe('START refused: RESET first')
    expect(describe(ev(2, 'command', { cmd: 'set', args: { key: 'speed', value: 'near' }, by_page: 'p1' }), 'p1')).toBe('SET key=speed value=near from this page')
    expect(describe(ev(3, 'state', { what: 'gate', now: ['stop', 'console STOP'] }))).toBe('gate stop · console STOP')
    expect(describe(ev(4, 'refusal', { cmd: 'rally_glide', why: 'glide NOT PASSED (1 of 2 lines): stop: person', source: 'rally' }))).toBe('ping pong · glide NOT PASSED (1 of 2 lines): stop: person')
    expect(describe(ev(3, 'state', { what: 'gate', now: null }))).toBe('gate open')
    expect(describe(ev(3, 'state', { what: 'skill_set', now: 'persona mateo: +gangnam', why: 'from the next Start session' }))).toBe('skill set: persona mateo: +gangnam · from the next Start session')
    expect(describe(ev(4, 'owner', { owner: { kind: 'skill', label: 'skill: wave' }, was: { kind: 'none', label: 'none' } }))).toBe('moving the robot: skill: wave (was none)')
    expect(describe(ev(5, 'lease', { holder: 'p2', was: 'p1', forced: true }), 'p1')).toBe('page p2 has control (taken from this page)')
  })
  it('filters by kind and words', () => {
    const l = [ev(1), ev(2, 'state', { what: 'gate', now: null })]
    expect(filterEvents(l, new Set(['refusal'])).length).toBe(1)
    expect(filterEvents(l, new Set(['refusal', 'state']), 'open').map(e => e.seq)).toEqual([2])
  })
})

suite('a voice tool\'s refusal reads in its own words (M8)', () => {
  it('says refused or failed itself, not "X refused: failed"', () => {
    const ev = { t: 'event', kind: 'refusal', seq: 1, boot: 1, at: 0, cmd: 'fetch', source: 'tool', why: 'fetch(item=cup) failed after 2.0 s: it slipped out' } as const
    expect(describe(ev as any)).toBe('fetch(item=cup) failed after 2.0 s: it slipped out')
  })
})
