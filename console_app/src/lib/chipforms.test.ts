import { describe, expect, it } from 'vitest'
import { controlForms, healthForms, ownerForms, reasonForms } from './chipforms'
import { fit, nextShorten, type FitItem } from './fit'

const whole = (full: string, form: string) => !form || full.split(/\s+/).join(' ').includes(form.split(/\s+/)[0])

describe('chip forms: whole words, longest first, the full text first', () => {
  it('the state reason: whole, its head, nothing', () => {
    expect(reasonForms('console up: RESET or START')).toEqual(['console up: RESET or START', 'console up', ''])
    expect(reasonForms('paused (operator)')).toEqual(['paused (operator)', 'paused', ''])
    expect(reasonForms('')).toEqual([''])
  })
  it('health: the row and its value, the row, the count', () => {
    expect(healthForms(3, 'LLM', 'not responding')).toEqual(['3 · LLM: not responding', '3 · LLM', '3 health issues', '3 issues'])
    expect(healthForms(1, 'LLM', 'not responding')).toEqual(['LLM: not responding', 'LLM'])
    expect(healthForms(0, null, '')).toEqual(['Health OK'])
  })
  it('owner: the label, then its kind', () => {
    expect(ownerForms('script: play_rally_robot.py')).toEqual(['script: play_rally_robot.py', 'script'])
    expect(ownerForms('none')).toEqual(['none'])
  })
  it('control: always says who has control', () => {
    const f = controlForms(false, 3, 1, 'control: you')
    expect(f).toEqual(['3 ms · 1 page · control: you', '3 ms · control: you', 'control: you'])
    expect(controlForms(true, 3, 1, 'control: you')).toEqual(['LINK LOST'])
    const b = controlForms(false, 3, 1, 'control: you', 'worst 110 ms')  // r3: the heartbeat's worst gap leads
    expect(b).toEqual(['worst 110 ms · rtt 3 ms · 1 page · control: you', 'worst 110 ms · control: you', 'control: you'])
    for (const x of f) expect(whole(f[0], x)).toBe(true)
  })
})

describe('fit: every chip takes its first step before any takes a second; low priority first', () => {
  it('picks the lowest priority at the least-shortened step', () => {
    const it: FitItem[] = [{ prio: 1, at: 0, n: 3 }, { prio: 5, at: 0, n: 3 }, { prio: 3, at: 0, n: 1 }]
    expect(nextShorten(it)).toBe(1)
    it[1].at = 1
    expect(nextShorten(it)).toBe(0)  // (prio 3 has one form only)
    it[0].at = 1
    expect(nextShorten(it)).toBe(1)
    it[0].at = 2; it[1].at = 2
    expect(nextShorten(it)).toBe(-1)
  })
  it('stops as soon as it fits, and starts from the longest forms each time', () => {
    const widths = [[100, 60, 20], [80, 40, 10]], room = { w: 150 }
    const items: FitItem[] = [{ prio: 1, at: 2, n: 3 }, { prio: 2, at: 2, n: 3 }]
    const shown = [0, 0]
    const apply = (i: number, at: number) => { shown[i] = at }
    const total = () => widths[0][shown[0]] + widths[1][shown[1]]
    fit(items, () => total() > room.w, apply)
    expect(shown).toEqual([0, 1])  // 100 + 40: the lower priority gave way first
    room.w = 70
    fit(items, () => total() > room.w, apply)
    expect(shown).toEqual([1, 2])  // 60 + 10
    room.w = 1000
    fit(items, () => total() > room.w, apply)
    expect(shown).toEqual([0, 0])
  })
  it('gives up (shortest everywhere) when nothing fits', () => {
    const shown = [0]
    fit([{ prio: 1, at: 0, n: 2 }], () => true, (i, at) => { shown[i] = at })
    expect(shown).toEqual([1])
  })
})
