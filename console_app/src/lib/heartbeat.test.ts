import { describe, expect, it } from 'vitest'
import { HELPER, hbCause, hbFix, hbLevel, hbShort, hbText, secs, type HbHealth } from './heartbeat'

const rule = { every_ms: 100, deadman_ms: 500, warn_ms: 250, window_s: 60, page_quiet_ms: 3000 }
const g = (last: number | null, worst: number | null) => ({ last_ms: last, worst_ms: worst, age_ms: 20 })
const h = (o: Partial<HbHealth> = {}): HbHealth => ({ gate: g(100, 110), sources: { p1: g(100, 110) }, helper: null, loop: g(0, 3), rule, ...o })

describe('heartbeat health (r3): what the robot counted, never OK without a report', () => {
  it('levels: under half the dead-man ok, over half warn, at the dead-man bad, no report warn', () => {
    expect(hbLevel(h())).toBe('ok')
    expect(hbLevel(h({ gate: g(100, 251) }))).toBe('warn')
    expect(hbLevel(h({ gate: g(100, 500) }))).toBe('bad')
    expect(hbLevel(null)).toBe('warn')
    expect(hbLevel(h({ gate: g(null, null) }))).toBe('warn')
  })
  it('a gap with a page socket closed near it: a reconnect (a frozen tab, a reload, a link drop)', () => {
    const r = h({ gate: { ...g(100, 1300), worst_ago_ms: 4000 }, closes_ago_ms: [4100] })
    expect(hbLevel(r)).toBe('bad')
    expect(hbCause(r, 'p2')).toMatch(/reconnected/)
    expect(hbCause({ ...r, closes_ago_ms: [30000] }, 'p2')).not.toMatch(/reconnected/)  // a close long before: not it
  })
  it('cause: the server loop, a page the helper covered, both quiet, this page', () => {
    expect(hbCause(h({ gate: g(100, 400), loop: g(0, 380) }), 'p1')).toMatch(/server was busy/)
    const covered = h({ gate: g(100, 110), sources: { p1: g(100, 1300), [HELPER]: g(100, 100) }, helper: { counted: true } })
    expect(hbCause(covered, 'p1')).toMatch(/helper covered it/)
    const both = h({ gate: g(100, 900), sources: { p1: g(100, 900), [HELPER]: g(100, 900) }, helper: { counted: true } })
    expect(hbCause(both, 'p1')).toMatch(/link .* or the laptop slept/)
    expect(hbCause(h({ gate: g(100, 700), sources: { p1: g(100, 700) } }), 'p1')).toMatch(/this page's own beats/)
  })
  it('fix: no helper -> start it; helper not counted -> bring the tab back; ok -> nothing', () => {
    expect(hbFix(h(), 'ok')).toBe('')
    expect(hbFix(h(), 'warn')).toMatch(/console.sh beater/)
    expect(hbFix(h({ helper: { counted: false } }), 'bad')).toMatch(/3.0 s/)
  })
  it('read-outs', () => {
    expect(secs(140)).toBe('140 ms')
    expect(secs(1300)).toBe('1.3 s')
    expect(hbShort(h())).toBe('worst 110 ms')
    expect(hbShort(null)).toBe('beat —')
    expect(hbText(h({ helper: { counted: true } }))).toBe('last 100 ms · worst 60 s 110 ms · helper on')
  })
})
