import { describe, expect, it } from 'vitest'
import { bannerOf, mayReload, ownBundle, type BannerCtx } from './version'

const base: BannerCtx = { lost: false, lostFor: 0, helloAt: 50000, bye: null, now: 100000, server: { boot: 1, bundle: 'next-app-A1.js' }, mine: 'next-app-A1.js', restartedAt: null }

describe('the link banner (r3 item 4): gone, restarting, restarted, a different version', () => {
  it('bundle from a chunk url; none in the dev server', () => {
    expect(ownBundle('http://127.0.0.1:8790/static/next-app-O9Gnxtln.js')).toBe('next-app-O9Gnxtln.js')
    expect(ownBundle('http://localhost:5175/src/lib/version.ts')).toBeNull()
  })
  it('nothing to say when all is well', () => expect(bannerOf(base).kind).toBe('none'))
  it('lost: said after a second; "restarting" when the console said bye recently', () => {
    expect(bannerOf({ ...base, lost: true, lostFor: 400 }).kind).toBe('none')
    expect(bannerOf({ ...base, lost: true, lostFor: 6200 })).toEqual({ kind: 'lost', restarting: false, secs: 6, why: undefined })
    const b = bannerOf({ ...base, lost: true, lostFor: 2000, bye: { why: 'restart', at: base.now - 2100 } })
    expect(b.kind === 'lost' && b.restarting).toBe(true)
    // a bye from before the latest hello (an earlier restart, reconnected since) does not explain a later outage
    const old = bannerOf({ ...base, lost: true, lostFor: 2000, helloAt: base.now - 2500, bye: { why: 'restart', at: base.now - 3000 } })
    expect(old.kind === 'lost' && !old.restarting).toBe(true)
  })
  it('a page from before a deploy; none in dev; lost wins', () => {
    expect(bannerOf({ ...base, server: { boot: 2, bundle: 'next-app-B2.js' } }).kind).toBe('version')
    expect(bannerOf({ ...base, mine: null, server: { boot: 2, bundle: 'next-app-B2.js' } }).kind).toBe('none')
    expect(bannerOf({ ...base, lost: true, lostFor: 3000, server: { boot: 2, bundle: 'next-app-B2.js' } }).kind).toBe('lost')
  })
  it('restarted: for a few seconds after a new boot', () => {
    expect(bannerOf({ ...base, restartedAt: base.now - 2000 }).kind).toBe('restarted')
    expect(bannerOf({ ...base, restartedAt: base.now - 9000 }).kind).toBe('none')
  })
  it('reload by itself only when nothing moves, is held or typed', () => {
    const q = { gate: ['start', 'ready'] as [string, string], lost: false, holding: false, typing: false, palette: false, homing: false }
    expect(mayReload(q).ok).toBe(true)
    expect(mayReload({ ...q, gate: ['stop', 'x'] }).ok).toBe(true)
    expect(mayReload({ ...q, gate: null }).why).toMatch(/gate is open/)
    expect(mayReload({ ...q, holding: true }).ok).toBe(false)
    expect(mayReload({ ...q, typing: true }).ok).toBe(false)
    expect(mayReload({ ...q, homing: true }).ok).toBe(false)
    expect(mayReload({ ...q, lost: true }).ok).toBe(false)
    expect(mayReload({ ...q, tried: true }).why).toMatch(/by hand/)  // never a reload loop
  })
})
