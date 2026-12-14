import { describe, expect, it } from 'vitest'
import { appliesText, contactView, runningWith } from './settings'

const INFO = { need: 2, checkout_ms: 10, names: { '1': 'low', '2': 'medium', '3': 'high' } }

describe('contact detection read-back', () => {
  it('no read-back is NoData (amber), never OK', () => {
    expect(contactView(null, INFO).level).toBe('warn')
    expect(contactView({ err: 'boom' }, INFO).text).toBe('read failed')
  })
  it('off is amber and says how to turn it on; on at the vendor sensitivity is OK; on but too low is amber', () => {
    const off = contactView({ enabled: false, sensitivity: 3, checkout_timeout_ms: 5 }, INFO)
    expect([off.text, off.level]).toEqual(['OFF', 'warn'])
    expect(off.title).toContain('vendor_safety on')
    expect(contactView({ enabled: true, sensitivity: 2, checkout_timeout_ms: 10 }, INFO)).toMatchObject({ text: 'ON · medium · 10 ms', level: 'ok' })
    expect(contactView({ enabled: true, sensitivity: 1, checkout_timeout_ms: 10 }, INFO).level).toBe('warn')
  })
})

describe('the Running-with strip', () => {
  const info = { speed: { label: 'Arm speed mode', applies: ['next session', 'next skill play'] }, nav_speed: { label: 'Base speed', applies: ['next session'] } }
  const chips = runningWith({
    settings: { speed: 'operator', ready_plans: 'off', nav_speed: 'ceiling', start_pose: 'default', brain: 'edge' }, info,
    speedText: '1.50', contact: { enabled: true, sensitivity: 2, checkout_timeout_ms: 10 }, contactInfo: INFO, who: 'social / mateo',
  })
  it('always shows every setting the session runs with, each pointing at its control', () => {
    expect(chips.map(c => c.key)).toEqual(['speed', 'contact', 'ready_plans', 'nav_speed', 'start_pose', 'brain', 'who'])
    for (const c of chips.filter(c => c.key !== 'who')) expect(c.to).toBe('robot/settings/' + c.key)
    expect(chips.find(c => c.key === 'who')!.to).toBe('setup')
  })
  it('says the value, the live cap and when it applies', () => {
    const sp = chips[0]
    expect(sp.value).toBe('operator 1.50')
    expect(sp.title).toContain('applies: next session · next skill play')
    expect(appliesText(undefined)).toBe('')
  })
  it('an unknown value shows as ?, not as a default', () => {
    expect(runningWith({ settings: {}, info: null, speedText: null, contact: null, contactInfo: null, who: null }).map(c => c.value))
      .toEqual(['?', 'no read-back', '?', '?', '?', '?', 'none picked'])
  })
})
