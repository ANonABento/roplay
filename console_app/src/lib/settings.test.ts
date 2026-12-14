import { describe, expect, it } from 'vitest'
import { appliesText, contactBlock, contactView, runningWith } from './settings'

const INFO = { need: 2, checkout_ms: 10, names: { '1': 'low', '2': 'medium', '3': 'high' } }

describe('contact detection read-back', () => {
  it('no read-back is NoData (amber), never OK', () => {
    expect(contactView(null, INFO).level).toBe('warn')
    expect(contactView({ err: 'boom' }, INFO).text).toBe('read failed')
  })
  it('off is amber and says how to turn it on; on at the vendor sensitivity is OK; on but too low is amber', () => {
    const off = contactView({ enabled: false, sensitivity: 3, checkout_timeout_ms: 5 }, INFO)
    expect([off.text, off.level]).toEqual(['OFF', 'warn'])
    expect(off.title).toContain('Robot → Settings → Motion & safety')  // (M4: the control is on the console now)
    expect(contactView({ enabled: true, sensitivity: 2, checkout_timeout_ms: 10 }, INFO)).toMatchObject({ text: 'ON · medium · 10 ms', level: 'ok' })
    expect(contactView({ enabled: true, sensitivity: 1, checkout_timeout_ms: 10 }, INFO).level).toBe('warn')
  })
})

describe('the Running-with strip', () => {
  const info = { speed: { label: 'Arm speed mode', applies: ['next session', 'next skill play'] },
    nav_speed: { label: 'Base speed', applies: ['next session'], values: { ceiling: '0.3 m/s', vendor: '0.7 m/s' } } }
  const chips = runningWith({
    settings: { speed: 'operator', ready_plans: 'off', nav: 'off', nav_speed: 'ceiling', start_pose: 'default', brain: 'edge' }, info,
    speedText: '1.50', contact: { enabled: true, sensitivity: 2, checkout_timeout_ms: 10 }, contactInfo: INFO,
    who: { scenario: 'Fast food', persona: 'Mateo', offered: ' · 5 gestures, 2 tools' },
  })
  const by = (k: string) => chips.find(c => c.key === k)!
  it('always shows every setting the session runs with, each pointing at its control', () => {
    expect(chips.map(c => c.key)).toEqual(['speed', 'contact', 'ready_plans', 'nav', 'nav_speed', 'start_pose', 'brain', 'who'])
    for (const c of chips.filter(c => c.key !== 'who')) expect(c.to).toBe('robot/settings/' + c.key)
    expect(by('who').to).toBe('setup')
  })
  it('says the value in plain words with units, the live cap and when it applies (polish 12-14 #6)', () => {
    expect(by('speed').forms[0]).toBe('Arm speed: operator · cap now 1.50 rad/s')
    expect(by('speed').title).toContain('applies: next session · next skill play')
    expect(by('ready_plans').forms[0]).toBe('Ready plans: off')
    expect(by('nav').forms[0]).toBe('Navigation: off')
    expect(by('nav_speed').forms[0]).toBe('Base speed: 0.3 m/s (ceiling)')
    expect([by('nav_speed').label, by('nav_speed').value]).toEqual(['Base speed', '0.3 m/s (ceiling)'])
    expect(by('start_pose').forms[0]).toBe('Start pose: default')
    expect(by('who').forms).toEqual(['Session: Fast food / Mateo · 5 gestures, 2 tools', 'Session: Fast food / Mateo', 'Session: Mateo'])
    expect(appliesText(undefined)).toBe('')
  })
  it('each chip has a shorter form, in whole words (the chrome never cuts one)', () => {
    for (const c of chips) {
      expect(c.forms.length).toBeGreaterThan(1)
      for (const f of c.forms) expect(f.length).toBeLessThanOrEqual(c.forms[0].length)
    }
    expect(by('ready_plans').forms[1]).toBe('Ready: off')
    expect(by('nav_speed').forms[1]).toBe('Base: 0.3 m/s')
  })
  it('an unknown value is a dash with why in the tooltip: never "?", never a default', () => {
    const u = runningWith({ settings: {}, info: null, speedText: null, contact: null, contactInfo: null, who: null })
    expect(u.map(c => c.value)).toEqual(['—', '—', '—', '—', '—', '—', '—', 'none picked'])
    for (const c of u.filter(c => c.key !== 'who')) {
      expect(c.unknown).toBe(true)
      expect(c.forms.join(' ')).not.toContain('?')
      expect(c.title).toMatch(/no robot data yet/)
    }
  })
})

describe('contact on / off (Q20) is offered only with nothing running', () => {
  it('at START or STOPPED with nothing moving; never open, paused, busy or without a link', () => {
    const none = { kind: 'none' }
    expect(contactBlock({ gate: ['start', 'x'], lost: false, owner: none })).toBeNull()
    expect(contactBlock({ gate: ['stop', 'x'], lost: false, owner: none })).toBeNull()
    expect(contactBlock({ gate: null, lost: false, owner: none })).toMatch(/STOP it first/)
    expect(contactBlock({ gate: ['pause', 'x'], lost: false, owner: none })).toMatch(/paused/)
    expect(contactBlock({ gate: ['start', 'x'], lost: false, owner: none, homing: 'checking the pose' })).toMatch(/busy/)
    expect(contactBlock({ gate: ['start', 'x'], lost: false, owner: { kind: 'script' } })).toMatch(/moving/)
    expect(contactBlock({ gate: ['start', 'x'], lost: true, owner: none })).toMatch(/no link/)
  })
})
