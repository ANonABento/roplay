import { describe, expect, it } from 'vitest'
import { toolEndView, toolTone } from './tools'

describe('tool end', () => {
  it('a fast done tool drops (the tools line has it); a slow one stays', () => {
    expect(toolEndView({ k: 'tool', what: 'order(items=can)', state: 'end', status: 'done', s: 0.0 }).drop).toBe(true)
    const v = toolEndView({ k: 'tool', what: 'fetch(item=can)', state: 'end', status: 'done', s: 12.3 })
    expect(v.drop).toBe(false)
    expect(v.text).toBe('fetch can · 12.3 s · done')
    expect(v.tone).toBe('ok')
  })
  it('a failure is red with its own words, even when instant', () => {
    const v = toolEndView({ k: 'tool', what: 'fetch(item=can)', state: 'end', status: 'failed', s: 74.2, say: 'Missed can at lift.' })
    expect(v.tone).toBe('bad')
    expect(v.text).toBe('fetch can · 74.2 s · FAILED')
    expect(v.say).toBe('Missed can at lift.')
    expect(toolEndView({ k: 'tool', what: 'pick(item=x)', state: 'end', status: 'error', s: 0.1 }).drop).toBe(false)
  })
  it('a stop or a refusal is amber, not red', () => {
    expect(toolEndView({ k: 'tool', what: 'pick(item=x)', state: 'end', status: 'stopped', s: 3 }).tone).toBe('stop')
    const r = toolEndView({ k: 'tool', what: 'fetch(item=can)', state: 'refused', say: 'system PAUSE' })
    expect(r.tone).toBe('stop')
    expect(r.text).toBe('fetch can · not started · REFUSED')
    expect(toolTone(undefined)).toBe('ok')
  })
})
