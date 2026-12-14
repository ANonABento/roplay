import { describe, expect, it } from 'vitest'
import { pedalItem } from './pedal'

describe('e-stop pedal', () => {
  it('released, pressed, faulted, unread', () => {
    expect(pedalItem({ pedal: 0, pedal_fault: 0 })).toEqual(['E-stop pedal', 'ok', 'released, no fault (0 / 0)'])
    expect(pedalItem({ pedal: 1, pedal_fault: 0 })![1]).toBe('bad')
    expect(pedalItem({ pedal: 1, pedal_fault: 0 })![2]).toBe('PRESSED (state 1)')
    const f = pedalItem({ pedal: 0, pedal_fault: 2 })!
    expect(f[1]).toBe('bad'); expect(f[2]).toMatch(/^FAULT \(code 2\)/)
    expect(pedalItem({ pedal: -1, pedal_fault: -1 })![1]).toBe('warn')
    expect(pedalItem({})).toBeNull(); expect(pedalItem(null)).toBeNull()
  })
})
