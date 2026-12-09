import { describe, expect, it } from 'vitest'
import { baseItem } from './base'

const rails = { 'left traction': 1, 'right traction': 1, 'left steering': 1, 'right steering': 1 }
const idle = { id: 0, state: 0, type: 0, name: 'idle' }

describe('base readiness row', () => {
  it('ready, with the pedal fault as info only', () => {
    const r = baseItem({ ready: true, why: [], task: idle, chassis_error: 0, rails, plug: 0, pedal_fault: 1 })!
    expect(r[0]).toBe('Base'); expect(r[1]).toBe('ok')
    expect(r[2]).toMatch(/^ready to drive · task 0 idle · chassis_error 0 · rails 4\/4 on · charger out · pedal fault 1 \(info\)$/)
  })
  it('only the charger: parked, not an alarm', () => {
    const r = baseItem({ ready: false, why: ['the charger is plugged in: unplug it first'], task: idle, chassis_error: 0, rails, plug: 1 })!
    expect(r[1]).toBe('ok'); expect(r[2]).toMatch(/^won't drive: the charger/)
  })
  it('dead wheels or a stuck task are bad; a running task warns', () => {
    expect(baseItem({ ready: false, why: ['chassis_error 3'], task: idle, chassis_error: 3, rails, plug: 0 })![1]).toBe('bad')
    expect(baseItem({ ready: false, why: ['rail'], task: idle, chassis_error: 0, rails: { ...rails, 'left traction': 0 }, plug: 0 })![1]).toBe('bad')
    expect(baseItem({ ready: false, why: ['stuck'], task: { id: 2, state: 6, type: 4, name: 'cancelling' }, chassis_error: 0, rails, plug: 0 })![1]).toBe('bad')
    const run = baseItem({ ready: false, why: ['a', 'b'], task: { id: 2, state: 2, type: 3, name: 'running' }, chassis_error: 0, rails, plug: 1 })!
    expect(run[1]).toBe('warn'); expect(run[2]).toMatch(/^won't drive: a \(\+1\) · task 2 running/)
  })
  it('no report: no row', () => {
    expect(baseItem(null)).toBeNull(); expect(baseItem({})).toBeNull()
  })
})
