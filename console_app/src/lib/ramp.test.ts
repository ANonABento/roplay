import { describe, expect, it } from 'vitest'
import { counts, dayText, VERDICT_TEXT, type Step } from './ramp'

const step = (id: string, verdict: Step['verdict']): Step => ({ id, title: id, auto: verdict, verdict })

describe('ramp', () => {
  it('counts the operator-or-logs verdicts (skip counts as done)', () => {
    expect(counts([step('deploy', 'pass'), step('speed_0.3', 'fail'), step('speed_0.4', 'none'), step('drops', 'partial'), step('grips', 'skip')]))
      .toEqual({ pass: 2, fail: 1, open: 2 })
  })
  it('writes days and verdicts for people', () => {
    expect(dayText('20261205')).toBe('2026-12-05')
    expect(dayText('x')).toBe('x')
    expect(VERDICT_TEXT.none).toBe('no log')
    expect(VERDICT_TEXT.warn).toBe('check')
  })
})
