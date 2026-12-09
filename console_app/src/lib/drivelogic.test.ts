import { describe, expect, it } from 'vitest'
import { driveCmd, driveHint, PAD, stationCmd, STEPS } from './drivelogic'
import { DIRS, TURN } from './rules'

describe('drive pad', () => {
  it('has one button per direction the rules know', () => {
    expect(PAD.map(p => p[0]).sort()).toEqual(Object.keys(DIRS).sort())
  })
  it('sends the same command the Navigation pane sent', () => {
    expect(driveCmd('f', 0.1)).toEqual({ cmd: 'drive', dx: 0.1, dy: 0, dyaw: 0 })
    expect(driveCmd('r', 0.25)).toEqual({ cmd: 'drive', dx: 0, dy: -0.25, dyaw: 0 })
    expect(driveCmd('ccw', 0.05)).toEqual({ cmd: 'drive', dx: 0, dy: 0, dyaw: TURN })  // a turn ignores the step
    expect(stationCmd('table')).toEqual({ cmd: 'drive', station: 'table' })
    expect(STEPS).toContain(0.1)
  })
  it('says why not before anything else', () => {
    const base = { driving: false, block: null, target: null, stationBlock: null, last: null, step: 0.1 }
    expect(driveHint({ ...base, driving: true, block: '' }).level).toBe('go')
    expect(driveHint({ ...base, block: 'PAUSED' })).toEqual({ text: 'PAUSED', level: 'bad' })
    expect(driveHint({ ...base, target: 'bin', stationBlock: '3.00 m away: at most 2 m' }).text).toBe('go to bin: 3.00 m away: at most 2 m')
    expect(driveHint({ ...base, last: { what: 'ahead 10 cm', why: 'done' } }).text).toBe('last: ahead 10 cm — done')
    expect(driveHint(base).text).toContain('10 cm')
  })
})
