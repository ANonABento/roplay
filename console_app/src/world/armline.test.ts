import { describe, expect, it } from 'vitest'
import { armLine } from './armline'
import type { ArmLive } from '../lib/arm'

const arm = (t: object, cap = 0.3): ArmLive => ({ alive: true, speed: { cap_rad_s: cap, mode: 'near' }, tracking: t } as unknown as ArmLive)

describe("the read-outs' arm line", () => {
  it('no arm process: dashes, nothing refused', () => {
    expect(armLine(null, null)).toMatchObject({ speed: '—', cap: '—', tube: '—', tubeR: '—', refused: 0, speedLevel: '', tubeLevel: '' })
  })
  it('a moving arm inside its limits', () => {
    const L = armLine(arm({ moving: true, speed_now_rad_s: 0.22, tube_now_mrad: 24, tube_rad: 0.1, refused: 0 }), { violations: 0 })
    expect(L).toMatchObject({ speed: '0.22', cap: '0.30', tube: '24', tubeR: '100', refused: 0, speedLevel: '', tubeLevel: '' })
    expect(L.title).toContain('0.30 rad/s cap (near)')
  })
  it('a still arm reads 0 whatever the last speed was', () => {
    expect(armLine(arm({ moving: false, speed_now_rad_s: 0.2 }), null).speed).toBe('0.00')
  })
  it('warns near the cap and the tube, and counts refusals from both places', () => {
    const L = armLine(arm({ moving: true, speed_now_rad_s: 0.29, tube_now_mrad: 85, tube_rad: 0.1, refused: 2 }), { violations: 1 })
    expect(L).toMatchObject({ speedLevel: 'warn', tubeLevel: 'bad', refused: 3 })
    expect(armLine(arm({ moving: true, speed_now_rad_s: 0.31, tube_now_mrad: 55, tube_rad: 0.1 }), null)).toMatchObject({ speedLevel: 'bad', tubeLevel: 'warn' })
  })
})
