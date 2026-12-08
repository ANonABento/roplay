import { describe, expect, it } from 'vitest'
import { armState, handRows, trackRows, type ArmLive } from './arm'

const moving: ArmLive = {
  pid: 1, alive: true, age_s: 0.2, speed: { mode: 'operator', cap_rad_s: 1.0, classes: { transit: { vel_rad_s: 1.0 }, approach: { vel_rad_s: 0.4 } } },
  lookahead: { on: true, mode: 'uniform', lead_now_mrad: 9.5, lead_max_mrad: 14.2, lead_ms: { j1: 60, j2: 75 } },
  tracking: { moving: true, class: 'approach', tube_rad: 0.1, tube_now_mrad: 22, tube_max_mrad: 31, plan_gap_now_mrad: 0, plan_gap_max_mrad: 1.2,
    speed_now_rad_s: 0.38, top_speed_rad_s: 0.97, clipped_ticks: 0, checked: 812, refused: 0 },
  hand: { holding: 'can_0', holding_arm: 'right', last_grip: { item: 'can_0', grip: 'r:side50', result: 'held', gap_m: 0.064, item_width_m: 0.066 },
    in_hand_check: { on: false, last: null }, contact: { on: true, now_would_stop_ticks: 0, moves: 6, moves_would_stop: 0, last_alarm: null } },
}
const row = (rs: ReturnType<typeof trackRows>, k: string) => rs.find(r => r.k === k)!

describe('arm live', () => {
  it('the state word', () => {
    expect(armState(null).word).toBe('no arm')
    expect(armState(moving).word).toBe('moving')
    expect(armState({ ...moving, moving_stale: true }).word).toBe('between moves')
    expect(armState({ ...moving, tracking: { ...moving.tracking, held: true } }).level).toBe('warn')
    expect(armState({ ...moving, alive: false }).word).toBe('ended')
    expect(armState({ ...moving, tracking: { moving: false } }).word).toBe('idle')
  })
  it('tracking rows: tube against its radius, speed against the cap, the class running now, the lead', () => {
    const r = trackRows(moving)
    expect(row(r, 'tube').value).toBe('22.0 of 100 mrad · worst 31.0')
    expect(row(r, 'tube').frac).toBeCloseTo(0.22)
    expect(row(r, 'tube').level).toBe('ok')
    expect(row(r, 'speed').value).toBe('0.38 of 1.00 rad/s · top 0.97')
    expect(row(r, 'class').value).toBe('approach (≤ 0.40 rad/s)')
    expect(row(r, 'lead').value).toBe('lead 9.5 mrad · worst 14.2 · 60–75 ms per joint')
    expect(row(r, 'refused').value).toBe('0 of 812 checked')
  })
  it('levels: the tube near its edge, clipped ticks, a refusal', () => {
    const t = { ...moving.tracking!, tube_now_mrad: 85, clipped_ticks: 3, refused: 1, last_refused: 'left the rehearsed path' }
    const r = trackRows({ ...moving, tracking: t })
    expect(row(r, 'tube').level).toBe('bad')
    expect(row(r, 'clipped').level).toBe('warn')
    expect(row(r, 'refused').level).toBe('bad')
    expect(row(trackRows({ ...moving, tracking: { ...moving.tracking, tube_rad: null } }), 'tube').value).toMatch(/none/)
  })
  it('the hand: held, the grip, the contact watch alarm (logging only)', () => {
    const h = handRows(moving)
    expect(h.find(r => r.k === 'holding')!.value).toBe('holding can_0 (right)')
    expect(h.find(r => r.k === 'grip')!.value).toBe('can_0 · r:side50 · held · gap 64 mm (item 66)')
    expect(h.find(r => r.k === 'inhand')!.value).toBe('off (ROPLAY_IN_HAND)')
    expect(h.find(r => r.k === 'contact')!.value).toBe('quiet · 6 moves')
    const alarm = handRows({ ...moving, hand: { ...moving.hand, holding: null, contact: { on: true, now_would_stop_ticks: 4, now_first: { why: 'track 31 mrad' }, moves: 7, moves_would_stop: 1 } } })
    expect(alarm.find(r => r.k === 'holding')!.value).toBe('empty')
    const c = alarm.find(r => r.k === 'contact')!
    expect(c.value).toBe('WOULD HAVE STOPPED: 4 ticks this move · track 31 mrad')
    expect(c.level).toBe('warn')
    const missed = handRows({ ...moving, hand: { last_grip: { item: 'x', grip: 'r:top', result: 'slipped' } } })
    expect(missed.find(r => r.k === 'grip')!.level).toBe('bad')
  })
})
