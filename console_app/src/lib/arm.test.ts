import { describe, expect, it } from 'vitest'
import { armState, type ArmLive } from './arm'

const moving: ArmLive = {
  pid: 1, alive: true, age_s: 0.2, speed: { mode: 'operator', cap_rad_s: 1.0, classes: { transit: { vel_rad_s: 1.0 }, approach: { vel_rad_s: 0.4 } } },
  lookahead: { on: true, mode: 'uniform', lead_now_mrad: 9.5, lead_max_mrad: 14.2, lead_ms: { j1: 60, j2: 75 } },
  tracking: { moving: true, class: 'approach', tube_rad: 0.1, tube_now_mrad: 22, tube_max_mrad: 31, plan_gap_now_mrad: 0, plan_gap_max_mrad: 1.2,
    speed_now_rad_s: 0.38, top_speed_rad_s: 0.97, clipped_ticks: 0, checked: 812, refused: 0 },
  hand: { holding: 'can_0', holding_arm: 'right', last_grip: { item: 'can_0', grip: 'r:side50', result: 'held', gap_m: 0.064, item_width_m: 0.066 },
    in_hand_check: { on: false, last: null }, contact: { on: true, now_would_stop_ticks: 0, moves: 6, moves_would_stop: 0, last_alarm: null } },
}

describe('arm live', () => {
  it('the state word', () => {
    expect(armState(null).word).toBe('no arm')
    expect(armState(moving).word).toBe('moving')
    expect(armState({ ...moving, moving_stale: true }).word).toBe('between moves')
    expect(armState({ ...moving, tracking: { ...moving.tracking, held: true } }).level).toBe('warn')
    expect(armState({ ...moving, alive: false }).word).toBe('ended')
    expect(armState({ ...moving, tracking: { moving: false } }).word).toBe('idle')
  })
})
