import { describe, expect, it } from 'vitest'
import { speedView } from './speed'

describe('speed pill', () => {
  it('shows the profile cap when no two-cap mode runs', () => {
    const v = speedView({ cap_rad_s: 0.3, source: 'profile', profile_cap_rad_s: 0.3, speed_scale: 1, plan_vel_rad_s: 0.285 })
    expect(v.text).toBe('cap 0.30')
    expect(v.sub).toBe('profile')
    expect(v.level).toBe('ok')
    expect(v.title).toMatch(/robot profile/)
    expect(v.title).toMatch(/No real run logged yet/)
  })
  it('says the speed scale when it is not 1', () => {
    expect(speedView({ cap_rad_s: 0.3, speed_scale: 0.5 }).sub).toBe('profile · scale 0.5')
  })
  it('shows near / clear, the person and the age; stale after 2 s', () => {
    const s = { cap_rad_s: 0.5, source: 'speed status', mode: 'clear', mode_cap_rad_s: 0.5, person: 'clear', updated_age_s: 0.4 }
    const v = speedView(s)
    expect(v.text).toBe('cap 0.50')
    expect(v.sub).toBe('clear · person clear · 0.4 s ago')
    expect(v.level).toBe('ok')
    expect(speedView(s, 3.2).level).toBe('warn')
    expect(speedView(s, 3.2).title).toMatch(/STALE/)
  })
  it('warns when the person is near but the mode says clear', () => {
    const v = speedView({ cap_rad_s: 0.5, mode: 'clear', person: 'near', updated_age_s: 0.1 })
    expect(v.level).toBe('warn')
    expect(v.title).toMatch(/WARNING/)
  })
  it('is bad with no cap or an error', () => {
    expect(speedView(null).level).toBe('bad')
    expect(speedView({ error: 'boom' }).level).toBe('bad')
  })
  it('names the last real run', () => {
    const v = speedView({ cap_rad_s: 0.3, last_run: { file: 'a1/x.json', top_speed_rad_s: 0.277, speed_cap_rad_s: 0.3, tube_max_mrad: 5.5, clipped_ticks: 0, stops: 0 } })
    expect(v.title).toMatch(/top 0.28 of 0.30 rad\/s, tube max 5.5 mrad/)
  })
})
