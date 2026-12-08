import { describe, expect, it } from 'vitest'
import { classLine, speedView } from './speed'

const NEAR = { transit: { vel_rad_s: 0.3 }, approach: { vel_rad_s: 0.3 }, contact: { vel_rad_s: 0.2 } }
const OPS = { transit: { vel_rad_s: 1.0 }, approach: { vel_rad_s: 0.4 }, contact: { vel_rad_s: 0.2 } }

describe('speed pill', () => {
  it('with no arm process: the profile NEAR cap, saying no arm runs', () => {
    const v = speedView({ cap_rad_s: 0.3, source: 'profile', profile_cap_rad_s: 0.3, speed_scale: 1, plan_vel_rad_s: 0.285, arm_note: 'no arm process publishing', speed_classes: OPS })
    expect(v.text).toBe('cap 0.30')
    expect(v.sub).toBe('no arm running')
    expect(v.level).toBe('ok')
    expect(v.title).toMatch(/No arm process is publishing/)
    expect(v.title).toMatch(/ROPLAY_OPERATOR_ONLY=1 \(then the class speeds: transit 1.00 · approach 0.40 · contact 0.20/)
    expect(v.title).toMatch(/No real run logged yet/)
  })
  it('says the speed scale when it is not 1', () => {
    expect(speedView({ cap_rad_s: 0.3, speed_scale: 0.5 }).sub).toBe('no arm running · scale 0.5')
  })
  it('NEAR from the arm, no person watch: says so plainly', () => {
    const v = speedView({ source: 'arm', cap_rad_s: 0.3, mode: 'near', classes_now: NEAR, person_watch: false, person_why: 'no person watch: always people-near', updated_age_s: 3 })
    expect(v.text).toBe('NEAR 0.30')
    expect(v.sub).toBe('no person watch: always people-near')
    expect(v.level).toBe('ok')
    expect(v.title).not.toMatch(/not reported/)
  })
  it('OPERATOR: the cap the arm may use (1.0, never the 0.3 profile cap), each class, amber', () => {
    const v = speedView({ source: 'arm', cap_rad_s: 1.0, profile_cap_rad_s: 0.3, mode: 'operator', operator_only: true, classes_now: OPS, link_limit_m_s: 0.5, person_watch: false, lookahead: { on: true, mode: 'uniform' } })
    expect(v.text).toBe('OPERATOR 1.00')
    expect(v.sub).toBe('t 1.00 / a 0.40 / c 0.20 · no person watch')
    expect(v.level).toBe('warn')
    expect(v.title).toMatch(/only the operator at the e-stop/)
    expect(v.title).toMatch(/Lookahead: on \(uniform\)/)
    expect(v.title).toMatch(/link points <= 0.5 m\/s/)
  })
  it('CLEAR with a watch; warns when stale or when the watch sees someone near', () => {
    const s = { source: 'arm', cap_rad_s: 1.0, mode: 'clear', classes_now: OPS, person_watch: true, person: 'clear', updated_age_s: 0.4 }
    expect(speedView(s).level).toBe('ok')
    expect(speedView(s).sub).toMatch(/person clear$/)
    expect(speedView({ ...s, stale: true }).level).toBe('warn')
    expect(speedView({ ...s, stale: true }).title).toMatch(/STALE/)
    const m = speedView({ ...s, person: 'near' })
    expect(m.level).toBe('warn')
    expect(m.title).toMatch(/WARNING/)
  })
  it('is bad with no cap or an error', () => {
    expect(speedView(null).level).toBe('bad')
    expect(speedView({ error: 'boom' }).level).toBe('bad')
  })
  it('names the last real run', () => {
    const v = speedView({ cap_rad_s: 0.3, last_run: { file: 'a1/x.json', top_speed_rad_s: 0.277, speed_cap_rad_s: 0.3, tube_max_mrad: 5.5, clipped_ticks: 0, stops: 0 } })
    expect(v.title).toMatch(/top 0.28 of 0.30 rad\/s, tube max 5.5 mrad/)
  })
  it('class line', () => {
    expect(classLine(OPS)).toBe('transit 1.00 · approach 0.40 · contact 0.20')
    expect(classLine(null)).toBe('')
  })
})
