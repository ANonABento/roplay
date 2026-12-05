import { describe, expect, it } from 'vitest'
import { addSecs, byDay, clearanceRows, gripsFor, matchStages, onRehClock, planNotes, safetyRows, stageGaps, stageSpans, stampText, summaryClearance, type Entry } from './replay'
import type { Traj } from './planview'

const N = ['idx61_arm_r_joint1', 'idx71_gripper_r_inner_joint1']
// rehearsal: reach 0-2 s, lift 2-3 s; real: reach 0-2 s (same path), pre 2-2.5 s (live only), lift 2.5-4.5 s (slower)
const reh: Traj = { hz: 10, names: N, t: [0, 1, 2, 3], q: [[0, 0], [0.5, 0], [1, 0], [2, 0]], stages: [[0, 'pick:reach:obj_3'], [2, 'pick:lift:obj_3'], [3, '']] }
const real: Traj = { hz: 10, names: N, t: [0, 1, 2, 2.5, 3.5, 4.5], q: [[0, -0.8], [0.5, -0.8], [1, -0.8], [1, -0.8], [1.5, -0.8], [2.01, -0.8]], stages: [[0, 'pick:reach:obj_3'], [2, 'pick:pre:obj_3'], [2.5, 'pick:lift:obj_3'], [4.5, '']] }

describe('replay helpers', () => {
  it('names stamps and groups by day', () => {
    expect(stampText('20261205_124507')).toBe('12-05 12:45:07')
    const es = [{ stamp: '20261205_130000' }, { stamp: '20261205_120000' }, { stamp: '20261204_090000' }] as Entry[]
    expect(byDay(es).map(([d, x]) => [d, x.length])).toEqual([['2026-12-05', 2], ['2026-12-04', 1]])
  })
  it('reads plan notes and clearance', () => {
    expect(planNotes(['r:side0@f3^7: no opening up to 120 mm clears it', 'odd'])).toEqual([{ grip: 'r:side0@f3^7', why: 'no opening up to 120 mm clears it' }, { grip: '', why: 'odd' }])
    const rows = clearanceRows({ min_world_m: { home: { m: 0.05, pair: 'a|bin' }, start: { m: 0.07, pair: 'b|bin' } }, min_self_m: { 'discard:carry': { m: 0.03, pair: 'x|y' } } })
    expect(rows.map(r => r.stage)).toEqual(['start', 'discard:carry', 'home'])
    expect(rows[0].world!.m).toBe(0.07)
    expect(summaryClearance('PASS obj_2: done | min clearance mm (gap 20): start 70, pick:reach 28, home 32 | torso: no lean'))
      .toEqual({ gap: 20, stages: [['start', 70], ['pick:reach', 28], ['home', 32]] })
  })
  it('matches the real stages to the rehearsal and puts real time on its clock', () => {
    expect(stageSpans(reh).map(s => s.name)).toEqual(['pick:reach', 'pick:lift', 'idle'])
    const m = matchStages(reh, real)
    expect(m.map(([s, r]) => [s.name, r?.name ?? null])).toEqual([['pick:reach', 'pick:reach'], ['pick:pre', null], ['pick:lift', 'pick:lift']])
    // each real sample at its nearest rehearsed point: the live-only 'pre' sample (index 3) is left out
    const c = onRehClock(reh, real)
    expect(c.map(([, i]) => i)).toEqual([0, 1, 3, 4, 5])
    expect(c[3][0]).toBeCloseTo(2.5)  // q 1.5 is halfway along the rehearsed lift
    expect(c[1][0]).toBeCloseTo(1)
  })
  it('measures the real joints against the rehearsal per stage, arm joints only', () => {
    const g = stageGaps(reh, real)
    expect(g.map(x => [x.stage, x.max_mrad])).toEqual([['pick:reach', 0], ['pick:pre', null], ['pick:lift', 10]])
    expect(g[2].joint).toBe('idx61_arm_r_joint1')
  })
  it('lays out a safety receipt and the grips logged', () => {
    const r = safetyRows({ ok: true, commands_checked: 10, violations: [], top_speed_rad_s: 0.277, requested_top_speed_rad_s: 0.277, speed_cap_rad_s: 0.3,
      clipped_ticks: 0, tick_late_max_ms: 4.21, ticks: 10, ticks_near_watchdog: 0, rejoins: [], stops: [], entries: [{ t: 217.8, kind: 'reach_replay', how: 'replay', start_off_mrad: 0.5 }] })
    expect(r.find(x => x[0] === 'Replays')![1]).toContain('reach_replay replay (0.5 mrad off)')
    expect(r.some(x => x[2])).toBe(false)
    expect(addSecs('2026-12-05 16:40:54', 70)).toBe('2026-12-05 16:42:04')
    const gs = [{ t: '2026-12-05 16:43:46', item: 'obj_2', result: 'slipped' }, { t: '2026-12-05 17:13:54', item: 'obj_3', result: 'held' }] as any
    expect(gripsFor(gs, 'obj_2', '2026-12-05 16:40:00', '2026-12-05 16:50:00').length).toBe(1)
  })
})
